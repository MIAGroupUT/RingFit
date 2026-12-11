"""
Step 04: patient centerlines + extension marker detection -> marker.json (per limb: first extension zone and/or end of metal), strut_map.png, and the RENAL ARTERIES -> renals.json
(+ labels 10 renal arteries, 11 renal origins, 12 plane at the lowest renal origin in centerline_labels.nii.gz).
Y centerline (default): the vessel tree (utils/centerline_tree.py) removes wrong branches (renals, internal iliacs) from the lumen, then the skeleton Y runs on the cleaned lumen (--original-y: skeleton of the whole lumen).
Centerlines are kept in full. --marker-only: do NOT extract centerlines again, only detect the marker from centerlines.npz /
image_oriented / mask_oriented that already exist (with --from-dir OLD they are copied to --out first, the old folder is never modified).
Y-shaped lumen centerline extraction (trunk + two iliac limbs) from an nnU-Net mask.
If the mask file does not exist it is predicted first (00_nnunet_segment.py, --model-dir / --device).
No thresholding of the CT image is used: only the lumen label (1) of the mask.

Orientation: the volume is reordered to LPS and, if the anatomy is upside down (the trunk, i.e. the aorta, ends
inferior to the bifurcation), flipped along z. ALL outputs live in this upright LPS space.

Outputs in <out>:
  image_oriented.nii.gz, mask_oriented.nii.gz   the input scan / mask in the upright space (skip with --no-save-oriented)
  centerlines.npz         trunk, left, right: (M,3) physical mm in the upright LPS space, 1 mm spacing, ordered away from the bifurcation
                          *_radius: (M,) lumen radius in mm along each branch; bif: (3,) bifurcation point
  centerlines.vtp         the same 3 polylines as VTK PolyData (ParaView / 3D Slicer), with radius_mm and branch_id
  centerlines.json        lengths, bifurcation point and branch tips
  centerline_labels.nii.gz  tubes for visual QC: 1 trunk, 2 limb with larger x (left), 3 limb with smaller x (right), 4 bifurcation

All branches run from the bifurcation outwards. The trunk is the branch with the largest median lumen radius.
Left/right are assigned by physical x of the tips (LPS: +x = patient left); if the header orientation is
unreliable they may be swapped, so treat them as two limbs and test both assignments downstream.
"""
import argparse
import importlib
import json
import os

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))      # helper modules (centerline_tree.py)
import centerline_tree as CT

nn = importlib.import_module("00_nnunet_segment")  # module names starting with a digit cannot be imported with "from"

# ----------------------------------------------------------------------------- default paths (edit for quick runs)
# Used when the script is run without arguments; CLI flags (--scan/--mask/--out) override them.
SCAN_IN = "../DATA/ALL_scans_oriented/example_scan/scan.nii.gz"
MASK_IN = "../DATA/ALL_scans_oriented/example_scan/mask_000.nii.gz"
OUT_DIR = "../RESULTS/example_scan/centerlines"


# ----------------------------------------------------------------------------- helpers
def idx_to_phys(img, xyz_idx):
    """(N,3) voxel indices in (x,y,z) order -> (N,3) physical mm."""
    sp = np.array(img.GetSpacing())
    D = np.array(img.GetDirection()).reshape(3, 3)
    return np.array(img.GetOrigin()) + (np.asarray(xyz_idx, float) * sp) @ D.T


def phys_to_idx(img, P):
    """(N,3) physical mm -> (N,3) continuous voxel indices in (x,y,z) order."""
    sp = np.array(img.GetSpacing())
    D = np.array(img.GetDirection()).reshape(3, 3)
    return ((np.asarray(P, float) - np.array(img.GetOrigin())) @ D) / sp


def flip_z_content(img):
    """Mirror the voxel content along z while keeping the header (physical content flips; sitk.Flip would also rewrite the header)."""
    out = sitk.GetImageFromArray(np.ascontiguousarray(sitk.GetArrayFromImage(img)[::-1]))
    out.CopyInformation(img)
    return out


def flip_z_points(img, P):
    """Map physical points through the z-flip of the voxel grid (inverse of sitk.Flip about the grid centre)."""
    idx = phys_to_idx(img, P)
    idx[:, 2] = (img.GetSize()[2] - 1) - idx[:, 2]
    return idx_to_phys(img, idx)


def ellipsoid(radius_mm, spacing_xyz):
    """Ellipsoidal structuring element in array (z,y,x) order with the given physical radius."""
    hw = [max(0, int(round(radius_mm / s))) for s in spacing_xyz[::-1]]
    zz, yy, xx = np.ogrid[-hw[0]:hw[0] + 1, -hw[1]:hw[1] + 1, -hw[2]:hw[2] + 1]
    sz, sy, sx = [max(h, 1e-6) for h in hw]
    return (zz / sz) ** 2 + (yy / sy) ** 2 + (xx / sx) ** 2 <= 1.0


def smooth_resample(P, step=1.0, smooth_mm=8.0):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    keep = np.r_[True, seg > 1e-6]
    P, s = P[keep], s[keep]
    sn = np.r_[np.arange(0, s[-1], step), s[-1]]
    Q = np.stack([np.interp(sn, s, P[:, k]) for k in range(3)], axis=1)
    sig = smooth_mm / step / 2.0
    Q = np.stack([ndi.gaussian_filter1d(Q[:, k], sig, mode="nearest") for k in range(3)], axis=1)
    # the skeleton is a voxel staircase (path length inflated, resolution dependent) and smoothing shortens it again:
    # re-sample by the TRUE arc length of the smoothed curve so that index == mm on every centerline (image and template)
    s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    sn2 = np.r_[np.arange(0, s2[-1], step), s2[-1]]
    return np.stack([np.interp(sn2, s2, Q[:, k]) for k in range(3)], axis=1)


def trace(pred, node, stop):
    """Follow Dijkstra predecessors from node back until a node in `stop` is reached."""
    out = [node]
    while out[-1] not in stop:
        out.append(pred[out[-1]])
    return np.array(out[::-1])


# ----------------------------------------------------------------------------- Y centerline
def lumen_skeleton_graph(lumen_zyx, img, work_mm=1.5):
    sp_zyx = np.array(img.GetSpacing())[::-1]
    lab, n = ndi.label(lumen_zyx)
    if n == 0:
        raise RuntimeError("Empty lumen mask")
    sizes = ndi.sum(lumen_zyx, lab, range(1, n + 1))
    lumen = lab == (1 + int(np.argmax(sizes)))
    print(f"lumen: {n} components, using the largest ({int(sizes.max())} voxels)")

    zoom = np.minimum(1.0, sp_zyx / work_mm)
    small = ndi.zoom(lumen.astype(np.float32), zoom, order=1) > 0.5
    sp_small = sp_zyx / zoom
    pts = np.argwhere(skeletonize(small))
    if len(pts) < 10:
        raise RuntimeError("Skeleton too small; check lumen mask")
    pts_mm = pts * sp_small

    # 26-neighbour steps on the (anisotropic) working grid, with a little slack
    pairs = cKDTree(pts_mm).query_pairs(r=np.sqrt((sp_small ** 2).sum()) * 1.05, output_type="ndarray")
    d = np.linalg.norm(pts_mm[pairs[:, 0]] - pts_mm[pairs[:, 1]], axis=1)
    N = len(pts)
    G = coo_matrix((d, (pairs[:, 0], pairs[:, 1])), shape=(N, N)).tocsr()
    G = G + G.T
    ncomp, comp = connected_components(G, directed=False)
    if ncomp > 1:
        keep = np.where(comp == np.argmax(np.bincount(comp)))[0]
        print(f"skeleton graph had {ncomp} pieces, keeping the largest ({len(keep)}/{N} nodes)")
        pts, G = pts[keep], G[keep][:, keep]

    node_phys = idx_to_phys(img, pts[:, ::-1] / zoom[::-1])
    return lumen, G, node_phys


def extend_tip(v, lumen, img, max_mm=40.0, step=1.0):
    """The skeleton retreats about one radius from an open end: extend the last point along the end tangent until the
    volume is left (max_mm cap)."""
    d = v[-1] - v[-min(6, len(v))]
    n = np.linalg.norm(d)
    if n < 1e-6:
        return v
    d /= n
    shape = np.array(lumen.shape)
    extra = []
    for i in range(1, int(max_mm / step) + 1):
        p = v[-1] + d * step * i
        ijk = np.round(phys_to_idx(img, p[None])[0][::-1]).astype(int)
        if np.any(ijk < 0) or np.any(ijk >= shape) or not lumen[tuple(ijk)]:
            break
        extra.append(p)
    return np.vstack([v, extra]) if extra else v


def select_trunk_tip(G, rad, min_limb_mm, min_radius_frac=0.15):
    """Find the TRUNK tip of the Y in the skeleton graph by SIGNIFICANCE (thickness), not by length.

    Root the shortest-path tree at the thickest skeleton node (it lies in the trunk), repeatedly prune terminal branches that
    are short (< min_limb_mm) or thin (median radius < min_radius_frac * the thickest radius), and return the thick surviving
    leaf. (A fat but short trunk body has a short skeleton, so choosing tips by 'farthest' picks thin spurs instead of it.)"""
    n = G.shape[0]
    root = int(np.argmax(rad))
    dist, pred = dijkstra(G, indices=root, return_predecessors=True)
    alive = np.isfinite(dist)
    rmax = rad.max()
    nodes = np.arange(n)

    def children_count():
        cnt = np.zeros(n, int)
        idx = np.where(alive & (pred >= 0))[0]
        np.add.at(cnt, pred[idx], 1)
        return cnt

    def terminal_branch(leaf, cnt):
        """(length in mm, median radius, chain) of the branch that ends in `leaf`, up to the first branching node or the root."""
        chain, cur = [leaf], leaf
        while pred[cur] >= 0 and cnt[pred[cur]] < 2 and pred[cur] != root:
            cur = pred[cur]
            chain.append(cur)
        top = pred[chain[-1]]
        return dist[leaf] - (dist[top] if top >= 0 else 0.0), float(np.median(rad[chain])), chain

    while True:  # prune short / thin terminal branches until none is left
        cnt = children_count()
        pruned = False
        for lf in np.where(alive & (cnt == 0) & (nodes != root))[0]:
            length, medr, chain = terminal_branch(lf, cnt)
            if length < min_limb_mm or medr < min_radius_frac * rmax:
                alive[chain] = False
                pruned = True
        if not pruned:
            break

    cnt = children_count()
    info = []
    for lf in np.where(alive & (cnt == 0) & (nodes != root))[0]:
        length, medr, _ = terminal_branch(lf, cnt)
        info.append((int(lf), length, medr))
    if cnt[root] == 1:  # the thickest node is itself an end of the tree: its branch runs DOWN the tree from the root
        chain, cur = [root], root
        while True:
            kids = np.where(alive & (pred == cur))[0]
            if len(kids) != 1:
                break
            cur = int(kids[0])
            chain.append(cur)
        info.append((root, dist[cur], float(np.median(rad[chain]))))
    if not info:
        raise RuntimeError(f"No significant tip left after pruning branches shorter than {min_limb_mm:g} mm or thinner than "
                           f"{min_radius_frac:.0%} of the thickest radius")
    return max(info, key=lambda t: t[2])[0]


def y_centerlines_skeleton(lumen_zyx, img, min_limb_mm=20.0, work_mm=1.5):
    lumen, G, node_phys = lumen_skeleton_graph(lumen_zyx, img, work_mm=work_mm)

    # inscribed radius (mm) at every skeleton node
    sp_zyx = np.array(img.GetSpacing())[::-1]
    edt = ndi.distance_transform_edt(lumen, sampling=sp_zyx)
    ijk = np.clip(np.round(phys_to_idx(img, node_phys)[:, ::-1]).astype(int), 0, np.array(edt.shape) - 1)
    node_rad = edt[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

    # trunk tip by significance (thick leaf); limb 1 = node farthest from it; limb 2 = node farthest from that path
    a = select_trunk_tip(G, node_rad, min_limb_mm)
    da, pred = dijkstra(G, indices=a, return_predecessors=True)
    da[~np.isfinite(da)] = -1
    b = int(np.argmax(da))
    path = trace(pred, b, {a})
    dist, pred2, _ = dijkstra(G, indices=path, min_only=True, return_predecessors=True)
    dist[~np.isfinite(dist)] = -1
    c = int(np.argmax(dist))
    if dist[c] < min_limb_mm:
        raise RuntimeError(f"No third branch found (farthest off-path distance {dist[c]:.0f} mm)")
    branch_c = trace(pred2, c, set(path.tolist()))  # bifurcation node -> tip c
    k = int(np.where(path == branch_c[0])[0][0])

    # three branches, each starting at the bifurcation node
    raw = [node_phys[n] for n in (path[:k + 1][::-1], path[k:], branch_c)]
    sm = [extend_tip(smooth_resample(P), lumen, img) for P in raw]
    bif = np.mean([v[0] for v in sm], axis=0)
    for v in sm:
        v[0] = bif

    # lumen radius (mm) along each branch
    rad = []
    for v in sm:
        ijk = np.round(phys_to_idx(img, v)[:, ::-1]).astype(int)
        ijk = np.clip(ijk, 0, np.array(edt.shape) - 1)
        rad.append(edt[ijk[:, 0], ijk[:, 1], ijk[:, 2]])

    # trunk = branch with the largest median lumen radius (aorta > iliacs); no reliance on header orientation
    med = [float(np.median(r)) for r in rad]
    t = int(np.argmax(med))
    l1, l2 = [i for i in range(3) if i != t]
    # limbs sorted by tip x: larger physical x = "left" if the header is anatomically correct
    left, right = (l1, l2) if sm[l1][-1][0] > sm[l2][-1][0] else (l2, l1)
    out = {"trunk": sm[t], "left": sm[left], "right": sm[right]}
    radii = {"trunk": rad[t], "left": rad[left], "right": rad[right]}
    return out, radii, bif


# ----------------------------------------------------------------------------- Y centerline, tree-cleaned (the default)
ORIGINAL_Y = False   # True (--original-y): the skeleton Y of the WHOLE lumen mask, as in the first version of this step


def tree_y_centerlines(lumen_zyx, img, min_limb_mm=20.0, work_mm=1.5):
    sp = np.array(img.GetSpacing())
    D = np.array(img.GetDirection()).reshape(3, 3)
    A = np.eye(4)                                   # array axes are (z, y, x): voxel index -> physical LPS mm
    A[:3, 0], A[:3, 1], A[:3, 2], A[:3, 3] = D[:, 2] * sp[2], D[:, 1] * sp[1], D[:, 0] * sp[0], np.array(img.GetOrigin())
    tree = CT.extract_centerline(lumen_zyx, A, world="LPS")
    lm = tree["landmarks"].get("aortic_bifurcation")
    if lm is None:
        raise RuntimeError("no aortic bifurcation found in the tree")
    edges = tree["edges"]
    by_from, by_to = {}, {}
    for e in edges:
        by_from.setdefault(e["from"], []).append(e)
        by_to[e["to"]] = e
    nodes = {n["id"]: np.asarray(n["xyz"]) for n in tree["nodes"]}
    root = next(n["id"] for n in tree["nodes"] if n["kind"] == "root")
    # the landmark can lie between nodes (e.g. where the limbs were un-fused): take the junction where two non-internal iliac edges leave
    cand = [i for i, es in by_from.items() if sum("iliac" in str(e["label"]) and "internal" not in str(e["label"]) for e in es) >= 2]
    if not cand:
        raise RuntimeError("no junction with two iliac edges")
    bif_id = min(cand, key=lambda i: np.linalg.norm(nodes[i] - np.asarray(lm)))
    if np.linalg.norm(nodes[bif_id] - np.asarray(lm)) > 40:
        raise RuntimeError("the iliac junction is far from the aortic bifurcation landmark")

    # trunk: root -> bif
    chain, cur = [], bif_id
    while cur != root:
        e = by_to[cur]
        chain.append(e)
        cur = e["from"]
    trunk = np.vstack([np.asarray(e["points"])[::-1] for e in chain])      # each edge reversed so that it runs away from the bif
    trunk_rad = np.concatenate([np.asarray(e["radius_mm"])[::-1] for e in chain])

    down = {}

    def downstream(e):
        if e["id"] not in down:
            down[e["id"]] = e["length_mm"] + max([downstream(c) for c in by_from.get(e["to"], []) if "internal" not in str(c["label"])] or [0.0])
        return down[e["id"]]

    starts = [e for e in by_from.get(bif_id, []) if "iliac" in str(e["label"]) and "internal" not in str(e["label"])]
    if len(starts) != 2:
        raise RuntimeError(f"{len(starts)} iliac edges leave the aortic bifurcation (need 2)")
    limbs, limb_rad = [], []
    for e in starts:
        pts, rad = [np.asarray(e["points"])], [np.asarray(e["radius_mm"])]
        while True:
            kids = [c for c in by_from.get(e["to"], []) if "internal" not in str(c["label"])]
            if not kids:
                break
            e = max(kids, key=downstream)
            pts.append(np.asarray(e["points"])), rad.append(np.asarray(e["radius_mm"]))
        limbs.append(np.vstack(pts)), limb_rad.append(np.concatenate(rad))

    bif = np.asarray(nodes[bif_id], float)
    out, radii = [], []
    for P, r in [(trunk, trunk_rad), (limbs[0], limb_rad[0]), (limbs[1], limb_rad[1])]:
        keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-3]   # drop the duplicate point at every junction
        P, r = P[keep], r[keep]
        v = smooth_resample(P, smooth_mm=3.0)
        v = extend_tip(v, lumen_zyx, img)
        v[0] = bif
        out.append(v)
        radii.append(np.interp(np.arange(len(v)), np.linspace(0, len(v) - 1, len(r)), np.maximum(r, 0.0)))
    # trunk = branch 0 by construction; limbs sorted by tip x like in 04
    l1, l2 = 1, 2
    left, right = (l1, l2) if out[l1][-1][0] > out[l2][-1][0] else (l2, l1)
    cl = {"trunk": out[0], "left": out[left], "right": out[right]}
    rd = {"trunk": radii[0], "left": radii[left], "right": radii[right]}
    print(f"tree centerline: aortic bifurcation {bif.round(1)}, trunk {len(out[0]) - 1} mm, limbs {len(out[left]) - 1} / {len(out[right]) - 1} mm")
    return cl, rd, bif


def y_centerlines(lumen_zyx, img, min_limb_mm=20.0, work_mm=1.5):
    """Default Y: the vessel tree (utils/centerline_tree.py) only CLEANS the lumen (it keeps a tube around the trunk + the two iliac chains and drops renals, internal iliacs and other
    branches), then the skeleton Y (y_centerlines_skeleton) runs on the cleaned lumen. The bifurcation then has the same definition as in the templates (step 03 uses the skeleton method;
    a bare stent Y has no aorta / iliac labels for the tree). Falls back to the skeleton of the whole lumen if the tree finds no clean Y. ORIGINAL_Y: skeleton of the whole lumen."""
    if ORIGINAL_Y:
        return y_centerlines_skeleton(lumen_zyx, img, min_limb_mm, work_mm)
    try:
        cl, rd, bif = tree_y_centerlines(lumen_zyx, img, min_limb_mm, work_mm)
        pts = np.vstack([cl[k] for k in cl])
        rad = np.concatenate([rd[k] for k in cl])
        vox = np.argwhere(lumen_zyx)
        phys = idx_to_phys(img, vox[:, ::-1])
        d, j = cKDTree(pts).query(phys)
        keep = d <= 1.3 * rad[j] + 4.0
        clean = np.zeros_like(lumen_zyx)
        clean[tuple(vox[keep].T)] = True
        print(f"tree cleaning: kept {int(keep.sum())} of {len(vox)} lumen voxels around trunk + iliac chains")
        return y_centerlines_skeleton(clean, img, min_limb_mm, work_mm)
    except Exception as ex:                       # no clean Y in the tree: the skeleton of the whole lumen
        print(f"WARNING: tree centerline failed ({ex}); using the skeleton of the whole lumen (original method)")
        return y_centerlines_skeleton(lumen_zyx, img, min_limb_mm, work_mm)



# ----------------------------------------------------------------------------- VTP export
def write_vtp(path, cl, radii):
    """Centerlines as VTK PolyData (3 polylines). Point data: radius_mm, branch_id (0 trunk, 1 left, 2 right).
    Hand-written ASCII XML so no VTK dependency is needed; coordinates are physical mm (LPS)."""
    names = ["trunk", "left", "right"]
    pts = np.concatenate([cl[n] for n in names])
    rad = np.concatenate([radii[n] for n in names])
    bid = np.concatenate([np.full(len(cl[n]), i) for i, n in enumerate(names)])
    offsets = np.cumsum([len(cl[n]) for n in names])
    conn = np.arange(len(pts))

    def arr(name, dtype, data, ncomp=1):
        txt = " ".join(map(str, np.asarray(data).ravel().tolist()))
        return (f'<DataArray type="{dtype}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">'
                f'{txt}</DataArray>')

    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n<PolyData>\n')
        f.write(f'<Piece NumberOfPoints="{len(pts)}" NumberOfVerts="0" NumberOfLines="{len(names)}" '
                'NumberOfStrips="0" NumberOfPolys="0">\n')
        f.write("<PointData>\n" + arr("radius_mm", "Float32", rad) + "\n" + arr("branch_id", "Int32", bid) + "\n</PointData>\n")
        f.write("<Points>\n" + arr("Points", "Float32", pts, 3) + "\n</Points>\n")
        f.write("<Lines>\n" + arr("connectivity", "Int64", conn) + "\n" + arr("offsets", "Int64", offsets) + "\n</Lines>\n")
        f.write("</Piece>\n</PolyData>\n</VTKFile>\n")


# ----------------------------------------------------------------------------- QC label volume
def rasterize_tubes(img, shape_zyx, cl, bif, tube_mm):
    sp_xyz = np.array(img.GetSpacing())
    lab = np.zeros(shape_zyx, np.uint8)
    se = ellipsoid(tube_mm, sp_xyz)
    for label, name in ((1, "trunk"), (2, "left"), (3, "right")):
        P = cl[name]
        t = np.linspace(0, 1, int(len(P) * 4))
        dense = np.stack([np.interp(t, np.linspace(0, 1, len(P)), P[:, k]) for k in range(3)], axis=1)
        ijk = np.round(phys_to_idx(img, dense)[:, ::-1]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(shape_zyx)), axis=1)
        m = np.zeros(shape_zyx, bool)
        m[tuple(ijk[ok].T)] = True
        lab[ndi.binary_dilation(m, se)] = label
    m = np.zeros(shape_zyx, bool)
    ijk = np.round(phys_to_idx(img, bif[None])[:, ::-1]).astype(int)[0]
    if np.all((ijk >= 0) & (ijk < np.array(shape_zyx))):
        m[tuple(ijk)] = True
        lab[ndi.binary_dilation(m, ellipsoid(tube_mm * 2.5, sp_xyz))] = 4
    return lab


# ----------------------------------------------------------------------------- main
# ----------------------------------------------------------------------------- marker balls in the label volume / vtp (like the bifurcation)
# label values:  5 = start of an extension (dense-strut) zone, 6 = end of that zone (= tip of the main body leg),
#                7 = end of the metal of a limb WITHOUT extension (= tip of the leg);  8 / 9 = tip of the short / long template leg
def rasterize_markers(img, shape_zyx, lab, items, tube_mm, factor=2.5):
    """items: [(label value, physical point)]; each becomes a ball (radius factor*tube_mm) with that label, like the bifurcation."""
    sp_xyz = np.array(img.GetSpacing())
    for value, P in items:
        ijk = np.round(phys_to_idx(img, np.asarray(P, float)[None])[:, ::-1]).astype(int)[0]
        if np.all((ijk >= 0) & (ijk < np.array(shape_zyx))):
            m = np.zeros(shape_zyx, bool)
            m[tuple(ijk)] = True
            lab[ndi.binary_dilation(m, ellipsoid(tube_mm * factor, sp_xyz))] = value
    return lab


def write_marker_vtp(path, items):
    """Marker points as VTK PolyData vertices (point data marker_type = the label value); ASCII, physical mm (LPS)."""
    if not items:
        return
    pts = np.array([p for _, p in items], float)
    typ = [v for v, _ in items]
    txt = lambda a: " ".join(map(str, np.asarray(a).ravel().tolist()))
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n<PolyData>\n')
        f.write(f'<Piece NumberOfPoints="{len(pts)}" NumberOfVerts="{len(pts)}" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0">\n')
        f.write('<PointData><DataArray type="Int32" Name="marker_type" NumberOfComponents="1" format="ascii">' + txt(typ) + "</DataArray></PointData>\n")
        f.write('<Points><DataArray type="Float32" Name="Points" NumberOfComponents="3" format="ascii">' + txt(pts) + "</DataArray></Points>\n")
        f.write('<Verts><DataArray type="Int64" Name="connectivity" format="ascii">' + txt(np.arange(len(pts))) + "</DataArray>"
                '<DataArray type="Int64" Name="offsets" format="ascii">' + txt(np.arange(1, len(pts) + 1)) + "</DataArray></Verts>\n")
        f.write("</Piece>\n</PolyData>\n</VTKFile>\n")


# ----------------------------------------------------------------------------- strut-overlap marker (stent extension / docking zone)
# Where a limb extension is docked into the short leg of a main body, the stent wires of both devices overlap: along that limb the
# metal density around the lumen wall jumps to a multiple of the single-layer level. The DISTAL END of that dense zone is where the
# short leg of the main body ends. Only the CT metal density along the lumen centerlines is used (no stent-type specific knowledge).
METAL_FLOOR_HU = 450.0   # absolute lower bound of the metal ramp: wires are bright whatever the contrast; without it a low-contrast scan (lumen ~120 HU) gets a threshold of ~200 HU where soft tissue and bone count as metal
MARKER_SHELL_MM = 4.0      # CT metal within (lumen radius + this) of a centerline counts
MARKER_RATIO = 2.0         # dense zone: density >= this x the limb's own single-layer baseline
MARKER_MIN_LEN_MM = 10     # shortest dense zone
MARKER_BASE_MM = (5, 45)   # arc length range (from the junction) that defines the single-layer baseline
MARKER_MIN_START_MM = 15   # a dense zone must start at least this far below the junction (near it the metal of trunk and limbs is shared)
BR3 = ("trunk", "left", "right")


def strut_profiles(img, lumen, cl, radii):
    """Metal evidence summed in the shell around each centerline, per mm of arc length (smoothed over 5 mm), for every branch."""
    hu = sitk.GetArrayFromImage(img).astype(np.float32)
    ref = hu[lumen]
    med = float(np.median(ref))
    sig = 1.4826 * float(np.median(np.abs(ref - med)))
    lo, hi = max(med + 3 * sig, METAL_FLOOR_HU), max(med + 600.0, 1200.0)      # same metal ramp as steps 06/07
    ev = np.clip((hu - lo) / (hi - lo), 0, 1).astype(np.float32)
    zyx = np.argwhere(ev > 0.3)
    P = idx_to_phys(img, zyx[:, ::-1])
    pts = np.vstack([cl[b] for b in BR3])
    lab = np.concatenate([[k] * len(cl[b]) for k, b in enumerate(BR3)])
    idx = np.concatenate([np.arange(len(cl[b])) for b in BR3])
    rad = np.concatenate([radii[b] for b in BR3])
    dist, j = cKDTree(pts).query(P)
    keep = dist <= rad[j] + MARKER_SHELL_MM
    w = ev[tuple(zyx[keep].T)]
    prof = {}
    for k, b in enumerate(BR3):
        sel = lab[j[keep]] == k
        p = np.bincount(idx[j[keep]][sel], weights=w[sel], minlength=len(cl[b]))[:len(cl[b])]
        prof[b] = ndi.uniform_filter1d(p, 5)
    return prof


def _baseline(p):
    a, b = MARKER_BASE_MM
    seg = p[a:min(b, len(p))]
    if len(seg) < 10:
        return None
    return max(float(np.median(seg)), 0.1 * float(p.max()), 1e-6)


def dense_zone(p):
    """FIRST run (from the junction) of arc length where the density is >= MARKER_RATIO x the baseline of this limb (median over
    MARKER_BASE_MM): the start of a docked extension. Only the first run counts (what comes further down is the extension itself)."""
    base = _baseline(p)
    if base is None:
        return None
    dense = p >= MARKER_RATIO * base
    dense[:MARKER_MIN_START_MM] = False
    i = 0
    while i < len(p):
        if dense[i]:
            j = i
            while j + 1 < len(p) and dense[j + 1]:
                j += 1
            if j - i + 1 >= MARKER_MIN_LEN_MM:
                return dict(zone=[int(i), int(j)], strength=float(p[i:j + 1].mean() / base), baseline=base)
            i = j + 1
        else:
            i += 1
    return None


def metal_end(p, max_gap=10):
    """Arc length where the first contiguous stretch of stent metal (density >= 0.3 x baseline, gaps <= max_gap mm bridged) ends: the
    tip of a main body leg WITHOUT docked extension. None if there is no baseline."""
    base = _baseline(p)
    if base is None:
        return None
    on = p >= 0.3 * base
    end, gap = 0, 0
    for i in range(len(p)):
        if on[i]:
            end, gap = i, 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return int(end)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _parallel_frames(C):
    T = _unit(np.gradient(C, axis=0))
    N = np.zeros_like(C)
    a = np.array([1.0, 0, 0])
    N[0] = _unit(a - (a @ T[0]) * T[0])
    for i in range(1, len(C)):
        v = np.cross(T[i - 1], T[i])
        s = np.linalg.norm(v)
        n = N[i - 1]
        if s > 1e-9:
            k, ang = v / s, np.arctan2(s, T[i - 1] @ T[i])
            n = n * np.cos(ang) + np.cross(k, n) * np.sin(ang) + k * (k @ n) * (1 - np.cos(ang))
        N[i] = _unit(n - (n @ T[i]) * T[i])
    return T, N, np.cross(T, N)


def write_strut_map(path, img, ev_img_hu, lumen, cl, radii, markers, max_mm=130):
    """Unrolled strut map of every branch (y = mm from the junction, x = angle around the axis): zig-zag rings are visible, overlapping
    struts of a docked extension look like a dense, chaotic band. The detected zones are drawn as red lines."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: strut_map.png skipped")
        return
    ref = ev_img_hu[lumen]
    med = float(np.median(ref))
    sig = 1.4826 * float(np.median(np.abs(ref - med)))
    lo, hi = max(med + 3 * sig, METAL_FLOOR_HU), max(med + 600.0, 1200.0)
    ev = np.clip((ev_img_hu - lo) / (hi - lo), 0, 1).astype(np.float32)
    th = np.deg2rad(np.arange(0, 360, 3))
    fig, ax = plt.subplots(1, 3, figsize=(16, 10))
    for a_, b in zip(ax, BR3):
        C, R = cl[b], radii[b]
        T, N, B = _parallel_frames(C)
        n = min(len(C), max_mm)
        out = np.zeros((n, len(th)))
        for i in range(n):
            best = np.zeros(len(th))
            for dr in (-1.5, -0.5, 0.5, 1.5, 2.5):
                P = C[i] + (R[i] + dr) * (np.cos(th)[:, None] * N[i] + np.sin(th)[:, None] * B[i])
                v = ndi.map_coordinates(ev, phys_to_idx(img, P)[:, ::-1].T, order=1, mode="nearest")
                best = np.maximum(best, v)
            out[i] = best
        a_.imshow(out, aspect="auto", origin="lower", cmap="gray", vmin=0, vmax=0.8, extent=[0, 360, 0, n])
        title = b
        z = markers.get(b) if isinstance(markers.get(b), dict) else None
        if z:
            for yy in z["zone"]:
                a_.axhline(yy, color="red", lw=1)
            title += f"  zone {z['zone'][0]}-{z['zone'][1]} mm, strength {z['strength']:.1f}x"
        elif isinstance(markers.get(b + "_end"), int):
            a_.axhline(markers[b + "_end"], color="deepskyblue", lw=1)
            title += f"  end of metal {markers[b + '_end']} mm"
        a_.set_title(title + "\n(y = mm from junction, x = angle)")
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(fig)


def write_markers(out_dir, tube_mm=1.2):
    """Detect the dense-strut zone on both limbs from the files written by this step; writes marker.json and strut_map.png."""
    d = os.path.abspath(out_dir)
    need = ["centerlines.npz", "image_oriented.nii.gz", "mask_oriented.nii.gz"]
    if not all(os.path.exists(os.path.join(d, f)) for f in need):
        print(f"marker: skipped, need {need} in {d} (run without --no-save-oriented)")
        return None
    z = np.load(os.path.join(d, "centerlines.npz"))
    cl = {b: z[b] for b in BR3}
    radii = {b: z[b + "_radius"] for b in BR3}
    img = sitk.ReadImage(os.path.join(d, "image_oriented.nii.gz"))
    lumen = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(d, "mask_oriented.nii.gz"))) == 1
    prof = strut_profiles(img, lumen, cl, radii)
    res = {b: dense_zone(prof[b]) for b in ("left", "right")}
    ends = {b: metal_end(prof[b]) for b in ("left", "right")}
    parts = [f"{b}: extension zone {res[b]['zone'][0]}-{res[b]['zone'][1]} mm" if res[b] else f"{b}: no extension zone, metal ends at {ends[b]} mm"
             for b in ("left", "right")]
    note = "; ".join(parts)
    out = dict(left=dict(res["left"] or {}, metal_end=ends["left"]), right=dict(res["right"] or {}, metal_end=ends["right"]), note=note,
               params=dict(shell_mm=MARKER_SHELL_MM, ratio=MARKER_RATIO, min_len_mm=MARKER_MIN_LEN_MM, base_mm=list(MARKER_BASE_MM)),
               profile={b: [round(float(v), 1) for v in prof[b]] for b in BR3})
    with open(os.path.join(d, "marker.json"), "w") as f:
        json.dump(out, f, indent=1)
    for b in ("left", "right"):
        r = res[b]
        print(f"marker {b:5s}: " + (f"extension (dense-strut) zone {r['zone'][0]}-{r['zone'][1]} mm below the junction, {r['strength']:.1f}x the single-layer level"
                                   if r else f"no extension zone; the metal of this limb ends at {ends[b]} mm"))
    mk = dict(res)
    mk.update(left_end=ends["left"], right_end=ends["right"])
    # the markers as balls in centerline_labels.nii.gz (labels 1-4 as before) and as points in markers.vtp, like the bifurcation
    items, pts_json = [], {}
    for b in ("left", "right"):
        n = len(cl[b])
        if res[b]:
            s0, s1 = res[b]["zone"]
            items += [(5, cl[b][min(s0, n - 1)]), (6, cl[b][min(s1, n - 1)])]
            pts_json[b] = dict(ext_start=cl[b][min(s0, n - 1)].tolist(), ext_end=cl[b][min(s1, n - 1)].tolist())
        elif ends[b] is not None:
            items.append((7, cl[b][min(ends[b], n - 1)]))
            pts_json[b] = dict(metal_end=cl[b][min(ends[b], n - 1)].tolist())
    out["points_mm"] = pts_json
    with open(os.path.join(d, "marker.json"), "w") as f:
        json.dump(out, f, indent=1)
    lab = rasterize_tubes(img, lumen.shape, cl, z["bif"], tube_mm)
    lab = rasterize_markers(img, lumen.shape, lab, items, tube_mm)
    lab_img = sitk.GetImageFromArray(lab)
    lab_img.CopyInformation(img)
    tmp = os.path.join(d, "_centerline_labels_tmp.nii.gz")
    sitk.WriteImage(lab_img, tmp)
    os.replace(tmp, os.path.join(d, "centerline_labels.nii.gz"))   # replaces a symlink itself, never writes through it
    write_marker_vtp(os.path.join(d, "markers.vtp"), items)
    print("marker: centerline_labels.nii.gz now also holds 5 = extension zone start, 6 = extension zone end (leg tip), 7 = end of metal; "
          "markers.vtp = the same points")
    write_strut_map(os.path.join(d, "strut_map.png"), img, sitk.GetArrayFromImage(img).astype(np.float32), lumen, cl, radii, mk)
    print(f"marker: wrote {os.path.join(d, 'marker.json')} and strut_map.png")
    return out


# ----------------------------------------------------------------------------- renal arteries (from the vessel tree)
def add_renal_labels(out_dir, info, tube_mm=1.2):
    """Adds the renal arteries to centerline_labels.nii.gz (it keeps labels 1-4 centerlines / bifurcation and 5-7 markers of step 04):
       10 = renal artery centerlines (tubes), 11 = renal origins on the aorta (balls; the LOWEST one is in renals.json and is where the plane sits),
       12 = the plane perpendicular to the trunk at the lowest renal origin (thin disc: the upper limit of the stent)."""
    import os
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    lp = os.path.join(out_dir, "centerline_labels.nii.gz")
    if not os.path.exists(lp) or not info.get("renal_edges"):
        return
    ref = sitk.ReadImage(os.path.join(out_dir, "mask_oriented.nii.gz"))
    lab_img = sitk.ReadImage(lp); lab = sitk.GetArrayFromImage(lab_img).copy(); shape = lab.shape
    sp = np.array(ref.GetSpacing()); se = ellipsoid(tube_mm, sp)
    for e in info["renal_edges"]:                                   # the renal tubes
        P = np.array(e.get("points") or [e["origin"], e["tip"]]); t = np.linspace(0, 1, max(2, int(e["length_mm"] * 4)))
        dense = np.stack([np.interp(t, np.linspace(0, 1, len(P)), P[:, k]) for k in range(3)], axis=1)
        ijk = np.round(phys_to_idx(ref, dense)[:, ::-1]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
        mm = np.zeros(shape, bool); mm[tuple(ijk[ok].T)] = True
        lab[ndi.binary_dilation(mm, se) & (lab == 0)] = 10
    items = [(11, e["origin"]) for e in info["renal_edges"]]
    lab = rasterize_markers(ref, shape, lab, items, tube_mm, factor=1.5)
    if info.get("found"):                                           # the plane at the lowest renal origin
        L = np.load(os.path.join(out_dir, "centerlines.npz")); tr, rad = L["trunk"], L["trunk_radius"]; j = info["lowest_renal_arc_on_trunk"]
        c = tr[j]; n = tr[min(j + 3, len(tr) - 1)] - tr[max(j - 3, 0)]; n = n / np.linalg.norm(n)
        u = np.cross(n, [0.0, 1.0, 0.0]); u /= np.linalg.norm(u); v = np.cross(n, u)
        R = float(rad[j]) + 6.0; g = np.arange(-R, R + 1e-6, 0.5)
        A_, B_, T_ = np.meshgrid(g, g, np.arange(-0.75, 0.76, 0.5)); keep = (A_ ** 2 + B_ ** 2) <= R * R
        pts = c + A_[keep][:, None] * u + B_[keep][:, None] * v + T_[keep][:, None] * n
        ijk = np.round(phys_to_idx(ref, pts)[:, ::-1]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1); ijk = ijk[ok]
        sel = np.isin(lab[tuple(ijk.T)], (0, 1)); lab[tuple(ijk[sel].T)] = 12
    out = sitk.GetImageFromArray(lab.astype(np.uint8)); out.CopyInformation(lab_img)
    tmp = os.path.join(out_dir, "_centerline_labels_tmp.nii.gz"); sitk.WriteImage(out, tmp); os.replace(tmp, lp)
    print("renals: centerline_labels.nii.gz now also holds 10 = renal arteries, 11 = renal origins, 12 = plane at the lowest renal origin")


def write_renals(out_dir):
    """Renal arteries from the vessel tree (centerline_tree.py) of the UPRIGHT lumen mask in out_dir, saved as renals.json next to centerlines.npz:
    every renal edge (label, origin on the aorta, tip, length), the tree landmarks, and the arc position (mm along the lumen trunk from the bifurcation, + = proximal)
    of the plane perpendicular to the trunk at the LOWEST renal origin. Works for post-op and pre-op scans (lumen label 1 of the mask)."""
    import json, os
    import SimpleITK as sitk
    from scipy.spatial import cKDTree
    out = {"found": False}
    try:
        m = sitk.ReadImage(os.path.join(out_dir, "mask_oriented.nii.gz")); arr = sitk.GetArrayFromImage(m) == 1
        sp, D = np.array(m.GetSpacing()), np.array(m.GetDirection()).reshape(3, 3)
        A = np.eye(4); A[:3, 0], A[:3, 1], A[:3, 2], A[:3, 3] = D[:, 2] * sp[2], D[:, 1] * sp[1], D[:, 0] * sp[0], np.array(m.GetOrigin())
        t = CT.extract_centerline(arr, A, world="LPS")
        tr = np.load(os.path.join(out_dir, "centerlines.npz"))["trunk"]
        lm = {k: [round(float(x), 2) for x in v] for k, v in t["landmarks"].items()}
        renal = [dict(label=e["label"], origin=[round(float(x), 2) for x in e["points"][0]], tip=[round(float(x), 2) for x in e["points"][-1]], length_mm=round(float(e["length_mm"]), 1),
                      points=np.round(np.asarray(e["points"], float), 2).tolist())
                 for e in t["edges"] if str(e["label"]).startswith("renal")]
        out.update(landmarks=lm, renal_edges=renal, trunk_length_mm=len(tr) - 1, tree_flip_z=t.get("flip_z"))
        r = t["landmarks"].get("lowest_renal_origin")
        if r is not None:
            dd, j = cKDTree(tr).query(np.asarray(r))
            out.update(lowest_renal_origin=lm["lowest_renal_origin"], dist_to_trunk_mm=round(float(dd), 1), lowest_renal_arc_on_trunk=int(j),
                       found=bool(dd <= 12.0 and j >= 20))
    except Exception as e:
        out["error"] = str(e)[:200]
    with open(os.path.join(out_dir, "renals.json"), "w") as f:
        json.dump(out, f, indent=1)
    try:
        add_renal_labels(out_dir, out)
    except Exception as e:
        print("WARNING: renal labels not added to centerline_labels.nii.gz:", e)
    print("renals:", {k: out.get(k) for k in ("found", "lowest_renal_arc_on_trunk", "dist_to_trunk_mm", "error")}, f"({len(out.get('renal_edges', []))} renal edges)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", default=SCAN_IN, help="CT volume (only used for geometry)")
    ap.add_argument("--mask", default=MASK_IN, help="nnU-Net mask: 1=lumen, 2=ILT (predicted with nnU-Net at this path if it does not exist)")
    ap.add_argument("--model-dir", default=nn.MODEL_DIR, help="nnU-Net results folder, used only if the mask has to be predicted")
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"], help="nnU-Net device (default: cuda if available)")
    ap.add_argument("--no-nnunet", action="store_true", help="fail instead of predicting a missing mask")
    ap.add_argument("--out", default=OUT_DIR, help="output directory")
    ap.add_argument("--no-save-oriented", action="store_true",
                    help="do not write image_oriented / mask_oriented (centerline outputs are always upright)")
    ap.add_argument("--tube-mm", type=float, default=1.2, help="radius of the QC tubes (1.2 mm ~ 3 px wide in-plane)")
    ap.add_argument("--marker-only", action="store_true",
                    help="only detect the strut-overlap marker from the files already in --out (no centerline extraction, no nnU-Net)")
    ap.add_argument("--from-dir", default=None,
                    help="with --marker-only: an existing centerline folder (step 06/04 output) to start from; it is copied to --out first "
                         "(the old folder is never modified), then the marker is added to the copy")
    ap.add_argument("--no-marker", action="store_true", help="skip the marker detection")
    ap.add_argument("--assume-upright", action="store_true", help="the input is already canonical (01_orient_scans.py: LPS, upright): never flip; only WARN if the centerline test says the volume is upside down")
    ap.add_argument("--outlet-mask", help="optional second segmentation on the same oriented grid, used only for a failed outlet trace")
    ap.add_argument("--original-y", action="store_true", help="skeleton Y of the whole lumen mask (the first version of this step) instead of the tree-cleaned Y")
    ap.add_argument("--no-renals", action="store_true", help="do not extract the renal arteries (renals.json + labels 10-12 in centerline_labels.nii.gz)")
    ap.add_argument("--renals-only", action="store_true", help="only (re)write renals.json + the renal labels in an existing --out folder")
    args = ap.parse_args()
    global ORIGINAL_Y
    ORIGINAL_Y = args.original_y
    if args.renals_only:
        write_renals(args.out)
        return
    os.makedirs(args.out, exist_ok=True)
    if args.marker_only:
        if args.from_dir:
            import shutil
            if os.path.abspath(args.from_dir) == os.path.abspath(args.out):
                raise SystemExit("--from-dir and --out must be different folders")
            shutil.copytree(args.from_dir, args.out, dirs_exist_ok=True)
            print(f"copied {args.from_dir} -> {args.out}")
        write_markers(args.out, args.tube_mm)
        return

    nn.ensure_mask(args.scan, args.mask, args.model_dir, args.device, allow_nnunet=not args.no_nnunet)
    img_orig = sitk.ReadImage(args.scan)
    msk_orig = sitk.ReadImage(args.mask)
    if msk_orig.GetSize() != img_orig.GetSize():
        msk_orig = sitk.Resample(msk_orig, img_orig, sitk.Transform(), sitk.sitkNearestNeighbor, 0)

    # 1) canonical axis order (x:L, y:P, z:S, identity direction); physical coordinates are unchanged
    print(f"input orientation: {sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(img_orig.GetDirection())} -> LPS")
    img = sitk.DICOMOrient(img_orig, "LPS")
    msk = sitk.DICOMOrient(msk_orig, "LPS")
    lumen = sitk.GetArrayFromImage(msk) == 1

    cl, radii, bif = y_centerlines(lumen, img)

    from device_anatomy import recover_outlets
    cl, radii, bif, outlets = recover_outlets(cl, radii, lumen, img, smooth_resample)
    outlets["mask"] = args.mask
    if outlets.get("review") and args.outlet_mask:
        alternative = sitk.ReadImage(args.outlet_mask)
        if alternative.IsSameImageGeometryAs(img):
            trial = recover_outlets(cl, radii, sitk.GetArrayFromImage(alternative) == 1, img, smooth_resample)
            if trial[-1]["applied"]:
                cl, radii, bif, outlets = trial
                outlets["mask"] = args.outlet_mask

    # 2) upright check from the anatomy: the trunk (aorta) must end superior to the bifurcation
    flipped = cl["trunk"][-1][2] < bif[2]
    if flipped and args.assume_upright:
        print("WARNING: --assume-upright, but the centerline test says the volume is upside down (trunk ends inferior to the bifurcation): NOT flipping; "
              "check this case (step 01 orientation, or a failed tree centerline)")
        flipped = False
    if flipped:
        print("anatomy is upside down (trunk ends inferior to the bifurcation): flipping the volume along z "
              "(assumes a z-direction / slice-order error in the header)")
        img = flip_z_content(img)
        msk = flip_z_content(msk)
        lumen = sitk.GetArrayFromImage(msk) == 1
        cl = {k: flip_z_points(img, v) for k, v in cl.items()}
        bif = flip_z_points(img, bif[None])[0]

    info = dict(bifurcation_mm=bif.tolist(), z_flipped=bool(flipped),
                original_orientation=sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(img_orig.GetDirection()))
    info["pelvic_outlets"] = outlets
    for name, v in cl.items():
        info[name] = dict(length_mm=float(len(v) - 1), start_mm=v[0].tolist(), tip_mm=v[-1].tolist(),
                          median_radius_mm=float(np.median(radii[name])))
        print(f"{name:5s}: {len(v) - 1:4d} mm, tip {v[-1].round(0)}, median lumen radius {np.median(radii[name]):.1f} mm")
    print(f"bifurcation: {bif.round(1)}")

    np.savez(os.path.join(args.out, "centerlines.npz"), bif=bif,
             **{k: v for k, v in cl.items()}, **{k + "_radius": v for k, v in radii.items()})
    write_vtp(os.path.join(args.out, "centerlines.vtp"), cl, radii)
    with open(os.path.join(args.out, "centerlines.json"), "w") as f:
        json.dump(info, f, indent=2)

    # centerline labels always live in the upright space, like the coordinates
    lab = rasterize_tubes(img, lumen.shape, cl, bif, args.tube_mm)
    out = sitk.GetImageFromArray(lab)
    out.CopyInformation(img)
    sitk.WriteImage(out, os.path.join(args.out, "centerline_labels.nii.gz"))

    if not args.no_save_oriented:
        sitk.WriteImage(img, os.path.join(args.out, "image_oriented.nii.gz"))
        sitk.WriteImage(msk, os.path.join(args.out, "mask_oriented.nii.gz"))
    else:
        same_grid = (not flipped and img.GetDirection() == img_orig.GetDirection() and img.GetOrigin() == img_orig.GetOrigin()
                     and img.GetSize() == img_orig.GetSize())
        if not same_grid:
            print("WARNING: the reoriented image/mask were not saved (--no-save-oriented), and the input is stored in a "
                  "different orientation than the upright space (" + ("z-flipped, " if flipped else "")
                  + f"{info['original_orientation']} vs LPS). The centerline coordinates, .vtp and centerline_labels.nii.gz "
                  "are in the upright space, so they may NOT align with the original image and mask.")
    if not args.no_marker:
        write_markers(args.out, args.tube_mm)
    if not args.no_renals:
        write_renals(args.out)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
