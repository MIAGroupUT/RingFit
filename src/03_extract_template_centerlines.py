"""
Step 03: template centerlines. Also stores a marker entry: the SHORT leg of the template and its tip (marker_branch_id 1 = left,
2 = right, marker_s = tip arc length in mm, marker_tip = tip position) and the two leg tips as balls 8 / 9 in centerline_labels.nii.gz.
The centerlines themselves are kept in full.
Y-shaped centerline extraction (trunk + two limbs) from a STRAIGHT bifurcated stent graft template mesh (.obj).
Template-side counterpart of extract_stent_landmarks.py: same branch logic, same output format.

Idea: the template is straight, so
  1. sample dense points on the mesh surface (struts may be hollow: only the surface points are used),
  2. rotate them into their PCA frame (long axis = grid z),
  3. build the enclosed inner volume (anisotropic dilation -> per-slice hole filling -> interior = filled minus structure),
  4. run exactly the same skeleton / Y / radius code as the image side on that volume,
  5. map the centerlines back into the ORIGINAL .obj coordinates.
The mesh itself is never modified or voxelized for later use; the voxel volume only serves the centerline extraction.

Outputs in <out>/<template name>/:
  centerlines.npz   trunk, left, right: (M,3) mm in the ORIGINAL template coordinates, 1 mm spacing, ordered away from
                    the bifurcation; *_radius: (M,) inner radius in mm along each branch; bif: (3,) bifurcation point
  centerlines.vtp   the same 3 polylines as VTK PolyData (load next to the .obj in ParaView / 3D Slicer)
  centerlines.json  lengths, bifurcation, tips, PCA frame (centre + axes) used internally
  template_inner.nii.gz, centerline_labels.nii.gz   QC volumes (enclosed interior of the stent; tubes) in the PCA-aligned frame (NOT the .obj frame):
                    1 trunk, 2 / 3 limbs, 4 bifurcation

Branch naming: "trunk" = branch with the largest median inner radius (same rule as the image side). A template has no
anatomical left/right: "left"/"right" are just the two limbs ordered deterministically (by tip x in the PCA frame), so
downstream registration must test both limb assignments.
Units: template coordinates are assumed to be mm (use --scale to convert).
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage as ndi

# module names starting with a digit cannot be used in an import statement
img_cl = importlib.import_module("04_extract_image_centerlines")
rasterize_tubes, write_vtp, y_centerlines = img_cl.rasterize_tubes, img_cl.write_vtp, img_cl.y_centerlines_skeleton   # a bare stent Y has no aorta / iliac labels: skeleton method
rasterize_markers, write_marker_vtp = img_cl.rasterize_markers, img_cl.write_marker_vtp

# ----------------------------------------------------------------------------- default paths (edit for quick runs)
# Used when the script is run without arguments; CLI flags (--obj/--out) override them.
from project_paths import TEMPLATE_DIR, TEMPLATE_CENTERLINES_DIR

OBJ_IN = str(TEMPLATE_DIR / "gore_RLT_26.obj")
OUT_DIR = str(TEMPLATE_CENTERLINES_DIR)


# ----------------------------------------------------------------------------- mesh -> points -> PCA frame
def load_vertices_faces(path, scale):
    mesh = trimesh.load(str(path), force="mesh", process=False)
    V = np.asarray(mesh.vertices, float) * scale
    F = np.asarray(mesh.faces, int)
    return V, F


def sample_surface(V, F, density_per_mm2=6.0, max_points=6_000_000, seed=0):
    """Deterministic area-proportional surface sampling (+ the vertices themselves)."""
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    dens = density_per_mm2
    if area.sum() * dens > max_points:
        dens = max_points / area.sum()
    rng = np.random.default_rng(seed)
    counts = np.floor(area * dens + rng.random(len(F))).astype(np.int64)
    ti = np.repeat(np.arange(len(F)), counts)
    u, v = rng.random(len(ti)), rng.random(len(ti))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = tri[ti, 0] + u[:, None] * (tri[ti, 1] - tri[ti, 0]) + v[:, None] * (tri[ti, 2] - tri[ti, 0])
    return np.concatenate([V, P])


def pca_frame(P):
    """Centre and axes (columns) ordered (minor, middle, major) -> grid (x, y, z); signs fixed by skewness."""
    c = P.mean(0)
    _, E = np.linalg.eigh(np.cov((P - c).T))  # ascending eigenvalues
    axes = E[:, ::-1].copy()                   # major, middle, minor
    for k in range(2):                         # deterministic sign: positive skew along the axis
        if np.sum(((P - c) @ axes[:, k]) ** 3) < 0:
            axes[:, k] *= -1
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    M = np.stack([axes[:, 1], axes[:, 2], axes[:, 0]], axis=1)  # grid x = middle, y = minor, z = major
    return c, M


# ----------------------------------------------------------------------------- inner volume
def inner_volume(G, voxel_mm, xy_close_mm, z_close_mm, bridge_mm=10.0, margin_mm=8.0):
    """G: (N,3) points in grid coordinates. Returns (sitk reference image, bool array zyx of the ENCLOSED interior).

    The structure is dilated (a little in-plane, more along the long axis so zig-zag rings / helical wire close up), and each
    slice perpendicular to the long axis is hole-filled. The interior = filled minus dilated structure, so two touching limbs
    stay separate (their walls lie between them) instead of fusing into one blob.
    """
    lo = G.min(0) - margin_mm
    hi = G.max(0) + margin_mm
    size = np.ceil((hi - lo) / voxel_mm).astype(int)  # x, y, z
    ref = sitk.Image([int(s) for s in size], sitk.sitkUInt8)
    ref.SetSpacing((voxel_mm,) * 3)
    ref.SetOrigin(tuple(lo))

    ijk = np.floor((G - lo) / voxel_mm).astype(int)
    occ = np.zeros(size[::-1], bool)
    occ[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = True

    hz, hxy = int(round(z_close_mm / voxel_mm)), max(1, int(round(xy_close_mm / voxel_mm)))
    zz, yy, xx = np.ogrid[-hz:hz + 1, -hxy:hxy + 1, -hxy:hxy + 1]
    se = (zz / max(hz, 1e-6)) ** 2 + (yy / hxy) ** 2 + (xx / hxy) ** 2 <= 1.0
    dil = ndi.binary_dilation(occ, se)
    interior = np.zeros_like(dil)
    for k in range(dil.shape[0]):
        interior[k] = ndi.binary_fill_holes(dil[k]) & ~dil[k]
    # bridge short axial gaps (e.g. between trunk and limb segments) with a z-only closing; it cannot merge side-by-side limbs
    hb = int(round(bridge_mm / voxel_mm))
    interior = ndi.binary_closing(interior, np.ones((2 * hb + 1, 1, 1), bool))
    # the axial smear can extend the interior past the real device ends: clip to the mesh's own extent along the long axis
    interior[:ijk[:, 2].min()] = False
    interior[ijk[:, 2].max() + 1:] = False
    return ref, interior


# ----------------------------------------------------------------------------- main
def process(obj_path, out_root, scale, voxel_mm, xy_close_mm, z_close_mm, bridge_mm, tube_mm, min_limb_mm=8.0):
    name = Path(obj_path).stem
    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    V, F = load_vertices_faces(obj_path, scale)
    ext = V.max(0) - V.min(0)
    print(f"{name}: {len(V)} vertices, {len(F)} faces, bbox extent {np.sort(ext)[::-1].round(1)} mm")
    if not (40 < ext.max() < 600):
        print("WARNING: the longest extent is outside 40-600 mm; check the units (--scale).")

    P = sample_surface(V, F)
    c, M = pca_frame(P)
    G = (P - c) @ M  # grid coordinates (x, y, z) = (middle, minor, major axis)
    ref, solid = inner_volume(G, voxel_mm, xy_close_mm, z_close_mm, bridge_mm)
    print(f"inner volume: {int(solid.sum() * voxel_mm ** 3 / 1000)} mL, grid {ref.GetSize()}")
    if solid.sum() < 100:
        raise RuntimeError("Inner volume is empty (struts not closed into rings): increase --xy-close-mm / --z-close-mm")

    # what did the interior reconstruction produce? (components along the long axis = grid z; only the largest is used)
    lab, n = ndi.label(solid, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    print(f"interior components: {n}")
    for k in np.argsort(-sizes)[:6]:
        zz = np.nonzero((lab == k + 1).any(axis=(1, 2)))[0]
        print(f"   #{k + 1}: {sizes[k] * voxel_mm ** 3 / 1000:.1f} mL, long-axis extent {zz.min() * voxel_mm:.0f}-{zz.max() * voxel_mm:.0f} mm "
              f"({(zz.max() - zz.min()) * voxel_mm:.0f} mm long)")
    try:
        cl, radii, bif = y_centerlines(solid, ref, min_limb_mm=min_limb_mm, work_mm=voxel_mm)  # no downsampling: limb gaps are only a few mm
    except RuntimeError as err:
        raise RuntimeError(f"{err}\nHints: (1) very short limbs (e.g. modular main bodies with short stumps): lower --min-limb-mm; "
                           f"(2) the interior is split into several pieces and the limb is in a discarded one (see the component list above): "
                           f"raise --bridge-mm / --z-close-mm / --xy-close-mm so the pieces connect.") from err
    radii = {k: v + xy_close_mm for k, v in radii.items()}  # the dilated wire band was excluded from the interior

    def back(Q):  # grid coordinates -> original template coordinates
        return Q @ M.T + c

    cl_obj = {k: back(v) for k, v in cl.items()}
    bif_obj = back(bif[None])[0]

    info = dict(template=name, bifurcation_mm=bif_obj.tolist(), pca_centre=c.tolist(), pca_axes_columns_xyz=M.tolist())
    for k, v in cl_obj.items():
        info[k] = dict(length_mm=float(len(v) - 1), start_mm=v[0].tolist(), tip_mm=v[-1].tolist(),
                       median_radius_mm=float(np.median(radii[k])))
        print(f"{k:5s}: {len(v) - 1:4d} mm, median inner radius {np.median(radii[k]):.1f} mm")
    print(f"bifurcation (obj coordinates): {bif_obj.round(1)}")

    # marker of the template: the SHORT leg is the one a limb extension gets docked into; its tip is where the main body leg ends
    lens = {k: len(cl_obj[k]) - 1 for k in ("left", "right")}
    marker = {}
    if abs(lens["left"] - lens["right"]) >= 5:
        short = min(lens, key=lens.get)
        marker = dict(marker_branch_id=np.array(1.0 if short == "left" else 2.0), marker_s=np.array(float(lens[short])), marker_tip=cl_obj[short][-1])
        info["marker"] = dict(short_leg=short, tip_arc_mm=float(lens[short]), tip_mm=cl_obj[short][-1].tolist())
        print(f"marker: short leg = {short} ({lens[short]} mm), tip {cl_obj[short][-1].round(1)}")
    else:
        print("marker: the two legs are (almost) equally long, no short leg -> no marker")
    np.savez(out_dir / "centerlines.npz", bif=bif_obj, **cl_obj, **{k + "_radius": v for k, v in radii.items()}, **marker)
    write_vtp(str(out_dir / "centerlines.vtp"), cl_obj, radii)
    with open(out_dir / "centerlines.json", "w") as f:
        json.dump(info, f, indent=2)

    filled = sitk.GetImageFromArray(solid.astype(np.uint8))
    filled.CopyInformation(ref)
    sitk.WriteImage(filled, str(out_dir / "template_inner.nii.gz"))
    lab = rasterize_tubes(ref, solid.shape, cl, bif, tube_mm)
    # leg tips as balls like the bifurcation: label 8 = tip of the SHORT leg, 9 = tip of the LONG leg (left = 8, right = 9 if equal)
    order = sorted(("left", "right"), key=lambda k: len(cl[k]))
    lab = rasterize_markers(ref, solid.shape, lab, [(8, cl[order[0]][-1]), (9, cl[order[1]][-1])], tube_mm)
    write_marker_vtp(str(out_dir / "markers.vtp"), [(8, back(cl[order[0]][-1][None])[0]), (9, back(cl[order[1]][-1][None])[0])])
    out = sitk.GetImageFromArray(lab)
    out.CopyInformation(ref)
    sitk.WriteImage(out, str(out_dir / "centerline_labels.nii.gz"))
    print(f"saved to {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obj", default=OBJ_IN, help="template .obj file; pass a directory to process all *.obj in it")
    ap.add_argument("--out", default=OUT_DIR, help="output root directory (one sub-folder per template)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply coordinates to get mm")
    ap.add_argument("--voxel-mm", type=float, default=0.75, help="voxel size of the internal inner volume")
    ap.add_argument("--xy-close-mm", type=float, default=1.5,
                    help="in-plane dilation radius used to close gaps between struts into rings")
    ap.add_argument("--z-close-mm", type=float, default=6.0,
                    help="axial dilation radius, so zig-zag rings / helical wire cover the full circumference of each slice")
    ap.add_argument("--bridge-mm", type=float, default=10.0,
                    help="axial gaps up to 2x this between interior segments (trunk -> limbs) are bridged")
    ap.add_argument("--min-limb-mm", type=float, default=8.0,
                    help="shortest third branch (limb) accepted as a branch of the Y; lower it for devices with short limb stumps")
    ap.add_argument("--tube-mm", type=float, default=1.2, help="radius of the QC tubes")
    args = ap.parse_args()

    p = Path(args.obj)
    files = sorted(p.glob("*.obj")) if p.is_dir() else [p]
    for fpath in files:
        process(fpath, args.out, args.scale, args.voxel_mm, args.xy_close_mm, args.z_close_mm, args.bridge_mm, args.tube_mm, args.min_limb_mm)


if __name__ == "__main__":
    main()
