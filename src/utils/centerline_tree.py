"""Seedless centerline of a vessel tree from a binary lumen mask. numpy + scipy only: no VTK, no VMTK, no mesh.

    python centerline.py lumen_mask.nii.gz --out centerline.json --png preview.png

How it works (all on a coarse working grid, 1.5 mm by default, so it takes about a second):
  1. crop to the mask, fill holes, keep the largest connected piece (what was dropped is reported);
  2. Euclidean distance transform = the local vessel radius;
  3. ONE Dijkstra from an automatically chosen root (the widest point of the top slab) with a cost that is cheapest
     in the vessel middle, so shortest paths hug the centerline (the TEASAR idea);
  4. branches are found one by one: the farthest voxel not yet covered is traced back to the tree and a tube around
     its path is blanked. A candidate counts only if it is long enough AND sticks out beyond the wall of the vessel
     it hangs on, which rejects bumps in a wide sac but keeps short renal arteries;
  5. the result is a tree (nodes = root, junctions, tips; edges = vessel segments), each edge smoothed and
     resampled every millimetre with its ends pinned to the junctions, with a radius per point;
  6. rule-based labels (aorta, renals, visceral, common / external / internal iliac, left / right) and landmarks
     (aortic bifurcation, renal origins, iliac bifurcations) plus the distance from the aortic bifurcation.

The labels are heuristics: they say nothing when the geometry is not clear, and only describe what the mask contains.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull, cKDTree

DEFAULTS = dict(work_mm=1.5, min_branch_mm=10.0, min_protrusion_mm=8.0, smooth_mm=4.0, step_mm=1.0, blank_mm=3.0,
                trunk_margin_mm=12.0)      # trunk_margin_mm: no side branches from the lowest renal origin (minus this) down to the aortic bifurcation; <0 = off


# ---------------------------------------------------------------------------------------------------------------
# preparation
# ---------------------------------------------------------------------------------------------------------------
def _crop(mask, pad=2):
    spans = [np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != a))) for a in range(3)]
    if any(len(s) == 0 for s in spans):
        raise ValueError("The mask is empty.")
    lo = np.array([max(0, s[0] - pad) for s in spans])
    hi = np.array([min(mask.shape[a], spans[a][-1] + 1 + pad) for a in range(3)])
    return mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], lo


def _pool(mask, f):
    """Block-wise 'any' down-sampling: thin vessels survive (majority voting would erase a 3 mm renal artery)."""
    pad = [(-n) % k for n, k in zip(mask.shape, f)]
    m = np.pad(mask, [(0, p) for p in pad])
    n = m.shape
    return m.reshape(n[0] // f[0], f[0], n[1] // f[1], f[1], n[2] // f[2], f[2]).any(axis=(1, 3, 5))


def _bridge_gaps(work, h, max_gap_mm=8.0, min_voxels=20, max_pieces=12):
    """Join fragments that a small break in the segmentation has cut off, by a straight bridge to the nearest voxel.

    Every fragment of at least `min_voxels` whose nearest voxel on the main vessel is within `max_gap_mm` is joined to it
    (a thin branch such as a renal artery is as worth reconnecting as a big piece; a stray blob that gets joined is
    rejected later because it is neither long enough nor sticks out). Costs milliseconds, unlike a morphological closing.
    Returns the (possibly bridged) mask and the widest gap bridged in mm (0 = nothing was done).
    """
    labels, count = ndi.label(work, structure=np.ones((3, 3, 3)))
    if count < 2:
        return work, 0.0
    sizes = np.bincount(labels.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    work = work.copy()
    main = np.argwhere(labels == order[0] + 1)
    widest = 0.0
    for piece in order[1:1 + max_pieces]:
        if sizes[piece] < min_voxels:
            break
        points = np.argwhere(labels == piece + 1)
        gap, nearest = cKDTree(main * h).query(points * h)
        j = int(np.argmin(gap))
        if gap[j] > max_gap_mm:
            continue
        a, b = points[j], main[nearest[j]]
        steps = int(np.max(np.abs(b - a))) + 1                  # one voxel per step: the bridge is 26-connected
        line = np.rint(a + (b - a) * np.linspace(0.0, 1.0, steps + 1)[:, None]).astype(int)
        work[tuple(line.T)] = True
        main = np.vstack([main, points])
        widest = max(widest, float(gap[j]))
    return work, widest


def _graph(idx, shape, h, penalty):
    """26-neighbour graph over the mask voxels; a step costs its length times the mean penalty at its ends."""
    vid = np.full(shape, -1, dtype=np.int64)
    vid[tuple(idx.T)] = np.arange(len(idx))
    rows, cols, weights = [], [], []
    for d in (np.array((a, b, c)) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)):
        nb = idx + d
        ok = np.all((nb >= 0) & (nb < shape), axis=1)
        other = vid[tuple(nb[ok].T)]
        src = np.flatnonzero(ok)[other >= 0]
        dst = other[other >= 0]
        w = float(np.linalg.norm(d * h)) * 0.5 * (penalty[src] + penalty[dst])
        rows += [src, dst]; cols += [dst, src]; weights += [w, w]
    n = len(idx)
    return csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _smooth_edge(points, step, sigma_mm, pin_mm=6.0):
    """Resample a voxel path every `step` mm, smooth it, pin its ends and resample again (even spacing)."""
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if d[-1] < 1e-6:
        return points[:1].copy()
    n = max(2, int(round(d[-1] / step)) + 1)
    s = np.linspace(0, d[-1], n)
    q = np.stack([np.interp(s, d, points[:, a]) for a in range(3)], axis=1)
    if n >= 5:
        spacing = d[-1] / (n - 1)
        smooth = ndi.gaussian_filter1d(q, max(0.5, sigma_mm / spacing), axis=0, mode="nearest")
        k = min(n // 2, max(1, int(pin_mm / spacing)))
        fade = 1.0 - np.arange(k) / k
        smooth[:k] += (q[0] - smooth[0]) * fade[:, None]
        smooth[-k:] += (q[-1] - smooth[-1]) * fade[::-1][:, None]
        q = smooth
    d2 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    n2 = max(2, int(round(d2[-1] / step)) + 1)
    s2 = np.linspace(0, d2[-1], n2)
    return np.stack([np.interp(s2, d2, q[:, a]) for a in range(3)], axis=1)


# ---------------------------------------------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------------------------------------------
def extract_centerline(mask, affine, world="RAS", **options):
    """Centerline tree of the binary `mask` (voxel-to-world `affine`, world axes RAS or LPS, millimetres)."""
    opt = {**DEFAULTS, **options}
    started = time.perf_counter()
    affine = np.asarray(affine, dtype=float)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    sub, lo = _crop(np.asarray(mask) > 0)
    factor = tuple(int(max(1, round(opt["work_mm"] / s))) for s in spacing)
    work = ndi.binary_fill_holes(_pool(sub, factor))
    work, bridged_mm = _bridge_gaps(work, spacing * np.array(factor))
    labels, count = ndi.label(work, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    work = labels == (int(np.argmax(sizes)) + 1)
    h = spacing * np.array(factor)                      # size of a working voxel, mm
    voxel_ml = float(np.prod(h)) / 1000.0
    dropped = [round(float(s) * voxel_ml, 2) for s in sorted(sizes, reverse=True)[1:6]]
    edt = ndi.distance_transform_edt(work, sampling=h)
    idx = np.argwhere(work)
    n = len(idx)
    pos = idx * h
    radius = np.maximum(edt[tuple(idx.T)] - 0.5 * float(h.min()), 0.0)
    timing = {"prepare_s": time.perf_counter() - started}

    # root: widest point of the top slab (top = most superior world z), no seed needed
    original = lo + idx * np.array(factor) + (np.array(factor) - 1) / 2.0
    height = original @ affine[2, :3] + affine[2, 3]
    top = np.flatnonzero(height >= height.max() - 8.0)
    bottom = np.flatnonzero(height <= height.min() + 8.0)
    # The aorta is wider than the iliac / femoral arteries. If the wide end is at the LOW end the mask is stored upside
    # down (a flipped z axis, as in the legacy exports): root it there and treat "up" as the other way round.
    upside_down = bool(radius[bottom].max() > 1.25 * radius[top].max())
    slab = bottom if upside_down else top
    root = int(slab[np.argmax(radius[slab])])

    t = time.perf_counter()
    emax = float(edt.max())
    penalty = 1.0 + 100.0 * (1.0 - edt[tuple(idx.T)] / emax) ** 4
    graph = _graph(idx, work.shape, h, penalty)
    timing["graph_s"] = time.perf_counter() - t
    t = time.perf_counter()
    dist, pred = dijkstra(graph, directed=True, indices=root, return_predecessors=True)
    timing["dijkstra_s"] = time.perf_counter() - t

    t = time.perf_counter()
    tree = cKDTree(pos)
    covered = np.zeros(n, dtype=bool)
    on_tree = np.zeros(n, dtype=bool)
    on_tree[root] = True
    tube_pos, tube_radius = pos[[root]], radius[[root]]      # the tubes (centre, radius) accepted so far
    for _ in range(600):
        candidates = np.where(covered, -1.0, dist)
        tip = int(np.argmax(candidates))
        if candidates[tip] <= 0:
            break
        path, v = [tip], tip
        while not on_tree[v]:
            v = int(pred[v]); path.append(v)
        attach = path[-1]
        length = float(np.linalg.norm(np.diff(pos[path], axis=0), axis=1).sum())
        # how far the tip lies outside EVERY accepted tube: ~0 for a bump on a wide sac wall, large for a real branch
        sticks_out = float(np.min(np.linalg.norm(tube_pos - pos[tip], axis=1) - tube_radius))
        hits = tree.query_ball_point(pos[path], r=radius[path] + opt["blank_mm"])
        covered[np.unique(np.concatenate([np.asarray(x, dtype=np.int64) for x in hits]))] = True
        if length >= opt["min_branch_mm"] and sticks_out >= opt["min_protrusion_mm"]:
            on_tree[path] = True
            tube_pos, tube_radius = np.vstack([tube_pos, pos[path]]), np.r_[tube_radius, radius[path]]
    timing["branches_s"] = time.perf_counter() - t

    # tree structure from the shortest-path tree restricted to the accepted voxels
    members = np.flatnonzero(on_tree)
    children = np.zeros(n, dtype=np.int32)
    for v in members:
        if v != root:
            children[pred[v]] += 1
    is_node = on_tree & ((children != 1) | (np.arange(n) == root))
    node_ids = {int(v): i for i, v in enumerate([root] + [int(v) for v in np.flatnonzero(is_node) if v != root])}
    to_world = lambda p: (lo + (p / h) * np.array(factor) + (np.array(factor) - 1) / 2.0) @ affine[:3, :3].T + affine[:3, 3]
    edges = []
    for v, node in node_ids.items():
        if v == root:
            continue
        chain, u = [v], int(pred[v])
        while u not in node_ids:
            chain.append(u); u = int(pred[u])
        chain.append(u)
        chain = chain[::-1]
        smooth = _smooth_edge(pos[chain], opt["step_mm"], opt["smooth_mm"])
        r = ndi.map_coordinates(edt, (smooth / h).T, order=1, mode="nearest") - 0.5 * float(h.min())
        points = to_world(smooth)
        edges.append({"id": len(edges), "from": node_ids[u], "to": node, "points": points, "radius_mm": np.maximum(r, 0.0),
                      "length_mm": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())})
    xyz = {node_ids[root]: to_world(pos[root][None])[0]}
    for e in edges:
        xyz[e["to"]] = e["points"][-1]
        xyz.setdefault(e["from"], e["points"][0])
    out_degree = defaultdict(int)
    for e in edges:
        out_degree[e["from"]] += 1
    nodes = [{"id": i, "xyz": xyz[i], "kind": "root" if i == 0 else ("tip" if out_degree[i] == 0 else "junction")} for i in sorted(xyz)]
    result = {"version": 1, "world": world, "flip_z": upside_down, "nodes": nodes, "edges": edges, "landmarks": {},
              "params": {k: opt[k] for k in DEFAULTS},
              "stats": {"work_voxels": int(n), "work_voxel_mm": [round(float(x), 2) for x in h], "dropped_components_ml": dropped, "gap_bridged_mm": bridged_mm,
                        "mask_ml": round(float(work.sum()) * voxel_ml, 1), "timing": timing}}
    sub_affine = affine.copy()
    sub_affine[:3, 3] = (affine @ np.r_[lo, 1.0])[:3]
    cap_edges = _prune_proximal_caps(result, sub, sub_affine)
    result["stats"]["pruned_cap_edges"] = cap_edges
    label_tree(result)
    if _unfuse_limbs(result, sub, lo, affine):
        label_tree(result)
    pruned = _prune_trunk(result, opt["trunk_margin_mm"])
    if pruned:
        label_tree(result)                      # the tree changed: names, landmarks and distances are redone on the clean one
    result["stats"]["pruned_trunk_edges"] = pruned
    result.pop("_bif", None)
    timing["total_s"] = time.perf_counter() - started
    return result


# ---------------------------------------------------------------------------------------------------------------
# labels and landmarks (rules on the tree; they stay silent where the geometry is not clear)
# ---------------------------------------------------------------------------------------------------------------
def _remove_edges(tree, doomed):
    """Remove rejected subtrees and reconnect degree-two junctions before relabelling."""
    tree["edges"] = [e for e in tree["edges"] if e["id"] not in doomed]
    while True:
        incoming, outgoing = defaultdict(list), defaultdict(list)
        for e in tree["edges"]:
            incoming[e["to"]].append(e); outgoing[e["from"]].append(e)
        node = next((n for n in incoming if len(incoming[n]) == 1 and len(outgoing[n]) == 1), None)
        if node is None:
            break
        a, b = incoming[node][0], outgoing[node][0]
        a["points"] = np.vstack([a["points"], np.asarray(b["points"])[1:]])
        a["radius_mm"] = np.r_[a["radius_mm"], np.asarray(b["radius_mm"])[1:]]
        a["to"] = b["to"]
        a["length_mm"] = float(np.linalg.norm(np.diff(a["points"], axis=0), axis=1).sum())
        tree["edges"] = [e for e in tree["edges"] if e["id"] != b["id"]]
    used = {e[k] for e in tree["edges"] for k in ("from", "to")}
    degree = defaultdict(int)
    for e in tree["edges"]:
        degree[e["from"]] += 1
    tree["nodes"] = [n for n in tree["nodes"] if n["id"] in used]
    for n in tree["nodes"]:
        n["kind"] = "root" if n["id"] == 0 else ("junction" if degree[n["id"]] else "tip")


def _prune_proximal_caps(tree, mask=None, affine=None):
    """Reject paths to the cropped aortic cap that stay inside the proximal aortic tube.

    The root lies a few mm below the crop. EDT radii shrink near that cap, so an
    extra path to its rim can pass the branch protrusion test. Use the radius of
    the aorta away from the cap, before a rim spur can steal a renal/visceral label.
    Genuine vessels extending outside that tube are retained.
    """
    edges = {e["id"]: e for e in tree["edges"]}
    kids = defaultdict(list)
    for e in edges.values():
        kids[e["from"]].append(e["id"])
    if not kids[0]:
        return 0
    cache = {}
    def size(i):
        if i not in cache:
            cache[i] = edges[i]["length_mm"] + sum(size(c) for c in kids[edges[i]["to"]])
        return cache[i]
    def below(i):
        return [i] + [d for c in kids[edges[i]["to"]] for d in below(c)]
    chain, side_branches, node, arc = [], [], 0, 0.0
    while kids[node] and arc <= 45.0:
        main = max(kids[node], key=size)
        if arc <= 25.0:
            side_branches += [c for c in kids[node] if c != main]
        chain.append(main); arc += edges[main]["length_mm"]; node = edges[main]["to"]
    pts = np.vstack([np.asarray(edges[i]["points"])[int(k > 0):] for k, i in enumerate(chain)])
    radii = np.concatenate([np.asarray(edges[i]["radius_mm"])[int(k > 0):] for k, i in enumerate(chain)])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    body = (arc >= 8.0) & (arc <= 40.0)
    if body.sum() < 3:
        return 0
    centre, axis = _fit_line(pts[body])
    radius = float(np.percentile(radii[body], 75)) + 2.0
    footprint = None
    if mask is not None and affine is not None:
        ref = np.eye(3)[int(np.argmin(np.abs(axis)))]
        u = np.cross(axis, ref); u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        origin = pts[int(np.argmin(np.abs(arc - 4.0)))]
        half = float(np.ceil(max(30.0, radius * 2)))
        plane = sample_section(mask, np.linalg.inv(affine), origin, u, v, half, step=1.0).astype(bool)
        plane = _region_at_centre(plane, plane.shape[0] // 2)
        if plane is not None:
            footprint = ndi.binary_dilation(_debranch(plane, (plane.shape[0] // 2,) * 2), iterations=2)
    up = -1.0 if tree.get("flip_z") else 1.0
    doomed = set()
    for child in side_branches:
        ids = below(child)
        p = np.vstack([edges[i]["points"] for i in ids])
        radial = np.linalg.norm(np.cross(p - centre, axis), axis=1)
        in_cap = radial.max() <= radius and np.min(p[:, 2] * up) >= pts[0, 2] * up - 20.0
        # A flared/oblique crop can be wider than the cylinder fitted below it.
        # Check the actual de-branched proximal mask footprint as well. Only
        # short, upward-ending cap paths qualify; descending renals do not.
        if not in_cap and footprint is not None and sum(edges[i]["length_mm"] for i in ids) <= 40.0:
            ends = [edges[i]["points"][-1] for i in ids if not kids[edges[i]["to"]]]
            upward = all(q[2] * up >= pts[0, 2] * up - 4.0 for q in ends)
            xy = np.stack([(p - origin) @ v + half, (p - origin) @ u + half])
            supported = ndi.map_coordinates(footprint.astype(np.uint8), xy, order=0, mode="constant", cval=0)
            in_cap = upward and bool(np.all(supported))
        if in_cap:
            doomed.update(ids)
    if doomed:
        _remove_edges(tree, doomed)
    return len(doomed)


def _fit_line(points):
    centre = points.mean(axis=0)
    direction = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    return centre, direction / np.linalg.norm(direction)


def _lines_apex(c1, u1, c2, u2, min_sin2=0.03):
    """Where two axes (nearly) cross: the midpoint of their closest approach; None if they are almost parallel."""
    w = c1 - c2
    b, d, e = float(u1 @ u2), float(u1 @ w), float(u2 @ w)
    den = 1.0 - b * b
    if den < min_sin2:
        return None
    t1, t2 = (b * e - d) / den, (e - b * d) / den
    return 0.5 * ((c1 + t1 * u1) + (c2 + t2 * u2))


def _section_halves(point, tangent, mask, lo, inverse, grid):
    """Cut the lumen at `point` perpendicular to `tangent`; if it is a fused double barrel return (elongation, centres in 3D)."""
    u = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent))])
    u /= np.linalg.norm(u)
    v = np.cross(tangent, u)
    X = point + grid[:, None, None] * u + grid[None, :, None] * v
    index = (X.reshape(-1, 3) @ inverse[:3, :3].T + inverse[:3, 3]) - lo
    plane = ndi.map_coordinates(mask.astype(np.uint8), index.T, order=0, mode="constant", cval=0).reshape(len(grid), len(grid)) > 0
    regions, _ = ndi.label(plane)
    centre = len(grid) // 2
    wanted = regions[centre, centre] or (np.bincount(regions[regions > 0]).argmax() if (regions > 0).any() else 0)
    if not wanted:
        return None
    ys, xs = np.nonzero(regions == wanted)
    if len(xs) < 30:
        return None
    pixels = np.stack([grid[ys], grid[xs]], axis=1)          # (along u, along v): rows of the plane run along u
    mean = pixels.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((pixels - mean).T))
    along = (pixels - mean) @ vectors[:, 1]
    centres = np.array([pixels[np.argmin(along)], pixels[np.argmax(along)]], dtype=float)
    for _ in range(8):
        assign = np.linalg.norm(pixels[:, None, :] - centres[None], axis=2).argmin(axis=1)
        if (assign == 0).all() or (assign == 1).all():
            return None
        centres = np.array([pixels[assign == 0].mean(axis=0), pixels[assign == 1].mean(axis=0)])
    share = min((assign == 0).mean(), (assign == 1).mean())
    world = point + centres[:, 0:1] * u + centres[:, 1:2] * v
    return float(np.sqrt(values[1] / max(values[0], 1e-6))), world, float(np.linalg.norm(world[0] - world[1])), share


def _unfuse_limbs(tree, mask, lo, affine, step=1.0, min_run=6):
    """Where the two limbs of a stent graft lie flush against each other, the lumen mask is one flattened blob.

    Its medial line runs down the middle (inside the shared wall) and the shortest paths of BOTH limbs follow it, with spurs
    toward the barrel ends. For every limb the cross-sections are tested from the flow divider downwards; while one is a fused
    double barrel (elongated, two halves of similar size, centres well apart) the limb is moved to its own barrel centre and the
    spurs hanging off the fused stretch are removed. Returns True if the tree changed (labels must be redone).
    """
    info = tree.pop("_bif", None)
    if not info or info.get("moved"):       # moved: the bifurcation was placed below a spur, so these limbs do not start at the flow divider
        return False
    edges = {e["id"]: e for e in tree["edges"]}
    kids = defaultdict(list)
    for e in tree["edges"]:
        kids[e["from"]].append(e["id"])
    sub_cache = {}

    def subtree(eid):
        if eid not in sub_cache:
            sub_cache[eid] = edges[eid]["length_mm"] + sum(subtree(c) for c in kids[edges[eid]["to"]])
        return sub_cache[eid]

    def below(eid):
        return [eid] + [d for c in kids[edges[eid]["to"]] for d in below(c)]

    inverse = np.linalg.inv(np.asarray(affine, dtype=float))
    grid = np.arange(-24.0, 24.0 + 1e-6, step)
    runs = []
    for limb in info["limbs"]:
        chain = [limb]
        while kids[edges[chain[-1]]["to"]] and len(chain) < 12:
            chain.append(max(kids[edges[chain[-1]]["to"]], key=subtree))
        pts = np.vstack([np.asarray(edges[chain[0]]["points"])] + [np.asarray(edges[i]["points"])[1:] for i in chain[1:]])
        owner = np.concatenate([[chain[0]] * len(edges[chain[0]]["points"])] + [[i] * (len(edges[i]["points"]) - 1) for i in chain[1:]])
        local = np.concatenate([np.arange(len(edges[chain[0]]["points"]))] + [np.arange(1, len(edges[i]["points"])) for i in chain[1:]])
        tangent = pts[np.minimum(np.arange(len(pts)) + 2, len(pts) - 1)] - pts[np.maximum(np.arange(len(pts)) - 2, 0)]
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
        halves, quiet = [], 0
        for k in range(len(pts)):
            result = _section_halves(pts[k], tangent[k], mask, lo, inverse, grid)
            fused = result is not None and result[0] >= 1.5 and result[2] >= 6.0 and result[3] >= 0.25
            if fused:
                halves.append((k, result[1])); quiet = 0
            else:
                quiet += 1
                if quiet >= 3:
                    break
        halves = [h for h in halves]
        if len(halves) < min_run:
            return False
        runs.append({"limb": limb, "chain": chain, "pts": pts, "owner": owner, "local": local, "halves": halves, "end": halves[-1][0] + 1})
    if len(runs) != 2:
        return False
    nodes = {n["id"]: n for n in tree["nodes"]}
    a_pts = np.mean([h[1].mean(axis=0) for h in runs[0]["halves"][:5]], axis=0)
    b_pts = np.mean([h[1].mean(axis=0) for h in runs[1]["halves"][:5]], axis=0)
    ref = np.asarray(runs[1]["pts"])[min(len(runs[1]["pts"]) - 1, runs[1]["end"] + 30)] - np.asarray(runs[0]["pts"])[min(len(runs[0]["pts"]) - 1, runs[0]["end"] + 30)]
    ref /= np.linalg.norm(ref) + 1e-9
    next_edge = max(edges) + 1
    next_node = max(nodes) + 1
    doomed, added, new_nodes = set(), [], {}
    start_xyz = np.asarray(nodes[info["node"]]["xyz"])
    for number, run in enumerate(runs):
        barrel = []
        for _, world in run["halves"]:
            ordered = world if (world[1] - world[0]) @ ref >= 0 else world[::-1]
            barrel.append(ordered[number])
        barrel = ndi.gaussian_filter1d(np.asarray(barrel), 2.5, axis=0, mode="nearest")
        end = min(run["end"], len(run["pts"]) - 1)
        tail_start = run["pts"][end]
        line = _smooth_edge(np.vstack([start_xyz[None], barrel, tail_start[None]]), step, 3.0)
        # the part of the chain after the fused stretch stays: it hangs on a new node at the end of the new line
        owner_edge = edges[int(run["owner"][end])]
        q = int(run["local"][end])
        remainder = {"id": next_edge, "from": next_node, "to": owner_edge["to"],
                     "points": np.asarray(owner_edge["points"])[q:], "radius_mm": np.asarray(owner_edge["radius_mm"])[q:]}
        if len(remainder["points"]) < 2:
            remainder["points"] = np.vstack([remainder["points"], remainder["points"][-1:] + 1e-3])
            remainder["radius_mm"] = np.r_[remainder["radius_mm"], remainder["radius_mm"][-1:]]
        remainder["length_mm"] = float(np.linalg.norm(np.diff(remainder["points"], axis=0), axis=1).sum())
        for eid in run["chain"]:
            if eid != int(run["owner"][end]) and run["chain"].index(eid) > run["chain"].index(int(run["owner"][end])):
                continue                                    # downstream edges keep hanging on the remainder's end node
            doomed.add(eid)
        fused_edges = run["chain"][:run["chain"].index(int(run["owner"][end])) + 1]
        for eid in fused_edges[:-1]:                        # spurs on the fused stretch go with it. Not the branches at the END of the
            for child in kids[edges[eid]["to"]]:            # last fused edge: they come after the stretch (internal / external iliac)
                if child not in run["chain"]:
                    doomed.update(below(child))
        limb = edges[run["limb"]]
        radius_first = np.asarray(limb["radius_mm"])
        t_new = np.linspace(0, 1, len(line))
        added.append({"id": run["limb"], "from": info["node"], "to": next_node, "points": line,
                      "radius_mm": np.interp(t_new, np.linspace(0, 1, len(radius_first)), radius_first),
                      "length_mm": float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()), "flush": len(line)})
        added.append(remainder)
        new_nodes[next_node] = {"id": next_node, "kind": "junction", "xyz": line[-1]}
        next_edge += 1
        next_node += 1
    keep = [e for e in tree["edges"] if e["id"] not in doomed]
    tree["edges"] = keep + added
    used = {tree["edges"][0]["from"]} | {e["from"] for e in tree["edges"]} | {e["to"] for e in tree["edges"]}
    tree["nodes"] = [n for n in tree["nodes"] if n["id"] in used] + list(new_nodes.values())
    leaving = defaultdict(int)
    for e in tree["edges"]:
        leaving[e["from"]] += 1
    for n in tree["nodes"]:
        n["kind"] = "root" if n["id"] == 0 else ("tip" if leaving[n["id"]] == 0 else "junction")
    return True


def _prune_trunk(tree, margin_mm):
    """Prior: between the renal arteries and the aortic bifurcation the aorta is ONE line without side branches.

    Bumps of the (often eccentric) sac lumen get picked up as "branches" and can even leave through the thrombus. Every side
    edge hanging on the labelled aorta below the lowest renal origin (minus margin_mm, since the left renal can leave a
    little lower than the right one) is removed with everything below it, and the two trunk edges on either side of the
    junction are merged into one. Renal arteries and iliac limbs are never touched. Needs the landmarks (so: needs
    label_tree to have run); does nothing when the renals or the bifurcation were not found. Returns the number removed.
    """
    lm = tree.get("landmarks", {})
    if margin_mm is None or margin_mm < 0 or "aortic_bifurcation" not in lm or "lowest_renal_origin" not in lm:
        return 0
    edges = {e["id"]: e for e in tree["edges"]}
    trunk = [e for e in tree["edges"] if e["label"] == "aorta" and e["arc_from_bifurcation_mm"] is not None]
    if not trunk:
        return 0
    pts = np.vstack([np.asarray(e["points"]) for e in trunk])
    arc = np.concatenate([np.asarray(e["arc_from_bifurcation_mm"], dtype=float) for e in trunk])
    renal_arc = float(arc[int(np.argmin(np.linalg.norm(pts - np.asarray(lm["lowest_renal_origin"]), axis=1)))])
    limit = renal_arc - margin_mm
    kids = defaultdict(list)
    for e in tree["edges"]:
        kids[e["from"]].append(e["id"])
    protected = lambda label: label is not None and (label.startswith("renal") or "iliac" in label)

    def below(eid):
        return [eid] + [d for c in kids[edges[eid]["to"]] for d in below(c)]

    from scipy.spatial import cKDTree
    trunk_tree = cKDTree(pts)
    minor = lambda label: label in (None, "branch", "thrombus_channel")
    renal = lambda label: label is not None and label.startswith("renal")
    # The main renal of each side (the one nearest to its landmark) is never cut as a whole. Anything else that is unnamed or
    # called "renal" (accessory renals, lobes of the sac) goes if it runs down through the window instead of out to the kidney.
    main_renal = set()
    for side in ("left", "right"):
        origin = lm.get(f"renal_origin_{side}")
        found = [(float(np.linalg.norm(np.asarray(edges[c]["points"])[0] - np.asarray(origin))), c)
                 for e in trunk for c in kids[e["to"]] if edges[c]["label"] == f"renal_{side}"] if origin is not None else []
        if found:
            main_renal.add(min(found)[1])

    def runs_down_the_window(c):
        ids = below(c)
        if any(not (minor(edges[d]["label"]) or renal(edges[d]["label"])) for d in ids) or main_renal & set(ids):
            return False
        p = np.vstack([np.asarray(edges[d]["points"]) for d in ids])
        a = arc[trunk_tree.query(p)[1]]
        return float(np.mean((a > -20.0) & (a < limit))) >= 0.6 and float(np.ptp(a)) >= 15.0

    doomed = set()

    def visit(c, node_arc=None):
        """node_arc is given for an edge that leaves the trunk: attached inside the window means it goes, whatever it is."""
        if edges[c]["label"] == "aorta":
            return
        if node_arc is not None and node_arc < limit and not any(protected(edges[d]["label"]) for d in below(c)):
            doomed.update(below(c)); return
        if runs_down_the_window(c):
            doomed.update(below(c)); return
        for k in kids[edges[c]["to"]]:
            visit(k)

    for e in trunk:
        for c in kids[e["to"]]:
            visit(c, float(e["arc_from_bifurcation_mm"][-1]))
    merge_at = {edges[d]["from"] for d in doomed if edges[d]["from"] not in {edges[x]["to"] for x in doomed}}
    if not doomed:
        return 0
    tree["edges"] = [e for e in tree["edges"] if e["id"] not in doomed]
    for node in merge_at:                                   # one edge in, one edge out: join them
        into = [e for e in tree["edges"] if e["to"] == node]
        out = [e for e in tree["edges"] if e["from"] == node]
        if len(into) != 1 or len(out) != 1:
            continue
        a, b = into[0], out[0]
        a["points"] = np.vstack([np.asarray(a["points"]), np.asarray(b["points"])[1:]])
        a["radius_mm"] = np.r_[np.asarray(a["radius_mm"]), np.asarray(b["radius_mm"])[1:]]
        a["length_mm"] = float(np.linalg.norm(np.diff(a["points"], axis=0), axis=1).sum())
        a["to"] = b["to"]
        tree["edges"].remove(b)
    used = {tree["edges"][0]["from"]} | {e["from"] for e in tree["edges"]} | {e["to"] for e in tree["edges"]}
    tree["nodes"] = [n for n in tree["nodes"] if n["id"] in used]
    leaving = defaultdict(int)
    for e in tree["edges"]:
        leaving[e["from"]] += 1
    for n in tree["nodes"]:
        n["kind"] = "root" if n["id"] == 0 else ("tip" if leaving[n["id"]] == 0 else "junction")
    return len(doomed)


def _project(points, arc, target):
    """Project `target` onto a polyline's axis, extended past its ends: (arc length at the projection, the point)."""
    k = int(np.argmin(np.linalg.norm(points - target, axis=1)))
    a, b = points[max(k - 3, 0)], points[min(k + 3, len(points) - 1)]
    tangent = (b - a) / (np.linalg.norm(b - a) + 1e-9)
    along = float((target - points[k]) @ tangent)
    return float(arc[k] + along), points[k] + tangent * along


def label_tree(tree):
    """Name the edges and find landmarks. A bifurcation is placed where the axes of its two daughters, measured
    where they are well separated, cross; the point where the two lumens merely touch moves along the vessel with
    every rough surface and would make landmarks useless for comparing scans."""
    sign = np.array([-1.0, -1.0, 1.0]) if tree["world"] == "RAS" else np.ones(3)     # to LPS: +x left, +y posterior, +z up
    if tree.get("flip_z"):
        sign = sign * np.array([1.0, 1.0, -1.0])        # an upside-down mask: its low end is the patient's head end
    tree.pop("_bif", None)
    node_at = {n["id"]: n for n in tree["nodes"]}          # node ids are not positions once the tree has been edited
    edges = {e["id"]: e for e in tree["edges"]}
    kids = defaultdict(list)
    for e in tree["edges"]:
        kids[e["from"]].append(e["id"])
        e["label"] = None
        e["arc_from_bifurcation_mm"] = None
        e["_p"] = np.asarray(e["points"]) * sign
        e["_s"] = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(e["_p"], axis=0), axis=1))]
    sub_cache = {}

    def subtree(eid):
        if eid not in sub_cache:
            sub_cache[eid] = edges[eid]["length_mm"] + sum(subtree(c) for c in kids[edges[eid]["to"]])
        return sub_cache[eid]

    def tail_direction(eid):
        """Direction of the later part of an edge: its first stretch still runs inside the parent vessel."""
        e = edges[eid]
        k = int(0.4 * (len(e["_p"]) - 1))
        v = e["_p"][-1] - e["_p"][k]
        return v / (np.linalg.norm(v) + 1e-9)

    def median_radius(eid):
        return float(np.median(edges[eid]["radius_mm"]))

    def outside_radius(eid):
        """Radius of the part of an edge that is not still inside its parent vessel (the 25th percentile of the radii)."""
        return float(np.percentile(edges[eid]["radius_mm"], 25))

    def mean_radius(eid, mm=15.0):
        e = edges[eid]
        return float(e["radius_mm"][e["_s"] <= max(mm, 1.0)].mean())

    def descendants(eid):
        out = [eid]
        for c in kids[edges[eid]["to"]]:
            out += descendants(c)
        return out

    tip_cache = {}
    def tips(eid):
        """Terminal positions and actual root-to-tip path lengths, not subtree sums."""
        if eid not in tip_cache:
            e = edges[eid]
            children = kids[e["to"]]
            tip_cache[eid] = ([(e["_p"][-1], e["length_mm"])] if not children else
                [(p, length + e["length_mm"]) for c in children for p, length in tips(c)])
        return tip_cache[eid]

    terminal_z = [e["_p"][-1, 2] for e in edges.values() if not kids[e["to"]]]
    root_point = np.asarray(node_at[0]["xyz"]) * sign
    root_z = float(root_point[2])
    distal_ceiling = min(terminal_z, default=root_z) + max(35.0, .18 * (root_z - min(terminal_z, default=root_z)))
    def distal_tip(eid):
        e = edges[eid]
        eligible = [(p, length) for p, length in tips(eid)
                    if length >= 25.0 and p[2] <= distal_ceiling and e["_p"][0, 2] - p[2] >= 12.0]
        return max(eligible, key=lambda item: item[1])[0] if eligible else None

    def splits_to_both_sides(eid, min_mm=40.0, apart_mm=40.0):
        """Does the vessel below this edge divide into two big parts whose ends lie on opposite sides of the midline?
        (Internal and external iliac of ONE side end on the same side, so they do not count.)"""
        cur = eid
        while True:
            options = kids[edges[cur]["to"]]
            if not options:
                return False
            big = sorted((c for c in options if subtree(c) >= min_mm), key=subtree, reverse=True)
            if len(big) >= 2:
                ends = [np.mean([edges[d]["_p"][-1][0] for d in descendants(c) if not kids[edges[d]["to"]]]) for c in big[:2]]
                return min(ends) <= root_point[0] + 5.0 and max(ends) >= root_point[0] - 5.0 and abs(ends[0] - ends[1]) >= apart_mm
            cur = max(options, key=subtree)

    def paint(eids, label):
        for i in eids:
            edges[i]["label"] = label

    def axis_of(eid, lo, hi):
        e = edges[eid]
        pts = e["_p"][(e["_s"] >= lo) & (e["_s"] <= hi)]
        return _fit_line(pts if len(pts) >= 3 else e["_p"])

    def polyline(eids):
        pts = np.vstack([edges[eids[0]]["_p"]] + [edges[i]["_p"][1:] for i in eids[1:]])
        return pts, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]

    def out(p):                                   # LPS -> the coordinates the result is expressed in
        return [round(float(v), 1) for v in np.asarray(p) * sign]

    landmarks = {}
    roots = kids[0]
    if not roots:
        return
    current = max(roots, key=subtree)
    trunk, bifurcation, limbs = [current], None, []
    moved_past_spur = False
    landmarks["root"] = [round(float(v), 1) for v in node_at[0]["xyz"]]
    while True:
        node = edges[current]["to"]
        options = kids[node]
        if not options:
            break
        # Tortuous iliacs may leave sideways or turn briefly upward. Follow each
        # subtree to its distal endpoint instead of requiring a steep first 15 mm.
        endpoints = {c: distal_tip(c) for c in options}
        big = [c for c in options if endpoints[c] is not None and outside_radius(c) >= 1.25]
        if len(big) >= 2:
            spurs = [c for c in big if not kids[edges[c]["to"]]]
            real = [c for c in big if c not in spurs]
            if len(spurs) == 1 and len(real) == 1 and splits_to_both_sides(real[0]):
                # Stent graft: its two limbs lie flush, so the centerline of one runs on to BOTH iliac trees and the other
                # is a dead-end spur. The split into a right and a left tree further down is the bifurcation, not here.
                current = real[0]
                trunk.append(current)
                moved_past_spur = True
                continue
            # Use the proximal aorta as the side reference, allowing 5 mm near
            # its axis. The local sac may be displaced far to one side. Requiring
            # bilateral distal reach avoids naming one iliac's IIA/EIA as two legs.
            pairs = [(a, b) for i, a in enumerate(big) for b in big[i + 1:]
                     if abs(endpoints[a][0] - endpoints[b][0]) >= 18.0
                     and min(endpoints[a][0], endpoints[b][0]) <= root_point[0] + 5.0
                     and max(endpoints[a][0], endpoints[b][0]) >= root_point[0] - 5.0]
            if pairs:
                limbs = list(max(pairs, key=lambda pair: abs(endpoints[pair[0]][0] - endpoints[pair[1]][0])))
                bifurcation = node
                break
        current = max(options, key=subtree)
        trunk.append(current)
    paint(trunk, "aorta")
    trunk_pts, trunk_arc = polyline(trunk)

    # branches leaving the trunk above the bifurcation; a renal origin is where its axis crosses the trunk axis
    candidates = []                    # lateral side branches; only the most cranial one per side is "the renal artery"
    for position, eid in enumerate(trunk):
        node = edges[eid]["to"]
        if node == bifurcation:
            continue
        following = trunk[position + 1] if position + 1 < len(trunk) else None
        for c in kids[node]:
            if c == following:
                continue
            d, r, extent = tail_direction(c), median_radius(c), subtree(c)
            horizontal = float(np.hypot(d[0], d[1]))
            if outside_radius(c) > 5.5 or r > 8.0:
                # wider than any vessel that leaves the aorta (renal ~2-4 mm, SMA ~4 mm): a lobe of the wide lumen, not a branch
                paint(descendants(c), "thrombus_channel")
            # a renal artery leaves sideways (|x| dominates) but often forward / backward and downward at the same time;
            # an SMA or coeliac trunk leaves forward with almost no sideways part
            elif horizontal >= 0.45 and abs(d[2]) <= 0.88 and abs(d[0]) >= 0.45 * horizontal and abs(d[0]) >= 0.3 and extent >= 10.0 and r >= 0.5:
                side = "left" if d[0] > 0 else "right"
                centre, axis = _fit_line(edges[c]["_p"][(edges[c]["_s"] >= 12.0) & (edges[c]["_s"] <= 32.0)]
                                         if np.count_nonzero((edges[c]["_s"] >= 12.0) & (edges[c]["_s"] <= 32.0)) >= 3 else edges[c]["_p"])
                gap = np.linalg.norm(np.cross(trunk_pts - centre, axis), axis=1)
                origin = trunk_pts[int(np.argmin(gap))]
                if np.linalg.norm(origin - np.asarray(node_at[node]["xyz"]) * sign) > 40.0:       # implausible: use the junction
                    origin = np.asarray(node_at[node]["xyz"]) * sign
                candidates.append({"side": side, "extent": extent, "origin": origin, "edges": descendants(c)})
            elif d[1] <= -0.45:
                paint(descendants(c), "visceral")
            else:
                paint(descendants(c), "branch")
    # Renal arteries are the highest lateral branches of the abdominal aorta. Lower ones are lumbar arteries or channels in
    # the sac; they stay unnamed (minor) unless they leave within 15 mm of the main renal on that side (an accessory renal).
    renals = {"left": [], "right": []}
    for side in renals:
        mine = sorted((c for c in candidates if c["side"] == side), key=lambda c: -c["origin"][2])
        for rank, c in enumerate(mine):
            if rank == 0 or (mine[0]["origin"][2] - c["origin"][2] <= 15.0 and c["extent"] >= 15.0):
                renals[side].append((c["extent"], c["origin"]))
                paint(c["edges"], f"renal_{side}")
            else:
                paint(c["edges"], "branch")
    for side, found in renals.items():
        if found:
            landmarks[f"renal_origin_{side}"] = out(max(found, key=lambda t: t[0])[1])
    if renals["left"] or renals["right"]:
        landmarks["lowest_renal_origin"] = min((out(o) for found in renals.values() for _, o in found), key=lambda p: p[2])

    if bifurcation is not None:
        junction_arc = trunk_arc[-1]
        apex_arc, apex_point = junction_arc, trunk_pts[-1]
        lines = [axis_of(limb, 20.0, 45.0) for limb in limbs]
        apex = _lines_apex(lines[0][0], lines[0][1], lines[1][0], lines[1][1])
        if apex is not None:        # the junction can lie above or below the flow divider; the axes' crossing does not
            arc_at, point_at = _project(trunk_pts, trunk_arc, apex)
            if abs(arc_at - junction_arc) <= 60.0:
                apex_arc, apex_point = arc_at, point_at
        landmarks["aortic_bifurcation"] = out(apex_point)
        tree["_bif"] = {"node": bifurcation, "limbs": list(limbs), "moved": moved_past_spur}
        # Assign the two sides together. A displaced sac can put BOTH proximal
        # iliacs on the same side of its centre; that must not give duplicate labels.
        side_order = sorted(limbs, key=lambda limb: (distal_tip(limb)[0], edges[limb]["_p"][-1, 0]))
        for limb in limbs:
            e = edges[limb]
            side = "right" if limb == side_order[0] else "left"
            chain, cur, split = [limb], limb, None
            while True:
                node = edges[cur]["to"]
                options = kids[node]
                if not options:
                    break
                big = [c for c in options if subtree(c) >= 25.0]
                if len(big) >= 2:
                    split = (node, big)
                    break
                cur = max(options, key=subtree)
                chain.append(cur)
            if split is None:
                paint(descendants(limb), f"iliac_{side}")
                continue
            paint(chain, f"common_iliac_{side}")
            pair = sorted(split[1], key=lambda c: (mean_radius(c, 20.0), subtree(c)), reverse=True)[:2]
            tails = [tail_direction(c) for c in pair]
            if abs(tails[0][1] - tails[1][1]) >= 0.25:
                # the internal iliac artery dives posteriorly (+y in LPS), the external one runs on towards the groin
                internal = pair[int(np.argmax([t[1] for t in tails]))]
                external = pair[1 - pair.index(internal)]
            else:
                external, internal = pair                      # directions too alike: the wider one is the external
            chain_pts, chain_arc = polyline(chain)
            split_point = chain_pts[-1]
            apex = _lines_apex(*axis_of(external, 15.0, 35.0), *axis_of(internal, 15.0, 35.0))
            if apex is not None:
                arc_at, point_at = _project(chain_pts, chain_arc, apex)
                if abs(arc_at - chain_arc[-1]) <= 40.0:
                    split_point = point_at
            landmarks[f"iliac_bifurcation_{side}"] = out(split_point)
            paint(descendants(internal), f"internal_iliac_{side}")
            walk = external
            while True:
                paint([walk], f"external_iliac_{side}")
                options = kids[edges[walk]["to"]]
                if not options:
                    break
                main = max(options, key=subtree)
                for c in options:
                    if c != main:
                        paint(descendants(c), "branch")
                walk = main
            for other in split[1]:
                if other not in (external, internal):
                    paint(descendants(other), "branch")

        # distance along the vessel from the aortic bifurcation: positive up the aorta, negative down the limbs
        offset = 0.0
        for eid in trunk:
            e = edges[eid]
            e["arc_from_bifurcation_mm"] = (apex_arc - (offset + e["_s"])).tolist()
            offset += e["length_mm"]

        def downwards(eid, start):
            e = edges[eid]
            e["arc_from_bifurcation_mm"] = (-(start + e["_s"])).tolist()
            for c in kids[e["to"]]:
                downwards(c, start + e["length_mm"])
        for limb in limbs:
            downwards(limb, junction_arc - apex_arc)

    tree["landmarks"] = landmarks
    for e in tree["edges"]:
        for key in ("_p", "_s"):
            e.pop(key, None)


# ---------------------------------------------------------------------------------------------------------------
# diameters: slice the label volume perpendicular to the centerline
# ---------------------------------------------------------------------------------------------------------------
_PLANE_ONLY = np.zeros((3, 3, 3), dtype=bool)
_PLANE_ONLY[1] = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]        # connect pixels inside one plane, never across planes
_FERET_DIRECTIONS = np.stack([np.cos(np.deg2rad(np.arange(0, 180, 12))), np.sin(np.deg2rad(np.arange(0, 180, 12)))])


def _debranch(region, centre, protrusion=0.30, open_px=None):
    """Keep what the centerline runs through: remove thin protrusions (the stub of a side vessel cut by the plane) from a 2D region with a
    morphological opening, then keep the connected piece at the centre (the way the reference does: erode, keep the centre blob, dilate back,
    clamp to the input). The opening radius is `open_px` (from the vessel's own radius) or `protrusion` x the region's equivalent radius.
    A smooth vessel section is unchanged; a stub narrower than twice the radius is gone. Big discs are applied on a 2x coarser grid (the result
    is clamped to the input, so only where a stub is cut is coarse). Falls back to the region when the opening would eat more than 60 % of it."""
    area = int(region.sum())
    if area < 30:
        return region
    edge = np.argwhere(region & ~ndi.binary_erosion(region))
    if len(edge) >= 8:                            # a smooth section (disc, oval) has nothing to cut: skip the opening, it is the expensive part
        try:
            hull = ConvexHull(edge)
            if area / (hull.volume + 0.5 * hull.area + 1.0) >= 0.95:
                return region
        except Exception:
            pass
    k = max(1, int(round(open_px if open_px is not None else protrusion * np.sqrt(area / np.pi))))
    f = 2 if k >= 6 else 1
    work = region
    if f > 1:
        h, w = (region.shape[0] // f) * f, (region.shape[1] // f) * f
        work = region[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3)) >= 0.5
        k = max(1, int(round(k / f)))
    yy, xx = np.ogrid[-k:k + 1, -k:k + 1]
    opened = ndi.binary_opening(work, structure=(xx * xx + yy * yy) <= k * k)
    if f > 1:
        up = np.zeros(region.shape, dtype=bool)
        up[:opened.shape[0] * f, :opened.shape[1] * f] = np.repeat(np.repeat(opened, f, axis=0), f, axis=1)
        opened = up & region
    if opened.sum() < 0.4 * area:                 # it would eat most of the region (a collapsed, crescent-shaped lumen): leave it alone
        return region
    lab, n = ndi.label(opened, structure=_PLANE_2D)
    if n == 0:
        return region
    keep = lab[centre[0], centre[1]] or (1 + int(np.argmax(ndi.sum(opened, lab, range(1, n + 1)))))
    return lab == keep


def clean_section(plane, step, open_mm=None):
    """A section (0 / 1 lumen / 2 ILT) reduced to the vessel the centerline runs through: the connected piece at the centre, side-branch
    stubs cut off, the lumen inside it. Other vessels that happen to lie in the plane are gone."""
    n = plane.shape[0]
    c = n // 2
    outer = _region_at_centre((plane >= 1) & (plane <= 2), c)
    if outer is None:
        return np.zeros_like(plane)
    open_px = None if open_mm is None else open_mm / step
    outer = _debranch(outer, (c, c), open_px=open_px)
    lumen = _region_at_centre(plane == 1, c)
    inside = np.zeros_like(outer) if lumen is None else _debranch(lumen, (c, c), open_px=open_px) & outer
    out = np.zeros(plane.shape, dtype=np.uint8)
    out[outer] = 2
    out[inside] = 1
    return out


def _section_sizes(plane_labels, centre, step, open_mm=None):
    """Equivalent-circle diameter and maximum (Feret) diameter of the region that contains the plane's centre."""
    wanted = plane_labels[centre, centre]
    if wanted == 0:                                  # the centre pixel just missed the mask: take a neighbour inside it
        around = plane_labels[centre - 1:centre + 2, centre - 1:centre + 2]
        found = around[around > 0]
        if not len(found):
            return np.nan, np.nan, np.nan, np.nan
        wanted = np.bincount(found).argmax()
    ys, xs = np.nonzero(_debranch(plane_labels == wanted, (centre, centre), open_px=None if open_mm is None else open_mm / step))
    area = len(xs) * step * step
    extents = (np.stack([xs - centre, ys - centre], axis=1) * step) @ _FERET_DIRECTIONS
    spread = extents.max(axis=0) - extents.min(axis=0) + step
    return 2.0 * np.sqrt(area / np.pi), float(spread.max()), area, float(spread.min())


def _junction_limits(tree, to_ras):
    """For every edge, how far from each junction a plane perpendicular to it still clips another vessel (mm), as a list of {edge id: limit} per
    junction, plus the junction positions (in the mask's frame).
    A plane perpendicular to a vessel only clips ANOTHER vessel within about that vessel's own radius of the junction. Per junction and per
    edge the vessels that matter are collected: for the vessel coming in, its side branches (not the vessel that simply continues); for a
    vessel going out, its siblings (never the vessel it came from). A renal artery therefore marks only a few millimetres of the aorta, while
    the points of the renal itself, next to the wide aorta, are marked over a longer stretch. The radius of a vessel is the larger of its flow
    lumen and its outer wall (the sections include the ILT): a thrombus-lined iliac origin clips its neighbour at the outer wall."""
    def vessel_radius(e, sl):
        r = np.asarray(e["radius_mm"], float)[sl]
        if "outer_eq_mm" in e:
            o = 0.5 * np.asarray(e["outer_eq_mm"], float)[sl]
            o = o[np.isfinite(o)]
            if len(o):
                return float(np.percentile(o, 15)) if len(o) > 12 else float(np.median(o)), float(o.mean())
        return None, None

    junctions, junction_others = [], []
    for node in tree["nodes"]:
        if node["kind"] != "junction":
            continue
        parents = [e for e in tree["edges"] if e["to"] == node["id"]]
        kids = [e for e in tree["edges"] if e["from"] == node["id"]]
        if not kids:
            continue
        # a side branch starts INSIDE the parent vessel, so its first radii are the parent's: the branch's own radius is what it has once it is
        # out (the lower quartile over its first 40 mm)
        r_kid = {}
        for k in kids:
            r_lumen = float(np.percentile(np.asarray(k["radius_mm"])[:40], 25))
            r_outer, _ = vessel_radius(k, slice(0, 40))
            r_kid[k["id"]] = max(r_lumen, r_outer or 0.0)
        parent = parents[0] if parents else None
        r_parent = 0.0
        if parent is not None:
            _, outer_end = vessel_radius(parent, slice(-10, None))
            r_parent = max(float(np.asarray(parent["radius_mm"])[-10:].mean()), outer_end or 0.0)
        through = None                    # the child that simply carries on the parent vessel
        if parent is not None and r_parent > 0:
            widest = max(kids, key=lambda k: r_kid[k["id"]])
            if r_kid[widest["id"]] >= 0.7 * r_parent:
                through = widest["id"]
        dirs = {}
        for k in kids:
            pk = np.asarray(k["points"])
            d = pk[min(10, len(pk) - 1)] - pk[0]
            dirs[k["id"]] = d / (np.linalg.norm(d) or 1.0)

        def between(e_id, b_id):
            """How far from the junction the plane perpendicular to vessel E still clips vessel B. Both leave the junction; theta is the angle
            between them. The two circles in the plane separate at r_E cot(theta) + r_B / sin(theta) (the plane cuts B as an ellipse of semi-axis
            r_B / cos(theta), centred d tan(theta) away); for theta >= 90 deg B only pokes r_B sin(theta) behind the junction."""
            theta = float(np.arccos(np.clip(dirs[e_id] @ dirs[b_id], -1.0, 1.0)))
            if theta < np.deg2rad(88.0):
                return min(r_kid[e_id] / np.tan(max(theta, 0.05)) + r_kid[b_id] / np.sin(max(theta, 0.05)), 45.0) + 2.0
            return r_kid[b_id] * np.sin(theta) + 2.0

        limit_for = {}
        for e in tree["edges"]:
            if parent is not None and e["id"] == parent["id"]:
                others = [r + 3.0 for kid, r in r_kid.items() if kid != through]            # the vessel coming in: its side branches
            elif e["id"] in r_kid:
                others = [between(e["id"], kid) for kid in r_kid if kid != e["id"]]         # a vessel going out: its siblings (never the one it came from)
            else:                         # a vessel that merely passes near this junction
                others = [r + 3.0 for r in r_kid.values()] + ([r_parent + 3.0] if parent is not None else [])
            limit_for[e["id"]] = max(others, default=0.0)
        junctions.append(np.asarray(node["xyz"]) * to_ras)
        junction_others.append(limit_for)
    return np.array(junctions).reshape(-1, 3), junction_others


def measure_cross_sections(tree, labels, affine, step_mm=1.0, chunk=48):
    """Add the diameter of the lumen (label 1) and of the outer wall (labels 1 + 2) at every centerline point.

    The mask is resampled on a plane perpendicular to the centerline (1 mm grid), the connected region around the
    centre is kept, and its equivalent-circle diameter and its maximum diameter are measured: this is the
    measurement clinicians mean, unlike the distance-transform radius the extraction uses internally.
    Points within about a branch's own radius of its origin are marked unreliable (the plane there cuts two vessels).
    """
    affine = np.asarray(affine, dtype=float)
    inverse = np.linalg.inv(affine)
    to_ras = np.ones(3) if tree["world"] == "RAS" else np.array([-1.0, -1.0, 1.0])
    for e in tree["edges"]:
        P = np.asarray(e["points"]) * to_ras
        n = len(P)
        T = P[np.minimum(np.arange(n) + 2, n - 1)] - P[np.maximum(np.arange(n) - 2, 0)]
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        u = np.cross(T, np.eye(3)[np.argmin(np.abs(T), axis=1)])
        u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
        v = np.cross(T, u)
        half = float(np.clip(1.7 * float(np.max(e["radius_mm"])) + 6.0, 14.0, 60.0))
        grid = np.arange(-half, half + 1e-6, step_mm)
        centre = len(grid) // 2
        out = {k: np.full(n, np.nan) for k in ("lumen_eq_mm", "lumen_max_mm", "lumen_min_mm", "outer_eq_mm", "outer_max_mm", "outer_min_mm")}
        for start in range(0, n, chunk):
            part = slice(start, min(n, start + chunk))
            X = P[part, None, None, :] + grid[None, :, None, None] * u[part, None, None, :] + grid[None, None, :, None] * v[part, None, None, :]
            ijk = X.reshape(-1, 3) @ inverse[:3, :3].T + inverse[:3, 3]
            values = ndi.map_coordinates(labels, ijk.T, order=0, mode="constant", cval=0).reshape(X.shape[:3])
            for name, region in (("lumen", values == 1), ("outer", (values >= 1) & (values <= 2))):
                regions, _ = ndi.label(region, structure=_PLANE_ONLY)
                for j in range(regions.shape[0]):
                    eq, widest, _, narrowest = _section_sizes(regions[j], centre, step_mm, float(np.clip(0.4 * np.asarray(e["radius_mm"])[min(start + j, n - 1)], 1.0, 5.0)))
                    out[f"{name}_eq_mm"][start + j], out[f"{name}_max_mm"][start + j], out[f"{name}_min_mm"][start + j] = eq, widest, narrowest
        for key, arr in out.items():
            e[key] = arr
    # which points are clipped by another vessel: needs the outer-wall sizes just measured (a vessel lined with thrombus is wider than its lumen)
    junctions, junction_others = _junction_limits(tree, to_ras)
    for e in tree["edges"]:
        P = np.asarray(e["points"]) * to_ras
        if len(junctions):
            limit_here = np.array([o.get(e["id"], 0.0) for o in junction_others])
            limit = np.where(limit_here > 0, limit_here, -1.0)                  # no other vessel to clip here: no limit
            reliable = np.all(np.linalg.norm(P[:, None, :] - junctions[None], axis=2) > limit[None], axis=1)
        else:
            reliable = np.ones(len(P), dtype=bool)
        if e.get("flush"):
            reliable[:e["flush"]] = False        # a plane there still contains both barrels
        e["reliable"] = reliable
    flag_thrombus_channels(tree)
    return tree


def sample_section(labels, inverse, centre, u, v, half, step=1.0):
    """The label volume resampled on a plane through `centre` spanned by the unit vectors u (columns) and v (rows), 1 mm grid."""
    grid = np.arange(-half, half + 1e-6, step)
    X = np.asarray(centre, float)[None, None, :] + grid[None, :, None] * np.asarray(u, float) + grid[:, None, None] * np.asarray(v, float)
    ijk = X.reshape(-1, 3) @ inverse[:3, :3].T + inverse[:3, 3]
    return ndi.map_coordinates(labels, ijk.T, order=0, mode="constant", cval=0).reshape(len(grid), len(grid))


_PLANE_2D = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])


def _region_at_centre(region, centre):
    regions, _ = ndi.label(region, structure=_PLANE_2D)
    wanted = regions[centre, centre]
    if wanted == 0:
        around = regions[centre - 1:centre + 2, centre - 1:centre + 2]
        found = around[around > 0]
        wanted = np.bincount(found).argmax() if len(found) else 0
    return regions == wanted if wanted else None


def _march_to_edge(mask, start, direction, step=0.25):
    """From `start` (x, y in pixels) along `direction` until the region ends: the last point inside."""
    h, w = mask.shape
    p = np.asarray(start, float)
    while True:
        q = p + direction * step
        x, y = int(round(q[0])), int(round(q[1]))
        if not (0 <= x < w and 0 <= y < h and mask[y, x]):
            return p
        p = q


def caliper_chords(region):
    """The two calipers of a 2D region, like a radiologist measures it: the MAX diameter (the farthest pair of boundary points) and
    the MIN diameter (the shortest width between parallel tangents, drawn as the chord through the middle of that width).
    Returns pixel coordinates (x, y): (max_chord, min_chord, max_len_px, min_len_px). Lengths include the pixel size."""
    from scipy.spatial import ConvexHull, QhullError
    ys, xs = np.nonzero(region)
    pts = np.stack([xs, ys], axis=1).astype(float)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except (QhullError, ValueError):
        hull = pts if len(pts) else np.zeros((0, 2))
    if len(hull) < 2:
        return None
    d2 = ((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmax(d2)), d2.shape)
    a, b = hull[i], hull[j]
    axis = (b - a) / (np.linalg.norm(b - a) or 1.0)
    max_chord = (a - axis * 0.5, b + axis * 0.5)                         # out to the pixel edges
    best = None
    for k in range(len(hull)):                                            # shortest width: one hull edge is flush with an optimal pair of tangents
        p, q = hull[k], hull[(k + 1) % len(hull)]
        edge = q - p
        norm = np.array([-edge[1], edge[0]]) / (np.linalg.norm(edge) or 1.0)
        dist = np.abs((hull - p) @ norm)
        far = int(np.argmax(dist))
        if best is None or dist[far] < best[0]:
            best = (float(dist[far]), norm, p, hull[far])
    width, norm, p, far = best
    mid = (p + far) / 2.0                                                  # the middle of the two support points, as in the reference
    lo, hi = _march_to_edge(region, mid, -norm), _march_to_edge(region, mid, norm)
    min_chord = (lo - norm * 0.5, hi + norm * 0.5)
    return max_chord, min_chord, float(np.sqrt(d2.max())) + 1.0, width + 1.0


def ilt_thickness(plane, step, n_rays=120):
    """Smallest and largest radial ILT thickness (outer wall radius minus lumen radius) around the centre of a section, in mm."""
    n = plane.shape[0]
    c = n // 2
    outer = _region_at_centre((plane >= 1) & (plane <= 2), c)
    lumen = _region_at_centre(plane == 1, c)
    if outer is None or lumen is None:
        return None
    th = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    r = np.arange(0, n / 2.0, 0.25)
    xs = np.clip(np.rint(c + np.outer(np.cos(th), r)).astype(int), 0, n - 1)
    ys = np.clip(np.rint(c + np.outer(np.sin(th), r)).astype(int), 0, n - 1)
    r_out = np.where(outer[ys, xs], r[None, :], 0.0).max(axis=1)
    r_lum = np.where(lumen[ys, xs], r[None, :], 0.0).max(axis=1)
    thick = np.maximum(r_out - r_lum, 0.0)[r_out > 0] * step
    return (round(float(thick.min()), 2), round(float(thick.max()), 2)) if len(thick) else None


def summarize_section(plane, step=1.0):
    """Lumen and outer-wall region around the centre of a section: equivalent-circle diameter, MAX and MIN diameter with the two
    caliper chords to draw (mm from the plane centre; x = columns, y = rows), and the ILT thickness range."""
    n = plane.shape[0]
    centre = n // 2
    out = {}
    for name, region in (("lumen", plane == 1), ("outer", (plane >= 1) & (plane <= 2))):
        mine = _region_at_centre(region, centre)
        if mine is None:
            out[name] = None
            continue
        chords = caliper_chords(mine)
        if chords is None:
            out[name] = None
            continue
        max_chord, min_chord, max_px, min_px = chords
        mm = lambda c: [round(float((v - centre) * step), 2) for pt in c for v in pt]
        out[name] = {"eq_mm": round(float(2 * np.sqrt(mine.sum() * step * step / np.pi)), 2), "max_mm": round(max_px * step, 2), "min_mm": round(min_px * step, 2),
                     "major": mm(max_chord), "minor": mm(min_chord)}
    thick = ilt_thickness(plane, step)
    out["ilt_mm"] = list(thick) if thick else None
    return out


def section_crop_half(plane, step, margin_mm=1.0, grow=1.06, min_half_mm=4.0):
    """How many pixels either side of the centre a section needs to hold the whole outer wall (plus a small margin). The wall can sit
    off-centre (an eccentric sac), so this is measured, not guessed. None when there is no wall at the centre."""
    n = plane.shape[0]
    c = n // 2
    outer = _region_at_centre((plane >= 1) & (plane <= 2), c)
    if outer is None:
        return None
    ys, xs = np.nonzero(outer)
    reach = max(np.abs(xs - c).max(), np.abs(ys - c).max()) * step
    k = int(np.ceil((reach * grow + margin_mm) / step))
    return max(int(min_half_mm / step), min(k, c))


def crop_square(plane, k):
    c = plane.shape[0] // 2
    return plane if k is None else plane[c - k:c + k + 1, c - k:c + k + 1]


def fit_section(plane, step, **kw):
    return crop_square(plane, section_crop_half(plane, step, **kw))


def section_fields(plane, sigma=1.1):
    """Smoothed 0..255 coverage of the lumen and of the outer wall (lumen + ILT) on a section: the viewer draws smooth filled
    shapes and outlines from these instead of blocky pixels."""
    out = {}
    for name, region in (("lumen", plane == 1), ("outer", (plane >= 1) & (plane <= 2))):
        out[name] = np.clip(ndi.gaussian_filter(region.astype(np.float32), sigma) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out


def flag_thrombus_channels(tree):
    """Relabel unnamed branches that run inside thrombus.

    The centerline follows the lumen only. Where the flow channel runs around a thrombus island, or is eccentric in a wide
    sac, the second channel shows up as a dead-end side branch. A real side vessel is not buried in thrombus, so a branch
    whose outer wall is much wider than its own lumen is such a channel, not a vessel.
    """
    for e in tree["edges"]:
        if e.get("label") not in (None, "branch") or "outer_eq_mm" not in e:
            continue
        ok = np.asarray(e["reliable"]) & np.isfinite(e["outer_eq_mm"]) & np.isfinite(e["lumen_eq_mm"])
        if ok.sum() < 5:
            continue
        outer, lumen = float(np.median(np.asarray(e["outer_eq_mm"])[ok])), float(np.median(np.asarray(e["lumen_eq_mm"])[ok]))
        if outer >= 18.0 and outer >= 2.2 * max(lumen, 1.0):
            e["label"] = "thrombus_channel"
    return tree


def tree_to_json(tree, decimals=1):
    """A plain, compact, JSON-ready copy of the result."""
    out = dict(tree)
    out["nodes"] = [{"id": n["id"], "kind": n["kind"], "xyz": [round(float(v), decimals) for v in n["xyz"]]} for n in tree["nodes"]]
    out["edges"] = [{"id": e["id"], "from": e["from"], "to": e["to"], "label": e["label"], "length_mm": round(e["length_mm"], 1),
                     "points": np.round(np.asarray(e["points"]), decimals).tolist(),
                     "radius_mm": np.round(np.asarray(e["radius_mm"]), decimals).tolist(),
                     **{k: [None if not np.isfinite(x) else round(float(x), decimals) for x in e[k]]
                        for k in ("lumen_eq_mm", "lumen_max_mm", "lumen_min_mm", "outer_eq_mm", "outer_max_mm", "outer_min_mm") if k in e},
                     **({"reliable": [bool(x) for x in e["reliable"]]} if "reliable" in e else {}),
                     "arc_from_bifurcation_mm": None if e["arc_from_bifurcation_mm"] is None else np.round(e["arc_from_bifurcation_mm"], decimals).tolist()}
                    for e in tree["edges"]]
    out["stats"] = {**tree["stats"], "timing": {k: round(v, 3) for k, v in tree["stats"]["timing"].items()}}
    return out


# ---------------------------------------------------------------------------------------------------------------
# command line: run it on a mask you can reach and look at the picture
# ---------------------------------------------------------------------------------------------------------------
PALETTE = {"aorta": (240, 240, 240), "renal": (250, 204, 21), "visceral": (251, 146, 60), "common_iliac": (96, 165, 250),
           "external_iliac": (52, 211, 153), "internal_iliac": (244, 114, 182), "iliac": (96, 165, 250), "branch": (167, 139, 250)}


def render_preview(tree, mask_points, path, scale=1.5, show_minor=False):
    """A coronal and a sagittal projection of the mask (grey) with the centerline on top, as one PNG (no patient data)."""
    from PIL import Image, ImageDraw
    sign = np.array([-1.0, -1.0, 1.0]) if tree["world"] == "RAS" else np.ones(3)
    pts = mask_points * sign
    lo, hi = pts.min(axis=0) - 15, pts.max(axis=0) + 15
    panels = []
    for axis, name in ((0, "coronal"), (1, "sagittal")):
        w, h = int((hi[axis] - lo[axis]) * scale), int((hi[2] - lo[2]) * scale)
        counts = np.zeros((h, w))
        u = ((pts[:, axis] - lo[axis]) * scale).astype(int).clip(0, w - 1)
        v = ((hi[2] - pts[:, 2]) * scale).astype(int).clip(0, h - 1)
        np.add.at(counts, (v, u), 1)
        gray = (30 + 110 * np.clip(counts / max(counts.max(), 1) * 3, 0, 1)).astype(np.uint8)
        img = Image.fromarray(gray).convert("RGB")
        draw = ImageDraw.Draw(img)
        for e in tree["edges"]:
            if not show_minor and e["label"] in (None, "branch", "thrombus_channel"):
                continue                      # unnamed side branches are the likeliest to be spurious: hidden, like in the dashboard
            colour = PALETTE.get((e["label"] or "branch").rsplit("_left", 1)[0].rsplit("_right", 1)[0], (200, 200, 200))
            xy = [(((p * sign)[axis] - lo[axis]) * scale, (hi[2] - (p * sign)[2]) * scale) for p in np.asarray(e["points"])]
            draw.line(xy, fill=colour, width=2)
        for name_, p in tree["landmarks"].items():
            q = np.asarray(p) * sign
            x, y = (q[axis] - lo[axis]) * scale, (hi[2] - q[2]) * scale
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 80, 80), width=2)
        panels.append(img)
    canvas = Image.new("RGB", (sum(p.width for p in panels) + 10, max(p.height for p in panels)), (0, 0, 0))
    canvas.paste(panels[0], (0, 0)); canvas.paste(panels[1], (panels[0].width + 10, 0))
    canvas.save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Seedless centerline of the lumen in a label NIfTI (numpy + scipy only).")
    parser.add_argument("mask", type=Path, help="label NIfTI (.nii.gz)")
    parser.add_argument("--label", type=int, default=1, help="label value to use (default 1 = lumen)")
    parser.add_argument("--out", type=Path, default=None, help="write the result as JSON")
    parser.add_argument("--png", type=Path, default=None, help="write a coronal + sagittal preview (geometry only, no patient data)")
    parser.add_argument("--all-branches", action="store_true", help="also draw the unnamed / thrombus-channel branches in the preview")
    parser.add_argument("--work-mm", type=float, default=DEFAULTS["work_mm"], help="working resolution in mm (smaller = slower, finer)")
    args = parser.parse_args(argv)
    import nibabel as nib
    image = nib.load(str(args.mask))
    data = np.asanyarray(image.dataobj)
    while data.ndim > 3:
        data = data[..., 0]
    tree = extract_centerline(data == args.label, image.affine, world="RAS", work_mm=args.work_mm)
    measure_cross_sections(tree, data, image.affine)
    t = tree["stats"]["timing"]
    print(f"{len(tree['edges'])} edges, {sum(1 for n in tree['nodes'] if n['kind'] == 'tip')} tips, mask {tree['stats']['mask_ml']} mL, "
          f"working voxel {tree['stats']['work_voxel_mm']} mm, dropped pieces (mL): {tree['stats']['dropped_components_ml'] or 'none'}")
    print("time: " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()))
    print("labels:", sorted({e["label"] for e in tree["edges"] if e["label"]}), "| mask stored upside down:" , tree.get("flip_z"))
    print("landmarks (RAS mm):", json.dumps(tree["landmarks"]))
    if args.out:
        args.out.write_text(json.dumps(tree_to_json(tree)), encoding="utf-8")
        print("wrote", args.out)
    if args.png:
        work_points = np.argwhere(data == args.label)[::7]
        render_preview(tree, np.c_[work_points, np.ones(len(work_points))] @ np.asarray(image.affine).T[:, :3], args.png, show_minor=args.all_branches)
        print("wrote", args.png)


if __name__ == "__main__":
    main()
