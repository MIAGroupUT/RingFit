"""Regional candidates and image-only geometry checks for the candidate selection (10)."""

import importlib

import numpy as np
import torch
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

phase = importlib.import_module("08_global_phase_search")
NAMES = ("trunk", "left", "right")


def template_coordinates(points, axes):
    centers = np.vstack([axes[k] for k in NAMES])
    branches = np.concatenate([np.full(len(axes[k]), j) for j, k in enumerate(NAMES)])
    arcs = np.concatenate([np.arange(len(axes[k])) for k in NAMES])
    idx = cKDTree(centers).query(points)[1]
    return branches[idx], arcs[idx]


def trunk_radius(points, branch, template_arc, ct):
    """Find signed radial corrections supported by opposing angular sectors at successive levels."""
    index = np.flatnonzero(branch == 0)
    axis = ct.cl["trunk"]
    tangent, u, v = phase.frames(axis)
    nearest = cKDTree(axis).query(points[index])[1]
    rays = points[index] - axis[nearest]
    rays -= (rays * tangent[nearest]).sum(1)[:, None] * tangent[nearest]
    radius = np.linalg.norm(rays, axis=1)
    rays /= np.maximum(radius[:, None], 1e-8)
    angle = np.arctan2((rays * v[nearest]).sum(1), (rays * u[nearest]).sum(1))
    sectors = np.floor((angle + np.pi) / (np.pi / 4)).astype(int) % 8
    s = template_arc[index]
    # Fit radial displacement independently of mesh density and reserve the
    # alternating angular sectors to check the sign and gain of each proposal.
    pitch = max(ct.spacing)
    offsets = (
        np.arange(-np.floor(np.median(radius) / (2 * pitch)), np.floor(np.median(radius) / (2 * pitch)) + 1)
        * pitch
    )
    rng = np.random.default_rng(0)
    subset = np.sort(rng.choice(len(index), min(len(index), 24000), replace=False))
    xs = torch.as_tensor(points[index[subset]], dtype=torch.float32, device=ct.device)
    dirs = torch.as_tensor(rays[subset], dtype=torch.float32, device=ct.device)
    with torch.no_grad():
        values = np.stack([ct.sample(xs + float(d) * dirs).cpu().numpy() for d in offsets], 1)
    zero = len(offsets) // 2
    knots = np.arange(0, s.max() + 8, 8)
    shifts, audit = [], []
    for knot in knots:
        local = abs(s[subset] - knot) <= 6
        curves = [
            (
                values[local & (sectors[subset] == j)].mean(0)
                if np.count_nonzero(local & (sectors[subset] == j)) >= 8
                else None
            )
            for j in range(8)
        ]
        groups = [[v for v in curves[i::2] if v is not None] for i in (0, 1)]
        delta = 0.0
        if all(len(g) >= 3 for g in groups):
            peak = [int(np.mean(g, axis=0).argmax()) for g in groups]
            if np.sign(peak[0] - zero) == np.sign(peak[1] - zero) and abs(peak[0] - peak[1]) <= 1:
                gain = [
                    np.median([curve[peak[1 - i]] - curve[zero] for curve in g]) for i, g in enumerate(groups)
                ]
                if min(gain) > 0:
                    delta = float(np.mean(offsets[peak]))
        shifts.append(delta)
        audit.append(
            dict(
                template_arc_mm=int(knot),
                radius_mm=(
                    float(np.median(radius[abs(s - knot) <= 6])) if np.any(abs(s - knot) <= 6) else None
                ),
                supported_change_mm=delta,
            )
        )
    if not any(shifts):
        return None, None, audit
    disp = np.interp(s, knots, ndi.gaussian_filter1d(np.array(shifts), 0.65, mode="nearest"))
    # The anatomical fork is shared. Fade into it and keep all leg vertices fixed.
    weight = np.zeros(len(points))
    weight[index] = np.minimum(s / 8.0, 1.0) * np.minimum(abs(disp) / pitch, 1.0)
    target = points.copy()
    target[index] += rays * (disp * np.minimum(s / 8.0, 1.0))[:, None]
    return target, weight, audit


def limb_targets(points, branch, template_arc, ct):
    """Enforce a one-to-one assignment where the two image limb axes are distinguishable."""
    legs = [ct.cl[k] for k in NAMES[1:]]
    trees = [cKDTree(l) for l in legs]
    bins = []
    costs = np.zeros((2, 2))
    for k in (1, 2):
        ids = np.flatnonzero(branch == k)
        s = template_arc[ids]
        rows = []
        for knot in np.arange(4, s.max() + 1, 4):
            near = ids[abs(s - knot) <= 2]
            if len(near) < 8:
                continue
            center = np.median(points[near], axis=0)
            dist, ix = zip(*(tree.query(center) for tree in trees))
            rows.append((knot, center, np.array(dist), ix))
        bins.append(rows)
        if rows:
            costs[k - 1] = np.median([r[2] for r in rows[len(rows) // 2 :]], axis=0)
    if any(len(b) < 2 for b in bins):
        return None, None, {"supported": False}
    assignment = (0, 1) if costs.trace() <= costs[0, 1] + costs[1, 0] else (1, 0)
    target = points.copy()
    weight = np.zeros(len(points))
    wrong = []
    for k, rows in enumerate(bins):
        own = assignment[k]
        other = 1 - own
        shifts = []
        for _, center, d, ix in rows:
            goal = legs[own][ix[own]]
            other_center = legs[other][ix[other]]
            sep = np.linalg.norm(goal - other_center)
            r = ct.cl[NAMES[own + 1] + "_radius"][ix[own]]
            bad = sep > r and d[own] > r and d[other] + min(ct.spacing) < d[own]
            shifts.append(goal - center if bad else np.zeros(3))
        active = np.linalg.norm(shifts, axis=1) > 0
        # Require agreement on consecutive cross sections, not one noisy centroid.
        active = ndi.binary_opening(active, structure=np.ones(2))
        wrong.append(int(active.sum()))
        if active.any():
            ids = np.flatnonzero(branch == k + 1)
            s = template_arc[ids]
            knots = [0] + [row[0] for row in rows]
            deltas = np.vstack([np.zeros(3), np.asarray(shifts) * active[:, None]])
            for j in range(3):
                target[ids, j] += np.interp(s, knots, deltas[:, j])
            weight[ids] = np.interp(s, knots, np.r_[0, active.astype(float)])
    audit = dict(
        image_assignment=[NAMES[i + 1] for i in assignment],
        wrong_sections=wrong,
        distance_cost_mm=costs.tolist(),
    )
    return (target, weight, audit) if any(wrong) else (None, None, audit)


def crown_signature(points, axes, length, res=1.0, angles=64):
    b, _ = template_coordinates(points, axes)
    points = points[b == 0]
    c = axes["trunk"]
    ix = cKDTree(c).query(points)[1]
    t, u, v = phase.frames(c)
    q = points - c[ix]
    s = ix + (q * t[ix]).sum(1)
    angle = np.arctan2((q * v[ix]).sum(1), (q * u[ix]).sum(1))
    apex = np.percentile(s, 99.5)
    row = np.rint((apex - s) / res).astype(int)
    col = np.rint(angle / (2 * np.pi) * angles).astype(int) % angles
    valid = (row >= 0) & (row < length)
    grid = np.zeros((length, angles))
    grid[row[valid], col[valid]] = 1
    return ndi.gaussian_filter(grid, (0.7, 1.0), mode=("nearest", "wrap"))


def family_review(points, branch, ct, obj, library):
    """Compare crown patterns at common physical extent. Advisory only."""
    axis = ct.cl["trunk"]
    ix = cKDTree(axis).query(points[branch == 0])[1]
    t, u, v = phase.frames(axis)
    q = points[branch == 0] - axis[ix]
    arc = ix + (q * t[ix]).sum(1)
    rad = np.sqrt((q * u[ix]).sum(1) ** 2 + (q * v[ix]).sum(1) ** 2)
    diameter = 2 * np.median(rad)
    from utils.device_anatomy import has_distal_coverage

    with np.load(library / obj.stem / "centerlines.npz") as mapped_axes:
        partial = not has_distal_coverage(mapped_axes)
    if partial:
        # Register every crown independently against the same proximal CT window.
        names = sorted(f.parent.name for f in library.glob("*/centerlines.npz"))
    else:
        # Existing full-device comparison uses one representative per family.
        candidates = {}
        for f in library.glob("*/centerlines.npz"):
            name = f.parent.name
            family, _, mm = name.rpartition("_")
            try:
                delta = abs(np.log(float(mm) / diameter))
            except ValueError:
                continue
            with np.load(f) as axes:
                if not has_distal_coverage(axes):
                    continue
            if family not in candidates or delta < candidates[family][0]:
                candidates[family] = (delta, name)
        candidates[obj.stem.rpartition("_")[0]] = (0, obj.stem)
        names = [name for _, name in candidates.values()]
    if len(names) < 2:
        return {"status": "insufficient template library"}
    length = min(
        24,
        min(len(np.load(library / name / "centerlines.npz")["trunk"]) - 1 for name in names),
    )
    angles = 64
    peak = np.percentile(arc, 99.5)
    rows = peak + np.arange(4, -length - 4, -1)
    if length < 8 or rows.min() < 0 or rows.max() >= len(axis):
        return {"status": "insufficient observed crown coverage"}
    j = rows.round().astype(int).clip(0, len(axis) - 1)
    radii = [np.median(rad[abs(arc - s) < 3]) if np.any(abs(arc - s) < 3) else np.median(rad) for s in rows]
    theta = np.arange(angles) * 2 * np.pi / angles
    rays = u[j, None, :] * np.cos(theta)[None, :, None] + v[j, None, :] * np.sin(theta)[None, :, None]
    with torch.no_grad():
        data = []
        for offset in [-max(ct.spacing), 0, max(ct.spacing)]:
            x = axis[j, None, :] + (np.asarray(radii) + offset)[:, None, None] * rays
            x = torch.as_tensor(x.reshape(-1, 3), dtype=torch.float32, device=ct.device)
            data.append(ct.sample(x).reshape(len(j), angles).cpu().numpy())
    evidence = np.max(data, axis=0)
    scores = {}
    folds = (np.arange(angles) // (angles // 8)) % 2
    held_out = {}
    for name in names:
        vs = trimesh.load(str(obj.parent / (name + ".obj")), force="mesh", process=False).vertices[::2]
        with np.load(library / name / "centerlines.npz") as axes:
            pattern = crown_signature(vs, axes, length)
        rotations = np.stack([np.roll(pattern, roll, axis=1) for roll in range(angles)])
        best_train = [-np.inf, -np.inf]
        test = [0.0, 0.0]
        for start in range(len(rows) - length + 1):
            patch = evidence[start : start + length]
            fold_scores = []
            for fold in (0, 1):
                model = rotations[:, :, folds == fold].reshape(angles, -1)
                model = model - model.mean(axis=1, keepdims=True)
                observed = patch[:, folds == fold].ravel()
                observed = observed - observed.mean()
                denom = np.linalg.norm(model, axis=1) * np.linalg.norm(observed)
                fold_scores.append((model @ observed) / np.maximum(denom, 1e-9))
            for train in (0, 1):
                roll = fold_scores[train].argmax()
                if fold_scores[train][roll] > best_train[train]:
                    best_train[train] = fold_scores[train][roll]
                    test[1 - train] = float(fold_scores[1 - train][roll])
        scores[name] = float(np.mean(test))
        held_out[name] = test
    best = max(scores, key=scores.get)
    winners = [max(scores, key=lambda k: held_out[k][i]) for i in (0, 1)]
    if winners[0] != winners[1]:
        status = "inconclusive: angular sectors disagree"
    elif best == obj.stem:
        status = "mapped crown pattern ranks first in both sectors"
    else:
        status = "alternative crown pattern ranks first in both sectors"
    return dict(
        status=status,
        mapped_template=obj.stem,
        best_pattern=best,
        crown_ncc=scores,
        held_out_sector_ncc=held_out,
        crown_extent_mm=length,
        interpretation="Image-pattern screening only. Confirm device family against the implant record.",
    )
