"""Topology checks for full-device registration in upright LPS coordinates."""

import json
import math
import re

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist


def has_distal_coverage(axes):
    """Whether the mesh extends a trunk diameter down both outlets."""
    axis = np.asarray(axes["trunk"][-1] - axes["trunk"][0], dtype=float)
    axis /= max(np.linalg.norm(axis), 1e-9)
    diameter = 2 * np.median(axes["trunk_radius"])
    return all(np.dot(axes["bif"] - axes[k][-1], axis) >= diameter for k in ("left", "right"))


def proximal_only_asset(obj):
    """Coverage annotation of the supplied template, independent of the patient mapping."""
    return json.loads((obj.parent / "scoring_regions.json").read_text()).get(obj.stem) == "proximal_to_stent_bifurcation"


def proximal_to_bifurcation(points, axes):
    """Image-plane cutoff at the stent flow divider, facing up the local trunk."""
    trunk = axes["trunk"]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(trunk, axis=0), axis=1))]
    # Smooth the direction over one local vessel radius on the image centerline.
    k = min(np.searchsorted(arc, axes["trunk_radius"][0]), len(trunk) - 1)
    direction = trunk[max(1, k)] - trunk[0]
    if not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError("cannot define proximal plane from image trunk")
    return ((points - trunk[0]) * direction).sum(axis=1) >= 0


def full_device_template(stem, diameter, catalog):
    """Legacy full-mesh lookup for callers that explicitly require distal geometry."""
    prefix, _, size = stem.rpartition("_")
    if not size or not (catalog / stem / "centerlines.npz").is_file():
        return stem
    options = []
    for path in catalog.glob(f"{prefix}_*/centerlines.npz"):
        name = path.parent.name
        match = re.fullmatch(re.escape(prefix) + r"_(\d+(?:\.\d+)?)", name)
        if match:
            with np.load(path) as axes:
                if has_distal_coverage(axes):
                    options.append((abs(math.log(float(match[1]) / float(diameter or size))), name))
    if any(name == stem for _, name in options):
        return stem
    if not options:
        raise ValueError(f"No bilateral full-device template in family {prefix}")
    return min(options)[1]


def topology_problem(cl, radii):
    """Return an anatomical reason to trace the two iliac outlets independently."""
    bif_z = cl["trunk"][0, 2]
    radius = max(1.0, float(np.median(radii["trunk"])))
    drops = [bif_z - cl[k][-1, 2] for k in ("left", "right")]
    if min(drops) < radius and max(drops) > 2 * radius:
        return "one limb ends near the fork instead of descending"
    # Compare at the SAME axial levels. Equal path indices need not be opposing sections.
    levels = np.arange(bif_z - min(drops), bif_z - radius, 1.0)
    if len(levels) < 2:
        return None
    paths, rs = [], []
    for k in ("left", "right"):
        z = cl[k][:, 2]
        order = np.argsort(z)
        paths.append(np.stack([np.interp(levels, z[order], cl[k][order, j]) for j in (0, 1)], 1))
        rs.append(np.interp(levels, z[order], radii[k][order]))
    collapsed = np.linalg.norm(paths[0] - paths[1], axis=1) < np.minimum(*rs)
    lab, _ = ndi.label(collapsed)
    if np.bincount(lab)[1:].max(initial=0) >= 2 * radius:
        return "limbs share one lumen axis over more than a trunk diameter"
    return None


def axial_sections(lumen, img, radius):
    """Component centres and equivalent radii in consecutive physical axial sections."""
    sp, origin = np.asarray(img.GetSpacing()), np.asarray(img.GetOrigin())
    sections = []
    for z in np.flatnonzero(lumen.any(axis=(1, 2)))[::-1]:
        labels, n = ndi.label(lumen[z])
        counts = np.bincount(labels.ravel(), minlength=n + 1)[1:]
        ids = np.flatnonzero(counts * sp[0] * sp[1] >= np.pi * (radius / 5) ** 2) + 1
        if len(ids):
            cyx = np.asarray(ndi.center_of_mass(lumen[z], labels, ids))
            xy = cyx[:, ::-1] * sp[:2] + origin[:2]
            sections.append(
                np.column_stack(
                    (
                        xy,
                        np.full(len(ids), origin[2] + sp[2] * z),
                        np.sqrt(counts[ids - 1] * sp[0] * sp[1] / np.pi),
                    )
                )
            )
    return sections


def follow(sections, start, step):
    track = [start]
    for section in sections:
        last = track[-1]
        dz = abs(last[2] - section[0, 2])
        if dz > 2 * step:
            break
        dist = np.linalg.norm(section[:, :2] - last[:2], axis=1)
        cost = dist + abs(section[:, 3] - last[3])
        i = cost.argmin()
        if dist[i] > min(last[3], section[i, 3]) + 2 * dz:
            break
        track.append(section[i])
    return np.asarray(track)


def recover_outlets(cl, radii, lumen, img, resample, reason=None):
    """Find a one-to-two lumen split whose daughters follow distinct pelvic outlets."""
    reason = reason or topology_problem(cl, radii)
    report = dict(trigger=reason, applied=False)
    if not reason:
        return cl, radii, cl["trunk"][0], report
    if not np.allclose(np.asarray(img.GetDirection()).reshape(3, 3), np.eye(3), atol=1e-3):
        report["review"] = "axial tracking needs an axis-aligned LPS grid"
        return cl, radii, cl["trunk"][0], report
    radius = max(1.0, float(np.median(radii["trunk"])))
    sp = img.GetSpacing()[2]
    sections = axial_sections(lumen, img, radius)
    best = None
    for i, (above, below) in enumerate(zip(sections, sections[1:])):
        if len(below) < 2 or above[0, 2] - below[0, 2] > 2 * sp:
            continue
        distances = cdist(below[:, :2], above[:, :2])
        for j, parent in enumerate(above):
            kids = np.flatnonzero(
                (distances.argmin(axis=1) == j) & (distances[:, j] <= parent[3] + below[:, 3] + 2 * sp)
            )
            if len(kids) < 2:
                continue
            paths = [follow(sections[i + 2 :], below[k], sp) for k in kids]
            for h, left in enumerate(paths):
                for right in paths[h + 1 :]:
                    n = min(len(left), len(right))
                    drop = parent[2] - max(left[-1, 2], right[-1, 2])
                    if drop < 2 * radius or np.any(
                        np.linalg.norm(left[:n, :2] - right[:n, :2], axis=1) < 1e-6
                    ):
                        continue
                    # A renal side branch cannot supply a pair of pelvic endpoints.
                    # In tortuous or aneurysmal iliacs, join the observed mask section
                    # to the existing distal path only where the two actually meet.
                    pelvic = sections[-1][0, 2] + (sections[0][0, 2] - sections[-1][0, 2]) / 3
                    paths_extended = []
                    lateral = left[-1, 0] > right[-1, 0]
                    for path, key in zip((left, right), ("left", "right") if lateral else ("right", "left")):
                        last = path[-1]
                        old = cl[key]
                        ix = int(np.argmin(np.linalg.norm(old - last[:3], axis=1)))
                        if np.linalg.norm(old[ix] - last[:3]) <= last[3] and old[-1, 2] < last[2] - radius:
                            tail = np.column_stack((old[ix + 1 :], radii[key][ix + 1 :]))
                            path = np.vstack([path, tail[tail[:, 2] < last[2]]])
                        paths_extended.append(path)
                    ext_l, ext_r = paths_extended
                    if max(ext_l[-1, 2], ext_r[-1, 2]) > pelvic:
                        continue
                    tips = sorted([ext_l[-1, 0], ext_r[-1, 0]])
                    if not tips[0] < parent[0] < tips[1] or tips[1] - tips[0] < 2 * radius:
                        continue
                    trunk = follow(sections[:i][::-1], parent, sp)
                    if trunk[-1, 2] < cl["trunk"][-1, 2] - radius:
                        continue
                    score = drop
                    if best is None or score > best[0]:
                        best = (score, trunk, ext_l, ext_r)
    if best is None:
        report["review"] = "no continuous bilateral pelvic outlets on this mask"
        return cl, radii, cl["trunk"][0], report
    _, trunk, left, right = best
    if left[-1, 0] < right[-1, 0]:
        left, right = right, left
    bif = trunk[0, :3]
    new, newr = {}, {}
    for name, p in zip(
        ("trunk", "left", "right"), (trunk, np.vstack([trunk[0], left]), np.vstack([trunk[0], right]))
    ):
        q = resample(p[:, :3], smooth_mm=2 * sp)
        q[0] = bif
        new[name] = q
        order = np.argsort(p[:, 2])
        newr[name] = np.interp(q[:, 2], p[order, 2], p[order, 3])
    residual = topology_problem(new, newr)
    if residual:
        report["review"] = residual
        return cl, radii, cl["trunk"][0], report
    report.update(applied=True, old_bif_mm=cl["trunk"][0].tolist(), new_bif_mm=bif.tolist())
    return new, newr, bif, report
