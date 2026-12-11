"""Compare candidate wire coverage on the same oriented CT reference before publication."""

import importlib

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

from utils.device_anatomy import proximal_to_bifurcation


def common_scores(case, meshes, proximal_only=False):
    quality = importlib.import_module("12_registration_quality")
    folder = case / "centerlines_stent"
    img = sitk.ReadImage(str(case / "stent_mask" / "stent_struts.nii.gz"))
    mask = sitk.GetArrayFromImage(img) == 1
    quality.init.CUTOFF = "auto"
    excluded, _ = quality.init.cutoff_excluded(
        folder,
        np.asarray(img.GetSpacing()),
        np.asarray(img.GetDirection()).reshape(3, 3),
        np.asarray(img.GetOrigin()),
        np.zeros(3),
        mask.shape,
    )
    wires = quality.voxel_points(mask if excluded is None else mask & ~excluded, img)
    if not len(wires):
        return {}, 0
    with np.load(folder / "centerlines.npz") as cl:
        axes = [cl[k] for k in ("trunk", "left", "right")]
        if proximal_only:
            wires = wires[proximal_to_bifurcation(wires, cl)]
    if proximal_only:
        common = wires
    else:
        tree = cKDTree(np.vstack(axes))
        labels = np.repeat(np.arange(3), [len(x) for x in axes])
        arcs = np.concatenate([np.arange(len(x)) for x in axes])
        # Step 12's branchwise coverage convention, taking the union before
        # scoring so that extending or shortening a mesh cannot change its denominator.
        coverage = np.full(3, -1.0)
        for points in meshes.values():
            idx = tree.query(points[::4])[1]
            for k in range(3):
                arc = arcs[idx[labels[idx] == k]]
                if len(arc) >= 125:
                    coverage[k] = max(coverage[k], np.percentile(arc, 99))
        wi = tree.query(wires)[1]
        common = wires[arcs[wi] <= coverage[labels[wi]] + 3.0]
    if not len(common):
        return {}, 0
    measured = cKDTree(wires)
    scores = {}
    for name, points in meshes.items():
        if not len(points):
            return {}, len(common)
        stats = quality.tol_metrics(measured.query(points)[0], cKDTree(points).query(common)[0])
        scores[name] = stats[f"{quality.MAIN_TOL:g}mm"]["f1"]
    return scores, len(common)


def proximal_vertices(case, obj, points, vertices):
    """Exclude mesh legs by their original topology, then apply the common CT plane."""
    from utils.candidate_fits import template_coordinates
    with np.load(obj.parent.parent / "templates_centerlines" / obj.stem / "centerlines.npz") as axes:
        branch, _ = template_coordinates(vertices(obj), axes)
    with np.load(case / "centerlines_stent" / "centerlines.npz") as axes:
        return points[(branch == 0) & proximal_to_bifurcation(points, axes)]


def protect(case, obj, prior, source, report, review, vertices):
    base = case / "start_local" / obj.stem
    prior_winner = report.get("starting_mesh_selection", report["selected"])
    options = {"starting_fit": base}
    if prior_winner != "start":
        options["within_family"] = prior
    if source != prior:
        options["alternative_family"] = source
    if len(options) == 1:
        return base, obj.stem, {"status": "starting mesh retained"}
    meshes = {k: vertices(v / "template_local.obj") for k, v in options.items()}
    if review.get("comparison_region") == "proximal_to_stent_bifurcation":
        meshes = {k: proximal_vertices(case, obj, points, vertices) for k, points in meshes.items()}
        scores, count = common_scores(case, meshes, proximal_only=True)
    else:
        scores, count = common_scores(case, meshes)
    # Earlier options are the fallback on a tie or an unscorable automatic reference.
    key = max(options, key=lambda k: scores.get(k, 0.0))
    if "alternative_family" in options and key != "alternative_family":
        review["preferred_by_ct_correlation"] = review["alternative"]
        review["accepted"] = False
    if key == "starting_fit":
        report["selected"] = "start"
    elif key == "within_family":
        report["selected"] = prior_winner
    return (
        options[key],
        (review["alternative"] if key == "alternative_family" else obj.stem),
        {
            "common_reference_voxels": count,
            "f1_at_1p5mm": scores,
            "selected": key,
            "status": "scored" if scores else "no scorable wire reference; starting fit retained",
        },
    )
