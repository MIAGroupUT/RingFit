"""Conservative full-device challenge after screening crown patterns on held-out sectors."""

import json
import os
import shutil
import subprocess
from uuid import uuid4

from utils import wire_guard
from utils.device_anatomy import has_distal_coverage, proximal_only_asset, proximal_to_bifurcation
from project_paths import TEMPLATE_DIR, TEMPLATE_CENTERLINES_DIR

import numpy as np
from scipy.spatial import cKDTree
import torch


def challenger(screen):
    folds = screen.get("held_out_sector_ncc", {})
    if len(folds) < 2:
        return None
    best = screen["best_pattern"]
    if best == screen["mapped_template"]:
        return None
    win = np.asarray(folds[best])
    if not np.isfinite(win).all():
        return None
    # Require a margin over every competitor in both sectors that exceeds
    # the between-sector variability of either pattern.
    for name, scores in folds.items():
        if name == best:
            continue
        other = np.asarray(scores)
        if not np.isfinite(other).all() or min(win - other) <= max(np.ptp(win), np.ptp(other)):
            return None
    return best


def regional_ncc(ct, meshes, ncc):
    """Score both complete meshes on the same image-defined branch regions and crop."""
    idx = torch.nonzero(ct.roi, as_tuple=False).cpu().numpy()
    names = ("trunk", "left", "right")
    axes = [ct.cl[k] for k in names]
    tree = cKDTree(np.vstack(axes))
    lbl = np.repeat(np.arange(3), [len(a) for a in axes])
    part = np.empty(len(idx), np.int8)
    for start in range(0, len(idx), 200000):
        sl = slice(start, start + 200000)
        xyz = ct.origin + ((idx[sl, ::-1] + ct.offset) * ct.spacing) @ ct.direction.T
        part[sl] = lbl[tree.query(xyz)[1]]
    regions = {name: torch.as_tensor(part == k, device=ct.device) for k, name in enumerate(names)}
    scores = {}
    with torch.no_grad():
        for name, points in meshes.items():
            render = ct.render(torch.as_tensor(points, dtype=torch.float32, device=ct.device))[ct.roi]
            scores[name] = {"whole": float(ncc(render, ct.evidence))}
            for branch, roi in regions.items():
                if not bool(roi.any()) or float(ct.evidence[roi].std(unbiased=False)) == 0:
                    scores[name][branch] = None
                else:
                    scores[name][branch] = float(ncc(render[roi], ct.evidence[roi]))
    return scores


def proximal_ncc(ct, meshes, ncc):
    """Render only proximal mesh vertices and score above the same image bifurcation."""
    idx = torch.nonzero(ct.roi, as_tuple=False).cpu().numpy()
    keep = np.empty(len(idx), dtype=bool)
    for start in range(0, len(idx), 200000):
        sl = slice(start, start + 200000)
        xyz = ct.origin + ((idx[sl, ::-1] + ct.offset) * ct.spacing) @ ct.direction.T
        keep[sl] = proximal_to_bifurcation(xyz, ct.cl)
    if keep.sum() < 2:
        return {}
    mask = torch.as_tensor(keep, device=ct.device)
    evidence = ct.evidence[mask]
    if not bool(evidence.std(unbiased=False) > 0):
        return {}
    scores = {}
    with torch.no_grad():
        for name, points in meshes.items():
            render = ct.render(torch.as_tensor(points, dtype=torch.float32, device=ct.device))[ct.roi][mask]
            score = float(ncc(render, evidence))
            if not np.isfinite(score):
                return {}
            scores[name] = {"proximal": score}
    return scores


def fit_alternative(case, candidate, roll_deg, fine, run):
    work = case / "template_review" / candidate
    obj = TEMPLATE_DIR / (candidate + ".obj")
    td = TEMPLATE_CENTERLINES_DIR / candidate
    folder = case / "centerlines_stent"
    work.mkdir(parents=True, exist_ok=True)
    for name in ("centerlines", "centerlines_stent", "stent_mask"):
        dest = work / name
        if not dest.exists():
            dest.symlink_to(os.path.relpath((case / name).resolve(), dest.parent), target_is_directory=True)
    run(
        "06_init_template_on_image.py",
        "--physics",
        "--phys-harder",
        "--pre-mm",
        200,
        "--roll-range-deg",
        roll_deg,
        "--stent-dir",
        case / "stent_mask",
        "--image-dir",
        folder,
        "--obj",
        obj,
        "--template-dir",
        td,
        "--out",
        work / "init",
        "--scores-csv",
        work / "scores.csv",
        *fine
    )
    run(
        "07_register_template_to_image.py",
        "--harder",
        "--init-dir",
        work / "init",
        "--image-dir",
        folder,
        "--obj",
        obj,
        "--template-dir",
        td,
        "--out",
        work / "final",
        "--scores-csv",
        work / "scores.csv",
        *fine
    )
    registered = work / "final" / candidate / "template_registered.obj"
    run(
        "08_global_phase_search.py",
        "--mesh",
        registered,
        "--template-obj",
        obj,
        "--template-dir",
        td,
        "--image-dir",
        folder,
        "--out",
        work / "phase",
    )
    run(
        "09_local_register_image.py",
        "--mesh",
        registered,
        "--phase-dir",
        work / "phase",
        "--template-obj",
        obj,
        "--image-dir",
        folder,
        "--out",
        work / "start_local",
        *fine
    )
    # Give the challenger the same within-family registration and regional
    # refinement as the incumbent before comparing them on a common CT crop.
    run(
        "10_candidate_selection.py",
        "--within-family-only",
        "--case-dir",
        work,
        "--template-obj",
        obj,
        "--roll-deg",
        roll_deg,
        *fine
    )
    return work / "within_family" / candidate


def physical_fit(path):
    qc = json.loads((path / "local_report.json").read_text())
    return qc["edge_extremes_after"]["frac_gt_1p2"] <= 0.01 and qc["flipped_triangle_fraction"] <= 0.05


def select_partial(case, obj, prior, alt, report, review, ct_type, vertices, ncc, min_gain):
    source, template, guard = wire_guard.protect(case, obj, prior, prior, report, review, vertices)
    review["mapped_fit_wire_guard"] = guard
    if alt is not None:
        other = review["alternative"]
        meshes = {}
        for name, folder in [(template, source), (other, alt)]:
            points = vertices(folder / "template_local.obj")
            meshes[name] = wire_guard.proximal_vertices(case, obj.with_stem(name), points, vertices)
        scores = {}
        if all(len(points) for points in meshes.values()):
            ct = ct_type(case / "centerlines_stent", list(meshes.values()),
                         "cuda" if torch.cuda.is_available() else "cpu")
            scores = proximal_ncc(ct, meshes, ncc)
        wire, count = wire_guard.common_scores(case, meshes, proximal_only=True)
        guard = dict(f1_at_1p5mm=wire, common_reference_voxels=count, region=review["comparison_region"])
        physical = physical_fit(alt)
        accept = bool(physical and scores and wire and wire[other] > wire[template]
                      and scores[other]["proximal"] > scores[template]["proximal"] + min_gain)
        review.update(common_ct_ncc=scores, physical_constraints_pass=physical, accepted=accept,
                      alternative_refinement=json.loads((alt / "selection_report.json").read_text())["selected"])
        if accept:
            source, template = alt, other
            report["starting_mesh_selection"] = report["selected"]
            report["selected"] = "alternative_family"
        guard["selected"] = template
    review["crown_review_required"] = review["crown_preference"] != template
    with np.load(obj.parent.parent / "templates_centerlines" / template / "centerlines.npz") as axes:
        review["distal_coverage"] = "full mesh" if has_distal_coverage(axes) else "unmodelled beyond supplied mesh"
    publish(case, obj, source, template, guard, report, review)


def select(case, obj, roll_deg, fine, run, ct_type, vertices, ncc, min_gain):
    prior = case / "within_family" / obj.stem
    report = json.loads((prior / "selection_report.json").read_text())
    screen = report["anatomy"]["family_review"]
    partial = proximal_only_asset(obj)
    other = challenger(screen)
    source = prior
    review = {"triggered": bool(other), "starting_template": obj.stem}
    if partial:
        review.update(comparison_region="proximal_to_stent_bifurcation", crown_screen=screen,
                      crown_preference=challenger({**screen, "mapped_template": None}))
    alt = None
    if other:
        review["alternative"] = other
        try:
            alt = fit_alternative(case, other, roll_deg, fine, run)
        except subprocess.CalledProcessError as e:
            review.update(
                alternative=other, accepted=False, failed_stage=str(e.cmd[1]), returncode=e.returncode
            )
            alt = None
    if partial:
        select_partial(case, obj, prior, alt, report, review, ct_type, vertices, ncc, min_gain)
        return
    if alt is not None:
        meshes = {
            name: vertices(path / "template_local.obj") for name, path in [(obj.stem, prior), (other, alt)]
        }
        ct = ct_type(case / "centerlines_stent", list(meshes.values()),
                     "cuda" if torch.cuda.is_available() else "cpu")
        scores = regional_ncc(ct, meshes, ncc)
        base, proposed = scores[obj.stem], scores[other]
        physical = physical_fit(alt)
        accept = (
            physical and proposed["whole"] > base["whole"] + min_gain
            and all(proposed[k] is not None and base[k] is not None and proposed[k] > base[k]
                    for k in ("trunk", "left", "right"))
        )
        review["alternative_refinement"] = json.loads((alt / "selection_report.json").read_text())["selected"]
        review.update(
            alternative=other, common_ct_ncc=scores, physical_constraints_pass=physical, accepted=bool(accept)
        )
        if accept:
            source = alt
            report["starting_mesh_selection"] = report["selected"]
            report["selected"] = "alternative_family"
    source, template, guard = wire_guard.protect(case, obj, prior, source, report, review, vertices)
    publish(case, obj, source, template, guard, report, review)


def publish(case, obj, source, template, guard, report, review):
    review["wire_guard"] = guard
    review["selected_geometry"] = template
    review["final_scoring_region"] = (
        "proximal_to_stent_bifurcation" if proximal_only_asset(obj.with_stem(template))
        else "full_device"
    )
    report["anatomy"]["full_family_comparison"] = review
    report["selected_template"] = template
    output = case / "local" / template
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "selection_report.json"
    marker.unlink(missing_ok=True)
    for optional in ("template_local_qc_fine.nii.gz", "image_fine_for_qc_local.nii.gz"):
        if not (source / optional).is_file():
            (output / optional).unlink(missing_ok=True)
    for src in source.iterdir():
        if src.is_file() and src.name != "selection_report.json":
            shutil.copy2(src, output / src.name)
    # Keep local/ unambiguous when a subsequent run chooses a different family.
    for previous in (case / "local").iterdir():
        if previous != output and (previous / "selection_report.json").is_file():
            archive = case / "template_review" / "previous"
            archive.mkdir(parents=True, exist_ok=True)
            target = archive / (previous.name + "-" + uuid4().hex)
            os.replace(previous, target)
    for path, value in [(marker, report), (case / "family_selection.json", review)]:
        tmp = path.with_name("." + path.name)
        tmp.write_text(json.dumps(value, indent=2))
        os.replace(tmp, path)
