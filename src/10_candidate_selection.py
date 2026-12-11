"""Candidate selection (step 10). All hypotheses use one CT scoring grid and extension cutoff."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk
import torch
import trimesh

from utils import candidate_fits, template_family
from project_paths import SRC_ROOT, TEMPLATE_CENTERLINES_DIR

phase = importlib.import_module("08_global_phase_search")
TMP = Path(os.environ.get("RINGFIT_TMP", Path.home() / "tmp"))
MIN_NCC_GAIN = 0.002
ALT_SCORE_GAP = 0.10
KNOT_MM = 10.0


def read_json(path):
    return json.loads(path.read_text())


def vertices(path):
    mesh = trimesh.load(str(path), force="mesh", process=False)
    return np.asarray(mesh.vertices)


def run(script, *args):
    subprocess.run([sys.executable, str(SRC_ROOT / script), *map(str, args)], check=True)


class CT:
    def __init__(self, folder, starts, device):
        img = sitk.ReadImage(str(folder / "image_oriented.nii.gz"))
        mask = sitk.ReadImage(str(folder / "mask_oriented.nii.gz"))
        sp = np.asarray(img.GetSpacing())
        direction = np.asarray(img.GetDirection()).reshape(3, 3)
        origin = np.asarray(img.GetOrigin())
        idx = ((np.concatenate(starts) - origin) @ direction) / sp
        lo = np.maximum(0, np.floor(idx.min(0) - 16 / sp).astype(int))
        hi = np.minimum(img.GetSize(), np.ceil(idx.max(0) + 16 / sp).astype(int) + 1)
        size = (hi - lo).tolist()
        hu = sitk.GetArrayFromImage(sitk.RegionOfInterest(img, size, lo.tolist())).astype(np.float32)
        lum = sitk.GetArrayFromImage(sitk.RegionOfInterest(mask, size, lo.tolist())) == 1
        settings = SimpleNamespace(shell_mm=6, bg_mm=2.5, noise_k=5, bulky_hu=500, ev_sigma_mm=0.5)
        evidence, _ = phase.build_evidence(hu, lum, sp[::-1], settings, device)
        phase.init.CUTOFF = "auto"
        excluded, _ = phase.init.cutoff_excluded(folder, sp, direction, origin, lo, hu.shape)
        valid = np.ones(hu.shape, bool) if excluded is None else ~excluded
        self.roi = torch.as_tensor(valid, device=device)
        self.evidence = torch.as_tensor(evidence, device=device)[self.roi]
        self.sample = phase.VolSampler(evidence * valid, sp, direction, origin, lo, device)
        self.render = phase.Renderer(hu.shape, sp, direction, origin, lo, np.maximum(0.5, 0.45 * sp), device)
        self.cl = dict(np.load(folder / "centerlines.npz"))
        self.origin, self.direction, self.offset = origin, direction, lo
        self.spacing = sp
        self.device = device

    @torch.no_grad()
    def score(self, points):
        x = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        return float(phase.ncc(self.render(x)[self.roi], self.evidence))


def profile_target(points, ct):
    """Fit continuous, branch-blended axial/roll profiles to CT. Use monotone axial maps."""
    model = phase.PhaseModel(points, ct.cl, 25, 5, ct.device)
    controls = [torch.zeros((int(np.ceil(b["n"] / KNOT_MM)) + 1, 2),
                            device=ct.device, requires_grad=True) for b in model.br]
    ids = torch.randperm(len(points), generator=torch.Generator().manual_seed(7))[:12000].to(ct.device)
    scale = torch.tensor([4., np.deg2rad(20)], dtype=torch.float32, device=ct.device)

    def positions(sel):
        result = model.X0[sel].clone()
        for k, b in enumerate(model.br):
            arc = b["i"][sel] / KNOT_MM
            i = arc.long()
            # Bounded shifts (+/-4 mm) at knots 10 mm apart keep adjacent knots ordered.
            values = controls[k].tanh() * scale
            offset = torch.lerp(values[i], values[i + 1], (arc - i)[:, None])
            moved = model._pos(k, offset[:, 0], offset[:, 1], sel)
            result = result + model.w[sel, k:k+1] * (moved - model.base[k][sel])
        return result

    opt = torch.optim.Adam(controls, lr=0.065)
    for _ in range(65):
        opt.zero_grad()
        x = positions(ids)
        smooth = sum(c.tanh().diff(dim=0).square().mean() for c in controls)
        loss = -ct.sample(x).mean() + 0.012 * smooth
        loss.backward()
        opt.step()
    with torch.no_grad():
        return positions(slice(None)).cpu().numpy(), {
            name: (c.tanh() * scale).cpu().tolist() for name, c in zip(phase.BRANCHES, controls)}


def refine(args, scratch):
    case, obj = args.case_dir.resolve(), args.template_obj.resolve()
    tpl = obj.stem
    td = TEMPLATE_CENTERLINES_DIR / tpl
    folder = case / "centerlines_stent"
    base = case / "start_local" / tpl
    final = case / "final" / tpl
    registered = final / "template_registered.obj"
    baseline = base / "template_local.obj"
    report = read_json(final / "registration_report.json")
    phase_report = read_json(case / "phase" / tpl / "phase_report.json")
    bif = read_json(folder / "centerline_refine_report.json")["stent_bif"]
    alt = final / "template_registered_alt.obj"
    starts = {"registered": registered}
    scores = [v["after"]["score"] for v in report["results"].values()]
    if alt.exists() and len(scores) == 2 and max(scores) - min(scores) <= ALT_SCORE_GAP:
        starts["alternate"] = alt
    # A moved Y with sparse two-ring support has a second anatomical interpretation.
    if bif["moved"] and bif["two_ring_slabs"] < 0.5 * bif["stent_bif_arc_mm"]:
        lumen = case / "centerlines"
        run("06_init_template_on_image.py", "--physics", "--phys-harder", "--pre-mm", 200,
            "--roll-range-deg", args.roll_deg, "--stent-dir", case / "stent_mask", "--image-dir", lumen,
            "--obj", obj, "--template-dir", td, "--out", scratch / "lumen_init", "--scores-csv", scratch / "scores.csv")
        run("07_register_template_to_image.py", "--harder", "--init-dir", scratch / "lumen_init",
            "--image-dir", lumen, "--obj", obj, "--template-dir", td, "--out", scratch / "lumen_final",
            "--scores-csv", scratch / "scores.csv")
        starts["lumen_y"] = scratch / "lumen_final" / tpl / "template_registered.obj"

    # Only use a cross-section-supported device divider for the anchored alternative.
    init_report = read_json(case / "init" / tpl / "init_report.json")
    decision = int(init_report["chosen_hypothesis"])
    if report["best"] == "alt":
        decision = 3 - decision
    pose = next(v for k,v in init_report.items() if k.startswith(f"hypothesis_{decision}_"))
    with np.load(folder / "centerlines.npz") as axes:
        local_radius = float(np.median([np.median(axes[k+"_radius"][:10]) for k in ("left","right")]))
    if (bif["moved"] and bif["two_ring_slabs"] >= 0.5*bif["stent_bif_arc_mm"]
            and abs(pose["axial_shift_mm"]) > local_radius):
        run("06_init_template_on_image.py", "--physics", "--phys-harder", "--pre-mm", 200,
            "--divider-window-mm", local_radius, "--roll-range-deg", args.roll_deg, "--image-dir", folder,
            "--obj", obj, "--template-dir", td, "--out", scratch / "divider_init", "--scores-csv", scratch / "scores.csv")
        run("07_register_template_to_image.py", "--harder", "--init-dir", scratch / "divider_init", "--image-dir", folder,
            "--obj", obj, "--template-dir", td, "--out", scratch / "divider_final", "--scores-csv", scratch / "scores.csv")
        starts["device_divider"] = scratch / "divider_final" / tpl / "template_registered.obj"

    faces = trimesh.load(str(obj), force="mesh", process=False).faces
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ct = CT(folder, [vertices(p) for p in [*starts.values(), baseline]], device)
    records = {}
    paths = {}
    fine = ["--fine-qc"] if args.fine_qc else []

    def record(name, directory, fallback):
        path = directory / "template_local.obj"
        lr = read_json(directory / "local_report.json")
        ncc = ct.score(vertices(path))
        if not np.isfinite(ncc):
            raise ValueError(f"non-finite CT score for {name}")
        stretch = lr["edge_extremes_after"]["frac_gt_1p2"]
        flip = lr["flipped_triangle_fraction"]
        records[name] = dict(ncc=ncc, stretched_fraction=stretch, flipped_fraction=flip,
                             eligible=(stretch <= 0.01 and flip <= 0.05), status=lr["status"],
                             start=fallback)
        paths[name] = directory
        print(f"candidate {name}: NCC {ncc:.5f}, stretch {stretch:.5f}, flip {flip:.5f}", flush=True)

    def fit(name, start, target=None, label="registered", weights=None):
        destination = scratch / name
        flags = ["--preset", "phase", "--fallback-mesh", start] if target is not None else []
        if weights is not None:
            wfile = scratch / f"{name}_weights.npy"
            np.save(wfile, weights)
            flags.extend(["--regional-weights", wfile])
        run("09_local_register_image.py", "--mesh", target or start, "--image-dir", folder,
            "--template-obj", obj, "--out", destination, *flags, *fine)
        record(name, destination / tpl, label)

    def best():
        eligible = [k for k, r in records.items() if r["eligible"]]
        if eligible:
            winner = max(eligible, key=lambda k: records[k]["ncc"])
            if records[winner]["ncc"] > records["start"]["ncc"] + MIN_NCC_GAIN:
                return winner
        return "start"

    record("start", base, "registered")
    if any(v["applied"] for v in phase_report["branches"].values()):
        fit("zero_phase", registered)
    branches = phase_report["branches"]
    threshold = phase_report["settings"]["min_gain"]
    if any(0.5 * threshold <= v["gain"] < threshold for v in branches.values()):
        model = phase.PhaseModel(vertices(registered), ct.cl, phase_report["settings"]["ramp_mm"],
                                 phase_report["settings"]["blend_mm"], device)
        proposals = [branches.get(b, {}) for b in phase.BRANCHES]
        shift = [v["shift_mm"] if v.get("gain", 0) >= 0.5 * threshold else 0 for v in proposals]
        roll = [v["roll_deg"] if v.get("gain", 0) >= 0.5 * threshold else 0 for v in proposals]
        target = scratch / "close_phase.obj"
        phase.init.save_mesh(target, model.positions(shift, np.deg2rad(roll)).cpu().numpy(), faces)
        del model
        fit("close_phase", registered, target)
    for name, start in starts.items():
        if name != "registered":
            fit(name, start, label=name)

    parent = best()
    current = paths[parent] / "template_local.obj"
    target = scratch / "ring_profile.obj"
    points, profile = profile_target(vertices(current), ct)
    phase.init.save_mesh(target, points, faces)
    fit("ring_profile", current, target, parent)
    # Test cumulative folding against the corresponding registered geometry as well.
    start_key = records[parent]["start"]
    tensor = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)
    flip = phase.reg.flipped_fraction(tensor(vertices(starts[start_key]), torch.float32),
                                      tensor(vertices(paths["ring_profile"] / "template_local.obj"), torch.float32),
                                      tensor(faces.copy(), torch.long))
    records["ring_profile"]["flipped_from_registered"] = flip
    records["ring_profile"]["eligible"] &= flip <= 0.05
    winner = best()
    rest = vertices(obj)
    with np.load(td / "centerlines.npz") as axes:
        branch, template_arc = candidate_fits.template_coordinates(rest, axes)
    geometry = {}
    for candidate, propose in (("distinct_limbs", candidate_fits.limb_targets), ("trunk_radius", candidate_fits.trunk_radius)):
        source = winner
        start = paths[source] / "template_local.obj"
        coords, weights, audit = propose(vertices(start), branch, template_arc, ct)
        geometry[candidate] = audit
        if coords is None:
            continue
        target = scratch / f"{candidate}_target.obj"
        phase.init.save_mesh(target, coords, faces)
        fit(candidate, start, target, source, weights)
        ancestor = source
        while ancestor not in starts:
            ancestor = records[ancestor]["start"]
        flip = phase.reg.flipped_fraction(tensor(vertices(starts[ancestor]), torch.float32),
                                          tensor(vertices(paths[candidate] / "template_local.obj"), torch.float32),
                                          tensor(faces.copy(), torch.long))
        records[candidate]["flipped_from_registered"] = flip
        records[candidate]["eligible"] &= flip <= 0.05
        winner = best()
    geometry["family_review"] = candidate_fits.family_review(vertices(paths[winner] / "template_local.obj"),
                                                         branch, ct, obj, td.parent)
    geometry["pelvic_outlets"] = read_json(case / "centerlines" / "centerlines.json").get("pelvic_outlets")
    geometry["refined_outlets"] = read_json(folder / "centerline_refine_report.json").get("pelvic_outlets")
    output = case / "within_family" / tpl
    output.mkdir(parents=True, exist_ok=True)
    # The completion marker is published last. All QC files follow the selected mesh.
    marker = output / "selection_report.json"
    marker.unlink(missing_ok=True)
    for optional in ("template_local_qc_fine.nii.gz", "image_fine_for_qc_local.nii.gz"):
        if not (paths[winner] / optional).is_file():
            (output / optional).unlink(missing_ok=True)
    for src in paths[winner].iterdir():
        if src.is_file():
            shutil.copy2(src, output / src.name)
    marker_tmp = output / ".selection_report.json"
    marker_tmp.write_text(json.dumps(dict(selected=winner, candidates=records, anatomy=geometry, knot_mm=KNOT_MM,
        ring_parent=parent, profile_mm_radians=profile, ncc_min_gain=MIN_NCC_GAIN,
        alternate_score_gap=ALT_SCORE_GAP), indent=2))
    os.replace(marker_tmp, marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True, type=Path)
    parser.add_argument("--template-obj", required=True, type=Path)
    parser.add_argument("--fine-qc", action="store_true")
    parser.add_argument("--roll-deg", default=60, type=float)
    parser.add_argument("--within-family-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stent-selection-", dir=TMP) as work:
        refine(args, Path(work))
    if not args.within_family_only:
        template_family.select(args.case_dir.resolve(), args.template_obj.resolve(), args.roll_deg,
                        ["--fine-qc"] if args.fine_qc else [], run, CT, vertices, phase.ncc, MIN_NCC_GAIN)
