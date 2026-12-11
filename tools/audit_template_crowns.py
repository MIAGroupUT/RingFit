"""Read-only crown screening against an EHR-derived map using existing oriented fits."""

import argparse
import csv
import importlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))     # src/: utils/ and the numbered step modules
from utils.device_anatomy import has_distal_coverage
from utils.template_family import challenger
from utils.candidate_fits import family_review, template_coordinates

selection = importlib.import_module("10_candidate_selection")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "DATA"
LIB = DATA / "templates_centerlines"
OBJS = DATA / "templates"


def family(asset):
    return asset.rpartition("_")[0]


def locate(case, run, fallback):
    folder = run / case
    local = list(folder.glob("local/*/template_local.obj"))
    if len(local) == 1:
        return selection.vertices(local[0]), local[0].parent.name, "oriented local fit"
    if fallback:
        older = list((fallback / case).glob("local/*/template_local.obj"))
        if len(older) == 1:
            images = [
                sitk.ReadImage(str(d / "centerlines/image_oriented.nii.gz"))
                for d in (folder, fallback / case)
            ]
            if images[0].IsSameImageGeometryAs(images[1]):
                x, y = map(sitk.GetArrayViewFromImage, images)
                points = selection.vertices(older[0])
                if np.array_equal(x, y):
                    return points, older[0].parent.name, "fallback local fit on identical CT"
                if np.array_equal(x, y[::-1]):
                    orient = importlib.import_module("04_extract_image_centerlines")
                    return (
                        orient.flip_z_points(images[0], points),
                        older[0].parent.name,
                        "fallback local fit reflected onto verified CT",
                    )
    initial = list(folder.glob("init/*/template_bent_raw.obj"))
    if len(initial) == 1:
        return selection.vertices(initial[0]), initial[0].parent.name, "oriented initialization"
    raise ValueError("no usable registered or initial mesh for crown localization")


def scan(item, run, fallback, singleton):
    case, mapping = item
    mapped = mapping["template"]
    row = dict(
        case=case,
        ehr_device=mapping["device"],
        ehr_family=family(mapped),
        ehr_size_mm=mapping.get("mm"),
        ehr_mapped_asset=mapped,
    )
    try:
        points, fitted, pose = locate(case, run, fallback)
        row["pose_source"] = pose
        with np.load(LIB / fitted / "centerlines.npz") as axes:
            branch, _ = template_coordinates(selection.vertices(OBJS / (fitted + ".obj")), axes)
        prior = mapped
        with np.load(LIB / mapped / "centerlines.npz") as axes:
            partial_mesh = not has_distal_coverage(axes)
        row["partial_mapped_mesh"] = partial_mesh
        ct = selection.CT(run / case / "centerlines_stent", [points], "cpu")
        observed = family_review(points, branch, ct, OBJS / (prior + ".obj"), LIB)
        row.update(screen_status=observed["status"], screened_asset=prior)
        if "held_out_sector_ncc" not in observed:
            if partial_mesh:
                row["crown_review_required"] = True
            return row
        # The singleton family's only full asset equals its diameter-selected representative
        # whatever the measured diameter. Passing it leaves ALL families' diameter choices
        # independent of the EHR label. The crown location still comes from an existing fit.
        neutral = (
            observed
            if partial_mesh or prior == singleton
            else family_review(points, branch, ct, OBJS / (singleton + ".obj"), LIB)
        )
        if "held_out_sector_ncc" not in neutral:
            raise ValueError("independent-size screen has insufficient crown coverage")
        for prefix, screen in (("production", observed), ("neutral_size", neutral)):
            folds = screen["held_out_sector_ncc"]
            highest = screen["best_pattern"]
            decisive = challenger(
                {**screen, "mapped_template": None}
            )  # same strength rule for matches and disagreements
            wins = [max(folds, key=lambda k: folds[k][j]) for j in (0, 1)]
            row.update(
                {
                    prefix + "_top_asset": highest,
                    prefix + "_top_family": family(highest),
                    prefix + "_agrees_with_ehr": family(highest) == family(mapped),
                    prefix + "_matches_mapped_asset": highest == mapped,
                    prefix + "_fold1": wins[0],
                    prefix + "_fold2": wins[1],
                    prefix + "_same_fold_winner": wins[0] == wins[1],
                    prefix + "_decisive": decisive is not None,
                    prefix + "_held_out_ncc": json.dumps(folds, sort_keys=True),
                }
            )
        row["production_challenger"] = challenger(observed) or ""
        if partial_mesh:
            row["crown_review_required"] = challenger({**observed, "mapped_template": None}) != mapped
        row["crown_extent_mm"] = observed["crown_extent_mm"]
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        row["screen_status"] = f"unscorable: {exc}"
    return row


def table(file, rows, fields):
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, prefix):
    scored = [r for r in rows if prefix + "_top_family" in r]
    decisive = [r for r in scored if r[prefix + "_decisive"]]
    both = [r for r in scored if r[prefix + "_same_fold_winner"]]

    def agreement(group):
        return {"total": len(group), "agree": sum(r[prefix + "_agrees_with_ehr"] for r in group)}

    return dict(
        scored=agreement(scored),
        same_fold_winner=agreement(both),
        decisive=agreement(decisive),
        confusion={
            f: dict(Counter(r[prefix + "_top_family"] for r in scored if r["ehr_family"] == f))
            for f in sorted({r["ehr_family"] for r in scored})
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mapping", type=Path, default=DATA / "ALL_scans_oriented/device_mapping.json")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--fallback-run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    entries = sorted(json.loads(args.mapping.read_text())["images"].items())
    full = []
    for path in LIB.glob("*/centerlines.npz"):
        with np.load(path) as axes:
            if has_distal_coverage(axes):
                full.append(path.parent.name)
    singletons = [p for p in sorted(full) if sum(family(q) == family(p) for q in full) == 1]
    if not singletons:
        raise ValueError("the neutral-size screen needs a family with just one full asset")
    torch.set_num_threads(1)
    task = partial(scan, run=args.run, fallback=args.fallback_run, singleton=singletons[0])
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        rows = []
        for row in workers.map(task, entries):
            rows.append(row)
            print(len(rows), row["case"], row["screen_status"], flush=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    table(args.out / "all_scans.csv", rows, fields)
    table(
        args.out / "disagreements.csv",
        [
            r for r in rows if r.get("production_agrees_with_ehr") is False
            or (r.get("partial_mapped_mesh") and r.get("production_matches_mapped_asset") is False)
        ],
        fields,
    )
    table(args.out / "whole_fit_challengers.csv", [r for r in rows if r.get("production_challenger")], fields)
    result = dict(
        mapped=len(rows),
        production=summarize(rows, "production"),
        neutral_size=summarize(rows, "neutral_size"),
        pose_sources=dict(Counter(r.get("pose_source", "unavailable") for r in rows)),
        unscorable={r["case"]: r["screen_status"] for r in rows if "production_top_family" not in r},
    )
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
