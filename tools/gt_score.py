"""
Score pipeline runs against the stent GT masks (instead of the step 05 mask). The GT never enters the registration: it only replaces the reference of step 12.

  python tools/gt_score.py --gt-dir gt_annotation --runs <name>=<run folder> \
                     [--out gt_scores] [--stage local] [--cutoff auto] [--only CASE ...]

For every case with <gt-dir>/<case>/gt_struts.nii.gz (0 / 1, same grid as the scan) and every run that has that case:
  runs 12_registration_quality.py --stage <stage> --stent-dir <a folder holding the GT as stent_struts.nii.gz> and the run's own centerlines / meshes.
Outputs: <out>/<run>/<case>/ (step 12 output), <out>/gt_scores_long.csv (run, case, stage, P, R, F1@1.5, ...), and a printed table: mean F1 per run over the cases
that ALL runs have (fair comparison) plus the per-case F1.
CUTOFF: step 12 applies the extension cutoff (marker.json) of EACH RUN'S centerlines, so the part of the GT that is scored differs slightly between runs (see the
discussion: fix the cutoff once per case if you want the exact same region); --cutoff off scores the whole GT (annotate only up to the extension marker then).
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PY = sys.executable
ROOT = Path(__file__).resolve().parents[1]      # the code folder (this script lives in tools/)
DATA = ROOT.parent / "DATA"


def pick_template(run_case):
    loc = run_case / "local"
    c = sorted(p.name for p in loc.iterdir() if p.is_dir()) if loc.exists() else []
    return c[0] if c else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", default=str(DATA / "gt_annotation_testing"))
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir (pipeline output folders)")
    ap.add_argument("--out", default="gt_scores")
    ap.add_argument("--stage", default="local", choices=["init", "registered", "local"])
    ap.add_argument("--cutoff", default="auto", choices=["auto", "off"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--gt-name", default="gt_struts.nii.gz", help="file name of the GT mask in each case folder (use draft_struts.nii.gz only to TEST this script)")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    gt_root, out = Path(args.gt_dir).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name for p in gt_root.iterdir() if p.is_dir() and (p / args.gt_name).exists())
    if args.only:
        cases = [c for c in cases if c in args.only]
    print(f"{len(cases)} cases with {args.gt_name}")
    results = {}
    for name, rdir in runs.items():
        rdir = Path(rdir).resolve()
        for case in cases:
            rc = rdir / case
            tpl = pick_template(rc)
            if tpl is None:
                print(f"  {name} {case}: no local result, skipped")
                continue
            gt = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_root / case / args.gt_name)))
            ref = sitk.ReadImage(str(rc / "centerlines" / "image_oriented.nii.gz"))
            if gt.shape != tuple(ref.GetSize()[::-1]):
                print(f"  {name} {case}: GT grid {gt.shape} != image grid {ref.GetSize()[::-1]}, skipped")
                continue
            sd = out / name / case / "gt_stent_dir"
            sd.mkdir(parents=True, exist_ok=True)
            m = sitk.GetImageFromArray((gt > 0).astype(np.uint8))
            m.CopyInformation(ref)
            sitk.WriteImage(m, str(sd / "stent_struts.nii.gz"), True)
            cl = rc / "centerlines_stent"
            cl = cl if (cl / "centerlines.npz").exists() else rc / "centerlines"
            csv_p = out / name / case / "quality.csv"
            if csv_p.exists():
                csv_p.unlink()
            cmd = [PY, str(ROOT / "src" / "12_registration_quality.py"), "--stage", args.stage, "--no-gif", "--no-html", "--cutoff", args.cutoff,
                   "--image-dir", str(cl), "--stent-dir", str(sd), "--init-dir", str(rc / "init"), "--final-dir", str(rc / "final"),
                   "--local-dir", str(rc / "local"), "--template-obj", str(DATA / "templates" / f"{tpl}.obj"),
                   "--template-dir", str(DATA / "templates_centerlines" / tpl), "--out", str(out / name / case / "q"),
                   "--case-name", case, "--quality-csv", str(csv_p)]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            if r.returncode != 0 or not csv_p.exists():
                print(f"  {name} {case}: step 12 failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
                continue
            for row in csv.DictReader(open(csv_p)):
                if row["stage"] == args.stage:
                    results.setdefault(name, {})[case] = row
    long = out / "gt_scores_long.csv"
    with open(long, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "case", "stage", "precision@1.5mm", "recall@1.5mm", "f1@1.5mm", "mean_dist_template_to_ct_mm", "mean_dist_ct_to_template_mm"])
        for name, d in results.items():
            for case, r in sorted(d.items()):
                w.writerow([name, case, args.stage, r["precision@1.5mm"], r["recall@1.5mm"], r["f1@1.5mm"], r["mean_dist_template_to_ct_mm"], r["mean_dist_ct_to_template_mm"]])
    if not results:
        print("nothing scored")
        return
    common = sorted(set.intersection(*[set(d) for d in results.values()]))
    print(f"\nF1@1.5 mm at stage '{args.stage}' against {args.gt_name}, mean over the {len(common)} cases that all runs have:")
    for name, d in results.items():
        if common:
            v = np.array([[float(d[c][k]) for k in ("f1@1.5mm", "precision@1.5mm", "recall@1.5mm", "mean_dist_template_to_ct_mm")] for c in common])
            print(f"  {name:12s} F1 {v[:, 0].mean():.3f}  P {v[:, 1].mean():.3f}  R {v[:, 2].mean():.3f}  dist {v[:, 3].mean():.2f} mm   (all own cases: {len(d)})")
    if common:
        print("\nper case F1:  " + "  ".join(f"{n:>8s}" for n in results))
        for c in common:
            print(f"  {c:32s}" + "  ".join(f"{float(results[n][c]['f1@1.5mm']):8.3f}" for n in results))
    print(f"\nlong table: {long}")


if __name__ == "__main__":
    main()
