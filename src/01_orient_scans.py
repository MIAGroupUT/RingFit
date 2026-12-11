"""
Step 01 (run once after step 00 segmentation): write a canonical, upright copy of every scan + its nnU-Net masks.

Why: 10 of 31 scans have a header orientation LPI and, after reordering to LPS, show the anatomy upside down (the aorta below the iliac legs).
Step 04 used to detect this from the tree centerline (trunk end inferior to the bifurcation), which depends on the centerline and fails when the
tree centerline fails. Here the decision comes from the lumen MASK only (no centerline), is cross-checked against the header, and is done
once, so every later step can assume: axes x:L, y:P, z:S (LPS, identity direction), patient upright.

What it does per case (scan.nii.gz, mask_000.nii.gz, mask_001.nii.gz if present):
  1. reorder scan and masks to LPS (physical coordinates unchanged: sitk.DICOMOrient)
  2. upright test on the lumen mask (label 1), see upright_test(): the two-leg region (slices with >= 2 separate lumen components) must lie
     INFERIOR to the single, wide trunk region (aorta). If not, mirror the voxel content along z (header kept), exactly like step 04's flip_z_content,
     so the resulting physical space is the same as step 04's "upright LPS space" (existing results stay comparable).
  3. write <out-root>/<case>/{scan,mask_000,mask_001}.nii.gz and orientation.json (header orientation, decision, test numbers, agreement with header)
The input folder is never modified. A summary <out-root>/orientation_report.tsv lists every case; rows with status CHECK need a visual look:
  CHECK = the mask test and the header rule disagree, or the mask test was ambiguous / impossible (then the header rule is used for the decision).
Header rule (empirical on this data set): header LPI -> upside down, header LPS -> upright. Not used for the decision unless the mask test is ambiguous.

  python src/01_orient_scans.py --scan-root ../DATA/ALL_scans --out-root ../DATA/ALL_scans_oriented [--only CASE ...] [--force]
Ground-truth stent masks: apply the SAME orientation to them (this script writes the decision to orientation.json; or draw the GT on the oriented scan).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from project_paths import ORIENTED_SCAN_ROOT, RAW_SCAN_ROOT

MASKS = ("mask_000.nii.gz", "mask_001.nii.gz")
MIN_COMP_MM2 = 30.0      # a lumen cross-section component smaller than this does not count as a leg / trunk (side branches, noise)
MIN_MARGIN_MM = 10.0     # |z_trunk - z_legs| below this = ambiguous
HEADER_UPSIDE_DOWN = {"LPI"}   # header orientations known (in this data set) to come with an upside-down anatomy


def flip_z_content(img):
    """Mirror the voxel content along z while keeping the header (same as step 04)."""
    out = sitk.GetImageFromArray(np.ascontiguousarray(sitk.GetArrayFromImage(img)[::-1]))
    out.CopyInformation(img)
    return out


def upright_test(mask_lps):
    """Mask-only test on an LPS mask (z = superior). Returns dict(verdict in {'upright','upside_down','ambiguous'}, numbers).
    Per axial slice: the connected lumen components (cross-section >= MIN_COMP_MM2). Legs = slices with >= 2 such components (the two iliac /
    stent limbs); trunk = slices with exactly 1 component whose area is >= 60 % of the largest single-component area (the aorta, the widest tube).
    Upright means the trunk lies superior (higher z) to the legs."""
    lumen = sitk.GetArrayFromImage(mask_lps) == 1            # (z, y, x)
    sx, sy, sz = mask_lps.GetSpacing()
    pix = sx * sy
    org_z = mask_lps.GetOrigin()[2]
    n1, n2, areas1, z1, z2 = 0, 0, [], [], []
    for k in range(lumen.shape[0]):
        sl = lumen[k]
        if not sl.any():
            continue
        lab, n = ndi.label(sl)
        if n == 0:
            continue
        a = ndi.sum(sl, lab, index=np.arange(1, n + 1)) * pix
        big = a[a >= MIN_COMP_MM2]
        zk = org_z + k * sz
        if len(big) >= 2:
            z2.append(zk)
        elif len(big) == 1:
            areas1.append(float(big[0])); z1.append(zk)
    out = dict(n_slices_one=len(z1), n_slices_two=len(z2))
    if len(z1) < 5 or len(z2) < 5:
        out.update(verdict="ambiguous", reason="too few one-component or two-component slices")
        return out
    areas1, z1 = np.array(areas1), np.array(z1)
    wide = areas1 >= 0.6 * areas1.max()
    z_trunk = float(np.median(z1[wide])) if wide.sum() >= 3 else float(np.median(z1))
    z_legs = float(np.median(z2))
    out.update(z_trunk_mm=round(z_trunk, 1), z_legs_mm=round(z_legs, 1), margin_mm=round(z_trunk - z_legs, 1))
    if abs(z_trunk - z_legs) < MIN_MARGIN_MM:
        out.update(verdict="ambiguous", reason=f"trunk and legs closer than {MIN_MARGIN_MM} mm in z")
    else:
        out.update(verdict="upright" if z_trunk > z_legs else "upside_down")
    return out


def process_case(case_dir, out_dir, force):
    scan_p = case_dir / "scan.nii.gz"
    mask_p = case_dir / MASKS[0]
    if not scan_p.exists() or not mask_p.exists():
        return None, "missing scan.nii.gz or mask_000.nii.gz"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "orientation.json").exists() and not force:
        return json.load(open(out_dir / "orientation.json")), "skipped (done)"
    img0 = sitk.ReadImage(str(scan_p))
    header = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(img0.GetDirection())
    img = sitk.DICOMOrient(img0, "LPS")
    masks = {}
    for name in MASKS:
        p = case_dir / name
        if p.exists():
            m = sitk.ReadImage(str(p))
            if m.GetSize() != img0.GetSize():
                m = sitk.Resample(m, img0, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            masks[name] = sitk.DICOMOrient(m, "LPS")
    test = upright_test(masks[MASKS[0]])
    header_says_flip = header in HEADER_UPSIDE_DOWN
    if test["verdict"] == "ambiguous":
        flip, status, why = header_says_flip, "CHECK", f"mask test ambiguous ({test.get('reason')}); used the header rule"
    else:
        flip = test["verdict"] == "upside_down"
        if flip == header_says_flip:
            status, why = "ok", "mask test and header rule agree"
        else:
            status, why = "CHECK", "mask test and header rule DISAGREE; used the mask test"
    if flip:
        img = flip_z_content(img)
        masks = {k: flip_z_content(v) for k, v in masks.items()}
    sitk.WriteImage(img, str(out_dir / "scan.nii.gz"), True)
    for name, m in masks.items():
        sitk.WriteImage(m, str(out_dir / name), True)
    info = dict(case=case_dir.name, header_orientation=header, z_flipped=bool(flip), status=status, note=why, mask_test=test,
                header_rule_says_flip=header_says_flip,
                note_gt="apply the same reorder to LPS and, if z_flipped, flip_z_content (mirror voxel content along z, keep header) to any GT mask")
    json.dump(info, open(out_dir / "orientation.json", "w"), indent=1)
    return info, status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-root", default=str(RAW_SCAN_ROOT))
    ap.add_argument("--out-root", default=str(ORIENTED_SCAN_ROOT))
    ap.add_argument("--only", nargs="*", default=None, help="only these case names")
    ap.add_argument("--force", action="store_true", help="redo cases that already have orientation.json")
    args = ap.parse_args()
    root, out = Path(args.scan_root), Path(args.out_root)
    if not root.is_dir():
        ap.error(f"scan root does not exist: {root}; use --scan-root for raw CTs stored elsewhere")
    if out.resolve() == root.resolve():
        sys.exit("--out-root must differ from --scan-root (the raw data is never modified)")
    out.mkdir(parents=True, exist_ok=True)
    for f in root.iterdir():
        if f.is_file():      # device_mapping.json, README etc. next to the cases
            shutil.copy2(f, out / f.name)
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if args.only and d.name not in args.only:
            continue
        info, msg = process_case(d, out / d.name, args.force)
        if info is None:
            print(f"{d.name}: {msg}")
            continue
        t = info["mask_test"]
        print(f"{d.name}: header {info['header_orientation']} | mask test {t['verdict']} (margin {t.get('margin_mm', '-')} mm) | "
              f"{'FLIPPED z' if info['z_flipped'] else 'kept'} | {info['status']}: {info['note']}  [{msg}]")
        rows.append((d.name, info["header_orientation"], t["verdict"], t.get("margin_mm", ""), int(info["z_flipped"]), info["status"]))
    with open(out / "orientation_report.tsv", "w") as f:
        f.write("case\theader\tmask_test\tmargin_mm\tz_flipped\tstatus\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    n_chk = sum(r[5] == "CHECK" for r in rows)
    print(f"done: {len(rows)} cases, {sum(r[4] for r in rows)} flipped, {n_chk} to CHECK -> {out / 'orientation_report.tsv'}")


if __name__ == "__main__":
    main()
