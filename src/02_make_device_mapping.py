"""
Step 02: device mapping. For every scan folder  <scan root>/<scan>/scan.nii.gz  (default scan root: DATA/ALL_scans_oriented/) -> device, size (mm) and the template to use, plus which nnU-Net masks exist.
Writes <scan root>/device_mapping.json, the table every later step and run_pipeline.sh read.

Scan folders are named  <device code>_<patient>_<CT/series ...>_<deployed main body diameter>mm   (the file inside is always scan.nii.gz):
  device codes:  ME / MEs / MEl  Medtronic Endurant (s / l = variant),  GE / GEs / GEl  Gore Excluder (templates gore_RLT_<mm>),  GEC / GECs / GECl  Gore Excluder Conformable (templates gore_CXT_<mm>)
  "XXmm" at the end = deployed stent main body diameter. A scan without a size in its name gets mm = null: no template can be chosen for it; edit the json by hand or rename the folder.
The template of a scan = the template of the same device family with the closest diameter (log ratio); radial_scale_hint = mm / template_mm.

Masks: <scan folder>/mask_<model>.nii.gz for every nnU-Net model in --models (default 000 001), written by step 00. Their labels are checked: the pipeline needs label 1 = lumen and no labels other
than 2 = ILT (a file with other labels, e.g. an 11-class mask, is NOT used). "mask_paths" lists the existing masks per model, "mask_path" = the first usable one.

  python src/02_make_device_mapping.py [--scan-root ../DATA/ALL_scans_oriented] [--models "000 001"] [--out ../DATA/ALL_scans_oriented/device_mapping.json]      (a minute or two: every existing mask is read once to check its labels)
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from project_paths import ORIENTED_SCAN_ROOT, TEMPLATE_DIR

CODES = {
    "ME": dict(manufacturer="Medtronic", device="Medtronic Endurant", variant=None, family="endurant"),
    "GE": dict(manufacturer="Gore", device="Gore Excluder", variant=None, family="gore_excluder"),
    "GEC": dict(manufacturer="Gore", device="Gore Excluder Conformable", variant=None, family="gore_excluder_conformable"),
    "MEs": dict(manufacturer="Medtronic", device="Medtronic Endurant", variant="s", family="endurant"),
    "MEl": dict(manufacturer="Medtronic", device="Medtronic Endurant", variant="l", family="endurant"),
    "GEs": dict(manufacturer="Gore", device="Gore Excluder", variant="s", family="gore_excluder"),
    "GEl": dict(manufacturer="Gore", device="Gore Excluder", variant="l", family="gore_excluder"),
    "GECs": dict(manufacturer="Gore", device="Gore Excluder Conformable", variant="s", family="gore_excluder_conformable"),
    "GECl": dict(manufacturer="Gore", device="Gore Excluder Conformable", variant="l", family="gore_excluder_conformable"),
}
# template file prefix per family: endurant_23.obj, gore_RLT_26.obj (Excluder), gore_CXT_36.obj (Excluder Conformable)
FAMILY_PREFIX = {"endurant": "endurant", "gore_excluder": "gore_RLT", "gore_excluder_conformable": "gore_CXT"}
USABLE_LABELS = {1, 2}                     # a usable mask has label 1 (lumen) and at most the label 2 (ILT) besides the background 0


def mask_labels(path):
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    u, c = np.unique(a, return_counts=True)
    return {int(k): int(v) for k, v in zip(u, c)}


def available_templates():
    out = {f: {} for f in FAMILY_PREFIX}
    for p in sorted(TEMPLATE_DIR.glob("*.obj")):
        for fam, prefix in FAMILY_PREFIX.items():
            m = re.fullmatch(re.escape(prefix) + r"_(\d+(?:\.\d+)?)", p.stem)
            if m:
                out[fam][float(m.group(1))] = p.stem
    return out


def parse(stem):
    tok = stem.split("_")
    code = tok[0]
    mm = None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)mm", tok[-1])
    if m:
        mm = float(m.group(1))
    return code, (tok[1] if len(tok) > 1 else None), mm, tok


def closest(mm, options):
    return min(options, key=lambda t: abs(math.log(mm / t)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-root", default=str(ORIENTED_SCAN_ROOT), help="folder with one sub-folder per scan, each holding scan.nii.gz (and mask_<model>.nii.gz)")
    ap.add_argument("--models", default="000 001", help="nnU-Net models whose masks are looked for")
    ap.add_argument("--out", default=None, help="default: <scan root>/device_mapping.json")
    args = ap.parse_args()
    scan_root = Path(args.scan_root).resolve()
    out_path = Path(args.out) if args.out else scan_root / "device_mapping.json"
    models = args.models.split()
    templates = available_templates()
    entries = {}
    for d in sorted(p for p in scan_root.iterdir() if p.is_dir() and (p / "scan.nii.gz").exists()):
        stem = d.name
        code, patient, mm, tok = parse(stem)
        e = entries.setdefault(stem, dict(file=stem + ".nii.gz", scan_paths=[str(d / "scan.nii.gz")], mask_candidates=[], mask_paths={}))
        for model in models:
            mask = d / f"mask_{model}.nii.gz"
            if mask.exists():
                lab = mask_labels(mask)
                fg = set(lab) - {0}
                ok = 1 in fg and fg <= USABLE_LABELS
                e["mask_paths"][model] = str(mask)
                e["mask_candidates"].append(dict(path=str(mask), source=f"nnU-Net model {model}", labels=lab, usable=ok, has_ilt=2 in fg))
        e.update(device_code=code, patient=patient, mm=mm)
        e["series"] = "_".join(tok[2:-1] if mm is not None else tok[2:]) or None
    for stem, e in entries.items():
        valid = [c for c in e["mask_candidates"] if c["usable"]]
        e["mask_path"] = valid[0]["path"] if valid else None
        e["mask_source"] = valid[0]["source"] if valid else None
        e["has_ilt"] = valid[0]["has_ilt"] if valid else None
    # family median size from the scans that have one (for scans without size)
    sizes = {}
    for s, e in entries.items():
        info = CODES.get(e["device_code"])
        if info and e["mm"] is not None:
            sizes.setdefault(info["family"], []).append(e["mm"])
    for s, e in entries.items():
        info = CODES.get(e["device_code"])
        if info is None:
            e.update(device=None, template=None, template_match="unknown device code")
            continue
        e.update(manufacturer=info["manufacturer"], device=info["device"], variant=info["variant"], family=info["family"])
        e["mm_source"] = "filename" if e["mm"] is not None else None
        tmpl = templates.get(info["family"], {})
        if not tmpl:
            e.update(template=None, template_obj=None, template_mm=None, template_match="no template for this device family", radial_scale_hint=None)
            continue
        if e["mm"] is not None:
            tm = closest(e["mm"], list(tmpl))
            e["template_match"] = "exact" if tm == e["mm"] else "nearest"
        else:
            med = sorted(sizes.get(info["family"], []))
            ref = med[len(med) // 2] if med else sorted(tmpl)[0]
            tm = closest(ref, list(tmpl))
            e["template_match"] = "family_default (no size in the file name, edit mm by hand if known)"
        e.update(template=tmpl[tm], template_obj=str(TEMPLATE_DIR / f"{tmpl[tm]}.obj"), template_mm=tm,
                 radial_scale_hint=round(e["mm"] / tm, 3) if e["mm"] is not None else None)
    out = dict(
        _description="Scan file name (without .nii.gz) -> device, deployed main body diameter (mm) and the template to use. Generated by 02_make_device_mapping.py "
                     "from the scan folders. mm = null: no size in the file name.",
        device_codes={c: dict(i) for c, i in CODES.items()},
        templates_available={fam: {str(k): v for k, v in t.items()} for fam, t in templates.items()},
        images=dict(sorted(entries.items())),
    )
    out_path.write_text(json.dumps(out, indent=1))
    n = len(entries)
    print(f"{n} scans -> {out_path}")
    by_fam = {}
    for e in entries.values():
        by_fam.setdefault(e.get("family"), []).append(e)
    for fam, es in by_fam.items():
        print(f"  {fam}: {len(es)} scans, sizes {sorted(set(e['mm'] for e in es if e['mm'] is not None))}, templates used "
              f"{sorted(set(e['template'] for e in es if e.get('template')))}, without size: {sum(e['mm'] is None for e in es)}")
    print("  without size:", [s for s, e in entries.items() if e["mm"] is None])
    print("  scans with a usable mask (label 1 = lumen, optional 2 = ILT):", sum(bool(e["mask_path"]) for e in entries.values()), "of", n,
          "| without ILT label:", [k for k, e in entries.items() if e["mask_path"] and not e["has_ilt"]])
    for stem, e in entries.items():
        bad = [c for c in e["mask_candidates"] if not c["usable"]]
        if bad or not e["mask_path"]:
            print(f"  {stem}: mask_path {Path(e['mask_path']).parent.parent.name + '/' if e['mask_path'] else None}  rejected: "
                  + ", ".join(f"{c['source']} (labels {sorted(set(c['labels']) - {0})})" for c in bad))


if __name__ == "__main__":
    main()
