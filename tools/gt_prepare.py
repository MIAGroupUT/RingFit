"""
Prepare the stent ground-truth (GT) annotation of ALL scans: one folder per case with everything needed to CORRECT the step 05 strut mask in 3D Slicer.

  python tools/gt_prepare.py --scan-root ALL_scans_oriented --strut-run <finished run folder> --out gt_annotation [--force]

Per case (only cases whose step 05 mask exists in --strut-run; re-run the script when more cases have finished, finished folders are not touched without --force):
  gt_annotation/<case>/scan.nii.gz           the ORIENTED scan (symlink; same canonical space as every pipeline result, so GT drawn on it needs no transform)
  gt_annotation/<case>/draft_struts.nii.gz   the step 05 mask as a label map: 1 = struts, 2 = uncertain  (the starting point to correct, full scan grid)
  gt_annotation/<case>/markers.vtp           extension marker points of step 04 (where the extension / end of metal is); centerlines.vtp = the patient centerlines
  gt_annotation/<case>/case_info.json        device / template, marker arcs, current F1 of the pipeline (if available)
  gt_annotation/<case>/gt_struts.nii.gz      <- YOU create this (slicer_save_case.py): the corrected GT, 0 / 1, same grid as the scan
DATA/gt_annotation_testing/cases.tsv: every case with template, current local F1, draft yes / no, GT done yes / no (re-written each run).
gt_annotation/slicer_load_case.py, slicer_save_case.py, ANNOTATION_GUIDE.md: see the guide. The input folders are never modified.
"""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "DATA"

import numpy as np
import SimpleITK as sitk

GUIDE = """# Stent GT annotation (3D Slicer)

Goal: a mask of the metal struts of the stent graft, from the top of the stent down to the END OF EACH LEG's extension marker (not further).
You CORRECT a draft (the automatic strut mask), you do not draw from scratch. Per case ~20-40 min (my estimate, not measured here).

## What to annotate
- Segment `struts` = all voxels that are stent wire (the zig-zag rings, the connecting struts, the suprarenal / top part if present).
- Include: the main body and both limbs, up to the extension marker of each leg. markers.vtp shows the marker points (load it as a model).
- Exclude: everything beyond the extension marker of a leg (docked extension stent, longer real device), bone, calcification, other metal (coils, clips,
  sternal wires), the graft fabric (not visible in CT), and contrast-lumen voxels.
- Struts are 1-2 voxels thick: do not fatten them. The score uses a 1.5 mm tolerance (voxels ~0.74 x 0.74 x 2 mm), so exact thickness does not matter,
  but missed struts and false structures do.
- Segment `uncertain` in the draft (step 05 label 2): move true struts into `struts`, delete the rest; it is NOT used for the GT.

## Workflow in 3D Slicer (install from slicer.org; tested here only by reading the code, NOT run in Slicer)
1. Open Slicer. Open its Python console: menu View > Python Interactor (or Ctrl+3). Type there (a line at a time, Enter after each):
       GT_ROOT = '/path/to/gt_annotation'      <- only if the folder is not at ~/MIDL_2027_RingFit/DATA/gt_annotation_testing on the machine where Slicer runs
       CASE = '<scan>'              <- the case folder name (cases.tsv)
       exec(open(GT_ROOT + '/slicer_load_case.py').read())
   (if GT_ROOT is not set the default path above is used; then write the exec line with that full path). This loads scan, draft segmentation
   (segments `struts`, `uncertain`), markers and centerlines, window ~ W 2000 / L 500 (metal bright).
2. Segment Editor: tools
   - Threshold (set a range ~ 450 HU .. max, 'Apply' into a temporary segment) to find all bright voxels; use Logical operators to merge into `struts`.
   - Scissors / Erase / Islands (Remove small islands, Keep selected island) to delete bone, calcification, extension and other metal.
   - Paint (1-2 voxel brush, 3D off) to add missing struts; Fill between slices is NOT meant for wires.
   - Show 3D to check the result as a surface; scroll axial slices through the stent.
3. When done (still the same Slicer session, same CASE): in the Python console type
       exec(open(GT_ROOT + '/slicer_save_case.py').read())
   It writes gt_annotation/<case>/gt_struts.nii.gz (0 / 1) and prints 'saved ...'. Then CASE = '<next case>' and the load line again for the next scan.
   Without the scripts: Data module > right-click the segmentation > Export to labelmap with the scan as reference volume, save as gt_struts.nii.gz.
4. gt_prepare.py re-run updates DATA/gt_annotation_testing/cases.tsv (GT done yes). Score with tools/gt_score.py.

## Rules to keep it consistent (decide once, write down deviations)
- Same threshold logic for every case; if a strut is visible only faintly (partial volume) include it if you can follow it on 3 slices.
- Do not use the registered template meshes to decide what is a strut (GT must be independent of the registration).
- Note doubtful cases in the notes column of cases.tsv or in case_info.json ("notes").
"""

LOAD = '''# Run inside 3D Slicer's Python Interactor, after setting CASE = '<case folder name>' (see ANNOTATION_GUIDE.md). NOT tested in Slicer here.
import os, slicer
ROOT = globals().get('GT_ROOT', os.path.expanduser('~/MIDL_2027_RingFit/DATA/gt_annotation_testing'))   # set GT_ROOT = '<path of the gt_annotation folder on THIS machine>' in the console first if it is elsewhere
d = os.path.join(ROOT, CASE)
slicer.mrmlScene.Clear(0)
vol = slicer.util.loadVolume(os.path.join(d, 'scan.nii.gz'))
vol.SetName(CASE + '_scan')
dn = vol.GetDisplayNode(); dn.AutoWindowLevelOff(); dn.SetWindowLevel(2000, 500)
lab = slicer.util.loadLabelVolume(os.path.join(d, 'gt_struts.nii.gz' if os.path.exists(os.path.join(d, 'gt_struts.nii.gz')) else 'draft_struts.nii.gz'))
seg = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode', CASE + '_seg')
seg.CreateDefaultDisplayNodes()
seg.SetReferenceImageGeometryParameterFromVolumeNode(vol)
slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lab, seg)
# label 1 -> 'struts', label 2 (only in the draft) -> 'uncertain'
sg = seg.GetSegmentation()
names = {1: 'struts', 2: 'uncertain'}
for i in range(sg.GetNumberOfSegments()):
    s = sg.GetNthSegment(i)
    s.SetName(names.get(int(s.GetLabelValue()), s.GetName()))
slicer.mrmlScene.RemoveNode(lab)
for f in ('markers.vtp', 'centerlines.vtp'):
    p = os.path.join(d, f)
    if os.path.exists(p):
        slicer.util.loadModel(p)
slicer.util.setSliceViewerLayers(background=vol)
slicer.modules.segmenteditor.widgetRepresentation().self().editor.setSegmentationNode(seg)
slicer.modules.segmenteditor.widgetRepresentation().self().editor.setSourceVolumeNode(vol)
print('loaded', CASE, '- annotate segment "struts", then run slicer_save_case.py')
'''

SAVE = '''# Run inside 3D Slicer after annotating (same CASE variable). Writes <case>/gt_struts.nii.gz (0 / 1, grid of the scan). NOT tested in Slicer here.
import os, slicer, vtk
ROOT = globals().get('GT_ROOT', os.path.expanduser('~/MIDL_2027_RingFit/DATA/gt_annotation_testing'))   # set GT_ROOT = '<path of the gt_annotation folder on THIS machine>' in the console first if it is elsewhere
d = os.path.join(ROOT, CASE)
seg = slicer.util.getNode(CASE + '_seg'); vol = slicer.util.getNode(CASE + '_scan')
sg = seg.GetSegmentation()
ids = vtk.vtkStringArray()
for i in range(sg.GetNumberOfSegments()):
    sid = sg.GetNthSegmentID(i)
    if sg.GetSegment(sid).GetName() == 'struts':
        ids.InsertNextValue(sid)
assert ids.GetNumberOfValues() == 1, 'exactly one segment must be named struts'
out = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLabelMapVolumeNode', CASE + '_gt')
slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(seg, ids, out, vol)
slicer.util.saveNode(out, os.path.join(d, 'gt_struts.nii.gz'))
print('saved', os.path.join(d, 'gt_struts.nii.gz'))
'''


def f1_of(run, case):
    p = Path(run) / case / "quality.csv"
    if not p.exists():
        return ""
    for r in csv.DictReader(open(p)):
        if r["stage"] == "local":
            return f"{float(r['f1@1.5mm']):.3f}"
    return ""


def labelmap_from_step04(src, ref):
    m = sitk.GetArrayFromImage(sitk.ReadImage(str(src)))
    out = sitk.GetImageFromArray(m.astype(np.uint8))
    out.CopyInformation(ref)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-root", default=str(DATA / "ALL_scans_oriented"))
    ap.add_argument("--strut-run", required=True, help="a finished (oriented) pipeline run whose <case>/stent_mask/stent_struts.nii.gz is the draft")
    ap.add_argument("--out", default=str(DATA / "gt_annotation_testing"))
    ap.add_argument("--force", action="store_true", help="redo the draft of cases already prepared (a gt_struts.nii.gz is NEVER deleted)")
    args = ap.parse_args()
    root, run, out = Path(args.scan_root), Path(args.strut_run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ANNOTATION_GUIDE.md").write_text(GUIDE)
    (out / "slicer_load_case.py").write_text(LOAD)
    (out / "slicer_save_case.py").write_text(SAVE)
    mapping = json.load(open(root / "device_mapping.json"))["images"]
    rows, missing = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        case = d.name
        src = run / case / "stent_mask" / "stent_struts.nii.gz"
        o = out / case
        tpl = mapping.get(case, {}).get("template", "")
        done_gt = (o / "gt_struts.nii.gz").exists()
        if src.exists() and (args.force or not (o / "draft_struts.nii.gz").exists()):
            o.mkdir(exist_ok=True)
            link = o / "scan.nii.gz"
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(os.path.relpath((d / "scan.nii.gz").resolve(), link.parent), link)
            ref = sitk.ReadImage(str(d / "scan.nii.gz"))
            lab = labelmap_from_step04(src, ref)
            assert lab.GetSize() == ref.GetSize(), f"{case}: step 05 mask grid differs from the scan"
            sitk.WriteImage(lab, str(o / "draft_struts.nii.gz"), True)
            for f in ("markers.vtp", "centerlines.vtp"):
                for cdir in ("centerlines", "centerlines_stent"):   # step 04 folder first: physical marker points of the original lumen (the stent-axis folder may carry arcs that were stale before the arcs were recomputed)
                    s = run / case / cdir / f
                    if s.exists():
                        shutil.copy2(s, o / f)
                        break
            mk = run / case / "centerlines" / "marker.json"
            info = dict(case=case, template=tpl, draft_from=str(run), local_f1_pipeline=f1_of(run, case),
                        marker_json=json.load(open(mk)) if mk.exists() else None, notes="")
            json.dump(info, open(o / "case_info.json", "w"), indent=1)
        has_draft = (o / "draft_struts.nii.gz").exists()
        if not has_draft:
            missing.append(case)
        rows.append((case, tpl, f1_of(run, case), "yes" if has_draft else "no", "yes" if done_gt else "no"))
    with open(out / "cases.tsv", "w") as f:
        f.write("case\ttemplate\tlocal_f1_pipeline\tdraft_ready\tgt_done\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    print(f"{len(rows)} cases: draft ready for {sum(r[3] == 'yes' for r in rows)}, GT done for {sum(r[4] == 'yes' for r in rows)} -> {out / 'cases.tsv'}")
    if missing:
        print(f"{len(missing)} cases have no step 05 mask in {run} yet (run is still going?); re-run this script later: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")


if __name__ == "__main__":
    main()
