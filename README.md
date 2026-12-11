# RingFit

RingFit registers the template mesh of a bifurcated aortic stent graft to a postoperative CT after endovascular aneurysm repair (EVAR). For each scan it produces the template mesh in patient coordinates, an unrolled CT overlay for visual review and distance-based fit scores.

This is the code for the paper **RingFit: Template-Based Registration of Aortic Stent Grafts in Postoperative CT**, submitted to MIDL 2027.

This repository contains the code only. CT scans, segmentations, device templates, annotations and the trained segmentation model are not included.

## Folder layout

The scripts expect `DATA/` and `RESULTS/` next to the repository folder.

```text
project/
├── CODE/        this repository
├── DATA/        your inputs
└── RESULTS/     written by the scripts
```

| In this repository | Contents |
| --- | --- |
| `run_pipeline.sh` | Batch launcher for the whole pipeline |
| `src/00_*.py` to `src/12_*.py` | Pipeline steps |
| `src/utils/` | Shared functions |
| `src/project_paths.py` | Locations of `DATA/` and `RESULTS/`, used by all scripts |
| `apps/` | Review dashboard and Point Annotator |
| `crown_gt_eval/` | Evaluation against manually marked points |
| `paper/` | Tables and figures of the manuscript |
| `tools/` | Annotation preparation, scoring and template checks |
| `scripts/run_and_evaluate_hyperparams.sh` | Search over the loss weights |
| `scripts/run_vasculaid_baseline.sh`, `scripts/run_vasculaid_nl.sbatch` | Local and SLURM launchers for a second cohort |

## Installation

The code was tested on Linux with Python 3.11, PyTorch built for CUDA 12.4 and a CUDA GPU. Batch runs use `tmux`. The figure generator also needs `node`. Run all commands below from the repository folder.

```bash
conda create -n ringfit python=3.11
conda activate ringfit
python -m pip install -r requirements.txt
export PY="$(command -v python)"
```

The launchers use the Python in `$HOME/anaconda3/envs/SIRE/bin/python` if it exists and otherwise the `python` on your `PATH`; set `PY` to override. The nnU-Net results of model `000` are expected in `~/nnUNet/nnUNet_results_000` (override with `NNUNET_DIR_000`).

## Input data

| Path | Contents |
| --- | --- |
| `DATA/ALL_scans/<case>/scan.nii.gz` | Postoperative CT |
| `DATA/ALL_scans/<case>/mask_000.nii.gz` | Lumen mask: 0 background, 1 lumen, optionally 2 thrombus |
| `DATA/templates/<template>.obj` | Straight device templates, for example `endurant_23`, `gore_RLT_26` or `gore_CXT_36` |

Case folders are named `<device code>_<patient>_<series>_<diameter>mm`. The device code is `ME` (Medtronic Endurant), `GE` (Gore Excluder) or `GEC` (Gore Excluder Conformable), optionally followed by `s` or `l`. The diameter is the deployed main body diameter.

## Register scans

1. **Segment the lumen** if a scan has no mask. This needs a trained nnU-Net model.

   ```bash
   python src/00_nnunet_segment.py --scan ../DATA/ALL_scans/<case>/scan.nii.gz \
       --mask ../DATA/ALL_scans/<case>/mask_000.nii.gz --model-dir /path/to/nnUNet_results
   ```

2. **Orient the scans and map devices to templates.** Check the entries marked `CHECK` in `DATA/ALL_scans_oriented/orientation_report.tsv`.

   ```bash
   python src/01_orient_scans.py
   python src/02_make_device_mapping.py --models 000
   ```

3. **Run the pipeline.** To try a single scan on one GPU:

   ```bash
   JOBS=1 NGPU=1 LIMIT=1 FOREGROUND=1 ./run_pipeline.sh 000
   ```

   `./run_pipeline.sh 000` processes the whole cohort in a `tmux` session, by default three scans on three GPUs. Set `JOBS` and `NGPU` for your hardware, `ONLY=<case>` to select scans and `DRY_RUN=1` to print the commands. Finished steps are skipped when you run it again. All options are listed at the top of the script, and the steps are described [below](#pipeline-steps).

4. **Find the result.** Results are written to `RESULTS/stents_automatic_ALL_baseline_oriented_m000/<case>/`. `family_selection.json` names the selected template in `selected_geometry`, and the registered mesh is `local/<selected_geometry>/template_local.obj`. The `overlay/` folder holds the visual check and `quality/` the scores.

## Pipeline steps

Every script in `src/` has a `-h` option. A step depends only on lower numbers. Steps 00 to 02 prepare the data, steps 03 to 12 are run by `run_pipeline.sh` for each scan.

| Step | Script | What it does |
| --- | --- | --- |
| 00 | `00_nnunet_segment.py` | nnU-Net lumen mask of a scan, `mask_<model>.nii.gz` |
| 01 | `01_orient_scans.py` | Canonical copy of every scan and mask: LPS axes and patient upright (aorta superior). The decision comes from the lumen mask and is cross-checked against the header. The raw scans are never modified. Writes `orientation.json` per scan and `orientation_report.tsv` |
| 02 | `02_make_device_mapping.py` | Scan folder name to device, size, template and available masks (`device_mapping.json`) |
| 03 | `03_extract_template_centerlines.py` | Template centerlines and leg tip markers, once per template |
| 04 | `04_extract_image_centerlines.py` | Patient centerlines from the lumen mask (vessel tree, renal arteries, extension marker). Run with `--assume-upright` on oriented scans |
| 05 | `05_extract_stent_mask.py` | Stent struts as a mask from the CT (adaptive top-hat). With `--refine-centerlines-out` the centerlines move onto the axis of the metal stent and the Y onto the stent bifurcation. The mask is the reference for the scores of step 12 |
| 06 | `06_init_template_on_image.py` | Initial placement: bend the straight template along the centerlines and search shift, roll and radius. The axial search is centred on the stent top (`--stent-dir`), and the limbs follow 200 mm of the image path above the bifurcation (`--pre-mm 200`) |
| 07 | `07_register_template_to_image.py` | Non-rigid registration with an embedded deformation graph (8 to 2 mm) onto the blurred CT metal and lumen |
| 08 | `08_global_phase_search.py` | Global phase search: shift along and roll about the vessel for each branch, scanned over a full strut period with a forward-model NCC. This makes jumps that step 07 cannot make |
| 09 | `09_local_register_image.py` | Local image-based registration under strut-length physics. Falls back to the step 07 mesh if the result is not better, too stretched or folded |
| 10 | `10_candidate_selection.py` | Candidate selection: competing fits (phase, limb assignment, Y, trunk radius, ring profile), a crown-based challenge between template families and a wire guard against the strut mask. Writes the final mesh, `family_selection.json` and `selection_report.json` |
| 11 | `11_stent_overlay.py` | Visual check: the stent cut open along its centerline and laid flat, over the CT metal, the CT with mesh edges and the strut mask |
| 12 | `12_registration_quality.py` | Precision, recall and F1 of the initial, registered and local meshes against the strut mask, with overlays |

`src/utils/` holds the helper modules: `centerline_tree.py` (vessel tree with renals, step 04), `stent_axis.py`, `stent_bif.py` and `stent_limbs.py` (stent axis, Y and limb repair, step 05), `stent_top.py` (stent top, step 06), `device_anatomy.py`, `template_family.py`, `candidate_fits.py` and `wire_guard.py` (step 10).

Step 10 starts from the fit of step 09 in `start_local/<template>` and writes the final mesh to `local/<template>/`. The selected geometry is a geometric fit and does not identify the implant, which needs separate verification. Competing template stages are kept in `within_family/` and `template_review/`. Steps 10 to 12 use per-step revision markers in `.step_markers/`.

### One scan by hand

These are the steps that `run_pipeline.sh` runs for a scan, after steps 00 to 02. The result folder is `$R`.

```bash
SCAN=<case>; TPL=gore_RLT_31; MODEL=000
S=../DATA/ALL_scans_oriented/$SCAN/scan.nii.gz
MASK=../DATA/ALL_scans_oriented/$SCAN/mask_$MODEL.nii.gz
R=../RESULTS/stents_automatic_ALL_baseline_oriented_m$MODEL/$SCAN
C=$R/centerlines; CS=$R/centerlines_stent
T="--obj ../DATA/templates/$TPL.obj --template-dir ../DATA/templates_centerlines/$TPL"

python src/03_extract_template_centerlines.py --obj ../DATA/templates/$TPL.obj --out ../DATA/templates_centerlines
python src/04_extract_image_centerlines.py --assume-upright --scan $S --mask $MASK --out $C
python src/05_extract_stent_mask.py --image-dir $C --out $R/stent_mask --fine-qc --refine-centerlines-out $CS
python src/06_init_template_on_image.py --stent-dir $R/stent_mask --pre-mm 200 --physics --phys-harder --roll-range-deg 60 --fine-qc \
       --image-dir $CS $T --out $R/init --case-name $SCAN --scores-csv $R/scores.csv
python src/07_register_template_to_image.py --harder --fine-qc --init-dir $R/init --image-dir $CS $T \
       --out $R/final --case-name $SCAN --scores-csv $R/scores.csv
python src/08_global_phase_search.py --mesh $R/final/$TPL/template_registered.obj --template-obj ../DATA/templates/$TPL.obj \
       --template-dir ../DATA/templates_centerlines/$TPL --image-dir $CS --out $R/phase
python src/09_local_register_image.py --fine-qc --mesh $R/final/$TPL/template_registered.obj --phase-dir $R/phase \
       --template-obj ../DATA/templates/$TPL.obj --image-dir $CS --out $R/start_local
python src/10_candidate_selection.py --case-dir $R --template-obj ../DATA/templates/$TPL.obj --roll-deg 60
python src/11_stent_overlay.py --image-dir $CS --mesh $R/local/$TPL/template_local.obj \
       --stent-seg $R/stent_mask/stent_struts.nii.gz --out $R/overlay
python src/12_registration_quality.py --stage all --local-dir $R/local --image-dir $CS --stent-dir $R/stent_mask \
       --init-dir $R/init --final-dir $R/final $T --out $R/quality --case-name $SCAN --quality-csv $R/quality.csv
```

## Apps

```bash
python apps/dashboard/server.py serve --port 9005
python apps/gt_point_annotation/server.py
```

- **Dashboard** ([guide](apps/dashboard/README.md)): inspect meshes against the CT, unroll the trunk and compare follow-up scans. `apps/dashboard/runs.txt` lists the result folders it loads. Open http://127.0.0.1:9005.
- **Point Annotator** ([guide](apps/gt_point_annotation/README.md)): place landmarks and save them as 3D Slicer markups. It needs cases prepared with `tools/gt_prepare.py`. Open http://127.0.0.1:8771.

Exported dashboard pages contain patient images. Do not share or commit them.

## Evaluation

Manual points are read from `DATA/Ground_truths_EGJ/<case>/Apexes selected by <observer>/*.mrk.json`. The evaluation uses the observer names `observer1` and `observer2`.

```bash
python crown_gt_eval/evaluate.py  [run folder] [output folder]
python crown_gt_eval/summarize.py [run folder] [output folder]
python crown_gt_eval/visualize.py [run folder] [output folder]
python crown_gt_eval/apex_eval.py [run folder] [output folder]   # apex precision, recall, F1 (apex.csv, not used in the paper)
```

By default the annotated run in `src/project_paths.py` is evaluated and the output goes to `RESULTS/crown_gt_eval/<run name>/`.

## Manuscript tables and figures

```bash
python paper/generate_results.py --results-gt <annotated run> --results-followup <follow-up run> --figures
python paper/generate_figures.py
```

The first command writes the LaTeX numbers and tables to `RESULTS/paper_results/generated/` and the plots to `RESULTS/paper_results/figures/`. The second writes an editable PowerPoint with the figure panels. The scans shown in these panels are listed in the private file `DATA/paper_cases.json`. Its format is given in [paper_cases.example.json](paper/paper_cases.example.json). Both scripts have a `--help` option.

## Loss weight search

```bash
scripts/run_and_evaluate_hyperparams.sh         # runs all settings in a tmux session
scripts/run_and_evaluate_hyperparams.sh eval    # collects the table
```

The search registers ten scans from patients without manual points with the reference weights and with each of seven weights halved and doubled.
