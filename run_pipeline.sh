#!/usr/bin/env bash
# Baseline on prepared scans in DATA/ALL_scans_oriented, one nnU-Net model per call.
#
#   ./run_pipeline.sh                    model 000          (starts a tmux session "stent_baseline_m000" and returns)
#   ./run_pipeline.sh 001                model 001
#   DRY_RUN=1 ./run_pipeline.sh          only print what would run (in the foreground)
#   FOREGROUND=1 ./run_pipeline.sh ...   run in the foreground of this shell instead of in tmux
#
# WHAT IT DOES: stent-axis centerlines (05: centerlines moved onto the axis of the metal stent, Y moved to the stent bifurcation, utils/stent_axis.py + stent_bif.py,
#   collapsed limb axes repaired (utils/stent_limbs.py) and the lumen outlets checked (utils/device_anatomy.py), axial search window centred on the stent top (utils/stent_top.py) + 200 mm limb path (--pre-mm 200),
#   registration 06-09 (output: start_local/<template>), then the candidate selection of 10_candidate_selection.py (phase / limb / radius / ring-profile candidates, crown-based template-family
#   challenge, wire guard; output: local/<template>). Runs on ALL_scans_oriented (upright, 01_orient_scans.py) with step 04 --assume-upright.
#   Default output folder: RESULTS/stents_automatic_ALL_baseline_oriented_m<model>.
# MODEL (argument, or MODEL=...): the nnU-Net model of the lumen mask, 000 | 001: ALL_scans_oriented/<scan>/mask_<model>.nii.gz   (MASK_NAME=mask.nii.gz uses the file of that name instead, e.g. for a test)
#
# Prepare raw scans with 00 nnU-Net segmentation, 01 CT and mask orientation, then 02 device mapping.
# The runner reads the oriented inputs and builds the step 02 mapping if it is missing.
# It can also run step 00 on an already oriented CT if the requested model mask is missing.
#   03 templates        template centerlines, once per template (skipped if present)           -> DATA/templates_centerlines/<template>/
#   then, per scan, one folder <OUT_ROOT>/<scan>/ :
#   04 patient centerlines (tree-cleaned Y) + extension marker + renal arteries                -> centerlines/
#   05 strut mask (adaptive top-hat) + stent-axis centerlines + stent Y                       -> stent_mask/, centerlines_stent/ (the image folder of steps 06-12)
#   06 initial placement (axial search window around the stent top, bend, physics)             -> init/<template>/
#   07 registration (embedded deformation graph, strict struts)                                -> final/<template>/
#   08 global phase search (shift + roll per branch, CT image only)                            -> phase/<template>/        (PHASE=0 skips; never fatal)
#   09 local image-based registration = FINAL MESH                                             -> local/<template>/        (LOCAL=0 skips; never fatal)
#   10 candidate selection (competing phase / limb / radius / ring-profile fits, template-family challenge, wire guard) -> local/<template> (final mesh), family_selection.json, selection_report.json
#   11 unrolled overlay of the whole stent (CT zig-zag vs final mesh)                          -> overlay/                 (OVERLAY=0 skips; never fatal)
#   12 registration quality (F1 / precision / recall of init, registered, local vs the strut mask) -> quality/ (+ scores.csv, quality.csv)
# A failing step stops that scan; the next scan goes on. Finished steps are skipped on a re-run (FORCE=1 redoes everything except segmentation (00)).
#
# Settings (environment variables; the defaults are the ones to use):
#   JOBS=3  NGPU=3     scans in parallel, GPUs: scan k runs on GPU k % NGPU, so with 3 and 3 every GPU works on ONE scan at a time
#   GPU_DEVICES=2,5    optional CUDA device IDs from the scheduler, one per NGPU in order. Otherwise GPU_OFFSET is added to the worker's GPU index.
#   FINE_QC=1          fine-resolution outputs (0.4 mm) of every step that has them: 05, 06, 07, 09, 10          NO_GIF=1   no rotating gif / html in step 12 (1 = off, the default)
#   ROLL_DEG=60        --roll-range-deg of step 06            PHASE=1  LOCAL=1  OVERLAY=1      steps 08 / 09 / 11 on or off (10 and 12 always run)
#   NNUNET_DIR_000 / NNUNET_DIR_001   nnU-Net results folder of each model (default $HOME/nnUNet/nnUNet_results_<model>), only used by step 00
#   ONLY=a,b           only these scans (folder names)       LIMIT=5   only the first 5        STEP_TIMEOUT=7200   seconds after which one step is stopped
#   SCAN_ROOT defaults to DATA/ALL_scans_oriented; MAP defaults to <SCAN_ROOT>/device_mapping.json; FORCE=0
# Output: <OUT_ROOT>/<scan>/ ; <OUT_ROOT>/batch_logs/<time>/ (batch.log, <scan>.log with the full output of every step, status.tsv, summary.tsv);
#         merged tables <OUT_ROOT>/batch_scores_all.csv and batch_quality_all.csv.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # the repository folder: the numbered steps in src/ are run from here
SELF="$ROOT/$(basename "${BASH_SOURCE[0]}")"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PROJECT="$(cd "$ROOT/.." && pwd -P)"
DATA="$PROJECT/DATA"
TEMPLATES="$DATA/templates"
TEMPLATE_CENTERLINES="$DATA/templates_centerlines"
PY="${PY:-$HOME/anaconda3/envs/SIRE/bin/python}"; [ -x "$PY" ] || PY="$(command -v python)"

CONFIG="${CONFIG:-baseline}"; MODEL="${MODEL:-000}"
for a in "$@"; do
  case "$a" in
    baseline) CONFIG="$a" ;;
    [0-9][0-9][0-9]) MODEL="$a" ;;
    *) echo "usage: ./run_pipeline.sh [model: 000|001]"; exit 1 ;;
  esac
done
[ "$CONFIG" = baseline ] || { echo "unsupported CONFIG=$CONFIG: the only configuration is baseline"; exit 1; }
# Runs on the canonical upright scans (01_orient_scans.py output) by default.
SCAN_ROOT="$(realpath -m -- "${SCAN_ROOT:-$DATA/ALL_scans_oriented}")"
MAP="$(realpath -m -- "${MAP:-$SCAN_ROOT/device_mapping.json}")"
UPRIGHT=1
OUT_ROOT="$(realpath -m -- "${OUT_ROOT:-$PROJECT/RESULTS/stents_automatic_ALL_${CONFIG}_oriented_m$MODEL}")"
RINGFIT_TMP="${RINGFIT_TMP:-$HOME/tmp}"; export TMPDIR="$RINGFIT_TMP" TMP="$RINGFIT_TMP" TEMP="$RINGFIT_TMP"
mkdir -p "$TMPDIR" || exit 1
[ -f "$SCAN_ROOT/orientation_report.tsv" ] || { echo "$CONFIG needs a scan root from 01_orient_scans.py"; exit 1; }
case "$OUT_ROOT/" in
  "$SCAN_ROOT"/|"$SCAN_ROOT"/*|"$DATA"/|"$DATA"/*|"$PROJECT"/|"$ROOT"/)
    echo "OUT_ROOT must not be a scan folder or the project folder"; exit 1 ;;
esac
[ "${PHASE:-1}" = 1 ] && [ "${LOCAL:-1}" = 1 ] || { echo "PHASE=1 and LOCAL=1 are required"; exit 1; }
JOBS="${JOBS:-3}"; NGPU="${NGPU:-3}"; ROLL_DEG="${ROLL_DEG:-60}"; FINE_QC="${FINE_QC:-1}"; NO_GIF="${NO_GIF:-1}"; PHASE="${PHASE:-1}"; LOCAL="${LOCAL:-1}"; OVERLAY="${OVERLAY:-1}"
FORCE="${FORCE:-0}"; ONLY="${ONLY:-}"; LIMIT="${LIMIT:-0}"; STEP_TIMEOUT="${STEP_TIMEOUT:-7200}"; DRY_RUN="${DRY_RUN:-0}"; FOREGROUND="${FOREGROUND:-0}"
MASK_NAME="${MASK_NAME:-mask_$MODEL.nii.gz}"
MERGE_BATCH_CSV="${MERGE_BATCH_CSV:-1}"
gpu_ids=()
if [ -n "${GPU_DEVICES:-}" ]; then
  IFS=, read -r -a gpu_ids <<< "$GPU_DEVICES"
  [ "${#gpu_ids[@]}" = "$NGPU" ] || { echo "GPU_DEVICES must contain NGPU=$NGPU device IDs"; exit 1; }
fi
LOGDIR="$(realpath -m -- "${LOGDIR:-$OUT_ROOT/batch_logs/$(date +%Y%m%d_%H%M%S)}")"
[ "$DRY_RUN" = "1" ] && LOGDIR="$(mktemp -d "${TMPDIR:-/tmp}/stent_dryrun.XXXXXX")"          # a dry run leaves nothing in the project folder
SESSION="${SESSION:-stent_${CONFIG}_m$MODEL}"
VARS="GPU_OFFSET GPU_DEVICES UPRIGHT PY SCAN_ROOT MAP CONFIG MODEL MASK_NAME JOBS NGPU ROLL_DEG FINE_QC NO_GIF PHASE LOCAL OVERLAY FORCE ONLY LIMIT STEP_TIMEOUT OUT_ROOT LOGDIR NNUNET_DIR_000 NNUNET_DIR_001 MERGE_BATCH_CSV"

# ================================================================== start in tmux (unless FOREGROUND=1 or DRY_RUN=1)
if [ "$FOREGROUND" != "1" ] && [ "$DRY_RUN" != "1" ]; then
  command -v tmux >/dev/null || { echo "tmux not found"; exit 1; }
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already exists: tmux attach -t $SESSION"; exit 1; }
  mkdir -p "$LOGDIR"
  { for v in $VARS; do printf 'export %s=%q\n' "$v" "${!v}"; done; } > "$LOGDIR/env.sh"
  tmux new-session -d -s "$SESSION" -c "$ROOT" "source '$LOGDIR/env.sh'; FOREGROUND=1 bash '$SELF' 2>&1 | tee -a '$LOGDIR/batch.log'; echo; echo '=== finished: $LOGDIR/summary.tsv ==='; read -r -p 'press enter to close this tmux window '"
  echo "started in tmux session '$SESSION'   (configuration $CONFIG, model $MODEL, logs: $LOGDIR)"
  echo "  watch: tmux attach -t $SESSION   (leave it: Ctrl-b then d)    progress: column -t -s \$'\\t' $LOGDIR/status.tsv"
  exit 0
fi

cd "$ROOT" || exit 1
mkdir -p "$LOGDIR"; STATUS="$LOGDIR/status.tsv"; : >> "$STATUS"
echo "start $(date) | configuration $CONFIG | model $MODEL | jobs $JOBS on $NGPU GPUs, roll $ROLL_DEG, fine_qc $FINE_QC, no_gif $NO_GIF, force $FORCE | out $OUT_ROOT | logs $LOGDIR"

# ------------------------------------------------------------------ 02: device mapping, once
if [ ! -e "$MAP" ] || { [ "$CONFIG" != baseline ] && [ "$FORCE" = "1" ]; }; then
  echo "[$(date +%H:%M)] 02 device mapping -> $MAP"
  if [ "$DRY_RUN" = "1" ]; then echo "[dry-run] 02: $PY src/02_make_device_mapping.py --scan-root $SCAN_ROOT --models \"000 001\" --out $MAP"
  else "$PY" src/02_make_device_mapping.py --scan-root "$SCAN_ROOT" --models "000 001" --out "$MAP" || { echo "step 02 failed"; exit 1; }; fi
else echo "[$(date +%H:%M)] 02 device mapping: $MAP exists (FORCE=1 redoes it)"; fi

nn_var="NNUNET_DIR_$MODEL"; NNUNET_DIR="${!nn_var:-$HOME/nnUNet/nnUNet_results_$MODEL}"
PH_ARG=""; [ "${UPRIGHT:-0}" = "1" ] && Y_ARG_UP="--assume-upright" || Y_ARG_UP=""
REFINE_AXIS=1; STENT_TOP=1


# scan list from the mapping: scan <tab> scan file <tab> mask of THIS model <tab> template        (scans without template / scan file are listed as skipped)
"$PY" - "$MAP" "$ONLY" "$LIMIT" "$MASK_NAME" > "$LOGDIR/scans.tsv" <<'EOF'
import json, os, sys
m = json.load(open(sys.argv[1]))["images"]
only = [x for x in sys.argv[2].split(",") if x]
rows = []
for stem, e in sorted(m.items()):
    if only and stem not in only:
        continue
    if not e.get("template"):
        print(f"# skipped {stem}: no template in the mapping", file=sys.stderr); continue
    if not e.get("scan_paths") or not os.path.exists(e["scan_paths"][0]):
        print(f"# skipped {stem}: scan file not found", file=sys.stderr); continue
    scan = e["scan_paths"][0]
    tpl = e["template"]
    rows.append((stem, scan, os.path.join(os.path.dirname(scan), sys.argv[4]), tpl))
if int(sys.argv[3]):
    rows = rows[:int(sys.argv[3])]
for r in rows:
    print("\t".join(r))
EOF
[ "$?" = 0 ] || exit 1
if [ "$CONFIG" = baseline ]; then
  while IFS=$'\t' read -r scan scanfile mask tpl; do
    if [ "$(realpath "$(dirname "$scanfile")")" != "$(realpath "$SCAN_ROOT/$scan")" ] || [ ! -f "$SCAN_ROOT/$scan/orientation.json" ]; then
      echo "invalid oriented scan mapping for $scan"; exit 1
    fi
  done < "$LOGDIR/scans.tsv"
fi
N=$(wc -l < "$LOGDIR/scans.tsv"); echo "$N scans to process"
[ "$N" -gt 0 ] || { echo "nothing to do"; exit 0; }

FINEQC_ARG=""; [ "$FINE_QC" = "1" ] && FINEQC_ARG="--fine-qc"
NOGIF_ARG=""; [ "$NO_GIF" = "1" ] && NOGIF_ARG="--no-gif"

# run one step: step <scan> <name> <marker file> <command...>
step() {
  local scan="$1" name="$2" marker="$3"; shift 3
  local revision_marker="$marker"
  if [ "$CONFIG" = baseline ] && [[ "$name" =~ ^(04|05|06|07|08|09|10|11|12)$ ]]; then
    revision_marker="$OUT_ROOT/$scan/.step_markers/v3_${name}_${tpl}"
    if [ "${partial_start:-0}" = 1 ] && [[ "$name" =~ ^(10|11|12)$ ]]; then
      revision_marker="$OUT_ROOT/$scan/.step_markers/v4_${name}_${mapped_tpl}_${tpl}"
    fi
  fi
  local selection_changed=0
  if [ "${partial_start:-0}" = 1 ] && [[ "$name" =~ ^(10|11)$ ]] && [ "$OUT_ROOT/$scan/family_selection.json" -nt "$revision_marker" ]; then
    selection_changed=1
  fi
  if [ "$FORCE" != "1" ] && [ -e "$marker" ] && [ -e "$revision_marker" ] && [ "$selection_changed" = 0 ]; then printf '%s\t%s\tskipped (done)\t0\n' "$scan" "$name" >> "$STATUS"; return 0; fi
  if [ "$DRY_RUN" = "1" ]; then echo "[dry-run] $scan $name: $*"; return 0; fi
  if [ "$revision_marker" != "$marker" ]; then
    mkdir -p "$(dirname "$revision_marker")" || return 1
    rm -f "$revision_marker"
  fi
  local t0=$SECONDS
  echo "[$(date +%H:%M:%S)] $scan: $name" >> "$LOGDIR/$scan.log"
  echo "[$(date +%H:%M:%S)] $scan: $name ..."
  timeout "$STEP_TIMEOUT" "$@" >> "$LOGDIR/$scan.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && [ -e "$marker" ]; then
    if [ "$revision_marker" != "$marker" ]; then touch "$revision_marker" || return 1; fi
    printf '%s\t%s\tok\t%d\n' "$scan" "$name" $((SECONDS - t0)) >> "$STATUS"; return 0
  fi
  local why="failed (exit $rc)"; [ $rc -eq 124 ] && why="timeout"; [ $rc -eq 0 ] && why="no output file"
  printf '%s\t%s\t%s\t%d\n' "$scan" "$name" "$why" $((SECONDS - t0)) >> "$STATUS"
  echo "[$(date +%H:%M:%S)] $scan: $name $why  (see $LOGDIR/$scan.log)"
  return 1
}

# worker k handles the scans k, k+JOBS, k+2*JOBS, ... on GPU k % NGPU;   run_workers <function>
run_workers() {
  local fn="$1" k gpu_index gpu
  for ((k = 0; k < JOBS; k++)); do
    gpu_index=$((k % NGPU))
    gpu="${gpu_ids[$gpu_index]:-$((gpu_index + ${GPU_OFFSET:-0}))}"
    (
      i=0
      while IFS=$'\t' read -r scan scanfile mask tpl; do
        if (( i % JOBS == k )); then "$fn" "$scan" "$scanfile" "$mask" "$tpl" "$gpu"; fi
        i=$((i + 1))
      done < "$LOGDIR/scans.tsv"
    ) &
  done
  wait
}

# ------------------------------------------------------------------ 00: nnU-Net fallback on oriented inputs (only where mask_<model>.nii.gz is missing)
segment_if_missing() {
  local scan="$1" scanfile="$2" mask="$3" gpu="$5"
  [ -e "$mask" ] && return 0                         # an existing mask is never recomputed (not even with FORCE=1: it may be one you copied in)
  export CUDA_VISIBLE_DEVICES="$gpu"
  step "$scan" 00 "$mask" "$PY" src/00_nnunet_segment.py --scan "$scanfile" --mask "$mask" --model-dir "$NNUNET_DIR" || true
}
run_workers segment_if_missing

# ------------------------------------------------------------------ 03: template centerlines, once per template
for tpl in $(cut -f4 "$LOGDIR/scans.tsv" | sort -u); do
  if [ "$DRY_RUN" = "1" ]; then
    [ -e "$TEMPLATE_CENTERLINES/$tpl/centerlines.npz" ] && continue
    step "_templates" "03 $tpl" "$TEMPLATE_CENTERLINES/$tpl/centerlines.npz" \
      "$PY" src/03_extract_template_centerlines.py --obj "$TEMPLATES/$tpl.obj" --out "$TEMPLATE_CENTERLINES"
  else
    mkdir -p "$TEMPLATE_CENTERLINES" || exit 1
    (
      flock 8 || exit 1
      # Template centerlines are shared even on a forced baseline rerun.
      [ -e "$TEMPLATE_CENTERLINES/$tpl/centerlines.npz" ] && exit 0
      step "_templates" "03 $tpl" "$TEMPLATE_CENTERLINES/$tpl/centerlines.npz" \
        "$PY" src/03_extract_template_centerlines.py --obj "$TEMPLATES/$tpl.obj" --out "$TEMPLATE_CENTERLINES"
    ) 8>"$TEMPLATE_CENTERLINES/.$tpl.lock" || exit 1
  fi
done

# ------------------------------------------------------------------ 04 ... 11 per scan
process_scan() {
  local scan="$1" scanfile="$2" mask="$3" tpl="$4" gpu="$5"
  export CUDA_VISIBLE_DEVICES="$gpu"
  local D="$OUT_ROOT/$scan"
  local C="$D/centerlines" CS="$D/centerlines_stent" M="$D/stent_mask" O="$D/overlay" L="$D/local" PH="$D/phase" I="$D/init" F="$D/final" Q="$D/quality"
  local partial_start=0 mapped_tpl="$tpl"
  local -a outlet_args=() quality_region_args=() init_args=() local_args=()
  if [ "$CONFIG" = baseline ]; then
    L="$D/start_local"
    local alternative
    for alternative in "$(dirname "$mask")"/mask_*.nii.gz; do
      if [ -f "$alternative" ] && ! [ "$alternative" -ef "$mask" ]; then
        outlet_args=(--outlet-mask "$alternative"); break
      fi
    done
  fi
  local OBJ="$TEMPLATES/$tpl.obj" TD="$TEMPLATE_CENTERLINES/$tpl"
  [ -e "$TD/centerlines.npz" ] || [ "$DRY_RUN" = "1" ] || { printf '%s\t%s\t%s\t0\n' "$scan" "pipeline" "skipped (no template centerlines for $tpl)" >> "$STATUS"; return 1; }
  [ -e "$mask" ] || [ "$DRY_RUN" = "1" ] || { printf '%s\t%s\t%s\t0\n' "$scan" "pipeline" "skipped (no mask: $(basename "$mask"))" >> "$STATUS"; return 1; }
  echo "[$(date +%H:%M:%S)] === $scan  (template $tpl, $CONFIG, model $MODEL, GPU $gpu)"
  step "$scan" 04 "$C/marker.json" "$PY" src/04_extract_image_centerlines.py "${outlet_args[@]}" $Y_ARG_UP --scan "$scanfile" --mask "$mask" --out "$C" || return 1
  if [ "$DRY_RUN" != "1" ] && [ -e "$M/stent_report.json" ] && ! grep -q '"method": "tophat"' "$M/stent_report.json"; then
    echo "[$(date +%H:%M:%S)] $scan: old v1 stent mask found, redoing 04 with v2" >> "$LOGDIR/$scan.log"; rm -rf "$M"
  fi
  if [ "$REFINE_AXIS" = "1" ]; then      # 04 = strut mask + stent-axis centerlines; from here on the stent-axis folder is the image folder of every step
    step "$scan" 05 "$CS/centerline_refine_report.json" "$PY" src/05_extract_stent_mask.py --image-dir "$C" --out "$M" $FINEQC_ARG --refine-centerlines-out "$CS" || return 1
    C="$CS"
  else
    step "$scan" 05 "$M/stent_struts.nii.gz" "$PY" src/05_extract_stent_mask.py --image-dir "$C" --out "$M" $FINEQC_ARG || return 1
  fi
  [ "$STENT_TOP" = "1" ] && init_args=(--stent-dir "$M" --pre-mm 200)      # the axial search window centred on the stent top
  step "$scan" 06 "$I/$tpl/template_bent.obj" "$PY" src/06_init_template_on_image.py "${init_args[@]}" --physics --phys-harder --roll-range-deg "$ROLL_DEG" $FINEQC_ARG \
       --image-dir "$C" --obj "$OBJ" --template-dir "$TD" --out "$I" --case-name "$scan" --scores-csv "$D/scores.csv" || return 1
  step "$scan" 07 "$F/$tpl/template_registered.obj" "$PY" src/07_register_template_to_image.py --harder $FINEQC_ARG \
       --init-dir "$I" --image-dir "$C" --obj "$OBJ" --template-dir "$TD" --out "$F" --case-name "$scan" --scores-csv "$D/scores.csv" || return 1
  if [ "$PHASE" = "1" ]; then   # never fatal; image only; writes template_phase_target.obj only if a branch is a strut period off / rotated
    step "$scan" 08 "$PH/$tpl/phase_report.json" "$PY" src/08_global_phase_search.py \
         --mesh "$F/$tpl/template_registered.obj" --template-obj "$OBJ" --template-dir "$TD" --image-dir "$C" --out "$PH" $PH_ARG || { [ "$CONFIG" != baseline ] || return 1; }
  fi
  if [ "$LOCAL" = "1" ]; then   # never fatal; image only. 08 checks for a 07 target in $PH (relax it, 06 mesh as fallback) or fits the 06 mesh
    local local_marker="$L/$tpl/template_local.obj"
    [ "$CONFIG" = baseline ] && local_marker="$L/$tpl/local_report.json"
    step "$scan" 09 "$local_marker" "$PY" src/09_local_register_image.py $FINEQC_ARG \
         --mesh "$F/$tpl/template_registered.obj" --phase-dir "$PH" --template-obj "$OBJ" --image-dir "$C" --out "$L" || { [ "$CONFIG" != baseline ] || return 1; }
  fi
  if [ "$CONFIG" = baseline ]; then
    L="$D/local"
    partial_start=$("$PY" -c 'import sys; from pathlib import Path; from utils.device_anatomy import proximal_only_asset; print(int(proximal_only_asset(Path(sys.argv[1]))))' "$OBJ") || return 1
    step "$scan" 10 "$D/family_selection.json" "$PY" src/10_candidate_selection.py --case-dir "$D" --template-obj "$OBJ" \
         --roll-deg "$ROLL_DEG" $FINEQC_ARG || return 1
    if [ "$DRY_RUN" != 1 ]; then
      local chosen
      chosen=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["selected_geometry"])' "$D/family_selection.json") || return 1
      if [ "$chosen" != "$tpl" ]; then
        tpl="$chosen"
        I="$D/template_review/$tpl/init"; F="$D/template_review/$tpl/final"
        OBJ="$TEMPLATES/$tpl.obj"; TD="$TEMPLATE_CENTERLINES/$tpl"
      fi
    fi
    quality_region_args=(--template-region-scoring)
  fi
  [ -e "$L/$tpl/template_local.obj" ] && local_args=(--local-dir "$L")
  if [ "$OVERLAY" = "1" ]; then   # never fatal; overlay of the final mesh (08 if it exists, else 06)
    local FINALMESH="$F/$tpl/template_registered.obj"; [ -e "$L/$tpl/template_local.obj" ] && FINALMESH="$L/$tpl/template_local.obj"
    step "$scan" 11 "$O/overlay_report.json" "$PY" src/11_stent_overlay.py --image-dir "$C" --mesh "$FINALMESH" \
         --stent-seg "$M/stent_struts.nii.gz" --out "$O" || true
  fi
  step "$scan" 12 "$Q/stage_comparison.txt" "$PY" src/12_registration_quality.py --stage all "${quality_region_args[@]}" $NOGIF_ARG "${local_args[@]}" \
       --image-dir "$C" --stent-dir "$M" --init-dir "$I" --final-dir "$F" --template-obj "$OBJ" --template-dir "$TD" --device-map "$MAP" \
       --out "$Q" --case-name "$scan" --quality-csv "$D/quality.csv" || return 1
  echo "[$(date +%H:%M:%S)] === $scan finished"
}
run_workers process_scan

# ------------------------------------------------------------------ summary + merged tables
[ "$DRY_RUN" = "1" ] && { echo "dry run finished"; exit 0; }
"$PY" - "$LOGDIR" "$OUT_ROOT" "$CONFIG" "$MERGE_BATCH_CSV" <<'EOF'
import csv, glob, json, os, sys
logdir, out, config, merge_batch_csv = sys.argv[1:]
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(logdir, "status.tsv"))]
scans = [l.split("\t") for l in open(os.path.join(logdir, "scans.tsv")).read().splitlines()]
bad = {}
for r in rows:
    if r[2] not in ("ok",) and not r[2].startswith("skipped (done)"):
        bad.setdefault(r[0], []).append(f"{r[1]}: {r[2]}")
lines = ["scan\ttemplate\tstatus\tF1@1.5mm init\tregistered\tlocal"]
n_ok = 0
for stem, _, _, tpl in scans:
    selection = os.path.join(out, stem, "family_selection.json")
    if config == "baseline" and os.path.exists(selection):
        tpl = json.load(open(selection))["selected_geometry"]
    f = {}
    p = os.path.join(out, stem, "quality", "stage_comparison.json")
    if os.path.exists(p):
        for r in json.load(open(p)):
            f[r["stage"]] = r["f1_by_tol"].get("1.5mm")
    status = "OK" if stem not in bad and f else ("FAILED " + "; ".join(bad.get(stem, ["no quality result"])))
    n_ok += status == "OK"
    lines.append("\t".join([stem, tpl, status] + [f"{f[s]:.3f}" if f.get(s) is not None else "" for s in ("init", "registered", "local")]))
open(os.path.join(logdir, "summary.tsv"), "w").write("\n".join(lines) + "\n")
if merge_batch_csv == "1":
    for name, key in (("scores", "scores.csv"), ("quality", "quality.csv")):
        allrows, cols = [], []
        for f in sorted(glob.glob(os.path.join(out, "*", key))):
            with open(f, newline="") as fh:
                rd = csv.DictReader(fh)
                for c in rd.fieldnames or []:
                    if c not in cols: cols.append(c)
                allrows += list(rd)
        if allrows:
            with open(os.path.join(out, f"batch_{name}_all.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(allrows)
print(f"\n{n_ok} of {len(scans)} scans finished all steps. summary: {logdir}/summary.tsv")
for s, why in bad.items():
    print(f"  {s}: " + "; ".join(why))
EOF
[ "$?" = 0 ] || exit 1
echo "end $(date)"
if [ "$CONFIG" = baseline ]; then
  awk -F '\t' 'NR > 1 && $3 != "OK" { bad = 1 } END { exit bad }' "$LOGDIR/summary.tsv"
fi
