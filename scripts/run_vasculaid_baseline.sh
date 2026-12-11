#!/usr/bin/env bash
set -euo pipefail

scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd -- "$scripts/.." && pwd -P)"   # the repository folder
self="$scripts/$(basename -- "${BASH_SOURCE[0]}")"
project="$(cd -- "$root/.." && pwd -P)"
tmp="${RINGFIT_TMP:-$HOME/tmp}"
export TMPDIR="$tmp" TMP="$tmp" TEMP="$tmp"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="${PY:-$HOME/anaconda3/envs/SIRE/bin/python}"
model_dir="${NNUNET_DIR_000:-$HOME/nnUNet/nnUNet_results_000}"
gpu="${GPU_OFFSET:-0}"
session="${SESSION:-}"

usage() {
  cat <<'EOF'
Usage: scripts/run_vasculaid_baseline.sh [INPUT_DIR [OUTPUT_DIR]]

An input directory with device_mapping.json runs the mapped cohort and reuses
completed work in RESULTS/vasculaid_nl_baseline_per_scan_m000 by default.
A flat input directory runs each .nii.gz as a Gore Excluder RLT 31 mm case.
The flat input defaults to DATA/test_files_vasculaid with a new timestamped result.
Each GPU runs a CT through step 12 before starting another CT.

NNUNET_DIR_000   Model directory (default ~/nnUNet/nnUNet_results_000)
GPU_OFFSET      First of two GPUs for segmentation and fitting (default 0, uses GPUs 0 and 1)
SESSION         tmux session name (stent_vasculaid_nl_m000 for a mapped cohort)
PY              Pipeline Python (default ~/anaconda3/envs/SIRE/bin/python)
EOF
}

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

shopt -s nullglob
stage_scans() {
  local input="$1" raw="$2" scan stem case_dir
  local -a scans=("$input"/*.nii.gz)
  (( ${#scans[@]} > 0 )) || die "No .nii.gz files in $input"
  for scan in "${scans[@]}"; do
    [[ -f "$scan" && -r "$scan" ]] || die "Cannot read scan $scan"
    stem="$(basename -- "$scan" .nii.gz)"
    if [[ "$stem" =~ ^VASCr_AAA_NL_([0-9]+)_(.+)$ ]]; then
      stem="${BASH_REMATCH[1]}_${BASH_REMATCH[2]}"
    fi
    stem="${stem//[^a-zA-Z0-9_.-]/_}"
    case_dir="$raw/GE_${stem}_31mm"
    [[ ! -e "$case_dir" ]] || die "Two filenames map to $(basename -- "$case_dir")"
    mkdir -- "$case_dir"
    ln -s -- "$scan" "$case_dir/scan.nii.gz"
    printf 'Case %s from %s\n' "${case_dir##*/}" "${scan##*/}"
  done
}

stage_mapped_scans() {
  "$py" - "$1" "$2" "$project/DATA/templates" <<'PYTHON'
import json
from pathlib import Path
import re
import sys

source, staged, templates = map(Path, sys.argv[1:])
images = json.loads((source / 'device_mapping.json').read_text())['images']
if not images or any(path.name not in images for path in staged.iterdir()):
    raise SystemExit('Empty or changed cohort mapping. Choose a separate output directory for a different cohort.')
for case, entry in sorted(images.items()):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', case):
        raise SystemExit(f'Invalid case name: {case!r}')
    scan = source / case / 'scan.nii.gz'
    template = templates / f"{entry.get('template')}.obj"
    if not scan.is_file() or not template.is_file():
        raise SystemExit(f'Missing scan or mapped template for {case}: {scan}, {template}')
    folder = staged / case
    folder.mkdir(exist_ok=True)
    link = folder / scan.name
    if link.is_symlink():
        if link.resolve() != scan.resolve():
            raise SystemExit(f'Cached case {case} refers to a different input folder.')
    else:
        link.symlink_to(scan)
    mask = source / case / 'mask_000.nii.gz'
    cached_mask = folder / mask.name
    if mask.is_file() and not cached_mask.exists() and not cached_mask.is_symlink():
        cached_mask.symlink_to(mask)
PYTHON
}

map_oriented_scans() {
  "$py" - "$@" <<'PYTHON'
import json
from pathlib import Path
import sys

source, folder, target = map(Path, sys.argv[1:4])
case, workbook = folder.name, sys.argv[4] == '1'
mapping = json.loads(source.read_text())
entry = mapping['images'][case]
if not entry.get('template'):
    raise SystemExit(f'Missing device template for {case}')
scan, mask = folder / 'scan.nii.gz', folder / 'mask_000.nii.gz'
if workbook:
    entry.update(scan_paths=[str(scan)], mask_paths={'000': str(mask)}, mask_path=str(mask),
                 mask_source='nnU-Net model 000', mask_candidates=[])
else:
    entry.update(scan_paths=[str(scan)], mask_paths={'000': str(mask)})
    if entry['mask_path']:
        entry['mask_path'] = str(mask)
    for candidate in entry['mask_candidates']:
        candidate['path'] = str(mask)
mapping['images'] = {case: entry}
target.write_text(json.dumps(mapping, indent=2) + '\n')
PYTHON
}

process_scan() {
  local case_dir="$1" device="$2" case="${1##*/}"
  local mask="$case_dir/mask_000.nii.gz" scratch="$work/cases/$case"
  local case_log="$logs/$case" case_oriented="$oriented/$case" source_map="$input/device_mapping.json"
  local temporary_mask="$scratch/mask_000.nii.gz" scan_root="$scratch/oriented"
  local -a orient_args=()
  mkdir -p -- "$case_log" "$case_oriented" "$scan_root" || return 1

  stage=00
  if [[ -s "$mask" ]] && gzip -t -- "$mask"; then
    printf 'GPU %s | %s | 00 using saved mask\n' "$device" "$case"
  else
    printf 'GPU %s | %s | 00 nnU-Net\n' "$device" "$case"
    CUDA_VISIBLE_DEVICES="$device" "$py" src/00_nnunet_segment.py \
      --scan "$case_dir/scan.nii.gz" --mask "$temporary_mask" \
      --model-dir "$model_dir" --device cuda > "$case_log/00.log" 2>&1 \
      && gzip -t -- "$temporary_mask" >> "$case_log/00.log" 2>&1 \
      && mv -Tf -- "$temporary_mask" "$mask" || return 1
    orient_args=(--force)
  fi

  stage=01
  printf 'GPU %s | %s | 01 orientation\n' "$device" "$case"
  # Give the orientation script a private report while keeping the CT and mask on disk.
  ln -s -- "$case_oriented" "$scan_root/$case" || return 1
  if [[ ! -s "$case_oriented/scan.nii.gz" || ! -s "$case_oriented/mask_000.nii.gz" ]]; then
    orient_args=(--force)
  fi
  "$py" src/01_orient_scans.py --scan-root "$raw" --out-root "$scan_root" \
    --only "$case" "${orient_args[@]}" > "$case_log/01.log" 2>&1 || return 1
  [[ -s "$case_oriented/orientation.json" && -s "$case_oriented/scan.nii.gz" && \
     -s "$case_oriented/mask_000.nii.gz" ]] || return 1
  cp -- "$scan_root/orientation_report.tsv" "$case_log/" || return 1

  stage=02
  printf 'GPU %s | %s | 02 device mapping\n' "$device" "$case"
  if (( ! mapped )); then
    source_map="$scratch/device_mapping.json"
    "$py" src/02_make_device_mapping.py --scan-root "$scan_root" --models 000 --out "$source_map" \
      > "$case_log/02.log" 2>&1 || return 1
  fi
  map_oriented_scans "$source_map" "$case_oriented" "$case_log/device_mapping.json" "$mapped" \
    >> "$case_log/02.log" 2>&1 || return 1

  stage=03–12
  CONFIG=baseline FOREGROUND=1 DRY_RUN=0 ONLY= LIMIT=0 MASK_NAME=mask_000.nii.gz \
    SCAN_ROOT="$scan_root" MAP="$case_log/device_mapping.json" OUT_ROOT="$out" \
    LOGDIR="$case_log" NNUNET_DIR_000="$model_dir" PY="$py" MERGE_BATCH_CSV=0 \
    GPU_DEVICES= GPU_OFFSET="$device" JOBS=1 NGPU=1 bash "$root/run_pipeline.sh" 000
}

run_gpu() {
  local slot="$1" index case stage status=0 device="$((gpu + $1))"
  for ((index = slot; index < ${#cases[@]}; index += 2)); do
    case="${cases[index]##*/}"
    stage=setup
    if process_scan "${cases[index]}" "$device"; then
      printf 'GPU %s | %s | finished through step 12\n' "$device" "$case"
    else
      printf 'GPU %s | %s | failed at %s. See %s/%s\n' "$device" "$case" "$stage" "$logs" "$case" >&2
      status=1
    fi
  done
  return "$status"
}

run_workflow() {
  local input="$1" out="$2" raw oriented="$2/oriented"
  local worker pid status=0 mapped=0
  local logs="$out/logs/run_$(date +%Y%m%d_%H%M%S)_$$"
  local -a worker_pids=() cases
  cd -- "$root"
  exec 9>"$out/.cohort.lock"
  flock -n 9 || die "Another local run is using $out"
  work="$(mktemp -d "$TMPDIR/stent_vasculaid_m000.XXXXXX")"
  trap 'find "$work" -depth -delete' EXIT
  if [[ -f "$input/device_mapping.json" ]]; then
    mapped=1
    raw="$out/prepared"
    mkdir -p -- "$raw"
    stage_mapped_scans "$input" "$raw"
  else
    raw="$work/raw"
    mkdir -- "$raw"
    stage_scans "$input" "$raw"
  fi

  cases=("$raw"/*)
  mkdir -p -- "$logs"
  printf '\n%s scans, one at a time on each GPU. Per-scan logs: %s\n' "${#cases[@]}" "$logs"
  for ((worker = 0; worker < 2 && worker < ${#cases[@]}; worker++)); do
    run_gpu "$worker" &
    worker_pids+=("$!")
  done
  for pid in "${worker_pids[@]}"; do
    wait "$pid" || status=1
  done
  (( status == 0 )) || die "Some scans failed. See $logs"
}

if [[ "${1:-}" == --worker ]]; then
  run_workflow "$2" "$3"
  exit
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  usage
  exit
fi
(( $# <= 2 )) || die 'Expected input and output directories. See --help.'
input="$(realpath -e -- "${1:-$project/DATA/test_files_vasculaid}")"
[[ -d "$input" ]] || die "Input is not a directory: $input"
if [[ -f "$input/device_mapping.json" ]]; then
  mapped=1
  default_out="$project/RESULTS/vasculaid_nl_baseline_per_scan_m000"
  session="${session:-stent_vasculaid_nl_m000}"
else
  mapped=0
  default_out="$project/RESULTS/stents_automatic_vasculaid_baseline_oriented_m000_$(date +%Y%m%d_%H%M%S)"
  session="${session:-stent_vasculaid_m000}"
  scans=("$input"/*.nii.gz)
  (( ${#scans[@]} > 0 )) || die "No .nii.gz files in $input"
  [[ -s "$project/DATA/templates/gore_RLT_31.obj" ]] || die 'The required starting template DATA/templates/gore_RLT_31.obj is missing.'
fi
out="$(realpath -m -- "${2:-$default_out}")"
[[ -x "$py" ]] || die "Cannot run Python at $py"
py="$(realpath -s -- "$py")"
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || die 'GPU_OFFSET must be a nonnegative GPU index.'
case "$out/" in
  "$project"/|"$root"/|"$project/DATA"/|"$project/DATA"/*|"$input"/|"$input"/*) die 'Choose a separate results directory.' ;;
esac
[[ -d "$model_dir" ]] || die "Model 000 directory is missing: $model_dir (set NNUNET_DIR_000 to override)."
model_dir="$(realpath -e -- "$model_dir")"
checkpoint="$(find -L "$model_dir" -type f -path '*/fold_0/checkpoint_final.pth' -print -quit)"
[[ -n "$checkpoint" ]] || die "No fold_0/checkpoint_final.pth found under $model_dir."
command -v tmux >/dev/null || die 'tmux is required.'
if tmux has-session -t "=$session" 2>/dev/null; then
  die "tmux session $session already exists. Attach to it or set SESSION to another name."
fi

mkdir -p -- "$TMPDIR" "$(dirname -- "$out")"
if (( mapped )); then
  mkdir -p -- "$out"
else
  mkdir -- "$out" || die "Choose a new output directory: $out"
fi
tmux new-session -d -s "$session" -c "$root" \
  /usr/bin/env "TMPDIR=$TMPDIR" "TMP=$TMP" "TEMP=$TEMP" "PY=$py" \
  "NNUNET_DIR_000=$model_dir" "GPU_OFFSET=$gpu" bash -c '
    set -o pipefail
    bash "$1" --worker "$2" "$3" 2>&1 | tee -a "$3/run.log"
    status=$?
    printf "\nExit code %s. Log: %s/run.log\n" "$status" "$3"
    read -r -p "Press Enter to close this tmux window. "
    exit "$status"
  ' bash "$self" "$input" "$out"
printf 'Started %s\nOutput: %s\nAttach with: tmux attach -t %q\n' "$session" "$out" "$session"
