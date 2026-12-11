#!/bin/bash
#SBATCH --job-name=stent_vasculaid_nl_m000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=180G
#SBATCH --time=60:00:00
#SBATCH --partition=mia,mia-pof,am
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err

# From the CODE directory of the project (with ../DATA and ../RESULTS next to it):
#   sbatch scripts/run_vasculaid_nl.sbatch [cohort_dir] [results_dir]
# Optional overrides: STENT_PROJECT_DIR, STENT_CONDA_ENV, PY, NNUNET_DIR_000.
set -eo pipefail
umask 077
tmp="${RINGFIT_TMP:-$HOME/tmp}"
export TMPDIR="$tmp" TMP="$tmp" TEMP="$tmp"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ $# -le 2 ]] || die 'Expected at most two arguments: cohort_dir and results_dir.'
[[ -n "${SLURM_JOB_ID:-}" ]] || die 'Submit this script with sbatch.'
if [[ -z "${PY:-}" ]]; then
  source /etc/profile.d/modules.sh
  module load anaconda3/2025.06
  source activate "${STENT_CONDA_ENV:-ai4evar}"
  PY="$(command -v python)"
fi
set -u

cd -P -- "${STENT_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
project="$PWD"
raw="$(realpath -e -- "${1:-$project/../DATA/VasculaidVASCr_AAA_NL_}")"
out="$(realpath -m -- "${2:-$project/../RESULTS/vasculaid_nl_baseline_per_scan_m000}")"
default_model_dir="$HOME"/nnUNet/nnUNet_results/Dataset000_AAA_RADAR_Vasculaid
export NNUNET_DIR_000="$(realpath -m -- "${NNUNET_DIR_000:-$default_model_dir}")"
[[ -r "$raw/device_mapping.json" && -f run_pipeline.sh ]] || die 'The transferred project or cohort mapping is missing.'
[[ "$out" != "$project" && "$out" != "$raw" && "$out" != "$raw/"* ]] || die 'Use a separate results directory.'

allocation="${CUDA_VISIBLE_DEVICES:-}"
[[ -n "$allocation" ]] || die 'Slurm did not expose any CUDA devices. Check the GPU request.'
IFS=, read -r -a devices <<< "$allocation"
workers="${#devices[@]}"
threads=$(( ${SLURM_CPUS_PER_TASK:-$workers} / workers ))
(( threads >= 1 )) || die 'Request at least one CPU per GPU.'
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$threads" CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg

mkdir -p -- "$TMPDIR" "$out"
exec 9>"$out/.slurm.lock"
flock -n 9 || die "Another job is using $out"
scratch="$(mktemp -d "$TMPDIR/stent-slurm-${SLURM_JOB_ID}.XXXXXX")"
trap 'find "$scratch" -depth -delete' EXIT
export MPLCONFIGDIR="$scratch/matplotlib"
prepared="$out/prepared"
oriented="$out/oriented"
logs="$out/batch_logs/slurm-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
mkdir -p -- "$prepared" "$logs/segmentation" "$MPLCONFIGDIR" "$scratch/ready"

printf 'Job %s on %s | GPUs %s | %s CPU threads per worker\n' "$SLURM_JOB_ID" "$(hostname)" "$allocation" "$threads"
printf 'Cohort: %s\nResults: %s\nModel 000: %s\n' "$raw" "$out" "$NNUNET_DIR_000"
"$PY" - "$raw" "$prepared" "$NNUNET_DIR_000" "$workers" "$logs/cases.txt" <<'PYTHON'
import importlib
import json
import re
import sys
from pathlib import Path

import matplotlib, SimpleITK, torch, trimesh
from scipy import ndimage
from skimage.morphology import skeletonize
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

raw, prepared, model_dir = map(Path, sys.argv[1:4])
gpu_count = torch.cuda.device_count()
if not torch.cuda.is_available() or gpu_count != int(sys.argv[4]):
    raise SystemExit(f'PyTorch sees {gpu_count} CUDA devices, expected {sys.argv[4]}')
trainer = importlib.import_module('00_nnunet_segment').find_trainer_dir(model_dir)
for relative in ('dataset.json', 'plans.json', 'fold_0/checkpoint_final.pth'):
    if not (trainer / relative).is_file():
        raise SystemExit(f'Missing model file {trainer / relative}')

images = json.loads((raw / 'device_mapping.json').read_text())['images']
if not images:
    raise SystemExit('The cohort mapping contains no scans')
for case, entry in sorted(images.items()):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', case):
        raise SystemExit(f'Invalid case name {case!r}')
    template = entry.get('template')
    if not template or not (Path('../DATA/templates') / f'{template}.obj').is_file():
        raise SystemExit(f'Missing mapped template for {case}: {template}')
    source = raw / case / 'scan.nii.gz'
    if not source.is_file():
        raise SystemExit(f'Missing cohort CT {source}')
    folder = prepared / case
    folder.mkdir(exist_ok=True)
    scan = folder / 'scan.nii.gz'
    if scan.is_symlink():
        if scan.resolve() != source.resolve():
            raise SystemExit(f'Use a different results directory for the changed source of {case}')
    else:
        scan.symlink_to(source)
    existing_mask = raw / case / 'mask_000.nii.gz'
    cached_mask = folder / 'mask_000.nii.gz'
    if existing_mask.is_file() and not cached_mask.exists() and not cached_mask.is_symlink():
        cached_mask.symlink_to(existing_mask)
Path(sys.argv[5]).write_text(''.join(f'{case}\n' for case in sorted(images)))
PYTHON
mapfile -t cases < "$logs/cases.txt"

segment_worker() {
  local slot="$1" index case mask temporary_mask log
  export CUDA_VISIBLE_DEVICES="${devices[slot]}"
  for ((index=slot; index<${#cases[@]}; index+=workers)); do
    case="${cases[index]}"
    mask="$prepared/$case/mask_000.nii.gz"
    if [[ -s "$mask" ]] && gzip -t -- "$mask"; then
      touch "$scratch/ready/$case"
      continue
    fi
    log="$logs/segmentation/$case.log"
    temporary_mask="$scratch/$case/mask_000.nii.gz"
    printf 'Segmenting %s on GPU %s\n' "$case" "$CUDA_VISIBLE_DEVICES"
    if TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch" \
        "$PY" src/00_nnunet_segment.py --scan "$prepared/$case/scan.nii.gz" --mask "$temporary_mask" \
        --model-dir "$NNUNET_DIR_000" --device cuda > "$log" 2>&1 \
        && gzip -t -- "$temporary_mask" >> "$log" 2>&1 && mv -Tf -- "$temporary_mask" "$mask"; then
      touch "$scratch/ready/$case"
    else
      printf 'Segmentation failed for %s. See %s\n' "$case" "$log" >&2
    fi
  done
}

pids=()
for ((slot=0; slot<workers; slot++)); do
  segment_worker "$slot" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || true; done

ready=()
printf 'case\tsegmentation\n' > "$logs/segmentation_status.tsv"
for case in "${cases[@]}"; do
  if [[ -f "$scratch/ready/$case" ]]; then
    ready+=("$case")
    printf '%s\tOK\n' "$case" >> "$logs/segmentation_status.tsv"
  else
    printf '%s\tFAILED\n' "$case" >> "$logs/segmentation_status.tsv"
  fi
done
(( ${#ready[@]} > 0 )) || die "No usable masks. See $logs/segmentation_status.tsv"
printf 'Orienting %s of %s scans\n' "${#ready[@]}" "${#cases[@]}"
"$PY" src/01_orient_scans.py --scan-root "$prepared" --out-root "$oriented" --only "${ready[@]}"

# Keep the original workbook-derived template choices and use paths on this cluster.
"$PY" - "$raw/device_mapping.json" "$oriented" "$scratch/device_mapping.json" "${ready[@]}" <<'PYTHON'
import json
import sys
from pathlib import Path

original, oriented, target = map(Path, sys.argv[1:4])
mapping = json.loads(original.read_text())
images = {}
for case in sys.argv[4:]:
    folder = oriented / case
    scan, mask = folder / 'scan.nii.gz', folder / 'mask_000.nii.gz'
    if not all(p.is_file() and p.stat().st_size for p in (scan, mask, folder / 'orientation.json')):
        raise SystemExit(f'Incomplete orientation for {case}')
    entry = dict(mapping['images'][case])
    entry.update(scan_paths=[str(scan)], mask_paths={'000': str(mask)}, mask_path=str(mask),
                 mask_source='nnU-Net model 000', mask_candidates=[])
    images[case] = entry
mapping['images'] = images
target.write_text(json.dumps(mapping, indent=1) + '\n')
PYTHON
mv -Tf -- "$scratch/device_mapping.json" "$oriented/device_mapping.json"

pipeline_status=0
FOREGROUND=1 DRY_RUN=0 ONLY= LIMIT=0 CONFIG=baseline MASK_NAME=mask_000.nii.gz \
  SCAN_ROOT="$oriented" MAP="$oriented/device_mapping.json" OUT_ROOT="$out" LOGDIR="$logs/baseline" \
  JOBS="$workers" NGPU="$workers" GPU_DEVICES="$allocation" PY="$PY" \
  bash "$project/run_pipeline.sh" 000 || pipeline_status=$?
printf 'Baseline summary: %s/baseline/summary.tsv\n' "$logs"
if (( pipeline_status != 0 )); then exit "$pipeline_status"; fi
(( ${#ready[@]} == ${#cases[@]} )) || die "Some scans failed segmentation. See $logs/segmentation_status.tsv"
