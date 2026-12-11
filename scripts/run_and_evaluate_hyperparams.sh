#!/usr/bin/env bash
# Choice of the seven weights of the registration loss (step 07) on ten tuning scans WITHOUT manual annotations, judged by F1 against the automatic strut mask.
#
#   scripts/run_and_evaluate_hyperparams.sh          starts tmux session "stent_hyperparams" and returns; runs everything and evaluates
#   scripts/run_and_evaluate_hyperparams.sh eval     only (re)writes the CSV files and the LaTeX table from what has finished
#   DRY_RUN=1 scripts/run_and_evaluate_hyperparams.sh   only print which steps would run
#
# 15 settings: the weights used in the paper (00_baseline) and each weight halved and doubled, one at a time.
# Tuning scans: drawn once with a fixed seed from DATA/ALL_scans_oriented, 4 Endurant / 3 Excluder / 3 Conformable, no patient of DATA/Ground_truths_EGJ.
# Needs NO earlier results: 00_baseline runs the whole pipeline (run_pipeline.sh, steps 04-10 and 12); steps 04-06 do not depend on these weights,
# so the other 14 settings copy them from 00_baseline and only run steps 07-10 and 12.
# Needs only: DATA/ALL_scans_oriented with device_mapping.json (00 / 01 / 02 as for run_pipeline.sh), DATA/templates and DATA/Ground_truths_EGJ (to exclude those patients).
# Output: RESULTS/hyperparam_ablation/<setting>/<scan>/ , tuning_scans.txt, ablation_summary.csv, ablation_per_scan.csv, table_ablation.tex
# The final evaluation prints whether the weights of the paper have the highest mean F1 at 1.5 mm.
# A re-run skips finished steps, so after an interruption just call the script again.
# Settings (environment): JOBS=3 NGPU=3 (scans in parallel / GPUs), GPU_DEVICES=0,1,2, OUT, ONLY_SETTINGS=01_metal_x0.5 (00_baseline always runs first)

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPTS/.." && pwd)"          # the repository folder
SELF="$SCRIPTS/$(basename "${BASH_SOURCE[0]}")"
PROJECT="$(cd "$ROOT/.." && pwd -P)"
PY="${PY:-$HOME/anaconda3/envs/SIRE/bin/python}"; [ -x "$PY" ] || PY="$(command -v python)"
OUT="${OUT:-$PROJECT/RESULTS/hyperparam_ablation}"
GT="$PROJECT/DATA/Ground_truths_EGJ"
SCANS="$PROJECT/DATA/ALL_scans_oriented"
JOBS="${JOBS:-3}"; NGPU="${NGPU:-3}"; GPU_DEVICES="${GPU_DEVICES:-}"; ONLY_SETTINGS="${ONLY_SETTINGS:-}"
DRY_RUN="${DRY_RUN:-0}"; FOREGROUND="${FOREGROUND:-0}"; SESSION="${SESSION:-stent_hyperparams}"
RINGFIT_TMP="${RINGFIT_TMP:-$HOME/tmp}"; export TMPDIR="$RINGFIT_TMP" TMP="$RINGFIT_TMP" TEMP="$RINGFIT_TMP"
mkdir -p "$TMPDIR" || exit 1

# folder name : weight in step 07 : factor
SETTINGS="00_baseline:none:1
01_metal_x0.5:w_metal:0.5
02_metal_x2:w_metal:2
03_lumen_x0.5:w_lumen:0.5
04_lumen_x2:w_lumen:2
05_strut_x0.5:w_iso:0.5
06_strut_x2:w_iso:2
07_bend_x0.5:w_bend:0.5
08_bend_x2:w_bend:2
09_smooth_x0.5:w_smooth:0.5
10_smooth_x2:w_smooth:2
11_cover_x0.5:w_reverse:0.5
12_cover_x2:w_reverse:2
13_anchor_x0.5:w_anchor:0.5
14_anchor_x2:w_anchor:2"

# the ten tuning scans (fixed seed); written to $1
select_scans() {
  "$PY" -B - "$SCANS/device_mapping.json" "$GT" "$1" <<'PYEOF'
import json, random, sys
from pathlib import Path
mapping, gt, out = sys.argv[1:]
patient = lambda s: "_".join(s.split("_")[:2])
annotated = {patient(p.name) for p in Path(gt).iterdir() if p.is_dir()}
m = json.load(open(mapping))["images"]
rng, chosen, seen = random.Random(42), [], set()
for family, n in (("endurant", 4), ("gore_excluder", 3), ("gore_excluder_conformable", 3)):
    pool = sorted(s for s, e in m.items() if e.get("family") == family and e.get("template") and patient(s) not in annotated
                  and e.get("scan_paths") and Path(e["scan_paths"][0]).exists())
    rng.shuffle(pool)
    take = []
    for s in pool:
        if len(take) < n and patient(s) not in seen:
            take.append(s); seen.add(patient(s))
    assert len(take) == n, f"only {len(take)} usable scans of {family}"
    chosen += take
Path(out).write_text("\n".join(sorted(chosen)) + "\n")
PYEOF
}

evaluate() {
  mkdir -p "$OUT" || return 1
  [ -s "$OUT/tuning_scans.txt" ] || select_scans "$OUT/tuning_scans.txt" || return 1
  SETTINGS="$SETTINGS" "$PY" -B - "$OUT" <<'PYEOF'
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

out = Path(sys.argv[1])
settings = [l.split(":") for l in os.environ["SETTINGS"].split()]
cases = (out / "tuning_scans.txt").read_text().split()
BASEVAL = dict(w_metal=2.0, w_lumen=1.0, w_iso=500.0, w_bend=20.0, w_smooth=2.0, w_reverse=0.3, w_anchor=0.01)
TERM = dict(w_metal="metal", w_lumen="lumen", w_iso="strut", w_bend="bend", w_smooth="smooth", w_reverse="cover", w_anchor="anchor")
TOLS, KEYS = ("1.5mm", "2mm"), ("precision", "recall", "f1")

def find(o, tol):
    if isinstance(o, dict):
        if tol in o and "f1" in o[tol]:
            return o[tol]
        for v in o.values():
            x = find(v, tol)
            if x:
                return x

def complete(d, case):
    return bool(list((d / case).glob("local/*/template_local.obj"))) and (d / case / "family_selection.json").exists() \
        and (d / case / "quality/local/quality.json").exists()

per_scan, summary = [], []
for name, weight, factor in settings:
    d = out / name
    done = [c for c in cases if complete(d, c)]
    row = dict(setting=name, weight=weight, factor=float(factor), value="" if weight == "none" else BASEVAL[weight] * float(factor),
               scans_finished=len(done), scans=len(cases))
    if len(done) == len(cases):
        try:
            rows = []
            for c in cases:
                if weight != "none":      # the changed weight really reached step 07
                    for f in (d / c / "final").glob("*/registration_report.json"):
                        used = json.loads(f.read_text())["settings"][weight]
                        assert np.isclose(used, BASEVAL[weight] * float(factor)), f"{c}: {weight}={used}"
                q = json.loads((d / c / "quality/local/quality.json").read_text())
                r = dict(setting=name, case=c)
                for tol in TOLS:
                    s = find(q, tol)
                    for k in KEYS:
                        r[f"{k}@{tol}"] = 100 * s[k]
                rows.append(r)
            per_scan += rows
            t = pd.DataFrame(rows).drop(columns=["setting", "case"])
            for k in t:
                row[k + "_mean"], row[k + "_std"] = round(t[k].mean(), 2), round(t[k].std(), 2)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
    summary.append(row)

pd.DataFrame(summary).to_csv(out / "ablation_summary.csv", index=False)
if per_scan:
    pd.DataFrame(per_scan).to_csv(out / "ablation_per_scan.csv", index=False)
ready = all("f1@1.5mm_mean" in r for r in summary)
best = {tol: max(r[f"f1@{tol}_mean"] for r in summary) for tol in TOLS} if ready else {}

def pad(v):
    t = f"{v:.2f}"
    return "\\phantom{0}" * max(5 - len(t), 0) + t

def cell(row, k, tol):
    key = f"{k}@{tol}"
    if key + "_mean" not in row:
        return "--$\\pm$--"
    v = f"{pad(row[key + '_mean'])}$\\pm${pad(row[key + '_std'])}"
    return "\\textbf{" + v + "}" if ready and k == "f1" and row[key + "_mean"] == best[tol] else v

lines = [r"\begin{tabular}{ll|ccc|ccc}\toprule",
         r"\multirow{2}{*}{Changed term} & \multirow{2}{*}{Weight} & \multicolumn{3}{c|}{Tolerance @ 1.5\,mm} & \multicolumn{3}{c}{Tolerance @ 2\,mm} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r" & & Precision [\%] & Recall [\%] & F1 [\%] & Precision [\%] & Recall [\%] & F1 [\%] \\ \midrule"]
for row in summary:
    w = row["weight"]
    if w == "none":
        lab, val = "None", "as in Eq.~\\eqref{eq:reg}"
    else:
        lab = "$\\mathcal L_{\\mathrm{" + TERM[w] + "}}$"
        val = f"{row['value']:g}" + ("$q$" if w == "w_iso" else "")
    lines.append(f"{lab} & {val} & " + " & ".join(cell(row, k, tol) for tol in TOLS for k in KEYS) + r" \\")
    if w == "none" or (row["factor"] > 1 and w != "w_anchor"):
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "table_ablation.tex").write_text("\n".join(lines) + "\n")

for r in summary:
    v = f"{r['f1@1.5mm_mean']:.2f}" if "f1@1.5mm_mean" in r else "-"
    print(f"{r['setting']:18s} {r['scans_finished']:2d}/{r['scans']} scans   mean F1 @1.5mm {v}   {r.get('error', '')}")
if ready:
    top = max(summary, key=lambda r: r["f1@1.5mm_mean"])
    base = summary[0]["f1@1.5mm_mean"]
    if base >= top["f1@1.5mm_mean"]:
        print(f"RESULT: the weights of the paper have the highest mean F1 at 1.5 mm ({base:.2f}). The sentence in the paper holds.")
    else:
        print(f"RESULT: the weights of the paper do NOT win: {top['setting']} has {top['f1@1.5mm_mean']:.2f}, paper weights {base:.2f}. CHANGE THE SENTENCE IN THE PAPER.")
else:
    print("RESULT: not all settings are finished yet")
print(f"written: {out}/ablation_summary.csv, ablation_per_scan.csv (if any), table_ablation.tex")
PYEOF
}

if [ "${1:-}" = eval ]; then evaluate; exit; fi
[ -z "${1:-}" ] || { echo "usage: scripts/run_and_evaluate_hyperparams.sh [eval]"; exit 1; }
[ -d "$GT" ] || { echo "missing $GT"; exit 1; }
[ -f "$SCANS/orientation_report.tsv" ] || { echo "missing oriented scans in $SCANS: run 00_nnunet_segment.py / 01_orient_scans.py first (see run_pipeline.sh)"; exit 1; }
[ -f "$SCANS/device_mapping.json" ] || { echo "missing $SCANS/device_mapping.json: run 02_make_device_mapping.py (see run_pipeline.sh)"; exit 1; }
grep -q RINGFIT_REG_SCALE "$ROOT/src/07_register_template_to_image.py" || { echo "step 07 does not read RINGFIT_REG_SCALE"; exit 1; }
case "$OUT/" in "$PROJECT"/|"$PROJECT"/RESULTS/) echo "OUT must be its own folder"; exit 1 ;; esac

# ---------------------------------------------------------------- start in tmux
if [ "$FOREGROUND" != 1 ] && [ "$DRY_RUN" != 1 ]; then
  command -v tmux >/dev/null || { echo "tmux not found"; exit 1; }
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already exists: tmux attach -t $SESSION"; exit 1; }
  mkdir -p "$OUT" || exit 1
  { for v in PY OUT JOBS NGPU GPU_DEVICES ONLY_SETTINGS SESSION; do printf 'export %s=%q\n' "$v" "${!v}"; done; } > "$OUT/env.sh"
  tmux new-session -d -s "$SESSION" -c "$ROOT" "source '$OUT/env.sh'; FOREGROUND=1 bash '$SELF' 2>&1 | tee -a '$OUT/run.log'; read -r -p 'finished, press enter to close '"
  echo "started in tmux session '$SESSION'   output: $OUT"
  echo "  watch: tmux attach -t $SESSION   (leave: Ctrl-b then d)    log: $OUT/run.log"
  exit 0
fi

# ---------------------------------------------------------------- copy steps 04-06 of a scan from 00_baseline into a setting folder (if missing, run_pipeline.sh computes them)
seed() {
  local dest="$1" case="$2" src="$OUT_RUN/00_baseline/$2" part
  [ -n "$(ls "$src"/.step_markers/v3_06_* 2>/dev/null)" ] || return 0
  mkdir -p "$dest/$case/.step_markers" || return 1
  for part in centerlines centerlines_stent stent_mask init; do
    if [ ! -e "$dest/$case/.seeded_$part" ]; then
      rm -rf "$dest/$case/$part"; cp -a "$src/$part" "$dest/$case/$part" && touch "$dest/$case/.seeded_$part" || return 1
    fi
  done
  cp -a "$src"/.step_markers/v3_0[456]_* "$dest/$case/.step_markers/"
}

if [ "$DRY_RUN" = 1 ]; then LIST="$(mktemp "$TMPDIR/tuning_scans.XXXXXX")"; else mkdir -p "$OUT" || exit 1; LIST="$OUT/tuning_scans.txt"; fi
[ "$DRY_RUN" != 1 ] && [ -s "$LIST" ] || select_scans "$LIST" || exit 1
mapfile -t CASES < "$LIST"
[ "${#CASES[@]}" = 10 ] || { echo "expected 10 tuning scans in $LIST"; exit 1; }
CASE_LIST="$(IFS=,; echo "${CASES[*]}")"
echo "tuning scans: $CASE_LIST"
[ "$DRY_RUN" = 1 ] && rm -f "$LIST"
echo "start $(date) | ${#CASES[@]} tuning scans | jobs $JOBS on $NGPU GPUs | out $OUT"
if [ "$DRY_RUN" = 1 ]; then OUT_RUN="$(mktemp -d "$TMPDIR/hyperparam_dryrun.XXXXXX")"; else OUT_RUN="$OUT"; fi

failed=()
for entry in $SETTINGS; do
  IFS=: read -r name weight factor <<< "$entry"
  if [ "$name" != 00_baseline ] && [ -n "$ONLY_SETTINGS" ] && [[ ",$ONLY_SETTINGS," != *",$name,"* ]]; then continue; fi
  echo; echo "################ $(date +%d.%m\ %H:%M)  setting $name"
  if [ "$name" != 00_baseline ]; then for c in "${CASES[@]}"; do seed "$OUT_RUN/$name" "$c" || exit 1; done; fi
  scale=""; [ "$weight" != none ] && scale="$weight=$factor"
  env -u LOGDIR -u SESSION -u MAP -u SCAN_ROOT -u MASK_NAME -u LIMIT -u FORCE RINGFIT_REG_SCALE="$scale" OUT_ROOT="$OUT_RUN/$name" ONLY="$CASE_LIST" FOREGROUND=1 DRY_RUN="$DRY_RUN" \
      JOBS="$JOBS" NGPU="$NGPU" GPU_DEVICES="$GPU_DEVICES" FINE_QC=0 OVERLAY=0 NO_GIF=1 PY="$PY" \
      bash "$ROOT/run_pipeline.sh" 000 || failed+=("$name")
  [ "$DRY_RUN" = 1 ] || evaluate
done

[ "$DRY_RUN" = 1 ] && { rm -rf "$OUT_RUN"; echo "dry run finished"; exit 0; }
echo; echo "################ final evaluation"
evaluate
echo "end $(date)"
[ "${#failed[@]}" = 0 ] || echo "settings with failed scans (see their batch_logs): ${failed[*]}  -> call the script again to retry"
