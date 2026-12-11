"""
Merged main-result table, ablation table plus runtime and follow-up numbers of the manuscript.

generate_results.py runs this script at its end. The scores are taken from its tables (table_stages.tex, table_gt_recall.tex). The runtime comes from the
status.tsv logs of the first run, which ran on one known workstation. The follow-up statistics come from batch_quality_all.csv of the second run.

  python paper/restructured_tables.py [--generated DIR]
"""
import argparse
import collections
import csv
import datetime
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--generated", type=Path, default=ROOT / "RESULTS/paper_results/generated")
ap.add_argument("--dev", type=Path, default=ROOT / "RESULTS/stents_automatic_ALL_baseline_oriented_m000")
ap.add_argument("--clinical", type=Path, default=ROOT / "RESULTS/vasculaid_nl_baseline_per_scan_m000")
ap.add_argument("--batch", default="20261124_153305", help="batch log folder of --dev that processed every scan in one pass")
a = ap.parse_args()
G = a.generated
STAGES = ("Initial placement", "Graph registration", "Final mesh")


def blocks(name):
    """{(tolerance, row label): cells} of a generated table, bold removed."""
    out, tol = {}, None
    for line in (G / name).read_text().splitlines():
        m = re.search(r"Tolerance @ ([\d.]+)\\,mm\}\} \\\\", line)
        if m:
            tol = m.group(1)
            continue
        if tol and "&" in line:
            cells = [re.sub(r"\\textbf\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", c.strip()) for c in line.rstrip(" \\").split("&")]
            out[tol, cells[0]] = cells[1:]
    return out


def write(name, cols, lines):
    (G / name).write_text("\n".join([f"\\begin{{tabular}}{{{cols}}}\\toprule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n")


def row(*cells):
    return " & ".join(cells) + r" \\"


proxy, manual = blocks("table_stages.tex"), blocks("table_gt_recall.tex")
TOL = ("1.5", "2")

# ------------------------------------------------------------------ runtime
sec = collections.defaultdict(dict)
log = a.dev / "batch_logs" / a.batch
for r in csv.reader(open(log / "status.tsv"), delimiter="\t"):
    if len(r) >= 4 and r[2] == "ok" and r[0] != "_templates":
        sec[r[0]][r[1]] = int(r[3])
GROUPS = dict(Pre=("04", "05"), Init=("06",), Reg=("07",), Fine=("08", "09"), Sel=("10",))      # 11 and 12 only draw and score
full = [t for t in sec.values() if all(s in t for g in GROUPS.values() for s in g)]
minutes = {k: np.array([sum(t[s] for s in g) for t in full]) / 60 for k, g in GROUPS.items()}
total = sum(minutes.values())
text = (log / "batch.log").read_text().splitlines()
stamp = [datetime.datetime.strptime(re.search(r"\d\d:\d\d:\d\d", l).group(), "%H:%M:%S")
         for l in (next(l for l in text if l.startswith("start ")), next(l for l in text if l.startswith("end ")))]
numbers = {"TimeScans": f"{len(full)}", "TimeMean": f"{total.mean():.1f}", "TimeMedian": f"{np.median(total):.1f}",
           "TimeThroughput": f"{(stamp[1] - stamp[0]).seconds / 60 / len(full):.1f}",
           **{"Time" + k: f"{v.mean():.1f}" for k, v in minutes.items()}}
cumulative = [minutes["Pre"] + minutes["Init"]]
cumulative.append(cumulative[0] + minutes["Reg"])
cumulative.append(cumulative[1] + minutes["Fine"] + minutes["Sel"])

# ------------------------------------------------------------------ follow-up series
q = pd.read_csv(a.clinical / "batch_quality_all.csv").sort_values("time").drop_duplicates(["case", "stage"], keep="last")
f = q[q.stage == "local"].copy()
f["patient"] = f.case.str.split("_").str[:2].str.join("_")
size = f.groupby("patient").size()
f = f[f.patient.isin(size[size >= 2].index)]
size = size[size >= 2]
f1 = 100 * f["f1@1.5mm"]
low = f[f1 < 30].groupby("patient").size()
numbers.update({"FupMinPerPat": f"{size.min()}", "FupMedPerPat": f"{size.median():.0f}", "FupMaxPerPat": f"{size.max()}",
                "FupMedian": f"{f1.median():.2f}", "FupQlo": f"{f1.quantile(.25):.2f}", "FupQhi": f"{f1.quantile(.75):.2f}",
                "FupLow": f"{int(low.sum())}", "FupLowTop": f"{int(low.max())}", "FupLowTopScans": f"{int(size[low.idxmax()])}"})
# scans whose limb extension starts within 30 mm of the graft divider, and the Endurant share of the low scores
early = f.cutoff.map(lambda c: any(int(v) <= 30 for v in re.findall(r"from arc (\d+) mm", str(c))))
numbers.update({"FupEarlyN": f"{int(early.sum())}", "FupEarlyF": f"{f1[early].mean():.2f}", "FupNotEarlyF": f"{f1[~early].mean():.2f}",
                "FupLowEnd": f"{int(f[(f1 < 30) & f.template.str.startswith('endurant')].shape[0])}",
                "FupEndF": f"{f1[f.template.str.startswith('endurant')].mean():.2f}"})
numbers.update({"AblInitObsOne": manual["1.5", "Initial placement"][0].split("$")[0], "AblRegObsOne": manual["1.5", "Graph registration"][0].split("$")[0]})
for line in (G / "table_devices.tex").read_text().splitlines():
    for key, name in (("AllEndPat", "Medtronic Endurant"), ("AllExcPat", "Gore Excluder"), ("AllConPat", "Gore Excluder Conformable")):
        if line.startswith(name + " &"):
            numbers[key] = line.split("&")[1].strip()
(G / "restructured_numbers.tex").write_text("% generated by CODE/paper/restructured_tables.py -- do not edit by hand\n" +
                                           "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))

# ------------------------------------------------------------------ main result (merged table): final meshes, manual points, single scans and follow-up series
n_ann = pd.read_csv(G / "gt_per_scan.csv").case.nunique()
at = lambda table, label, i: [table[t, label][i] for t in TOL]
fup = lambda i: at(proxy, "Final mesh, follow-up series", i)
CK = r"$\checkmark$"
write("merged_table.tex", "lcclcc", [
    r"\multirow{2}{*}{Scans} & \multirow{2}{*}{Manual} & \multirow{2}{*}{Proxy} & \multirow{2}{*}{Metric} & \multicolumn{2}{c}{Tolerance} \\ \cmidrule(l){5-6}",
    row("", "", "", "", r"1.5\,mm", r"2\,mm") + r" \midrule",
    rf"\multirow{{3}}{{*}}{{Single, $N={n_ann}$}}",
    row("", CK, "", r"Recall, observer 1 [\%]", *at(manual, "Final mesh", 0)),
    row("", CK, "", r"Recall, observer 2 [\%]", *at(manual, "Final mesh", 1)),
    row("", CK, "", r"Recall of the strut mask $\mathcal P$ [\%]", *at(manual, "Final mesh", 3)),
    r"\midrule",
    r"\multirow{6}{*}{Single, $N=\FirstN{}$}",
    row("", "", CK, r"Precision [\%]", *at(proxy, "Final mesh", 0)),
    row("", "", CK, r"Recall [\%]", *at(proxy, "Final mesh", 1)),
    row("", "", CK, r"F1 [\%]", *at(proxy, "Final mesh", 2)),
    r"\cmidrule(l){4-6}",
    row("", "", CK, r"F1, Medtronic Endurant [\%]", *at(proxy, "Final mesh", 3)),
    row("", "", CK, r"F1, Gore Excluder [\%]", *at(proxy, "Final mesh", 4)),
    row("", "", CK, r"F1, Gore Excluder Conformable [\%]", *at(proxy, "Final mesh", 5)),
    r"\midrule",
    r"\multirow{6}{*}{Longitudinal, $N=\FupScans{}$}",
    row("", "", CK, r"Precision [\%]", *fup(0)),
    row("", "", CK, r"Recall [\%]", *fup(1)),
    row("", "", CK, r"F1 [\%]", *fup(2)),
    r"\cmidrule(l){4-6}",
    row("", "", CK, r"F1, Medtronic Endurant [\%]", *fup(3)),
    row("", "", CK, r"F1, Gore Excluder [\%]", *fup(4)),
    row("", "", CK, r"F1, Gore Excluder Conformable [\%]", *fup(5)),
])

# ------------------------------------------------------------------ ablation: the three stages, one table per tolerance (1.5 mm in the text, 2 mm in the appendix)
for t, name in zip(TOL, ("table_stage_ablation.tex", "table_stage_ablation_2mm.tex")):
    timed = t == TOL[0]
    lines = [r"\multirow{2}{*}{Stage} & \multicolumn{2}{c}{Manual recall [\%]} & \multicolumn{3}{c}{Strut mask $\mathcal P$ [\%]}" + (r" & \multirow{2}{*}{Time [min]}" if timed else "") + r" \\ \cmidrule(lr){2-3}\cmidrule(lr){4-6}",
             row("", "Observer 1", "Observer 2", "Precision", "Recall", "F1", *([""] if timed else [])) + r" \midrule"]
    for i, s in enumerate(STAGES):
        cells = manual[t, s][:2] + proxy[t, s][:3]
        if s == "Final mesh":
            cells = [rf"\textbf{{{c}}}" for c in cells]
        lines.append(row(s, *cells, *([f"{cumulative[i].mean():.1f}"] if timed else [])))
    write(name, "lcc|ccc|c" if timed else "lcc|ccc", lines)

print(numbers)
