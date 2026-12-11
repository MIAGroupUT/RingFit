"""Compute the manuscript results from two registration runs and the crown landmark evaluation.

Run from the repository root:
  python CODE/paper/generate_results.py
  python CODE/paper/generate_results.py --results-gt DIR --results-followup DIR --gt-eval DIR --out DIR [--figures]

--results-gt        run that holds the manually annotated scans (one scan per patient)
--results-followup  run with the follow-up series and further single time points
--gt-eval           output of crown_gt_eval/evaluate.py (default: RESULTS/crown_gt_eval/<name of the --results-gt run>)

Uses the input runs, device mappings, templates and observer evaluation.
Writes LaTeX and CSVs into OUT/generated/ and, with --figures, PDFs into OUT/figures/.
numbers.tex holds one LaTeX macro per number used in the paper.
At the end, one run also writes the remaining LaTeX files of the manuscript: the loss-weight table and its macros (from the finished runs in
RESULTS/hyperparam_ablation, if present) and, through restructured_tables.py, the main, ablation and follow-up tables and their macros.
"""
import argparse, collections, csv, glob, importlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

import numpy as np, pandas as pd, SimpleITK as sitk, trimesh
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project_paths import CODE_ROOT, DATA_ROOT, RESULTS_ROOT, TEMPLATE_DIR, ORIENTED_SCAN_ROOT, GT_EVAL_ROOT
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results-gt", dest="dev", metavar="DIR", type=Path, default=RESULTS_ROOT / "stents_automatic_ALL_baseline_oriented_m000")
ap.add_argument("--results-followup", dest="clinical", metavar="DIR", type=Path, default=RESULTS_ROOT / "vasculaid_nl_baseline_per_scan_m000")
ap.add_argument("--gt-eval", type=Path, default=None)
ap.add_argument("--map-gt", type=Path, default=None, help="device_mapping.json of the --results-gt scans")
ap.add_argument("--map-followup", type=Path, default=DATA_ROOT / "VasculaidVASCr_AAA_NL_/device_mapping.json")
ap.add_argument("--out", type=Path, default=RESULTS_ROOT / "paper_results")
ap.add_argument("--figures", action="store_true", help="also draw the data figures")
ap.add_argument("--devices-only", action="store_true", help="stop after table_devices.tex (quick check of that table)")
a = ap.parse_args()
a.gt_eval = a.gt_eval or GT_EVAL_ROOT / a.dev.resolve().name
sys.path.insert(0, str(CODE_ROOT / "crown_gt_eval"))
quality = importlib.import_module("12_registration_quality")
guard = importlib.import_module("utils.wire_guard")
from utils.device_anatomy import proximal_only_asset
import gt as gtlib

OUT, FIG = a.out / "generated", a.out / "figures"
OUT.mkdir(parents=True, exist_ok=True)
if a.figures: FIG.mkdir(parents=True, exist_ok=True)
M = {}
def put(k, v):
    assert re.fullmatch(r"[A-Za-z]+", k) and k not in M, k
    M[k] = v
f3 = lambda v: f"{100 * v:.2f}"      # F1, precision, recall: always percent with two decimals
f2 = lambda v: f"{v:.2f}"
pc = lambda v: f"{100 * v:.2f}"
def tabular(name, cols, head, rows):
    (OUT / name).write_text("\n".join([f"\\begin{{tabular}}{{{cols}}}\\toprule", head + r" \\ \midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n")
def js(p): return json.loads(Path(p).read_text())
def verts(p): return np.asarray(trimesh.load(str(p), force="mesh", process=False).vertices)
def one(p, pat): return sorted(p.glob(pat))[0]
rng = np.random.default_rng(0)
def boot_ci(x, n=10000): return np.percentile([rng.choice(x, len(x)).mean() for _ in range(n)], [2.5, 97.5])

def load_quality(run):
    q = pd.read_csv(run / "batch_quality_all.csv").sort_values("time").drop_duplicates(["case", "stage"], keep="last")
    done = sorted(q[q.stage == "local"].case)
    return q[q.case.isin(done)], done

dev_q, dev = load_quality(a.dev)
cli_q, cli = load_quality(a.clinical)
dev_map = js(a.map_gt or ORIENTED_SCAN_ROOT / "device_mapping.json")["images"]
FAM = {"endurant": "Endurant", "gore_excluder": "Excluder", "gore_excluder_conformable": "Conformable"}

# --------------------------------------------------------------- acquisition and pipeline audit, both cohorts
def audit(run, cases, tag):
    where = run if isinstance(run, dict) else {c: run for c in cases}
    xy, z, off, sec = [], [], [], collections.Counter()
    sel = collections.Counter(); cnt = collections.Counter(); stretch, flip = [], []
    for c in cases:
        run = where[c]
        r = sitk.ImageFileReader(); r.SetFileName(str(run / c / "centerlines/image_oriented.nii.gz")); r.ReadImageInformation()
        xy.append(r.GetSpacing()[0]); z.append(r.GetSpacing()[2])
        rep = js(run / c / "centerlines_stent/centerline_refine_report.json")
        if rep["stent_bif"]["moved"]:
            off.append(rep["stent_bif"]["stent_bif_arc_mm"]); cnt["moved"] += 1
        else:
            off.append(0)
        cnt["repair"] += rep.get("limb_repair", {}).get("repaired_mm", 0) > 0
        cnt["outlet"] += bool(rep.get("pelvic_outlets", {}).get("applied"))
        ph = one(run / c, "phase/*/phase_report.json")
        cnt["phase"] += any(b.get("applied") for b in js(ph)["branches"].values())
        sel[js(one(run / c, "local/*/selection_report.json"))["selected"]] += 1
        fs = js(run / c / "family_selection.json")
        cnt["challenge"] += bool(fs.get("triggered")); cnt["switched"] += fs["selected_geometry"] != fs["starting_template"]
        lr = js(one(run / c, "local/*/local_report.json"))
        stretch.append(lr["edge_extremes_after"]["frac_gt_1p2"]); flip.append(lr["flipped_triangle_fraction"])
    put(tag + "XYmed", f2(np.median(xy))); put(tag + "XYmin", f2(min(xy))); put(tag + "XYmax", f2(max(xy)))
    put(tag + "Zmed", f2(np.median(z))); put(tag + "Zmin", f2(min(z))); put(tag + "Zmax", f2(max(z)))
    lo, med, hi = np.percentile(off, [25, 50, 75])
    put(tag + "DivMed", f"{med:.0f}"); put(tag + "DivLo", f"{lo:.0f}"); put(tag + "DivHi", f"{hi:.0f}")
    for k, n in (("moved", "DivMoved"), ("repair", "Repair"), ("outlet", "Outlet"), ("phase", "PhaseMoved"), ("challenge", "Challenge"), ("switched", "Switched")):
        put(tag + n, int(cnt[k]))
    put(tag + "StretchMax", f"{100 * max(stretch):.2f}"); put(tag + "FlipMax", f"{100 * max(flip):.1f}")
    # runtime: scans for which all of steps 04-12 ran in one logged pass
    tt = collections.defaultdict(dict)
    for f in [f for r_ in sorted(set(where.values())) for f in glob.glob(str(r_ / "batch_logs/**/status.tsv"), recursive=True)]:
        for row in csv.reader(open(f), delimiter="\t"):
            if len(row) >= 4 and row[2] == "ok" and row[0] != "_templates":
                tt[row[0]][row[1]] = int(row[3])
    steps = [f"{i:02d}" for i in range(4, 13)]
    full = [t for c, t in tt.items() if c in cases and all(s in t for s in steps)]
    tot = [sum(t[s] for s in steps) / 60 for t in full]
    lo, med, hi = np.percentile(tot, [25, 50, 75])
    put(tag + "TimeMed", f"{med:.0f}"); put(tag + "TimeLo", f"{lo:.0f}"); put(tag + "TimeHi", f"{hi:.0f}"); put(tag + "TimeN", len(tot))
    put(tag + "SelTimeMed", f"{np.median([t['10'] for t in full]) / 60:.1f}")
    return sel

dev_sel = audit(a.dev, dev, "Dev")
cli_sel = audit(a.clinical, cli, "Cli")

# --------------------------------------------------------------- candidate table
NAMES = [("start", "Starting fit kept"), ("ring_profile", "Smooth shift and roll profile"), ("trunk_radius", "Trunk radius correction"),
         ("close_phase", "Phase proposal below threshold"), ("zero_phase", "Fit without phase shift"), ("alternate", "Other limb assignment"),
         ("lumen_y", "Fit from the lumen bifurcation"), ("device_divider", "Fit anchored at the graft bifurcation"),
         ("distinct_limbs", "Separation of coincident limbs"), ("alternative_family", "Competing family accepted")]
unknown = (set(dev_sel) | set(cli_sel)) - {k for k, _ in NAMES}
assert not unknown, unknown
tabular("table_candidates.tex", "lr", "Kept candidate & Scans", [f"{n} & {dev_sel[k]} \\\\" for k, n in NAMES])
put("DevSelStart", dev_sel["start"]); put("CliSelStart", cli_sel["start"])

# --------------------------------------------------------------- development cohort
assert sorted(dev_map) == dev, "cohort A = every scan of its device mapping"
put("DevN", len(dev))
famc = collections.Counter(dev_map[c]["family"] for c in dev)
put("DevEnd", famc["endurant"]); put("DevExc", famc["gore_excluder"]); put("DevCon", famc["gore_excluder_conformable"])
put("DevExactSize", sum(dev_map[c].get("mm") is not None and dev_map[c].get("template_mm") == dev_map[c].get("mm") for c in dev))
put("DevNoSize", sum(dev_map[c].get("mm") is None for c in dev))
st = {s: dev_q[dev_q.stage == s].set_index("case") for s in ("init", "registered", "local")}

# starting fit (end of step 09) against the final mesh (after step 10), on identical reference voxels
cache = OUT / "paired_start_final.csv"      # slow step; delete the file (or change --dev) to recompute
if cache.exists() and sorted(pd.read_csv(cache).case) == dev and all(
        cache.stat().st_mtime > one(a.dev / c, "local/*/template_local.obj").stat().st_mtime for c in dev):
    pairs = pd.read_csv(cache)
else:
    pairs = []
    for c in dev:
        d = a.dev / c
        p0, p1 = one(d, "start_local/*/template_local.obj"), one(d, "local/*/template_local.obj")
        objs = [TEMPLATE_DIR / (p.parent.name + ".obj") for p in (p0, p1)]
        meshes = {"start": verts(p0), "final": verts(p1)}
        prox = any(proximal_only_asset(o) for o in objs)
        if prox:
            meshes = {k: guard.proximal_vertices(d, o, meshes[k], verts) for k, o in zip(meshes, objs)}
        s, nvox = guard.common_scores(d, meshes, proximal_only=prox)
        pairs.append(dict(case=c, start=s["start"], final=s["final"], proximal_only=prox, voxels=nvox))
    pairs = pd.DataFrame(pairs); pairs["d"] = pairs.final - pairs.start
    pairs.to_csv(OUT / "paired_start_final.csv", index=False)
lo, hi = boot_ci(pairs.d.values)
put("PairStart", f3(pairs.start.mean())); put("PairFinal", f3(pairs.final.mean())); put("PairDelta", f"{pairs.d.mean():+.3f}")
put("PairLo", f"{lo:+.3f}"); put("PairHi", f"{hi:+.3f}")
put("PairBetter", int((pairs.d > .01).sum())); put("PairSame", int((pairs.d.abs() <= .01).sum())); put("PairWorse", int((pairs.d < -.01).sum()))

cols = ["precision@1.5mm", "recall@1.5mm", "f1@1.5mm"]
rows = []
for s, lab in (("init", "Initial placement"), ("registered", "Graph registration"), ("local", "Final mesh (phase, local fit, selection)")):
    v = st[s][cols].mean()
    cells = [f3(v[c]) for c in cols] + [f3(st[s].loc[[c for c in dev if dev_map[c]["family"] == k], cols[2]].mean()) for k in FAM]
    rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
tabular("table_stages.tex", "lrrr|rrr", "Stage & Precision & Recall & F1 & " + " & ".join(FAM.values()), rows)
for s, n in (("init", "Init"), ("registered", "Reg"), ("local", "Final")):
    put("Dev" + n + "F", f3(st[s][cols[2]].mean()))
x = st["local"][cols[2]].loc[dev].values
lo, hi = boot_ci(x)
put("DevFinalP", f3(st["local"][cols[0]].mean())); put("DevFinalR", f3(st["local"][cols[1]].mean()))
put("DevFinalMed", f3(np.median(x))); put("DevFinalQlo", f3(np.percentile(x, 25))); put("DevFinalQhi", f3(np.percentile(x, 75)))
put("DevCIlo", f3(lo)); put("DevCIhi", f3(hi)); put("DevGood", int((x >= .75).sum())); put("DevLow", int((x < .55).sum()))
put("DevImproveReg", int((st["registered"][cols[2]].loc[dev] > st["init"][cols[2]].loc[dev]).sum()))
put("DevImproveFinal", int((st["local"][cols[2]].loc[dev] > st["registered"][cols[2]].loc[dev]).sum()))

# --------------------------------------------------------------- crown ground truth
pts = pd.read_csv(a.gt_eval / "points.csv")
pts = pts[pts.observer.isin(["observer1", "observer2"])].copy()
pts["obs"] = pts.observer.map({"observer1": 1, "observer2": 2})
gt_cases = sorted(pts.case.unique())
assert set(gt_cases) <= set(dev)
# consistency: the evaluation must belong to the --dev run (same final meshes)
ev = pd.read_pickle(a.gt_eval / "gt_eval.pkl")
for c in gt_cases:
    m = trimesh.load(one(a.dev / c, "local/*/template_local.obj"), force="mesh", process=False)
    np.random.seed(0)
    tree = cKDTree(np.vstack([m.vertices, trimesh.sample.sample_surface(m, 200000)[0]]))
    d = tree.query(ev[c]["obs"]["observer1"]["P"])[0]
    assert np.median(np.abs(d - ev[c]["mesh"]["local"]["observer1"]["surf"])) < 0.05, f"{c}: gt_eval does not match the run"

# the same measures for the starting fit (before candidate selection), computed here
def crown_tips(V0):
    key = np.rint(V0 / 0.35).astype(int); _, u = np.unique(key, axis=0, return_index=True); S = V0[u]; t = cKDTree(S)
    sc = np.array([np.linalg.norm(S[n].mean(0) - S[i]) / 2.5 for i, n in enumerate(t.query_ball_point(S, 2.5))])
    keep, dead = [], np.zeros(len(S), bool)
    for i in np.argsort(-sc):
        if sc[i] < 0.28: break
        if dead[i]: continue
        keep.append(i); dead[t.query_ball_point(S[i], 3.0)] = True
    full = cKDTree(V0)
    return [full.query_ball_point(S[i], 0.8) for i in keep]

def measure(mesh_file, obs_points):
    m = trimesh.load(str(mesh_file), force="mesh", process=False); X = np.asarray(m.vertices)
    tips = crown_tips(verts(TEMPLATE_DIR / (mesh_file.parent.name + ".obj")))
    np.random.seed(0)
    tree = cKDTree(np.vstack([X, trimesh.sample.sample_surface(m, 200000)[0]]))
    A = np.array([X[i].mean(0) for i in tips]); shift = np.array([0, 0, 4.0])
    def match(Q):
        C = np.linalg.norm(obs_points[:, None] - Q[None], axis=2); r, k = linear_sum_assignment(np.minimum(C, 10.0))
        v = np.full(len(obs_points), 10.0); v[r] = np.minimum(C[r, k], 10.0); return v
    return dict(wire_mm=tree.query(obs_points)[0], wire_shifted_mm=0.5 * (tree.query(obs_points + shift)[0] + tree.query(obs_points - shift)[0]),
                apex_mm=match(A), apex_shifted_mm=0.5 * (match(A + shift) + match(A - shift)))

extra = []
for c in gt_cases:
    for who, o in (("observer1", 1), ("observer2", 2)):
        r = measure(one(a.dev / c, "start_local/*/template_local.obj"), ev[c]["obs"][who]["P"])
        extra.append(pd.DataFrame(dict(case=c, stage="start", obs=o, **r)))
pts = pd.concat([pts, *extra])

def summ(s):
    return dict(n=len(s), wmed=s.wire_mm.median(), w95=s.wire_mm.quantile(.95), w1=(s.wire_mm < 1).mean(), w2=(s.wire_mm < 2).mean(),
                amed=s.apex_mm.median(), a2=(s.apex_mm < 2).mean(), cw2=(s.wire_shifted_mm < 2).mean(), cwmed=s.wire_shifted_mm.median(),
                ca2=(s.apex_shifted_mm < 2).mean(), camed=s.apex_shifted_mm.median())
S = {(o, s): summ(pts[(pts.obs == o) & (pts.stage == s)]) for o in (1, 2) for s in ("init", "registered", "start", "local")}
rows = []
def gtrow(lab, key_obs1, key_obs2, shifted=False):
    cells = []
    for r in (S[key_obs1], S[key_obs2]):
        if shifted:
            cells += [f2(r["cwmed"]), pc(r["cw2"]), f2(r["camed"]), pc(r["ca2"])]
        else:
            cells += [f2(r["wmed"]), pc(r["w2"]), f2(r["amed"]), pc(r["a2"])]
    return f"{lab} & " + " & ".join(cells) + r" \\"
for s, lab in (("init", "Initial"), ("registered", "Registration"), ("start", "Local fit"), ("local", "Final")):
    rows.append(gtrow(lab, (1, s), (2, s)))
rows += [r"\midrule", gtrow(r"Shifted $\pm4\mm$", (1, "local"), (2, "local"), True)]
head = (r"& \multicolumn{4}{c}{Observer 1 ($n=" + str(S[1, "local"]["n"]) + r"$)} & \multicolumn{4}{c}{Observer 2 ($n=" + str(S[2, "local"]["n"]) +
        r"$)} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9} & \multicolumn{2}{c}{Wire} & \multicolumn{2}{c}{Crown tip} & \multicolumn{2}{c}{Wire} & \multicolumn{2}{c}{Crown tip} \\ "
        r"Mesh & med. & ${<}2$ & med. & ${<}2$ & med. & ${<}2$ & med. & ${<}2$")
tabular("table_gt_stages.tex", "lrrrr|rrrr", head, rows)
for o, on in ((1, "One"), (2, "Two")):
    r = S[o, "local"]
    put(f"Obs{on}N", r["n"]); put(f"Obs{on}Wmed", f2(r["wmed"])); put(f"Obs{on}Wp", f2(r["w95"])); put(f"Obs{on}Wone", pc(r["w1"])); put(f"Obs{on}Wtwo", pc(r["w2"]))
    put(f"Obs{on}Amed", f2(r["amed"])); put(f"Obs{on}Atwo", pc(r["a2"])); put(f"Obs{on}CtrlWtwo", pc(r["cw2"])); put(f"Obs{on}CtrlAtwo", pc(r["ca2"]))
    put(f"Obs{on}CtrlAmed", f2(r["camed"]))
    put(f"Obs{on}InitWmed", f2(S[o, "init"]["wmed"])); put(f"Obs{on}InitAmed", f2(S[o, "init"]["amed"]))
    put(f"Obs{on}StartWtwo", pc(S[o, "start"]["w2"])); put(f"Obs{on}StartAtwo", pc(S[o, "start"]["a2"])); put(f"Obs{on}StartAmed", f2(S[o, "start"]["amed"])); put(f"Obs{on}StartWmed", f2(S[o, "start"]["wmed"]))

# inter-observer distance, one-to-one matched points
io = []
for c in gt_cases:
    E, L = ev[c]["obs"]["observer2"]["P"], ev[c]["obs"]["observer1"]["P"]
    C = np.linalg.norm(E[:, None] - L[None], axis=2); i, j = linear_sum_assignment(C); io.append(C[i, j])
io = np.concatenate(io)
for t_, n_ in zip((1.0, 1.5, 2.0), ("A", "B", "C")): put("IORec" + n_, pc((io <= t_).mean()))
put("IOn", len(io)); put("IOmed", f2(np.median(io))); put("IOp", f2(np.percentile(io, 95))); put("IOtwo", pc((io < 2).mean()))
# does the automatic reference mask contain the hand-marked points?
md = np.concatenate([ev[c]["obs"]["observer1"]["maskd"] for c in gt_cases])
put("MaskGTmed", f2(np.median(md))); put("MaskGTone", pc((md < 1).mean())); put("MaskGTonefive", pc((md < 1.5).mean()))

# per scan and proxy analysis
per = []
for (c, s, o), g in pts[pts.stage.isin(["init", "registered", "local"])].groupby(["case", "stage", "obs"]):
    r = summ(g)
    per.append(dict(case=c, stage=s, obs=o, f1=st[s].loc[c, cols[2]], precision=st[s].loc[c, cols[0]], recall=st[s].loc[c, cols[1]],
                    wire_med=r["wmed"], wire_lt1=r["w1"], wire_lt2=r["w2"], apex_med=r["amed"], apex_lt2=r["a2"], n=r["n"]))
per = pd.DataFrame(per); per.to_csv(OUT / "gt_per_scan.csv", index=False)
fin = per[per.stage == "local"]
order = fin[fin.obs == 1].sort_values("f1", ascending=False).case.tolist()
label = {c: f"G{i + 1}" for i, c in enumerate(order)}
# per scan: proxy F1 (1.5 mm) next to the share of each observer's points matched within 1 / 1.5 / 2 mm (recall; the points are
# a subset of the crowns, so precision and therefore F1 are not defined for them)
TAUS = (1.0, 1.5, 2.0)
final = pts[pts.stage == "local"]
def hit(c, o, col): return [float((final[(final.case == c) & (final.obs == o)][col] <= t).mean()) for t in TAUS]
rows, proxy_ = [], np.array([st["local"].loc[c, cols[2]] for c in order])
rec = {}
for col, title in (("apex_mm", "Crown-tip match"), ("wire_mm", "Wire distance")):
    v = np.array([hit(c, 1, col) + hit(c, 2, col) for c in order]); rec[col] = v
    rows.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}} \\\\")
    for i, c in enumerate(order):
        rows.append(f"{label[c]} & {proxy_[i]:.2f} & " + " & ".join(pc(x) for x in v[i]) + r" \\")
    rows.append(f"Mean & {proxy_.mean():.2f} & " + " & ".join(pc(x) for x in v.mean(0)) + r" \\")
    rows.append(r"$r$ with proxy F1 & -- & " + " & ".join(f"{pearsonr(proxy_, v[:, j]).statistic:.2f}" for j in range(6)) + r" \\")
    rows.append(r"\midrule")
    for j, key_ in enumerate(("One", "Two")):
        for k, tn in enumerate(("A", "B", "C")):
            put(("Tip" if col == "apex_mm" else "Wire") + "Rec" + key_ + tn, pc(v.mean(0)[3 * j + k]))
            put(("Tip" if col == "apex_mm" else "Wire") + "Corr" + key_ + tn, f2(pearsonr(proxy_, v[:, 3 * j + k]).statistic))
head = (r"& Proxy F1 & \multicolumn{3}{c}{Observer 1 recall (\%)} & \multicolumn{3}{c}{Observer 2 recall (\%)} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8} "
        r"Scan & @1.5 & @1 & @1.5 & @2 & @1 & @1.5 & @2")
tabular("table_gt_recall.tex", "lc|rrr|rrr", head, rows[:-1])

METRICS = [("wire_lt1", r"Wire within 1\,mm (\%)"), ("wire_lt2", r"Wire within 2\,mm (\%)"), ("wire_med", "Median wire distance"),
           ("apex_lt2", r"Crown tip within 2\,mm (\%)"), ("apex_med", "Median crown-tip distance")]
rows, C = [], {}
for key, lab in METRICS:
    cells = []
    for o in (1, 2):
        s = fin[fin.obs == o]
        C[o, key] = (pearsonr(s.f1, s[key]).statistic, spearmanr(s.f1, s[key]).statistic)
        allst = per[per.obs == o]
        cells += [f"{C[o, key][0]:+.2f}", f"{C[o, key][1]:+.2f}", f"{pearsonr(allst.f1, allst[key]).statistic:+.2f}"]
    rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
head = (r"& \multicolumn{3}{c}{Observer 1} & \multicolumn{3}{c}{Observer 2} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} "
        r"Manual measure & $r$ & $\rho$ & $r_{30}$ & $r$ & $\rho$ & $r_{30}$")
tabular("table_proxy.tex", "lrrr|rrr", head, rows)
for o, on in ((1, "One"), (2, "Two")):
    s = fin[fin.obs == o].reset_index(drop=True)
    put(f"Corr{on}Wire", f2(C[o, "wire_lt2"][0])); put(f"Rho{on}Wire", f2(C[o, "wire_lt2"][1]))
    put(f"Corr{on}Tip", f2(C[o, "apex_lt2"][0])); put(f"Rho{on}Tip", f2(C[o, "apex_lt2"][1]))
    loo = [pearsonr(s.drop(i).f1, s.drop(i).wire_lt2).statistic for i in range(len(s))]
    put(f"Loo{on}Min", f2(min(loo))); put(f"Loo{on}Max", f2(max(loo)))
    loo = [pearsonr(s.drop(i).f1, s.drop(i).apex_lt2).statistic for i in range(len(s))]
    put(f"Loo{on}TipMin", f2(min(loo)))
    bs = []
    for _ in range(10000):
        i = rng.integers(0, len(s), len(s))
        if len(set(i)) > 2 and np.ptp(s.apex_lt2.values[i]) > 0:
            bs.append(pearsonr(s.f1.values[i], s.apex_lt2.values[i]).statistic)
    lo, hi = np.percentile(bs, [2.5, 97.5]); put(f"Boot{on}TipLo", f2(lo)); put(f"Boot{on}TipHi", f2(hi))
    agree = tot = 0
    for c, g in per[per.obs == o].groupby("case"):
        g = g.set_index("stage")
        for u, v in (("init", "registered"), ("registered", "local"), ("init", "local")):
            tot += 1; agree += np.sign(g.f1[v] - g.f1[u]) == np.sign(g.wire_lt2[v] - g.wire_lt2[u])
    put(f"Agree{on}", int(agree)); put("AgreeTot" + on, tot)
# observed split of the ten scans at F1 0.75 (descriptive, not a validated threshold)
s = fin[fin.obs == 1]
hiq, loq = s[s.f1 >= .75], s[s.f1 < .75]
put("GTHiN", len(hiq)); put("GTLoN", len(loq)); put("GTHiMinWire", pc(hiq.wire_lt2.min())); put("GTLoMaxWire", pc(loq.wire_lt2.max()))
put("GTMeanF", f3(s.f1.mean())); put("GTRestF", f3(st["local"].loc[[c for c in dev if c not in gt_cases], cols[2]].mean()))

# --------------------------------------------------------------- clinical cohort
status = []
for f in glob.glob(str(a.clinical / "batch_logs/**/status.tsv"), recursive=True):
    status += [r for r in csv.reader(open(f), delimiter="\t")]
failed = {r[0]: r[1] for r in status if r[2] not in ("ok", "skipped (done)") and r[0] not in cli}
attempted = set(cli) | set(failed)
patient = lambda c: "_".join(c.split("_")[:2])
put("CliAttempt", len(attempted)); put("CliN", len(cli)); put("CliFail", len(failed))
put("CliFailCenter", sum(v == "04" for v in failed.values())); put("CliFailOther", sum(v != "04" for v in failed.values()))
put("CliPatAttempt", len({patient(c) for c in attempted})); put("CliPat", len({patient(c) for c in cli}))
cq = {s: cli_q[cli_q.stage == s].set_index("case").loc[cli] for s in ("init", "registered", "local")}
y = cq["local"][cols[2]]
for s, n in (("init", "Init"), ("registered", "Reg"), ("local", "Final")):
    put("Cli" + n + "F", f3(cq[s][cols[2]].mean())); put("Cli" + n + "Med", f3(cq[s][cols[2]].median()))
put("CliFinalP", f3(cq["local"][cols[0]].mean())); put("CliFinalR", f3(cq["local"][cols[1]].mean()))
put("CliQlo", f3(y.quantile(.25))); put("CliQhi", f3(y.quantile(.75))); put("CliGood", int((y >= .75).sum())); put("CliLow", int((y < .55).sum()))
groups = collections.defaultdict(list)
for c in cli: groups[patient(c)].append(y[c])
keys = sorted(groups)
bs = [np.concatenate([groups[k] for k in rng.choice(keys, len(keys))]).mean() for _ in range(10000)]
lo, hi = np.percentile(bs, [2.5, 97.5]); put("CliCIlo", f3(lo)); put("CliCIhi", f3(hi))
put("CliPatMed", f3(np.median([np.mean(v) for v in groups.values()])))
# the patient with the largest number of low-scoring scans
worst = max(keys, key=lambda k: sum(v < .55 for v in groups[k]))
put("WorstN", len(groups[worst])); put("WorstMean", f3(np.mean(groups[worst]))); put("WorstLow", int(sum(v < .55 for v in groups[worst])))
put("WorstAttempt", sum(patient(c) == worst for c in attempted))
rest = y[[c for c in cli if patient(c) != worst]]
put("RestN", len(rest)); put("RestMean", f3(rest.mean())); put("RestMed", f3(rest.median()))
# extension cutoff placed within 30 mm of the divider
def early(c):
    return any(int(v) <= 30 for v in re.findall(r"from arc (\d+) mm", str(cq["local"].loc[c, "cutoff"])))
e = np.array([early(c) for c in cli])
put("EarlyN", int(e.sum())); put("EarlyF", f3(y[e].mean())); put("NotEarlyN", int((~e).sum())); put("NotEarlyF", f3(y[~e].mean()))
put("EarlyLow", int((y[e] < .55).sum()))
ed = np.array([any(int(v) <= 30 for v in re.findall(r"from arc (\d+) mm", str(st["local"].loc[c, "cutoff"]))) for c in dev])
put("DevEarlyN", int(ed.sum()))
sl = [js(one(a.clinical / c, "start_local/*/local_report.json"))["status"] for c in cli]
put("CliLocalRevert", sum(s.startswith("REVERTED") for s in sl))
put("DevLocalRevert", sum(js(one(a.dev / c, "start_local/*/local_report.json"))["status"].startswith("REVERTED") for c in dev))

# --------------------------------------------------------------- longitudinal study (second centre)
# Grouping, independent of the score: a patient with >= 2 completed scans is longitudinal, with exactly 1 is single time point.
# THR is only a descriptive reading aid (chosen after the run); no completed scan is excluded.
THR = 0.60
cli_map = js(a.map_followup)["images"]
def months(c):
    e_ = cli_map[c]
    return (pd.Timestamp(e_["scan_date"]) - pd.Timestamp(e_["intervention_date"])).days / 30.44
by = collections.defaultdict(list)
for c in cli: by[patient(c)].append(c)
by = {k: sorted(v, key=lambda c: (months(c), c)) for k, v in by.items()}
ngood = lambda k: int(sum(y[c] >= THR for c in by[k]))
longk = sorted((k for k in by if len(by[k]) >= 2), key=lambda k: (-ngood(k), -len(by[k]), k))
singk = sorted((k for k in by if len(by[k]) == 1), key=lambda k: -y[by[k][0]])
plab = {k: f"L{i + 1}" for i, k in enumerate(longk)}
natt = {k: sum(patient(c) == k for c in attempted) for k in by}
put("LongThr", f3(THR)); put("OkAll", int((y >= THR).sum()))
for tag, ks in (("Long", longk), ("Single", singk)):
    sc = [c for k in ks for c in by[k]]
    put(tag + "Pat", len(ks)); put(tag + "Scans", len(sc)); put(tag + "Ok", int((y[sc] >= THR).sum())); put(tag + "High", int((y[sc] >= .75).sum()))
    put(tag + "F", f3(y[sc].mean())); put(tag + "Fmed", f3(y[sc].median()))
    put(tag + "Qlo", f3(y[sc].quantile(.25))); put(tag + "Qhi", f3(y[sc].quantile(.75)))
    put(tag + "P", f3(cq["local"].loc[sc, cols[0]].mean())); put(tag + "R", f3(cq["local"].loc[sc, cols[1]].mean()))
    bs_ = [np.concatenate([[y[c] for c in by[k]] for k in rng.choice(ks, len(ks))]).mean() for _ in range(10000)]
    lo_, hi_ = np.percentile(bs_, [2.5, 97.5]); put(tag + "CIlo", f3(lo_)); put(tag + "CIhi", f3(hi_))
put("SingleOnlyScan", sum(natt[k] == 1 for k in singk)); put("SingleOthersFailed", sum(natt[k] > 1 for k in singk))
put("NoneDonePat", len({patient(c) for c in attempted} - set(by)))
twogood = [k for k in longk if ngood(k) >= 2]
put("TwoGoodPat", len(twogood)); put("TwoGoodScans", sum(ngood(k) for k in twogood))
put("AllGoodPat", sum(ngood(k) == len(by[k]) == natt[k] for k in longk))
put("LongMaxMonths", f"{max(months(c) for k in longk for c in by[k]):.0f}"); put("LongMaxPerPat", max(len(by[k]) for k in longk))
famn = {"gore_excluder": "Excluder", "gore_excluder_conformable": "Conformable", "endurant": "Endurant"}
cnt_ = collections.Counter(cli_map[c]["family"] for c in cli)
put("CliExc", cnt_["gore_excluder"]); put("CliCon", cnt_["gore_excluder_conformable"]); put("CliEnd", cnt_["endurant"])
rows = []
for k in longk:
    v = by[k]
    seq = ", ".join((f"\\textbf{{{y[c]:.2f}}}" if y[c] >= THR else f"{y[c]:.2f}") for c in v)
    rows.append(f"{plab[k]} & {famn[cli_map[v[0]]['family']]} & {natt[k]} & {len(v)} & {ngood(k)} & {months(v[0]):.0f}--{months(v[-1]):.0f} & "
                f"{np.median([y[c] for c in v]):.2f} & {seq} \\\\")
tabular("table_longitudinal.tex", r"llrrrrr>{\raggedright\arraybackslash}p{0.34\linewidth}",
        r"Pat. & Family & Att. & Compl. & ${\ge}0.6$ & Months & Med. & Proxy F1 of completed scans, in time order", rows)
rows = [f"S{i + 1} & {famn[cli_map[by[k][0]]['family']]} & {natt[k]} & {months(by[k][0]):.0f} & {y[by[k][0]]:.2f} \\\\" for i, k in enumerate(singk)]
half = (len(rows) + 1) // 2
two = [rows[i][:-3] + " & " + (rows[i + half] if i + half < len(rows) else "&&&& \\\\") for i in range(half)]
tabular("table_single.tex", "llrrr|llrrr", "Pat. & Family & Att. & Month & F1 & Pat. & Family & Att. & Month & F1", two)
pd.DataFrame([dict(patient=plab.get(k, f"S{singk.index(k) + 1}" if k in singk else ""), group="longitudinal" if k in longk else "single",
                   months=round(months(c), 1), f1=y[c], precision=cq["local"].loc[c, cols[0]], recall=cq["local"].loc[c, cols[1]])
              for k in longk + singk for c in by[k]]).to_csv(OUT / "cohort_b_scans.csv", index=False)

# --------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# 1: proxy against ground truth
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.5), constrained_layout=True)
for k, (key, title) in enumerate((("wire_lt2", "Wire within 2 mm (%)"), ("apex_lt2", "Crown tip within 2 mm (%)"))):
    for o, mk, col in ((1, "o", "#1b6ca8"), (2, "^", "#d1495b")):
        s = fin[fin.obs == o]
        ax[k].scatter(s.f1, 100 * s[key], marker=mk, c=col, s=22, label=f"Observer {o} (r = {C[o, key][0]:.2f})")
        slope, icpt = np.polyfit(s.f1, 100 * s[key], 1); xx = np.array([s.f1.min(), s.f1.max()])
        ax[k].plot(xx, slope * xx + icpt, c=col, lw=0.8, alpha=0.7)
    ax[k].set_xlabel("Proxy F1 at 1.5 mm (automatic strut mask)"); ax[k].set_ylabel(title); ax[k].legend(frameon=False, fontsize=7)
if a.figures: fig.savefig(FIG / "proxy_vs_gt.pdf")
plt.close(fig)
# 2: score over time, all completed scans of all longitudinal patients
fig, axs = plt.subplots(2, 7, figsize=(6.2, 2.3), constrained_layout=True, sharey=True)
for axx, k in zip(axs.flat, longk):
    xs_, ys_ = [months(c) for c in by[k]], [y[c] for c in by[k]]
    axx.axhline(THR, c="#999999", lw=0.6, ls="--")
    axx.plot(xs_, ys_, "-", c="#1b6ca8", lw=0.7)
    axx.scatter(xs_, ys_, s=9, c=["#1b6ca8" if v >= THR else "#d1495b" for v in ys_], zorder=3)
    axx.set_ylim(-0.04, 1.0); axx.set_title(plab[k], fontsize=7); axx.tick_params(labelsize=6)
fig.supxlabel("Months after intervention", fontsize=7); fig.supylabel("Proxy F1", fontsize=7)
if a.figures: fig.savefig(FIG / "longitudinal_scores.pdf")
plt.close(fig)

# renderings of the follow-up scans of selected patients
def load_scan(c):
    d = a.clinical / c
    mimg = sitk.ReadImage(str(d / "stent_mask/stent_struts.nii.gz"))
    wires = quality.voxel_points(sitk.GetArrayFromImage(mimg) == 1, mimg)
    return wires, verts(one(d, "local/*/template_local.obj"))

def panel(axx, wires, X, h, centre, half, zhalf):
    """h = 0: front view (x, z); h = 1: side view (y, z). Only metal within 8 mm of the mesh is drawn."""
    w = wires[cKDTree(X[::3]).query(wires)[0] < 8.0]
    axx.set_facecolor("black")
    axx.scatter(w[:, h], w[:, 2], s=0.35, c="#bdbdbd", linewidths=0, rasterized=True)
    sel_ = np.random.default_rng(0).choice(len(X), min(len(X), 40000), replace=False)
    sel_ = sel_[np.argsort(-X[sel_, 1 - h])]
    axx.scatter(X[sel_, h], X[sel_, 2], s=0.12, c="#00c8ff", alpha=0.6, linewidths=0, rasterized=True)
    axx.set_xlim(centre[h] - half, centre[h] + half); axx.set_ylim(centre[2] - zhalf, centre[2] + zhalf)
    axx.set_aspect("equal"); axx.set_xticks([]); axx.set_yticks([])
    axx.plot([centre[h] - half + 4, centre[h] - half + 24], [centre[2] - zhalf + 4] * 2, c="white", lw=1.2)

def grid(items, views, fname, width, title_of):
    """items: scan names (columns). views: list of projection axes (rows). Common scale across all panels."""
    if not a.figures: return
    data = [load_scan(c) for c in items]
    boxes = [(X.min(0), X.max(0)) for _, X in data]
    half = max(max((hi_ - lo_)[h] for lo_, hi_ in boxes for h in views) / 2 + 6, 20)
    zhalf = max((hi_ - lo_)[2] for lo_, hi_ in boxes) / 2 + 8
    w_in = width / len(items)
    fig, axes_ = plt.subplots(len(views), len(items), figsize=(width, len(views) * w_in * zhalf / half + 0.35), constrained_layout=True, squeeze=False)
    for j, ((wires, X), c) in enumerate(zip(data, items)):
        centre = (X.min(0) + X.max(0)) / 2
        for i, h in enumerate(views):
            panel(axes_[i, j], wires, X, h, centre, half, zhalf)
        axes_[0, j].set_title(title_of(c), fontsize=7)
    fig.savefig(FIG / fname, dpi=400); plt.close(fig)

bent = next(k for k in longk if k.endswith("0209"))      # strongly angulated neck
series = longk[:2]                                       # most scans at or above THR
shown = {k: [c for c in by[k] if y[c] >= THR] for k in series + [bent]}
title_of = lambda c: f"{months(c):.0f} mo: F1 {100 * y[c]:.2f}%"
grid(shown[bent], [0, 1], "longitudinal_bend.pdf", 3.6, title_of)
for n, k in zip(("A", "B"), series):
    grid(shown[k], [0], f"longitudinal_series_{n}.pdf", 6.2, title_of)
    v = shown[k]
    put("Series" + n, plab[k]); put("Series" + n + "N", len(v)); put("Series" + n + "All", len(by[k])); put("Series" + n + "Att", natt[k])
    put("Series" + n + "Months", f"{months(v[-1]):.0f}"); put("Series" + n + "Fmin", f3(min(y[c] for c in v))); put("Series" + n + "Fmax", f3(max(y[c] for c in v)))
put("Bent", plab[bent]); put("BentFone", f3(y[by[bent][0]])); put("BentFtwo", f3(y[by[bent][-1]]))
put("BentMone", f"{months(by[bent][0]):.0f}"); put("BentMtwo", f"{months(by[bent][-1]):.0f}")

# 3: qualitative overlays for a high, a middle and a low scoring ground-truth scan
by_recall = sorted(order, key=lambda c: -st["local"].loc[c, cols[1]])
picks = [by_recall[0], by_recall[6], by_recall[-1]]       # highest, 7th of 10 (the middle scan shown in the paper) and lowest proxy recall
fig, axes = plt.subplots(1, 3, figsize=(6.2, 3.9), constrained_layout=True)
for axx, c in zip(axes, picks if a.figures else []):
    d = a.dev / c
    img = sitk.ReadImage(str(d / "centerlines/image_oriented.nii.gz")); arr = sitk.GetArrayViewFromImage(img)
    mimg = sitk.ReadImage(str(d / "stent_mask/stent_struts.nii.gz"))
    wires = quality.voxel_points(sitk.GetArrayFromImage(mimg) == 1, mimg)
    X = verts(one(d, "local/*/template_local.obj"))
    P = ev[c]["obs"]["observer1"]["P"]; dist = ev[c]["mesh"]["local"]["observer1"]["surf"]
    lo_, hi_ = np.minimum(X.min(0), P.min(0)) - 8, np.maximum(X.max(0), P.max(0)) + 8
    w = wires[((wires > lo_) & (wires < hi_)).all(1)]
    axx.set_facecolor("black")
    axx.scatter(w[:, 0], w[:, 2], s=0.5, c="#d8d8d8", linewidths=0, rasterized=True)
    sub = rng.choice(len(X), min(len(X), 30000), replace=False)
    axx.scatter(X[sub, 0], X[sub, 2], s=0.12, c="#00c8ff", alpha=0.55, linewidths=0, rasterized=True)
    colr = np.where(dist <= 1, "#2ecc40", np.where(dist <= 2, "#ffb000", "#ff2020"))
    axx.scatter(P[:, 0], P[:, 2], s=7, c=colr, edgecolors="black", linewidths=0.25)
    axx.set_xlim(lo_[0], hi_[0]); axx.set_ylim(lo_[2], hi_[2]); axx.set_aspect("equal"); axx.set_xticks([]); axx.set_yticks([])
    axx.set_title(f"proxy recall {100 * st['local'].loc[c, cols[1]]:.2f}%\n"
                  f"manual recall {100 * (dist < 2).mean():.2f}% (2 mm)", fontsize=7)
    axx.plot([lo_[0] + 4, lo_[0] + 24], [lo_[2] + 4] * 2, c="white", lw=1.5)
    axx.text(lo_[0] + 14, lo_[2] + 6, "20 mm", color="white", ha="center", fontsize=6)
if a.figures: fig.savefig(FIG / "qualitative.pdf", dpi=400)
plt.close(fig)
put("QualHi", label[picks[0]]); put("QualMid", label[picks[1]]); put("QualLo", label[picks[2]])
# the three scans of the qualitative figure: proxy recall and manual recall of both observers at 1.5 mm
for c_, word_ in zip(picks, ("Hi", "Mid", "Lo")):
    lab_ = order.index(c_) + 1
    put("Qual" + word_ + "Proxy", pc(st["local"].loc[c_, cols[1]]))
    put("Qual" + word_ + "One", pc(rec["wire_mm"][lab_ - 1][1])); put("Qual" + word_ + "Two", pc(rec["wire_mm"][lab_ - 1][4]))

# --------------------------------------------------------------- all scans of all three centres together
assert not set(dev) & set(cli)
alls = sorted(dev + cli)
amap = {**{c: dev_map[c] for c in dev}, **{c: cli_map[c] for c in cli}}
where = {**{c: a.dev for c in dev}, **{c: a.clinical for c in cli}}
all_sel = audit(where, alls, "All")
ast_ = {s_: pd.concat([st[s_].loc[dev], cq[s_].loc[cli]]) for s_ in ("init", "registered", "local")}
z = ast_["local"][cols[2]]
who = lambda c: c if c in dev else patient(c)      # one scan per patient in the --dev run
allg = collections.defaultdict(list)
for c in alls: allg[who(c)].append(c)
put("AllN", len(alls)); put("AllAttempt", len(dev) + len(attempted)); put("AllPat", len(allg))
put("AllPatAttempt", len(dev) + len({patient(c) for c in attempted}))
famall = collections.Counter(amap[c]["family"] for c in alls)
put("AllEnd", famall["endurant"]); put("AllExc", famall["gore_excluder"]); put("AllCon", famall["gore_excluder_conformable"])
put("AllExactSize", sum(amap[c].get("mm") is not None and amap[c].get("template_mm") == amap[c].get("mm") for c in alls))
put("AllNoSize", sum(amap[c].get("mm") is None for c in alls))
keys_ = sorted(allg)
# main analysis: the first completed scan in time of every patient (independent samples); follow-up series: all scans of patients with >= 2 completed scans
first = sorted(dev + [by[k][0] for k in by])
fup = sorted(c for k in longk for c in by[k])
assert len(first) == len(allg) and len(set(first)) == len(first) and len(fup) == sum(len(by[k]) for k in longk)
put("FirstN", len(first)); put("FupPat", len(longk)); put("FupScans", len(fup))
zk_ = {k: z[allg[k]].values for k in keys_}
bs_ = [np.concatenate([zk_[k] for k in rng.choice(keys_, len(keys_))]).mean() for _ in range(10000)]
lo_, hi_ = np.percentile(bs_, [2.5, 97.5]); put("AllCIlo", f3(lo_)); put("AllCIhi", f3(hi_))
put("AllFinalF", f3(z.mean())); put("AllFinalMed", f3(z.median())); put("AllFinalQlo", f3(z.quantile(.25))); put("AllFinalQhi", f3(z.quantile(.75)))
put("AllFinalP", f3(ast_["local"][cols[0]].mean())); put("AllFinalR", f3(ast_["local"][cols[1]].mean()))
put("AllGood", int((z >= .75).sum())); put("AllLow", int((z < .55).sum()))
put("AllInitF", f3(ast_["init"].loc[first, cols[2]].mean())); put("AllRegF", f3(ast_["registered"].loc[first, cols[2]].mean()))
put("AllImproveReg", int((ast_["registered"][cols[2]] > ast_["init"][cols[2]]).sum()))
put("AllImproveFinal", int((z > ast_["registered"][cols[2]]).sum()))
put("AllGTRestF", f3(z[[c for c in alls if c not in gt_cases]].mean()))
rows = []
for s_, lab in (("init", "Initial placement"), ("registered", "Graph registration"), ("local", "Final mesh (phase, local fit, selection)")):
    cells = [f3(ast_[s_][v].mean()) for v in cols] + [f3(ast_[s_].loc[[c for c in alls if amap[c]["family"] == k], cols[2]].mean()) for k in FAM]
    rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
tabular("table_stages.tex", "lrrr|rrr", "Stage & Precision & Recall & F1 & " + " & ".join(FAM.values()), rows)
tabular("table_candidates.tex", "lr", "Kept candidate & Scans", [f"{n} & {all_sel[k]} \\\\" for k, n in NAMES])
put("AllSelStart", all_sel["start"])
# before against after candidate selection, same definition as above
cache2 = OUT / "paired_start_final_clinical.csv"
if cache2.exists() and sorted(pd.read_csv(cache2).case) == cli and all(
        cache2.stat().st_mtime > one(a.clinical / c, "local/*/template_local.obj").stat().st_mtime for c in cli):
    pairs2 = pd.read_csv(cache2)
else:
    pairs2 = []
    for c in cli:
        d = a.clinical / c
        p0, p1 = one(d, "start_local/*/template_local.obj"), one(d, "local/*/template_local.obj")
        objs = [TEMPLATE_DIR / (p_.parent.name + ".obj") for p_ in (p0, p1)]
        meshes = {"start": verts(p0), "final": verts(p1)}
        prox = any(proximal_only_asset(o) for o in objs)
        if prox:
            meshes = {k: guard.proximal_vertices(d, o, meshes[k], verts) for k, o in zip(meshes, objs)}
        s_, nvox = guard.common_scores(d, meshes, proximal_only=prox)
        pairs2.append(dict(case=c, start=s_["start"], final=s_["final"], proximal_only=prox, voxels=nvox))
    pairs2 = pd.DataFrame(pairs2); pairs2["d"] = pairs2.final - pairs2.start
    pairs2.to_csv(cache2, index=False)
both = pd.concat([pairs, pairs2]).set_index("case")
dk_ = {k: both.d[allg[k]].values for k in keys_}
bs_ = [np.concatenate([dk_[k] for k in rng.choice(keys_, len(keys_))]).mean() for _ in range(10000)]
lo_, hi_ = np.percentile(bs_, [2.5, 97.5])
put("AllPairStart", f3(both.start.mean())); put("AllPairFinal", f3(both.final.mean())); put("AllPairDelta", f"{both.d.mean():+.3f}")
put("AllPairLo", f"{lo_:+.3f}"); put("AllPairHi", f"{hi_:+.3f}")
put("AllPairBetter", int((both.d > .01).sum())); put("AllPairWorse", int((both.d < -.01).sum()))
# patients with exactly one completed scan
mono = [v[0] for v in allg.values() if len(v) == 1]
assert len(mono) + sum(len(by[k]) for k in longk) == len(alls)
m_ = z[mono]
put("MonoPat", len(mono)); put("MonoScans", len(mono)); put("MonoF", f3(m_.mean())); put("MonoFmed", f3(m_.median()))
put("MonoQlo", f3(m_.quantile(.25))); put("MonoQhi", f3(m_.quantile(.75)))
put("MonoOk", int((m_ >= THR).sum())); put("MonoHigh", int((m_ >= .75).sum()))
bs_ = [rng.choice(m_.values, len(m_)).mean() for _ in range(10000)]
lo_, hi_ = np.percentile(bs_, [2.5, 97.5]); put("MonoCIlo", f3(lo_)); put("MonoCIhi", f3(hi_))
ea = np.array([any(int(v) <= 30 for v in re.findall(r"from arc (\d+) mm", str(ast_["local"].loc[c, "cutoff"]))) for c in alls])
put("AllEarlyN", int(ea.sum())); put("AllEarlyF", f3(z[ea].mean())); put("AllNotEarlyF", f3(z[~ea].mean()))

# --------------------------------------------------------------- mean and standard deviation at 1.5 and 2 mm
def stored_scores(c, s_, tol):
    d = js(where[c] / c / "quality" / s_ / "quality.json")
    def find(o):
        if isinstance(o, dict):
            if tol in o and "f1" in o[tol]: return o[tol]
            for v in o.values():
                x = find(v)
                if x: return x
    return find(d)

def recall_per_scan(s_, mm, o):
    g = pts[(pts.obs == o) & (pts.stage == s_) & pts.case.isin(gt_cases)]
    x = g.groupby("case").wire_mm.apply(lambda d: 100 * (d <= mm).mean())
    assert len(x) == len(gt_cases)
    return x.loc[gt_cases]
# devices: every patient counts once, with the device of the template used in the final mesh of the first scan; follow-up patients and their scans are listed separately
used = {c: js(where[c] / c / "family_selection.json")["selected_geometry"] for c in alls}
def tfam(t): return "endurant" if t.startswith("endurant") else "gore_excluder_conformable" if "_CXT_" in t else "gore_excluder"
assert set(gt_cases) <= set(first)
fup_pat = {by[k][0] for k in longk}                      # first scan of every patient with follow-up
rows = []
for k, lab in (("endurant", "Medtronic Endurant"), ("gore_excluder", "Gore Excluder"), ("gore_excluder_conformable", "Gore Excluder Conformable")):
    v = [c for c in first if tfam(used[c]) == k]
    sizes = collections.Counter(int(used[c].split("_")[-1]) for c in v)
    cells = [f"{d}\\,mm ({n})" for d, n in sorted(sizes.items())]
    fp = [c for c in v if c in fup_pat]
    fs = sum(len(by[patient(c)]) for c in fp)
    rows.append(f"{lab} & {len(v)} & {', '.join(cells)} & {len(fp)} & {fs} & {sum(c in gt_cases for c in v)} \\\\")
rows += [r"\midrule", f"Total & {len(first)} & {len(set(used[c] for c in first))} templates & {len(fup_pat)} & {len(fup)} & {len(gt_cases)} \\\\"]
tabular("table_devices.tex", "lclccc", r"\multirow{2}{*}{Device (template used)} & \multirow{2}{*}{Patients} & \multirow{2}{*}{Template diameter (patients)} & \multicolumn{2}{c}{Follow-up} & \multirow{2}{*}{Annotated scans} \\ \cmidrule(lr){4-5} & & & Patients & Scans &", rows)
if a.devices_only: sys.exit(0)
ms = lambda x: f"{pad(100 * x.mean())}$\\pm${pad(100 * x.std())}"      # x as a fraction
def pad(v, width=5):      # fill missing leading digits with invisible zeros, so the numbers and the plus-minus signs line up
    t = f"{v:.2f}"
    return "\\phantom{0}" * max(width - len(t), 0) + t
def mp(x):
    assert x.mean() < 99.995 and x.std() < 99.995
    return f"{pad(x.mean())}$\\pm${pad(x.std())}"
rows, rows_gt, fup_rows = [], [], {}
for tol, word in (("1.5mm", ""), ("2mm", "Two")):
    mm = float(tol[:-2])
    for table_, n_ in ((rows, 7), (rows_gt, 5)):
        table_.append(f"\\multicolumn{{{n_}}}{{c}}{{\\emph{{Tolerance @ {tol[:-2]}\\,mm}}}} \\\\")
    for s_, lab, key in (("init", "Initial placement", "Init"), ("registered", "Graph registration", "Reg"), ("local", "Final mesh", "Final")):
        v_all = pd.DataFrame([stored_scores(c, s_, tol) for c in alls], index=alls)
        if tol == "1.5mm": assert np.allclose(v_all.f1, ast_[s_].loc[alls, cols[2]], atol=2e-3)
        v = v_all.loc[first]                       # first scan of every patient
        cells = [ms(v[k]) for k in ("precision", "recall", "f1")] + [ms(v.f1[[c for c in first if amap[c]["family"] == k]]) for k in FAM]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
        r1, r2 = recall_per_scan(s_, mm, 1), recall_per_scan(s_, mm, 2)
        rows_gt.append(f"{lab} & " + " & ".join([mp(r1), mp(r2), mp((r1 + r2) / 2), mp(100 * v_all.recall.loc[gt_cases])]) + r" \\")
        for k, n in (("precision", "P"), ("recall", "R"), ("f1", "F")):
            put("Ms" + key + n + word, f3(v[k].mean())); put("Ms" + key + n + word + "Sd", f3(v[k].std()))
        if s_ == "local":                          # follow-up series: all scans of the patients with >= 2 completed scans
            vf = v_all.loc[fup]
            cells = [ms(vf[k]) for k in ("precision", "recall", "f1")] + [ms(vf.f1[[c for c in fup if amap[c]["family"] == k]]) for k in FAM]
            rows.append("%FUP" + tol); fup_rows["%FUP" + tol] = r"\midrule" + "\n" + "Final mesh, follow-up series & " + " & ".join(cells) + r" \\"
            for k, n in (("precision", "P"), ("recall", "R"), ("f1", "F")):
                put("MsFup" + n + word, f3(vf[k].mean())); put("MsFup" + n + word + "Sd", f3(vf[k].std()))
    if tol == "1.5mm": rows.append(r"\midrule"); rows_gt.append(r"\midrule")
def bold_best(lines):
    """bold the highest mean of every column within each tolerance block"""
    blocks, cur = [], []
    for i, line in enumerate(lines):
        if "\\pm" in line: cur.append(i)
        elif cur: blocks.append(cur); cur = []
    if cur: blocks.append(cur)
    out = list(lines)
    for block in blocks:
        cells = [out[i][:-len(r" \\")].split(" & ") for i in block]
        for j in range(1, len(cells[0])):
            mean = [float(re.match(r"[0-9.]+", c[j].replace("\\phantom{0}", "")).group()) for c in cells]
            for c, m in zip(cells, mean):
                if m == max(mean): c[j] = "\\textbf{" + c[j] + "}"
        for i, c in zip(block, cells): out[i] = " & ".join(c) + r" \\"
    return out
head = (r"\multirow{3}{*}[-0.7ex]{Stage} & \multicolumn{3}{c}{First scan per patient} & \multicolumn{3}{c}{F1 by device [\%]} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} "
        r"& & & & Medtronic & Gore & Gore \\ & Precision [\%] & Recall [\%] & F1 [\%] & Endurant & Excluder & Conformable")
tabular("table_stages.tex", "lccc|ccc", head, [x for l in [fup_rows.get(l, l) for l in bold_best(rows)] for x in l.split("\n")])   # follow-up rows are not part of the bold comparison
head = (r"\multirow{2}{*}{Stage} & \multicolumn{3}{c}{Recall of manual points} & Automatic strut mask \\ \cmidrule(lr){2-4}\cmidrule(lr){5-5} "
        r"& Observer 1 [\%] & Observer 2 [\%] & Average [\%] & Proxy recall [\%]")
tabular("table_gt_recall.tex", "lccc|c", head, bold_best(rows_gt))
put("MsPairStartSd", f3(both.start.std())); put("MsPairFinalSd", f3(both.final.std())); put("MsPairDeltaSd", f3(both.d.std()))
put("MsMonoSd", f3(z[mono].std())); put("MsLongSd", f3(z[[c for k in longk for c in by[k]]].std()))
# manual points: recall at 1.5 and 2 mm per annotated scan, mean and standard deviation over scans
use = [1, 2, 4, 5]                      # columns of rec: observer 1 (1, 1.5, 2), observer 2 (1, 1.5, 2)
v = rec["wire_mm"][:, use]
for j, n in enumerate(("OneB", "OneC", "TwoB", "TwoC")):
    put("MsWire" + n, pc(v[:, j].mean())); put("MsWire" + n + "Sd", pc(v[:, j].std(ddof=1)))

# manual recall against proxy recall (recall is compared with recall), final meshes
for tol, key in (("1.5mm", "B"), ("2mm", "C")):
    pr = pd.Series({c: 100 * stored_scores(c, "local", tol)["recall"] for c in alls})
    g_, rest = pr.loc[gt_cases], pr.drop(gt_cases)
    put("MsProxy" + key, pc(g_.mean() / 100)); put("MsProxy" + key + "Sd", pc(g_.std() / 100)); put("MsProxyRest" + key, pc(rest.mean() / 100))
    for o, n in ((1, "One"), (2, "Two")):
        put("MsProxyCorr" + n + key, f2(pearsonr(g_, recall_per_scan("local", float(tol[:-2]), o)).statistic))
    if key == "B": put("MsProxyLowN", int((g_ < 65).sum()))

with open(OUT / "numbers.tex", "w") as fh:
    fh.write("% generated by CODE/paper/generate_results.py -- do not edit by hand\n")
    for k, v in M.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(M)} macros, {len(list(OUT.glob('table_*.tex')))} tables, {len(list(FIG.glob('*.pdf')))} figures written")
for k, v in M.items(): print(f"{k}={v}", end="; ")
print()

# --------------------------------------------------------------- remaining LaTeX files of the manuscript
ablation = RESULTS_ROOT / "hyperparam_ablation"
if (ablation / "ablation_per_scan.csv").exists():      # loss-weight sensitivity: evaluates finished runs only, nothing is registered
    subprocess.run(["bash", str(CODE_ROOT / "scripts" / "run_and_evaluate_hyperparams.sh"), "eval"], check=True,
                   env={**os.environ, "OUT": str(ablation), "PY": sys.executable})
    shutil.copy(ablation / "table_ablation.tex", OUT / "table_ablation.tex")
    subprocess.run([sys.executable, str(CODE_ROOT / "paper/ablation_numbers.py"), str(OUT)], check=True)
else:
    print(f"skipped table_ablation.tex and ablation_numbers.tex: no finished runs in {ablation}")
subprocess.run([sys.executable, str(CODE_ROOT / "paper/restructured_tables.py"), "--generated", str(OUT),
                "--dev", str(a.dev), "--clinical", str(a.clinical)], check=True)
