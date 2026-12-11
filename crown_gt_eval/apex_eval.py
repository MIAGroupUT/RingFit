"""Apex localisation: template apices (DATA/templates/apexes) carried onto the registered mesh and matched
one-to-one with the observers' points. Needs gt_eval.pkl of evaluate.py (observer points in the pipeline frame).

  python crown_gt_eval/apex_eval.py [run folder] [out folder]  -> apex.csv (per scan, stage, observer, tolerance)

Precision is taken over the apices of the part the observer annotated: the crown and ring files that have
observer points. The Excluder (RLT) apices are not split into rings: observer 1 marked all of them ('Apixes'
files, the 'extra' files are not used), for observer 2 the apices above their lowest point (-2 mm) are used.
recall_same_ring additionally requires the matched apex to belong to the same ring (ringed templates only).
"""
import csv, pickle, re, sys
from gt import *
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project_paths import TEMPLATE_DIR, ANNOTATED_RUN, GT_EVAL_ROOT

TAUS = (1.5, 2.0, 3.0)
STAGES = (("init", "init/{}/template_bent.obj"), ("registered", "final/{}/template_registered.obj"),
          ("local", "local/{}/template_local.obj"))

def verts(path): return np.asarray(trimesh.load(str(path), force="mesh", process=False).vertices)

def template_apices(name):
    """{'crown' | 'ringK' | 'apex': points in template coordinates}"""
    folder = next(p for p in (TEMPLATE_DIR / "apexes").iterdir() if p.is_dir() and p.name.lower() == name.lower())
    out = {}
    for f in sorted(folder.glob("*.mrk.json")):
        stem = f.name.split(".")[0].lower()
        if "extra" in stem: continue
        key = "crown" if stem == "anchors" else "apex" if stem == "apixes" else f"ring{int(re.search(r'[0-9]+', stem).group())}"
        out[key] = np.array([x for _, x in load(f)])
    return out

def carry(points, T, V, tree):
    """move each template point with the rigid motion of the mesh vertices around it"""
    out = []
    for x in points:
        i = tree.query_ball_point(x, 3.0)
        if len(i) < 30: i = tree.query(x, 30)[1]
        a, b = T[i].mean(0), V[i].mean(0)
        U, _, Wt = np.linalg.svd((T[i] - a).T @ (V[i] - b))
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Wt))]) @ Wt
        out.append((x - a) @ R + b)
    return np.array(out)

def matched(P, Q, tau):
    """largest number of one-to-one pairs closer than tau"""
    D = np.linalg.norm(P[:, None] - Q[None], axis=2)
    i, j = linear_sum_assignment(np.where(D <= tau, D / (1000 * tau), 1.0))
    return int((D[i, j] <= tau).sum())

def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else ANNOTATED_RUN).resolve()
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else GT_EVAL_ROOT / run.name
    ev = pickle.load(open(out / "gt_eval.pkl", "rb"))
    rows = []
    for case, rec in ev.items():
        name = rec["template"]
        T = verts(TEMPLATE_DIR / f"{name}.obj"); tree = cKDTree(T); apices = template_apices(name)
        for stage, pattern in STAGES:
            V = verts(run / case / pattern.format(name))
            A = {k: carry(v, T, V, tree) for k, v in apices.items()}
            for observer in ("observer1", "observer2"):
                P, grp = rec["obs"][observer]["P"], np.array(rec["obs"][observer]["grp"])
                if "apex" in A:
                    Q = A["apex"] if observer == "observer1" else A["apex"][A["apex"][:, 2] >= P[:, 2].min() - 2]
                else:
                    Q = np.vstack([A[k] for k in A if k in grp])
                for tau in TAUS:
                    tp = matched(P, Q, tau)
                    same = "" if "apex" in A else sum(matched(P[grp == k], A[k], tau) for k in A if k in grp) / len(P)
                    rows.append(dict(case=case, template=name, stage=stage, observer=observer, tau_mm=tau,
                                     n_observer=len(P), n_template=len(Q), tp=tp, precision=tp / len(Q),
                                     recall=tp / len(P), f1=2 * tp / (len(P) + len(Q)), recall_same_ring=same))
    with open(out / "apex.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for observer in ("observer1", "observer2"):
        for stage, _ in STAGES:
            for tau in TAUS:
                s = [r for r in rows if (r["observer"], r["stage"], r["tau_mm"]) == (observer, stage, tau)]
                print(observer, f"{stage:10s} @{tau}", " ".join(f"{k}={100 * np.mean([r[k] for r in s]):.1f}" for k in ("precision", "recall", "f1")),
                      f"median f1={100 * np.median([r['f1'] for r in s]):.1f}")
    for r in rows:
        if r["stage"] == "local" and r["observer"] == "observer1" and r["tau_mm"] == 2.0:
            print(r["case"], f"f1@2={100 * r['f1']:.1f}", r["recall_same_ring"] if r["recall_same_ring"] == "" else f"same ring {100 * r['recall_same_ring']:.1f}")

if __name__ == "__main__":
    main()
