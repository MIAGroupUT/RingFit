"""Pictures of the crown-apex ground truth on top of a run's final mesh.

  python crown_gt_eval/visualize.py [run folder] [eval folder made by evaluate.py]   -> <eval folder>/figures/

Defaults: the annotated run of project_paths.py, and RESULTS/crown_gt_eval/<run name>.
"""
import importlib, pickle, sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
cl_mod = importlib.import_module("04_extract_image_centerlines")
from project_paths import ANNOTATED_RUN, GT_EVAL_ROOT
RUN = Path(sys.argv[1] if len(sys.argv) > 1 else ANNOTATED_RUN).resolve()
EV = Path(sys.argv[2]) if len(sys.argv) > 2 else GT_EVAL_ROOT / RUN.name
FIG = EV / "figures"
FIG.mkdir(parents=True, exist_ok=True)
out = pickle.load(open(EV / "gt_eval.pkl", "rb"))
GREEN, ORANGE, RED, MESH = "#2ecc40", "#ffb000", "#ff2020", "#00c8ff"


def colour(d):
    return np.where(d <= 1, GREEN, np.where(d <= 2, ORANGE, RED))


def legend(fig, extra=()):
    h = [Line2D([], [], color=MESH, lw=3, label="our final mesh")]
    for c, t in ((GREEN, "observer point: wire within 1 mm"), (ORANGE, "wire 1-2 mm away"), (RED, "MISSED: wire more than 2 mm away")):
        h.append(Line2D([], [], marker="o", ls="", mfc=c, mec="black", ms=10, label=t))
    fig.legend(handles=h + list(extra), loc="lower center", ncol=len(h) + len(extra), fontsize=12, frameon=False)


def load(case):
    rec = out[case]
    mesh = trimesh.load(sorted((RUN / case).glob("local/*/template_local.obj"))[0], force="mesh", process=False)
    np.random.seed(0)
    surf = np.vstack([mesh.vertices, trimesh.sample.sample_surface(mesh, 200000)[0]])
    ob = rec["obs"]["observer1"]
    d = rec["mesh"]["local"]["observer1"]["surf"]
    return rec, surf, ob["P"], d


def title_of(case, rec, d):
    return f"{case}   (template {rec['template']})\n{len(d)} points by observer observer1: {(d <= 2).sum()} found within 2 mm, {(d > 2).sum()} missed"


# ---------------------------------------------------------------- 3D: front and side view of the annotated region
def view_3d(case):
    rec, surf, P, d = load(case)
    lo, hi = P.min(0) - 8, P.max(0) + 8
    M = surf[((surf > lo) & (surf < hi)).all(1)]
    near = surf[cKDTree(surf).query(P)[1]]
    centre = P.mean(0)
    fig, axes = plt.subplots(1, 4, figsize=(22, 11), facecolor="white")
    # camera direction: front, left, back, right.  columns: screen-x, depth (larger = further away)
    views = (("seen from the front", (0, 1), (1, 1)), ("seen from the patient's left", (1, 1), (0, -1)),
             ("seen from the back", (0, -1), (1, -1)), ("seen from the patient's right", (1, -1), (0, 1)))
    for ax, (name, (ix, sx), (iz, sz)) in zip(axes, views):
        depth = lambda X: sz * (X[:, iz] - centre[iz])
        m = M[depth(M) <= 4]                       # only the half facing the viewer, so front and back do not overlap
        order = np.argsort(-depth(m))
        ax.scatter(sx * m[order, ix], m[order, 2], s=0.35, c=MESH, linewidths=0)
        sel = depth(P) <= 4
        for p, q, c in zip(P[sel], near[sel], colour(d[sel])):
            ax.plot([sx * p[ix], sx * q[ix]], [p[2], q[2]], color=c, lw=2, zorder=3)
        ax.scatter(sx * P[sel, ix], P[sel, 2], s=60, c=colour(d[sel]), edgecolors="black", linewidths=0.8, zorder=4)
        ax.set_title(name, fontsize=13)
        ax.set_facecolor("#101418")
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        xs = sorted((sx * lo[ix], sx * hi[ix]))
        ax.set_xlim(*xs); ax.set_ylim(lo[2], hi[2])
        ax.plot([xs[0] + 3, xs[0] + 13], [lo[2] + 3] * 2, color="white", lw=3)
        ax.text(xs[0] + 8, lo[2] + 4.5, "10 mm", color="white", ha="center", fontsize=10)
    fig.suptitle(title_of(case, rec, d), fontsize=15)
    legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(FIG / f"{case}_3d.png", dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- unrolled CT: vessel cut open and laid flat
def view_unrolled(case):
    rec, surf, P, d = load(case)
    cdir = RUN / case / "centerlines_stent"
    img = sitk.ReadImage(str(RUN / case / "centerlines" / "image_oriented.nii.gz"))
    hu = sitk.GetArrayFromImage(img).astype(np.float32)
    z = np.load(cdir / "centerlines.npz")
    names = ("trunk", "left", "right")
    allC = np.vstack([z[b] for b in names])
    lab = np.concatenate([[k] * len(z[b]) for k, b in enumerate(names)])
    idx = np.concatenate([np.arange(len(z[b])) for b in names])
    frames = {b: cl_mod._parallel_frames(z[b]) for b in names}

    def unroll(X, k):
        """(angle in degrees, mm along the centerline, branch mask) of the points that belong to branch k"""
        j = cKDTree(allC).query(X)[1]
        sel = lab[j] == k
        i = idx[j][sel]
        T, N, B = frames[names[k]]
        v = X[sel] - z[names[k]][i]
        return np.degrees(np.arctan2((v * B[i]).sum(1), (v * N[i]).sum(1))) % 360, i + (v * T[i]).sum(1), sel

    near = surf[cKDTree(surf).query(P)[1]]
    pj = lab[cKDTree(allC).query(P)[1]]
    used = [k for k in range(3) if (pj == k).sum() >= 3]
    fig, axes = plt.subplots(2, len(used), figsize=(8 * len(used), 13), squeeze=False, facecolor="white")
    th = np.deg2rad(np.arange(0, 360, 2))
    for col, k in enumerate(used):
        b = names[k]
        pa, ps, psel = unroll(P, k)
        a0, a1 = max(int(ps.min()) - 6, 0), min(int(ps.max()) + 7, len(z[b]))
        C, R = z[b], z[b + "_radius"]
        T, N, B = frames[b]
        arcs = np.arange(a0, a1, 0.5)
        pos = np.stack([np.interp(arcs, np.arange(len(C)), C[:, c]) for c in range(3)], 1)
        flat = np.zeros((len(arcs), len(th)), np.float32)
        for n, s in enumerate(arcs):
            i = min(int(round(s)), len(C) - 1)
            ring = np.cos(th)[:, None] * N[i] + np.sin(th)[:, None] * B[i]
            samples = []
            for dr in np.arange(-3.0, 4.1, 0.5):          # brightest value in a shell around the vessel wall
                Q = pos[n] + max(R[i] + dr, 1.0) * ring
                samples.append(ndi.map_coordinates(hu, cl_mod.phys_to_idx(img, Q)[:, ::-1].T, order=1, mode="nearest"))
            flat[n] = np.max(samples, 0)
        vmin, vmax = np.percentile(flat, 40), np.percentile(flat, 99)
        ma, ms, _ = unroll(surf, k)
        inside = (ms >= a0) & (ms <= a1)
        na, ns, nsel = unroll(near, k)
        for row in range(2):
            ax = axes[row, col]
            ax.imshow(flat, aspect="auto", origin="lower", cmap="gray", vmin=vmin, vmax=vmax, extent=[0, 360, a0, a1])
            if row == 1:
                ax.scatter(ma[inside], ms[inside], s=0.15, c=MESH, alpha=0.35, linewidths=0)
            cc = colour(d[psel]) if row == 1 else "#ffe600"
            ax.scatter(pa, ps, s=55, facecolors=cc, edgecolors="black", linewidths=0.8, zorder=4)
            ax.set_xlim(0, 360); ax.set_ylim(a0, a1)
            ax.set_title(f"{b}: " + ("CT + observer points only" if row == 0 else "same picture + our mesh"), fontsize=13)
            ax.set_xlabel("angle around the vessel (degrees)")
            ax.set_ylabel("mm along the vessel from the bifurcation")
    fig.suptitle(title_of(case, rec, d) + "\nvessel cut open and laid flat; grey = CT (bright = metal). Distances for the colours are measured in 3D.", fontsize=14)
    legend(fig, [Line2D([], [], marker="o", ls="", mfc="#ffe600", mec="black", ms=10, label="observer point (top row)")])
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(FIG / f"{case}_unrolled.png", dpi=75)
    plt.close(fig)


# ---------------------------------------------------------------- one page: all scans side by side
def overview():
    cases = sorted(out, key=lambda c: (out[c]["mesh"]["local"]["observer1"]["surf"] <= 2).mean())
    fig, ax = plt.subplots(figsize=(14, 8), facecolor="white")
    for y, c in enumerate(cases):
        d = out[c]["mesh"]["local"]["observer1"]["surf"]
        left = 0
        for share, col in (((d <= 1).mean(), GREEN), (((d > 1) & (d <= 2)).mean(), ORANGE), ((d > 2).mean(), RED)):
            ax.barh(y, 100 * share, left=left, color=col, edgecolor="white")
            if share > 0.05:
                ax.text(left + 50 * share, y, f"{100 * share:.0f}%", ha="center", va="center", fontsize=11)
            left += 100 * share
        ax.text(101, y, f"{(d > 2).sum()} of {len(d)} missed", va="center", fontsize=11)
    ax.set_yticks(range(len(cases)), cases)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of observer observer1's points, by distance to our final mesh wire")
    ax.set_title("How many hand-marked crown points does our mesh reach? (worst scan at the bottom)", fontsize=14)
    ax.invert_yaxis(); ax.invert_yaxis()
    legend(fig)
    fig.tight_layout(rect=(0, 0.06, 0.9, 1))
    fig.savefig(FIG / "00_overview.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    overview()
    for case in out:
        view_3d(case)
        view_unrolled(case)
        print(case, "done", flush=True)
