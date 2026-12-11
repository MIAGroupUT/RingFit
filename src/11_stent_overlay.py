"""
Step 11: look at the WHOLE stent at once. Unrolled (cylinder-opened) view of every branch: the CT is sampled on the stent surface around the
patient centerline and laid flat (x = distance around the vessel in mm, y = arc length along the centerline in mm), so the zig-zag struts
run from top to bottom and you see directly whether the registered mesh follows the same struts as the CT.

For every branch (trunk, left, right) one PNG with three panels:
  1  CT metal   max HU in a radial band around the stent surface (local background removed, windowed per scan)
  2  CT + mesh  the same with every mesh edge (both vertices on this branch) drawn thin and semi-transparent
  3  mesh only on the step-04 strut mask (white = CT struts, red = mesh edges), optional (--stent-seg)
Cheap independent check (does not use the 05 mask): mean smoothed HU at the mesh vertices compared with the same vertices shifted 3 mm
along the vessel (evidence_ratio > 1 = the mesh sits on metal; ~1 = the mesh is not on the struts).

  python src/11_stent_overlay.py --image-dir stents_automatic/CASE/centerlines --mesh stents_automatic/CASE/refined/TPL/template_refined.obj \
      --stent-seg stent_segs/CASE/stent_struts.nii.gz --out stents_automatic/CASE/overlay
Outputs in --out: unrolled_trunk.png, unrolled_left.png, unrolled_right.png, overlay_report.json
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

unit, frames = importlib.import_module("08_global_phase_search").unit, importlib.import_module("08_global_phase_search").frames   # shared helpers: defined in 08

BRANCHES = ("trunk", "left", "right")






class Vol:
    def __init__(self, img):
        self.a = sitk.GetArrayFromImage(img).astype(np.float32)
        self.o = np.array(img.GetOrigin())
        self.sp = np.array(img.GetSpacing())
        self.D = np.array(img.GetDirection()).reshape(3, 3)

    def sample(self, P, order=1, arr=None):
        ijk = ((np.asarray(P).reshape(-1, 3) - self.o) @ self.D) / self.sp
        a = self.a if arr is None else arr
        v = ndi.map_coordinates(a, [ijk[:, 2], ijk[:, 1], ijk[:, 0]], order=order, mode="nearest")
        return v.reshape(np.asarray(P).shape[:-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", required=True, help="step 04 output (image_oriented.nii.gz, centerlines.npz)")
    ap.add_argument("--mesh", required=True, help="registered / refined / init mesh .obj in the image coordinates")
    ap.add_argument("--stent-seg", default=None, help="step 05 stent_struts.nii.gz (panel 3)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--band-mm", type=float, default=2.0, help="radial half-band around the stent surface for the CT max projection")
    ap.add_argument("--res-mm", type=float, default=0.25)
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--max-len-mm", type=float, default=140.0, help="longest part of a branch shown")
    args = ap.parse_args()

    d, out = Path(args.image_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img = sitk.ReadImage(str(d / "image_oriented.nii.gz"))
    vol = Vol(img)
    if args.stent_seg and not Path(args.stent_seg).exists():
        print(f"NOTE: {args.stent_seg} not found (run step 05 first for the third panel): drawing without the mask panel")
        args.stent_seg = None
    seg = Vol(sitk.ReadImage(args.stent_seg)) if args.stent_seg else None
    cl = np.load(d / "centerlines.npz")
    mesh = trimesh.load(args.mesh, process=False)
    V = np.asarray(mesh.vertices, float)
    edges = np.asarray(mesh.edges_unique)

    allC = np.concatenate([cl[b] for b in BRANCHES])
    lab = np.concatenate([[k] * len(cl[b]) for k, b in enumerate(BRANCHES)])
    sidx = np.concatenate([np.arange(len(cl[b])) for b in BRANCHES])
    dist, nn = cKDTree(allC).query(V)
    vb, vs = lab[nn], sidx[nn]

    lum = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "mask_oriented.nii.gz"))) == 1
    ref = vol.a[lum]
    med = float(np.median(ref))
    sig = 1.4826 * float(np.median(np.abs(ref - med)))
    report = dict(mesh=str(args.mesh))

    # independent evidence: smoothed HU at vertices vs vertices shifted 3 mm along their vessel
    sm = ndi.gaussian_filter(vol.a, sigma=0.5 / vol.sp[::-1])
    Tall = np.concatenate([frames(cl[b])[0] for b in BRANCHES])
    hv = vol.sample(V, arr=sm)
    hs = vol.sample(V + 3.0 * Tall[nn], arr=sm)
    hs2 = vol.sample(V - 3.0 * Tall[nn], arr=sm)
    report.update(evidence_mean_hu_vertices=float(hv.mean()), evidence_mean_hu_shifted=float(0.5 * (hs.mean() + hs2.mean())),
                  evidence_ratio=float((hv.mean() - med) / max(1.0, 0.5 * (hs.mean() + hs2.mean()) - med)),
                  frac_vertices_on_metal=float((hv > med + 3 * sig).mean()))

    for k, b in enumerate(BRANCHES):
        C = cl[b]
        T, U, Vv = frames(C)
        m = vb == k
        # keep to the part of the branch that carries mesh
        print(b, 'vertices', int(m.sum()))
        if m.sum() < 50:
            continue
        s_lo, s_hi = int(vs[m].min()), int(min(vs[m].max(), vs[m].min() + args.max_len_mm))
        sel = np.where(m & (vs >= s_lo) & (vs <= s_hi))[0]
        rel = V[sel] - C[vs[sel]]
        perp = rel - (rel * T[vs[sel]]).sum(1, keepdims=True) * T[vs[sel]]
        r = np.linalg.norm(perp, axis=1)
        th = np.arctan2((perp * Vv[vs[sel]]).sum(1), (perp * U[vs[sel]]).sum(1))
        # stent radius per centerline sample (median of its vertices, smoothed)
        rs = np.full(len(C), np.nan)
        for s in range(s_lo, s_hi + 1):
            q = r[vs[sel] == s]
            if len(q) > 3:
                rs[s] = np.median(q)
        ok = ~np.isnan(rs)
        rs = np.interp(np.arange(len(C)), np.where(ok)[0], rs[ok])
        rs = ndi.gaussian_filter1d(rs, 3.0)
        rmean = float(np.nanmean(rs[s_lo:s_hi + 1]))

        res = args.res_mm
        nth = int(np.ceil(2 * np.pi * rmean / res))
        thg = np.linspace(-np.pi, np.pi, nth, endpoint=False)
        sg = np.arange(s_lo, s_hi + 1e-6, res)
        Cg = np.stack([np.interp(sg, np.arange(len(C)), C[:, i]) for i in range(3)], 1)
        Ug = np.stack([np.interp(sg, np.arange(len(C)), U[:, i]) for i in range(3)], 1)
        Vg = np.stack([np.interp(sg, np.arange(len(C)), Vv[:, i]) for i in range(3)], 1)
        rg = np.interp(sg, np.arange(len(C)), rs)
        dirs = np.cos(thg)[None, :, None] * Ug[:, None, :] + np.sin(thg)[None, :, None] * Vg[:, None, :]   # (S, nth, 3)
        deltas = np.arange(-args.band_mm, args.band_mm + 1e-6, 0.5)

        def unroll(vv):
            best = None
            for dl in deltas:
                P = Cg[:, None, :] + (rg[:, None, None] + dl) * dirs
                x = vv.sample(P)
                best = x if best is None else np.maximum(best, x)
            return best

        ct = unroll(vol)
        bg = ndi.median_filter(ct, size=(int(8 / res), int(8 / res)))           # remove smooth background (lumen / wall)
        enh = ct - bg
        lo_, hi_ = np.percentile(enh, [50, 99.7])
        segimg = unroll(seg) if seg is not None else None

        # mesh edges in (x, y) = (r_mean * theta, s)
        X = rmean * th
        Y = vs[sel] + (rel * T[vs[sel]]).sum(1)                      # continuous arc length (mm)
        pos = -np.ones(len(V), int)
        pos[sel] = np.arange(len(sel))
        e = edges[(pos[edges[:, 0]] >= 0) & (pos[edges[:, 1]] >= 0)]
        i0, i1 = pos[e[:, 0]], pos[e[:, 1]]
        keep = np.abs(th[i0] - th[i1]) < np.pi
        segs = np.stack([np.stack([X[i0[keep]], Y[i0[keep]]], 1), np.stack([X[i1[keep]], Y[i1[keep]]], 1)], 1)

        ext = [-np.pi * rmean, np.pi * rmean, sg[0], sg[-1]]
        panels = [("CT metal (background removed)", False, False)]
        panels.append(("CT + mesh edges (red)", True, False))
        if segimg is not None:
            panels.append(("step-04 strut mask (white) + mesh (red)", True, True))
        h = max(6.0, (sg[-1] - sg[0]) / 12.0)
        fig, axs = plt.subplots(1, len(panels), figsize=(2.6 * len(panels) * rmean / 8 + 1, h), squeeze=False)
        for ax, (title, with_mesh, on_seg) in zip(axs[0], panels):
            if on_seg:
                ax.imshow(segimg > 0.5, cmap="gray", extent=ext, origin="lower", aspect="equal", interpolation="nearest")
            else:
                ax.imshow(enh, cmap="gray", vmin=lo_, vmax=hi_, extent=ext, origin="lower", aspect="equal", interpolation="bilinear")
            if with_mesh:
                ax.add_collection(LineCollection(segs, colors=[(1, 0.2, 0.1, 0.4)], linewidths=0.3))
            ax.set_title(f"{title}", fontsize=9)
            ax.set_xlabel("around the vessel (mm)")
        axs[0][0].set_ylabel(f"arc length along {b} from the bifurcation (mm)")
        fig.suptitle(f"{Path(args.image_dir).parent.name} | {b} | {Path(args.mesh).name}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"unrolled_{b}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        report[f"{b}_stent_radius_mm"] = rmean
        report[f"{b}_arc_range_mm"] = [s_lo, s_hi]
        if segimg is not None:
            from scipy.ndimage import distance_transform_edt as edt
            dd = edt(~(segimg > 0.5)) * res
            xi = np.clip(((X + np.pi * rmean) / res).astype(int), 0, nth - 1)
            yi = np.clip(((Y - sg[0]) / res).astype(int), 0, len(sg) - 1)
            report[f"{b}_mean_dist_mesh_to_mask_mm_unrolled"] = float(dd[yi, xi].mean())
    json.dump(report, open(out / "overlay_report.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
