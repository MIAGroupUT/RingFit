"""
Step 08 (optional, after 07, BEFORE 09): GLOBAL phase search of the registered mesh on the CT image (no strut mask).

Problem it solves: steps 06 / 07 can leave a branch of the stent a whole strut period off along the vessel (axial offset) or rotated about the
vessel axis (roll / ring phase). A local method (09, max 1.5 mm) can not fix that, and its identifiability gate then freezes most vertices.

Method (analysis by synthesis, same forward model as 09): every vertex is described relative to the patient centerline of its branch (trunk, left, right):
(arc position s, offset along the vessel, offset in the frame (u, v) around it). For each branch a shift ds (mm along the centerline) and a roll dtheta
(rotation about the centerline) are searched on a coarse then a fine grid. A candidate is scored by the NCC between the BLURRED wire model (vertices splatted on the
CT grid and convolved with the scan's PSF) and the top-hat CT evidence, in a tube around the branch that is wide enough for the shift. Order: trunk, then left, then
right. A branch only moves if the best candidate beats the unshifted one by --min-gain (otherwise it stays: no change when the image does not ask for one).
The shifts fade in over --ramp-mm from the bifurcation so the junction is not torn.

The shifted / rolled mesh is only a TARGET: shifting a branch against the others stretches the struts at the junction. The strut-length relaxation is done by step 09
(graph optimisation with strict edge-length loss + final projection, fallback to the 07 mesh). A position-based repair of the target (--phys-mode repair) or the full re-bend of
step 06 (--phys-mode project) is also computed here for diagnostics, but both were worse than step 09 (stretched edges / lost fit).
Acceptance of template_phase.obj (diagnostic) as before; the real gate (NCC better, stretch, folding, fallback to the 07 mesh) is in step 09.

  python src/08_global_phase_search.py --mesh stents_automatic/CASE/final/TPL/template_registered.obj --template-obj templates/TPL.obj \
      --template-dir templates_centerlines/TPL --image-dir stents_automatic/CASE/centerlines --out stents_automatic/CASE/phase
      [--stent-dir stents_automatic/CASE/stent_mask]   (only used to REPORT the F1 against the 05 mask before / after, never optimised)
Outputs in <out>/<template>/: phase_report.json (shift / roll per branch, NCC before / after, the NCC of the zero candidate and of the best), and ONLY if a branch moved
template_phase_target.obj = the shifted / rolled mesh (stretched at the junction: a TARGET, not a valid stent yet). Step 09 (--phase-dir) relaxes it under the strut-length
physics. template_phase.obj is a position-based repair of the target kept for diagnostics only (still has 1-3 % stretched edges, do not use it).
Circularity warning: NCC is the optimised quantity. Check with the 11 unrolled overlay and the F1 vs the 05 mask (not optimised here).
"""
import argparse
import importlib
import itertools
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

init = importlib.import_module("06_init_template_on_image")
reg = importlib.import_module("07_register_template_to_image")
_m = importlib.import_module("05_extract_stent_mask")   # ball / mad_sigma / grey_opening_box are defined there (first script that needs them)
ball, mad_sigma, grey_opening_box = _m.ball, _m.mad_sigma, _m.grey_opening_box
BRANCHES = ("trunk", "left", "right")


# ----------------------------------------------------------------------------- shared helpers
# Defined HERE (first script that needs them): unit / frames, VolSampler, build_evidence, blur_axes / Renderer / ncc. 09, 11, 071 import them from this file.
# (ball / mad_sigma / grey_opening_box are defined in 05_extract_stent_mask.py, where they first appear, and imported above.)
# unit / frames: twist-free frames along a centerline.
# VolSampler: trilinear sampling of a cropped volume at physical points.  build_evidence: top-hat CT evidence.  blur_axes / Renderer / ncc: the forward model (blurred mesh vs CT).
def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def frames(C):
    """Twist-free frames along a polyline C (M,3): T tangent, U, V normal vectors (parallel transport)."""
    Cs = ndi.gaussian_filter1d(C, 2.0, axis=0, mode="nearest")
    T = unit(np.gradient(Cs, axis=0))
    ref = np.array([0.0, 1.0, 0.0])                       # anterior-posterior axis as the angle origin
    u = unit(ref - (ref @ T[0]) * T[0])
    U = np.zeros_like(C)
    for i in range(len(C)):
        if i:
            a, b = T[i - 1], T[i]
            ax = np.cross(a, b)
            n = np.linalg.norm(ax)
            if n > 1e-8:
                ax /= n
                ang = np.arctan2(n, a @ b)
                u = u * np.cos(ang) + np.cross(ax, u) * np.sin(ang) + ax * (ax @ u) * (1 - np.cos(ang))
        u = unit(u - (u @ T[i]) * T[i])
        U[i] = u
    V = np.cross(T, U)
    return T, U, V










class VolSampler:
    """Trilinear sampling of a cropped volume at physical points (torch)."""

    def __init__(self, vol_zyx, sp, D, origin, off_xyz, device):
        self.t = torch.as_tensor(vol_zyx, dtype=torch.float32, device=device)[None, None]
        self.sp, self.D, self.o, self.off = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (sp, D, origin, off_xyz)]
        self.size = torch.as_tensor(vol_zyx.shape[::-1], dtype=torch.float32, device=device)

    def __call__(self, P):
        idx = ((P - self.o) @ self.D) / self.sp - self.off
        g = (2 * idx / (self.size - 1) - 1)[None, :, None, None, :]
        return F.grid_sample(self.t, g, mode="bilinear", padding_mode="border", align_corners=True).reshape(-1)


def blur_axes(vol, sig_vox_zyx):
    """Separable Gaussian blur of a (1,1,D,H,W) tensor with one sigma (in voxels) per axis z, y, x."""
    out = vol
    for dim, s in zip((2, 3, 4), sig_vox_zyx):
        if s < 0.25:
            continue
        r = int(np.ceil(3 * s))
        x = torch.arange(-r, r + 1, device=vol.device, dtype=vol.dtype)
        k = torch.exp(-x ** 2 / (2 * s ** 2))
        k = k / k.sum()
        shape = [1, 1, 1, 1, 1]
        shape[dim] = 2 * r + 1
        pad = [0] * 6
        pad[2 * (4 - dim)] = pad[2 * (4 - dim) + 1] = r
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(shape))
    return out


class Renderer:
    """Differentiable splat of mesh vertices on the CT grid (crop), then PSF blur."""

    def __init__(self, shape_zyx, sp, D, o, off_xyz, sig_mm_xyz, device):
        self.shape = tuple(int(v) for v in shape_zyx)
        self.sp, self.D, self.o, self.off = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (sp, D, o, off_xyz)]
        self.size = torch.as_tensor(self.shape[::-1], device=device)
        self.sig_vox_zyx = [float(s / p) for s, p in zip(sig_mm_xyz[::-1], np.asarray(sp)[::-1])]
        self.device = device

    def __call__(self, X):
        idx = ((X - self.o) @ self.D) / self.sp - self.off                      # continuous index (x, y, z) in the crop
        i0 = torch.floor(idx)
        f = idx - i0
        i0 = i0.long()
        nz, ny, nx = self.shape
        out = torch.zeros(nz * ny * nx, device=X.device)
        for dx, dy, dz in itertools.product((0, 1), repeat=3):
            ii = i0 + torch.tensor([dx, dy, dz], device=X.device)
            w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
            ok = ((ii >= 0) & (ii < self.size)).all(1)
            flat = ii[:, 2] * ny * nx + ii[:, 1] * nx + ii[:, 0]
            out = out.index_put((flat[ok],), w[ok], accumulate=True)
        return blur_axes(out.view(1, 1, nz, ny, nx), self.sig_vox_zyx)[0, 0]


def ncc(a, b, eps=1e-6):
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).mean() / (a.std() * b.std() + eps)


def build_evidence(hu, lum, sp_zyx, args, device):
    med, sig = mad_sigma(hu[lum])
    d_out = ndi.distance_transform_edt(~lum, sampling=sp_zyx)
    shell = lum | (d_out <= args.shell_mm)
    g = grey_opening_box(hu, args.bg_mm, sp_zyx, device)
    th = np.maximum(hu - g, 0.0)
    ref = max(float(np.percentile(th[shell], 99.5)), args.noise_k * max(sig, 10.0))
    bulky = ndi.binary_dilation(g > max(args.bulky_hu, med + 4 * sig), structure=ball(1.0, sp_zyx))
    E = ndi.gaussian_filter(th, sigma=args.ev_sigma_mm / sp_zyx) / ref
    E = np.clip(E, 0, 1.5) * ((d_out <= args.shell_mm + 2) & ~bulky)
    return E.astype(np.float32), dict(lumen_median_hu=med, lumen_sigma_hu=sig, strut_contrast_ref=ref)


class PhaseModel:
    """Vertices in the (arc, frame) coordinates of EACH patient branch. A shift / roll per branch gives a displacement field; the fields of the
    branches are blended with smooth distance weights (softmax over the distance to each centerline), so there is no label switch that would tear
    the mesh where trunk and limbs meet. The shift fades in over ramp_mm from the bifurcation."""

    def __init__(self, V, cl, ramp_mm, blend_mm, device):
        tt = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
        self.device = device
        self.X0 = tt(V)
        self.br = []
        dists = []
        for b in BRANCHES:
            C = cl[b]
            T, U, Vv = frames(C)
            dk, nn = cKDTree(C).query(V)
            rel = V - C[nn]
            a = (rel * T[nn]).sum(1)
            perp = rel - a[:, None] * T[nn]
            u, v = (perp * U[nn]).sum(1), (perp * Vv[nn]).sum(1)
            x = np.clip(nn / max(ramp_mm, 1e-6), 0, 1)
            self.br.append(dict(C=tt(C), T=tt(T), U=tt(U), V=tt(Vv), n=len(C), i=tt(nn.astype(np.float32)), a=tt(a), u=tt(u), v=tt(v),
                                ramp=tt(x * x * (3 - 2 * x))))
            dists.append(dk)
        dk = np.stack(dists, 1)
        w = np.exp(-(dk - dk.min(1, keepdims=True)) ** 2 / (2 * blend_mm ** 2))
        w = w / w.sum(1, keepdims=True)
        self.w = tt(w)                                                      # (V, 3) smooth branch weights
        self.vb = torch.as_tensor(w.argmax(1), device=device)               # dominant branch (used to pick the vertices that score a branch)
        self.base = [self._pos(k, 0.0, 0.0, None) for k in range(3)]

    def _pos(self, k, ds, dth, sel):
        B = self.br[k]
        s = slice(None) if sel is None else sel
        ip = torch.clamp(B["i"][s] + ds * B["ramp"][s], min=0, max=B["n"] - 1)
        lo = torch.floor(ip).long().clamp(max=B["n"] - 1)
        hi = torch.clamp(lo + 1, max=B["n"] - 1)
        fr = (ip - lo.float())[:, None]
        lerp = lambda A: A[lo] * (1 - fr) + A[hi] * fr
        C, T, U, Vv = lerp(B["C"]), lerp(B["T"]), lerp(B["U"]), lerp(B["V"])
        th = (dth * B["ramp"][s])[:, None]
        c, sn = torch.cos(th), torch.sin(th)
        u, v = B["u"][s][:, None], B["v"][s][:, None]
        return C + B["a"][s][:, None] * T + (u * c - v * sn) * U + (u * sn + v * c) * Vv

    def positions(self, ds, dth, sel=None):
        s = slice(None) if sel is None else sel
        X = self.X0[s].clone()
        for k in range(3):
            if float(ds[k]) == 0.0 and float(dth[k]) == 0.0:
                continue
            disp = self._pos(k, float(ds[k]), float(dth[k]), sel) - (self.base[k][s])
            X = X + self.w[s][:, k:k + 1] * disp
        return X


def dilate_zyx(mask_bool, radius_mm, sp_xyz, device):
    k = [int(2 * np.ceil(radius_mm / s) + 1) for s in sp_xyz[::-1]]
    p = [(kk - 1) // 2 for kk in k]
    return F.max_pool3d(mask_bool[None, None].float(), tuple(k), 1, tuple(p))[0, 0] > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True, help="registered mesh from 07 (template_registered.obj)")
    ap.add_argument("--template-obj", required=True)
    ap.add_argument("--template-dir", required=True, help="step 03 output of this template (centerlines.npz, for the bifurcation in the physics)")
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stent-dir", default=None, help="only to REPORT F1 against the 04 mask before / after")
    ap.add_argument("--cutoff", choices=["auto", "off"], default="auto")
    ap.add_argument("--max-shift-mm", type=float, default=8.0, help="search range along the vessel (about one strut period)")
    ap.add_argument("--max-roll-deg", type=float, default=30.0)
    ap.add_argument("--coarse-shift-mm", type=float, default=1.0)
    ap.add_argument("--coarse-roll-deg", type=float, default=6.0)
    ap.add_argument("--ramp-mm", type=float, default=25.0, help="the shift / roll fade in over this arc length from the bifurcation")
    ap.add_argument("--blend-mm", type=float, default=5.0, help="softmax width of the distance weights that blend the per-branch displacement fields")
    ap.add_argument("--min-gain", type=float, default=0.01, help="a branch only moves if its NCC rises by at least this")
    ap.add_argument("--accept-gain", type=float, default=0.005, help="the final mesh is only kept if the whole-mesh NCC rose by at least this")
    ap.add_argument("--max-render-vertices", type=int, default=60000)
    # evidence / forward model (same meaning as 09)
    ap.add_argument("--bg-mm", type=float, default=2.5)
    ap.add_argument("--shell-mm", type=float, default=6.0)
    ap.add_argument("--noise-k", type=float, default=5.0)
    ap.add_argument("--bulky-hu", type=float, default=500.0)
    ap.add_argument("--ev-sigma-mm", type=float, default=0.5)
    ap.add_argument("--psf-floor-mm", type=float, default=0.5)
    ap.add_argument("--psf-frac", type=float, default=0.45)
    ap.add_argument("--roi-mm", type=float, default=2.5)
    ap.add_argument("--phys-mode", choices=["repair", "project"], default="repair", help="repair = start from the shifted target and only project the edge lengths back (keeps the fit of 07); project = re-bend from the straight template with the full physics of 06")
    ap.add_argument("--repair-tol", type=float, default=0.02)
    ap.add_argument("--repair-iters", type=int, default=600)
    ap.add_argument("--repair-anchor", type=float, default=0.02, help="weak pull of the repair back to the shifted target (smaller = stricter strut lengths)")
    ap.add_argument("--control", action="store_true", help="DIAGNOSTIC: run the physics step on the unshifted 07 mesh and report its NCC (does the physics alone lose the fit?)")
    ap.add_argument("--phys-continuation", type=int, default=4)
    ap.add_argument("--phys-free-mm", type=float, default=15.0)
    ap.add_argument("--phys-stiff-mm", type=float, default=35.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = Path(args.template_obj).stem
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    d = Path(args.image_dir)
    img = sitk.ReadImage(str(d / "image_oriented.nii.gz"))
    sp, D, o = np.array(img.GetSpacing()), np.array(img.GetDirection()).reshape(3, 3), np.array(img.GetOrigin())
    hu_full = sitk.GetArrayFromImage(img).astype(np.float32)
    lum_full = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "mask_oriented.nii.gz"))) == 1

    tm = trimesh.load(args.template_obj, force="mesh", process=False)
    V0 = torch.as_tensor(np.asarray(tm.vertices), dtype=torch.float32, device=device)
    faces, edges_np = np.asarray(tm.faces), np.array(tm.edges_unique)
    edges = torch.as_tensor(edges_np, dtype=torch.long, device=device)
    L0 = (V0[edges[:, 0]] - V0[edges[:, 1]]).norm(dim=1)
    X0 = torch.as_tensor(np.asarray(trimesh.load(args.mesh, force="mesh", process=False).vertices), dtype=torch.float32, device=device)
    assert len(X0) == len(V0)
    Xn = X0.cpu().numpy()

    margin = args.max_shift_mm + 15
    lo_i = np.maximum(np.floor((((Xn.min(0) - margin) - o) @ D) / sp).astype(int), 0)
    hi_i = np.minimum(np.ceil((((Xn.max(0) + margin) - o) @ D) / sp).astype(int) + 1, np.array(img.GetSize()))
    a_, b_ = np.minimum(lo_i, hi_i), np.maximum(lo_i, hi_i)
    sl = (slice(a_[2], b_[2]), slice(a_[1], b_[1]), slice(a_[0], b_[0]))
    off = np.array([a_[0], a_[1], a_[2]], float)
    E, ev_info = build_evidence(hu_full[sl], lum_full[sl], sp[::-1], args, device)
    init.CUTOFF = args.cutoff
    excl, msg = init.cutoff_excluded(args.image_dir, sp, D, o, np.zeros(3), hu_full.shape)
    print(msg)
    W = np.ones(E.shape, np.float32) if excl is None else (~excl[sl]).astype(np.float32)
    Et = torch.as_tensor(E * W, device=device)
    rend = Renderer(E.shape, sp, D, o, off, np.maximum(args.psf_floor_mm, args.psf_frac * sp), device)

    cl = np.load(d / "centerlines.npz")
    pm = PhaseModel(Xn, cl, args.ramp_mm, args.blend_mm, device)
    zero = torch.zeros(3, device=device)

    gen = torch.Generator().manual_seed(0)

    def subset(k):
        idx = torch.nonzero(pm.vb == k).flatten()
        if len(idx) > args.max_render_vertices:
            idx = idx[torch.randperm(len(idx), generator=gen)[:args.max_render_vertices].to(device)]
        return idx

    ds = torch.zeros(3, device=device)
    dth = torch.zeros(3, device=device)
    report = dict(cutoff=msg, evidence_info=ev_info, branches={})

    @torch.no_grad()
    def search(k):
        idx = subset(k)
        if len(idx) < 3000:
            return None
        m0 = rend(pm.positions(ds, dth, idx))
        roi = dilate_zyx(m0 > 0.02 * m0.max(), args.max_shift_mm + args.roi_mm, sp, device) & torch.as_tensor(W > 0.5, device=device)

        def score(s_, t_):
            a1, b1 = ds.clone(), dth.clone()
            a1[k], b1[k] = s_, t_
            return float(ncc(rend(pm.positions(a1, b1, idx))[roi], Et[roi]))

        base = score(ds[k], dth[k])
        best = (base, float(ds[k]), float(dth[k]))
        cs = np.arange(-args.max_shift_mm, args.max_shift_mm + 1e-6, args.coarse_shift_mm)
        ct = np.deg2rad(np.arange(-args.max_roll_deg, args.max_roll_deg + 1e-6, args.coarse_roll_deg))
        grid = {}
        for s_ in cs:
            for t_ in ct:
                v = score(s_, t_)
                grid[(float(s_), float(t_))] = v
                if v > best[0]:
                    best = (v, float(s_), float(t_))
        c = best
        for s_ in np.arange(c[1] - args.coarse_shift_mm, c[1] + args.coarse_shift_mm + 1e-6, args.coarse_shift_mm / 4):
            for t_ in np.deg2rad(np.arange(np.rad2deg(c[2]) - args.coarse_roll_deg, np.rad2deg(c[2]) + args.coarse_roll_deg + 1e-6, args.coarse_roll_deg / 4)):
                v = score(s_, t_)
                if v > best[0]:
                    best = (v, float(s_), float(t_))
        gv = np.array(list(grid.values()))
        return dict(ncc_zero=base, ncc_best=best[0], shift_mm=best[1], roll_deg=float(np.rad2deg(best[2])), gain=best[0] - base,
                    coarse_grid_ncc_median=float(np.median(gv)), coarse_grid_ncc_p90=float(np.percentile(gv, 90)))

    for k, b in enumerate(BRANCHES):
        r = search(k)
        if r is None:
            print(f"{b:5s}: too few vertices, skipped")
            continue
        moved = r["gain"] >= args.min_gain
        r["applied"] = bool(moved)
        if moved:
            ds[k], dth[k] = r["shift_mm"], float(np.deg2rad(r["roll_deg"]))
        report["branches"][b] = r
        print(f"{b:5s}: NCC {r['ncc_zero']:.3f} -> {r['ncc_best']:.3f} (gain {r['gain']:+.3f}) at shift {r['shift_mm']:+.2f} mm, roll {r['roll_deg']:+.1f} deg  "
              f"{'APPLIED' if moved else 'kept (gain < %g)' % args.min_gain}")

    status = "no branch moved"
    X = X0.clone()
    stale = out_dir / "template_phase_target.obj"
    if stale.exists():
        stale.unlink()                      # a target from an earlier run must not be used when nothing moves now
    if bool((ds != 0).any() or (dth != 0).any()):
        target = pm.positions(ds, dth)
        tpl = init.load_cl(Path(args.template_dir) / "centerlines.npz")
        prior = reg.build_bend_prior(V0, 3.0, device)
        ov = dict(free_mm=args.phys_free_mm, stiff_mm=args.phys_stiff_mm, continuation=args.phys_continuation)
        ov.update(init.HARDER)
        def physics(T_):
            if args.phys_mode == "project":
                return init.project_bent(T_, V0, edges, tpl, device, prior=prior, **ov)
            return reg.repair_edges(T_, edges, L0, args.repair_tol, args.repair_iters, args.repair_anchor)
        init.save_mesh(out_dir / "template_phase_target.obj", target.cpu().numpy().astype(np.float64), faces)   # raw shifted / rolled target (stretched), for 09
        print(f"strut-length correction of the shifted / rolled target (mode {args.phys_mode}):")
        Xc = physics(target)
        with torch.no_grad():
            roi_all = None
            for k in range(3):
                idx = torch.nonzero(pm.vb == k).flatten()
                if len(idx) < 3000:
                    continue
                m0 = rend(X0[idx[:args.max_render_vertices]])
                r_ = dilate_zyx(m0 > 0.02 * m0.max(), args.max_shift_mm + args.roi_mm, sp, device)
                roi_all = r_ if roi_all is None else (roi_all | r_)
            roi_all &= torch.as_tensor(W > 0.5, device=device)
            n_before = float(ncc(rend(X0)[roi_all], Et[roi_all]))
            n_after = float(ncc(rend(Xc)[roi_all], Et[roi_all]))
            n_target = float(ncc(rend(target)[roi_all], Et[roi_all]))
            st_t = reg.edge_extremes(V0, target, edges)
        if args.control:
            Xk = physics(X0.clone())
            with torch.no_grad():
                n_ctrl = float(ncc(rend(Xk)[roi_all], Et[roi_all]))
            print(f"CONTROL: the same correction on the UNSHIFTED 07 mesh gives NCC {n_ctrl:.3f} (start {n_before:.3f})")
            report["ncc_control_unshifted"] = n_ctrl
        report.update(ncc_whole_before=n_before, ncc_whole_after=n_after, ncc_whole_raw_target=n_target, raw_target_edge_extremes=st_t)
        print(f"whole mesh NCC {n_before:.3f} -> raw shifted target {n_target:.3f} (worst strut stretch {st_t['max_ratio']:.2f}) -> after physics {n_after:.3f}")
        if n_after >= n_before + args.accept_gain:
            X, status = Xc, "accepted"
        else:
            status = "REVERTED: the physics-corrected mesh did not raise the whole-mesh NCC"
            print("GATE " + status)
    ext = reg.edge_extremes(V0, X, edges)
    move = (X - X0).norm(dim=1)
    report.update(status=status, shift_mm=[float(x) for x in ds], roll_deg=[float(np.rad2deg(float(x))) for x in dth], edge_extremes=ext,
                  flipped_triangle_fraction=reg.flipped_fraction(X0, X, faces),
                  movement_mm=dict(mean=float(move.mean()), p95=float(torch.quantile(move[:2000000], 0.95)), max=float(move.max())),
                  settings=vars(args), note="NCC is the optimised quantity; judge with the 11 overlay and the F1 vs the 05 mask (reported, not optimised)")
    print(f"result: {status}; movement mean {float(move.mean()):.2f} mm, max {float(move.max()):.2f} mm; edge stretch worst {ext['max_ratio']:.3f}")

    if args.stent_dir and not (Path(args.stent_dir) / "stent_struts.nii.gz").exists():
        print(f"NOTE: {Path(args.stent_dir) / 'stent_struts.nii.gz'} not found (run step 05 first if you want the F1 against the mask reported): skipping that report, the result is unaffected")
    elif args.stent_dir:
        from scipy.spatial import cKDTree as KD
        st = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(args.stent_dir) / "stent_struts.nii.gz"))) == 1
        if excl is not None:
            st &= ~excl
        idx = np.argwhere(st)
        P = o + (idx[:, ::-1] * sp) @ D.T
        P = P[KD(Xn[::4]).query(P)[0] <= args.max_shift_mm + 5.0]
        if len(P):
            tr = KD(P)
            for nm, Y in (("mask_before", X0), ("mask_after", X)):
                Yn = Y.cpu().numpy()
                p_, r_ = float((tr.query(Yn[::4])[0] <= 1.5).mean()), float((KD(Yn).query(P)[0] <= 1.5).mean())
                report[nm + "_F1@1.5mm"] = dict(precision=p_, recall=r_, f1=2 * p_ * r_ / max(p_ + r_, 1e-9))
            print(f"vs the 04 mask (reported, not optimised): F1@1.5 {report['mask_before_F1@1.5mm']['f1']:.3f} -> {report['mask_after_F1@1.5mm']['f1']:.3f}")
    init.save_mesh(out_dir / "template_phase.obj", X.cpu().numpy().astype(np.float64), faces)
    with open(out_dir / "phase_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
