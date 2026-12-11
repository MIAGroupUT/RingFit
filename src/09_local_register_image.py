"""
Step 09 (optional, after 07): LOCAL image-based registration of the registered mesh, physics-constrained, no stent-mask segmentation used.

Why: step 071 fits the mesh to the step-04 binary strut mask. A mask can be faulty, and in dense zones (docked limb extension overlapping the
stent, blooming) every vertex is already within 1 mm of "some" metal voxel, so a distance-to-mask loss is flat there and cannot tell a correct
placement from one that is a whole strut period off. Here the data term is the IMAGE itself:

  evidence   E = top-hat of the CT (HU minus a local grey opening, so lumen / bone / soft tissue are background) normalised by the scan's own
             strut contrast (P99.5 in the lumen shell). No threshold, no connected components, no mask.
  forward model (analysis by synthesis)  instead of de-blurring the CT (ill-posed) the MESH is blurred: the wire vertices are splatted
             (trilinear, differentiable) into a volume on the CT grid and convolved with the scan's PSF (anisotropic Gaussian from voxel / slice
             size). Loss = 1 - NCC(blurred model, E) in a tube around the mesh. Blooming is thereby modelled instead of removed.
  vertex term  mean E at the mesh vertices (sharpens the position on the ridge; image only).
  one-sided  CT metal of the docked extension (cutoff, marker.json from 04) is excluded from both terms; metal the template does not explain
             only enters through the NCC normalisation, it can not pull vertices.

Physics (same family as 06/07/071, so struts do not stretch): embedded deformation graph (coarse -> fine), strong edge-length preservation, straight-strut
(bend) prior, as-rigid-as-possible smoothness, a hard cap on how far a vertex may move from the 07 result (--max-move-mm), and a final edge-length
projection (--repair-tol, a safety net: it is checked and reported, the optimiser does not rely on it).

Identifiability gate (the important part): for every (branch, arc-length bin) the script measures how much more evidence the mesh has at its position than
the same vertices shifted +-3 mm along the vessel (a strut period). Where that difference is small the image can not tell the right place from a wrong
one: those vertices are frozen at the 07 position (gate 0); the gate rises smoothly to 1 where the evidence discriminates. The report lists the gate per
branch, a coloured ply (template_local_gate.ply, blue = free, red = frozen) is written. Do not claim accuracy in frozen zones.

Acceptance: the result is reverted to the 07 mesh if the image evidence at the free vertices or the NCC dropped.
Circularity warning: the optimised quantities (NCC, E at vertices) are also reported before / after; judge the result with the SHIFTED CONTROL
(discrimination before / after) and the unrolled overlay of 11, not with the optimised number alone.

  python src/09_local_register_image.py --mesh stents_automatic/CASE/final/TPL/template_registered.obj --template-obj templates/TPL.obj \
      --image-dir stents_automatic/CASE/centerlines --out stents_automatic/CASE/local [--stent-dir stents_automatic/CASE/stent_mask]
Outputs in <out>/<template>/: template_local.obj (same vertices / faces as the template), template_local_gate.ply, local_report.json,
template_local_qc.nii.gz (+ _qc_fine with --fine-qc).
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
ph = importlib.import_module("08_global_phase_search")   # shared helpers live in the first script that needs them
build_evidence, Renderer, ncc, VolSampler = ph.build_evidence, ph.Renderer, ph.ncc, ph.VolSampler
BRANCHES = ("trunk", "left", "right")


# ----------------------------------------------------------------------------- forward model






# ----------------------------------------------------------------------------- evidence from the image


# ----------------------------------------------------------------------------- identifiability gate
def vessel_frames(cl):
    allC = np.concatenate([cl[b] for b in BRANCHES])
    lab = np.concatenate([[k] * len(cl[b]) for k, b in enumerate(BRANCHES)])
    sidx = np.concatenate([np.arange(len(cl[b])) for b in BRANCHES])
    T = []
    for b in BRANCHES:
        C = ndi.gaussian_filter1d(cl[b], 2.0, axis=0, mode="nearest")
        t = np.gradient(C, axis=0)
        T.append(t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9))
    return allC, lab, sidx, np.concatenate(T)


@torch.no_grad()
def discrimination(X, E_s, W_s, vb, vs, Tv, args):
    """Per (branch, arc bin): evidence at the vertices minus evidence at the same vertices shifted +-shift mm along the vessel."""
    Tt = torch.as_tensor(Tv, dtype=torch.float32, device=X.device)
    w = (W_s(X) > 0.5).float()
    e0 = E_s(X)
    e1 = 0.5 * (E_s(X + args.shift_mm * Tt) + E_s(X - args.shift_mm * Tt))
    gate = np.zeros(len(X), np.float32)
    table = {}
    e0n, e1n, wn = e0.cpu().numpy(), e1.cpu().numpy(), w.cpu().numpy()
    for k, b in enumerate(BRANCHES):
        m = vb == k
        if m.sum() == 0:
            continue
        bins = (vs[m] // args.bin_mm).astype(int)
        nb = bins.max() + 1
        disc, cnt = np.zeros(nb), np.zeros(nb)       # disc = RELATIVE discrimination: (evidence at the mesh - evidence shifted) / evidence at the mesh
        for j in range(nb):
            q = (bins == j) & (wn[m] > 0.5)
            cnt[j] = q.sum()
            if cnt[j] >= args.min_bin_vertices:
                m0 = e0n[m][q].mean()
                disc[j] = (m0 - e1n[m][q].mean()) / max(m0, 0.05)
        gb = np.clip((disc - args.disc_lo) / (args.disc_hi - args.disc_lo), 0, 1) * (cnt >= args.min_bin_vertices)
        gb = ndi.gaussian_filter1d(gb, 0.7, mode="nearest") * (cnt >= args.min_bin_vertices)
        gate[m] = gb[bins]
        sel = wn[m] > 0.5
        table[b] = dict(vertices=int(m.sum()), mean_evidence=float(e0n[m][sel].mean()) if sel.any() else None,
                        discrimination=float((e0n[m][sel].mean() - e1n[m][sel].mean()) / max(e0n[m][sel].mean(), 0.05)) if sel.any() else None,
                        mean_gate=float(gate[m].mean()), frac_frozen=float((gate[m] < 0.05).mean()),
                        bin_discrimination=[round(float(x), 3) for x in disc], bin_gate=[round(float(x), 2) for x in gb])
    return gate, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True, help="registered mesh from 07 (template_registered.obj)")
    ap.add_argument("--template-obj", required=True, help="original template (rest strut lengths)")
    ap.add_argument("--image-dir", required=True, help="step 04 output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", choices=["local", "phase"], default="local",
                    help="phase: start from the stretched phase-shifted TARGET of step 08 (--mesh .../template_phase_target.obj): no freezing, vertices may move up to 3 mm, "
                         "more iterations; the strut-length physics relaxes the target. Needs --fallback-mesh.")
    ap.add_argument("--regional-weights", help="acceptance candidate: blend the fitted displacement into its fallback before evaluating the result")
    ap.add_argument("--phase-dir", default=None,
                    help="output dir of step 08. If <phase-dir>/<template>/template_phase_target.obj exists, 09 relaxes that target (preset phase, --mesh = the 07 mesh is the "
                         "fallback); if not (nothing moved), it fits the 07 mesh given with --mesh. So one command works in both cases.")
    ap.add_argument("--phase-loose", action="store_true", help="with --preset phase: the looser strut-length settings (better fit, 0.2-0.8 %% of edges > 1.2x instead of 0.01-0.2 %%)")
    ap.add_argument("--fallback-mesh", default=None, help="the 06 mesh: returned unchanged if the result is not better than it, or too stretched / folded")
    ap.add_argument("--max-stretch-frac", type=float, default=0.01, help="fallback gate: fraction of edges > 1.2x the rest length")
    ap.add_argument("--max-flipped", type=float, default=0.05, help="fallback gate: fraction of flipped triangles vs the start")
    ap.add_argument("--stent-dir", default=None, help="optional: step 05 output, only used to REPORT precision / recall against the mask (not optimised)")
    ap.add_argument("--cutoff", choices=["auto", "off"], default="auto")
    # evidence
    ap.add_argument("--bg-mm", type=float, default=2.5)
    ap.add_argument("--shell-mm", type=float, default=6.0)
    ap.add_argument("--noise-k", type=float, default=5.0)
    ap.add_argument("--bulky-hu", type=float, default=500.0)
    ap.add_argument("--ev-sigma-mm", type=float, default=0.5)
    # forward model
    ap.add_argument("--psf-floor-mm", type=float, default=0.5, help="smallest PSF sigma per axis")
    ap.add_argument("--psf-frac", type=float, default=0.45, help="PSF sigma = max(floor, frac x voxel size) per axis (thick slices blur more along z)")
    ap.add_argument("--roi-mm", type=float, default=2.5, help="tube around the start mesh in which the NCC is computed")
    ap.add_argument("--w-ncc", type=float, default=10.0)
    ap.add_argument("--w-ev", type=float, default=10.0)
    # gate
    ap.add_argument("--shift-mm", type=float, default=2.0, help="control shift along the vessel")
    ap.add_argument("--bin-mm", type=float, default=8.0)
    ap.add_argument("--min-bin-vertices", type=int, default=300)
    ap.add_argument("--disc-lo", type=float, default=0.05, help="RELATIVE discrimination (evidence loss when shifted, as a fraction of the evidence) below this = frozen")
    ap.add_argument("--disc-hi", type=float, default=0.20, help="discrimination above this = fully free")
    ap.add_argument("--max-move-mm", type=float, default=1.5, help="a free vertex may move at most this far from the 06 result")
    ap.add_argument("--w-move", type=float, default=200.0)
    ap.add_argument("--w-hold", type=float, default=100.0, help="pull of frozen vertices to their 06 position")
    # physics / optimiser
    ap.add_argument("--node-mm", type=float, nargs="+", default=[2.0, 1.2])
    ap.add_argument("--iters", type=int, nargs="+", default=[100, 120])
    ap.add_argument("--lr-t", type=float, default=0.1)
    ap.add_argument("--lr-r", type=float, default=0.01)
    ap.add_argument("--w-iso", type=float, default=500.0, help="edge-length preservation (quadratic, x stage number)")
    ap.add_argument("--w-smooth", type=float, default=2.0)
    ap.add_argument("--w-bend", type=float, default=20.0)
    ap.add_argument("--repair-tol", type=float, default=0.01)
    ap.add_argument("--repair-iters", type=int, default=300)
    ap.add_argument("--repair-anchor", type=float, default=0.02, help="weak pull of the final edge-length projection back to the fit (smaller = stricter struts)")
    ap.add_argument("--accept-ev-drop", type=float, default=0.002)
    ap.add_argument("--fine-qc", action="store_true")
    ap.add_argument("--qc-step-mm", type=float, default=0.4)
    ap.add_argument("--qc-spacing-mm", type=float, default=0.4)
    args = ap.parse_args()
    if args.phase_dir:
        tgt = Path(args.phase_dir) / Path(args.template_obj).stem / "template_phase_target.obj"
        if tgt.exists():
            print(f"08 target found ({tgt}): relaxing it under the strut-length physics, the 07 mesh ({args.mesh}) is the fallback")
            args.fallback_mesh, args.mesh, args.preset = args.mesh, str(tgt), "phase"
        else:
            print(f"no 08 target in {args.phase_dir} (no branch was moved): plain local fit of the 07 mesh")
    if args.preset == "phase":
        assert args.fallback_mesh, "--preset phase needs --fallback-mesh (the 07 mesh)"
        args.max_move_mm, args.disc_lo, args.disc_hi, args.iters = 3.0, -1.0, -0.5, [200, 250]
        if not args.phase_loose:
            args.w_iso, args.repair_iters, args.repair_anchor = 1500.0, 2000, 0.002      # strict struts (default); --phase-loose keeps the plain local-stage settings
    assert len(args.node_mm) == len(args.iters)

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

    # crop around the mesh
    lo_i = np.maximum(np.floor((((Xn.min(0) - 15) - o) @ D) / sp).astype(int), 0)
    hi_i = np.minimum(np.ceil((((Xn.max(0) + 15) - o) @ D) / sp).astype(int) + 1, np.array(img.GetSize()))
    a, b = np.minimum(lo_i, hi_i), np.maximum(lo_i, hi_i)
    sl = (slice(a[2], b[2]), slice(a[1], b[1]), slice(a[0], b[0]))
    off = np.array([a[0], a[1], a[2]], float)
    E, ev_info = build_evidence(hu_full[sl], lum_full[sl], sp[::-1], args, device)
    print(f"evidence: strut contrast reference {ev_info['strut_contrast_ref']:.0f} HU, crop {E.shape}")

    # one-sided: the extension (cutoff) is excluded
    init.CUTOFF = args.cutoff
    excl, msg = init.cutoff_excluded(args.image_dir, sp, D, o, np.zeros(3), hu_full.shape)
    print(msg)
    W = np.ones(E.shape, np.float32) if excl is None else (~excl[sl]).astype(np.float32)
    E_s = VolSampler(E, sp, D, o, off, device)
    W_s = VolSampler(W, sp, D, o, off, device)

    # gate
    cl = np.load(d / "centerlines.npz")
    allC, lab, sidx, Tall = vessel_frames(cl)
    _, nn = cKDTree(allC).query(Xn)
    vb, vs, Tv = lab[nn], sidx[nn], Tall[nn]
    gate_np, gate_tab = discrimination(X0, E_s, W_s, vb, vs, Tv, args)
    gate = torch.as_tensor(gate_np, device=device)
    print("identifiability gate (evidence at the mesh minus evidence of the mesh shifted +-%g mm; frozen = cannot be told apart):" % args.shift_mm)
    for k, v in gate_tab.items():
        print(f"   {k:5s} vertices {v['vertices']:7d}  evidence {v['mean_evidence']:.3f}  rel. discrimination {v['discrimination']:+.3f}  "
              f"mean gate {v['mean_gate']:.2f}  frozen {100 * v['frac_frozen']:.0f} %")

    # forward model
    sig_mm = np.maximum(args.psf_floor_mm, args.psf_frac * sp)
    rend = Renderer(E.shape, sp, D, o, off, sig_mm, device)
    Et = torch.as_tensor(E, device=device)
    with torch.no_grad():
        m0 = rend(X0)
        roi = F.max_pool3d((m0 > 0.02 * m0.max())[None, None].float(), 2 * int(np.ceil(args.roi_mm / sp.min())) + 1, 1,
                           int(np.ceil(args.roi_mm / sp.min())))[0, 0] > 0
        roi &= torch.as_tensor(W > 0.5, device=device)
        print(f"forward model: PSF sigma {sig_mm.round(2)} mm (x,y,z), NCC region {int(roi.sum())} voxels, NCC at the start {float(ncc(m0[roi], Et[roi])):.3f}")

    def score(X):
        with torch.no_grad():
            wv = (W_s(X) > 0.5).float()
            free = (gate > 0.5).float() * wv
            ev_all = float((E_s(X) * wv).sum() / wv.sum().clamp_min(1))
            ev_free = float((E_s(X) * free).sum() / free.sum().clamp_min(1))
            Tt = torch.as_tensor(Tv, dtype=torch.float32, device=device)
            e1 = 0.5 * (E_s(X + args.shift_mm * Tt) + E_s(X - args.shift_mm * Tt))
            m0_ = float((E_s(X) * wv).sum() / wv.sum().clamp_min(1))
            disc = float(((E_s(X) - e1) * wv).sum() / wv.sum().clamp_min(1)) / max(m0_, 0.05)
            n = float(ncc(rend(X)[roi], Et[roi]))
        return dict(evidence_all=ev_all, evidence_free=ev_free, discrimination=disc, ncc=n)

    before = score(X0)
    print("before: " + "  ".join(f"{k} {v:.3f}" for k, v in before.items()))

    prior = reg.build_bend_prior(V0, 3.0, device)
    e0, e1 = edges[:, 0], edges[:, 1]
    allowed = (gate * args.max_move_mm)[:, None]
    hold = (gate < 0.05).float()
    gen = torch.Generator().manual_seed(0)
    sub_p = torch.randperm(len(V0), generator=gen)[:80000].to(device)
    X = X0.clone()
    Xstart = X0.clone()
    for si, (node_mm, iters) in enumerate(zip(args.node_mm, args.iters)):
        Ps = X.detach()
        G, gi, gw, pairs = reg.build_graph(Ps, node_mm)
        print(f"stage {si + 1}/{len(args.node_mm)}: {len(G)} graph nodes (~{node_mm:g} mm)")
        t = torch.zeros(len(G), 3, device=device, requires_grad=True)
        r = torch.zeros(len(G), 3, device=device, requires_grad=True)
        opt = torch.optim.Adam([{"params": [t], "lr": args.lr_t}, {"params": [r], "lr": args.lr_r}])
        w_iso = args.w_iso * (1 + si)
        for it in range(iters):
            opt.zero_grad()
            Xd, R = reg.deform(Ps, G, gi, gw, t, r)
            l_ncc = 1 - ncc(rend(Xd)[roi], Et[roi])
            xs = Xd[sub_p]
            l_ev = -(E_s(xs) * (W_s(xs) > 0.5).float()).mean()
            ratio = 1.0 + ((Xd[e0] - Xd[e1]).norm(dim=1) - L0) / L0.clamp_min(init.EDGE_FLOOR_MM)
            l_iso = (ratio - 1).pow(2).mean()
            Gi, Gj = G[pairs[:, 0]], G[pairs[:, 1]]
            res = (R[pairs[:, 0]] @ (Gj - Gi)[..., None])[..., 0] + Gi + t[pairs[:, 0]] - (Gj + t[pairs[:, 1]])
            l_smooth = (res ** 2).sum(1).mean()
            disp = Xd - Xstart
            l_move = torch.relu(disp.norm(dim=1, keepdim=True) - allowed).pow(2).mean()
            l_hold = (hold * disp.pow(2).sum(1)).mean()
            loss = args.w_ncc * l_ncc + args.w_ev * l_ev + w_iso * l_iso + args.w_smooth * l_smooth + args.w_move * l_move + args.w_hold * l_hold
            if len(prior["idx"]) and args.w_bend > 0:
                loss = loss + args.w_bend * torch.relu(reg.bend_sin(Xd, prior) - prior["sin0"]).pow(2).mean()
            loss.backward()
            opt.step()
            if it in (0, iters - 1):
                print(f"   it {it:3d}  1-NCC {l_ncc.item():.4f}  evidence {-l_ev.item():.4f}  iso {l_iso.item():.6f}  move {l_move.item():.5f}")
        with torch.no_grad():
            X = reg.deform(Ps, G, gi, gw, t, r)[0]
    if args.repair_iters > 0 and args.repair_tol > 0:
        ext_pre = reg.edge_extremes(V0, X, edges)
        X = reg.repair_edges(X, edges, L0, args.repair_tol, args.repair_iters, args.repair_anchor)
    else:
        ext_pre = None

    after = score(X)
    Xfb = None
    if args.fallback_mesh:
        Xfb = torch.as_tensor(np.asarray(trimesh.load(args.fallback_mesh, force="mesh", process=False).vertices), dtype=torch.float32, device=device)
        if args.regional_weights:
            weights = np.load(args.regional_weights)
            if weights.shape != (len(X),) or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
                raise ValueError("Invalid regional displacement weights")
            X = torch.lerp(Xfb, X, torch.as_tensor(weights[:,None], dtype=X.dtype, device=device))
            X = reg.repair_edges(X, edges, L0, args.repair_tol, args.repair_iters, args.repair_anchor,
                                 movable=torch.as_tensor(weights > 0, device=device))
            # Search the feasible part of the proposed update. Interpolation is
            # rechecked against the same physical constraints as the full step.
            full = X
            best_ncc = -float("inf")
            X = Xfb
            maximum = float((full-Xfb).norm(dim=1).max())
            fraction = 1.
            while maximum*fraction >= min(sp)/2:
                trial = torch.lerp(Xfb, full, fraction)
                limits = reg.edge_extremes(V0, trial, edges)
                if limits["frac_gt_1p2"] <= args.max_stretch_frac and reg.flipped_fraction(Xfb, trial, faces) <= args.max_flipped:
                    quality = score(trial)["ncc"]
                    if quality > best_ncc:
                        X, best_ncc = trial, quality
                fraction *= 0.5
            after = score(X)
        fb = score(Xfb)
        print("fallback (06 mesh) scores: " + "  ".join(f"{k} {v:.3f}" for k, v in fb.items()))
    print("after:  " + "  ".join(f"{k} {v:.3f}" for k, v in after.items()))
    status = "accepted"
    if Xfb is not None:
        e_ = reg.edge_extremes(V0, X, edges)
        fl_ = reg.flipped_fraction(Xfb, X, faces)
        if after["ncc"] < fb["ncc"] + 0.005:
            status = "REVERTED to the 06 mesh: NCC not better than the 06 mesh"
        elif e_["frac_gt_1p2"] > args.max_stretch_frac or fl_ > args.max_flipped:
            status = f"REVERTED to the 07 mesh: strut stretch (>1.2x {e_['frac_gt_1p2']:.4f}) or folding ({fl_:.3f}) too high"
        if status != "accepted":
            print("GATE " + status)
            X0 = Xfb.clone()
            X = Xfb.clone()
            after = fb
    elif after["evidence_free"] < before["evidence_free"] - args.accept_ev_drop or after["ncc"] < before["ncc"] - 1e-3:
        status = "REVERTED: image evidence / NCC did not improve at the free vertices"
        print("GATE " + status)
        X = X0.clone()
        after = score(X)
    if Xfb is not None:                      # report everything relative to the 07 mesh, not to the stretched target
        X0, before = Xfb.clone(), fb
    ext = reg.edge_extremes(V0, X, edges)
    flip = reg.flipped_fraction(X0, X, faces)
    move = (X - X0).norm(dim=1)
    print(f"edge stretch: worst ratio {ext['max_ratio']:.3f}, edges > 1.2x {ext['frac_gt_1p2']:.5f}; flipped triangles {flip:.4f}; "
          f"movement mean {float(move.mean()):.2f} mm, 95% {float(torch.quantile(move[:2000000], 0.95)):.2f} mm, max {float(move.max()):.2f} mm; "
          f"frozen vertices {100 * float((gate < 0.05).float().mean()):.0f} %")
    report = dict(status=status, before=before, after=after, evidence_info=ev_info, cutoff=msg, gate=gate_tab, edge_extremes_after=ext,
                  edge_extremes_before_repair=ext_pre, flipped_triangle_fraction=flip,
                  movement_mm=dict(mean=float(move.mean()), p95=float(torch.quantile(move[:2000000], 0.95)), max=float(move.max())),
                  frozen_fraction=float((gate < 0.05).float().mean()), settings=vars(args),
                  note="NCC / evidence are the optimised quantities: judge by the discrimination (shifted control) and the 11 overlay, not by them alone.")

    if args.stent_dir and not (Path(args.stent_dir) / "stent_struts.nii.gz").exists():
        print(f"NOTE: {Path(args.stent_dir) / 'stent_struts.nii.gz'} not found (run step 05 first if you want the F1 against the mask reported): skipping that report, the result is unaffected")
    elif args.stent_dir:   # report only, never optimised
        st = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(args.stent_dir) / "stent_struts.nii.gz"))) == 1
        if excl is not None:
            st &= ~excl
        idx = np.argwhere(st)
        P = o + (idx[:, ::-1] * sp) @ D.T
        P = P[cKDTree(Xn[::4]).query(P)[0] <= 5.0]
        if len(P):
            tr = cKDTree(P)
            for nm, Y in (("mask_before", X0), ("mask_after", X)):
                dp = tr.query(Y.cpu().numpy()[::4])[0]
                dr = cKDTree(Y.cpu().numpy()).query(P)[0]
                p_, r_ = float((dp <= 1.5).mean()), float((dr <= 1.5).mean())
                report[nm + "_F1@1.5mm"] = dict(precision=p_, recall=r_, f1=2 * p_ * r_ / max(p_ + r_, 1e-9))
            print(f"vs the 04 mask (reported, not optimised): F1@1.5 {report['mask_before_F1@1.5mm']['f1']:.3f} -> {report['mask_after_F1@1.5mm']['f1']:.3f}")

    init.save_mesh(out_dir / "template_local.obj", X.cpu().numpy().astype(np.float64), faces)
    col = np.zeros((len(X0), 4), np.uint8)
    col[:, 3] = 255
    col[:, 0] = (255 * (1 - gate_np)).astype(np.uint8)
    col[:, 2] = (255 * gate_np).astype(np.uint8)
    trimesh.Trimesh(X.cpu().numpy(), faces, vertex_colors=col, process=False).export(out_dir / "template_local_gate.ply")
    Pq = init.edge_points(X, edges_np, args.qc_step_mm)
    ijk = np.round(((Pq.cpu().numpy() - o) @ D) / sp).astype(int)
    size = np.array(img.GetSize())
    ok = ((ijk >= 0) & (ijk < size)).all(1)
    vol = np.zeros(size[::-1], np.uint8)
    vol[ijk[ok, 2], ijk[ok, 1], ijk[ok, 0]] = 1
    qc = sitk.GetImageFromArray(vol)
    qc.CopyInformation(img)
    sitk.WriteImage(qc, str(out_dir / "template_local_qc.nii.gz"))
    if args.fine_qc:
        fine = init.fine_qc_image(Pq, args.qc_spacing_mm, init.fine_bounds([Pq]))
        sitk.WriteImage(fine, str(out_dir / "template_local_qc_fine.nii.gz"))
        sitk.WriteImage(sitk.Resample(img, fine, sitk.Transform(), sitk.sitkLinear, -1000.0, sitk.sitkInt16), str(out_dir / "image_fine_for_qc_local.nii.gz"))
    with open(out_dir / "local_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
