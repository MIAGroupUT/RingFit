"""
Final registration: refine the initial template placement (step 06) onto the CT, on the GPU (torch).

The HIGH-RES template vertices are deformed directly (nothing is voxelized for the result). The deformation is an
embedded deformation graph: ~one node per --node-mm of strut, each node with its own rotation + translation, vertices
skinned to their nearest nodes. Optimised coarse to fine with Adam: the graph gets finer from stage to stage (8 -> 2 mm), the metal map sharper.

Terms
  metal     struts should sit on bright metal voxels (soft metal evidence from the CT, blurred coarse -> fine)
  lumen     struts must not leave the lumen (signed distance of the nnU-Net lumen) and not sit deep inside it
  isometry  every mesh edge keeps its ORIGINAL template length (struts are inextensible; angles may change)
  bend      struts are straight between corners: the angle along a straight run must not grow (corners stay free hinges)
  smooth    neighbouring graph nodes move consistently (as-rigid-as-possible): no tearing, no folding
  reverse   (small, robust) unexplained CT metal near the template pulls the nearest template vertices towards it;
            metal further than --metal-roi-mm from the template (docked limbs, extensions) is ignored
  anchor    (tiny) stay close to the initialisation
  repair    (last step) every edge is pulled back to within +-5% of its original length, so no strut stays stretched like a cut

If step 06 was unsure about left/right, both limb assignments are registered and the better final score is kept.

Inputs
  --init-dir      output root of step 06 (<init-dir>/<template>/template_bent.obj [, template_bent_alt.obj])
  --image-dir     output of step 04 (image_oriented.nii.gz, mask_oriented.nii.gz)
  --obj           the ORIGINAL template (rest edge lengths) and --template-dir (its centerlines, for region statistics)

Outputs in <out>/<template>/ (a separate folder, e.g. ..._final, next to the ..._init folder of step 06):
  template_registered.obj            final high-res template in the image's upright LPS coordinates
  template_registered_qc.nii.gz      the stent as a label volume on the image grid (default), for overlay on image_oriented.nii.gz
  template_registered_alt.obj / _alt_qc.nii.gz   the other limb assignment (only if both were registered)
  template_registered_qc_fine.nii.gz (+ _alt) + image_fine_for_qc_registered.nii.gz   (only with --fine-qc) fine grid overlay + matching image
  registration_report.json           metrics before/after, edge-length statistics, flipped triangles, chosen result
  registration_nodes.npz             graph nodes, rotations, translations of every stage (reproducible deformation)
  template_registered_distortion.ply the registered mesh coloured by local distortion (blue rigid ... red >= 1.5x edge length)
"""
import argparse
import os
import importlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

init = importlib.import_module("06_init_template_on_image")  # module names starting with a digit cannot be imported with "from"
BRANCHES = init.BRANCHES
GATE_REF = 0.3  # set from --metal-gate-ref in main

# ----------------------------------------------------------------------------- default paths (edit for quick runs)
IMAGE_DIR = "../RESULTS/example_scan/centerlines"
from project_paths import TEMPLATE_DIR as TEMPLATE_LIBRARY, TEMPLATE_CENTERLINES_DIR

TEMPLATE_OBJ = str(TEMPLATE_LIBRARY / "gore_RLT_26.obj")
TEMPLATE_DIR = str(TEMPLATE_CENTERLINES_DIR / "gore_RLT_26")
INIT_DIR = "../RESULTS/example_scan/init"
FINAL_DIR = "../RESULTS/example_scan/final"


# ----------------------------------------------------------------------------- image fields
def gaussian_blur(vol, sigma_mm, spacing_xyz):
    """Separable anisotropic Gaussian blur of a (1,1,D,H,W) tensor."""
    out = vol
    for dim, sp in zip((2, 3, 4), spacing_xyz[::-1]):  # D,H,W <-> z,y,x
        s = sigma_mm / sp
        if s < 0.3:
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


class Fields:
    """Everything the registration samples from the image, on the GPU."""

    def __init__(self, vols, device):
        self.vols, self.device = vols, device
        sp_zyx = vols.sp[::-1]
        lum = vols.allowed_c          # contrast lumen + the neighbourhood of visible metal (--allow-metal-mm)
        d_out = ndi.distance_transform_edt(~lum, sampling=sp_zyx)   # CPU, once
        d_in = ndi.distance_transform_edt(lum, sampling=sp_zyx)
        self.phi = torch.as_tensor((d_out - d_in).astype(np.float32), device=device)[None, None]  # mm, >0 outside the lumen
        self.metal_raw = ((vols.hu - vols.lo) / (vols.hi - vols.lo)).clamp(0, 1)
        self._cache = {}

        # CT metal voxels in/near the lumen, for the reverse term and the coverage score
        zone = (self.phi < 3.0) & (self.metal_raw > 0.5)
        ijk = torch.nonzero(zone[0, 0]).flip(1).float()                # (n,3) x,y,z in the crop
        D = torch.as_tensor(vols.D, dtype=torch.float32, device=device)
        sp = torch.as_tensor(vols.sp, dtype=torch.float32, device=device)
        off = torch.as_tensor(vols.off_xyz, dtype=torch.float32, device=device)
        o = torch.as_tensor(vols.origin, dtype=torch.float32, device=device)
        pts = o + ((ijk + off) * sp) @ D.T
        g = torch.Generator().manual_seed(0)
        keep = torch.randperm(len(pts), generator=g)[:8000].to(device)
        self.metal_pts_all = pts[keep]
        self.metal_pts = self.metal_pts_all
        print(f"CT metal points near the lumen: {len(pts)} (using {len(self.metal_pts_all)})")

    @torch.no_grad()
    def roi_mask(self, P0, radius_mm, n_ref=60_000, chunk=500):
        g = torch.Generator().manual_seed(3)
        ref = P0[torch.randperm(len(P0), generator=g)[:n_ref].to(P0.device)]
        d = torch.cat([torch.cdist(self.metal_pts_all[i:i + chunk], ref).min(1).values for i in range(0, len(self.metal_pts_all), chunk)])
        return d <= radius_mm

    @torch.no_grad()
    def restrict_metal_to(self, P0, radius_mm, n_ref=60_000, chunk=500):
        """The template may be only part of the device in the patient (a modular main body: the docked contralateral limb and
        iliac extensions are separate stents). Keep only the CT metal within radius_mm of the initial template; metal further
        away is not something this template can explain, so it must neither pull on it nor count against the score."""
        g = torch.Generator().manual_seed(3)
        ref = P0[torch.randperm(len(P0), generator=g)[:n_ref].to(P0.device)]
        d = torch.cat([torch.cdist(self.metal_pts_all[i:i + chunk], ref).min(1).values for i in range(0, len(self.metal_pts_all), chunk)])
        self.metal_pts = self.metal_pts_all[d <= radius_mm]
        print(f"  CT metal within {radius_mm:g} mm of the template: {len(self.metal_pts)} of {len(self.metal_pts_all)} "
              f"(the rest is not part of this template)")

    def metal(self, sigma_mm):
        key = round(sigma_mm, 3)
        if key not in self._cache:
            self._cache[key] = gaussian_blur(self.metal_raw, sigma_mm, self.vols.sp)
        return self._cache[key]

    def sample(self, vol, X):
        return self.vols.sample(vol, X)


# ----------------------------------------------------------------------------- deformation graph
@torch.no_grad()
def build_graph(P0, node_mm, k_skin=6, k_graph=8, seed=0, chunk=20_000):
    g = torch.Generator().manual_seed(seed)
    sub = P0[torch.randperm(len(P0), generator=g)[:80_000].to(P0.device)]
    nodes = [0]
    mind = (sub - sub[0]).norm(dim=1)
    while True:
        j = int(mind.argmax())
        if float(mind[j]) < node_mm:
            break
        nodes.append(j)
        mind = torch.minimum(mind, (sub - sub[j]).norm(dim=1))
    G = sub[nodes]
    idx, w = [], []
    for s in range(0, len(P0), chunk):
        d, i = torch.cdist(P0[s:s + chunk], G).topk(k_skin, largest=False)
        ww = torch.exp(-d ** 2 / (2 * node_mm ** 2))
        idx.append(i)
        w.append(ww / ww.sum(1, keepdim=True).clamp_min(1e-9))
    nb = torch.cdist(G, G).topk(min(k_graph + 1, len(G)), largest=False).indices[:, 1:]
    pairs = torch.stack([torch.arange(len(G), device=G.device).repeat_interleave(nb.shape[1]), nb.reshape(-1)], 1)
    return G, torch.cat(idx), torch.cat(w), pairs


def rodrigues(r):
    th = torch.sqrt((r ** 2).sum(1, keepdim=True) + 1e-12)
    k = r / th
    K = torch.zeros(len(r), 3, 3, device=r.device, dtype=r.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    I = torch.eye(3, device=r.device, dtype=r.dtype).expand(len(r), 3, 3)
    th = th[:, :, None]
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def deform(P0, G, idx, w, t, rvec):
    R = rodrigues(rvec)
    Rk = R[idx]                                          # (V,k,3,3)
    rel = P0[:, None, :] - G[idx]                        # (V,k,3)
    pos = torch.einsum("vkij,vkj->vki", Rk, rel) + G[idx] + t[idx]
    return (pos * w[..., None]).sum(1), R


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(X, flds, vols, chunk=500):
    m = flds.sample(vols.metal, X)                       # same definition as the step-03 score
    phi = flds.sample(flds.phi, X)
    if len(flds.metal_pts):
        near = torch.cat([(torch.cdist(flds.metal_pts[s:s + chunk], X).min(1).values) for s in range(0, len(flds.metal_pts), chunk)])
    else:
        near = torch.full((1,), 1e9, device=X.device)
    gate = (m / GATE_REF).clamp(0, 1) if GATE_REF > 0 else torch.zeros_like(m)       # the same metal gating as in the loss
    out = dict(metal_evidence=float(m.mean()), frac_on_metal=float((m > 0.3).float().mean()),
               lumen_outside_mm=float((phi.clamp_min(0) * (1 - gate)).mean()), frac_outside_lumen=float(((phi > 0.5) & (gate < 0.5)).float().mean()),
               metal_coverage_2mm=float((near < 2.0).float().mean()))
    out["score"] = out["metal_evidence"] + out["metal_coverage_2mm"] - 0.5 * out["lumen_outside_mm"]
    return out


@torch.no_grad()
def local_rigidity(V, X, edges, per_vertex=False):
    """Per-vertex local distortion w.r.t. the ORIGINAL template, independent of any rasterisation: for every vertex the best
    rigid rotation of its 1-ring (Kabsch) and the remaining residual, relative to the mean incident edge length.
    ~0 = the neighbourhood moved rigidly (straight struts stay straight); large = wobble / stretch / folding."""
    e0, e1 = edges[:, 0], edges[:, 1]
    dp, dx = V[e1] - V[e0], X[e1] - X[e0]
    H = dp[:, :, None] * dx[:, None, :]
    n = len(V)
    Hs = torch.zeros(n, 3, 3, device=V.device).index_add_(0, e0, H).index_add_(0, e1, H)
    deg = torch.zeros(n, device=V.device).index_add_(0, e0, torch.ones(len(e0), device=V.device)).index_add_(0, e1, torch.ones(len(e0), device=V.device))
    U, _, Vh = torch.linalg.svd(Hs)
    Vm = Vh.transpose(1, 2)
    d = torch.sign(torch.det(Vm @ U.transpose(1, 2)))
    Dm = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], 1))
    R = Vm @ Dm @ U.transpose(1, 2)                     # rotates the original 1-ring onto the deformed one
    res0 = ((dx - (R[e0] @ dp[..., None])[..., 0]) ** 2).sum(1)
    res1 = ((dx - (R[e1] @ dp[..., None])[..., 0]) ** 2).sum(1)
    res = torch.zeros(n, device=V.device).index_add_(0, e0, res0).index_add_(0, e1, res1)
    ln = dp.norm(dim=1)
    mean_len = torch.zeros(n, device=V.device).index_add_(0, e0, ln).index_add_(0, e1, ln) / deg.clamp_min(1)
    rel = torch.sqrt(res / deg.clamp_min(1)) / mean_len.clamp_min(1e-6)
    rel_all = torch.nan_to_num(rel, nan=0.0) * (deg >= 2)
    if per_vertex:
        return rel_all
    rel = rel_all[deg >= 2]
    q = torch.quantile(rel[:2_000_000], torch.tensor([0.5, 0.95, 0.99], device=V.device))
    return dict(median=float(q[0]), p95=float(q[1]), p99=float(q[2]))


@torch.no_grad()
def edge_extremes(V, X, edges):
    """Worst-case strut stretch: the edge-length ratio bent/original, as maximum and as fractions of badly stretched edges."""
    l0 = (V[edges[:, 0]] - V[edges[:, 1]]).norm(dim=1)
    r = 1.0 + ((X[edges[:, 0]] - X[edges[:, 1]]).norm(dim=1) - l0) / l0.clamp_min(init.EDGE_FLOOR_MM)
    return dict(max_ratio=float(r.max()), frac_gt_1p2=float((r > 1.2).float().mean()), frac_gt_1p5=float((r > 1.5).float().mean()),
                frac_lt_0p8=float((r < 0.8).float().mean()))


@torch.no_grad()
def repair_edges(X, edges, L0, tol, iters, anchor=0.02, movable=None):
    """Final strut-length repair. The optimisation only penalises edge-length errors softly, so a few edges can stay badly
    stretched (a strut that is far too long behaves like a cut). Jacobi projection: every edge is pulled back to within
    (1 +- tol) of its ORIGINAL length, with a weak pull (anchor) towards the fitted positions so the fit is kept."""
    e0, e1 = edges[:, 0], edges[:, 1]
    n = len(X)
    ones = torch.ones(len(e0), device=X.device)
    deg = torch.zeros(n, device=X.device).index_add_(0, e0, ones).index_add_(0, e1, ones).clamp_min(1)
    Y = X.clone()
    if movable is not None:
        # Share correction between movable endpoints only. Fixed regions keep
        # the exact incumbent coordinates throughout the constrained projection.
        a, b = movable[e0].float(), movable[e1].float()
        total = (a+b).clamp_min(1)
        share0, share1 = (2*a/total)[:,None], (2*b/total)[:,None]
    for _ in range(iters):
        d = Y[e1] - Y[e0]
        l = d.norm(dim=1).clamp_min(1e-9)
        slack = tol * L0.clamp_min(init.EDGE_FLOOR_MM)
        target = torch.minimum(torch.maximum(l, L0 - slack), L0 + slack)
        delta = d * (0.5 * (l - target) / l)[:, None]
        if movable is None:
            acc = torch.zeros(n, 3, device=X.device).index_add_(0, e0, delta).index_add_(0, e1, -delta)
        else:
            acc = torch.zeros_like(Y).index_add_(0, e0, share0*delta).index_add_(0, e1, -share1*delta)
        Y = Y + acc / deg[:, None]
        Y = Y + anchor * (X - Y)
    return Y


@torch.no_grad()
def region_scores(X, flds, vols, regions):
    """Per region of the template: fraction of vertices on metal, mean metal evidence, fraction outside the lumen (where no metal gate)."""
    m = flds.sample(vols.metal, X)
    phi = flds.sample(flds.phi, X)
    gate = (m / GATE_REF).clamp(0, 1) if GATE_REF > 0 else torch.zeros_like(m)
    out = {}
    for k, n in enumerate(init.REGION_NAMES):
        s = regions == k
        if int(s.sum()) < 10:
            continue
        out[n] = dict(vertices=int(s.sum()), frac_on_metal=float((m[s] > 0.3).float().mean()), metal_evidence=float(m[s].mean()),
                      frac_outside_lumen=float(((phi[s] > 0.5) & (gate[s] < 0.5)).float().mean()))
    return out


@torch.no_grad()
def flipped_fraction(X0, X1, faces):
    f = torch.as_tensor(faces, dtype=torch.long, device=X0.device)
    n = lambda X: torch.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]], dim=1)
    return float(((n(X0) * n(X1)).sum(1) < 0).float().mean())


# ----------------------------------------------------------------------------- strut straightness prior
def build_bend_prior(V, rho, device, n_prior=40_000, seed=0, min_found=300):
    """Knowledge about struts, found from the ORIGINAL template geometry alone (no topology assumed): between two corners a strut
    does not kink; only the angle at a corner may change. A vertex is on a (locally) smooth run if its neighbourhood is
    line-like (PCA linearity). For such a vertex take the template vertices ~rho behind and ahead along the run: the turning
    angle between them is measured at rest and must not GROW (curved wire is allowed to keep its rest curvature). Vertices
    without such partners (corners, very sparse meshes) get no constraint. Progressively relaxed settings are tried if the
    first finds too few vertices, and what was found is reported."""
    P = V.detach().cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(P), size=min(n_prior, len(P)), replace=False)
    tree = cKDTree(P)
    settings = [(0.5, 0.85, 0.25), (1.0, 0.75, 0.40), (1.0, 0.60, 0.60)]  # (patch radius, linearity, partner tolerance) x rho
    best = None
    for attempt, (pr, lin_thresh, tol) in enumerate(settings):
        nbrs = tree.query_ball_point(P[sel], r=pr * rho)
        n_nb = np.array([len(nb) for nb in nbrs])
        axes, lin = np.zeros((len(sel), 3)), np.zeros(len(sel))
        for t, nb in enumerate(nbrs):
            if len(nb) < 8:
                continue
            Q = P[nb] - P[nb].mean(0)
            w, E = np.linalg.eigh(Q.T @ Q)
            lin[t], axes[t] = w[2] / max(w.sum(), 1e-12), E[:, 2]
        dp, ip = tree.query(P[sel] + rho * axes)
        dm, im = tree.query(P[sel] - rho * axes)
        has_patch, is_lin = n_nb >= 8, lin >= lin_thresh
        has_partner = (dp < tol * rho) & (dm < tol * rho) & (ip != im)
        ok = has_patch & is_lin & has_partner
        print(f"strut prior attempt {attempt + 1} (patch {pr * rho:g} mm, linearity >= {lin_thresh}, partner tolerance {tol * rho:g} mm): "
              f"{has_patch.sum()} of {len(sel)} vertices have >=8 neighbours, {(has_patch & is_lin).sum()} are line-like, "
              f"{ok.sum()} also have partners {rho:g} mm ahead and behind (median neighbours in the patch: {int(np.median(n_nb))})")
        if best is None or ok.sum() > best[0].sum():
            best = (ok, ip, im)
        if ok.sum() >= min_found:
            break
    ok, ip, im = best
    prior = {k: torch.as_tensor(v, dtype=torch.long, device=device)
             for k, v in dict(idx=sel[ok], plus=ip[ok], minus=im[ok]).items()}
    prior["sin0"] = bend_sin(torch.as_tensor(P, dtype=torch.float32, device=device), prior)
    if ok.sum() == 0:
        print("strut straightness prior: INACTIVE (no vertex qualifies; the mesh may be too sparse along the wire or the wire has "
              "no locally straight/smooth runs at this scale; try --bend-scale-mm)")
    else:
        print(f"strut straightness prior: {ok.sum()} vertices constrained")
    return prior


def bend_sin(X, prior):
    """sin(turning angle) at every prior vertex between the direction from its rear partner and to its front partner."""
    a = X[prior["idx"]] - X[prior["minus"]]
    b = X[prior["plus"]] - X[prior["idx"]]
    return torch.linalg.cross(a, b).norm(dim=1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-9)


@torch.no_grad()
def bend_stats(X, prior):
    """Turning angle (degrees) along the struts: median / 95% / max."""
    if len(prior["idx"]) == 0:
        return dict(median_deg=0.0, p95_deg=0.0, max_deg=0.0)
    ang = torch.rad2deg(torch.asin(bend_sin(X, prior).clamp(max=1.0)))
    q = torch.quantile(ang[:2_000_000], torch.tensor([0.5, 0.95], device=X.device))
    return dict(median_deg=float(q[0]), p95_deg=float(q[1]), max_deg=float(ang.max()))


# ----------------------------------------------------------------------------- optimisation
def register(P0, L0, edges, flds, args, device, prior=None):
    """Coarse-to-fine: each stage rebuilds a (finer) deformation graph on the current mesh and optimises it."""
    e0, e1 = edges[:, 0], edges[:, 1]
    g = torch.Generator().manual_seed(1)
    sub = torch.randperm(len(P0), generator=g)[:40_000].to(device)
    Mp = flds.metal_pts
    X = P0.clone()
    stages = list(zip(args.sigmas, args.iters, args.node_mm))
    nodes_log = {}
    for si, (sigma, iters, node_mm) in enumerate(stages):
        Ps = X.detach()
        G, idx, w, pairs = build_graph(Ps, node_mm)
        print(f"  stage {si + 1}/{len(stages)}: {len(G)} graph nodes (~{node_mm:g} mm), metal blur {sigma:g} mm")
        t = torch.zeros(len(G), 3, device=device, requires_grad=True)
        r = torch.zeros(len(G), 3, device=device, requires_grad=True)
        opt = torch.optim.Adam([{"params": [t], "lr": args.lr_t}, {"params": [r], "lr": args.lr_r}])
        mvol = flds.metal(sigma)
        w_iso = args.w_iso * (1 + si)                  # tighten the strut lengths as the fit gets finer
        for it in range(iters):
            opt.zero_grad()
            Xd, R = deform(Ps, G, idx, w, t, r)
            ms = flds.sample(mvol, Xd)
            l_metal = -ms.mean()
            phi = flds.sample(flds.phi, Xd)
            # struts on visible metal may lie beyond the contrast lumen (infolded graft, non-contrast tissue between lumen and
            # stent): the lumen constraint fades out where the metal evidence is high
            # (gate from the voxel-scale metal evidence, not the blurred stage map: in the coarse stages a thin wire is blurred away and
            # the gate would stay closed exactly when the big inward moves happen)
            gate = (flds.sample(flds.vols.metal, Xd).detach() / args.metal_gate_ref).clamp(0, 1) if args.metal_gate_ref > 0 else 0.0
            l_lumen = (F.relu(phi - args.tol_out) ** 2 * (1 - gate)).mean() + args.w_in * (F.relu(-phi - args.tol_in) ** 2).mean()
            ratio = 1.0 + ((Xd[e0] - Xd[e1]).norm(dim=1) - L0) / L0.clamp_min(init.EDGE_FLOOR_MM)  # relative to max(L0, floor)
            # robust (Huber) edge-length loss: a few badly torn edges must not drown out everything else
            l_iso = 2 * F.huber_loss(ratio, torch.ones_like(ratio), delta=args.iso_delta)
            Gi, Gj = G[pairs[:, 0]], G[pairs[:, 1]]
            res = (R[pairs[:, 0]] @ (Gj - Gi)[..., None])[..., 0] + Gi + t[pairs[:, 0]] - (Gj + t[pairs[:, 1]])
            l_smooth = (res ** 2).sum(1).mean()
            loss = (args.w_metal * l_metal + args.w_lumen * l_lumen + w_iso * l_iso
                    + args.w_smooth * l_smooth + args.w_anchor * ((Xd - P0) ** 2).sum(1).mean())
            l_bend = torch.zeros((), device=device)
            if prior is not None and len(prior["idx"]) and args.w_bend > 0:
                # strut kinks: any increase of the turning angle along a straight run is penalised (corners are free)
                l_bend = F.relu(bend_sin(Xd, prior) - prior["sin0"]).pow(2).mean()
                loss = loss + args.w_bend * l_bend
            if args.w_reverse > 0 and len(Mp):
                with torch.no_grad():
                    nn = torch.cdist(Mp, Xd[sub]).argmin(1)
                d = (Mp - Xd[sub][nn]).norm(dim=1).clamp(max=args.reverse_clip_mm)
                loss = loss + args.w_reverse * (d ** 2).mean()
            loss.backward()
            opt.step()
            if it == 0 or it == iters - 1 or it % 50 == 0:
                print(f"    it {it:3d}  metal {-l_metal.item():.3f}  lumen {l_lumen.item():.3f}  "
                      f"iso {l_iso.item():.4f}  smooth {l_smooth.item():.3f}  bend {l_bend.item():.4f}")
        with torch.no_grad():
            X = deform(Ps, G, idx, w, t, r)[0]
        nodes_log.update({f"stage{si + 1}_nodes": G.cpu().numpy(), f"stage{si + 1}_t": t.detach().cpu().numpy(),
                          f"stage{si + 1}_r": r.detach().cpu().numpy()})
    return X, nodes_log


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init-dir", default=INIT_DIR, help="output root of step 06 (read only)")
    ap.add_argument("--out", default=FINAL_DIR, help="output root of this step; results go to <out>/<template name>/")
    ap.add_argument("--image-dir", default=IMAGE_DIR, help="output of step 04")
    ap.add_argument("--obj", default=TEMPLATE_OBJ, help="the ORIGINAL template (rest edge lengths)")
    ap.add_argument("--template-dir", default=TEMPLATE_DIR, help="step 03 output for this template (region statistics)")
    ap.add_argument("--scale", type=float, default=1.0, help="same coordinate scale (to mm) as in steps 04/06")
    ap.add_argument("--hypothesis", choices=["both", "chosen", "alt"], default="both",
                    help="register the chosen limb assignment, the alternative, or both (default; alt only exists if 04 was unsure)")
    ap.add_argument("--node-mm", type=float, nargs="+", default=[8.0, 5.0, 3.0, 2.0],
                    help="deformation graph node spacing per stage (mm), coarse -> fine")
    ap.add_argument("--iso-delta", type=float, default=0.2, help="Huber threshold of the edge-length loss (relative length error)")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[4.0, 2.0, 1.0, 0.6], help="metal blur per stage (mm), coarse -> fine")
    ap.add_argument("--iters", type=int, nargs="+", default=[100, 100, 120, 120], help="Adam iterations per stage")
    ap.add_argument("--lr-t", type=float, default=0.3)
    ap.add_argument("--lr-r", type=float, default=0.01)
    ap.add_argument("--w-metal", type=float, default=2.0)
    ap.add_argument("--w-lumen", type=float, default=1.0)
    ap.add_argument("--tol-out", type=float, default=0.8, help="mm a strut may lie outside the lumen label before it is penalised")
    ap.add_argument("--tol-in", type=float, default=3.0, help="mm a strut may lie inside the lumen label before it is penalised")
    ap.add_argument("--allow-metal-mm", type=float, default=2.0,
                    help="struts may lie anywhere in the contrast lumen OR within this distance of visible metal (0 = lumen only)")
    ap.add_argument("--metal-gate-ref", type=float, default=0.3,
                    help="the lumen constraint fades out where the metal evidence reaches this value (0 = off): the stent can lie beyond "
                         "the contrast lumen and visible metal is the better evidence")
    ap.add_argument("--w-in", type=float, default=0.2)
    ap.add_argument("--w-iso", type=float, default=100.0, help="edge-length preservation (multiplied by the stage number)")
    ap.add_argument("--w-smooth", type=float, default=2.0)
    ap.add_argument("--w-anchor", type=float, default=0.01)
    ap.add_argument("--w-reverse", type=float, default=0.3)
    ap.add_argument("--metal-roi-mm", type=float, default=10.0,
                    help="CT metal farther than this from the initial template is ignored by the coverage score and the reverse "
                         "term (the template may be only the main body of a modular device)")
    ap.add_argument("--w-bend", type=float, default=20.0,
                    help="weight of the strut straightness prior: straight runs of a strut must not kink (0 = off)")
    ap.add_argument("--bend-scale-mm", type=float, default=3.0, help="distance of the partner vertices along a strut for the prior")
    ap.add_argument("--repair-tol", type=float, default=0.05,
                    help="final strut-length repair: edges are pulled back to within (1 +- tol) of their original length (0 = off)")
    ap.add_argument("--repair-iters", type=int, default=300, help="iterations of the strut-length repair (0 = off)")
    ap.add_argument("--repair-anchor", type=float, default=0.02, help="pull towards the fitted positions during the repair")
    ap.add_argument("--reverse-clip-mm", type=float, default=4.0)
    ap.add_argument("--qc-width", type=int, default=1, help="width in voxels of the stent overlay on the image grid (1 = no dilation)")
    ap.add_argument("--qc-step-mm", type=float, default=0.4, help="sampling step along the struts for the QC volumes")
    ap.add_argument("--fine-qc", action="store_true",
                    help="also write the fine-resolution strut overlay + matching image (large files, off by default)")
    ap.add_argument("--qc-spacing-mm", type=float, default=0.4, help="voxel size of the fine QC volume (with --fine-qc)")
    ap.add_argument("--harder", action="store_true",
                    help="metal cannot stretch: much stricter strut lengths (quadratic edge penalty, w-iso x5, final repair to +-1%%). "
                         "Overrides --w-iso / --iso-delta / --repair-tol / --repair-iters; trades some CT fit for rigidity.")
    ap.add_argument("--cutoff", choices=["auto", "off"], default="auto",
                    help="auto (default): CT metal beyond the extension marker (marker.json from step 04, image folder) is treated as "
                         "non-existing in fit and scores; off = use all metal")
    ap.add_argument("--case-name", default=None, help="name stored in the scores (default: image folder name without _centerlines...)")
    ap.add_argument("--scores-csv", default=init.SCORES_CSV_DEFAULT, help="CSV that collects the scores of every case (appended)")
    args = ap.parse_args()
    if args.harder:
        args.w_iso, args.iso_delta, args.repair_tol, args.repair_iters = 500.0, 1000.0, 0.01, 300
    # hyperparameter study (run_and_evaluate_hyperparams.sh): RINGFIT_REG_SCALE=<weight>=<factor> scales ONE weight of the registration loss; unset = no change
    if os.environ.get("RINGFIT_REG_SCALE"):
        name, factor = os.environ["RINGFIT_REG_SCALE"].split("=")
        assert name in ("w_metal", "w_lumen", "w_iso", "w_bend", "w_smooth", "w_reverse", "w_anchor"), name
        setattr(args, name, getattr(args, name) * float(factor))
        print(f"hyperparameter study: {name} x {factor} -> {getattr(args, name):g}")
    assert len(args.sigmas) == len(args.iters) == len(args.node_mm), "--sigmas, --iters and --node-mm need the same length"

    global GATE_REF
    GATE_REF = args.metal_gate_ref
    init.ALLOW_METAL_MM = args.allow_metal_mm
    init.CUTOFF = args.cutoff
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    name = Path(args.obj).stem
    in_dir = Path(args.init_dir) / name
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    orig = trimesh.load(args.obj, force="mesh", process=False)
    V_orig = torch.as_tensor(np.asarray(orig.vertices) * args.scale, dtype=torch.float32, device=device)
    faces = np.asarray(orig.faces)
    edges_np = np.array(orig.edges_unique)
    edges = torch.as_tensor(edges_np, dtype=torch.long, device=device)
    L0 = (V_orig[edges[:, 0]] - V_orig[edges[:, 1]]).norm(dim=1)

    prior = build_bend_prior(V_orig, args.bend_scale_mm, device)  # always built: used for the statistics even if --w-bend 0
    vols = init.ImageVolumes(args.image_dir, device)
    flds = Fields(vols, device)
    tpl = init.load_cl(Path(args.template_dir) / "centerlines.npz")
    regions = init.vertex_regions(V_orig, tpl)
    init_report = json.load(open(in_dir / "init_report.json"))

    cands = []
    if args.hypothesis in ("both", "chosen"):
        cands.append(("chosen", in_dir / "template_bent.obj"))
    if args.hypothesis in ("both", "alt") and (in_dir / "template_bent_alt.obj").exists():
        cands.append(("alt", in_dir / "template_bent_alt.obj"))
    if not cands:
        raise FileNotFoundError(f"no initial mesh found in {in_dir}; run 03 first")

    results = []
    for tag, path in cands:
        print(f"\n== registering {tag} ({path.name}) ==")
        P0 = torch.as_tensor(np.asarray(trimesh.load(str(path), force="mesh", process=False).vertices), dtype=torch.float32, device=device)
        assert len(P0) == len(V_orig), "initial mesh and original template have different vertex counts"
        flds.restrict_metal_to(P0, args.metal_roi_mm)
        before = evaluate(P0, flds, vols)
        X, nodes = register(P0, L0, edges, flds, args, device, prior)
        bend_after_opt = bend_stats(X, prior) if prior is not None else None
        ext_before = edge_extremes(V_orig, X, edges)
        if args.repair_iters > 0 and args.repair_tol > 0:
            X = repair_edges(X, edges, L0, args.repair_tol, args.repair_iters, args.repair_anchor)
        ext_after = edge_extremes(V_orig, X, edges)
        print(f"  strut stretch (longest edge ratio / fraction of edges >1.5x): before repair {ext_before['max_ratio']:.1f} / "
              f"{ext_before['frac_gt_1p5']:.4f}, after repair {ext_after['max_ratio']:.1f} / {ext_after['frac_gt_1p5']:.4f}")
        after = evaluate(X, flds, vols)
        bend = None
        if prior is not None:
            bend = dict(rest=bend_stats(V_orig, prior), init=bend_stats(P0, prior), registered=bend_stats(X, prior))
            print("  strut bending (turning angle along straight runs, degrees; median / 95% / max): "
                  + "   ".join(f"{k} {v['median_deg']:.1f} / {v['p95_deg']:.1f} / {v['max_deg']:.1f}" for k, v in bend.items()))
        stretch = init.edge_stretch(V_orig, X, edges_np, regions)
        flip = flipped_fraction(P0, X, faces)
        rigid = dict(init=local_rigidity(V_orig, P0, edges), registered=local_rigidity(V_orig, X, edges))
        print(f"  before: " + ", ".join(f"{k} {v:.3f}" for k, v in before.items()))
        print(f"  after : " + ", ".join(f"{k} {v:.3f}" for k, v in after.items()))
        print(f"  edge length ratio (5% / median / 95%) all: {stretch['all']['p5']:.2f} / {stretch['all']['median']:.2f} / {stretch['all']['p95']:.2f}; "
              f"flipped triangles vs init: {flip:.4f}")
        print("  local distortion vs original template, relative to edge length (median / 95% / 99%): "
              f"init {rigid['init']['median']:.3f} / {rigid['init']['p95']:.3f} / {rigid['init']['p99']:.3f}   "
              f"registered {rigid['registered']['median']:.3f} / {rigid['registered']['p95']:.3f} / {rigid['registered']['p99']:.3f}")
        results.append(dict(tag=tag, region=region_scores(X, flds, vols, regions), X=X, nodes=nodes, before=before, after=after, stretch=stretch, flipped=flip, rigid=rigid, ext=(ext_before, ext_after), bend=bend))

    if len(results) > 1:
        # each result was optimised/evaluated on the metal near ITS OWN template; to compare them fairly, re-evaluate all of
        # them on the same metal: the union of the metal near any of the final meshes
        union = torch.zeros(len(flds.metal_pts_all), dtype=torch.bool, device=device)
        for r in results:
            union |= flds.roi_mask(r["X"], args.metal_roi_mm)
        flds.metal_pts = flds.metal_pts_all[union]
        print(f"\ncomparing the results on a common metal set: {len(flds.metal_pts)} of {len(flds.metal_pts_all)} CT metal points")
        for r in results:
            r["after_own_roi"] = r["after"]
            r["after"] = evaluate(r["X"], flds, vols)
            print(f"  {r['tag']:6s}: score {r['after']['score']:.3f} (metal evidence {r['after']['metal_evidence']:.3f}, coverage "
                  f"{r['after']['metal_coverage_2mm']:.3f}, lumen violation {r['after']['lumen_outside_mm']:.3f} mm)")
    best = max(results, key=lambda r: r["after"]["score"])
    print(f"\nbest result: {best['tag']} (score {best['after']['score']:.3f})")
    init_h = init_report.get("chosen_hypothesis")
    hyp_names = {1: "hypothesis 1 = template left -> image left", 2: "hypothesis 2 = template left -> image right"}
    file_hyp = {}
    for r in results:
        h = init_h if r["tag"] == "chosen" else (3 - init_h if init_h in (1, 2) else None)
        file_hyp["template_registered*" if r is best else "template_registered_alt*"] = hyp_names.get(h, "unknown")
    print("which file is which: " + "; ".join(f"{k}: {v}" for k, v in file_hyp.items()))
    fine_pts = {}
    for r in results:
        suffix = "" if r is best else "_alt"
        init.save_mesh(out_dir / f"template_registered{suffix}.obj", r["X"].cpu().numpy().astype(np.float64), faces)
        # stent overlay on the image grid (default), struts drawn as continuous lines
        Pq = init.edge_points(r["X"], edges_np, args.qc_step_mm)
        sitk.WriteImage(vols.voxelize(Pq, args.qc_width), str(out_dir / f"template_registered{suffix}_qc.nii.gz"))
        if args.fine_qc:
            fine_pts[suffix] = Pq
    np.savez(out_dir / "registration_nodes.npz", **best["nodes"])
    # per-vertex local distortion as vertex colours (blue = rigid ... red = strongly distorted), to see WHERE it sits
    rel = local_rigidity(V_orig, best["X"], edges, per_vertex=True).clamp(0, 1.5).cpu().numpy() / 1.5
    col = np.stack([rel, np.zeros_like(rel), 1 - rel, np.ones_like(rel)], 1)
    trimesh.Trimesh(vertices=best["X"].cpu().numpy().astype(np.float64), faces=faces, process=False,
                    vertex_colors=(col * 255).astype(np.uint8)).export(str(out_dir / "template_registered_distortion.ply"))

    if args.fine_qc:  # one shared fine grid (best + alt) so that the fine image pairs with every overlay
        bounds = init.fine_bounds(list(fine_pts.values()))
        for suffix, Pq in fine_pts.items():
            fine = init.fine_qc_image(Pq, args.qc_spacing_mm, bounds)
            sitk.WriteImage(fine, str(out_dir / f"template_registered{suffix}_qc_fine.nii.gz"))
        sitk.WriteImage(sitk.Resample(vols.img, fine, sitk.Transform(), sitk.sitkLinear, -1000.0, sitk.sitkInt16),
                        str(out_dir / "image_fine_for_qc_registered.nii.gz"))

    report = dict(template=name, device=str(device), best=best["tag"], init_decision=init_report.get("chosen_hypothesis"), files=file_hyp,
                  init_uncertain=init_report.get("uncertain"), settings=vars(args),
                  results={r["tag"]: dict(before=r["before"], after=r["after"], after_on_own_metal=r.get("after_own_roi"), edge_stretch=r["stretch"],
                                          flipped_triangle_fraction=r["flipped"], local_distortion=r["rigid"], edge_extremes_before_repair=r["ext"][0], edge_extremes_after_repair=r["ext"][1], strut_bending_deg=r["bend"]) for r in results})
    with open(out_dir / "registration_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # scores of this run, stored for every case: json + txt in the output folder, one row per result in the common CSV
    import datetime
    case = args.case_name or init.case_name_from(args.image_dir)
    res_json, rows = {}, []
    for r in results:
        h = init_h if r["tag"] == "chosen" else (3 - init_h if init_h in (1, 2) else None)
        res_json[r["tag"]] = dict(hypothesis=h, is_best=bool(r is best), before=r["before"], after_common_metal=r["after"], after_own_metal=r.get("after_own_roi"),
                                  region_scores=r["region"], edge_stretch=r["stretch"], edge_extremes_after_repair=r["ext"][1],
                                  flipped_triangle_fraction=r["flipped"], local_distortion=r["rigid"]["registered"], strut_bending_deg=r["bend"])
        a = r["after"]
        rows.append(dict(time=datetime.datetime.now().isoformat(timespec="seconds"), step="05", case=case, template=name, tag=r["tag"], hypothesis=h,
                         is_best=int(r is best), score=a["score"], metal_evidence=a["metal_evidence"], frac_on_metal=a["frac_on_metal"],
                         lumen_outside_mm=a["lumen_outside_mm"], frac_outside_lumen=a["frac_outside_lumen"], metal_coverage_2mm=a["metal_coverage_2mm"],
                         frac_edges_stretched_gt_1p1=r["stretch"]["all"]["frac_stretched_gt_1p1"], flipped_fraction=r["flipped"],
                         cutoff=vols.cutoff_info, out_dir=str(out_dir)))
    payload = dict(step="05", case=case, template=name, cutoff=vols.cutoff_info, best=best["tag"], init_decision=init_report.get("chosen_hypothesis"),
                   files=file_hyp, results=res_json, settings=vars(args))
    init.save_scores(out_dir, payload, rows, args.scores_csv)
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
