"""
Stent bifurcation: find where the two limbs of the stent graft really start (the flow divider of the device) and move the Y of the centerlines there.

Why: the Y of step 04 is the bifurcation of the LUMEN mask (the aorto-iliac split). The stent's Y can lie 40-80 mm higher: between the two points the device
is already two limbs side by side, so a plane perpendicular to the trunk axis cuts TWO rings of struts, above the flow divider it cuts ONE ring.

Method (strut mask of step 05 only, no template, no registration):
  1. walk up the trunk axis from the lumen Y, one slab (+-2.5 mm, perpendicular to the axis, 32 mm window) per mm;
  2. a slab is "two-ring" when its strut points split (k-means, k = 2) into two clusters that each look like a ring (circle fit, radius 3.5-16 mm, small
     residual, >= 4 of 12 angular bins), the two radii are similar (ratio >= 0.7) and the circles lie side by side (centre distance 0.7-1.3 x the sum of the radii);
  3. the stent Y = the last two-ring slab of the first zone that starts within 45 mm of the lumen Y (a zone ends after > 8 mm without two-ring slabs; the state is
     smoothed with a 13 mm window). No two-ring slab found = the lumen Y is kept.
Then trunk = the old trunk above the new Y; both limbs run from the new Y down to the old Y along the two ring centres (limb axes inside the device),
and continue as the old limbs. Limbs ramp from the trunk axis to the ring centres over 10 mm (so the Y stays one point).
"""
import numpy as np
from scipy import ndimage as ndi

BIF_SEARCH_MAX_MM = 160       # how far up the trunk the search goes
BIF_ZONE_START_MM = 45        # the two-ring zone must start within this arc length of the lumen Y
BIF_GAP_MM = 8                # the zone ends after this many mm without two-ring slabs


def circ(q):
    """Algebraic circle fit. Returns (centre (2,), radius, rms residual, occupied angular bins of 12) or None."""
    A = np.c_[2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))]
    sol, *_ = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)
    cx, cy = sol[:2]
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    res = np.linalg.norm(q - [cx, cy], axis=1) - r
    ang = np.arctan2(q[:, 1] - cy, q[:, 0] - cx)
    bins = np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12).size
    return np.array([cx, cy]), r, float(np.sqrt(np.mean(res ** 2))), int(bins)


def two_ring(Q, min_pts=14):
    """Q (n,2) strut points of one slab. Returns the two ring fits [(centre, radius, rms, bins), ...] or None when the slab does not hold two similar rings side by side."""
    if len(Q) < 2 * min_pts:
        return None
    p0 = Q[np.argmax(np.linalg.norm(Q - Q.mean(0), axis=1))]
    p1 = Q[np.argmax(np.linalg.norm(Q - p0, axis=1))]
    cen = np.array([p0, p1])
    lab = None
    for _ in range(15):
        lab = np.argmin(np.linalg.norm(Q[:, None] - cen[None], axis=2), axis=1)
        if min(np.bincount(lab, minlength=2)) < 3:
            return None
        cen = np.array([Q[lab == k].mean(0) for k in (0, 1)])
    fits = []
    for k in (0, 1):
        q = Q[lab == k]
        if len(q) < min_pts or len(q) < 0.2 * len(Q):
            return None
        f = circ(q)
        if f is None:
            return None
        _, r, rms, bins = f
        if not (3.5 <= r <= 16) or rms > 0.22 * r + 0.6 or bins < 4:
            return None
        fits.append(f)
    r0, r1 = fits[0][1], fits[1][1]
    if min(r0, r1) < 0.7 * max(r0, r1):
        return None
    d = np.linalg.norm(fits[0][0] - fits[1][0])
    if not (0.7 * (r0 + r1) <= d <= 1.3 * (r0 + r1) + 4):
        return None
    return fits


def slab_states(P, tree, C, T, U, V, smax=BIF_SEARCH_MAX_MM, window_mm=32.0, half=2.5):
    """Per mm of the trunk axis C: 0 = too few struts, 1 = one ring / unclear, 2 = two rings. Also returns the ring fits of the two-ring slabs."""
    states, fits = [], {}
    for s in range(min(len(C), smax)):
        idx = tree.query_ball_point(C[s], r=window_mm + half)
        if not idx:
            states.append(0)
            continue
        q = P[idx] - C[s]
        q = q[np.abs(q @ T[s]) <= half]
        if len(q) < 28:
            states.append(0)
            continue
        f = two_ring(np.c_[q @ U[s], q @ V[s]])
        states.append(2 if f is not None else 1)
        if f is not None:
            fits[s] = f
    return np.array(states), fits


def find_stent_bif(P, tree, C, R=None):
    """Arc length (mm, 0 = lumen Y) of the stent Y along the trunk axis C (index 0 = lumen Y, going up), plus the per-slab states and ring fits."""
    from stent_axis import frames
    T, U, V = frames(C)
    st, fits = slab_states(P, tree, C, T, U, V)
    two = (st == 2).astype(float)
    frac = np.convolve(two, np.ones(13) / 13, mode="same")
    on = frac >= 0.30
    last, off = None, 0
    for s in range(len(on)):
        if on[s]:
            last, off = s, 0
        else:
            off += 1
            if last is not None and off > BIF_GAP_MM:
                break
            if last is None and s > BIF_ZONE_START_MM:
                break
    if last is not None:
        idx = np.flatnonzero(two[:last + 1])
        last = int(idx.max()) if len(idx) else None
    s_star = 0 if (last is None or two.sum() < 4) else last
    return s_star, st, fits, (T, U, V)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def rebuild_with_stent_bif(new, newr, bif0, P, tree, resample):
    """new / newr: dicts trunk, left, right (index 0 = lumen Y bif0). Returns (bif, new, newr, report) with the Y moved up to the stent Y.
    resample(C, step, smooth_mm) = the project's polyline resampler (step 04's smooth_resample)."""
    C, R = new["trunk"], newr["trunk"]
    s_star, st, fits, (T, U, V) = find_stent_bif(P, tree, C, R)
    rep = dict(stent_bif_arc_mm=int(s_star), two_ring_slabs=int((st == 2).sum()), moved=bool(s_star >= 3))
    if s_star < 3:
        return bif0, new, newr, rep
    seg = np.arange(s_star, -1, -1)                     # new Y (s_star) -> old Y (0)
    # ring centres along the segment, 3D; NaN where the slab is not two-ring
    cA = np.full((len(seg), 3), np.nan)
    cB = cA.copy()
    rA = np.full(len(seg), np.nan)
    rB = rA.copy()
    kref = min(15, len(new["left"]) - 1, len(new["right"]) - 1)
    w = new["left"][kref] - new["right"][kref]           # old left - old right, tells which ring is the left limb
    for j, s in enumerate(seg):
        if s in fits:
            f0, f1 = fits[s]
            p0 = C[s] + f0[0][0] * U[s] + f0[0][1] * V[s]
            p1 = C[s] + f1[0][0] * U[s] + f1[0][1] * V[s]
            if (p0 - p1) @ w >= 0:
                cA[j], cB[j], rA[j], rB[j] = p0, p1, f0[1], f1[1]
            else:
                cA[j], cB[j], rA[j], rB[j] = p1, p0, f1[1], f0[1]
    ok = ~np.isnan(cA[:, 0])
    xs = np.arange(len(seg))
    if ok.sum() >= 2:
        for arr in (cA, cB):
            for k in range(3):
                arr[:, k] = np.interp(xs, xs[ok], arr[ok, k])
        rA, rB = np.interp(xs, xs[ok], rA[ok]), np.interp(xs, xs[ok], rB[ok])
    else:
        cA[:], cB[:], rA[:], rB[:] = C[seg], C[seg], R[seg], R[seg]
    for arr in (cA, cB):
        for k in range(3):
            arr[:, k] = ndi.gaussian_filter1d(arr[:, k], 3.0, mode="nearest")
    ramp = _smoothstep(np.arange(len(seg)) / 10.0)[:, None]         # 0 at the new Y: both limbs start on the trunk axis
    limbA = C[seg] + ramp * (cA - C[seg])
    limbB = C[seg] + ramp * (cB - C[seg])
    rl = np.minimum(R[seg], np.maximum(3.0, ndi.gaussian_filter1d(rA, 3.0)))
    out, outr = {}, {}
    out["trunk"], outr["trunk"] = C[s_star:].copy(), R[s_star:].copy()
    for name, limb, rr in (("left", limbA, rl), ("right", limbB, np.minimum(R[seg], np.maximum(3.0, ndi.gaussian_filter1d(rB, 3.0))))):
        pts = np.vstack([limb, new[name][1:]])
        rad = np.concatenate([rr, newr[name][1:]])
        n0 = len(pts)
        pts_r = resample(pts, 1.0, 2.0)
        out[name] = pts_r
        outr[name] = np.interp(np.linspace(0, 1, len(pts_r)), np.linspace(0, 1, n0), rad)
    bif_new = out["trunk"][0].copy()
    for b in out:
        out[b][0] = bif_new
    return bif_new, out, outr, rep
