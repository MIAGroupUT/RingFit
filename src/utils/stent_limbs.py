"""
Limb-collapse repair: the two limb axes must not run on top of each other.

Why: the limb centerlines come from the skeleton of the lumen mask. Where both limbs sit in one wide lumen channel (a sac with thrombus, kissing limbs) the two skeleton limbs run on (almost) the same
path, 0-5 mm apart, although the device legs are ~15 mm apart (two rings of 6-9 mm radius side by side). The template is bent along these axes, so both legs get registered onto one leg.

Method (strut mask only, no template): along the limbs, flag every mm where the two axes are closer than ratio x 0.9 x (r_left + r_right) (touching rings have centre distance ~ the sum of the radii),
starting start_mm below the Y. In a flagged slab (perpendicular to the mean limb axis, +-2.5 mm) the strut points are split into two rings with stent_bif.two_ring (k-means 2 + circle fits that must look like
rings, similar radii, side by side). Where this succeeds, the two limb axes are moved onto the two ring centres (left / right identity kept by continuity with the nearest well-separated part of the limbs).
The whole repair is applied only if at least min_repair_mm (30) of limb can be repaired; otherwise the axes stay exactly as they are (= no repair). Only runs that START within max_run_start_mm of the Y are repaired (a first version that repaired a late convergence in a well-registered scan made it worse). Gaps of up to max_gap_mm between successful slabs inside a flagged run are interpolated, a flagged run without a single ring pair is left unchanged (no guessing). The shifts are smoothed (sigma 3 mm).
"""
import numpy as np
from scipy import ndimage as ndi

from stent_bif import two_ring


def _frame(t):
    a = np.cross(t, [0.0, 1.0, 0.0])
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return a, np.cross(t, a)


def repair_limb_collapse(new, newr, P, tree, start_mm=12, ratio=0.6, window_mm=32.0, half=2.5, max_gap_mm=10, max_run_start_mm=40, min_repair_mm=30):
    """new / newr: dicts trunk, left, right (index 0 = the Y). Returns (new, newr, report); only left / right are changed (copies)."""
    L, R = new["left"].copy(), new["right"].copy()
    rl, rr = newr["left"].copy(), newr["right"].copy()
    n = min(len(L), len(R), len(rl), len(rr))
    rep = dict(flagged_mm=0, repaired_mm=0, runs=0)
    if n <= start_mm + 4:
        return new, newr, rep
    sep = np.linalg.norm(L[:n] - R[:n], axis=1)
    need = 0.9 * (rl[:n] + rr[:n])
    flag = (sep < ratio * need) & (np.arange(n) >= start_mm)
    rep["flagged_mm"] = int(flag.sum())
    if not flag.any():
        return new, newr, rep
    good = np.flatnonzero((sep >= ratio * need) & (np.arange(n) >= start_mm) & (sep >= 6.0))
    dL, dR = np.zeros((n, 3)), np.zeros((n, 3))
    dRl, dRr = np.zeros(n), np.zeros(n)
    done = np.zeros(n, bool)
    lab, nruns = ndi.label(flag)
    rep["runs"] = int(nruns)
    for k in range(1, nruns + 1):
        idx = np.flatnonzero(lab == k)
        if idx[0] > max_run_start_mm:      # only collapses that start right below the Y: the legs of a device diverge there; a late convergence (distal end, extension) is left alone
            continue
        # reference left-minus-right vector: the nearest well-separated slab (before or after the run)
        if len(good):
            g = good[np.argmin(np.abs(good - idx.mean()))]
            wref = L[g] - R[g]
        else:
            wref = L[min(n - 1, idx[-1] + 20)] - R[min(n - 1, idx[-1] + 20)]
        wprev = wref.copy()
        ok = []
        for i in idx:
            M = 0.5 * (L[i] + R[i])
            t = (L[min(i + 2, n - 1)] - L[max(i - 2, 0)]) + (R[min(i + 2, n - 1)] - R[max(i - 2, 0)])
            if np.linalg.norm(t) < 1e-6:
                continue
            t = t / np.linalg.norm(t)
            ball = tree.query_ball_point(M, r=window_mm + half)
            if not ball:
                continue
            q = P[ball] - M
            q = q[np.abs(q @ t) <= half]
            U, V = _frame(t)
            f = two_ring(np.c_[q @ U, q @ V]) if len(q) >= 28 else None
            if f is None:
                continue
            c0 = M + f[0][0][0] * U + f[0][0][1] * V
            c1 = M + f[1][0][0] * U + f[1][0][1] * V
            if (c0 - c1) @ wprev >= 0:
                cl, cr, ra, rb = c0, c1, f[0][1], f[1][1]
            else:
                cl, cr, ra, rb = c1, c0, f[1][1], f[0][1]
            wprev = cl - cr
            dL[i], dR[i], dRl[i], dRr[i] = cl - L[i], cr - R[i], ra - rl[i], rb - rr[i]
            ok.append(i)
        if len(ok) < 2:
            if len(ok) == 1:
                dL[ok[0]] = dR[ok[0]] = 0; dRl[ok[0]] = dRr[ok[0]] = 0
            continue
        ok = np.array(ok)
        for j in range(len(ok) - 1):                       # bridge short gaps between successful slabs
            a, b = ok[j], ok[j + 1]
            if 1 < b - a <= max_gap_mm + 1:
                for arr in (dL, dR):
                    for c in range(3):
                        arr[a:b + 1, c] = np.interp(np.arange(a, b + 1), [a, b], [arr[a, c], arr[b, c]])
                for arr in (dRl, dRr):
                    arr[a:b + 1] = np.interp(np.arange(a, b + 1), [a, b], [arr[a], arr[b]])
                done[a:b + 1] = True
        done[ok] = True
    rep["repairable_mm"] = int(done.sum())
    if done.sum() < min_repair_mm:     # a short repair is not worth the risk: on the first 25 test scans repairs of >= 30 mm gained in 5 of 6 scans, shorter ones were mixed or negative (the later steps 08 / 09 react to small changes)
        rep["skipped"] = f"only {int(done.sum())} mm repairable (< {min_repair_mm} mm): axes left as they are"
        return new, newr, rep
    w = ndi.gaussian_filter1d(done.astype(float), 3.0)
    for arr in (dL, dR):
        for c in range(3):
            arr[:, c] = ndi.gaussian_filter1d(arr[:, c], 3.0) / np.maximum(w, 1e-6) * np.minimum(w * 2, 1.0)
    dRl = ndi.gaussian_filter1d(dRl, 3.0) / np.maximum(w, 1e-6) * np.minimum(w * 2, 1.0)
    dRr = ndi.gaussian_filter1d(dRr, 3.0) / np.maximum(w, 1e-6) * np.minimum(w * 2, 1.0)
    L[:n] += dL
    R[:n] += dR
    rl[:n] = np.maximum(3.0, rl[:n] + dRl)
    rr[:n] = np.maximum(3.0, rr[:n] + dRr)
    rep["repaired_mm"] = int(done.sum())
    out, outr = dict(new), dict(newr)
    out["left"], out["right"] = L, R
    outr["left"], outr["right"] = rl, rr
    rep["sep_after_flagged_mm_median"] = float(np.median(np.linalg.norm(L[:n] - R[:n], axis=1)[flag]))
    return out, outr, rep
