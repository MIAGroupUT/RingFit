"""
Stent-axis centerlines: moves the lumen centerlines of step 04 onto the AXIS OF THE METAL STENT, using the strut mask of step 05. Called by 05_extract_stent_mask.py (option --refine-centerlines-out).

Why: the lumen centerline follows the contrast lumen (or whatever the nnU-Net mask calls lumen: calcification, thrombus channels). The stent graft is a tube of metal rings whose axis can lie elsewhere
(it bends to the side while the lumen mask follows calcification), and a limb can reach further than the lumen mask. The template is bent along the centerline, so a wrong axis bends the legs the wrong way.

Method (per branch trunk / left / right, a few iterations): at every 1 mm of the centerline take the strut voxels in a thin slab perpendicular to it (within ~1.5 x radius + 6 mm of the axis) and fit a CIRCLE
to them in that plane (algebraic fit, trimmed once). A fit counts only if there are enough points, they cover enough of the ring and the radius is plausible. The shift (centre of the circle - current axis)
is smoothed along the branch with weights = confidence, limited per iteration and faded in over ramp_mm from the bifurcation (so the Y stays joined). Slabs without a valid fit keep the lumen axis.
Then every limb is EXTENDED beyond the end of the lumen mask by tracking the ring centre distally for as long as valid rings are found.
Finally the Y of the centerlines is moved from the lumen bifurcation to the stent bifurcation (utils/stent_bif.py) and the arc indices in marker.json are recomputed on the new limbs.
Output folder: a copy (symlinks) of the 04 folder with centerlines.npz / .vtp / centerline_labels.nii.gz (labels 1-4 redrawn on the new axis; markers 5-7 and renals 10-12 kept) replaced, the lumen version as
centerlines_lumen.npz, centerline_refine_report.json (valid fraction, shifts, extension, ring residual before / after) and the comparison views (centerline_labels_compare.nii.gz, centerlines_compare.vtp).
"""
import importlib
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

m03 = importlib.import_module("04_extract_image_centerlines")      # smooth_resample, write_vtp, rasterize_tubes, ellipsoid, phys_to_idx (the project root is on sys.path when a step runs)
BR = ("trunk", "left", "right")


def frames(C):
    """Twist-free frames (T, U, V) along a polyline (parallel transport)."""
    Cs = ndi.gaussian_filter1d(C, 2.0, axis=0, mode="nearest")
    T = np.gradient(Cs, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    u = np.cross(T[0], [0.0, 1.0, 0.0]);  u = u / (np.linalg.norm(u) + 1e-9) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0, 0])
    U = np.zeros_like(C)
    for i in range(len(C)):
        if i:
            a, b = T[i - 1], T[i]; ax = np.cross(a, b); n = np.linalg.norm(ax)
            if n > 1e-8:
                ax /= n; ang = np.arctan2(n, a @ b)
                u = u * np.cos(ang) + np.cross(ax, u) * np.sin(ang) + ax * (ax @ u) * (1 - np.cos(ang))
        u = u - (u @ T[i]) * T[i]; u /= np.linalg.norm(u) + 1e-9
        U[i] = u
    return T, U, np.cross(T, U)

def fit_ring(Q, r_expect, min_pts=12, min_bins=6, trim=1.5):
    """Circle fit to 2D points Q (n,2). Returns (cx, cy, radius, n_used, confidence, rms) or None."""
    if len(Q) < min_pts:
        return None
    keep = np.ones(len(Q), bool)
    for _ in range(2):
        q = Q[keep]
        if len(q) < min_pts:
            return None
        A = np.c_[2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))]
        sol, *_ = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)
        cx, cy = sol[0], sol[1]; r2 = sol[2] + cx * cx + cy * cy
        if r2 <= 0:
            return None
        r = np.sqrt(r2); res = np.abs(np.linalg.norm(Q - [cx, cy], axis=1) - r)
        keep = res <= trim
    q = Q[keep]
    if len(q) < min_pts or not (0.5 * r_expect <= r <= 1.9 * r_expect + 3.0):
        return None
    ang = np.arctan2(q[:, 1] - cy, q[:, 0] - cx)
    bins = np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12).size
    if bins < min_bins:
        return None
    rms = float(np.sqrt(np.mean((np.linalg.norm(q - [cx, cy], axis=1) - r) ** 2)))
    return cx, cy, float(r), int(len(q)), float(bins / 12.0 * min(1.0, len(q) / 40.0)), rms

def slab_points(tree, P, c, T, rmax, half=2.0):
    idx = tree.query_ball_point(c, r=rmax + half)
    if not idx:
        return np.zeros((0, 3))
    q = P[idx] - c
    return q[np.abs(q @ T) <= half]

def refine(C, R, P, tree, iters, ramp_mm, smooth_mm, max_shift, stats):
    C = C.copy()
    for it in range(iters):
        T, U, V = frames(C)
        n = len(C); sh = np.zeros((n, 3)); w = np.zeros(n); rad = np.full(n, np.nan)
        for i in range(n):
            rexp = float(R[min(i, len(R) - 1)]) if len(R) else 8.0
            q = slab_points(tree, P, C[i], T[i], 1.5 * rexp + 6.0)
            f = fit_ring(np.c_[q @ U[i], q @ V[i]], rexp) if len(q) else None
            if f is not None:
                sh[i] = f[0] * U[i] + f[1] * V[i]; w[i] = f[4]; rad[i] = f[2]
        s = np.arange(n, dtype=float)
        W = np.exp(-0.5 * ((s[:, None] - s[None, :]) / smooth_mm) ** 2) * w[None, :]
        tot = W.sum(1); smooth = (W @ sh) / np.maximum(tot[:, None], 1e-9)
        conf = np.clip(tot / (1.25 * smooth_mm), 0, 1)                       # full confidence when about half of the +-sigma neighbourhood holds valid rings
        ramp = np.clip(s / max(ramp_mm, 1e-6), 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
        d = smooth * (conf * ramp)[:, None]
        nrm = np.linalg.norm(d, axis=1, keepdims=True); d = d * np.minimum(1.0, max_shift / np.maximum(nrm, 1e-9))
        C = C + d
        ok = ~np.isnan(rad)
        Rn = np.where(ok, rad, np.interp(s, s[ok], rad[ok])) if ok.any() else np.resize(R, n)
        C = m03.smooth_resample(C, step=1.0, smooth_mm=2.0)
        R = np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, n), Rn)
        stats["valid_frac"] = float((w > 0).mean()); stats["mean_shift_mm"] = float(np.linalg.norm(d, axis=1).mean()); stats["max_shift_mm"] = float(np.linalg.norm(d, axis=1).max())
    return C, R

def extend(C, R, P, tree, max_mm=80, gap_mm=6):
    """Track the ring centre distally beyond the end of the lumen centerline while valid rings are found."""
    pts = [p for p in C]; rads = list(R)
    t = C[-1] - C[-min(9, len(C))]; t = t / (np.linalg.norm(t) + 1e-9)
    bad = 0; added = 0
    for step in range(max_mm):
        c = pts[-1] + t
        a = np.cross(t, [0.0, 1.0, 0.0]); a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0, 0]); b = np.cross(t, a)
        q = slab_points(tree, P, c, t, 1.5 * float(rads[-1]) + 6.0)
        f = fit_ring(np.c_[q @ a, q @ b], float(rads[-1])) if len(q) else None
        if f is None:
            bad += 1
            if bad > gap_mm:
                break
            pts.append(c); rads.append(rads[-1]); continue                  # keep going straight through a short gap
        bad = 0
        c2 = c + f[0] * a + f[1] * b
        c2 = c + np.clip(np.linalg.norm(c2 - c), 0, 2.0) * (c2 - c) / (np.linalg.norm(c2 - c) + 1e-9)   # at most 2 mm lateral correction per mm
        t = pts[-1] - pts[-min(8, len(pts))] if len(pts) > 8 else t
        t = (c2 - pts[-1]); t = t / (np.linalg.norm(t) + 1e-9) if np.linalg.norm(t) > 1e-6 else t
        pts.append(c2); rads.append(f[2]); added += 1
    keep = len(pts) - bad                                                       # drop the trailing gap points that found nothing
    return np.array(pts[:keep]), np.array(rads[:keep]), max(0, keep - len(C))

def ring_rms(P, tree, C, R):
    """Median ring residual (mm) over slabs: radial spread of strut points about the axis C (fixed centre), same slabs for lumen and stent axis."""
    T, U, V = frames(C); out = []
    for i in range(0, len(C), 2):
        rexp = float(R[min(i, len(R) - 1)]); q = slab_points(tree, P, C[i], T[i], 1.5 * rexp + 6.0)
        if len(q) < 12:
            continue
        d = np.linalg.norm(np.c_[q @ U[i], q @ V[i]], axis=1)
        r = np.median(d); out.append(np.sqrt(np.mean((d[np.abs(d - r) < 2.5] - r) ** 2)) if (np.abs(d - r) < 2.5).sum() >= 10 else np.nan)
    out = np.array(out); return float(np.nanmedian(out)) if np.isfinite(out).any() else None

def write_vtp_lines(path, lines):
    """lines: [(name, kind, points (n,3), radius (n,))]  ->  one PolyData with one polyline each. Point data: radius_mm, branch_id (index in the list), kind (0 lumen, 1 stent axis, 2 tracked leg in the sac)."""
    pts = np.concatenate([l[2] for l in lines]); rad = np.concatenate([l[3] for l in lines])
    bid = np.concatenate([np.full(len(l[2]), i) for i, l in enumerate(lines)]); kind = np.concatenate([np.full(len(l[2]), l[1]) for l in lines])
    offsets = np.cumsum([len(l[2]) for l in lines]); conn = np.arange(len(pts))
    arr = lambda name, dt, d, nc=1: f'<DataArray type="{dt}" Name="{name}" NumberOfComponents="{nc}" format="ascii">' + " ".join(map(str, np.asarray(d).ravel().tolist())) + "</DataArray>"
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n<PolyData>\n')
        f.write(f'<Piece NumberOfPoints="{len(pts)}" NumberOfVerts="0" NumberOfLines="{len(lines)}" NumberOfStrips="0" NumberOfPolys="0">\n')
        f.write("<PointData>\n" + arr("radius_mm", "Float32", rad) + "\n" + arr("branch_id", "Int32", bid) + "\n" + arr("kind", "Int32", kind) + "\n</PointData>\n")
        f.write("<Points>\n" + arr("Points", "Float32", pts, 3) + "\n</Points>\n<Lines>\n" + arr("connectivity", "Int64", conn) + "\n" + arr("offsets", "Int64", offsets) + "\n</Lines>\n")
        f.write("</Piece>\n</PolyData>\n</VTKFile>\n")

def export_compare(out_dir, tube_mm=1.0):
    """Lumen centerlines and stent-axis centerlines side by side, to LOOK at them (3D Slicer / ITK-SNAP / ParaView):
       centerline_labels_compare.nii.gz   31 / 32 / 33 = LUMEN trunk / left / right,  1 / 2 / 3 = STENT-AXIS trunk / left / right,
                                          4 = bifurcation, 5-7 = markers, 10-12 = renals (all as in centerline_labels.nii.gz)
       centerlines_compare.vtp            the same polylines (branch_id: 0-2 lumen trunk/left/right, 3-5 stent trunk/left/right; kind: 0 lumen, 1 stent)
       centerline_compare_README.txt"""
    d = Path(out_dir)
    L, S = np.load(d / "centerlines_lumen.npz"), np.load(d / "centerlines.npz")
    img = sitk.ReadImage(str(d / "image_oriented.nii.gz")); base = sitk.ReadImage(str(d / "centerline_labels.nii.gz")); lab = sitk.GetArrayFromImage(base).astype(np.uint8).copy()
    rep = json.load(open(d / "centerline_refine_report.json")) if (d / "centerline_refine_report.json").exists() else {}
    sp = np.array(img.GetSpacing()); se = m03.ellipsoid(tube_mm, sp); shape = lab.shape
    def draw(P, value):
        t = np.linspace(0, 1, max(2, int(len(P) * 4))); dense = np.stack([np.interp(t, np.linspace(0, 1, len(P)), P[:, k]) for k in range(3)], axis=1)
        ijk = np.round(m03.phys_to_idx(img, dense)[:, ::-1]).astype(int); ok = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
        mm = np.zeros(shape, bool); mm[tuple(ijk[ok].T)] = True
        lab[ndi.binary_dilation(mm, se) & np.isin(lab, (0, 1, 2, 3))] = value
    lines = []
    for i, (n, v) in enumerate((("trunk", 31), ("left", 32), ("right", 33))):
        draw(L[n], v); lines.append((f"lumen_{n}", 0, L[n], L[n + "_radius"]))
    for i, n in enumerate(("trunk", "left", "right")):
        lines.append((f"stent_{n}", 1, S[n], S[n + "_radius"]))
    # the stent-axis tubes keep labels 1-3 of the pipeline label file; lumen tubes are drawn on top of them where they differ (31-33)
    out = sitk.GetImageFromArray(lab); out.CopyInformation(base); sitk.WriteImage(out, str(d / "centerline_labels_compare.nii.gz"))
    write_vtp_lines(str(d / "centerlines_compare.vtp"), lines)
    (d / "centerline_compare_README.txt").write_text(export_compare.__doc__ + "\nOnly the stent-axis polylines (centerlines.npz, labels 1-3) are what steps 06-12 use; the lumen ones are centerlines_lumen.npz.\n")
    print("compare views written:", [l[0] for l in lines])


def refine_to_stent_axis(image_dir, stent_dir, out_dir, iters=3, ramp_mm=20.0, smooth_mm=5.0, max_shift_mm=5.0, max_extend_mm=80, extend_limbs=True):
    """image_dir = step 04 output, stent_dir = step 05 output (stent_struts.nii.gz), out_dir = the stent-axis folder to write (see the module docstring)."""
    ind, outd = Path(image_dir), Path(out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    img = sitk.ReadImage(str(ind / "image_oriented.nii.gz"))
    sp, D, o = np.array(img.GetSpacing()), np.array(img.GetDirection()).reshape(3, 3), np.array(img.GetOrigin())
    st = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(stent_dir) / "stent_struts.nii.gz"))) == 1
    P = o + (np.argwhere(st)[:, ::-1] * sp) @ D.T
    tree = cKDTree(P)
    L = np.load(ind / "centerlines.npz"); bif = L["bif"]
    new, newr, rep = {}, {}, {"strut_voxels": int(len(P))}
    for b in BR:
        C0, R0 = L[b], L[b + "_radius"]
        stats = {}
        C, R = refine(C0, R0, P, tree, iters, ramp_mm, smooth_mm, max_shift_mm, stats)
        ext = 0
        if b != "trunk" and extend_limbs:
            C, R, ext = extend(C, R, P, tree, max_extend_mm)
        # same-slab ring residual before / after (fixed centre) on the lumen-axis slabs
        stats.update(length_lumen_mm=len(C0) - 1, length_stent_mm=len(C) - 1, extended_mm=int(ext), ring_rms_lumen_axis=ring_rms(P, tree, C0, R0),
                     ring_rms_stent_axis=ring_rms(P, tree, C, R if len(R) == len(C) else np.resize(R, len(C))))
        new[b], newr[b] = C, np.resize(R, len(C)).astype(float); rep[b] = stats
        print(f"{b:5s}: valid rings {stats['valid_frac']:.0%}, mean/max shift {stats['mean_shift_mm']:.1f}/{stats['max_shift_mm']:.1f} mm, length {len(C0) - 1} -> {len(C) - 1} mm "
              f"(+{ext} tracked), ring residual {stats['ring_rms_lumen_axis']} -> {stats['ring_rms_stent_axis']} mm")
    # move the Y of the centerlines from the lumen Y to the Y of the stent (utils/stent_bif.py)
    import stent_bif
    bif_new, new2, newr2, brep = stent_bif.rebuild_with_stent_bif(new, newr, bif, P, tree, m03.smooth_resample)
    rep["stent_bif"] = brep
    print(f"stent bifurcation: {brep['stent_bif_arc_mm']} mm above the lumen bifurcation ({brep['two_ring_slabs']} two-ring slabs){'' if brep['moved'] else ' -> lumen Y kept'}")
    if brep["moved"]:
        bif, new, newr = bif_new, new2, newr2
    for b in BR:
        new[b][0] = bif
    # the two limb axes must not run on top of each other (utils/stent_limbs.py)
    import stent_limbs
    new, newr, lrep = stent_limbs.repair_limb_collapse(new, newr, P, tree)
    rep["limb_repair"] = lrep
    print("limb collapse repair:", lrep)
    outlets_changed = False
    from device_anatomy import topology_problem, recover_outlets
    issue = topology_problem(new, newr)
    rep["pelvic_outlets"] = dict(trigger=issue, applied=False)
    # A lumen split alone cannot overturn a divider already located on paired metal rings.
    protected = brep["moved"] and brep["two_ring_slabs"] >= 0.5 * brep["stent_bif_arc_mm"]
    if issue and protected:
        rep["pelvic_outlets"]["review"] = "metal-supported divider retained; assess distal limb occupancy on the final mesh"
    if issue and not protected:
        mask = sitk.ReadImage(str(ind / "mask_oriented.nii.gz"))
        recovered, rr, junction, audit = recover_outlets(new, newr, sitk.GetArrayFromImage(mask) == 1,
                                                          img, m03.smooth_resample, issue)
        rep["pelvic_outlets"] = audit
        if audit["applied"]:
            # Locate the DEVICE divider on the recovered trunk. A lumen split
            # and a device divider are distinct landmarks.
            bif, new, newr, brep = stent_bif.rebuild_with_stent_bif(recovered, rr, junction, P, tree, m03.smooth_resample)
            rep["stent_bif"] = brep
            outlets_changed = True
    if rep["stent_bif"]["moved"] or outlets_changed:
        # the Y moved and the limbs got a new first section: the ARC indices in marker.json (extension zone, metal end; used by step 06 for the metal cutoff) were computed on the
        # step-03 limbs, so recompute them from the stored physical marker points as the nearest index on the NEW limb centerlines (written before the symlink loop below)
        mf = ind / "marker.json"
        if mf.exists():
            mj = json.load(open(mf)); pts_mm = mj.get("points_mm") or {}; changed = {}
            for limb in ("left", "right"):
                r, pp = mj.get(limb) or {}, pts_mm.get(limb) or {}
                arc = lambda p_, C=new[limb]: int(np.argmin(np.linalg.norm(C - np.asarray(p_), axis=1)))
                if r.get("zone") and "ext_start" in pp and "ext_end" in pp:
                    changed[limb + "_zone"] = (r["zone"], [arc(pp["ext_start"]), arc(pp["ext_end"])]); r["zone"] = changed[limb + "_zone"][1]
                if r.get("metal_end") is not None and "metal_end" in pp:
                    changed[limb + "_metal_end"] = (r["metal_end"], arc(pp["metal_end"])); r["metal_end"] = changed[limb + "_metal_end"][1]
            outd.mkdir(parents=True, exist_ok=True)
            temporary_marker = outd / ".marker.json"
            temporary_marker.write_text(json.dumps(mj, indent=1))
            os.replace(temporary_marker, outd / "marker.json")
            rep["marker_arcs_recomputed"] = {k: v for k, v in changed.items()}
            print("marker arcs recomputed for the moved Y:", {k: v for k, v in changed.items()})
    if not (rep["stent_bif"]["moved"] or outlets_changed):
        marker = outd / "marker.json"
        if marker.exists() and not marker.is_symlink():
            marker.unlink()  # replaced by the source marker in the symlink loop below
    # outputs: the whole 04 folder as symlinks, the changed files written
    for f in ind.iterdir():
        t = outd / f.name
        if f.name in ("centerlines.npz", "centerlines.vtp", "centerline_labels.nii.gz", "centerlines.json") or t.exists() or t.is_symlink():
            continue
        os.symlink(os.path.relpath(f.resolve(), t.parent), t)
    np.savez(outd / "centerlines_lumen.npz", **{k: L[k] for k in L.files})
    np.savez(outd / "centerlines.npz", bif=bif, **new, **{k + "_radius": v for k, v in newr.items()})
    m03.write_vtp(str(outd / "centerlines.vtp"), new, newr)
    lab_old = sitk.ReadImage(str(ind / "centerline_labels.nii.gz")); lab = sitk.GetArrayFromImage(lab_old).copy()
    lab[np.isin(lab, (1, 2, 3, 4))] = 0
    t_new = m03.rasterize_tubes(img, lab.shape, new, bif, 1.2)
    lab[(t_new > 0) & (lab == 0)] = t_new[(t_new > 0) & (lab == 0)]
    o_img = sitk.GetImageFromArray(lab.astype(np.uint8)); o_img.CopyInformation(lab_old); sitk.WriteImage(o_img, str(outd / "centerline_labels.nii.gz"))
    info = json.load(open(ind / "centerlines.json")) if (ind / "centerlines.json").exists() else {}
    info["stent_axis_bifurcation_mm"] = np.asarray(bif).tolist()
    info["stent_axis"] = {b: dict(length_mm=float(len(new[b]) - 1), tip_mm=new[b][-1].tolist()) for b in BR}
    json.dump(info, open(outd / "centerlines.json", "w"), indent=2)
    json.dump(rep, open(outd / "centerline_refine_report.json", "w"), indent=2)
    export_compare(outd)
    print("stent-axis centerlines saved to", outd)
