"""
Initial placement of a straight template mesh inside the patient: Y-to-Y overlay + centerline bending (GPU / torch).

Inputs (outputs of the previous steps):
  --image-dir     output of 04_extract_image_centerlines.py (adds marker.json, used for the metal cutoff): centerlines.npz, image_oriented.nii.gz,
                  mask_oriented.nii.gz (run 04 WITHOUT --no-save-oriented)
  --template-dir  output of 03_extract_template_centerlines.py for this template: centerlines.npz
  --obj           the template mesh (.obj, same units/--scale as used for step 03)

Method:
  * Orientation is fixed by the Y: every branch gets a twist-free (parallel-transport) frame that starts from the same
    reference at the bifurcation, the lateral limb separation vector (limb A - limb B, perpendicular to the trunk).
  * Every template vertex is described by (nearest centerline sample s, offsets in that frame) and re-created at the same
    arc length s on the corresponding IMAGE branch, in the image branch's frame. Branches are blended smoothly near the
    bifurcation. This is a rigid alignment at the Y plus a bend of each branch, with the high-res mesh vertices moved directly
    (nothing is voxelized for the result).
  * The ring pattern may sit rotated about the vessel axis by a few degrees relative to the template (the centerline cannot tell,
    the lumen is symmetric): a smooth roll profile per branch is estimated from the metal evidence.
  * The same stent type may be deployed in another size (same struts, other diameter): a radial scale per branch (trunk, limb 1,
    limb 2) is searched together with the axial offset; corner angles change, strut lengths do not.
  * The skeleton junction of the template and of the patient need not sit at the same physical place, so the axial
    offset along the Y is searched (+-25 mm) on the GPU, scored by lumen fit and metal evidence under the template.
  * Left/right is not known: both limb assignments are built, bent and scored (lumen fit, metal evidence under the
    template surface, limb radius, limb length). The better one is kept; if the scores are too close the case is flagged
    and the alternative is saved as well.

Outputs in <out>/<template name>/:
  template_bent.obj            the high-res template in the image's (upright LPS) physical coordinates, chosen hypothesis
  template_bent_alt.obj        the other hypothesis (only written when the decision is uncertain)
  template_bent_qc.nii.gz      voxelized bent vertices on the image grid (--qc-width voxels wide, default 1), QC only
  template_centerlines_bent.npz / .vtp / _labels.nii.gz
                               the template's trunk/left/right centerlines through the same bend, in the image's coordinates:
                               overlay with centerlines.vtp / centerline_labels.nii.gz of step 04
  template_bent_qc_fine.nii.gz (only with --fine-qc) the struts as continuous lines on a fine (0.4 mm) grid around the template, same world coordinates
  image_fine_for_qc.nii.gz     (only with --fine-qc) the image resampled onto that same fine grid, shared by the chosen AND the _alt overlay: load it as the main image and template_bent_qc_fine as
                               the segmentation (a viewer requires identical dimensions)
  template_bent_alt_qc.nii.gz  same for the alternative
  init_report.json             scores of both hypotheses, decision, margin, edge-length stretch statistics per region
"""
import argparse
import csv
import datetime
import importlib
import json
import math
import re
import sys
import types
import types
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

img_cl = importlib.import_module("04_extract_image_centerlines")  # module names starting with a digit cannot be imported with "from"
phys_to_idx = img_cl.phys_to_idx

# ----------------------------------------------------------------------------- default paths (edit for quick runs)
# Used when the script is run without arguments; CLI flags override them.
IMAGE_DIR = "../RESULTS/example_scan/centerlines"
from project_paths import TEMPLATE_DIR as TEMPLATE_LIBRARY, TEMPLATE_CENTERLINES_DIR

TEMPLATE_OBJ = str(TEMPLATE_LIBRARY / "gore_RLT_26.obj")
TEMPLATE_DIR = str(TEMPLATE_CENTERLINES_DIR / "gore_RLT_26")
OUT_DIR = "../RESULTS/example_scan/init"

METAL_FLOOR_HU = 450.0   # absolute lower bound of the metal ramp: wires are bright whatever the contrast; without it a low-contrast scan (lumen ~120 HU) gets a threshold of ~200 HU where soft tissue and bone count as metal
BRANCHES = ("trunk", "left", "right")
EDGE_FLOOR_MM = 0.1  # edge lengths below this are not meaningful strut lengths
SCALE_JUNCTION_W = 10.0   # continuity of the radial scale at the junction: limbs start at the trunk's scale and change smoothly
RPROF_DS = 10.0          # spacing (mm of template arc length) of the radial scale profile control points
POSE_INSIDE_WEIGHT = 0.3  # wall contact: struts lying deep inside the lumen are penalised in the pose search
POSE_INSIDE_TOL_MM = 2.5
ALLOW_METAL_MM = 2.0     # the allowed zone for struts is the contrast lumen PLUS everything within this distance of visible metal (0 = lumen only)
METAL_GATE_REF = 0.3     # metal evidence at which the lumen constraint is fully switched off (0 = never): struts on visible metal may lie outside the contrast lumen
POSE_LUMEN_WEIGHT = 1.0  # weight of the lumen term in the pose search (the metal term has weight 3)
POSE_LUMEN_TOL_MM = 1.5  # struts sit at / just outside the lumen label: no penalty up to this distance in the pose search
SHIFT_WINDOW = None   # (lo, hi): only axial shifts inside this window are searched (set from --stent-dir in main; None = the whole +-max-shift range, the original behaviour)
BLEND_MODE = "axial"  # how the trunk and limb maps are handed over near the junction: "axial" (by position along the axis) or "distance"
MERGED_MM = 0.0      # width of the transition where limb vertices hand over to the trunk map above the image junction (0 = off)


# ----------------------------------------------------------------------------- centerline frames (numpy, tiny)
def load_cl(npz_path):
    d = np.load(npz_path)
    return {k: d[k].astype(np.float64) for k in d.files}


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def limb_separation(cl, a, b, lo=15, hi=45):
    """Mean lateral vector (limb a - limb b) over arc length lo..hi from the bifurcation."""
    n = min(len(cl[a]), len(cl[b]), hi + 1)
    lo = min(lo, n - 1)
    return (cl[a][lo:n] - cl[b][lo:n]).mean(0)


def extend_straight(C, n_total):
    """Extend a 1 mm-sampled centerline along its end tangent to n_total samples."""
    if len(C) >= n_total:
        return C
    t = unit(C[-1] - C[max(0, len(C) - 11)])
    k = np.arange(1, n_total - len(C) + 1)[:, None]
    return np.vstack([C, C[-1] + k * t])


def _transport(N, a, b):
    """Rotate N by the minimal rotation taking unit vector a to b, then make it perpendicular to b."""
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    if s > 1e-9:
        k, ang = v / s, np.arctan2(s, a @ b)
        N = N * np.cos(ang) + np.cross(k, N) * np.sin(ang) + k * (k @ N) * (1 - np.cos(ang))
    return unit(N - (N @ b) * b)


def bishop_frames(C, uref, i0=0):
    """Parallel-transport frames (T, N, B) along C, anchored at index i0 (the bifurcation): N there is uref projected
    perpendicular to the tangent; frames are transported forward and backward from i0."""
    T = unit(np.gradient(C, axis=0))
    T0 = unit(T[i0:i0 + 10].mean(0))
    T[i0:i0 + 10] = T0
    N = np.zeros_like(C)
    N[i0] = unit(uref - (uref @ T0) * T0)
    for i in range(i0 + 1, len(C)):
        N[i] = _transport(N[i - 1], T[i - 1], T[i])
    for i in range(i0 - 1, -1, -1):
        N[i] = _transport(N[i + 1], T[i + 1], T[i])
    return T, N, np.cross(T, N)


def pre_extension(img, branch, pre):
    """Image path just BEFORE the bifurcation end of a branch (needed when the axial shift moves a template point past
    the image junction): a limb continues into the trunk, the trunk into the midline between the limbs."""
    if branch == "trunk":
        n = min(len(img["left"]), len(img["right"]))
        src = 0.5 * (img["left"][:n] + img["right"][:n])
    else:
        src = img["trunk"]
    if len(src) <= pre + 1:
        t = unit(src[min(len(src) - 1, 5)] - src[0])
        src = np.vstack([src, src[-1] + np.arange(1, pre + 2 - len(src) + 1)[:, None] * t]) if len(src) < pre + 2 else src
    return src[pre:0:-1]  # indices pre .. 1 (reversed so the array runs towards the bifurcation)


def touching_length(cl, a, b):
    """Arc length (mm) below the junction over which limb tubes a and b still overlap or touch (gap between their centerlines
    <= 0 after subtracting both radii). Informational: where the lumen splits vs where the stent's own divider is."""
    A, B = cl[a], cl[b]
    d, j = cKDTree(B).query(A)
    gap = d - (cl[a + "_radius"] + cl[b + "_radius"][j])
    pos = np.where(gap > 0)[0]
    return int(pos[0]) if len(pos) else len(A) - 1


def build_branches(tpl, img, pairs, device, pre=40, post=40):
    """pairs: [(template branch, image branch)] for trunk, limb 1, limb 2 (limb 1/2 define the reference vector)."""
    (_, _), (t1, i1), (t2, i2) = pairs
    u_t = limb_separation(tpl, t1, t2)
    u_i = limb_separation(img, i1, i2)
    out = []
    for tb, ib in pairs:
        Ct = tpl[tb]
        core = extend_straight(img[ib], len(Ct) + post)
        Ci = np.vstack([pre_extension(img, ib, pre), core])
        Tt, Nt, Bt = bishop_frames(Ct, u_t)
        Ti, Ni, Bi = bishop_frames(Ci, u_i, i0=pre)
        d = {k: torch.as_tensor(v, dtype=torch.float32, device=device)
             for k, v in dict(Ct=Ct, Tt=Tt, Nt=Nt, Bt=Bt, Ci=Ci, Ti=Ti, Ni=Ni, Bi=Bi).items()}
        d["pre"], d["sign"] = pre, (-1 if tb == "trunk" else 1)  # an axial shift moves limbs and trunk in opposite directions
        out.append(d)
    return out


# ----------------------------------------------------------------------------- the bend (torch)
def _radial_factor(rs, s_t, ds):
    """Radial scale at template arc positions s_t: a scalar, or a profile given at control points every ds mm (linear interpolation)."""
    if isinstance(rs, (int, float)):
        return float(rs)
    prof = rs if torch.is_tensor(rs) else torch.as_tensor(rs, dtype=torch.float32, device=s_t.device)
    if len(prof) == 1:
        return float(prof[0])
    x = (s_t / ds).clamp(0, len(prof) - 1 - 1e-6)
    i0 = x.floor().long()
    w = x - i0
    return (prof[i0] * (1 - w) + prof[i0 + 1] * w)[:, None]


def _lerp_frame(arr, s):
    """Linear interpolation of an (n,3) array at fractional indices s (already within [0, n-1])."""
    i0 = s.floor().long().clamp(max=len(arr) - 2)
    w = (s - i0)[:, None]
    return arr[i0] * (1 - w) + arr[i0 + 1] * w


@torch.no_grad()
def bend_points(P, branches, sigma_mm, shift_mm=0, rscale=None, rroll=None, chunk=200_000):
    """P: (N,3) template points -> (N,3) points in the image. Soft-blend over the three branches.
    shift_mm moves the template along the Y axis relative to the image (limbs +shift, trunk -shift).
    rscale = (trunk, limb 1, limb 2) radial scale of the cross-section offsets about the branch axis: the same stent type in
    another size has the same struts and a different diameter (the corner angles open or close; strut lengths stay).
    rroll = (trunk, limb 1, limb 2) roll angle (radians) of the cross-section about the branch axis: a scalar or a profile along the
    branch. The ring pattern can sit rotated relative to the template by a few degrees; the centerline cannot tell.

    Every vertex gets a CONTINUOUS arc-length position s along the template branch (nearest sample + axial offset), and both the
    centerline and the frame are interpolated linearly between the 1 mm samples. (Snapping to the nearest sample maps each
    1 mm slab rigidly, which opens gaps of offset x curvature x 1 mm at every slab boundary of a bend and stretches the
    struts that cross it.)"""
    out = torch.empty_like(P)
    for s0 in range(0, len(P), chunk):
        p = P[s0:s0 + chunk]
        xs, d2, u_img = [], [], []
        for kb, br in enumerate(branches):
            Ct, Tt, Nt, Bt = br["Ct"], br["Tt"], br["Nt"], br["Bt"]
            dmin, idx = torch.cdist(p, Ct).min(1)
            a = ((p - Ct[idx]) * Tt[idx]).sum(1)
            s_t_raw = idx + a                                           # continuous position along the template branch
            s_t = s_t_raw.clamp(0, len(Ct) - 1)
            Cs, Ts, Ns, Bs = (_lerp_frame(arr, s_t) for arr in (Ct, Tt, Nt, Bt))
            rp = p - Cs
            kr = 1.0 if rscale is None else _radial_factor(rscale[kb], s_t, RPROF_DS)
            b = kr * (rp * Ns).sum(1, keepdim=True)                     # offsets in the cross-section plane (radially scaled)
            c = kr * (rp * Bs).sum(1, keepdim=True)
            if rroll is not None:
                phi = _radial_factor(rroll[kb], s_t, RPROF_DS)           # roll about the branch axis
                if not isinstance(phi, float):
                    cs, sn = torch.cos(phi), torch.sin(phi)
                else:
                    cs, sn = float(np.cos(phi)), float(np.sin(phi))
                b, c = cs * b - sn * c, sn * b + cs * c
            s_i_raw = s_t_raw + br["pre"] + br["sign"] * int(shift_mm)  # the same arc length on the image branch (+ axial shift)
            s_i = s_i_raw.clamp(0, len(br["Ci"]) - 1)
            Ci, Ti, Ni, Bi = (_lerp_frame(br[k], s_i) for k in ("Ci", "Ti", "Ni", "Bi"))
            xs.append(Ci + (s_i_raw - s_i)[:, None] * Ti + b * Ni + c * Bi)   # beyond the ends: continue along the end tangent
            d2.append(dmin ** 2)
            u_img.append(s_i_raw - br["pre"])        # arc length from the IMAGE junction along this branch (< 0: above the junction)
        # the choice between the two LIMBS is hard (they are different tubes; blending their very different maps would drag a
        # vertex on the inner side of one limb towards the other limb); only trunk <-> limb is blended, near the junction
        d2 = torch.stack(d2, 1)                                          # (n, 3): trunk, limb 1, limb 2
        X = torch.stack(xs, 1)                                           # (n, 3, 3)
        limb = (d2[:, 2] < d2[:, 1]).long() + 1                          # nearer limb (1 or 2)
        ar = torch.arange(len(p), device=p.device)
        x_limb, d_limb = X[ar, limb], d2[ar, limb]
        if BLEND_MODE == "axial":
            # hand over from the trunk map to the limb map by the position ALONG THE AXIS, relative to the template junction plane:
            # a ring (a loop around the axis) then gets one and the same blend all around, instead of a blend that depends on the
            # distance of each of its points to the centerlines (which stretched the first rings of the legs)
            Cj, T0 = branches[0]["Ct"][0], branches[0]["Tt"][0]
            u = (((p - Cj) * T0).sum(1) + sigma_mm) / (2 * sigma_mm)
            u = u.clamp(0, 1)
            wt0 = u * u * (3 - 2 * u)
            w = torch.stack([wt0, 1 - wt0], dim=1)
        else:
            w = torch.softmax(-torch.stack([d2[:, 0], d_limb], 1) / (2 * sigma_mm ** 2), dim=1)
        if MERGED_MM > 0:
            # a limb vertex that lies ABOVE the image junction (the stent's limbs start above the point where the lumen splits:
            # in the merged part the limbs hang side by side) must ride on the trunk map, which keeps its lateral offset from the
            # trunk axis. Mapped with its own limb frame it would collapse onto the trunk axis, on top of the other limb.
            u_limb = torch.stack(u_img, 1)[ar, limb]
            w_merge = torch.sigmoid(-u_limb / (MERGED_MM / 2))
            wt = 1 - (1 - w[:, :1]) * (1 - w_merge[:, None])
            w = torch.cat([wt, 1 - wt], dim=1)
        out[s0:s0 + chunk] = w[:, :1] * X[:, 0] + w[:, 1:] * x_limb
    return out


# ----------------------------------------------------------------------------- metal cutoff at the extension marker
# In the post-op image a docked limb extension adds a second stent below the main body. The template has no extension, so that metal can
# not be explained and would only distort fit and scores. Step 04 detects per image limb the START of the extension (marker.json, first
# dense-strut zone) or, for a limb without extension, the end of its metal. Everything beyond is treated as non-existing: the CT HU there
# is set below the metal ramp, so the soft metal evidence, the metal points and the 'allowed' zone around metal never see it.
CUTOFF = "auto"            # "auto": use marker.json of the image folder if present; "off"
CUTOFF_MARGIN_MM = 6.0     # radius of the excluded tube = max lumen radius of the limb beyond the marker + this


def cutoff_excluded(image_dir, sp, D, origin, off_xyz, shape_zyx):
    """Boolean mask (crop grid, z y x) of the voxels beyond the extension marker of each limb, or None. Returns (mask, message)."""
    if CUTOFF == "off":
        return None, "cutoff: off"
    mf, cf = Path(image_dir) / "marker.json", Path(image_dir) / "centerlines.npz"
    if not mf.exists() or not cf.exists():
        return None, f"cutoff: off (no marker.json in {image_dir}: run 04_extract_image_centerlines.py)"
    mj, cl = json.load(open(mf)), np.load(cf)
    excl = np.zeros(shape_zyx, bool)
    parts = []
    for limb, other in (("left", "right"), ("right", "left")):
        r = mj.get(limb) or {}
        if r.get("zone"):
            s0, what = int(r["zone"][0]), "extension zone start"
        elif r.get("metal_end") is not None:
            s0, what = int(r["metal_end"]) + 5, "end of metal + 5 mm"
        else:
            continue
        C, rad = cl[limb], cl[limb + "_radius"]
        if s0 >= len(C) - 1:
            continue
        R = float(rad[s0:].max()) + CUTOFF_MARGIN_MM
        a0 = max(0, s0 - int(R) - 2)                      # centerline samples above the cut too, so the cut is a plane across the limb
        pts, arcs = C[a0:], np.arange(a0, len(C))
        ijk = ((pts - origin) @ D) / sp - off_xyz           # crop voxel coordinates (x, y, z)
        lo_ = np.maximum(np.floor(ijk.min(0) - R / sp).astype(int), 0)
        hi_ = np.minimum(np.ceil(ijk.max(0) + R / sp).astype(int) + 1, np.array(shape_zyx)[::-1])
        gx, gy, gz = np.meshgrid(*[np.arange(lo_[k], hi_[k]) for k in range(3)], indexing="ij")
        vox = np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(float)
        P = origin + ((vox + off_xyz) * sp) @ D.T
        d_this, j = cKDTree(pts).query(P)
        d_oth, _ = cKDTree(cl[other]).query(P)             # never cut metal that is nearer to the other limb
        sel = (d_this <= R) & (arcs[j] >= s0) & (d_this <= d_oth)
        ii = vox[sel].astype(int)
        excl[ii[:, 2], ii[:, 1], ii[:, 0]] = True
        parts.append(f"{limb} limb from arc {s0} mm ({what})")
    if not parts:
        return None, "cutoff: nothing to cut (no extension zone / metal end in marker.json)"
    return excl, "cutoff: CT metal beyond the extension marker is treated as non-existing: " + "; ".join(parts) + f" ({int(excl.sum())} voxels)"


# ----------------------------------------------------------------------------- image side volumes (cropped, on the GPU)
class ImageVolumes:
    def __init__(self, image_dir, device, margin_mm=40.0):
        d = Path(image_dir)
        for f in ("image_oriented.nii.gz", "mask_oriented.nii.gz"):
            if not (d / f).exists():
                raise FileNotFoundError(f"{d / f} missing: run 04_extract_image_centerlines.py without --no-save-oriented")
        self.img = sitk.ReadImage(str(d / "image_oriented.nii.gz"))
        msk = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "mask_oriented.nii.gz")))
        hu = sitk.GetArrayFromImage(self.img).astype(np.float32)
        lumen = msk == 1
        self.device = device
        self.sp = np.array(self.img.GetSpacing())
        self.D = np.array(self.img.GetDirection()).reshape(3, 3)
        self.origin = np.array(self.img.GetOrigin())

        # crop around the lumen (zyx slices)
        sl = ndi.find_objects(lumen.astype(np.uint8))[0]
        m = np.ceil(margin_mm / self.sp[::-1]).astype(int)
        sl = tuple(slice(max(0, s.start - mm), min(n, s.stop + mm)) for s, mm, n in zip(sl, m, lumen.shape))
        self.crop = sl
        self.off_xyz = np.array([sl[2].start, sl[1].start, sl[0].start], float)
        lum_c, hu_c = lumen[sl], hu[sl]
        self.shape_zyx = lum_c.shape

        # soft metal evidence: bright voxels well above the lumen contrast, max-pooled so sub-voxel wires still register
        ref = hu[lumen]
        med = float(np.median(ref))
        sig = 1.4826 * float(np.median(np.abs(ref - med)))
        lo, hi = max(med + 3 * sig, METAL_FLOOR_HU), max(med + 600.0, 1200.0)
        excl, self.cutoff_info = cutoff_excluded(image_dir, self.sp, self.D, self.origin, self.off_xyz, hu_c.shape)
        print(self.cutoff_info)
        if excl is not None:
            hu_c = hu_c.copy()
            hu_c[excl] = np.minimum(hu_c[excl], lo - 1.0)

        # distance (mm) from every voxel to the lumen: 0 inside (the only CPU-heavy step)
        edt = ndi.distance_transform_edt(~lum_c, sampling=self.sp[::-1]).astype(np.float32)
        self.dist = torch.as_tensor(edt, device=device)[None, None]
        # allowed zone for the struts: the contrast lumen plus everything near VISIBLE metal. The stent can lie beyond the contrast
        # lumen (infolded graft, non-contrast tissue between lumen and stent); where the CT shows the metal, that is the better evidence.
        self.allowed_c = lum_c
        if ALLOW_METAL_MM > 0:
            met = (hu_c - lo) / (hi - lo) > 0.3
            near_metal = ndi.distance_transform_edt(~met, sampling=self.sp[::-1]) <= ALLOW_METAL_MM
            self.allowed_c = lum_c | near_metal
            edt_a = ndi.distance_transform_edt(~self.allowed_c, sampling=self.sp[::-1]).astype(np.float32)
            self.dist_allowed = torch.as_tensor(edt_a, device=device)[None, None]
        else:
            self.dist_allowed = self.dist
        depth = ndi.distance_transform_edt(lum_c, sampling=self.sp[::-1]).astype(np.float32)   # mm inside the lumen, 0 outside
        self.depth = torch.as_tensor(depth, device=device)[None, None]

        t = torch.as_tensor(hu_c, device=device)[None, None]
        self.hu, self.lo, self.hi, self.lumen_c = t, lo, hi, lum_c  # raw crop, metal ramp, lumen crop (used by step 07)
        t = F.max_pool3d(t, 3, 1, 1)
        self.metal = ((t - lo) / (hi - lo)).clamp(0, 1)
        print(f"image: lumen median {med:.0f} HU (sigma {sig:.0f}), metal evidence ramps {lo:.0f} -> {hi:.0f} HU, "
              f"crop {self.shape_zyx}")

        self.lumen_radius_ok = True

    def _grid(self, P):
        """(N,3) physical mm (torch) -> grid_sample coordinates in the cropped volume."""
        sp = torch.as_tensor(self.sp, dtype=P.dtype, device=P.device)
        D = torch.as_tensor(self.D, dtype=P.dtype, device=P.device)
        o = torch.as_tensor(self.origin, dtype=P.dtype, device=P.device)
        off = torch.as_tensor(self.off_xyz, dtype=P.dtype, device=P.device)
        idx = ((P - o) @ D) / sp - off
        size = torch.as_tensor(self.shape_zyx[::-1], dtype=P.dtype, device=P.device)
        return (2 * idx / (size - 1) - 1)[None, :, None, None, :]

    def depth_sample(self, P):
        return self.sample(self.depth, P)

    def sample(self, vol, P):
        return F.grid_sample(vol, self._grid(P), mode="bilinear", padding_mode="border", align_corners=True).reshape(-1)

    def voxelize(self, P, width=1):
        """QC label on the full image grid: voxels containing bent vertices (width 3 dilates them by one voxel)."""
        sp = torch.as_tensor(self.sp, dtype=P.dtype, device=P.device)
        D = torch.as_tensor(self.D, dtype=P.dtype, device=P.device)
        o = torch.as_tensor(self.origin, dtype=P.dtype, device=P.device)
        off = torch.as_tensor(self.off_xyz, dtype=P.dtype, device=P.device)
        ijk = torch.round(((P - o) @ D) / sp - off).long()
        size = torch.as_tensor(self.shape_zyx[::-1], device=P.device)
        ok = ((ijk >= 0) & (ijk < size)).all(1)
        ijk = ijk[ok]
        vol = torch.zeros(self.shape_zyx, device=P.device)
        vol[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = 1
        if width > 1:
            vol = F.max_pool3d(vol[None, None], width, 1, width // 2)[0, 0]
        vol = (vol > 0).cpu().numpy()
        full = np.zeros(sitk.GetArrayFromImage(self.img).shape, np.uint8)
        full[self.crop] = vol
        out = sitk.GetImageFromArray(full)
        out.CopyInformation(self.img)
        return out


# ----------------------------------------------------------------------------- scoring of a hypothesis
def score_hypothesis(Xs, vols, tpl, img, pairs):
    terms = {}
    d = vols.sample(vols.dist, Xs)
    terms["lumen_outside_mm"] = float(d.mean())          # lower is better
    terms["frac_outside_lumen"] = float((d > 0.5).float().mean())
    terms["metal_evidence"] = float(vols.sample(vols.metal, Xs).mean())  # higher is better

    rad, length = [], []
    for tb, ib in pairs[1:]:  # the two limbs
        n = min(len(tpl[tb + "_radius"]), len(img[ib + "_radius"]))
        if n > 20:
            rad.append(np.abs(tpl[tb + "_radius"][10:n - 5] - img[ib + "_radius"][10:n - 5]).mean())
        length.append(max(0.0, (len(tpl[tb]) - 1) - (len(img[ib]) - 1)))  # template limb longer than the visible image limb
    terms["limb_radius_diff_mm"] = float(np.mean(rad)) if rad else 0.0     # lower is better
    terms["limb_too_long_mm"] = float(np.sum(length))                      # lower is better
    return terms


def _pose_cost(Vsub, branches, vols, sigma_mm, shift, rscale, rroll=None):
    X = bend_points(Vsub, branches, sigma_mm, shift, rscale, rroll)
    mv = vols.sample(vols.metal, X)
    gate = (mv / METAL_GATE_REF).clamp(0, 1) if METAL_GATE_REF > 0 else torch.zeros_like(mv)   # struts ON visible metal: lumen constraint off
    d = float((torch.relu(vols.sample(vols.dist_allowed, X) - POSE_LUMEN_TOL_MM) * (1 - gate)).mean())  # struts may sit up to a tolerance outside the label
    m = float(mv.mean())
    inside = float(torch.relu(vols.depth_sample(X) - POSE_INSIDE_TOL_MM).mean())  # a stent presses on the wall: not deep inside
    return POSE_LUMEN_WEIGHT * d + POSE_INSIDE_WEIGHT * inside - 3.0 * m, d, m


def refine_radial_profile(Vsub, branches, vols, sigma_mm, shift, rglobal, rrange, step=0.025, span=6, sweeps=2, lam=2.0):
    """The stent is compressed differently along its length (a neck sealed against the wall, a body in a sac): refine the global
    radial scale of each branch into a smooth profile (control points every RPROF_DS mm of template arc length). Coordinate
    descent on the pose cost plus a smoothness penalty between neighbouring control points."""
    lo, hi = rrange
    profs = [[float(rglobal[k])] * (int(np.ceil((len(br["Ct"]) - 1) / RPROF_DS)) + 1) for k, br in enumerate(branches)]

    def total(pr):
        sm = sum((a - b) ** 2 for p in pr for a, b in zip(p[:-1], p[1:]))
        jc = (pr[0][0] - pr[1][0]) ** 2 + (pr[0][0] - pr[2][0]) ** 2   # the three branches meet at the junction: no jump in scale there
        return _pose_cost(Vsub, branches, vols, sigma_mm, shift, pr)[0] + lam * sm + SCALE_JUNCTION_W * jc

    cur = total(profs)
    for _ in range(sweeps):
        for k in range(len(profs)):
            for j in range(len(profs[k])):
                best_v, best_c = profs[k][j], cur
                for d in range(-span, span + 1):
                    v = float(np.clip(profs[k][j] + d * step, lo, hi))
                    if v == profs[k][j]:
                        continue
                    old = profs[k][j]
                    profs[k][j] = v
                    c = total(profs)
                    profs[k][j] = old
                    if c < best_c - 1e-6:
                        best_v, best_c = v, c
                profs[k][j], cur = best_v, best_c
    return profs


def refine_roll(Vsub, branches, vols, sigma_mm, shift, rscale, max_deg, step_deg=2.5, span=6, sweeps=2, lam=5.0):
    """Roll of the ring pattern about each branch axis (radians, profile along the branch). The lumen is rotationally symmetric, so
    only the metal evidence can see it. First a coarse constant roll per branch, then a smooth profile (control points every
    RPROF_DS mm) by coordinate descent with a smoothness penalty."""
    n_ctrl = [int(np.ceil((len(br["Ct"]) - 1) / RPROF_DS)) + 1 for br in branches]
    prof = [[0.0] * n for n in n_ctrl]
    lim = np.deg2rad(max_deg)

    def total(pr):
        sm = sum((a - b) ** 2 for p in pr for a, b in zip(p[:-1], p[1:]))
        return _pose_cost(Vsub, branches, vols, sigma_mm, shift, rscale, pr)[0] + lam * sm

    cur = total(prof)
    for _ in range(2):                                          # coarse: one roll per branch
        for k in range(len(prof)):
            best_v, best_c = prof[k][0], cur
            for v in np.deg2rad(np.arange(-max_deg, max_deg + 1e-6, 5.0)):
                trial = [list(p) for p in prof]
                trial[k] = [float(v)] * n_ctrl[k]
                c = total(trial)
                if c < best_c - 1e-6:
                    best_v, best_c = float(v), c
            prof[k], cur = [best_v] * n_ctrl[k], best_c
    step = np.deg2rad(step_deg)
    for _ in range(sweeps):                                     # fine: profile along each branch
        for k in range(len(prof)):
            for j in range(n_ctrl[k]):
                best_v, best_c = prof[k][j], cur
                for d in range(-span, span + 1):
                    v = float(np.clip(prof[k][j] + d * step, -lim, lim))
                    if v == prof[k][j]:
                        continue
                    old = prof[k][j]
                    prof[k][j] = v
                    c = total(prof)
                    prof[k][j] = old
                    if c < best_c - 1e-6:
                        best_v, best_c = v, c
                prof[k][j], cur = best_v, best_c
    return prof


def search_shift(Vsub, branches, vols, sigma_mm, max_shift_mm, step_mm=2, verbose=False, rscale=None, rrange=None, rstep=0.025, profile=True, roll_deg=0.0):
    """Search of the pose of the template along the vessel and across it: the axial offset (lumen fit: template inside the
    lumen, plus metal evidence under the template) and, if rrange=(lo, hi) is given, a radial scale per branch (the same stent
    type in another size). Coordinate search: shift, then each branch's scale, then the shift again.
    Returns (shift, rscale)."""
    rscale = [1.0, 1.0, 1.0] if rscale is None else list(rscale)
    shifts = range(-int(max_shift_mm), int(max_shift_mm) + 1, step_mm)
    in_window = (lambda v: True) if SHIFT_WINDOW is None else (lambda v: SHIFT_WINDOW[0] <= v <= SHIFT_WINDOW[1])
    shifts = [v for v in shifts if in_window(v)]

    def best_shift(rs, narrow=None):
        cand = shifts if narrow is None else [v for v in range(narrow - 4, narrow + 5, 1) if in_window(v)]
        res = [(sh,) + _pose_cost(Vsub, branches, vols, sigma_mm, sh, rs) for sh in cand]
        return min(res, key=lambda t: t[1]), res

    (sh, cost, _, _), curve = best_shift(rscale)
    if verbose:
        print("  axial shift curve (shift mm: cost = lumen_outside - 3*metal | lumen_outside, metal); lower cost is better:")
        for s_, c, d, m in curve:
            print(f"    {s_:+4d}: {c:+.3f} | {d:.3f}, {m:.3f}" + ("   <- best" if s_ == sh else ""))
        flat = max(c for _, c, _, _ in curve) - cost
        print(f"  cost range over the search: {flat:.3f}" + ("  (flat: the shift is poorly determined)" if flat < 0.05 else "")
              + ("  WARNING: best shift is at the edge of the search range" if abs(sh) >= int(max_shift_mm) - step_mm else ""))
    if rrange is not None:
        grid = np.arange(rrange[0], rrange[1] + 1e-9, rstep)
        for _ in range(2):
            for k in range(3):
                best = None
                for v in grid:
                    trial = list(rscale)
                    trial[k] = float(v)
                    c = _pose_cost(Vsub, branches, vols, sigma_mm, sh, trial)[0]
                    if best is None or c < best[0] - 1e-6:
                        best = (c, float(v))
                rscale[k] = best[1]
            (sh, cost, _, _), _ = best_shift(rscale, narrow=sh)
        if profile:
            rscale = refine_radial_profile(Vsub, branches, vols, sigma_mm, sh, rscale, rrange, rstep)
    rroll = refine_roll(Vsub, branches, vols, sigma_mm, sh, rscale, roll_deg) if roll_deg > 0 else None
    return sh, rscale, rroll


def decide(t1, t2, uncertain_below=0.15, use_radius=True):
    """Vote per term: confidence in (-1, 1), positive favours hypothesis 1."""
    def low(k, eps):   # lower is better
        return (t2[k] - t1[k]) / (t1[k] + t2[k] + eps)

    conf = {
        "lumen_outside_mm": low("lumen_outside_mm", 0.1),
        "metal_evidence": (t1["metal_evidence"] - t2["metal_evidence"]) / (t1["metal_evidence"] + t2["metal_evidence"] + 1e-3),
        "limb_radius_diff_mm": low("limb_radius_diff_mm", 0.2),
        "limb_too_long_mm": low("limb_too_long_mm", 1.0),
    }
    if "limb_scale_dev" in t1 and "limb_scale_dev" in t2:   # a wrong limb assignment must stretch the limbs to unlikely sizes
        conf["limb_scale_dev"] = low("limb_scale_dev", 0.02)
    # with the radial scale search on, diameter differences are absorbed by the scale, so the raw radius comparison would double count
    w = {"lumen_outside_mm": 1.0, "metal_evidence": 1.0, "limb_radius_diff_mm": 0.5 if use_radius else 0.0, "limb_too_long_mm": 0.5,
         "limb_scale_dev": 0.5}
    overall = sum(w[k] * conf[k] for k in conf) / sum(w[k] for k in conf)
    return (1 if overall >= 0 else 2), float(overall), abs(overall) < uncertain_below, conf


# ----------------------------------------------------------------------------- QC rasterization of the struts
@torch.no_grad()
def edge_points(X, edges, step_mm=0.4, max_samples=24, chunk=200_000):
    """Points sampled along every mesh edge (>= one per step_mm), so struts become continuous lines instead of dots."""
    e = torch.as_tensor(np.array(edges), dtype=torch.long, device=X.device)
    longest = float((X[e[:, 0]] - X[e[:, 1]]).norm(dim=1).max())
    k = int(min(max_samples, max(2, np.ceil(longest / step_mm) + 1)))
    t = torch.linspace(0, 1, k, device=X.device).view(1, k, 1)
    out = []
    for s in range(0, len(e), chunk):
        a, b = X[e[s:s + chunk, 0]][:, None], X[e[s:s + chunk, 1]][:, None]
        out.append((a * (1 - t) + b * t).reshape(-1, 3))
    return torch.cat([X] + out)


@torch.no_grad()
def fine_bounds(point_sets, margin_mm=5.0):
    """Common bounding box of several point sets, so that all their fine QC volumes share one grid."""
    lo = torch.stack([P.min(0).values for P in point_sets]).min(0).values - margin_mm
    hi = torch.stack([P.max(0).values for P in point_sets]).max(0).values + margin_mm
    return lo, hi


@torch.no_grad()
def fine_qc_image(P, spacing_mm, bounds):
    """Voxelize points on a fine axis-aligned (LPS) grid with the given (lo, hi) bounds; world coordinates match the image."""
    lo, hi = bounds
    size = torch.ceil((hi - lo) / spacing_mm).long()
    ijk = torch.floor((P - lo) / spacing_mm).long()
    vol = torch.zeros(tuple(size.flip(0).tolist()), dtype=torch.uint8, device=P.device)
    vol[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = 1
    out = sitk.GetImageFromArray(vol.cpu().numpy())
    out.SetSpacing((spacing_mm,) * 3)
    out.SetOrigin(tuple(float(v) + spacing_mm / 2 for v in lo.cpu()))   # voxel i covers [lo + i*s, lo + (i+1)*s): its centre is half a voxel further
    return out


# ----------------------------------------------------------------------------- strut-length (stretch) statistics
@torch.no_grad()
def vertex_regions(V, tpl, near_bif_mm=20.0, chunk=200_000):
    """Region of each template vertex: 0 trunk, 1 left limb, 2 right limb (nearest centerline); +3 if within near_bif_mm of the bifurcation."""
    cls = [torch.as_tensor(tpl[b], dtype=torch.float32, device=V.device) for b in BRANCHES]
    bif = torch.as_tensor(tpl["bif"], dtype=torch.float32, device=V.device)
    lab = torch.empty(len(V), dtype=torch.long, device=V.device)
    for s in range(0, len(V), chunk):
        p = V[s:s + chunk]
        d = torch.stack([torch.cdist(p, c).min(1).values for c in cls], 1)
        lab[s:s + chunk] = d.argmin(1)
    lab[(V - bif).norm(dim=1) < near_bif_mm] += 3
    return lab


@torch.no_grad()
def edge_stretch(V, X, edges, regions):
    """Ratio bent/original length per mesh edge, summarised per region."""
    e = torch.as_tensor(np.array(edges), dtype=torch.long, device=V.device)  # np.array: edges_unique is read-only
    l0 = (V[e[:, 0]] - V[e[:, 1]]).norm(dim=1)
    # relative to max(original length, EDGE_FLOOR_MM): tiny edges (cap fans, wall thickness of hollow struts) would otherwise
    # show huge ratios for sub-voxel movements
    ratio = 1.0 + ((X[e[:, 0]] - X[e[:, 1]]).norm(dim=1) - l0) / l0.clamp_min(EDGE_FLOOR_MM)
    ok = l0 > 1e-6
    names = ["trunk", "left", "right", "trunk_near_bif", "left_near_bif", "right_near_bif"]
    out = {}
    for k, name in enumerate(["all"] + names):
        sel = ok if k == 0 else ok & (regions[e[:, 0]] == k - 1)
        r = ratio[sel]
        if len(r) < 10:
            continue
        q = torch.quantile(r[:2_000_000], torch.tensor([0.05, 0.5, 0.95], device=r.device))
        out[name] = dict(edges=int(len(r)), p5=float(q[0]), median=float(q[1]), p95=float(q[2]),
                         frac_stretched_gt_1p1=float((r > 1.1).float().mean()), frac_compressed_lt_0p9=float((r < 0.9).float().mean()))
    return out


# ----------------------------------------------------------------------------- scores (stored for every case)
REGION_NAMES = ["trunk", "left_leg", "right_leg", "trunk_near_bif", "left_near_bif", "right_near_bif"]
SCORES_CSV_DEFAULT = str(Path(__file__).resolve().parents[1] / "scores_all.csv")
CSV_COLUMNS = ["time", "step", "case", "template", "tag", "hypothesis", "is_best", "score", "metal_evidence", "frac_on_metal", "lumen_outside_mm",
               "frac_outside_lumen", "metal_coverage_2mm", "frac_edges_stretched_gt_1p1", "flipped_fraction", "cutoff", "out_dir"]


def case_name_from(image_dir):
    """example_scan_centerlines -> example_scan"""
    return re.sub(r"_centerlines.*$", "", Path(str(image_dir).rstrip("/")).name)


@torch.no_grad()
def region_scores(X, vols, regions):
    """Per region of the template (trunk / legs / near the bifurcation): fraction of vertices on metal, mean metal evidence, fraction
    outside the contrast lumen (>0.5 mm), measured on the cut image (metal beyond the extension marker already removed)."""
    m = vols.sample(vols.metal, X)
    d = vols.sample(vols.dist, X)
    out = {}
    for k, n in enumerate(REGION_NAMES):
        sel = regions == k
        if int(sel.sum()) < 10:
            continue
        out[n] = dict(vertices=int(sel.sum()), frac_on_metal=float((m[sel] > 0.3).float().mean()), metal_evidence=float(m[sel].mean()),
                      frac_outside_lumen=float((d[sel] > 0.5).float().mean()))
    return out


def _txt(d, ind=0):
    lines = []
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(" " * ind + f"{k}:")
            lines += _txt(v, ind + 2)
        elif isinstance(v, float):
            lines.append(" " * ind + f"{k}: {v:.4f}")
        elif isinstance(v, (list, tuple)) and len(v) > 12:
            lines.append(" " * ind + f"{k}: [{len(v)} values]")
        else:
            lines.append(" " * ind + f"{k}: {v}")
    return lines


def save_scores(out_dir, payload, csv_rows, csv_path):
    """scores.json + scores.txt in the output folder, and one row per result appended to a CSV that collects every case."""
    payload = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), **payload)
    with open(Path(out_dir) / "scores.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
    with open(Path(out_dir) / "scores.txt", "w") as f:
        f.write("\n".join(_txt({k: v for k, v in payload.items() if k != "settings"})) + "\n")
    if csv_path and csv_rows:
        new = not Path(csv_path).exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if new:
                w.writeheader()
            for r in csv_rows:
                w.writerow({c: r.get(c, "") for c in CSV_COLUMNS})
        print(f"scores appended to {csv_path}")
    print(f"scores saved to {Path(out_dir) / 'scores.json'} (and scores.txt)")


# ----------------------------------------------------------------------------- physics bend (--physics)
# The template is bent FROM THE STRAIGHT shape towards the plain centerline bend (used only as a target position per vertex) in K
# steps; in every step an embedded deformation graph is optimised so that mesh edges keep their ORIGINAL length (strut lengths),
# straight struts stay straight, neighbouring graph nodes move consistently, and the vertices stay near the target (weakly near
# the bifurcation, strongly elsewhere). Reuses the graph machinery of step 07, imported lazily (06 imports this module).
class _LazyReg:
    def __getattr__(self, name):
        return getattr(importlib.import_module("07_register_template_to_image"), name)


reg = _LazyReg()


# ----------------------------------------------------------------------------- per-vertex anchor weight
@torch.no_grad()
def anchor_weights(V_orig, bif, free_mm, stiff_mm, w_free, w_stiff):
    """Anchor weight per vertex from its distance (in the ORIGINAL template) to the template bifurcation: w_free within free_mm,
    w_stiff beyond stiff_mm, smooth (smoothstep) in between."""
    d = (V_orig - bif).norm(dim=1)
    u = ((d - free_mm) / max(stiff_mm - free_mm, 1e-6)).clamp(0, 1)
    s = u * u * (3 - 2 * u)
    return w_free + (w_stiff - w_free) * s


# ----------------------------------------------------------------------------- solver
def _kabsch(A, B):
    """Rigid (R, t) that maps point set A onto B (least squares)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vh = torch.linalg.svd((A - ca).T @ (B - cb))
    d = torch.sign(torch.det(Vh.T @ U.T))
    R = Vh.T @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ U.T
    return R, cb - R @ ca


def _run_stages(X, target, L0, edges, lam, prior, args, device, iter_scale=1.0, verbose=True, tag=""):
    e0, e1 = edges[:, 0], edges[:, 1]
    nodes_log = {}
    for si, (iters, node_mm) in enumerate(zip(args.iters, args.node_mm)):
        iters = max(10, int(round(iters * iter_scale)))
        Ps = X.detach()
        G, idx, w, pairs = reg.build_graph(Ps, node_mm)
        if verbose:
            print(f"  {tag}stage {si + 1}/{len(args.node_mm)}: {len(G)} graph nodes (~{node_mm:g} mm), {iters} its")
        t = torch.zeros(len(G), 3, device=device, requires_grad=True)
        r = torch.zeros(len(G), 3, device=device, requires_grad=True)
        opt = torch.optim.Adam([{"params": [t], "lr": args.lr_t}, {"params": [r], "lr": args.lr_r}])
        w_iso = args.w_iso * (1 + si)                     # tighten the strut lengths as the graph gets finer
        for it in range(iters):
            opt.zero_grad()
            Xd, R = reg.deform(Ps, G, idx, w, t, r)
            ratio = 1.0 + ((Xd[e0] - Xd[e1]).norm(dim=1) - L0) / L0.clamp_min(EDGE_FLOOR_MM)
            l_iso = 2 * F.huber_loss(ratio, torch.ones_like(ratio), delta=args.iso_delta)
            l_anchor = (lam * ((Xd - target) ** 2).sum(1)).mean()
            Gi, Gj = G[pairs[:, 0]], G[pairs[:, 1]]
            res = (R[pairs[:, 0]] @ (Gj - Gi)[..., None])[..., 0] + Gi + t[pairs[:, 0]] - (Gj + t[pairs[:, 1]])
            l_smooth = (res ** 2).sum(1).mean()
            loss = w_iso * l_iso + args.w_anchor * l_anchor + args.w_smooth * l_smooth
            l_bend = torch.zeros((), device=device)
            if prior is not None and len(prior["idx"]) and args.w_bend > 0:
                l_bend = F.relu(reg.bend_sin(Xd, prior) - prior["sin0"]).pow(2).mean()
                loss = loss + args.w_bend * l_bend
            loss.backward()
            opt.step()
            if verbose and (it == 0 or it == iters - 1):
                print(f"    it {it:3d}  iso {l_iso.item():.5f}  anchor {l_anchor.item():.4f}  smooth {l_smooth.item():.4f}  bend {l_bend.item():.5f}")
        with torch.no_grad():
            X = reg.deform(Ps, G, idx, w, t, r)[0]
        nodes_log.update({f"{tag}stage{si + 1}_nodes": G.cpu().numpy(), f"{tag}stage{si + 1}_t": t.detach().cpu().numpy(),
                          f"{tag}stage{si + 1}_r": r.detach().cpu().numpy()})
    return X, nodes_log


def physics_project(P0, L0, edges, lam, prior, args, device, verbose=True, V_orig=None):
    """P0: step-03 bent vertices = TARGET positions (a guide, not the answer).
    args.continuation = 0: start from P0 and remove the stretch afterwards (bend first, fix physics later).
    args.continuation = K > 0 (needs V_orig): start from the straight ORIGINAL template (all strut lengths perfect), rigidly aligned,
    and move it towards the targets in K steps (target_k = rigid + k/K * (P0 - rigid)); the strut-length constraint is active in every
    step, so the mesh never passes through a stretched / torn state. Returns (X, nodes_log)."""
    K = int(getattr(args, "continuation", 0))
    if K > 0:
        assert V_orig is not None, "continuation needs the original template vertices"
        R, tr = _kabsch(V_orig, P0)
        X0 = V_orig @ R.T + tr
        X, nodes_log = X0.clone(), {}
        for k in range(1, K + 1):
            target = X0 + (k / K) * (P0 - X0)
            X, nl = _run_stages(X, target, L0, edges, lam, prior, args, device, iter_scale=1.0 / K if k < K else 1.0,
                                verbose=verbose, tag=f"[{k}/{K}] ")
            nodes_log.update(nl)
    else:
        X, nodes_log = _run_stages(P0.clone(), P0, L0, edges, lam, prior, args, device, verbose=verbose)
    if args.repair_iters > 0 and args.repair_tol > 0:
        X = reg.repair_edges(X, edges, L0, args.repair_tol, args.repair_iters, args.repair_anchor)
    return X, nodes_log


SOLVER_DEFAULTS = dict(free_mm=15.0, stiff_mm=35.0, anchor_free=0.01, anchor_stiff=0.5, w_anchor=1.0, node_mm=[8.0, 5.0, 3.0, 2.0],
                       iters=[100, 100, 120, 120], lr_t=0.3, lr_r=0.01, iso_delta=0.2, w_iso=200.0, w_smooth=2.0, w_bend=20.0,
                       bend_scale_mm=3.0, repair_tol=0.05, repair_iters=0, repair_anchor=0.02, continuation=4)


HARDER = dict(w_iso=1000.0, iso_delta=1000.0, repair_tol=0.01, repair_iters=300)   # --harder: quadratic (not robust) edge penalty, 5x weight, 1% final projection


def project_bent(P0, V_orig, edges, tpl, device, prior=None, **overrides):
    """Library entry point (used by step 06 with --physics): physically correct the bent vertices P0 of the template V_orig.
    edges: (E,2) long tensor on `device`; tpl: step 03 template centerlines (for the bifurcation). Returns the corrected vertices."""
    a = types.SimpleNamespace(**{**SOLVER_DEFAULTS, **overrides})
    L0 = (V_orig[edges[:, 0]] - V_orig[edges[:, 1]]).norm(dim=1)
    bif = torch.as_tensor(tpl["bif"], dtype=torch.float32, device=device)
    lam = anchor_weights(V_orig, bif, a.free_mm, a.stiff_mm, a.anchor_free, a.anchor_stiff)
    if prior is None:
        prior = reg.build_bend_prior(V_orig, a.bend_scale_mm, device)
    return physics_project(P0, L0, edges, lam, prior, a, device, V_orig=V_orig)[0]


# ----------------------------------------------------------------------------- main
def save_mesh(path, V, Fc):
    trimesh.Trimesh(vertices=V, faces=Fc, process=False).export(str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", default=IMAGE_DIR, help="output directory of step 04")
    ap.add_argument("--obj", default=TEMPLATE_OBJ, help="template mesh (.obj)")
    ap.add_argument("--template-dir", default=TEMPLATE_DIR, help="output directory of step 03 for this template")
    ap.add_argument("--out", default=OUT_DIR, help="output root directory")
    ap.add_argument("--scale", type=float, default=1.0, help="same coordinate scale (to mm) as used in step 03")
    ap.add_argument("--blend-mm", type=float, default=3.0, help="smoothing of the branch assignment near the bifurcation")
    ap.add_argument("--max-shift-mm", type=int, default=40, help="search range of the axial offset along the Y (+-)")
    ap.add_argument("--stent-dir", default=None, help="step 05 output of this case: CENTRE the axial search on the stent top instead of on the lumen bifurcation (stent_top.py: strut metal end below the lowest renal plane "
                                                      "minus the template's proximal length); without it the original search (+-max-shift-mm around the lumen bifurcation)")
    ap.add_argument("--pre-mm", type=int, default=40, help="length (mm) of the image path kept ABOVE the bifurcation for the limbs, used when the axial shift moves limb points past the junction (beyond it they are "
                                                           "extrapolated STRAIGHT). 40 = the original; with a stent-top window (shifts of 80-170 mm) use >= shift + limb length, e.g. 200")
    ap.add_argument("--shift-halfwidth", type=int, default=20, help="with --stent-dir: half width (mm) of the axial search window around the predicted stent bifurcation")
    ap.add_argument("--qc-width", type=int, default=1, help="width in voxels of the QC volume of the bent vertices (1 = no dilation)")
    ap.add_argument("--qc-step-mm", type=float, default=0.4, help="sampling step along the struts for the QC volumes")
    ap.add_argument("--fine-qc", action="store_true",
                    help="also write the fine-resolution strut overlay + matching image (template_bent_qc_fine.nii.gz, "
                         "image_fine_for_qc.nii.gz); off by default because the files are large")
    ap.add_argument("--qc-spacing-mm", type=float, default=0.4, help="voxel size of the fine QC volume (with --fine-qc)")
    ap.add_argument("--merged-mm", type=float, default=4.0,
                    help="EXPERIMENTAL: limb vertices above the image junction ride on the trunk map (transition width, mm; try 4); "
                         "0 = off. On a synthetic test it reduced stretched struts but did not improve the placement.")
    ap.add_argument("--no-radial-scale", action="store_true",
                    help="do not search a radial scale per branch (same stent type, other size)")
    ap.add_argument("--radial-range", type=float, nargs=2, default=[0.65, 1.25], metavar=("LO", "HI"),
                    help="allowed radial scale of the template cross-section per branch (oversized stents are compressed, "
                         "e.g. a 36 mm stent in a 26 mm lumen is ~0.72)")
    ap.add_argument("--pose-lumen-tol-mm", type=float, default=1.5,
                    help="in the shift / radial-scale search, struts are not penalised for lying up to this far outside the lumen "
                         "label (struts sit at the wall; without a tolerance the search shrinks the template)")
    ap.add_argument("--pose-lumen-weight", type=float, default=1.0,
                    help="weight of the lumen term in the shift / radial-scale search (metal weight is 3). The lumen term rewards any "
                         "template that sits inside a wide lumen, which can pull the shift towards the widest part; try 0.3")
    ap.add_argument("--blend-mode", choices=["axial", "distance"], default="axial",
                    help="hand-over between trunk and limb maps near the junction: by position along the axis (default; whole rings "
                         "are treated alike) or by distance to the centerlines (older behaviour)")
    ap.add_argument("--scale-junction-weight", type=float, default=10.0,
                    help="penalty on a jump of the radial scale between the trunk and the limbs at the junction (0 = free)")
    ap.add_argument("--allow-metal-mm", type=float, default=2.0,
                    help="struts may lie anywhere in the contrast lumen OR within this distance of visible metal (0 = lumen only): the "
                         "stent can lie beyond the contrast lumen with non-contrast tissue in between")
    ap.add_argument("--metal-gate-ref", type=float, default=0.3,
                    help="the lumen constraint fades out where the metal evidence reaches this value (0 = off): the stent can lie beyond "
                         "the contrast lumen (infolded graft, non-contrast tissue between) and visible metal is the better evidence")
    ap.add_argument("--no-roll", action="store_true", help="do not search the roll of the ring pattern about the branch axes")
    ap.add_argument("--roll-range-deg", type=float, default=25.0, help="+- range of the ring roll search (degrees)")
    ap.add_argument("--divider-window-mm", type=float, help="center the axial search on the measured device flow divider, within this uncertainty")
    ap.add_argument("--no-radial-profile", action="store_true",
                    help="use one radial scale per branch instead of a smooth profile along the branch")
    ap.add_argument("--radial-profile-mm", type=float, default=10.0, help="spacing of the radial scale profile control points")
    ap.add_argument("--pose-inside-weight", type=float, default=0.3,
                    help="wall contact in the pose search: weight of the penalty on struts lying deep inside the lumen")
    ap.add_argument("--pose-inside-tol-mm", type=float, default=2.5, help="depth inside the lumen label that is not penalised")
    ap.add_argument("--print-shift-curve", action="store_true",
                    help="print the cost of every axial shift tried (to see if the optimum is sharp, flat or at the search limit)")
    ap.add_argument("--score-points", type=int, default=300_000, help="vertices used to score the hypotheses")
    ap.add_argument("--cutoff", choices=["auto", "off"], default="auto",
                    help="auto (default): CT metal beyond the extension marker (marker.json from step 04, image folder) is treated as "
                         "non-existing in fit and scores; off = use all metal")
    ap.add_argument("--case-name", default=None, help="name stored in the scores (default: image folder name without _centerlines...)")
    ap.add_argument("--scores-csv", default=SCORES_CSV_DEFAULT, help="CSV that collects the scores of every case (appended)")
    ap.add_argument("--physics", action="store_true",
                    help="after the pose is chosen, correct the bent high-res mesh with the strut-length-preserving solve of "
                         "the solver in this file (edges keep their original length, straight struts stay straight, weak "
                         "anchor to the bend near the bifurcation). template_bent*.obj is then the corrected mesh; the plain bend is "
                         "kept as template_bent*_raw.obj. Use a different --out to keep earlier results.")
    ap.add_argument("--phys-free-mm", type=float, default=15.0, help="--physics: anchor to the bend is weak within this distance of the template bifurcation")
    ap.add_argument("--phys-stiff-mm", type=float, default=35.0, help="--physics: anchor is strong beyond this distance")
    ap.add_argument("--phys-harder", action="store_true",
                    help="--physics: metal cannot stretch: much stricter strut lengths (quadratic edge penalty, 5x weight, final projection to +-1%%)")
    ap.add_argument("--phys-continuation", type=int, default=4,
                    help="--physics: K>0 (default 4) bends FROM THE STRAIGHT template in K strut-length-constrained steps; 0 = take the "
                         "plain bend and remove its stretch afterwards")
    ap.add_argument("--phys-w-iso", type=float, default=200.0, help="--physics: edge-length preservation weight")
    args = ap.parse_args()
    global SHIFT_WINDOW
    if args.stent_dir:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))
        import stent_top
        lprox = stent_top.template_proximal_length(Path(args.obj).stem)
        est = stent_top.estimate_top(args.image_dir, args.stent_dir)
        top = est["top"]
        print(f"stent top {top if top is None else round(top)} mm above the lumen bifurcation | lowest renal origin arc {est['renal_arc']} | template proximal length {lprox:.0f} mm")
        if top is None:
            print("no strut metal found: the axial search is not restricted")
        else:
            pred = top - lprox                                   # predicted stent bifurcation, mm above the lumen bifurcation; 06's shift = -(bifurcation arc)
            lo, hi = -int(round(pred)) - args.shift_halfwidth, -int(round(pred)) + args.shift_halfwidth
            SHIFT_WINDOW = (lo, hi)
            args.max_shift_mm = max(abs(lo), abs(hi)) + 4
            print(f"predicted stent bifurcation {pred:.0f} mm above the lumen bifurcation -> axial shift window [{lo}, {hi}] (without --stent-dir: +-40)")

    if args.divider_window_mm is not None:
        width = max(1, int(np.ceil(args.divider_window_mm)))
        SHIFT_WINDOW = (-width, width)
        args.max_shift_mm = width + 4

    global CUTOFF, ALLOW_METAL_MM, METAL_GATE_REF, MERGED_MM, POSE_LUMEN_TOL_MM, POSE_LUMEN_WEIGHT, RPROF_DS, POSE_INSIDE_WEIGHT, POSE_INSIDE_TOL_MM, BLEND_MODE, SCALE_JUNCTION_W
    CUTOFF = args.cutoff
    SCALE_JUNCTION_W = args.scale_junction_weight
    METAL_GATE_REF = args.metal_gate_ref
    ALLOW_METAL_MM = args.allow_metal_mm
    BLEND_MODE = args.blend_mode
    RPROF_DS, POSE_INSIDE_WEIGHT, POSE_INSIDE_TOL_MM = args.radial_profile_mm, args.pose_inside_weight, args.pose_inside_tol_mm
    MERGED_MM = args.merged_mm
    POSE_LUMEN_TOL_MM = args.pose_lumen_tol_mm
    POSE_LUMEN_WEIGHT = args.pose_lumen_weight
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    name = Path(args.obj).stem
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    img = load_cl(Path(args.image_dir) / "centerlines.npz")
    tpl = load_cl(Path(args.template_dir) / "centerlines.npz")
    vols = ImageVolumes(args.image_dir, device)

    mesh = trimesh.load(args.obj, force="mesh", process=False)
    V = torch.as_tensor(np.asarray(mesh.vertices) * args.scale, dtype=torch.float32, device=device)
    Fc = np.asarray(mesh.faces)
    print(f"template {name}: {len(V)} vertices; branch lengths (mm) template "
          f"{[int(len(tpl[b]) - 1) for b in BRANCHES]}, image {[int(len(img[b]) - 1) for b in BRANCHES]}")

    gen = torch.Generator().manual_seed(0)
    sub = torch.randperm(len(V), generator=gen)[:args.score_points].to(device)

    hyps = {1: [("trunk", "trunk"), ("left", "left"), ("right", "right")],
            2: [("trunk", "trunk"), ("left", "right"), ("right", "left")]}
    results, branches, shifts, scales, rolls = {}, {}, {}, {}, {}
    for h, pairs in hyps.items():
        branches[h] = build_branches(tpl, img, pairs, device, pre=args.pre_mm)
        if h == 1:  # the limb tubes' touching length does not depend on the assignment
            print(f"limb tubes overlap/touch for the first {touching_length(img, 'left', 'right')} mm below the IMAGE junction "
                  f"(lumen splits there) and {touching_length(tpl, 'left', 'right')} mm below the TEMPLATE junction; "
                  f"a stent divider above the image junction would show up as the image number being larger")
        rr = None if args.no_radial_scale else tuple(args.radial_range)
        shifts[h], scales[h], rolls[h] = search_shift(V[sub], branches[h], vols, args.blend_mm, args.max_shift_mm, verbose=args.print_shift_curve, rrange=rr, profile=not args.no_radial_profile, roll_deg=0.0 if args.no_roll else args.roll_range_deg)
        fmt = lambda x: [round(float(v), 2) for v in x] if isinstance(x, (list, tuple, np.ndarray)) else round(float(x), 3)
        print(f"hypothesis {h}: axial shift {shifts[h]:+d} mm, radial scale along (trunk, limb 1, limb 2), every {RPROF_DS:g} mm of template arc "
              f"length: {[fmt(x) for x in scales[h]]}")
        if rolls[h] is not None:
            print(f"hypothesis {h}: ring roll about the axis (degrees) along (trunk, limb 1, limb 2): "
                  f"{[[round(float(np.rad2deg(v)), 1) for v in p] for p in rolls[h]]}")
        Xs = bend_points(V[sub], branches[h], args.blend_mm, shifts[h], scales[h], rolls[h])
        results[h] = score_hypothesis(Xs, vols, tpl, img, pairs)
        results[h]["axial_shift_mm"] = shifts[h]
        results[h]["radial_scale_trunk_limb1_limb2"] = scales[h]
        if rolls[h] is not None:
            results[h]["roll_deg_trunk_limb1_limb2"] = [[float(np.rad2deg(v)) for v in p] for p in rolls[h]]
        if not args.no_radial_scale:
            limb_vals = np.concatenate([np.atleast_1d(np.asarray(x, dtype=float)) for x in scales[h][1:]])
            results[h]["limb_scale_dev"] = float(np.mean(np.abs(np.log(limb_vals))))   # how far the limbs had to be resized
        print(f"hypothesis {h} (template left -> image {pairs[1][1]}): " + ", ".join(f"{k} {v:.3g}" for k, v in results[h].items() if not isinstance(v, (list, tuple))))

    chosen, overall, uncertain, conf = decide(results[1], results[2], use_radius=args.no_radial_scale)
    print(f"decision: hypothesis {chosen} (score {overall:+.2f} in favour of H1; per term {({k: round(v, 2) for k, v in conf.items()})})")
    if uncertain:
        print("WARNING: the two limb assignments score almost the same (symmetric device or weak evidence): "
              "both bent meshes are saved, please check which one is right.")

    edges = np.array(mesh.edges_unique)

    phys = None
    if args.physics:
        phys = True
        edges_t = torch.as_tensor(edges, dtype=torch.long, device=device)
        phys_prior = reg.build_bend_prior(V, 3.0, device)

    def write(h, suffix):
        X = bend_points(V, branches[h], args.blend_mm, shifts[h], scales[h], rolls[h])
        if phys is not None:
            print(f"physics correction of the bent mesh{suffix or ' (chosen)'}:")
            save_mesh(out_dir / f"template_bent{suffix}_raw.obj", X.cpu().numpy().astype(np.float64), Fc)
            stat_raw = edge_stretch(V, X, edges, vertex_regions(V, tpl))
            ov = dict(free_mm=args.phys_free_mm, stiff_mm=args.phys_stiff_mm, w_iso=args.phys_w_iso, continuation=args.phys_continuation)
            if args.phys_harder:
                ov.update(HARDER)      # strict mode overrides w_iso etc. (one dict: no duplicate keywords)
            X = project_bent(X, V, edges_t, tpl, device, prior=phys_prior, **ov)
            raw_stretch[suffix] = stat_raw
        save_mesh(out_dir / f"template_bent{suffix}.obj", X.cpu().numpy().astype(np.float64), Fc)
        Pq = edge_points(X, edges, args.qc_step_mm)
        sitk.WriteImage(vols.voxelize(Pq, args.qc_width), str(out_dir / f"template_bent{suffix}_qc.nii.gz"))
        if args.fine_qc:
            fine_pts[suffix] = Pq  # written below, once all results share one fine grid

        # the template centerlines through the same bend, to overlay with the image centerlines
        bend = lambda Q: bend_points(torch.as_tensor(Q, dtype=torch.float32, device=device), branches[h],
                                     args.blend_mm, shifts[h]).cpu().numpy().astype(np.float64)
        cl_b = {b: bend(tpl[b]) for b in BRANCHES}
        bif_b = bend(tpl["bif"][None])[0]
        radii = {b: tpl[b + "_radius"] for b in BRANCHES}
        np.savez(out_dir / f"template_centerlines_bent{suffix}.npz", bif=bif_b, **cl_b,
                 **{b + "_radius": radii[b] for b in BRANCHES})
        img_cl.write_vtp(str(out_dir / f"template_centerlines_bent{suffix}.vtp"), cl_b, radii)
        lab = img_cl.rasterize_tubes(vols.img, vols.img.GetSize()[::-1], cl_b, bif_b, 1.2)
        out = sitk.GetImageFromArray(lab)
        out.CopyInformation(vols.img)
        sitk.WriteImage(out, str(out_dir / f"template_centerlines_bent{suffix}_labels.nii.gz"))
        # mean distance (mm) from each bent template branch to the image centerlines (all branches of the chosen pairing)
        tree = cKDTree(np.vstack([img[b] for b in BRANCHES]))
        return {b: float(tree.query(cl_b[b])[0].mean()) for b in BRANCHES}, X

    gaps, fine_pts, raw_stretch = {}, {}, {}

    X_alt = None
    gaps["chosen"], X_chosen = write(chosen, "")
    print("mean distance bent template centerline -> image centerlines (mm): "
          + ", ".join(f"{b} {v:.1f}" for b, v in gaps["chosen"].items()))
    if uncertain:
        gaps["alt"], X_alt = write(3 - chosen, "_alt")

    if args.fine_qc:  # one shared fine grid (covering chosen + alt) so that image_fine_for_qc pairs with every overlay
        bounds = fine_bounds(list(fine_pts.values()))
        for suffix, Pq in fine_pts.items():
            fine = fine_qc_image(Pq, args.qc_spacing_mm, bounds)
            sitk.WriteImage(fine, str(out_dir / f"template_bent{suffix}_qc_fine.nii.gz"))
        sitk.WriteImage(sitk.Resample(vols.img, fine, sitk.Transform(), sitk.sitkLinear, -1000.0, sitk.sitkInt16),
                        str(out_dir / "image_fine_for_qc.nii.gz"))
        del fine_pts

    # how much the bend changes the strut (edge) lengths of the chosen result
    stretch = edge_stretch(V, X_chosen, edges, vertex_regions(V, tpl))
    if raw_stretch:
        print("edge length ratio of the PLAIN bend (before --physics):")
        for k, v in raw_stretch[""].items():
            print(f"  {k:15s} {v['p5']:.2f} / {v['median']:.2f} / {v['p95']:.2f}   {v['frac_stretched_gt_1p1']:.2f} / {v['frac_compressed_lt_0p9']:.2f}   ({v['edges']} edges)")
    print("edge length ratio bent/original (5% / median / 95%, fraction >1.1 / <0.9)" + (" AFTER --physics:" if raw_stretch else ":"))
    for k, v in stretch.items():
        print(f"  {k:15s} {v['p5']:.2f} / {v['median']:.2f} / {v['p95']:.2f}   {v['frac_stretched_gt_1p1']:.2f} / {v['frac_compressed_lt_0p9']:.2f}   ({v['edges']} edges)")

    names = {1: "hypothesis 1 = template left -> image left", 2: "hypothesis 2 = template left -> image right"}
    file_map = {"template_bent*": names[chosen]}
    if uncertain:
        file_map["template_bent_alt*"] = names[3 - chosen]
    print("which file is which: " + "; ".join(f"{k}: {v}" for k, v in file_map.items()))
    report = dict(template=name, device=str(device), chosen_hypothesis=chosen, files=file_map, score_for_h1=overall, uncertain=bool(uncertain),
                  hypothesis_1_template_left_to_image_left=results[1], hypothesis_2_template_left_to_image_right=results[2],
                  term_confidence=conf, centerline_gap_mm=gaps, edge_stretch=stretch,
                  physics=bool(args.physics), edge_stretch_plain_bend=raw_stretch.get("") if raw_stretch else None)
    with open(out_dir / "init_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # scores of this run, stored for every case: json + txt in the output folder, one row per hypothesis in the common CSV
    regions_t = vertex_regions(V, tpl)
    reg_sc = {"chosen": region_scores(X_chosen, vols, regions_t)}
    if X_alt is not None:
        reg_sc["alt"] = region_scores(X_alt, vols, regions_t)
    case = args.case_name or case_name_from(args.image_dir)
    payload = dict(step="03", case=case, template=name, cutoff=vols.cutoff_info, chosen_hypothesis=chosen, uncertain=bool(uncertain),
                   score_for_h1=overall, term_confidence=conf, hypotheses={"1": results[1], "2": results[2]}, region_scores=reg_sc,
                   edge_stretch=stretch, centerline_gap_mm=gaps, settings=vars(args))
    rows = []
    for h in (1, 2):
        r = results[h]
        rows.append(dict(time=datetime.datetime.now().isoformat(timespec="seconds"), step="03", case=case, template=name,
                         tag="chosen" if h == chosen else "alt", hypothesis=h, is_best=int(h == chosen), metal_evidence=r.get("metal_evidence", ""),
                         lumen_outside_mm=r.get("lumen_outside_mm", ""), frac_outside_lumen=r.get("frac_outside_lumen", ""),
                         frac_edges_stretched_gt_1p1=stretch["all"]["frac_stretched_gt_1p1"] if h == chosen else "",
                         cutoff=vols.cutoff_info, out_dir=str(out_dir)))
    save_scores(out_dir, payload, rows, args.scores_csv)
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
