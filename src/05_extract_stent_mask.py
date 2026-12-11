"""
Step 05: segment the stent graft frame (the metal struts) from the post-op CT as a mask (independent of the template steps), and (--refine-centerlines-out) move the step-03 centerlines onto the stent axis.

DEFAULT METHOD (--method tophat, v2, adaptive per scan). The legacy method (--method legacy, below) used one absolute HU threshold and an
opening that also deleted blurred struts (60-85 % of candidates were thrown away as "bulky"; thick slices made it worse). v2:
  1. local background g = grey opening of the CT with a box of --bg-mm radius (anisotropic, in mm, so thick slices are handled); everything
     wider than ~2*bg-mm (lumen, bone, calcification, soft tissue) is background. top-hat TH = HU - g keeps blurred wires of any thickness.
  2. adaptive contrast: t_hi = --hi-frac * P99.5 of TH in the lumen shell (the brightest thin structures there ARE the struts), but at least
     --noise-k x the lumen noise sigma (so a strutless/noisy scan cannot fire on noise); t_lo = --lo-frac * t_hi.
  3. hysteresis: voxels TH > t_lo in the shell are kept only if their connected component holds a seed TH > t_hi.
  4. lumpy bone/calcification (g high = wide bright) is excluded (--bulky-hu), small components dropped.
  OPTIONAL PRIOR (--prior-mesh registered.obj): a SECOND mask stent_struts_prior.nii.gz is written. The mesh only lowers the threshold
  (t_lo * --prior-lo-scale) inside a thin tube (--prior-tube-mm) AND the voxel must still belong to a component with an image-only seed,
  so the mesh can never create struts the CT does not show. stent_struts.nii.gz (used by 12) is ALWAYS the image-only mask.

Idea (classical, no training, same metal threshold as steps 06/07):
  1. candidates   voxels brighter than the metal ramp start (lumen median + 3 sigma of the nnU-Net lumen HU)
  2. bulky        an opening with a ball of --open-mm removes everything thinner than ~2x that (wires, ~1-2 voxels thick); what survives is
                  bone and plate-like / lumpy calcification. It is dilated by --margin-mm and excluded.
  3. near lumen   struts lie at the lumen wall: only voxels inside the lumen or within --shell-mm of it are kept (removes nearly all bone)
  4. frame        thin voxels are glued (small dilation) into connected components; components with fewer than --min-comp-vox thin voxels
                  (isolated fragments, small calcifications) are rejected
  5. uncertain    voxels in the margin around bulky objects that touch the kept struts (a strut running into a calcification may have
                  been cut by step 2) are labelled 2 so you see where the mask is doubtful

The graft fabric is not visible in CT; this is the metal frame only. The extension (second stent) is segmented too (no cutoff here).

Input   --image-dir   output of 04_extract_image_centerlines.py (or 03): image_oriented.nii.gz, mask_oriented.nii.gz (label 1 = lumen)
Output  in --out:
  stent_struts.nii.gz           labels on the image grid: 1 = struts, 2 = uncertain (touching bulky structures)
  stent_qc_labels.nii.gz        1 struts, 2 uncertain, 3 bulky structures within --qc-bulky-mm of the lumen (bone / calcification, excluded),
                                4 thin fragments rejected by the component filter
  stent_report.json             counts, volumes, settings
  with --fine-qc (ROI around the stent, default 0.4 mm voxels):
  image_fine_for_qc.nii.gz      the CT in the ROI, linearly resampled
  stent_struts_qc_fine.nii.gz   the struts on that grid: the coarse mask (dilated by one voxel) AND CT > threshold on the fine grid, so thin
                                struts appear as continuous lines; labels 1 / 2 as above. Load the image and the mask together
                                (same dimensions) in 3D Slicer / ITK-SNAP. It lies in the same world coordinates as the *_qc_fine files of 04/06.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi


# ----------------------------------------------------------------------------- default paths (edit for quick runs)
IMAGE_DIR = "../RESULTS/example_scan/centerlines"
OUT_DIR = "../RESULTS/example_scan/stent_mask"


METAL_FLOOR_HU = 450.0   # absolute lower bound of the metal ramp: wires are bright whatever the contrast; without it a low-contrast scan (lumen ~120 HU) gets a threshold of ~200 HU where soft tissue and bone count as metal


def extract(hu, lumen, sp_zyx, args):
    """hu, lumen: crop arrays (z, y, x). Returns dict of boolean masks and the metal threshold."""
    ref = hu[lumen]
    med = float(np.median(ref))
    sig = 1.4826 * float(np.median(np.abs(ref - med)))
    lo = max(med + 3 * sig, METAL_FLOOR_HU)                 # start of the metal ramp, as in steps 06/07
    cand = hu > lo
    d_out = ndi.distance_transform_edt(~lumen, sampling=sp_zyx)
    shell = lumen | (d_out <= args.shell_mm)

    bulky = ndi.binary_opening(cand, structure=ball(args.open_mm, sp_zyx))
    bulky_d = ndi.binary_dilation(bulky, structure=ball(args.margin_mm, sp_zyx))
    thin = cand & shell & ~bulky_d

    glue = ndi.binary_dilation(thin, structure=ball(args.glue_mm, sp_zyx))          # bridges 1-voxel gaps of partial-volume struts
    lab, n = ndi.label(glue, structure=np.ones((3, 3, 3)))
    cnt = np.bincount(lab[thin], minlength=n + 1)
    keep = cnt >= args.min_comp_vox
    keep[0] = False
    struts = thin & keep[lab]
    rejected = thin & ~struts

    ring = cand & shell & bulky_d & ~bulky                                          # margin around bulky objects
    uncertain = ring & ndi.binary_dilation(struts, structure=ball(args.margin_mm + 0.5, sp_zyx)) & ~struts
    bulky_near = bulky & (d_out <= args.qc_bulky_mm)
    info = dict(metal_threshold_hu=lo, lumen_median_hu=med, lumen_sigma_hu=sig, candidate_voxels=int(cand.sum()),
                bulky_voxels=int(bulky.sum()), thin_voxels_in_shell=int(thin.sum()), components=int(n), components_kept=int(keep.sum()),
                strut_voxels=int(struts.sum()), uncertain_voxels=int(uncertain.sum()), rejected_fragment_voxels=int(rejected.sum()))
    return dict(struts=struts, uncertain=uncertain, bulky=bulky_near, rejected=rejected), lo, info









def hysteresis(low, high):
    lab, n = ndi.label(low, structure=np.ones((3, 3, 3)))
    if n == 0:
        return low
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[high & low])] = True
    keep[0] = False
    return keep[lab]


def extract_tophat(hu, lumen, sp_zyx, args, prior_pts=None, origin_idx=None):
    """hu, lumen: crop arrays (z, y, x). Same return signature as extract() (+ extra info)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    med, sig = mad_sigma(hu[lumen])
    d_out = ndi.distance_transform_edt(~lumen, sampling=sp_zyx)
    shell = lumen | (d_out <= args.shell_mm)

    band = None
    if args.band_out_mm > 0:
        # ROI band around the lumen wall: the image itself is blacked out (set to the lumen level) outside it, so bone / calcification / other
        # contrast never enter the background estimate or the thresholds. The stent lies on the wall: -band_in .. +band_out mm from the surface.
        sd = d_out - ndi.distance_transform_edt(lumen, sampling=sp_zyx)
        band = (sd <= args.band_out_mm) & (sd >= -args.band_in_mm)
        shell = shell & band
        hu = np.where(band, hu, med).astype(np.float32)
    g = grey_opening_box(hu, args.bg_mm, sp_zyx, dev)
    th = hu - g
    th_shell = th[shell]
    p = float(np.percentile(th_shell, args.ref_pct))
    floor = args.noise_k * max(sig, 10.0)
    t_hi = max(args.hi_frac * p, floor)
    t_lo = max(args.lo_frac * t_hi, 0.6 * floor)

    bulky_core = g > max(args.bulky_hu, med + 4 * sig)
    bulky_d = ndi.binary_dilation(bulky_core, structure=ball(args.margin_mm, sp_zyx))
    ok = shell & ~bulky_d & (hu > med + 2 * sig)
    low = (th > t_lo) & ok
    high = (th > t_hi) & ok
    if band is not None and args.nms_mm > 0:
        # wire centre = ridge of the top-hat ALONG THE WALL NORMAL: a voxel stays only if it is >= its neighbours at +-nms_mm along the normal.
        # Thin continuous ring, and faint parts of the ring are still found (per-profile peak instead of a global threshold).
        ths = ndi.gaussian_filter(th, args.nms_sigma_mm / sp_zyx)
        nrm = np.stack(np.gradient(ndi.gaussian_filter(sd, 1.0 / sp_zyx), *sp_zyx))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=0), 1e-6)
        idx = np.argwhere(low)
        ridge = np.zeros(hu.shape, bool)
        if len(idx):
            nv = nrm[:, idx[:, 0], idx[:, 1], idx[:, 2]].T
            off = nv * args.nms_mm / sp_zyx
            c0 = ths[idx[:, 0], idx[:, 1], idx[:, 2]]
            pl = ndi.map_coordinates(ths, (idx + off).T, order=1, mode="nearest")
            mi = ndi.map_coordinates(ths, (idx - off).T, order=1, mode="nearest")
            r = (c0 >= args.nms_tol * pl) & (c0 >= args.nms_tol * mi)
            ridge[tuple(idx[r].T)] = True
        ridge = ndi.binary_dilation(ridge, structure=ball(args.nms_dilate_mm, sp_zyx)) & low
        low, high = ridge, high & ridge
    cand = hysteresis(low, high)
    if args.thin_frac > 0 and not (band is not None and args.nms_mm > 0):   # keep only the core of every strut: >= thin_frac x the local maximum of the top-hat (half-max = FWHM of the blurred wire)
        mx = ndi.maximum_filter(th, footprint=ball(args.thin_mm, sp_zyx))
        cand = cand & (th >= args.thin_frac * mx)

    glue = ndi.binary_dilation(cand, structure=ball(args.glue_mm, sp_zyx))
    lab, n = ndi.label(glue, structure=np.ones((3, 3, 3)))
    cnt = np.bincount(lab[cand], minlength=n + 1)
    keep = cnt >= args.min_comp_vox
    keep[0] = False
    struts = cand & keep[lab]
    rejected = cand & ~struts

    ring = (th > t_lo) & shell & bulky_d & ~bulky_core
    uncertain = ring & ndi.binary_dilation(struts, structure=ball(args.margin_mm + 0.5, sp_zyx)) & ~struts
    info = dict(method="tophat", metal_threshold_hu=float(med + 2 * sig), lumen_median_hu=med, lumen_sigma_hu=sig,
                th_ref_p=p, th_hi=t_hi, th_lo=t_lo, th_floor=floor, candidate_voxels=int(low.sum()),
                bulky_voxels=int(bulky_core.sum()), thin_voxels_in_shell=int(cand.sum()), components=int(n),
                components_kept=int(keep.sum()), strut_voxels=int(struts.sum()), uncertain_voxels=int(uncertain.sum()),
                rejected_fragment_voxels=int(rejected.sum()))
    extra = {"th": th.astype(np.float32)}
    if prior_pts is not None and len(prior_pts):
        # prior tube around the registered mesh (crop voxel coordinates z,y,x given in prior_pts)
        tube = np.zeros(hu.shape, bool)
        ij = np.round(prior_pts).astype(int)
        good = ((ij >= 0) & (ij < np.array(hu.shape))).all(1)
        tube[tuple(ij[good].T)] = True
        tube = ndi.binary_dilation(tube, structure=ball(args.prior_tube_mm, sp_zyx))
        low2 = ((th > t_lo) & ok & ~tube) | ((th > t_lo * args.prior_lo_scale) & ok & tube)
        c2 = hysteresis(low2, high)                       # seeds are still image-only (t_hi everywhere)
        if args.thin_frac > 0:
            c2 = c2 & (th >= args.thin_frac * ndi.maximum_filter(th, footprint=ball(args.thin_mm, sp_zyx)))
        glue2 = ndi.binary_dilation(c2, structure=ball(args.glue_mm, sp_zyx))
        lab2, n2 = ndi.label(glue2, structure=np.ones((3, 3, 3)))
        k2 = np.bincount(lab2[c2], minlength=n2 + 1) >= args.min_comp_vox
        k2[0] = False
        pr = c2 & k2[lab2]
        added = pr & ~struts
        info.update(prior_voxels=int(pr.sum()), prior_added_voxels=int(added.sum()),
                    prior_added_frac=float(added.sum() / max(1, pr.sum())),
                    prior_added_mean_th_over_lo=float(th[added].mean() / t_lo) if added.any() else None)
        extra["prior"] = pr
    return dict(struts=struts, uncertain=uncertain, bulky=bulky_core & (d_out <= args.qc_bulky_mm), rejected=rejected, **extra), float(med + 2 * sig), info



def ball(r_mm, sp_zyx):
    """Ellipsoid structuring element of radius r_mm for voxels of spacing sp_zyx."""
    k = np.maximum(np.ceil(r_mm / np.asarray(sp_zyx)).astype(int), 1)
    g = np.meshgrid(*[np.arange(-a, a + 1) * s for a, s in zip(k, sp_zyx)], indexing="ij")
    return sum(x ** 2 for x in g) <= r_mm ** 2


def _box_k(r_mm, sp_zyx):
    return tuple(int(2 * max(1, int(round(r_mm / s))) + 1) for s in sp_zyx)


@torch.no_grad()
def grey_opening_box(hu, r_mm, sp_zyx, device):
    """Grey opening (erosion then dilation) with an anisotropic box of half-size r_mm, on the GPU. Returns a numpy array."""
    x = torch.as_tensor(hu, dtype=torch.float32, device=device)[None, None]
    k = _box_k(r_mm, sp_zyx)
    pad = tuple(a // 2 for a in k)
    big = float(x.max()) + 1.0
    xp = F.pad(x, [p for a in reversed(pad) for p in (a, a)], mode="constant", value=big)
    e = -F.max_pool3d(-xp, k, stride=1)
    ep = F.pad(e, [p for a in reversed(pad) for p in (a, a)], mode="constant", value=-1024.0)
    o = F.max_pool3d(ep, k, stride=1)
    return o[0, 0].cpu().numpy()


def mad_sigma(v):
    m = float(np.median(v))
    return m, 1.4826 * float(np.median(np.abs(v - m)))


def to_image(arr_full, ref):
    out = sitk.GetImageFromArray(arr_full)
    out.CopyInformation(ref)
    return out


def fine_qc(img, hu_full, struts_full, uncertain_full, lo, spacing_mm, margin_mm, out_dir, th_full=None, t_lo=None, thin_frac=0.5, thin_mm=1.5):
    """ROI around the struts; CT linearly resampled to spacing_mm; struts as continuous lines on that grid."""
    idx = np.argwhere((struts_full | uncertain_full))
    sp = np.array(img.GetSpacing())
    m = np.ceil(margin_mm / sp[::-1]).astype(int)
    lo_i = np.maximum(idx.min(0) - m, 0)
    hi_i = np.minimum(idx.max(0) + m + 1, np.array(hu_full.shape))
    sl = tuple(slice(a, b) for a, b in zip(lo_i, hi_i))
    roi_size = [int(hi_i[2] - lo_i[2]), int(hi_i[1] - lo_i[1]), int(hi_i[0] - lo_i[0])]
    roi = sitk.RegionOfInterest(img, roi_size, [int(lo_i[2]), int(lo_i[1]), int(lo_i[0])])
    new_size = [int(np.ceil(n * s / spacing_mm)) for n, s in zip(roi.GetSize(), roi.GetSpacing())]
    kw = dict(size=new_size, outputOrigin=roi.GetOrigin(), outputSpacing=(spacing_mm,) * 3, outputDirection=roi.GetDirection())

    def up(arr, interp, default, pixel):
        im = sitk.GetImageFromArray(arr)
        im.CopyInformation(roi)
        return sitk.Resample(im, kw["size"], sitk.Transform(), interp, kw["outputOrigin"], kw["outputSpacing"], kw["outputDirection"], default, pixel)

    hu_f = up(hu_full[sl].astype(np.float32), sitk.sitkLinear, -1000.0, sitk.sitkFloat32)
    ball1 = np.ones((3, 3, 3), bool)
    m1 = ndi.binary_dilation(struts_full[sl], structure=ball1).astype(np.uint8)
    m2 = (ndi.binary_dilation(uncertain_full[sl], structure=ball1) & (m1 == 0)).astype(np.uint8)
    m1_f, m2_f = sitk.GetArrayFromImage(up(m1, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)), sitk.GetArrayFromImage(up(m2, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
    if th_full is not None:   # tophat: threshold the top-hat (background removed) on the fine grid and keep only the half-max core of each strut
        th_f = sitk.GetArrayFromImage(up(th_full[sl].astype(np.float32), sitk.sitkLinear, 0.0, sitk.sitkFloat32))
        bright = th_f > t_lo
        if thin_frac > 0:
            k = max(1, int(round(thin_mm / spacing_mm)))
            bright &= th_f >= thin_frac * ndi.maximum_filter(th_f, size=2 * k + 1)
    else:
        bright = sitk.GetArrayFromImage(hu_f) > lo
    lab = ((m1_f > 0) & bright).astype(np.uint8) + 2 * ((m2_f > 0) & bright & (m1_f == 0)).astype(np.uint8)
    out = sitk.GetImageFromArray(lab)
    out.CopyInformation(hu_f)
    sitk.WriteImage(out, str(out_dir / "stent_struts_qc_fine.nii.gz"))
    sitk.WriteImage(sitk.Cast(sitk.Clamp(hu_f, sitk.sitkFloat32, -1024.0, 3000.0), sitk.sitkInt16), str(out_dir / "image_fine_for_qc.nii.gz"))
    return new_size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", default=IMAGE_DIR, help="output of step 06/04: image_oriented.nii.gz, mask_oriented.nii.gz")
    ap.add_argument("--out", default=OUT_DIR, help="output directory")
    ap.add_argument("--method", choices=["tophat", "legacy"], default="tophat", help="tophat = v2 adaptive (default); legacy = old absolute threshold + opening")
    ap.add_argument("--bg-mm", type=float, default=2.5, help="tophat: half-size of the background box; structures wider than ~2x this are background (bone, lumen)")
    ap.add_argument("--hi-frac", type=float, default=0.35, help="tophat: seed threshold = this x the strut contrast reference (P-ref of the top-hat in the shell)")
    ap.add_argument("--lo-frac", type=float, default=0.5, help="tophat: hysteresis low threshold = this x the seed threshold")
    ap.add_argument("--ref-pct", type=float, default=99.5, help="tophat: percentile of the top-hat in the lumen shell taken as strut contrast")
    ap.add_argument("--noise-k", type=float, default=5.0, help="tophat: the seed threshold is never below this x lumen noise sigma")
    ap.add_argument("--bulky-hu", type=float, default=500.0, help="tophat: background (opening) above this HU = lumpy bone / calcification, excluded")
    ap.add_argument("--thin-frac", type=float, default=0.5, help="tophat: keep only voxels with top-hat >= this x the local maximum (half-max core of each strut, removes the blooming halo; 0 = off)")
    ap.add_argument("--thin-mm", type=float, default=1.5, help="tophat: radius of the local-maximum neighbourhood for --thin-frac")
    ap.add_argument("--band-out-mm", type=float, default=3.0, help="tophat: ROI band around the lumen wall, mm OUTSIDE the lumen; the image is blacked out beyond it (0 = no band, old behaviour)")
    ap.add_argument("--band-in-mm", type=float, default=4.0, help="tophat: ROI band, mm INSIDE the lumen")
    ap.add_argument("--nms-mm", type=float, default=1.0, help="tophat+band: wire centre = ridge along the wall normal, compared at +-this distance (0 = off, use --thin-frac)")
    ap.add_argument("--nms-tol", type=float, default=0.85, help="ridge test tolerance: keep a voxel if it is >= this x the top-hat at both +-nms-mm neighbours (<1 keeps flat / saturated wires; 1 = strict local maximum)")
    ap.add_argument("--nms-sigma-mm", type=float, default=0.5, help="smoothing of the top-hat before the ridge test")
    ap.add_argument("--nms-dilate-mm", type=float, default=0.6, help="dilation of the ridge (wire thickness), restricted to the thresholded voxels")
    ap.add_argument("--prior-mesh", default=None, help="registered mesh .obj (image LPS coordinates): also writes stent_struts_prior.nii.gz (see docstring)")
    ap.add_argument("--prior-tube-mm", type=float, default=1.5, help="radius of the tube around the mesh where the prior lowers the threshold")
    ap.add_argument("--prior-lo-scale", type=float, default=0.6, help="threshold scale inside the prior tube (the seeds stay image-only)")
    ap.add_argument("--shell-mm", type=float, default=6.0, help="struts must lie inside the lumen or within this distance of it")
    ap.add_argument("--open-mm", type=float, default=1.2, help="radius of the opening that separates bulky objects (bone, calcification) from wires")
    ap.add_argument("--margin-mm", type=float, default=1.0, help="margin around the bulky objects that is excluded")
    ap.add_argument("--glue-mm", type=float, default=0.8, help="radius that bridges gaps between strut pieces when grouping into components")
    ap.add_argument("--min-comp-vox", type=int, default=100, help="components with fewer thin voxels are rejected as fragments")
    ap.add_argument("--qc-bulky-mm", type=float, default=15.0, help="bulky structures within this distance of the lumen go into stent_qc_labels")
    ap.add_argument("--fine-qc", action="store_true", help="also write the fine ROI image + struts (image_fine_for_qc, stent_struts_qc_fine)")
    ap.add_argument("--qc-spacing-mm", type=float, default=0.4, help="voxel size of the fine QC grid")
    ap.add_argument("--qc-margin-mm", type=float, default=8.0, help="margin of the fine QC ROI around the struts")
    ap.add_argument("--refine-centerlines-out", default=None, help="also move the centerlines of --image-dir onto the axis of the metal stent (utils/stent_axis.py) and write them to this folder: later steps then use this folder as their --image-dir")
    args = ap.parse_args()

    d, out_dir = Path(args.image_dir), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ("image_oriented.nii.gz", "mask_oriented.nii.gz"):
        if not (d / f).exists():
            raise FileNotFoundError(f"{d / f} missing: run 04_extract_image_centerlines.py without --no-save-oriented")
    img = sitk.ReadImage(str(d / "image_oriented.nii.gz"))
    hu = sitk.GetArrayFromImage(img).astype(np.float32)
    lumen = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "mask_oriented.nii.gz"))) == 1
    sp_zyx = np.array(img.GetSpacing())[::-1]

    # crop around the lumen (+ margin) to keep the filters fast
    sl = ndi.find_objects(lumen.astype(np.uint8))[0]
    m = np.ceil((args.shell_mm + 20.0) / sp_zyx).astype(int)
    sl = tuple(slice(max(0, s.start - mm), min(n, s.stop + mm)) for s, mm, n in zip(sl, m, lumen.shape))
    print(f"image {hu.shape} (z,y,x), crop {tuple(s.stop - s.start for s in sl)}, spacing {sp_zyx[::-1].round(2)} mm")

    if args.method == "legacy":
        masks, lo, info = extract(hu[sl], lumen[sl], sp_zyx, args)
    else:
        pts = None
        if args.prior_mesh:
            import trimesh
            V = np.asarray(trimesh.load(args.prior_mesh, process=False).vertices, float)
            D = np.array(img.GetDirection()).reshape(3, 3)
            ijk = ((V - np.array(img.GetOrigin())) @ D) / np.array(img.GetSpacing())     # x,y,z index
            pts = ijk[:, ::-1] - np.array([s_.start for s_ in sl])                          # z,y,x in the crop
        masks, lo, info = extract_tophat(hu[sl], lumen[sl], sp_zyx, args, prior_pts=pts)
    if args.method == "tophat":
        print(f"tophat: seed {info['th_hi']:.0f} / low {info['th_lo']:.0f} HU contrast (strut reference P{args.ref_pct} = {info['th_ref_p']:.0f}, noise floor {info['th_floor']:.0f})")
    print(f"metal threshold {lo:.0f} HU (lumen median {info['lumen_median_hu']:.0f}, sigma {info['lumen_sigma_hu']:.0f})")
    print(f"candidates {info['candidate_voxels']}, bulky (bone/calcification) {info['bulky_voxels']}, thin near the lumen {info['thin_voxels_in_shell']}")
    print(f"components {info['components']}, kept {info['components_kept']}: struts {info['strut_voxels']} voxels, uncertain {info['uncertain_voxels']}, "
          f"rejected fragments {info['rejected_fragment_voxels']}")

    shape = hu.shape
    struts, unc = np.zeros(shape, bool), np.zeros(shape, bool)
    struts[sl], unc[sl] = masks["struts"], masks["uncertain"]
    labels = struts.astype(np.uint8) + 2 * unc.astype(np.uint8)
    sitk.WriteImage(to_image(labels, img), str(out_dir / "stent_struts.nii.gz"))
    if "prior" in masks:
        pri = np.zeros(shape, bool)
        pri[sl] = masks["prior"]
        sitk.WriteImage(to_image(pri.astype(np.uint8), img), str(out_dir / "stent_struts_prior.nii.gz"))
        print(f"prior mask: {info['prior_voxels']} voxels, of which {info['prior_added_voxels']} ({100 * info['prior_added_frac']:.0f} %) are only there because of the mesh")
    qc = np.zeros(shape, np.uint8)
    qc[sl][masks["bulky"]] = 3
    qc[sl][masks["rejected"]] = 4
    qc[labels > 0] = labels[labels > 0]
    sitk.WriteImage(to_image(qc, img), str(out_dir / "stent_qc_labels.nii.gz"))

    vox_mm3 = float(np.prod(sp_zyx))
    info.update(strut_volume_mm3=info["strut_voxels"] * vox_mm3, image_dir=str(d), settings=vars(args), spacing_mm_xyz=sp_zyx[::-1].tolist())
    if args.fine_qc:
        if not (struts.any() or unc.any()):
            print("no struts found: fine QC skipped")
        else:
            th_full = None
            if "th" in masks:
                th_full = np.zeros(shape, np.float32)
                th_full[sl] = masks["th"]
            size = fine_qc(img, hu, struts, unc, lo, args.qc_spacing_mm, args.qc_margin_mm, out_dir, th_full, info.get("th_lo"), args.thin_frac, args.thin_mm)
            info["fine_qc_size_xyz"] = size
            print(f"fine QC ({args.qc_spacing_mm} mm, ROI {size}): image_fine_for_qc.nii.gz + stent_struts_qc_fine.nii.gz")
    with open(out_dir / "stent_report.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"saved to {out_dir}")
    if args.refine_centerlines_out:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))
        import stent_axis
        stent_axis.refine_to_stent_axis(args.image_dir, out_dir, args.refine_centerlines_out)

if __name__ == "__main__":
    main()
