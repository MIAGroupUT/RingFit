"""
Stent top: where the stent graft ends proximally, as an arc position along the patient's LUMEN trunk (mm above the lumen bifurcation, + = proximal).
Used by 06_init_template_on_image.py (option --stent-dir) to centre the axial search of step 06 on the stent instead of on the lumen bifurcation.

  stent top   = the proximal end of the strut metal (step 05) below the plane perpendicular to the trunk at the LOWEST RENAL ORIGIN (+ a small tolerance):
                a stent graft for EVAR always sits below the lowest renal artery, so metal above that plane is not part of it.
  renal plane = renals.json written by step 04b (renal arteries from the vessel tree, centerline_tree.py); without it the plain metal end is used.
  template    = distance from the template bifurcation to its proximal-most strut vertex (template_proximal_length): the stent bifurcation is expected that far below the top.
"""
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from project_paths import TEMPLATE_DIR, TEMPLATE_CENTERLINES_DIR


def template_proximal_length(template_stem):
    """mm from the template's bifurcation to its proximal-most trunk vertex (along the template trunk centerline)."""
    tc = np.load(TEMPLATE_CENTERLINES_DIR / template_stem / "centerlines.npz")
    V = np.asarray(trimesh.load(TEMPLATE_DIR / f"{template_stem}.obj", force="mesh", process=False).vertices)
    allp = np.vstack([tc["trunk"], tc["left"], tc["right"]])
    lab = np.r_[np.zeros(len(tc["trunk"])), np.ones(len(tc["left"])), 2 * np.ones(len(tc["right"]))]
    idx = np.r_[np.arange(len(tc["trunk"])), np.arange(len(tc["left"])), np.arange(len(tc["right"]))]
    j = cKDTree(allp).query(V)[1]
    return float(idx[j][lab[j] == 0].max())


def lowest_renal_arc(image_dir, max_dist_mm=12.0):
    """Arc of the lowest renal origin on the trunk centerline of image_dir (from its renals.json); None if there is none (short lumen mask, no renals found)."""
    rj = Path(image_dir) / "renals.json"
    if not rj.exists():
        return None
    r = json.load(open(rj))
    if not r.get("found"):
        return None
    tr = np.load(Path(image_dir) / "centerlines.npz")["trunk"]
    dd = np.linalg.norm(tr - np.asarray(r["lowest_renal_origin"]), axis=1)
    j = int(np.argmin(dd))
    return float(j) if (dd[j] <= max_dist_mm and j >= 20) else None


def metal_end(image_dir, stent_dir, cap=None, tol_mm=4.0, win=3, min_frac=0.1, gap_mm=8, min_run_frac=0.1):
    """Proximal end (trunk arc, mm) of the strut metal, counting only metal at or below `cap`. The threshold is min_frac x the MEDIAN nonzero strut density of the body
    (not tied to the dense overlap zone near the bifurcation); gaps up to gap_mm are bridged; of the runs of metal that carry at least min_run_frac of the metal, the top-most counts."""
    d = Path(image_dir)
    L = np.load(d / "centerlines.npz")
    img = sitk.ReadImage(str(d / "image_oriented.nii.gz"))
    sp, D, o = np.array(img.GetSpacing()), np.array(img.GetDirection()).reshape(3, 3), np.array(img.GetOrigin())
    st = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(stent_dir) / "stent_struts.nii.gz"))) == 1
    P = o + (np.argwhere(st)[:, ::-1] * sp) @ D.T
    C, R = L["trunk"], L["trunk_radius"]
    dd, j = cKDTree(C).query(P)
    dens = ndi.uniform_filter1d(np.bincount(j[dd <= R[j] + tol_mm], minlength=len(C)).astype(float), win)
    top = len(C) - 1 if cap is None else int(min(len(C) - 1, np.floor(cap)))
    body = dens[10:top + 1]
    if not (body > 0).any():
        return None
    on = ndi.binary_closing(dens[:top + 1] >= min_frac * np.median(body[body > 0]), np.ones(gap_mm + 1, bool))
    lab, n = ndi.label(on)
    if n == 0:
        return None
    mass = np.array([dens[:top + 1][lab == k + 1].sum() for k in range(n)])
    keep = [k for k in range(n) if mass[k] >= min_run_frac * mass.max()]
    return float(max(np.where(lab == k + 1)[0].max() for k in keep))


def estimate_top(image_dir, stent_dir, renal_tol_mm=5.0):
    """-> dict(top = stent top arc (None if no metal found), renal_arc, cap)."""
    ren = lowest_renal_arc(image_dir)
    cap = None if ren is None else ren + renal_tol_mm
    return dict(top=metal_end(image_dir, stent_dir, cap), renal_arc=ren, cap=cap)
