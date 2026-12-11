"""
Step 12: quality of a registration (not used for the registration): stent alignment against the CT stent segmentation + overlays.

Inputs
  --image-dir   output of step 04 (image_oriented.nii.gz, mask_oriented.nii.gz, centerlines.npz, marker.json)
  --stent-dir   output of step 05 (stent_struts.nii.gz: 1 = struts, 2 = uncertain)
  --stage       which result to evaluate (default: all = init / registered / local, + refined if --refined-dir is given):
                  refined     <refined-dir>/<template>/template_refined.obj      (step 071)
                  registered  <final-dir>/<template>/template_registered.obj     (step 07)
                  init        <init-dir>/<template>/template_bent.obj            (step 06)
                  local       <local-dir>/<template>/template_local.obj          (step 09, needs --local-dir)
                  all         every stage that was given (init, registered, refined if --refined-dir, local if --local-dir), each in <out>/<stage>/, plus stage_comparison.txt / .json in <out>
                --mesh evaluates exactly one given mesh instead. A missing stage is an error (no silent fallback).
  --template-obj  the ORIGINAL template mesh (same vertices as the meshes)

STENT ALIGNMENT (generic, any stent / wire type): tolerance based, because a wire is only 1-2 voxels thick (Dice would be misleading).
  precision@tol  fraction of registered template vertices within tol of a CT strut voxel (05)
  recall@tol     fraction of CT strut voxels (05) within tol of the template, counted only where the template exists: per image branch up to the
                 arc length the registered template reaches (+3 mm). CT struts beyond that (a docked contralateral leg, an extension, a longer
                 real device) can not be judged against this template and are reported separately as 'beyond template coverage'.
  F1@tol = 2PR/(P+R) of these two (MAIN QUALITY NUMBER, tol 1.5 mm: the voxels are ~0.8 mm); also recall_near_roi (all CT struts within --roi-mm
  of the template), mean / 95% surface distance both ways, per template region (trunk, legs, near the bifurcation). tol = 0.5 1 1.5 2 3 mm.
  The extension cutoff (marker.json from step 04, --cutoff auto) removes the struts of the docked extension from the CT side first.

OVERLAYS (the full mesh over the CT struts)
  overlay_projections.png  coronal / sagittal / axial views; second row: error map (distance of every template vertex to the nearest CT strut)
  overlay_strutmap.png     unrolled strut map of trunk / left / right (like strut_map.png of step 04, the real CT stent pattern) with the mesh as dots
  overlay_rotation.gif     rotating 3D view
  overlay_3d.html          interactive 3D view: open in a browser, drag = rotate, wheel = zoom, tick layers on/off
  Colours: red = registered template; white = CT struts the template should explain; orange = CT struts beyond the template coverage;
  blue = CT struts of the docked extension (cutoff).

Outputs in --out (a single stage writes directly there and overwrites the files of the previous run; --stage all uses <out>/<stage>/):
quality.json, quality.txt, the images; quality_all.csv (all cases, --quality-csv) gets one row per case / template / stage, an existing row of the
same case / template / stage is replaced.
"""
import argparse
import base64
import csv
import datetime
import importlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

init = importlib.import_module("06_init_template_on_image")  # cutoff_excluded, vertex_regions, REGION_NAMES, load_cl, case_name_from
img_cl = init.img_cl

# ----------------------------------------------------------------------------- default paths (edit for quick runs)
from project_paths import ORIENTED_SCAN_ROOT, RESULTS_ROOT, TEMPLATE_DIR as TEMPLATE_LIBRARY, TEMPLATE_CENTERLINES_DIR

ROOT = RESULTS_ROOT
IMAGE_DIR = str(ROOT / "stents_automatic/example_scan_centerlines")
STENT_DIR = str(ROOT / "stents_automatic/example_scan_stent_mask")
INIT_DIR = str(ROOT / "stents_automatic/example_scan_init")          # step 06 output (template_bent.obj)
FINAL_DIR = str(ROOT / "stents_automatic/example_scan_final")        # step 07 output (template_registered.obj)
REFINED_DIR = None    # step 071 (optional, mask-based alternative) output dir; only evaluated if given
TEMPLATE_OBJ = str(TEMPLATE_LIBRARY / "gore_RLT_26.obj")
TEMPLATE_DIR = str(TEMPLATE_CENTERLINES_DIR / "gore_RLT_26")
OUT_DIR = str(ROOT / "stents_automatic/example_scan_quality")
DEVICE_MAP = ORIENTED_SCAN_ROOT / "device_mapping.json"
QUALITY_CSV = str(ROOT / "quality_all.csv")
TOLS = (0.5, 1.0, 1.5, 2.0, 3.0)
MAIN_TOL = 1.5


# ----------------------------------------------------------------------------- metrics
def tol_metrics(d_mesh_to_ct, d_ct_to_mesh):
    out = {}
    for t in TOLS:
        p, r = float((d_mesh_to_ct <= t).mean()), float((d_ct_to_mesh <= t).mean())
        out[f"{t:g}mm"] = dict(precision=p, recall=r, f1=(2 * p * r / (p + r) if p + r > 0 else 0.0))
    return out


def voxel_points(mask_zyx, img):
    idx = np.argwhere(mask_zyx)
    sp, D, o = np.array(img.GetSpacing()), np.array(img.GetDirection()).reshape(3, 3), np.array(img.GetOrigin())
    return o + (idx[:, ::-1] * sp) @ D.T


# ----------------------------------------------------------------------------- visuals
LAYER_COLORS = dict(ct="#e0e0e0", unc="#ffa030", ext="#3070ff", mesh="#ff3030")


def projections_png(path, layers, mesh_pts, dist, title):
    """layers: dict of CT point sets: ct (judged), unc (beyond the template coverage), ext (extension, cutoff)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    views = (("coronal (x, z)", 0, 2), ("sagittal (y, z)", 1, 2), ("axial (x, y)", 0, 1))
    lo, hi = mesh_pts.min(0) - 12, mesh_pts.max(0) + 12
    fig, ax = plt.subplots(2, 3, figsize=(19, 15), constrained_layout=True)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(mesh_pts), size=min(len(mesh_pts), 160_000), replace=False)
    for c, (name, a, b) in enumerate(views):
        for r in (0, 1):
            A = ax[r, c]
            A.set_facecolor("black")
            for key in ("ext", "unc", "ct"):
                P = layers[key]
                if len(P) == 0:
                    continue
                m = (P[:, a] > lo[a]) & (P[:, a] < hi[a]) & (P[:, b] > lo[b]) & (P[:, b] < hi[b])
                A.scatter(P[m, a], P[m, b], s=2.0, c=LAYER_COLORS[key], alpha=0.5, linewidths=0)
            if r == 0:
                A.scatter(mesh_pts[sub, a], mesh_pts[sub, b], s=0.3, c="red", alpha=0.25, linewidths=0)
                A.set_title(f"{name}\nred template | white CT struts | orange CT struts beyond the template coverage | blue extension struts (cutoff)", fontsize=8)
            else:
                sc = A.scatter(mesh_pts[sub, a], mesh_pts[sub, b], s=0.6, c=np.clip(dist[sub], 0, 3), cmap="turbo", vmin=0, vmax=3, linewidths=0)
                A.set_title(f"{name}\ndistance of each template vertex to the nearest CT strut (0 blue ... 3 mm red)", fontsize=8)
            A.set_xlim(lo[a], hi[a])
            A.set_ylim(lo[b], hi[b])
            A.set_aspect("equal")
    fig.suptitle(title, fontsize=11)
    fig.colorbar(sc, ax=ax[1, :], shrink=0.4, label="mm")
    plt.savefig(path, dpi=75)
    plt.close(fig)


def strutmap_png(path, img, hu, lumen_lo_hi, cl, radii, mesh_pts, title, max_mm=140):
    """Unrolled CT strut map of every branch (grey) with the registered mesh as red dots (continuous arc length / angle)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo, hi = lumen_lo_hi
    ev = np.clip((hu - lo) / (hi - lo), 0, 1).astype(np.float32)
    names = ("trunk", "left", "right")
    pts = np.vstack([cl[b] for b in names])
    lab = np.concatenate([[k] * len(cl[b]) for k, b in enumerate(names)])
    idx = np.concatenate([np.arange(len(cl[b])) for b in names])
    d, j = cKDTree(pts).query(mesh_pts)
    th = np.deg2rad(np.arange(0, 360, 3))
    fig, ax = plt.subplots(1, 3, figsize=(18, 11))
    for k, (a_, b) in enumerate(zip(ax, names)):
        C, R = cl[b], radii[b]
        T, N, B = img_cl._parallel_frames(C)
        n = min(len(C), max_mm)
        out = np.zeros((n, len(th)))
        for i in range(n):
            best = np.zeros(len(th))
            for dr in (-1.5, -0.5, 0.5, 1.5, 2.5):
                P = C[i] + (R[i] + dr) * (np.cos(th)[:, None] * N[i] + np.sin(th)[:, None] * B[i])
                v = ndi.map_coordinates(ev, img_cl.phys_to_idx(img, P)[:, ::-1].T, order=1, mode="nearest")
                best = np.maximum(best, v)
            out[i] = best
        a_.imshow(out, aspect="auto", origin="lower", cmap="gray", vmin=0, vmax=0.8, extent=[0, 360, 0, n])
        sel = np.where((lab[j] == k) & (idx[j] < n))[0]
        if len(sel):
            i_ = idx[j][sel]
            v = mesh_pts[sel] - C[i_]
            u, w = (v * N[i_]).sum(1), (v * B[i_]).sum(1)
            r = np.hypot(u, w)
            ok = np.abs(r - R[i_]) <= 5.0
            ang = (np.degrees(np.arctan2(w, u)) % 360)[ok]
            arc = i_ + (v * T[i_]).sum(1)                       # continuous arc length (not quantised to the 1 mm centerline samples)
            a_.scatter(ang, arc[ok], s=0.5, c="red", alpha=0.3, linewidths=0)
        a_.set_title(f"{b}: unrolled CT strut map (grey) + registered template (red)\n(y = mm below the junction, x = angle)")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(fig)


def _center_scale(layers, mesh_pts):
    allp = np.vstack([mesh_pts] + [P for P in layers.values() if len(P)])
    c = 0.5 * (allp.min(0) + allp.max(0))
    return c, float(np.abs(allp - c).max())


def rotation_gif(path, layers, mesh_pts, frames=60, size=720):
    from PIL import Image
    c, rad = _center_scale(layers, mesh_pts)
    rng = np.random.default_rng(1)

    def sub(P, n):
        return (P[rng.choice(len(P), size=min(len(P), n), replace=False)] - c) if len(P) else P

    draw_list = [(sub(layers["ext"], 30_000), (60, 110, 255), 2), (sub(layers["unc"], 40_000), (255, 160, 48), 2),
                 (sub(layers["ct"], 70_000), (190, 190, 190), 2), (sub(mesh_pts, 140_000), (255, 40, 40), 1)]
    scale = 0.46 * size / rad
    tilt = np.deg2rad(12)
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])

    def draw(canvas, P, color, rot, sz):
        if len(P) == 0:
            return
        Q = (P @ rot.T) @ Rx.T
        order = np.argsort(Q[:, 1])[::-1]            # far (large y) first, near drawn last
        x = (size / 2 + Q[order, 0] * scale).astype(int)
        y = (size / 2 - Q[order, 2] * scale).astype(int)
        for dx in range(sz):
            for dy in range(sz):
                canvas[np.clip(y + dy, 0, size - 1), np.clip(x + dx, 0, size - 1)] = color

    imgs = []
    for f in range(frames):
        a = 2 * np.pi * f / frames
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        canvas = np.zeros((size, size, 3), np.uint8)
        for P, col, sz in draw_list:
            draw(canvas, P, col, rot, sz)
        imgs.append(Image.fromarray(canvas))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=90, loop=0)


HTML = """<!doctype html><html><head><meta charset="utf-8"><title>registration overlay 3D</title>
<style>body{margin:0;background:#000;color:#ddd;font-family:sans-serif}#c{display:block}#ui{position:fixed;left:8px;top:8px;background:#000a;padding:8px;font-size:13px}
label{display:block}</style></head><body><canvas id="c"></canvas><div id="ui"><b>__TITLE__</b><br>drag = rotate, wheel = zoom<div id="boxes"></div>
<label><input type="checkbox" id="spin"> auto-rotate</label></div>
<script>
const D=__DATA__;
function dec(b){const s=atob(b),a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return new Int16Array(a.buffer);}
const L=D.layers.map(l=>({name:l.name,col:l.col,sz:l.sz,A:dec(l.data),on:true}));
const box=document.getElementById('boxes');
L.forEach((l,i)=>{const lb=document.createElement('label');lb.innerHTML='<input type="checkbox" checked> <span style="color:'+l.col+'">'+l.name+'</span>';
 lb.firstChild.onchange=e=>{l.on=e.target.checked;draw();};box.appendChild(lb);});
const cv=document.getElementById('c'),g=cv.getContext('2d');let W,H,ax=-1.3,az=0.6,zoom=1;
function res(){W=cv.width=innerWidth;H=cv.height=innerHeight;}res();onresize=()=>{res();draw();};
let drag=false,lx,ly;cv.onmousedown=e=>{drag=true;lx=e.clientX;ly=e.clientY};onmouseup=()=>drag=false;
onmousemove=e=>{if(!drag)return;az+=(e.clientX-lx)*0.01;ax+=(e.clientY-ly)*0.01;lx=e.clientX;ly=e.clientY;draw();};
cv.onwheel=e=>{e.preventDefault();zoom*=e.deltaY<0?1.1:0.9;draw();};
function draw(){g.fillStyle='#000';g.fillRect(0,0,W,H);const ca=Math.cos(az),sa=Math.sin(az),cx=Math.cos(ax),sx=Math.sin(ax),s=zoom*Math.min(W,H)/D.range;
for(const l of L){if(!l.on)continue;g.fillStyle=l.col;const A=l.A,r=l.sz;
for(let i=0;i<A.length;i+=3){const x=A[i]*0.1,y=A[i+1]*0.1,z=A[i+2]*0.1;const x1=x*ca-y*sa,y1=x*sa+y*ca;const y2=y1*cx-z*sx,z2=y1*sx+z*cx;
g.fillRect(W/2+x1*s,H/2-z2*s,r,r);}}}
setInterval(()=>{if(document.getElementById('spin').checked){az+=0.02;draw();}},40);draw();
</script></body></html>"""


def viewer_html(path, layers, mesh_pts, title):
    c, rad = _center_scale(layers, mesh_pts)
    rng = np.random.default_rng(2)

    def enc(P, n):
        if len(P) == 0:
            return ""
        P = P[rng.choice(len(P), size=min(len(P), n), replace=False)] - c
        return base64.b64encode(np.round(P * 10).astype("<i2").tobytes()).decode()

    spec = [("CT struts (the template should explain)", LAYER_COLORS["ct"], 1.6, enc(layers["ct"], 60_000)),
            ("CT struts beyond the template coverage", LAYER_COLORS["unc"], 1.6, enc(layers["unc"], 40_000)),
            ("CT struts of the extension (cutoff)", LAYER_COLORS["ext"], 1.6, enc(layers["ext"], 30_000)),
            ("registered template", LAYER_COLORS["mesh"], 1.0, enc(mesh_pts, 90_000))]
    data = dict(layers=[dict(name=n, col=col, sz=sz, data=d) for n, col, sz, d in spec], range=rad * 2.1)
    Path(path).write_text(HTML.replace("__DATA__", json.dumps(data)).replace("__TITLE__", title))


# ----------------------------------------------------------------------------- main
CSV_COLS = ["time", "case", "template", "stage", "mesh", f"precision@{MAIN_TOL:g}mm", f"recall@{MAIN_TOL:g}mm", f"f1@{MAIN_TOL:g}mm",
            "mean_dist_template_to_ct_mm", "mean_dist_ct_to_template_mm", "frac_ct_struts_beyond_coverage", "cutoff", "out_dir"]


def upsert_csv(path, row, key=("case", "template", "stage")):
    """Append a row; an existing row of the same case / template / stage is replaced (so a re-run overwrites its old result)."""
    rows = []
    if Path(path).exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if not all(str(r.get(k, "")) == str(row[k]) for k in key)]
    rows.append({k: row.get(k, "") for k in CSV_COLS})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", default=IMAGE_DIR, help="output of step 04")
    ap.add_argument("--stent-dir", default=STENT_DIR, help="output of step 05 (stent_struts.nii.gz)")
    ap.add_argument("--stage", choices=["refined", "registered", "init", "phase", "local", "all"], default="all", help="which result to evaluate (default: refined)")
    ap.add_argument("--refined-dir", default=REFINED_DIR, help="output of step 071 (template_refined.obj)")
    ap.add_argument("--final-dir", default=FINAL_DIR, help="output of step 07 (template_registered.obj)")
    ap.add_argument("--init-dir", default=INIT_DIR, help="output of step 06 (template_bent.obj)")
    ap.add_argument("--phase-dir", default=None, help="output of step 08 (<phase-dir>/<template>/template_phase.obj), for --stage phase")
    ap.add_argument("--local-dir", default=None, help="output of step 09 (<local-dir>/<template>/template_local.obj), for --stage local")
    ap.add_argument("--mesh", default=None, help="evaluate exactly this mesh instead of --stage")
    ap.add_argument("--template-obj", default=TEMPLATE_OBJ, help="the original template mesh (same vertex order as the meshes)")
    ap.add_argument("--template-dir", default=TEMPLATE_DIR, help="step 03 output for this template (regions: trunk / legs / near the bifurcation)")
    ap.add_argument("--device-map", type=Path, default=DEVICE_MAP, help="step 02 mapping for report metadata")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--cutoff", choices=["auto", "off"], default="auto", help="auto: CT struts beyond the extension marker (marker.json) are ignored")
    ap.add_argument("--template-region-scoring", action="store_true", help="Score the region of the selected template (proximal part only for a proximal-only template).")
    ap.add_argument("--proximal-to-bifurcation", action="store_true",
                    help="Score template trunk and CT wires only proximal to the image stent bifurcation.")
    ap.add_argument("--roi-mm", type=float, default=12.0, help="reference value: recall of the CT struts within this distance of the template")
    ap.add_argument("--include-uncertain", action="store_true", help="also use the uncertain voxels (label 2) of step 05 as CT struts")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--gif-frames", type=int, default=60)
    ap.add_argument("--case-name", default=None)
    ap.add_argument("--quality-csv", default=QUALITY_CSV)
    args = ap.parse_args()
    if args.template_region_scoring:
        from utils.device_anatomy import proximal_only_asset
        args.proximal_to_bifurcation = proximal_only_asset(Path(args.template_obj))

    template_stem = Path(args.template_obj).stem
    if args.mesh:
        stages = {"custom": Path(args.mesh)}
    else:
        paths = {"init": Path(args.init_dir) / template_stem / "template_bent.obj",
                 "registered": Path(args.final_dir) / template_stem / "template_registered.obj"}
        if args.refined_dir:
            paths["refined"] = Path(args.refined_dir) / template_stem / "template_refined.obj"
        elif args.stage == "refined":
            raise SystemExit("--stage refined needs --refined-dir (output of step 071)")
        if args.phase_dir:
            paths["phase"] = Path(args.phase_dir) / template_stem / "template_phase.obj"
        elif args.stage == "phase":
            raise SystemExit("--stage phase needs --phase-dir (output of step 08)")
        if args.local_dir:
            paths["local"] = Path(args.local_dir) / template_stem / "template_local.obj"
        elif args.stage == "local":
            raise SystemExit("--stage local needs --local-dir (output of step 09)")
        # all = init, registered, [refined if --refined-dir], [local if --local-dir]  (phase is a diagnostic and not part of "all")
        stages = {k: paths[k] for k in ("init", "registered", "refined", "local") if k in paths} if args.stage == "all" else {args.stage: paths[args.stage]}
    for st_name, pth in stages.items():
        if not pth.exists():
            raise FileNotFoundError(f"stage '{st_name}': {pth} not found (run the step that writes it, or choose another --stage / give --mesh)")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    img = sitk.ReadImage(str(Path(args.image_dir) / "image_oriented.nii.gz"))
    hu = sitk.GetArrayFromImage(img).astype(np.float32)
    lumen = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(args.image_dir) / "mask_oriented.nii.gz"))) == 1
    st = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(args.stent_dir) / "stent_struts.nii.gz")))
    struts = (st > 0) if args.include_uncertain else (st == 1)
    sp, D, o = np.array(img.GetSpacing()), np.array(img.GetDirection()).reshape(3, 3), np.array(img.GetOrigin())
    V0 = np.asarray(trimesh.load(args.template_obj, force="mesh", process=False).vertices)
    case = args.case_name or init.case_name_from(args.image_dir)
    info = dict(case=case, template=template_stem, image_dir=str(args.image_dir), stent_dir=str(args.stent_dir))
    if args.device_map.exists():
        dm = json.loads(args.device_map.read_text()).get("images", {}).get(case)
        if dm:
            info["device_mapping"] = {k: dm.get(k) for k in ("device", "variant", "mm", "template", "template_match", "radial_scale_hint")}
            if dm.get("template") and dm["template"] != template_stem:
                info["device_mapping"]["WARNING"] = f"mapping says template {dm['template']}, this run used {template_stem}"
                print("WARNING:", info["device_mapping"]["WARNING"])

    # --- cutoff: struts of the docked extension are not part of the template
    init.CUTOFF = args.cutoff
    excl, cut_msg = init.cutoff_excluded(args.image_dir, sp, D, o, np.zeros(3), hu.shape)
    print(cut_msg)
    ct_all = struts & ~excl if excl is not None else struts
    P_ct_all = voxel_points(ct_all, img)
    P_ext = voxel_points(struts & excl, img) if excl is not None else np.zeros((0, 3))
    print(f"CT struts: {int(struts.sum())} voxels, {len(P_ct_all)} after the cutoff")
    z = np.load(Path(args.image_dir) / "centerlines.npz")
    names = ("trunk", "left", "right")
    cl = {b: z[b] for b in names}
    radii = {b: z[b + "_radius"] for b in names}
    scope = {}
    if args.template_region_scoring or args.proximal_to_bifurcation:
        scope["scoring_region"] = "proximal_to_stent_bifurcation" if args.proximal_to_bifurcation else "full_device"
    if args.proximal_to_bifurcation:
        from utils.device_anatomy import proximal_to_bifurcation
        from utils.candidate_fits import template_coordinates
        with np.load(Path(args.template_dir) / "centerlines.npz") as axes:
            branch, _ = template_coordinates(V0, axes)
        proximal_wires = proximal_to_bifurcation(P_ct_all, z)
        scope.update(image_stent_bifurcation_xyz_mm=cl["trunk"][0].tolist(),
                     ct_wire_voxels_below_plane=int((~proximal_wires).sum()))
        P_ct_all = P_ct_all[proximal_wires]
        if not len(P_ct_all):
            raise ValueError("no reference wires proximal to the image stent bifurcation")
        cut_msg += " | proximal to image stent bifurcation"
    cpts = np.vstack([cl[b] for b in names])
    clab = np.concatenate([[k] * len(cl[b]) for k, b in enumerate(names)])
    cidx = np.concatenate([np.arange(len(cl[b])) for b in names])
    ctree, ct_tree = cKDTree(cpts), cKDTree(P_ct_all)
    jc = ctree.query(P_ct_all)[1]
    ref = hu[lumen]
    med = float(np.median(ref))
    sig = 1.4826 * float(np.median(np.abs(ref - med)))
    try:
        tpl = init.load_cl(Path(args.template_dir) / "centerlines.npz")
        import torch
        regions = init.vertex_regions(torch.as_tensor(V0, dtype=torch.float32), tpl).numpy()
    except Exception as e:  # regions are optional
        print("regions skipped:", e)
        regions = None

    def process(stage, mesh_path, out):
        out.mkdir(parents=True, exist_ok=True)
        X = np.asarray(trimesh.load(str(mesh_path), force="mesh", process=False).vertices)
        assert len(X) == len(V0), "mesh and template have different vertex counts"
        print(f"\n=== stage {stage}: {mesh_path}")
        if args.proximal_to_bifurcation:
            scored_vertices = (branch == 0) & proximal_to_bifurcation(X, z)
            X = X[scored_vertices]
            if not len(X):
                raise ValueError(f"no proximal mesh vertices for {stage}")
            in_cov = np.ones(len(P_ct_all), dtype=bool)
            coverage_arcs = None
        else:
            lab_m, arc_m = clab[ctree.query(X[::4])[1]], cidx[ctree.query(X[::4])[1]]
            cover = np.array([float(np.percentile(arc_m[lab_m == k], 99)) if (lab_m == k).sum() >= 125 else -1.0 for k in range(3)])
            coverage_arcs = {b: float(cover[k]) for k, b in enumerate(names)}
            in_cov = cidx[jc] <= cover[clab[jc]] + 3.0                    # CT struts the template could explain
        d_m2c = ct_tree.query(X)[0]
        d_c2m_all = cKDTree(X).query(P_ct_all)[0]
        d_c2m = d_c2m_all[in_cov]
        near = d_c2m_all <= args.roi_mm
        stent = dict(ct_strut_voxels=int(len(P_ct_all)), ct_struts_in_template_coverage=int(in_cov.sum()),
                     frac_ct_struts_beyond_template_coverage=float(1 - in_cov.mean()),
                     template_coverage_arc_mm=coverage_arcs,
                     tolerance_metrics=tol_metrics(d_m2c, d_c2m),
                     recall_near_roi={f"{t:g}mm": float((d_c2m_all[near] <= t).mean()) for t in TOLS}, ct_struts_near_template=int(near.sum()),
                     mean_dist_template_to_ct_mm=float(d_m2c.mean()), p95_dist_template_to_ct_mm=float(np.percentile(d_m2c, 95)),
                     mean_dist_ct_to_template_mm=float(d_c2m.mean()), p95_dist_ct_to_template_mm=float(np.percentile(d_c2m, 95)))
        if regions is not None:
            per = {}
            for k, n in enumerate(init.REGION_NAMES):
                s_ = (regions[scored_vertices] if args.proximal_to_bifurcation else regions) == k
                if s_.sum() > 10:
                    per[n] = dict(vertices=int(s_.sum()), precision_main_tol=float((d_m2c[s_] <= MAIN_TOL).mean()), mean_dist_mm=float(d_m2c[s_].mean()))
            stent["per_region"] = per
        mn = stent["tolerance_metrics"][f"{MAIN_TOL:g}mm"]
        print(f"STENT ALIGNMENT @{MAIN_TOL} mm: precision {mn['precision']:.3f}  recall (where the template exists) {mn['recall']:.3f}  F1 {mn['f1']:.3f} | "
              f"mean distance template->CT {stent['mean_dist_template_to_ct_mm']:.2f} mm, CT->template {stent['mean_dist_ct_to_template_mm']:.2f} mm")
        if coverage_arcs is None:
            coverage_note = f"fixed proximal reference: {len(P_ct_all)} CT wire voxels above the image stent bifurcation"
        else:
            coverage_note = ("template coverage (arc mm per image branch): "
                             + ", ".join(f"{b} {v:.0f}" for b, v in coverage_arcs.items())
                             + f" | beyond template coverage: {100 * stent['frac_ct_struts_beyond_template_coverage']:.1f}%")
        print("   " + coverage_note)
        report = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), stage=stage, mesh=str(mesh_path), **info, **scope, cutoff=cut_msg,
                      stent_alignment=stent, settings=vars(args))
        with open(out / "quality.json", "w") as f:
            json.dump(report, f, indent=2, default=str)
        lines = [f"case {case}, template {template_stem}, stage {stage}", f"mesh {mesh_path}", cut_msg,
                 "STENT ALIGNMENT: " + "; ".join(f"@{k}: P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}" for k, v in stent["tolerance_metrics"].items()),
                 coverage_note,
                 f"  mean dist template->CT {stent['mean_dist_template_to_ct_mm']:.2f} mm, CT->template {stent['mean_dist_ct_to_template_mm']:.2f} mm"]
        for n, v in stent.get("per_region", {}).items():
            lines.append(f"  {n:15s} precision@{MAIN_TOL:g}mm {v['precision_main_tol']:.3f}  mean dist {v['mean_dist_mm']:.2f} mm")
        (out / "quality.txt").write_text("\n".join(lines) + "\n")
        upsert_csv(args.quality_csv, {"time": report["time"], "case": case, "template": template_stem, "stage": stage, "mesh": str(mesh_path),
                                      f"precision@{MAIN_TOL:g}mm": mn["precision"], f"recall@{MAIN_TOL:g}mm": mn["recall"], f"f1@{MAIN_TOL:g}mm": mn["f1"],
                                      "mean_dist_template_to_ct_mm": stent["mean_dist_template_to_ct_mm"],
                                      "mean_dist_ct_to_template_mm": stent["mean_dist_ct_to_template_mm"],
                                      "frac_ct_struts_beyond_coverage": stent["frac_ct_struts_beyond_template_coverage"], "cutoff": cut_msg, "out_dir": str(out)},
                   key=("case", "stage") if args.template_region_scoring else ("case", "template", "stage"))
        # overlays (full mesh over the CT struts)
        layers = dict(ct=P_ct_all[in_cov], unc=P_ct_all[~in_cov], ext=P_ext)
        title = f"{case} | {template_stem} | {stage} | stent F1@{MAIN_TOL:g}mm {mn['f1']:.3f} (P {mn['precision']:.3f} R {mn['recall']:.3f})"
        projections_png(str(out / "overlay_projections.png"), layers, X, d_m2c, title)
        strutmap_png(str(out / "overlay_strutmap.png"), img, hu, (max(med + 3 * sig, init.METAL_FLOOR_HU), max(med + 600.0, 1200.0)), cl, radii, X, title)
        done = ["overlay_projections.png", "overlay_strutmap.png"]
        if not args.no_gif:
            rotation_gif(str(out / "overlay_rotation.gif"), layers, X, frames=args.gif_frames)
            done.append("overlay_rotation.gif")
        if not args.no_html:
            viewer_html(str(out / "overlay_3d.html"), layers, X, title)
            done.append("overlay_3d.html")
        print(f"saved to {out}: quality.json, quality.txt, " + ", ".join(done))
        return dict(stage=stage, **scope,
                    precision=mn["precision"], recall=mn["recall"], f1=mn["f1"], mean_dist_template_to_ct_mm=stent["mean_dist_template_to_ct_mm"],
                    f1_by_tol={k: v["f1"] for k, v in stent["tolerance_metrics"].items()})

    results = [process(name, pth, out_root / name if len(stages) > 1 else out_root) for name, pth in stages.items()]
    if len(results) > 1:
        tols = list(results[0]["f1_by_tol"])
        lines = [f"case {case}, template {template_stem}: stent alignment per stage (F1 at each tolerance; main = {MAIN_TOL:g} mm)",
                 f"{'stage':12s} {'P':>6s} {'R':>6s} " + " ".join(f"F1@{t:>5s}" for t in tols) + "   mean dist template->CT"]
        for r in results:
            lines.append(f"{r['stage']:12s} {r['precision']:6.3f} {r['recall']:6.3f} " + " ".join(f"{r['f1_by_tol'][t]:9.3f}" for t in tols)
                         + f"   {r['mean_dist_template_to_ct_mm']:.2f} mm")
        (out_root / "stage_comparison.txt").write_text("\n".join(lines) + "\n")
        (out_root / "stage_comparison.json").write_text(json.dumps(results, indent=2))
        print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
