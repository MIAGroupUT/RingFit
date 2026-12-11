#!/usr/bin/env python3
"""Build one editable RingFit deck with the original and paper-visibility layouts.

Run from the repository root in the SIRE environment with Node.js on PATH:
    python CODE/paper/generate_figures.py
    python CODE/paper/generate_figures.py --output /path/to/figures.pptx --assets-dir /path/to/panels
    python CODE/paper/generate_figures.py --one-row-only /path/to/figure1_one_row

The default PowerPoint goes to RESULTS/paper_results/figures/RingFit_figure_options.pptx.
The submission layout preserves all 21 authored slides. Slides 2 and 5 are the
flat qualitative and longitudinal figures. Slides 14 and 15 have native graph
nodes. Slide 21 combines the registration stages from slide 19 with the wire
alignment detail from slide 20. Use --data-layouts for
the original data-driven layouts when preparing a different set of cases.
The row, its five panels and their component images are exported to figure1_one_row
next to the PowerPoint.
Every panel is generated from the saved registrations, CTs, masks, device template
and mapping, and observer 1 evaluation. Intermediate panels are created in a fresh
working directory on each run. Use --assets-dir to retain the panels, unrolled HU
and mesh masks, landmark coordinates and longitudinal distances.
"""
import argparse
import csv
import hashlib
import importlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import zlib
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

SCRATCH = Path(os.environ.get("RINGFIT_TMP", Path.home() / "tmp"))
SCRATCH.mkdir(exist_ok=True, parents=True)
for var in ("TMPDIR", "TMP", "TEMP"):
    os.environ[var] = str(SCRATCH)

import nibabel as nib
import numpy as np
import pyvista as pv
import torch
from matplotlib import colormaps, rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Pt
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project_paths import ANNOTATED_RUN, CODE_ROOT, DATA_ROOT, GT_EVAL_ROOT, PROJECT_ROOT, RESULTS_ROOT
from utils.figure_notes import notes_body

sys.path.insert(0, str(CODE_ROOT / "apps/dashboard"))
from follow_up import Surface, align_surfaces

phase = importlib.import_module("08_global_phase_search")
NL_RUN = RESULTS_ROOT / "vasculaid_nl_baseline_per_scan_m000"
MAPPING = DATA_ROOT / "VasculaidVASCr_AAA_NL_/device_mapping.json"
EVALUATION = GT_EVAL_ROOT / ANNOTATED_RUN.name / "gt_eval.pkl"
OUTPUT = RESULTS_ROOT / "paper_results/figures/RingFit_figure_options.pptx"
# Scan names are private and stay outside the repository (format: paper/paper_cases.example.json).
PAPER_CASES = Path(os.environ.get("RINGFIT_PAPER_CASES", DATA_ROOT / "paper_cases.json"))
_cases = json.loads(PAPER_CASES.read_text()) if PAPER_CASES.is_file() else {}
# The edited captions and hand-positioned landmarks refer to these exact scans.
# A fingerprint lets the public source identify the selection without scan IDs.
SUBMISSION_CASES_SHA256 = "becb8982fed1504df0714cd52221f70a31d017c04dd4bed02fab868c12fa8617"
CASE = _cases.get("example", "")
# First postoperative fit first, followed by the visits selected for the final plate.
# The scan IDs are fixed so that adding another patient to the batch cannot relabel a series.
LONGITUDINAL_CASES = {k: tuple(v) for k, v in _cases.get("longitudinal", {}).items()}
# Scan and selected local fit of each landmark plate.
CASES = tuple(tuple(x) for x in _cases.get("annotated", []))
FAMILY = "gore_RLT_26"
BRANCHES = ("trunk", "left", "right")


MIN_F1 = 0.60
MAX_DISTANCE_MM = 6.0
PIXELS_PER_MM = 8
RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
COLOURS = np.rint(255 * colormaps["plasma"](np.linspace(0.025, 0.80, 256))[:, :3]).astype(np.uint8)
INK, MUTED, RULE, GREEN = "182728", "4C5A59", "C0C9C6", "21615A"
PAPER_INK, PAPER_MUTED, PAPER_RULE, PAPER_TEAL = "203039", "40565E", "AAB8BC", "006970"


CUTS = (1.5, 2.0)
SURFACE_GREEN, WALL_GREEN = "62AD43", "62E95D"
SURFACE_GREEN_EDGE = "23473C"
SURFACE_MARKER_DIAMETER_PT = 1.85
PAPER_SURFACE_MARKER_DIAMETER_PT = 2.15
AMBER, RED = "FFB12F", "E34D48"
LANDMARK_INK, LANDMARK_MUTED, TEAL = "172D37", "50646A", "006E76"

# Reuse the dashboard's actual samplers. All masks, rasters and annotations
# use the same local physical origin, centreline frames, and proximal row flip.
DASHBOARD_JS = """
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const [dashboard, dir] = process.argv.slice(1);
const load = name => import(pathToFileURL(dashboard + '/' + name));
const {WallSampler} = await load('wall-sampling.js');
const {MeshSections} = await load('mesh-sections.js');
const {wallPoints} = await load('gt-points.js');
const meta = JSON.parse(fs.readFileSync(dir+'/input.json'));
function array(name, Type) {
    const b = fs.readFileSync(dir+'/'+name+'.bin');
    return new Type(b.buffer, b.byteOffset, b.byteLength / Type.BYTES_PER_ELEMENT);
}
const sampler = new WallSampler({...meta, ct:array('ct',Int16Array), draft:new Set(array('struts',Uint32Array))});
const nearest = point => sampler.nearestPosition(point.p.map((v,k) => v/meta.spacing[k]));
const trunkArcs = meta.points.map(nearest).filter(p => p.leg==='trunk').map(p => p.arcMm);
if (!trunkArcs.length) throw Error('No observer landmarks on the trunk.');
const trunkLength = sampler.branches.trunk.lengthMm;
const length = Math.min(46,trunkLength);
const middle = (Math.min(...trunkArcs)+Math.max(...trunkArcs))/2;
const start = Math.max(0, Math.min(trunkLength-length, Math.round((middle-length/2)*2)/2));
const map = sampler.unroll('trunk',{startMm:start,lengthMm:length,arcStepMm:0.2,bins:720,
    bandMm:8,radiusOffsetMm:0,includeLabels:false});
const triangles = new MeshSections(array('vertices',Float32Array),array('faces',Uint32Array));
const points = wallPoints(meta.points,map,nearest,true).map(pt => [pt.id,pt.x/map.width,pt.y/map.height,pt.d]);
fs.writeFileSync(dir+'/unroll.json', JSON.stringify({points, width:map.width,height:map.height,
    start:map.startMm,end:map.endMm}));
fs.writeFileSync(dir+'/hu.bin',new Uint8Array(map.hu.buffer));
fs.writeFileSync(dir+'/mesh.bin',triangles.wall(map));
"""


def remove_shadow(shape):
    shape.shadow.inherit = False
    for effect in shape._element.xpath("./p:style/a:effectRef"):
        effect.set("idx", "0")


def add_text(slide, x, y, w, h, text, size, bold=False, colour=INK, align=PP_ALIGN.LEFT, line_height=1.23):
    box = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    box.name = text.replace("\n", " / ")
    frame = box.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, row in enumerate(text.split("\n")):
        p = frame.add_paragraph() if i else frame.paragraphs[0]
        p.alignment = align
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = Pt(size * line_height)
        run = p.add_run()
        run.text = row
        run.font.name, run.font.size, run.font.bold = "Arial", Pt(size), bold
        run.font.color.rgb = RGBColor.from_string(colour)


def paper_text(slide, x, y, w, text, size=8.5, *, bold=False, colour=PAPER_INK, align=PP_ALIGN.LEFT):
    leading = 1.24
    height = len(text.split("\n")) * size * leading
    add_text(slide, x, y, w, height, text, size, bold, colour, align, line_height=leading)


class FigureSlide:
    """Paper-width canvas. Positions and type sizes are in PostScript points."""

    def __init__(self, deck, name, notes):
        self.slide = deck.slides.add_slide(deck.slide_layouts.get_by_name("Blank"))
        self.slide.name = name
        notes_body(self.slide).text = name + "\n\n" + notes

    def text(self, x, y, w, h, text, size, bold=False, colour=INK, align=PP_ALIGN.LEFT):
        add_text(self.slide, x, y, w, h, text, size, bold, colour, align)

    def line(self, x, y, x1, y1, colour=RULE, width=0.5):
        connector = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(x1), Pt(y1))
        connector.line.color.rgb = RGBColor.from_string(colour)
        connector.line.width = Pt(width)
        remove_shadow(connector)

    def picture(self, path, x, y, w, h, name):
        self.slide.shapes.add_picture(str(path), Pt(x), Pt(y), Pt(w), Pt(h)).name = name

    def heading(self, x, letter, label):
        self.text(x, 20, 10, 11, letter, 8.35, True)
        self.text(x + 10, 20, 110, 11, label, 7.5, True)

    def legend(self, colourbar, scale):
        self.line(4, 142, 428, 142)
        self.text(4, 144, 98, 12, "Distance to baseline (mm)", 6.5, True)
        self.picture(colourbar, 103, 147, 58, 4.2, "Distance scale, 0 to 6 mm and above")
        for j, tick in enumerate(["0", "2", "4", "≥6"]):
            x = 103 + 58 * j / 3
            self.line(x, 151.2, x, 153, MUTED, 0.38)
            self.text(x - 7.5, 154, 15, 9, tick, 5.8, colour=MUTED, align=PP_ALIGN.CENTER)
        self.text(
            170,
            144,
            258,
            12,
            "Nearest baseline strut after whole-graft rigid alignment",
            6.55,
            True,
            align=PP_ALIGN.RIGHT,
        )
        self.text(
            185,
            157,
            243,
            12,
            f"Displayed visits · proxy F1 ≥ 60% at 1.5 mm",
            6.25,
            colour=MUTED,
            align=PP_ALIGN.RIGHT,
        )
        bar_end = 4 + 20 * scale
        self.line(4, 163, bar_end, 163, INK, 0.95)
        self.text(bar_end + 3, 157, 38, 12, "20 mm", 6.05, colour=MUTED)


@dataclass(frozen=True)
class Field:
    """Anterior orthographic field in LPS mm, with superior at the top."""

    x: float
    z: float
    w: float
    h: float

    @classmethod
    def around(cls, points, pad=2):
        x, z = points[:, [0, 2]].T
        return cls((min(x) + max(x)) / 2, (min(z) + max(z)) / 2, np.ptp(x) + 2 * pad, np.ptp(z) + 2 * pad)

    def xy(self, p):
        return np.stack((0.5 + (p[..., 0] - self.x) / self.w, 0.5 - (p[..., 2] - self.z) / self.h), axis=-1)

    def samples(self, density):
        nx, nz = round(self.w * density), round(self.h * density)
        return np.meshgrid(
            self.x + self.w * ((np.arange(nx) + 0.5) / nx - 0.5),
            self.z + self.h * (0.5 - (np.arange(nz) + 0.5) / nz),
        )


def mesh_overlay(mesh, field, density=16):
    """Project the actual selected triangles as a transparent layer over the fixed CT slab."""
    size = (round(field.w * density), round(field.h * density))
    mid = np.array([field.x, np.mean(mesh.points[:, 1]), field.z])
    pl = pv.Plotter(off_screen=True, window_size=size)
    try:
        # Transparent black avoids white fringes on the independently layered CT overlay.
        pl.set_background("black")
        pl.add_mesh(mesh, color="#078998", lighting=False, show_scalar_bar=False)
        pl.camera_position = [mid + [0, -600, 0], mid, [0, 0, 1]]
        pl.camera.parallel_projection = True
        pl.camera.parallel_scale = field.h / 2
        pl.camera.reset_clipping_range()
        rgba = Image.fromarray(pl.screenshot(transparent_background=True))
    finally:
        pl.close()
    ink = Image.new("RGBA", size, "#078998")
    ink.putalpha(rgba.getchannel("A"))
    return ink


def crown_view(template, fit):
    """Rotate the camera about superior–inferior until the fitted crown axis is in plane."""
    p = template.points.astype(float)
    q = fit.points.astype(float)
    upper = p[:, 2] >= p[:, 2].max() - 22
    a, b = p[upper], q[upper]
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    u[:, -1] *= np.linalg.det(u @ vt)
    axis = (u @ vt)[2]
    angle = np.arctan2(axis[1], axis[0]) if np.linalg.norm(axis[:2]) > 1e-8 else 0
    angle = (angle + np.pi / 2) % np.pi - np.pi / 2
    co, sn = np.cos(angle), np.sin(angle)
    basis = np.array([[co, -sn, 0], [sn, co, 0], [0, 0, 1]])
    oblique = fit.copy()
    oblique.points = q @ basis
    return oblique, float(np.rad2deg(angle))


class Scan:
    """One oriented CT crop for clinical views and oblique sections."""

    def __init__(self, case, mesh, axis):
        ct = nib.load(case / "centerlines/image_oriented.nii.gz")
        lum = nib.load(case / "centerlines/mask_oriented.nii.gz")
        aff = np.diag([-1.0, -1.0, 1.0, 1.0]) @ ct.affine
        self.sp = aff.diagonal()[:3]
        if (
            np.any(self.sp <= 0)
            or not np.allclose(aff[:3, :3], np.diag(self.sp))
            or not np.allclose(ct.affine, lum.affine)
            or ct.shape != lum.shape
        ):
            raise ValueError("CT, lumen and meshes must use the oriented LPS grid")
        p = np.vstack((mesh.points, axis["bif"]))
        start = np.maximum(0, np.floor((p.min(0) - 55 - aff[:3, 3]) / self.sp).astype(int))
        stop = np.minimum(ct.shape, np.ceil((p.max(0) + 55 - aff[:3, 3]) / self.sp).astype(int) + 1)
        sl = tuple(slice(a, b) for a, b in zip(start, stop))
        self.org = aff[:3, 3] + start * self.sp
        self.hu = np.asarray(ct.dataobj[sl], dtype="float32")
        self.lumen = np.asarray(lum.dataobj[sl]) == 1

    def sample(self, arr, xyz, order=1):
        ids = ((xyz - self.org) / self.sp).reshape(-1, 3).T
        return ndimage.map_coordinates(
            arr, ids, order=order, mode="constant", cval=-1024 if arr is self.hu else 0
        ).reshape(xyz.shape[:-1])

    def projection(self, field, angle, depth, window):
        """Parallel-ray MIP in a single fixed slab, in the same frame as the rotated OBJ."""
        theta = np.deg2rad(angle)
        across = np.array([np.cos(theta), np.sin(theta), 0])
        normal = np.array([-np.sin(theta), np.cos(theta), 0])
        x, z = field.samples(6)
        plane = x[..., None] * across
        plane[..., 2] = z
        hu = np.full(x.shape, -1024, dtype=np.float32)
        step = min(self.sp) / 2
        for offset in np.linspace(*depth, int(np.ceil(np.ptp(depth) / step)) + 1):
            np.maximum(hu, self.sample(self.hu, plane + offset * normal), out=hu)
        grey = np.clip((hu - window[0]) / (window[1] - window[0]), 0, 1)
        return Image.fromarray(np.uint8(255 * grey)).convert("RGB")

    @staticmethod
    def section_plane(path, index, width, samples):
        c = path[index]
        n = path[index + 3] - path[index - 3]
        n /= np.linalg.norm(n)
        u = np.array([1.0, 0, 0])
        u -= np.dot(u, n) * n
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        t = np.linspace(-width / 2, width / 2, samples)
        a, b = np.meshgrid(t, t)
        return c + a[..., None] * u + b[..., None] * v, n

    def section(self, path, index, width=43):
        points, n = self.section_plane(path, index, width, 360)
        hu = np.maximum.reduce(
            [self.sample(self.hu, points + offset * n) for offset in np.arange(-2, 2.1, 0.5)]
        )
        grey = Image.fromarray(np.uint8(255 * np.clip(hu / 960, 0, 1))).convert("RGB")
        return grey


def save_row_sections(points, origin, spacing, hu, lumen, score, filtered, struts, rendered, assets):
    """Sample every array in the same single plane on the Step 08 (z,y,x) grid."""
    coords = ((points - origin) / spacing)[..., ::-1].reshape(-1, 3).T
    if np.any(coords.min(1) < 0) or np.any(coords.max(1) > np.array(hu.shape) - 1):
        raise ValueError("The chosen CT section extends outside the evidence volume")

    def sample(volume, order=1):
        return ndimage.map_coordinates(volume, coords, order=order).reshape(points.shape[:2])

    def grey(values, lo, hi):
        return Image.fromarray(np.uint8(255 * np.clip((values - lo) / (hi - lo), 0, 1)))

    ct = grey(sample(hu), -140, 1050).convert("RGB")
    # Interpolate the binary label for a smooth display contour on the oblique plane.
    inside = sample(lumen.astype(np.float32)) >= 0.5
    outline = inside ^ ndimage.binary_erosion(inside, iterations=4)
    if not outline.any():
        raise ValueError("Lumen contour missing from the example CT section")
    ct.paste("#F8AD68", mask=Image.fromarray(outline))
    ct.save(assets / "slice_lumen.png")
    grey(sample(score), 0, 1).save(assets / "slice_metal.png")
    grey(sample(filtered), 0, 1).save(assets / "slice_filtered.png")
    grey(sample(struts, order=0), 0, 1).save(assets / "slice_struts.png")
    model_slice = sample(rendered)
    grey(model_slice, 0, np.percentile(model_slice[model_slice > 0], 99)).save(assets / "slice_rendered.png")


def image_evidence(case, registered, axes, scan, assets, section_points, bent, fitted):
    """Unroll the same physical trunk-wall patch for each signal and the candidate render."""
    report = json.loads((case / "phase" / FAMILY / "phase_report.json").read_text())
    settings = SimpleNamespace(**report["settings"])
    target = pv.read(case / "phase" / FAMILY / "template_phase_target.obj")
    # Match the Step 08 crop, alignment and evidence normalisation, in (z,y,x) order.
    margin = settings.max_shift_mm + 15
    a = np.floor((registered.points.min(0) - margin - scan.org) / scan.sp).astype(int)
    b = np.ceil((registered.points.max(0) + margin - scan.org) / scan.sp).astype(int) + 1
    if np.any(a < 0) or np.any(b > scan.hu.shape):
        raise ValueError("Figure crop truncates the Step 08 evidence")
    sl = tuple(slice(i, j) for i, j in zip(a, b))
    hu = scan.hu[sl].T.copy()
    lum = scan.lumen[sl].T.copy()
    evidence, info = phase.build_evidence(hu, lum, scan.sp[::-1], settings, "cpu")
    for key in ("lumen_median_hu", "strut_contrast_ref"):
        if not np.isclose(info[key], report["evidence_info"][key], rtol=0.002):
            raise ValueError("Step 08 spatial crop or calibration disagrees with the stored run")
    origin = scan.org + a * scan.sp
    renderer = phase.Renderer(
        hu.shape,
        scan.sp.copy(),
        np.eye(3),
        origin,
        np.zeros(3),
        np.maximum(settings.psf_floor_mm, settings.psf_frac * scan.sp),
        "cpu",
    )
    with torch.no_grad():
        sim = renderer(torch.tensor(target.points.copy(), dtype=torch.float32)).numpy()
    c = axes["trunk"]
    tangent, u, v = phase.frames(c)
    pts = target.points
    _, nn = cKDTree(np.concatenate([axes[k] for k in BRANCHES])).query(pts)
    on_trunk = nn < len(c)
    along = nn[on_trunk]
    rel = pts[on_trunk] - c[along]
    radii = np.linalg.norm(rel - (rel * tangent[along]).sum(1)[:, None] * tangent[along], axis=1)
    rad = np.array(
        [np.median(radii[along == i]) if (along == i).sum() > 3 else np.nan for i in range(len(c))]
    )
    valid = np.flatnonzero(np.isfinite(rad))
    rad = ndimage.gaussian_filter1d(np.interp(np.arange(len(c)), valid, rad[valid]), 3)
    arcs = np.linspace(27, 4, 236)
    theta = np.linspace(-0.83 * np.pi, 0.55 * np.pi, 490)

    def interp(arr):
        return np.stack([np.interp(arcs, np.arange(len(c)), column) for column in arr.T], 1)[:, None, :]

    dirs = interp(u) * np.cos(theta)[None, :, None] + interp(v) * np.sin(theta)[None, :, None]
    radius = np.interp(arcs, np.arange(len(c)), rad)[:, None, None]
    # Step 07 calibrates the attraction field against the entire segmented lumen.
    ct = nib.load(case / "centerlines/image_oriented.nii.gz")
    lumen = nib.load(case / "centerlines/mask_oriented.nii.gz")
    mask = nib.load(case / "stent_mask/stent_struts.nii.gz")
    if mask.shape != ct.shape or not np.allclose(mask.affine, ct.affine):
        raise ValueError("Strut mask and CT must share the same voxel grid")
    lumen_roi = ndimage.find_objects(np.asarray(lumen.dataobj) == 1)[0]
    reference = np.asarray(ct.dataobj[lumen_roi])[np.asarray(lumen.dataobj[lumen_roi]) == 1].astype(float)
    median = np.median(reference)
    sigma = 1.4826 * np.median(np.abs(reference - median))
    floor = importlib.import_module("06_init_template_on_image").METAL_FLOOR_HU
    lo, hi = max(median + 3 * sigma, floor), max(median + 600, 1200)
    score = np.clip((hu - lo) / (hi - lo), 0, 1)
    mask_start = np.rint((origin - (RAS_TO_LPS @ mask.affine)[:3, 3]) / scan.sp).astype(int)
    mask_roi = tuple(slice(i, i + n) for i, n in zip(mask_start, hu.shape[::-1]))
    struts = (np.asarray(mask.dataobj[mask_roi]) == 1).astype(np.uint8).T
    save_row_sections(section_points, origin, scan.sp, hu, lum, score, evidence, struts, sim, assets)

    def unrolled_wall(volume, order=1):
        images = []
        for offset in np.arange(-2, 2.1, 0.5):
            p = (interp(c) + (radius + offset) * dirs - origin) / scan.sp
            images.append(
                ndimage.map_coordinates(volume, p.reshape(-1, 3)[:, ::-1].T,
                                        order=order).reshape(p.shape[:2])
            )
        return np.maximum.reduce(images)

    def window(wall):
        lo, hi = np.percentile(wall, [12, 98])
        return np.uint8(255 * np.clip((wall - lo) / (hi - lo), 0, 1) ** 0.78)

    for name, volume in (("filtered_ct", evidence), ("rendered_target", sim),
                         ("metal_score", score), ("strut_mask", struts)):
        wall = unrolled_wall(volume, order=0 if name == "strut_mask" else 1)
        if name in ("metal_score", "strut_mask"):
            Image.fromarray(np.uint8(255 * wall)).save(assets / (name + ".png"))
            continue
        Image.fromarray(window(wall)).save(assets / (name + ".png"))

    # Use one wall patch and one intensity threshold throughout the comparison.
    # These are the saved meshes at each stage, including the candidate actually selected.
    rendered_walls = {}
    for stage, mesh in (("initial", bent), ("graph", registered), ("final", fitted)):
        with torch.no_grad():
            volume = renderer(torch.tensor(mesh.points.copy(), dtype=torch.float32)).numpy()
        rendered_walls[stage] = unrolled_wall(volume)
        del volume
    threshold = 0.48 * np.percentile(rendered_walls["final"], 98)
    for stage, wall in rendered_walls.items():
        inside = wall >= threshold
        edge = inside ^ ndimage.binary_erosion(inside, iterations=2, border_value=1)
        contour = Image.new("RGBA", (wall.shape[1], wall.shape[0]), "#00C4C8")
        contour.putalpha(Image.fromarray(255 * edge.astype("uint8")))
        contour.save(assets / f"wall_{stage}_contour.png")
    Image.fromarray(window(rendered_walls["final"])).save(assets / "rendered_final.png")


def centerlines_in_mask(case, lumen, stent, mesh):
    """Anterior projection of the native binary strut mask, with both axes in the same LPS field."""
    mask = nib.load(case / "stent_mask/stent_struts.nii.gz")
    aff = np.diag([-1.0, -1.0, 1.0, 1.0]) @ mask.affine
    sp = aff.diagonal()[:3]
    if np.any(sp <= 0) or not np.allclose(aff[:3, :3], np.diag(sp)):
        raise ValueError("Strut mask must use the oriented LPS grid")
    zlo = min(lumen["bif"][2], stent["bif"][2]) - 17
    zhi = mesh.points[:, 2].max() + 6
    xmin, xmax = mesh.points[:, 0].min() - 5, mesh.points[:, 0].max() + 5
    field = Field((xmin + xmax) / 2, (zlo + zhi) / 2, xmax - xmin, zhi - zlo)
    depth = np.vstack([axes[b] for axes in (lumen, stent) for b in BRANCHES])
    depth = depth[(depth[:, 2] >= zlo) & (depth[:, 2] <= zhi), 1]
    origin = aff[:3, 3]
    low = np.maximum(0, np.floor(([xmin, depth.min() - 22, zlo] - origin) / sp).astype(int))
    high = np.minimum(mask.shape, np.ceil(([xmax, depth.max() + 22, zhi] - origin) / sp).astype(int) + 1)
    voxels = np.asarray(mask.dataobj[tuple(slice(a, b) for a, b in zip(low, high))]) == 1
    x, z = field.samples(9)
    ij = np.stack(((x - origin[0]) / sp[0] - low[0], (z - origin[2]) / sp[2] - low[2]))
    thickness = ndimage.map_coordinates(voxels.sum(axis=1, dtype=np.float32) * sp[1], ij, order=1)
    opacity = 1 - np.exp(-thickness / 2)
    rgb = 255 + opacity[..., None] * (np.array([155, 171, 174]) - 255)
    image = Image.fromarray(rgb.astype("uint8"))
    draw = ImageDraw.Draw(image)
    for paths, col, width in ((lumen, "#AF764A", 12), (stent, "#087781", 10)):
        for branch in BRANCHES:
            pts = field.xy(paths[branch]) * image.size
            draw.line([tuple(p) for p in pts], fill=col, width=width)
        x, y = field.xy(paths["bif"]) * image.size
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), fill=col, outline="white", width=2)
    return image, {name: field.xy(paths["bif"]).tolist()
                   for name, paths in (("lumen", lumen), ("graft", stent))}


def strut_length_surface(mesh, nodes=None):
    """Render the anterior template or bent mesh with depth-tested graph nodes."""
    low, high = mesh.points.min(0), mesh.points.max(0)
    mid = (low + high) / 2
    width, height = high[0] - low[0] + 5, high[2] - low[2] + 4
    pl = pv.Plotter(off_screen=True, window_size=(int(width * 11), int(height * 11)))
    try:
        pl.set_background("white")
        pl.add_mesh(mesh, color="#466572", smooth_shading=True, ambient=0.49, diffuse=0.54, specular=0.12)
        if nodes is not None:
            for center in nodes:
                marker = pv.Sphere(radius=0.9, center=center, theta_resolution=12, phi_resolution=10)
                pl.add_mesh(marker, color="#CA6D2C", ambient=0.55)
        pl.camera_position = [mid + [0, -450, 0], mid, [0, 0, 1]]
        pl.camera.parallel_projection = True
        pl.camera.parallel_scale = height / 2
        pl.camera.reset_clipping_range()
        rgba = Image.fromarray(pl.screenshot(transparent_background=True))
    finally:
        pl.close()
    white = Image.new("RGB", rgba.size, "white")
    white.paste(rgba, mask=rgba.getchannel("A"))
    # Keep the fine struts visible at manuscript width.
    return white.filter(ImageFilter.MinFilter(3))


def prepare_p2(case, template, assets):
    """Render the template and the selected bent mesh with its first-level graph nodes."""
    registration = json.loads((case / "final" / FAMILY / "registration_report.json").read_text())
    initial = json.loads((case / "init" / FAMILY / "init_report.json").read_text())
    key = "template_bent_alt" if registration["best"] == "alt" else "template_bent"
    if initial["files"][key + "*"] != registration["files"]["template_registered*"]:
        raise ValueError(f"{CASE}: bent and registered meshes have different limb assignments")
    bent = pv.read(case / "init" / FAMILY / (key + ".obj"))
    with np.load(case / "final" / FAMILY / "registration_nodes.npz") as data:
        nodes = data["stage1_nodes"]
    strut_length_surface(template).save(assets / "p2_template.png")
    # VTK's smooth-shading normals can reorient faces in place.
    strut_length_surface(bent.copy(), nodes).save(assets / "p2_graph.png")
    # The long and short limbs overlap in the anterior view of this catalog template.
    # Look along its x-axis so both limbs and the junction can be labelled.
    side = template.copy()
    side.points = template.points[:, [1, 0, 2]].copy()
    side.points[:, 1] *= -1
    strut_length_surface(side).save(assets / "template_side.png")
    return bent, key, nodes


def save_row_meshes(case, bent, key, coarse_nodes, registered, fitted, field, angle, assets):
    """Show initial and registered meshes in the same physical view as the CT projection."""
    if not np.array_equal(bent.regular_faces, registered.regular_faces):
        raise ValueError("Registration must preserve vertex correspondence with the initial mesh")
    distance, indices = cKDTree(bent.points).query(coarse_nodes)
    if np.any(distance > 0.001) or len(np.unique(indices)) != len(indices):
        raise ValueError("Coarse graph nodes do not match vertices of the chosen initial mesh")
    # Step 07 samples graph nodes from surface vertices. Follow these same vertices
    # through all graph levels and the final edge-length correction.
    co, sn = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    basis = np.array([[co, -sn, 0], [sn, co, 0], [0, 0, 1]])
    # Project the *same vertex ids* after each deformation. Field.xy uses the
    # same orthographic camera as mesh_overlay and the underlying CT slab.
    projected = {"vertex_ids": indices.tolist()}
    for stage, mesh in (("graph", registered), ("final", fitted)):
        if not np.array_equal(bent.regular_faces, mesh.regular_faces):
            raise ValueError(f"{stage} mesh has lost template vertex correspondence")
        surface = mesh.copy()
        surface.points = mesh.points @ basis
        projected[stage] = field.xy(surface.points[indices]).tolist()
        if stage == "graph":
            mesh_overlay(surface, field).save(assets / "graph_mesh.png")
    (assets / "graph_nodes.json").write_text(json.dumps(projected))
    axes_path = key.replace("template_bent", "template_centerlines_bent") + ".npz"
    with np.load(case / "init" / FAMILY / axes_path) as data:
        paths = [data[k] @ basis for k in BRANCHES]
    size = (round(field.w * 12), round(field.h * 12))
    for name, mesh in (("initial_centerline", bent), ("graph_on_ct", registered)):
        initial = name == "initial_centerline"
        surface = mesh.copy()
        surface.points = mesh.points @ basis
        mid = np.array([field.x, np.mean(surface.points[:, 1]), field.z])
        plot = pv.Plotter(off_screen=True, window_size=size)
        try:
            plot.set_background("white" if initial else "black")
            plot.add_mesh(surface, color="#506575" if initial else "#00A5B0", lighting=False)
            if initial:
                for path in paths:
                    tube = pv.lines_from_points(path).tube(radius=0.72)
                    plot.add_mesh(tube, color="#02877F", lighting=False)
            else:
                cloud = pv.PolyData(surface.points[indices])
                dots = cloud.glyph(orient=False, scale=False, geom=pv.Sphere(radius=1.0))
                plot.add_mesh(dots, color="#FFAE48", lighting=False)
            plot.camera_position = [mid + [0, -600, 0], mid, [0, 0, 1]]
            plot.camera.parallel_projection = True
            plot.camera.parallel_scale = field.h / 2
            plot.camera.reset_clipping_range()
            overlay = Image.fromarray(plot.screenshot(transparent_background=True))
        finally:
            plot.close()
        if initial:
            base = Image.new("RGB", size, "white")
        else:
            with Image.open(assets / "ct.png") as ct:
                base = ct.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        base.paste(overlay, mask=overlay.getchannel("A"))
        base.save(assets / (name + ".png"))


def prepare_method(assets):
    case = NL_RUN / CASE
    assets.mkdir(parents=True, exist_ok=True)
    family = json.loads((case / "family_selection.json").read_text())["selected_geometry"]
    if family != FAMILY:
        raise ValueError(f"{CASE}: selected {family}, expected {FAMILY}")
    record = json.loads(MAPPING.read_text())["images"][CASE]
    days = (date.fromisoformat(record["scan_date"]) - date.fromisoformat(record["intervention_date"])).days
    template = pv.read(DATA_ROOT / "templates" / f"{FAMILY}.obj")
    fit = pv.read(case / "local" / FAMILY / "template_local.obj")
    if not np.array_equal(template.regular_faces, fit.regular_faces):
        raise ValueError("Selected mesh no longer has the template connectivity")
    bent, key, nodes = prepare_p2(case, template, assets)
    oblique, angle = crown_view(template, fit)
    with np.load(case / "centerlines/centerlines.npz") as data:
        lumen_axes = {k: data[k] for k in (*BRANCHES, "bif")}
    with np.load(case / "centerlines_stent/centerlines.npz") as data:
        stent_axes = {k: data[k] for k in (*BRANCHES, "bif")}
    scan = Scan(case, fit, lumen_axes)
    field = Field.around(oblique.points, pad=6)
    depth = [np.floor(oblique.points[:, 1].min() - 1.5), np.ceil(oblique.points[:, 1].max() + 1.5)]
    scan.projection(field, angle, depth, [-135, 1315]).save(assets / "ct.png")
    mesh_overlay(oblique, field).save(assets / "fit_on_ct.png")
    axis = lumen_axes["trunk"]
    split_index = np.argmin(np.linalg.norm(axis - stent_axes["bif"], axis=1))
    for name, index in (("one", split_index + 30), ("two", split_index - 28)):
        if not 3 <= index < len(axis) - 3:
            raise ValueError("Section outside the lumen axis")
        scan.section(axis, index).save(assets / (name + ".png"))
    axes_image, splits = centerlines_in_mask(case, lumen_axes, stent_axes, fit)
    axes_image.save(assets / "axes.png")
    (assets / "split_positions.json").write_text(json.dumps(splits))
    registered = pv.read(case / "final" / FAMILY / "template_registered.obj")
    save_row_meshes(case, bent, key, nodes, registered, fit, field, angle, assets)
    points, _ = scan.section_plane(axis, split_index - 28, width=38, samples=480)
    image_evidence(case, registered, stent_axes, scan, assets, points, bent, fit)
    return days


class MethodPanels(FigureSlide):
    def __init__(self, deck, assets, name, description):
        self.assets = assets
        super().__init__(deck, name, description)

    def image(self, key, box):
        x, y, w, h = box
        path = self.assets / (key + ".png")
        with Image.open(path) as im:
            ratio = im.width / im.height
        dw, dh = min(w, h * ratio), min(h, w / ratio)
        frame = x + (w - dw) / 2, y + (h - dh) / 2, dw, dh
        self.picture(path, *frame, key)
        return frame

    def clinical(self, box):
        # Both pictures depict the same LPS field. The mesh remains independently editable.
        frame = self.image("ct", box)
        self.picture(self.assets / "fit_on_ct.png", *frame, "Registered mesh on CT")
        return frame

    def arrow(self, x, y, x1, colour, width=0.56, head=2.5):
        self.line(x, y, x1, y, colour, width)
        self.line(x1 - head, y - 0.64 * head, x1, y, colour, width)
        self.line(x1 - head, y + 0.64 * head, x1, y, colour, width)


class MethodSlide(MethodPanels):
    def __init__(self, deck, assets, days, *, paper=False):
        description = (
            f"Patient L10, {days} days after EVAR. Gore Excluder RLT 26 mm. "
            "The template, centerlines, CT, fitted stages and phase report are from the same case. "
            "The five steps are shown in execution order. The grey strut mask contains the lumen "
            "and stent centerlines. The cross-sections show one ring above and two below the split. "
            "P2 pairs the straight device template with the bent mesh for the selected limb assignment. "
            "Copper spheres are the saved coarse deformation-graph nodes. P3 shows filtered CT "
            "and simulated metal over the same unrolled trunk patch. The input and final overlay "
            "use the same fixed CT slab and window. The whole selected surface is overlaid in teal. "
            "P2 panel source: selected bent OBJ and stage1_nodes from the registration."
        )
        name = "Figure 1 — RingFit registration overview"
        if paper:
            name += " — Paper visibility"
        super().__init__(deck, assets, name, description)


def draw_method(deck, assets, days):
    p = MethodSlide(deck, assets, days)
    ink, teal, caption = "172D37", "006E76", "4C6068"
    columns = (
        (
            2,
            68,
            "CT + lumen mask",
            "Prepare inputs",
            "Extract lumen axis\nand strut mask. Set\ndistal metal cutoff.",
        ),
        (76, 73, "P1", "Find graft split", "Find where one ring\nbecomes two. Refine\nthe limb centerlines."),
        (
            155,
            111,
            "P2",
            "Preserve strut lengths",
            "Test both limb assignments. Bend\nin four length-constrained steps,\nthen fit the graph to CT.",
        ),
        (272, 75, "P3", "Align rings", "Shift and rotate each\nbranch to match the\nfiltered CT."),
        (
            353,
            77,
            "Patient space",
            "Select final fit",
            "Check CT fit and strut\nlengths.",
        ),
    )
    for x, w, tag, title, copy in columns:
        p.text(x, 0.5, w, 10, tag, 6.6, True, teal)
        p.text(x, 10, w, 14, title, 8.4, True, ink)
        p.line(x, 26, x + w, 26, teal, 0.7)
        p.text(x, 119, w, 30, copy, 6.5, colour=ink)

    p.image("ct", (2, 30, 46, 76))
    p.image("p2_template", (50, 30, 20, 76))
    p.image("axes", (76, 30, 35, 76))
    p.image("one", (116, 31, 33, 33))
    p.image("two", (116, 72, 33, 33))

    p.image("p2_template", (157, 31, 35, 76))
    p.arrow(192, 68, 205, teal)
    p.image("p2_graph", (209, 30, 56, 76))

    p.image("filtered_ct", (272, 30, 75, 29))
    p.image("rendered_target", (272, 73, 75, 29))
    p.clinical((353, 30, 77, 76))
    for x, y, w, label in (
        (2, 106, 68, "CT and template"),
        (76, 106, 73, "Axes in strut mask"),
        (155, 106, 39, "Template"),
        (199, 106, 68, "Bent mesh and nodes"),
        (272, 59, 75, "Filtered CT"),
        (272, 103, 75, "Simulated metal"),
        (353, 106, 77, "Registered mesh on CT"),
    ):
        p.text(x, y, w, 10, label, 6.25, colour=caption, align=PP_ALIGN.CENTER)
    p.line(2, 153, 430, 153, "A6B6B7", 0.7)
    p.text(
        2, 155, 225, 18, f"Patient L10 · {days} days after EVAR  |  Gore Excluder RLT 26 mm", 6.2, True, ink
    )
    for x, colour, label in ((243, "AF764A", "Lumen axis"), (305, "087781", "Stent axis")):
        p.line(x, 164, x + 8, 164, colour, 1.05)
        p.text(x + 11, 159, 47, 10, label, 6.3, colour=caption)
    dot = p.slide.shapes.add_shape(MSO_SHAPE.OVAL, Pt(368), Pt(162), Pt(4), Pt(4))
    dot.name = "Deformation-graph node legend"
    dot.fill.solid()
    dot.fill.fore_color.rgb = RGBColor.from_string("CA6D2C")
    dot.line.fill.background()
    p.text(375, 159, 55, 10, "Graph node", 6.3, colour=caption)
    for shape in p.slide.shapes:
        remove_shadow(shape)


def draw_method_paper(deck, assets, days):
    fig = MethodSlide(deck, assets, days, paper=True)
    slide = fig.slide
    for x, y, width, title, challenge in (
        (4, 3, 122, "Prepare inputs", ""),
        (139, 3, 122, "Find graft split", "P1"),
        (274, 3, 154, "Preserve strut lengths", "P2"),
        (4, 165, 211, "Align rings", "P3"),
        (228, 165, 200, "Select final fit", ""),
    ):
        paper_text(slide, x, y, width, title, 10.1, bold=True)
        if challenge:
            paper_text(
                slide, x + width - 20, y + 0.8, 20, challenge, 8.7,
                bold=True, colour=PAPER_TEAL, align=PP_ALIGN.RIGHT,
            )
        fig.line(x, y + 15, x + width, y + 15, PAPER_TEAL, 0.7)

    for key, box in (
        ("ct", (9, 23, 66, 86)),
        ("p2_template", (79, 23, 43, 86)),
        ("axes", (143, 23, 58, 86)),
        ("one", (207, 23, 44, 40)),
        ("two", (207, 69, 44, 40)),
        ("p2_template", (278, 23, 52, 86)),
        ("p2_graph", (356, 23, 67, 86)),
        ("filtered_ct", (4, 184, 102, 52)),
        ("rendered_target", (113, 184, 102, 52)),
    ):
        fig.image(key, box)
    fig.arrow(326, 66, 347, PAPER_TEAL, width=0.75, head=3.2)
    fig.clinical((232, 183, 61, 86))

    for x, y, width, text in (
        (9, 111, 66, "CT"),
        (79, 111, 43, "Template"),
        (139, 111, 122, "Axes and CT cross-sections"),
        (278, 111, 52, "Template"),
        (344, 111, 84, "Bent mesh + nodes"),
        (4, 236, 102, "Filtered CT"),
        (113, 236, 102, "Simulated metal"),
    ):
        paper_text(slide, x, y, width, text, 8, colour=PAPER_MUTED, align=PP_ALIGN.CENTER)
    paper_text(slide, 376, 166, 52, "Patient space", 8, colour=PAPER_MUTED, align=PP_ALIGN.RIGHT)
    paper_text(slide, 303, 188, 125, "Registered mesh on CT", 8, colour=PAPER_MUTED)
    paper_text(
        slide, 4, 125, 122, "From CT and lumen mask,\nextract lumen axis and strut\nmask."
    )
    paper_text(slide, 139, 125, 122, "Locate stent bifurcation\nand refine the limb centerlines.")
    paper_text(
        slide, 274, 125, 154,
        "Test both limb assignments. Bend\nin four length-constrained steps,\nthen fit the graph to CT.",
    )
    paper_text(slide, 4, 252, 211, "Shift and rotate each branch to match the filtered CT.")
    paper_text(slide, 303, 205, 125, "Check CT fit and\nstrut lengths.")

    fig.line(4, 271, 428, 271, PAPER_RULE, 0.55)
    paper_text(slide, 4, 272.5, 216, f"L10 · {days} days after EVAR · Gore Excluder RLT 26 mm", 8)
    for x, colour, text in ((235, "AF764A", "Lumen axis"), (305, "087781", "Stent axis")):
        fig.line(x, 278, x + 11, 278, colour, 1.35)
        paper_text(slide, x + 14, 272.5, 53, text, 8)
    dot(slide, 375, 278, 5, "CA6D2C", None, 0, "Deformation-graph node legend")
    paper_text(slide, 382, 272.5, 46, "Graph node", 8)


class FigureOneOption(MethodPanels):
    """Alternative Figure 1 at the manuscript text width, with editable annotations."""

    def __init__(self, deck, assets, title, subtitle, caption):
        super().__init__(deck, assets, "Figure 1 — " + title, caption)
        paper_text(self.slide, 10, 7, 412, title, 15, bold=True)
        paper_text(self.slide, 10, 29, 412, subtitle, 9.5, colour=PAPER_MUTED)

    def label(self, x, y, w, text, size=9, *, bold=False, colour=PAPER_INK, centered=False):
        paper_text(self.slide, x, y, w, text, size, bold=bold, colour=colour,
                   align=PP_ALIGN.CENTER if centered else PP_ALIGN.LEFT)

    def callout(self, frame, anchor, label_x, label_y, label, colour=PAPER_MUTED):
        x, y, w, h = frame
        x0, y0 = x + w * anchor[0], y + h * anchor[1]
        self.line(x0, y0, label_x - 4, label_y + 5.2, colour, 0.65)
        self.label(label_x, label_y, 80, label, 8.5, colour=colour)


def device_template_panel(fig):
    fig.label(10, 52, 141, "(a)  Device template", 10.5, bold=True)
    template = fig.image("template_side", (11, 72, 46, 144))
    for anchor, y, text in (
        ((0.89, 0.04), 71, "Proximal trunk"),
        ((0.87, 0.15), 88, "Wire ring"),
        ((0.74, 0.25), 104, "Single strut"),
        ((0.54, 0.36), 123, "Graft bifurcation"),
        ((0.86, 0.57), 153, "Short limb"),
        ((0.50, 0.91), 194, "Long limb"),
    ):
        fig.callout(template, anchor, 68, y, text)


def draw_device_geometry(deck, assets, days):
    fig = FigureOneOption(
        deck, assets, "RingFit fits a known stent graft to postoperative CT",
        f"Gore Excluder RLT, 26 mm   ·   {days} days after repair",
        "RingFit fits the catalog metal-surface mesh of the implanted device to postoperative CT. "
        "The undeployed main body has a proximal trunk, repeating wire rings and two unequal limbs. "
        "Each strut is a wire segment. The centerlines show where the graft and lumen divide. "
        "The input and overlay use the identical CT projection. Below, three views of the same "
        "unrolled trunk-wall patch show the attraction field, filtered CT and binary strut mask. "
        "The registered mesh preserves the template vertices and their connections.",
    )
    device_template_panel(fig)
    fig.label(153, 52, 269, "(b)  Postoperative CT and fit", 10.5, bold=True)
    fig.image("ct", (152, 72, 78, 136))
    fig.image("axes", (246, 70, 71, 139))
    fig.clinical((343, 72, 78, 136))
    fig.label(152, 208, 78, "CT", centered=True)
    fig.label(241, 208, 81, "Centerlines", centered=True)
    fig.label(335, 208, 88, "Fitted mesh", bold=True, colour=PAPER_TEAL, centered=True)
    for x, colour, text in ((217, "087781", "Graft split"), (287, "AF764A", "Lumen split")):
        dot(fig.slide, x, 229, 4.2, colour, None, 0, text)
        fig.label(x + 5, 223.5, 58, text, 8, colour=colour)

    fig.line(10, 240, 422, 240, PAPER_RULE)
    fig.label(10, 246, 412, "CT evidence from the same patch of the graft wall", 10.5, bold=True)
    for x, key, title, role in (
        (10, "metal_score", "Metal score", "Attracts mesh vertices"),
        (152, "filtered_ct", "Filtered CT", "Compared with rendered metal"),
        (294, "strut_mask", "Binary strut mask", "Helps locate the graft split"),
    ):
        fig.image(key, (x, 265, 128, 58))
        fig.label(x, 326, 128, title, bold=True, centered=True)
        fig.label(x - 3, 340, 134, role, 8.2, centered=True)


def draw_bifurcations(deck, assets, days):
    fig = FigureOneOption(
        deck, assets, "The graft and the artery divide at different levels",
        f"Postoperative CT   ·   Gore Excluder RLT, 26 mm   ·   {days} days after repair",
        "In this case, the graft divides above the anatomical lumen bifurcation. Oblique CT "
        "sections perpendicular to the aortic centerline show a single graft ring above the "
        "device split and two limbs below it. The center shows both centerlines on an anterior "
        "projection of the binary strut mask. The lumen centerline is extracted from an nnU-Net "
        "lumen segmentation. The inferred device branches guide placement of the catalog template. "
        "The final mesh is overlaid on an oblique CT projection of the same scan.",
    )
    for x, w, title in ((10, 121, "CT cross-sections"), (145, 141, "Branch centerlines"),
                        (299, 123, "Fitted template")):
        fig.label(x, 56, w, title, 10.5, bold=True)
    fig.image("one", (10, 80, 84, 84))
    fig.label(10, 168, 125, "One ring above the split", 9)
    fig.image("two", (10, 192, 84, 84))
    fig.label(10, 280, 129, "Two limbs below the split", 9)

    frame = fig.image("axes", (141, 78, 93, 204))
    splits = json.loads((assets / "split_positions.json").read_text())
    fig.callout(frame, splits["graft"], 222, 113, "Graft\nsplit", "087781")
    fig.callout(frame, splits["lumen"], 226, 249, "Lumen\nsplit", "9A603A")
    fig.clinical((299, 80, 123, 198))
    fig.label(295, 280, 131, "Mesh on CT", 9, bold=True, colour=PAPER_TEAL, centered=True)

    fig.line(10, 302, 422, 302, PAPER_RULE)
    fig.label(10, 312, 412,
              "RingFit traces the arterial centerline in an nnU-Net lumen mask. The change from\n"
              "one ring to two locates the graft split and guides template placement.", 10)


def draw_rendering(deck, assets, days):
    fig = FigureOneOption(
        deck, assets, "How RingFit aligns repeating rings",
        f"Model-to-image registration   ·   Gore Excluder RLT, 26 mm   ·   {days} days after repair",
        "A known catalog mesh is bent along the device centerlines. The coarse graph nodes "
        "shown on the bent mesh control local rotations and translations during fitting, "
        "with penalties on changes in strut length. For refinement, a differentiable renderer "
        "projects candidate mesh vertices into a 3D volume on the CT grid. The lower panels "
        "show matched unrolled patches of filtered CT and the rendered ring-correction candidate. "
        "Normalized cross-correlation guides refinement. CT agreement and deformation checks "
        "determine the selected mesh overlaid at upper right.",
    )
    for x, w, title in ((10, 111, "Device template"), (145, 128, "Deformation graph"),
                        (300, 122, "Selected fit on CT")):
        fig.label(x, 56, w, title, 10.5, bold=True, centered=True)
    fig.image("template_side", (10, 77, 111, 115))
    fig.image("p2_graph", (145, 77, 128, 115))
    fig.clinical((300, 77, 122, 115))
    fig.arrow(101, 135, 145, PAPER_TEAL, 0.9, 4)
    fig.arrow(264, 135, 301, PAPER_TEAL, 0.9, 4)
    fig.label(8, 198, 115, "Known wire geometry", 8.7, centered=True)
    dot(fig.slide, 175, 200, 4.5, "CA6D2C", None, 0, "Graph control node")
    fig.label(182, 194, 90, "Graph node", 8.7)
    fig.label(139, 206, 140, "Bend while limiting strut stretch", 8.5, centered=True)
    fig.label(290, 198, 140, "Template identities retained", 8.7, centered=True)

    fig.line(10, 220, 422, 220, PAPER_RULE)
    fig.label(10, 228, 412, "Differentiable rendering for ring alignment", 10.5, bold=True)
    for x, key, title in ((10, "filtered_ct", "Filtered CT"), (224, "rendered_target", "Rendered candidate")):
        fig.image(key, (x, 246, 198, 66))
        fig.label(x, 315, 198, title, 9, bold=True, centered=True)
    fig.label(10, 331, 412,
              "RingFit compares the filtered and rendered 3D volumes by normalized cross-correlation.\n"
              "Both views show the same patch of the graft wall.", 9)


def draw_figure_one_options(deck, assets, days):
    draw_device_geometry(deck, assets, days)
    draw_bifurcations(deck, assets, days)
    draw_rendering(deck, assets, days)


# Coordinates in points on the uncropped, single-row figure. Panel exports and
# the five independently movable PowerPoint pictures use these same boundaries.
ROW_WIDTH, ROW_HEIGHT = 800, 215
ROW_STAGES = (
    (0, 130, "01_inputs", "Inputs"),
    (130, 336, "02_image_descriptions", "Image descriptions"),
    (336, 472, "03_initial_placement", "Initial placement"),
    (472, 622, "04_graph_registration", "Graph registration"),
    (622, 800, "05_refinement", "Refinement"),
)


def export_method_row(assets, output):
    """Write a paper-ready strip and reusable panel and component PNGs."""
    output.mkdir(parents=True, exist_ok=True)
    components = output / "components"
    components.mkdir(exist_ok=True)
    fig = Figure(figsize=(ROW_WIDTH / 72, ROW_HEIGHT / 72), facecolor="white")
    ink, teal, copper = "#182F39", "#087781", "#9A603A"

    def label(x, y, value, size=11.2, *, align="center", bold=False, colour=ink):
        fig.text(x / ROW_WIDTH, 1 - y / ROW_HEIGHT, value, ha=align, va="center",
                 fontsize=size, fontfamily="DejaVu Sans", fontweight="bold" if bold else "normal",
                 color=colour, linespacing=1.02)

    def line(x0, y0, x1, y1, colour, weight):
        fig.add_artist(Line2D([x0 / ROW_WIDTH, x1 / ROW_WIDTH],
                              [1 - y0 / ROW_HEIGHT, 1 - y1 / ROW_HEIGHT],
                              transform=fig.transFigure, color=colour, linewidth=weight))

    def image(key, x, y, w, h, export_as=None):
        source = assets / (key + ".png")
        with Image.open(source) as im:
            data = np.asarray(im.convert("RGBA"))
        height, width = data.shape[:2]
        scale = min(w / width, h / height)
        dw, dh = scale * width, scale * height
        x, y = x + (w - dw) / 2, y + (h - dh) / 2
        ax = fig.add_axes([x / ROW_WIDTH, 1 - (y + dh) / ROW_HEIGHT,
                           dw / ROW_WIDTH, dh / ROW_HEIGHT])
        ax.imshow(data, interpolation="none")
        ax.set_axis_off()
        shutil.copyfile(source, components / ((export_as or key) + ".png"))
        return x, y, dw, dh

    for i, (start, end, _, title) in enumerate(ROW_STAGES, 1):
        label(start + 5, 11, f"{i}  {title}", 11.6, align="left", bold=True)
        line(start + 5, 23, end - 5, 23, "#94A8AB", 0.65)

    image("slice_lumen", 4, 34, 77, 149)
    image("template_side", 82, 33, 41, 151, "straight_template")
    label(42, 164, "CT + lumen\nmask")
    label(102, 198, "Straight\ntemplate")

    for x, key, title in (
        (136, "slice_metal", r"Metal score $M$"),
        (203, "slice_filtered", r"Filtered $\mathcal{F}$"),
        (270, "slice_struts", r"Strut mask $\mathcal{P}$"),
    ):
        image(key, x, 32, 60, 60)
        label(x + 30, 101, title, 9.9)
    frame = image("axes", 149, 113, 75, 98, "graft_lumen_centerlines")
    split_positions = json.loads((assets / "split_positions.json").read_text())
    for key, text, y, colour in (("graft", "Graft bifurcation", 141, teal),
                                 ("lumen", "Lumen bifurcation", 191, copper)):
        u, v = split_positions[key]
        line(frame[0] + frame[2] * u, frame[1] + frame[3] * v, 226, y, colour, 0.8)
        label(230, y, text, 10.5, align="left", colour=colour)

    image("initial_centerline", 344, 30, 120, 154)
    line(353, 198, 364, 198, teal, 2)
    label(369, 198, "Graft centerline", 10.5, align="left")
    image("graph_on_ct", 478, 30, 138, 154)
    label(512, 198, "●", 10, colour="#E99A2C")
    label(520, 198, "Graph nodes", 10.5, align="left")

    for x, key, title in ((627, "slice_rendered", "Rendered mesh"), (713, "slice_filtered", r"Filtered $\mathcal{F}$")):
        image(key, x, 31, 80, 62)
        label(x + 40, 103, title, 10.5)
    image("fit_on_ct", 630, 114, 90, 97, "final_mesh")
    label(720, 167, "Final mesh", 11.5, align="left", bold=True, colour=teal)

    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(output / "figure1_one_row.pdf", dpi=450)
    full_png = output / "figure1_one_row.png"
    fig.savefig(full_png, dpi=450)
    with Image.open(full_png) as full:
        for start, end, name, _ in ROW_STAGES:
            crop = (round(full.width * start / ROW_WIDTH), 0,
                    round(full.width * end / ROW_WIDTH), full.height)
            full.crop(crop).save(output / (name + ".png"), dpi=(450, 450))
    fig.clear()


def draw_method_row(deck, panels, days):
    fig = FigureSlide(
        deck, "Figure 1 — Five-step registration in one row",
        f"Gore Excluder RLT, 26 mm, {days} days after repair. The orange contour is the "
        "nnU-Net lumen mask on one CT section perpendicular to the aortic centerline below the "
        "graft bifurcation. Metal score M, filtered CT F, binary strut mask P, and the rendered "
        "candidate are sampled on this identical plane. The centerline projection marks the graft "
        "and lumen bifurcations. Initial placement shows the chosen template bent along its mapped "
        "branch centerlines. The graph panel shows the registered mesh on an oblique CT maximum-"
        "intensity projection. Orange dots track the saved coarse graph-node vertices to this "
        "stage. Refinement compares the rendered and filtered 3D volumes. The final image shows "
        "the selected mesh alone in the same orientation as the graph panel.",
    )
    scale = deck.slide_width.pt / ROW_WIDTH
    y = (deck.slide_height.pt - ROW_HEIGHT * scale) / 2
    for start, end, name, title in ROW_STAGES:
        fig.picture(panels / (name + ".png"), start * scale, y,
                    (end - start) * scale, ROW_HEIGHT * scale, title)


@dataclass
class Panel:
    code: str
    template: str
    assets: Path
    surface: np.ndarray  # rows [landmark id, normalized x, normalized y, 3D distance in mm]
    wall: np.ndarray
    surface_mm: float
    interval: tuple
    proxy: dict

    def manual(self, cutoff):
        d = self.surface[:, 3]
        return int(np.count_nonzero(d <= cutoff)), len(d)


def surface_projection(mesh, points, distances, path):
    xyz = np.asarray(mesh.points, dtype=float)
    low = np.minimum(xyz.min(0), points.min(0)) - 2
    high = np.maximum(xyz.max(0), points.max(0)) + 2
    middle = (low + high) / 2
    w, h = (high - low)[[0, 2]]
    pixels = (round(w * 11), round(h * 11))
    plot = pv.Plotter(off_screen=True, window_size=pixels)
    try:
        plot.set_background("white")
        plot.add_mesh(mesh, color="#2B657D", smooth_shading=True, ambient=0.44, diffuse=0.65, specular=0.1)
        plot.camera_position = [middle + [0, -450, 0], middle, [0, 0, 1]]
        plot.camera.parallel_projection = True
        plot.camera.parallel_scale = h / 2
        plot.camera.reset_clipping_range()
        Image.fromarray(plot.screenshot()).save(path)
    finally:
        plot.close()
    width_mm = h * pixels[0] / pixels[1]
    u = 0.5 + (points[:, 0] - middle[0]) / width_mm
    v = (high[2] - points[:, 2]) / h
    return np.column_stack((np.arange(len(points)), u, v, distances)), width_mm


def wall_projection(case, mesh_path, mesh, points, distances, work, assets):
    ct = nib.load(case / "centerlines/image_oriented.nii.gz")
    mask = nib.load(case / "stent_mask/stent_struts.nii.gz")
    affine = RAS_TO_LPS @ ct.affine
    spacing = affine.diagonal()[:3]
    if (
        ct.shape != mask.shape
        or not np.allclose(ct.affine, mask.affine)
        or np.any(spacing <= 0)
        or not np.allclose(affine[:3, :3], np.diag(spacing))
    ):
        raise ValueError(f"{case.name}: inconsistent oriented scan and strut mask")
    report = json.loads(mesh_path.with_name("local_report.json").read_text())
    folder = Path(report.get("settings", {}).get("image_dir", "")).name
    if folder not in {"centerlines", "centerlines_stent"}:
        folder = "centerlines_stent"
    with np.load(case / folder / "centerlines.npz") as lines:
        axes = {leg: lines[leg] for leg in ("trunk", "left", "right")}
    origin = affine[:3, 3]
    ids = np.argwhere(np.asarray(mask.dataobj) == 1)
    bounds = (np.vstack([mesh.points, *axes.values(), points]) - origin) / spacing
    pad = np.ceil(22 / spacing)
    lo = np.maximum(0, np.floor(np.minimum(ids.min(0), bounds.min(0)) - pad).astype(int))
    hi = np.minimum(ct.shape, np.ceil(np.maximum(ids.max(0), bounds.max(0)) + pad + 1).astype(int))
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    hu = np.rint(ct.dataobj[crop]).clip(-32768, 32767).astype("<i2")
    local_origin = origin + lo * spacing
    hu.T.tofile(work / "ct.bin")
    ((ids - lo) @ [1, hu.shape[0], hu.shape[0] * hu.shape[1]]).astype("<u4").tofile(work / "struts.bin")
    (mesh.points.astype(float) - local_origin).astype("<f4").tofile(work / "vertices.bin")
    mesh.regular_faces.astype("<u4").tofile(work / "faces.bin")
    meta = dict(
        size=hu.shape,
        spacing=spacing.tolist(),
        lines={leg: ((coords - local_origin) / spacing).tolist() for leg, coords in axes.items()},
        points=[
            dict(id=i, p=p.tolist(), d=float(d))
            for i, (p, d) in enumerate(zip(points - local_origin, distances))
        ],
    )
    (work / "input.json").write_text(json.dumps(meta))
    subprocess.run(
        ["node", "--input-type=module", "-e", DASHBOARD_JS, str(CODE_ROOT / "apps/dashboard"), str(work)],
        check=True,
    )
    view = json.loads((work / "unroll.json").read_text())
    shape = view["height"], view["width"]
    wall_hu = np.fromfile(work / "hu.bin", "<i2").reshape(shape)[::-1]
    fitted_mask = np.fromfile(work / "mesh.bin", np.uint8).reshape(shape)[::-1]
    np.savez_compressed(
        assets / "wall.npz", hu=wall_hu, mesh_mask=fitted_mask, start_mm=view["start"], end_mm=view["end"]
    )
    grey = np.repeat((255 * np.clip((wall_hu.astype(float) - 100) / 1000, 0, 1))[..., None], 3, axis=2)
    alpha = 0.72 * fitted_mask[..., None]
    overlay = (1 - alpha) * grey + alpha * np.array([65, 173, 226])
    Image.fromarray(np.rint(grey).astype(np.uint8)).save(assets / "ct.png")
    Image.fromarray(np.rint(overlay).astype(np.uint8)).save(assets / "overlay.png")
    return np.asarray(view["points"], dtype=float), (view["start"], view["end"])


def prepare_landmarks(evaluation, work, assets):
    panels = []
    for code, case_id, template in CASES:
        case = ANNOTATED_RUN / case_id
        if json.loads((case / "family_selection.json").read_text())["selected_geometry"] != template:
            raise ValueError(f"{case_id}: selected template differs from case label {code}")
        dest = assets / code
        dest.mkdir(parents=True, exist_ok=True)
        p = np.asarray(evaluation[case_id]["obs"]["observer1"]["P"])
        d = np.asarray(evaluation[case_id]["mesh"]["local"]["observer1"]["surf"]).ravel()
        if p.shape != (len(d), 3) or not np.all(np.isfinite(d)) or np.any(d < 0):
            raise ValueError(f"{code}: invalid observer 1 landmarks or distances")
        mesh_path = case / "local" / template / "template_local.obj"
        mesh = pv.read(mesh_path)
        surface, width_mm = surface_projection(mesh, p, d, dest / "surface.png")
        wall, interval = wall_projection(case, mesh_path, mesh, p, d, work, dest)
        metrics = json.loads((case / "quality/local/quality.json").read_text())["stent_alignment"][
            "tolerance_metrics"
        ]
        proxy = {t: metrics[f"{t:g}mm"]["recall"] for t in CUTS}
        for name, rows in (("surface", surface), ("wall", wall)):
            if np.any((rows[:, 1:3] < 0) | (rows[:, 1:3] > 1)):
                raise ValueError(f"{code}: points outside {name} panel")
            np.savetxt(
                dest / (name + "_points.csv"),
                rows,
                delimiter=",",
                fmt=["%d", "%.10f", "%.10f", "%.10f"],
                header="observer1_index,x_fraction,y_fraction,surface_distance_mm",
                comments="",
            )
        panels.append(Panel(code, template, dest, surface, wall, width_mm, interval, proxy))
        print(f"{code}: {len(surface)} landmarks, {len(wall)} visible on the unrolled trunk", flush=True)
    return panels


def label(slide, x, y, w, h, value, size, bold=False, colour=LANDMARK_INK, align=PP_ALIGN.LEFT):
    add_text(slide, x, y, w, h, value, size, bold, colour, align, line_height=1.16)


def rule(slide, x, y, w, colour, weight):
    sh = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(x + w), Pt(y))
    sh.line.color.rgb = RGBColor.from_string(colour)
    sh.line.width = Pt(weight)
    remove_shadow(sh)


def dot(slide, x, y, diameter, colour, edge, weight, name):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Pt(x - diameter / 2), Pt(y - diameter / 2), Pt(diameter), Pt(diameter)
    )
    sh.name = name
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(colour)
    if edge is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = RGBColor.from_string(edge)
        sh.line.width = Pt(weight)
    remove_shadow(sh)


def picture(slide, path, bounds, name):
    sh = slide.shapes.add_picture(str(path), *(Pt(v) for v in bounds))
    sh.name = name


def marks(slide, panel, bounds, view, cutoff, *, paper=False):
    x, y, w, h = bounds
    rows = panel.surface if view == "surface" else panel.wall
    green = SURFACE_GREEN if view == "surface" else WALL_GREEN
    for number, u, v, d in rows[np.argsort(rows[:, 3], kind="stable")]:
        colour = green if d <= 1 else AMBER if d <= cutoff else RED
        if view == "wall":
            edge = "15242A"
            near_diameter, far_diameter, weight = (2.58, 2.54, 0.31) if paper else (2.12, 2.04, 0.28)
            diameter = near_diameter if d <= 1 else far_diameter
        else:
            edge = SURFACE_GREEN_EDGE if d <= 1 else "473C3A"
            diameter = PAPER_SURFACE_MARKER_DIAMETER_PT if paper else SURFACE_MARKER_DIAMETER_PT
            weight = 0.27 if paper else 0.21
        dot(
            slide,
            x + u * w,
            y + v * h,
            diameter,
            colour,
            edge,
            weight,
            f"{panel.code} {view} | landmark {int(number)+1} | {d:.4f} mm",
        )


def landmark_slide(deck, panels, cutoff, letter, *, paper=False):
    name = f"Figure 2{letter} — Fitted surface and unrolled landmarks at {cutoff:g} mm"
    if paper:
        name += " — Paper visibility"
    slide = deck.slides.add_slide(deck.slide_layouts.get_by_name("Blank"))
    slide.name = name
    slide.shapes.turbo_add_enabled = True
    counts = ", ".join(f"{p.code} {len(p.wall)}/{len(p.surface)}" for p in panels)
    intervals = ", ".join(f"{p.code} {p.interval[0]:g}–{p.interval[1]:g} mm" for p in panels)
    notes_body(slide).text = (
        f"{name}\n\nBlue is the fitted template. Observer 1 landmarks are coloured by their 3D distance "
        f"to the fitted surface: green ≤1 mm, amber >1 through {cutoff:g} mm, red >{cutoff:g} mm. "
        "The two green swatches denote the same distance range: medium green on the fitted surface "
        "and bright green on the unrolled CT. "
        f"Manual recall counts all annotated landmarks within {cutoff:g} mm, divided by all landmarks in that scan. "
        "Proxy recall is the qualifying fraction of automatic CT strut-mask voxels within the modelled branch extent "
        f"whose nearest fitted mesh vertex is within {cutoff:g} mm. Both use the local fit.\n\n"
        "The unrolled maps span the full circumference of a 46 mm trunk segment. The proximal end is at the top. "
        "The dashboard samples CT across a ±4 mm band, with a 100–1100 HU display window. The fitted triangles "
        f"intersect the same band. Landmarks visible in the unrolled segment / total annotated: {counts}. "
        f"Arclength intervals above the bifurcation: {intervals}."
    )
    return slide


def draw_landmarks(deck, panels, cutoff, letter):
    # Use the manuscript's 432 × 175 pt artboard, physical scale bars, crops and columns.
    slide = landmark_slide(deck, panels, cutoff, letter)
    for i, panel in enumerate(panels):
        x = 2 + 144 * i
        template = "Endurant " + panel.template.split("_")[1] + " mm template"
        label(slide, x, 0, 17, 12, panel.code, 7.2, True, TEAL)
        label(slide, x + 18, 0, 122, 12, template, 7, True)
        rule(slide, x, 15, 140, TEAL, 0.7)
        label(slide, x, 17, 49, 10, "Fitted surface", 6.25, colour=LANDMARK_MUTED, align=PP_ALIGN.CENTER)
        label(slide, x + 54, 17, 86, 10, "Unrolled CT", 6.25, colour=LANDMARK_MUTED, align=PP_ALIGN.CENTER)
        label(
            slide,
            x + 54,
            74,
            86,
            10,
            "CT + mesh + points",
            6.25,
            colour=LANDMARK_MUTED,
            align=PP_ALIGN.CENTER,
        )
        with Image.open(panel.assets / "surface.png") as im:
            scale = min(49 / im.width, 105 / im.height)
            w, h = im.width * scale, im.height * scale
        surface = (x + 1 + (49 - w) / 2, 28 + (105 - h) / 2, w, h)
        wall = (x + 54, 86, 86, 44)
        picture(slide, panel.assets / "surface.png", surface, panel.code + "_surface")
        picture(slide, panel.assets / "ct.png", (x + 54, 29, 86, 44), panel.code + "_ct")
        picture(slide, panel.assets / "overlay.png", wall, panel.code + "_overlay")
        marks(slide, panel, surface, "surface", cutoff)
        marks(slide, panel, wall, "wall", cutoff)
        bar = 20 / panel.surface_mm * w
        rule(slide, x + 2, 135, bar, LANDMARK_INK, 0.9)
        label(slide, x + 4 + bar, 130, 32, 10, "20 mm", 5.5, colour=LANDMARK_MUTED)
        hits, n = panel.manual(cutoff)
        label(slide, x, 137, 82, 11, f"{hits}/{n}  ({hits/n:.0%})", 8.3, True)
        label(slide, x, 147, 82, 8, "Manual recall", 5.9, colour=LANDMARK_MUTED)
        label(slide, x + 87, 137, 53, 11, f"{panel.proxy[cutoff]:.0%}", 8.3, True, TEAL)
        label(slide, x + 87, 147, 53, 8, "Proxy recall", 5.9, colour=LANDMARK_MUTED)
    rule(slide, 2, 157, 428, "AEBFC0", 0.55)
    label(slide, 2, 159, 111, 12, "Observer 1 · distance to mesh", 6.5, True)
    dot(slide, 117, 165, 3.8, SURFACE_GREEN, SURFACE_GREEN_EDGE, 0.25, "Legend | Fitted surface ≤1 mm")
    for x, colour, text in [
        (122, WALL_GREEN, "≤1 mm"),
        (161, AMBER, f">1 to {cutoff:g} mm"),
        (228, RED, f">{cutoff:g} mm"),
    ]:
        dot(slide, x, 165, 3.8, colour, "243239", 0.27, "Legend | " + text)
        label(slide, x + 4.4, 159, 56, 12, text, 6.4)
    label(slide, 286, 159, 144, 12, f"Recall threshold  {cutoff:g} mm", 6.8, True, TEAL, PP_ALIGN.RIGHT)


def draw_landmarks_paper(deck, panels, cutoff, letter):
    slide = landmark_slide(deck, panels, cutoff, letter, paper=True)
    for x, width, title in (
        (4, 70, "Case and recall"), (74, 73, "Fitted surface"),
        (150, 135, "Unrolled CT"), (293, 135, "CT + mesh + points"),
    ):
        align = PP_ALIGN.LEFT if x == 4 else PP_ALIGN.CENTER
        paper_text(slide, x, 2, width, title, 9, bold=True, align=align)
    rule(slide, 4, 17, 424, PAPER_TEAL, 0.75)
    for i, panel in enumerate(panels):
        y = 18 + i * 101
        surface_path = panel.assets / "surface.png"
        with Image.open(surface_path) as image:
            scale = min(69 / image.width, 87 / image.height)
            width, height = image.width * scale, image.height * scale
        surface = (76 + (69 - width) / 2, y + 1 + (87 - height) / 2, width, height)
        # Match the original aspect ratio and use one frame for the CT and its landmarks.
        wall_height = 135 * 44 / 86
        wall = (293, y + 13, 135, wall_height)
        picture(slide, surface_path, surface, panel.code + "_surface")
        picture(slide, panel.assets / "ct.png", (150, y + 13, 135, wall_height), panel.code + "_ct")
        picture(slide, panel.assets / "overlay.png", wall, panel.code + "_overlay")
        marks(slide, panel, surface, "surface", cutoff, paper=True)
        marks(slide, panel, wall, "wall", cutoff, paper=True)

        bar = 20 * width / panel.surface_mm
        bar_start = 110 - (bar + 28) / 2
        rule(slide, bar_start, y + 92.6, bar, PAPER_INK, 0.9)
        paper_text(slide, bar_start + bar + 4, y + 87.7, 28, "20 mm", 8, colour=PAPER_MUTED)
        paper_text(slide, 4, y + 3, 66, panel.code, 10.2, bold=True, colour=PAPER_TEAL)
        diameter = panel.template.split("_")[1]
        paper_text(slide, 4, y + 17, 69, f"Endurant\n{diameter} mm template", 8.1)
        hits, n = panel.manual(cutoff)
        paper_text(slide, 4, y + 43, 69, "Manual recall", 8.1, colour=PAPER_MUTED)
        paper_text(slide, 4, y + 53, 69, f"{hits}/{n} ({hits/n:.0%})", 9, bold=True)
        paper_text(slide, 4, y + 69, 69, "Proxy recall", 8.1, colour=PAPER_MUTED)
        paper_text(slide, 4, y + 79, 69, f"{panel.proxy[cutoff]:.0%}", 9, bold=True, colour=PAPER_TEAL)
        rule(slide, 4, y + 100, 424, PAPER_RULE, 0.55)

    paper_text(slide, 4, 326, 136, "Observer 1 · distance to mesh")
    dot(slide, 147, 331.6, 4.5, SURFACE_GREEN, SURFACE_GREEN_EDGE, 0.33, "Legend | Fitted surface ≤1 mm")
    for x, colour, text in (
        (153.5, WALL_GREEN, "≤1 mm"), (203, AMBER, f">1 to {cutoff:g} mm"), (277, RED, f">{cutoff:g} mm"),
    ):
        dot(slide, x, 331.6, 4.5, colour, "243239", 0.33, "Legend | " + text)
        paper_text(slide, x + 6, 326, 67, text)
    paper_text(slide, 335, 326, 93, f"Recall at {cutoff:g} mm", colour=PAPER_TEAL, align=PP_ALIGN.RIGHT)


@dataclass
class Visit:
    patient: str
    folder: Path
    family: str
    month: float
    f1: float
    baseline: bool
    out: Path

    @property
    def mesh(self):
        return self.folder / "local" / self.family / "template_local.obj"

    @property
    def views(self):
        return ("front", "side") if self.patient in ("L10", "L6") else ("front",)


def select_visits(run, mapping_file, out):
    """Load the named manuscript visits, their elapsed times and final-fit scores."""
    mapping = json.loads(mapping_file.read_text())["images"]
    with (run / "batch_quality_all.csv").open(newline="") as stream:
        latest = {
            r["case"]: r
            for r in sorted(csv.DictReader(stream), key=lambda r: r["time"])
            if r["stage"] == "local"
        }
    visits = []
    for label, cases in LONGITUDINAL_CASES.items():
        for index, case in enumerate(cases):
            f1 = float(latest[case]["f1@1.5mm"])
            if not f1 >= MIN_F1:
                raise ValueError(f"{label}: {case} no longer meets the displayed F1 threshold")
            folder = run / case
            family = json.loads((folder / "family_selection.json").read_text())["selected_geometry"]
            expected = "gore_RLT_31" if label in ("L1", "L4", "L6") else FAMILY
            if family != expected:
                raise ValueError(f"{label}: expected {expected}, found {family} in {case}")
            dates = mapping[case]
            elapsed = date.fromisoformat(dates["scan_date"]) - date.fromisoformat(dates["intervention_date"])
            visit = Visit(
                label,
                folder,
                family,
                round(elapsed.days / 30.44, 1),
                f1,
                index == 0,
                out / label / dates["scan_date"],
            )
            visit.out.mkdir(parents=True, exist_ok=True)
            visits.append(visit)
    return visits


def measure(visits):
    """Save uncapped one-way distances and the rigid transform. Frame each patient as a series."""
    frames, stats = {}, {}
    for patient in dict.fromkeys(v.patient for v in visits):
        series = [v for v in visits if v.patient == patient]
        bounds = []
        for visit in series:
            m = pv.read(visit.mesh)
            moving = Surface(np.asarray(m.points, dtype=float), np.asarray(m.regular_faces))
            if visit.baseline:
                base = moving
                rotation, shift = np.eye(3), np.zeros(3)
            else:
                if not np.array_equal(base.faces, moving.faces):
                    raise ValueError(f"Template connectivity differs for {visit.folder.name}")
                rotation, shift = align_surfaces(base, moving)
            aligned = moving.vertices @ rotation + shift
            if not np.isclose(np.linalg.det(rotation), 1.0) or not np.allclose(
                rotation.T @ rotation, np.eye(3)
            ):
                raise ValueError(f"Invalid rigid transform in {visit.folder.name}")
            distances = base.tree.query(aligned, workers=4)[0]
            reverse = moving.tree.query((base.samples - shift) @ rotation.T)[0]
            median, p95 = np.percentile(np.r_[distances[moving.sample_indices], reverse], [50, 95])
            np.savez_compressed(
                visit.out / "distances.npz",
                distance_mm=distances.astype("f4"),
                rotation=rotation,
                shift_mm=shift,
            )
            stats[visit.folder.name] = (median, p95)
            bounds.extend((aligned.min(axis=0), aligned.max(axis=0)))
        frames[patient] = np.array([np.min(bounds, axis=0) - [4, 4, 6], np.max(bounds, axis=0) + 4])
    return frames, stats


def render_longitudinal(mesh, frame, view):
    low, high = frame
    mid = (low + high) / 2
    height = high[2] - low[2]
    axis = 1 if view == "side" else 0
    size = (round((high[axis] - low[axis]) * PIXELS_PER_MM), round(height * PIXELS_PER_MM))
    eye = np.array([1.0, 0, 0]) if view == "side" else np.array([0, -1.0, 0])
    plot = pv.Plotter(off_screen=True, window_size=size)
    try:
        plot.set_background("white")
        plot.add_mesh(mesh, scalars="rgb", rgb=True, lighting=False, show_scalar_bar=False)
        plot.camera_position = [mid + 550 * eye, mid, [0, 0, 1]]
        plot.camera.parallel_projection = True
        plot.camera.parallel_scale = height / 2
        plot.camera.reset_clipping_range()
        rgba = plot.screenshot(transparent_background=True)
    finally:
        plot.close()
    # Carry the nearest projected wire's colour into a 0.36 mm border for print.
    inside = rgba[:, :, 3] > 100
    distance, nearest = ndimage.distance_transform_edt(~inside, return_indices=True)
    border = (~inside) & (distance <= 2.9)
    rgba = rgba.copy()
    rgba[border] = rgba[nearest[0][border], nearest[1][border]]
    return Image.fromarray(rgba)


def render_visits(visits, frames):
    for visit in visits:
        print(f"{visit.patient} · {visit.month:.1f} months", flush=True)
        mesh = pv.read(visit.mesh)
        with np.load(visit.out / "distances.npz") as result:
            r, t, distances = result["rotation"], result["shift_mm"], result["distance_mm"]
        mesh.points = mesh.points @ r + t
        colour_index = np.rint(255 * np.clip(distances / MAX_DISTANCE_MM, 0, 1)).astype("u1")
        mesh.point_data["rgb"] = COLOURS[colour_index]
        for view in visit.views:
            foreground = render_longitudinal(mesh, frames[visit.patient], view)
            foreground.save(visit.out / f"{view}_mesh.png")


def speaker_notes(visits, stats):
    first = ", ".join(f"{v.patient} at {v.month:.1f} months" for v in visits if v.baseline)
    caption = (
        "Each follow-up fit is rigidly aligned to its "
        f"patient's first postoperative fit ({first}). Colour gives the unsigned 3D distance "
        "from each visit vertex to the nearest baseline mesh vertex. Time is months after EVAR. "
    )
    methods = (
        "The dashboard fits whole-graft rotation and translation using 4,096 deterministic area-weighted "
        "vertices per mesh and symmetric closest-point alignment. Final distances use the full target mesh. "
        "Whole-graft pose is removed. Residuals can reflect differences in either graft shape or the fits. "
        "The baseline has zero distance to itself. Colours saturate at 6 mm. Projected wires are thickened "
        "by approximately 0.36 mm for print after the distances have been calculated. Displayed visits meet "
        "the proxy F1 cutoff of 0.60 at 1.5 mm."
    )
    summary = []
    for v in visits:
        median, p95 = stats[v.folder.name]
        summary.append(
            f"{v.patient} · {v.month:.1f} months · median {median:.2f} mm · "
            f"95th percentile {p95:.2f} mm · proxy F1 {v.f1:.2f}"
        )
    return (
        "Figure 3 (fig:long), longitudinal follow-up.\n\nSuggested caption\n"
        + caption
        + "The enlarged panels show the fitted meshes alone."
        + "\n\nMeasurement and interpretation\n"
        + methods
        + "\n\nSymmetric surface distances, calculated in both directions before colour clipping\n"
        + "\n".join(summary)
    )


def draw_longitudinal(deck, visits, frames, stats, colourbar):
    title = "Shape change in the fitted mesh"
    fig = FigureSlide(deck, f"Figure 3F — {title}", speaker_notes(visits, stats))
    fig.text(4, 0.5, 267, 16, title, 11.3, True)
    fig.text(270, 1, 158, 15, "Gore Excluder RLT 26 mm template", 6.5, colour=MUTED, align=PP_ALIGN.RIGHT)
    fig.line(4, 18, 428, 18, INK, 0.65)
    left, split, height = 4.0, 192.0, 98.0
    fig.heading(left, "a", "L10 · front and side")
    fig.heading(split, "b", "L2 · front")
    fig.text(284, 20, 144, 11, "Ref. = first scan after EVAR", 6.25, colour=MUTED, align=PP_ALIGN.RIGHT)
    fig.line(split - 3, 22, split - 3, 140)
    views = []
    for patient, start, end in [("L10", left, split - 4), ("L2", split, 428.0)]:
        series = [visit for visit in visits if visit.patient == patient]
        visit_width = (end - start) / len(series)
        size = frames[patient][1] - frames[patient][0]
        for j, visit in enumerate(series):
            x = start + j * visit_width
            label = f"{visit.month:.1f} mo" + (" ref." if visit.baseline else "")
            fig.text(x, 31.8, visit_width, 9.5, label, 6.6, True, GREEN, PP_ALIGN.CENTER)
            widths = [size[0], size[1]] if len(visit.views) == 2 else [size[0]]
            for view, mm in zip(visit.views, widths):
                cell = visit_width * mm / sum(widths)
                views.append((visit, view, x, cell, mm, size[2]))
                x += cell
    scale = min(min((cell - 1.6) / mm, height / z) for _, _, _, cell, mm, z in views)
    for visit, view, x, cell, mm, z in views:
        w, h = mm * scale, z * scale
        left_edge = x + (cell - w) / 2
        tag = f"{visit.patient} {visit.month:.1f} mo, {view} | "
        top = 42 + (height - h) / 2
        fig.picture(visit.out / f"{view}_mesh.png", left_edge, top, w, h, tag + "fitted mesh, alone")
    fig.legend(colourbar, scale)
    for shape in fig.slide.shapes:
        remove_shadow(shape)
    return scale


def draw_longitudinal_paper(deck, visits, frames, stats, colourbar, original_scale, second_patient="L2"):
    name = "Figure 3F — Shape change in the fitted mesh — Paper visibility"
    if second_patient != "L2":
        name += f" — L10 and {second_patient}"
    fig = FigureSlide(deck, name, speaker_notes(visits, stats))
    slide = fig.slide
    paper_text(slide, 4, 3, 12, "a", 10, bold=True, colour=PAPER_TEAL)
    paper_text(slide, 18, 3, 157, "L10 · front and side", 10, bold=True)
    paper_text(slide, 230, 4.2, 198, "Gore Excluder RLT 26 mm template", colour=PAPER_MUTED, align=PP_ALIGN.RIGHT)
    fig.line(4, 18, 428, 18, PAPER_TEAL, 0.75)
    paper_text(slide, 4, 171, 12, "b", 10, bold=True, colour=PAPER_TEAL)
    second_label = f"{second_patient} · front"
    if second_patient == "L6":
        second_label += " and side"
    if second_patient in ("L1", "L4", "L6"):
        second_label += " · Gore Excluder RLT 31 mm"
    paper_text(slide, 18, 171, 224, second_label, 10, bold=True)
    paper_text(slide, 246, 172.2, 182, "Ref. = first scan after EVAR", colour=PAPER_MUTED, align=PP_ALIGN.RIGHT)
    fig.line(4, 186, 428, 186, PAPER_TEAL, 0.75)

    bent = [visit for visit in visits if visit.patient == "L10"]
    followup = [visit for visit in visits if visit.patient == second_patient]
    bent_w, bent_side_w, bent_h = frames["L10"][1] - frames["L10"][0]
    followup_w, followup_side_w, followup_h = frames[second_patient][1] - frames[second_patient][0]
    bent_cell, followup_cell = 424 / len(bent), 424 / len(followup)
    view_gap = 13
    # Keep a common scale across both patients and fit complete fields in the rows.
    scale = min(
        1.46 * original_scale, (bent_cell - view_gap) / (bent_w + bent_side_w),
        112 / bent_h, (followup_cell - 2) / followup_w, 130 / followup_h,
    )

    front_scale = scale
    if second_patient == "L1":
        # Match the edited slide. The slanted meshes can share transparent margins.
        scale = min(1.46 * original_scale, (bent_cell - view_gap) / (bent_w + bent_side_w), 112 / bent_h)
        front_scale = 122.12 / followup_h

    paired_rows = [(bent, bent_cell, bent_w, bent_side_w, bent_h, 22, 40, 152)]
    if second_patient == "L6":
        scale = min(scale, (followup_cell - view_gap - 4) / (followup_w + followup_side_w),
                    111 / followup_h)
        paired_rows.append((followup, followup_cell, followup_w, followup_side_w, followup_h, 189, 206, 318))
    else:
        w, h = followup_w * front_scale, followup_h * front_scale
        # Keep each full mesh inside the page, including the first and last.
        inset = max(followup_cell, w) / 2
        centres = np.linspace(4 + inset, 428 - inset, len(followup)) if len(followup) > 1 else [216]
        for centre, visit in zip(centres, followup):
            time = f"{visit.month:.1f} mo" + (" (ref.)" if visit.baseline else "")
            paper_text(slide, centre - followup_cell / 2, 189, followup_cell, time, 9.1, align=PP_ALIGN.CENTER)
            tag = f"{visit.patient} {visit.month:.1f} mo, front | fitted mesh, alone"
            fig.picture(visit.out / "front_mesh.png", centre - w / 2, 200, w, h, tag)

    for series, cell, front_mm, side_mm, height_mm, time_y, mesh_y, label_y in paired_rows:
        front_w, side_w = front_mm * scale, side_mm * scale
        pair_width = front_w + view_gap + side_w
        for i, visit in enumerate(series):
            x = 4 + i * cell + (cell - pair_width) / 2
            time = f"{visit.month:.1f} mo" + (" (ref.)" if visit.baseline else "")
            paper_text(slide, x, time_y, pair_width, time, 9.1, align=PP_ALIGN.CENTER)
            fig.line(x, time_y + 13, x + pair_width, time_y + 13, PAPER_RULE, 0.55)
            for view, width in zip(visit.views, (front_w, side_w)):
                tag = f"{visit.patient} {visit.month:.1f} mo, {view} | fitted mesh, alone"
                fig.picture(visit.out / f"{view}_mesh.png", x, mesh_y, width, height_mm * scale, tag)
                paper_text(slide, x, label_y, width, view.capitalize(), 8, colour=PAPER_MUTED, align=PP_ALIGN.CENTER)
                x += width + view_gap

    fig.line(4, 330, 428, 330, PAPER_RULE, 0.55)
    paper_text(slide, 4, 333, 119, "Distance to baseline (mm)")
    fig.picture(colourbar, 109, 336, 85, 5, "Distance scale, 0 to 6 mm and above")
    for j, tick in enumerate(("0", "2", "4", "≥6")):
        x = 109 + 85 * j / 3
        fig.line(x, 341, x, 343.2, PAPER_MUTED, 0.5)
        paper_text(slide, x - 10, 344, 20, tick, 8, colour=PAPER_MUTED, align=PP_ALIGN.CENTER)
    if second_patient == "L1":
        for x, panel, panel_scale in [(4, "a", scale), (41, "b", front_scale)]:
            paper_text(slide, x, 344.5, 8, panel, 8, bold=True, colour=PAPER_TEAL)
            fig.line(x + 9, 350, x + 9 + 20 * panel_scale, 350, PAPER_INK, 0.95)
        paper_text(slide, 76, 344.5, 29, "20 mm", 8, colour=PAPER_MUTED)
    else:
        bar_end = 4 + 20 * scale
        fig.line(4, 350, bar_end, 350, PAPER_INK, 0.95)
        paper_text(slide, bar_end + 4, 344.5, 42, "20 mm", 8, colour=PAPER_MUTED)
    paper_text(
        slide, 204, 333, 224, "Nearest baseline strut after whole-graft rigid alignment", 8.3, align=PP_ALIGN.RIGHT
    )
    paper_text(
        slide, 204, 344.5, 224, f"Displayed visits · proxy F1 ≥ {MIN_F1:.0%} at 1.5 mm", 8.3,
        colour=PAPER_MUTED, align=PP_ALIGN.RIGHT,
    )


def submission_panel(path, source, references):
    """Preserve the authored PNG encoding when a fresh render agrees to rounding."""
    rendered = path.read_bytes()
    if references is None or source not in references.namelist():
        return rendered
    reference = references.read(source)
    if rendered == reference:
        return rendered
    # Off-screen VTK shading can round an 8-bit channel up or down by one
    # on successive runs. Larger changes must come through in the new deck.
    with Image.open(BytesIO(rendered)) as new, Image.open(BytesIO(reference)) as old:
        if new.mode == old.mode and new.size == old.size:
            delta = ImageChops.difference(new, old)
            if all(high <= 1 for _, high in delta.getextrema()):
                return reference
    return rendered


def write_submission_deck(output, assets, row, visits):
    """Combine the saved PowerPoint document parts with the generated study panels."""
    series = {f"longitudinal/{v.patient}/{v.month:.1f}/{view}_mesh.png": v.out / f"{view}_mesh.png"
              for v in visits for view in v.views}
    reference_file = DATA_ROOT / "paper_reference_renders.zip"
    with ZipFile(Path(__file__).with_name("submission_layout.zip")) as layout:
        container = bytearray(layout.read("office_package.bin"))
        slots = json.loads(layout.read("panel_sources.json"))

    pictures = {}
    with ZipFile(reference_file) if reference_file.is_file() else nullcontext() as references:
        for part, slot in slots.items():
            source = slot["source"]
            path = series.get(source, assets / source)
            if source.startswith("figure1_one_row/"):
                path = row / Path(source).name
            pictures[part] = submission_panel(path, source, references)

    # PowerPoint stored its PNGs uncompressed. The layout retains their ZIP
    # headers, directory, and offsets, with empty space for the actual pixels.
    # Restoring matching PNGs also reproduces the author's exact file bytes.
    with ZipFile(BytesIO(container)) as office:
        for part, data in pictures.items():
            info = office.getinfo(part)
            if info.file_size != len(data) or info.CRC != zlib.crc32(data):
                break
            offset = slots[part]["offset"]
            container[offset:offset + len(data)] = data
        else:
            output.write_bytes(container)
            return

        # A changed render needs new ZIP lengths and checksums. The authored
        # XML and native shapes still apply, including the combined slide.
        with ZipFile(output, "w", ZIP_DEFLATED) as package:
            for part in office.namelist():
                data = pictures[part] if part in pictures else office.read(part)
                package.writestr(part, data)


def original_deck(method, days, panels, visits, frames, stats, bar, row):
    deck = Presentation()
    # PowerPoint uses one page size. Keep the original art at the top at its original scale.
    deck.slide_width, deck.slide_height = Pt(432), Pt(359)

    draw_method(deck, method, days)
    for cutoff, letter in zip(CUTS, ("F", "G")):
        draw_landmarks(deck, panels, cutoff, letter)
    original = [v for v in visits if v.patient in ("L10", "L2")]
    original_scale = draw_longitudinal(deck, original, frames, stats, bar)

    print("Adding paper-visibility layouts", flush=True)
    draw_method_paper(deck, method, days)
    for cutoff, letter in zip(CUTS, ("F", "G")):
        draw_landmarks_paper(deck, panels, cutoff, letter)
    draw_longitudinal_paper(deck, original, frames, stats, bar, original_scale)
    for patient in ("L6", "L4", "L1", "L3"):
        if patient in LONGITUDINAL_CASES:
            alternative = [v for v in visits if v.patient in ("L10", patient)]
            draw_longitudinal_paper(deck, alternative, frames, stats, bar, original_scale, patient)

    draw_figure_one_options(deck, method, days)
    draw_method_row(deck, row, days)
    return deck


def build(output, assets_dir=None, evaluation=EVALUATION, *, data_layouts=False):
    if not _cases:
        raise SystemExit(f"Missing scan list {PAPER_CASES}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with TemporaryDirectory(prefix="ringfit_paper_", dir=SCRATCH) as tmp:
        work = Path(tmp)
        assets = assets_dir if assets_dir is not None else work / "assets"
        print("Figure 1: method overview", flush=True)
        method = assets / "method"
        days = prepare_method(method)

        print("Figure 2: surface and trunk landmarks", flush=True)
        with evaluation.open("rb") as stream:
            panels = prepare_landmarks(pickle.load(stream), work, assets / "landmarks")

        print("Figure 3: longitudinal change from baseline", flush=True)
        longitudinal = assets / "longitudinal"
        visits = select_visits(NL_RUN, MAPPING, longitudinal)
        frames, stats = measure(visits)
        render_visits(visits, frames)
        bar = longitudinal / "colour_scale.png"
        Image.fromarray(np.repeat(COLOURS[None, :, :], 16, axis=0)).save(bar)
        row = output.parent / "figure1_one_row"
        export_method_row(method, row)

        staged = work / "figures.pptx"
        selection = json.dumps(_cases, sort_keys=True, separators=(",", ":")).encode()
        manuscript_cases = hashlib.sha256(selection).hexdigest() == SUBMISSION_CASES_SHA256
        if not data_layouts and manuscript_cases and evaluation.resolve() == EVALUATION.resolve():
            print("Applying the edited manuscript layouts", flush=True)
            write_submission_deck(staged, assets, row, visits)
        else:
            deck = original_deck(method, days, panels, visits, frames, stats, bar, row)
            deck.save(staged)

        Presentation(staged)
        output.parent.mkdir(exist_ok=True, parents=True)
        shutil.move(str(staged), str(output))
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination .pptx file")
    parser.add_argument("--data-layouts", action="store_true",
                        help="Use the original data-driven slide layouts instead of the edited submission layout")
    parser.add_argument("--one-row-only", type=Path, metavar="DIR",
                        help="Generate the five-step Figure 1 images in DIR and skip the other figures")
    parser.add_argument(
        "--assets-dir", type=Path, help="Also retain the generated image panels and measurements"
    )
    parser.add_argument(
        "--gt-eval", type=Path, default=EVALUATION.parent, help="Output folder of crown_gt_eval/evaluate.py"
    )
    # Accept earlier command lines. P2 is now always rendered from the registration.
    parser.add_argument("--rerender-p2", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one_row_only is not None:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        with TemporaryDirectory(prefix="ringfit_method_", dir=SCRATCH) as tmp:
            method = Path(tmp) / "method"
            prepare_method(method)
            export_method_row(method, args.one_row_only)
        print(f"Saved {args.one_row_only}", flush=True)
        return
    build(args.output, args.assets_dir, args.gt_eval / "gt_eval.pkl", data_layouts=args.data_layouts)


if __name__ == "__main__":
    main()
