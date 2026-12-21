"""Local registration review server and resumable standalone HTML exporter."""
import argparse
import base64
from collections import defaultdict
from contextlib import contextmanager
from datetime import date
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from threading import Lock

import numpy as np
import SimpleITK as sitk
from flask import Flask, Response, abort, request, send_file
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import trimesh
from vtkmodules.vtkIOGeometry import vtkOBJReader
from vtkmodules.vtkFiltersCore import vtkTriangleFilter
from vtkmodules.util.numpy_support import vtk_to_numpy
from werkzeug.utils import secure_filename
from follow_up import Surface, renal_landmark, renal_path, shape_metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # project folder that holds CODE, DATA and RESULTS
DATA = ROOT / "DATA"
STAGES = {"local": ("local", "template_local.obj"),
          "registered": ("final", "template_registered.obj")}
VOLUMES = ["centerlines/image_oriented.nii.gz", "stent_mask/stent_struts.nii.gz",
           "centerlines/centerlines.npz"]
RUNS_FILE = HERE / "runs.txt"
LOCK = Lock()
SCRATCH = Path(os.environ.get("RINGFIT_TMP", Path.home() / "tmp"))
DATED_SCAN = re.compile(r"(.+?)_(\d{4}-\d{2}-\d{2})(?:_|$)")
# Hand-marked crown apices: <GT_ROOT>/<scan>/Apexes selected by <observer>/*.mrk.json, in the coordinates of the ORIGINAL scan (ALL_scans).
GT_ROOT = DATA / "Ground_truths_EGJ"
GT_PREFIX = "Apexes selected by "


def gt_files(scan):
    """{observer: [markup files]} for one scan; empty if nobody annotated it. Only the observer folders are read."""
    folder = GT_ROOT / scan
    if not folder.is_dir():
        return {}
    found = {d.name[len(GT_PREFIX):]: sorted(d.glob("*.mrk.json")) for d in sorted(folder.iterdir())
             if d.is_dir() and d.name.startswith(GT_PREFIX)}
    return {who: files for who, files in found.items() if files}


def gt_orientation(scan):
    folder = DATA / "ALL_scans_oriented" / scan
    return folder / "orientation.json", folder / "scan.nii.gz"


def gt_points(scan):
    """[(observer, label, point)] in the physical space of the pipeline's upright scan."""
    files = gt_files(scan)
    if not files:
        return []
    rows = []
    for who, paths in files.items():
        for path in paths:
            for markup in json.loads(path.read_text())["markups"]:
                sign = np.array([1, 1, 1] if markup.get("coordinateSystem") == "LPS" else [-1, -1, 1])
                rows += [(who, point.get("label", ""), sign * np.array(point["position"], float))
                         for point in markup.get("controlPoints", []) if point.get("positionStatus", "defined") == "defined"]
    # Step 01 mirrors the voxel content of upside-down scans along z and keeps the header; the clicks need the same mirror.
    report, canonical = gt_orientation(scan)
    if json.loads(report.read_text())["z_flipped"]:
        # The mirror preserves the canonical grid and reverses its first and last z planes.
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(canonical))
        reader.ReadImageInformation()
        direction = np.array(reader.GetDirection()).reshape(3, 3)
        if not np.allclose(np.abs(direction), np.eye(3), atol=1e-4):
            raise ValueError("Cannot place the crown GT: the canonical scan is not axis aligned")
        first = reader.GetOrigin()[2]
        last = first + direction[2, 2] * (reader.GetSize()[2] - 1) * reader.GetSpacing()[2]
        for _, _, point in rows:
            point[2] = first + last - point[2]
    return rows


def gt_payload(scan, vertices, faces, local):
    """Crown points in viewer coordinates, each with the nearest point of THIS mesh (vertices plus 200k surface samples)."""
    rows = gt_points(scan)
    if not rows:
        return []
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    surface = np.vstack([vertices, trimesh.sample.sample_surface(mesh, 200000, seed=0)[0]])
    points = local(np.array([point for _, _, point in rows]))
    distance, index = cKDTree(surface).query(points)
    return [dict(observer=who, label=label, p=p.round(3).tolist(), q=surface[i].round(3).tolist(), d=round(float(d), 3))
            for (who, label, _), p, d, i in zip(rows, points, distance, index)]



def run_dirs():
    """The result folders the dashboard loads: exactly the ones listed in runs.txt (one per line; relative paths are relative to the project folder)."""
    if not RUNS_FILE.is_file():
        return []
    lines = [l.split("#")[0].strip() for l in RUNS_FILE.read_text().splitlines()]
    paths = [Path(l) if Path(l).is_absolute() else ROOT / l for l in lines if l]
    return [p for p in paths if p.is_dir()]


def non_study_scans():
    """Scans that are not study cases, listed in a local file next to the data; the dashboard shows study cases only."""
    path = DATA / "non_study_scans.csv"
    if not path.is_file():
        return set()
    return {line.split(",")[0] for line in path.read_text().splitlines()[1:] if line}


def catalog():
    entries, skip = {}, non_study_scans()
    for run in run_dirs():
        for stage, (folder, name) in STAGES.items():
            for mesh in sorted(run.glob(f"*/{folder}/*/{name}")):
                case = mesh.parents[2]
                if case.name not in skip and all((case / f).is_file() for f in VOLUMES):
                    entries[(run.name, case.name, mesh.parent.name, stage)] = mesh
    return entries


def patients(runs, entries):
    """Find repeated dated acquisitions, including visits awaiting a pipeline result."""
    ready = defaultdict(set)
    for run, scan, _, _ in entries:
        ready[run].add(scan)
    groups, skip = {}, non_study_scans()
    for run in runs:
        scans = ready[run.name].copy()
        scans.update(p.name for root in (run, run / "prepared") if root.is_dir()
                     for p in root.iterdir() if p.is_dir())
        dated = defaultdict(list)
        for scan in sorted(scans - skip):
            match = DATED_SCAN.match(scan)
            if not match:
                continue
            patient, day = match.groups()
            try:
                date.fromisoformat(day)
            except ValueError:
                continue
            dated[patient].append({"scan": scan, "date": day})
        groups[run.name] = {
            patient: visits for patient, visits in dated.items()
            if len(visits) > 1 and any(v["scan"] in ready[run.name] for v in visits)
        }
    return groups


def patient_report(entries, run, patient, visits, device="", stage="local"):
    by_scan = defaultdict(list)
    coverage = defaultdict(set)
    scans = {v["scan"] for v in visits}
    for r, scan, name, step in entries:
        if r == run and scan in scans:
            by_scan[scan].append((name, step))
            coverage[name].add(scan)
    devices = sorted(coverage, key=lambda name: (-len(coverage[name]), name))
    device = device if device in devices else devices[0]
    stage = stage if stage in STAGES else "local"
    selected = []
    for visit in visits:
        choices = by_scan[visit["scan"]]
        key = None
        if choices:
            name, step = min(choices, key=lambda x: (x[0] != device, x[1] != stage, x[0]))
            key = (run, visit["scan"], name, step)
        selected.append({**visit, "key": key})
    reference = next(i for i, v in enumerate(selected) if v["key"])
    version = hashlib.sha256(script_json(selected).encode()).hexdigest()[:16]
    return dict(run=run, patient=patient, visits=selected, devices=devices,
                device=device, stage=stage, reference=reference, version=version)


def binary(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def obj_mesh(path):
    reader = vtkOBJReader()
    reader.SetFileName(str(path))
    triangles = vtkTriangleFilter()
    triangles.SetInputConnection(reader.GetOutputPort())
    triangles.Update()
    poly = triangles.GetOutput()
    if not poly.GetNumberOfPolys():
        raise ValueError(f"No mesh triangles in {path}")
    return (vtk_to_numpy(poly.GetPoints().GetData()).astype(float),
            vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3))


def pack_mesh(vertices, faces):
    return {"v": binary(vertices, "<f4"), "f": binary(faces, "<u4")}


def centerline_path(mesh):
    case = mesh.parents[2]
    report_name = "local_report.json" if mesh.name == "template_local.obj" else "registration_report.json"
    report = mesh.with_name(report_name)
    if report.is_file():
        folder = Path(json.loads(report.read_text()).get("settings", {}).get("image_dir", "")).name
        if folder in {"centerlines", "centerlines_stent"}:
            return case / folder / "centerlines.npz"
    refined = case / "centerlines_stent/centerlines.npz"
    return refined if refined.is_file() else case / VOLUMES[2]


def mask_payload(labels, spacing, vertices):
    surfaces = {}
    for label, name in [(1, "mask"), (2, "uncertain")]:
        if (labels == label).any():
            v, f, _, _ = marching_cubes(np.pad(labels == label, 1), level=0.5)
            surfaces[name] = pack_mesh((v[:, ::-1] - 1) * spacing, f)
    confirmed = np.argwhere(labels == 1)[:, ::-1] * spacing
    distance = None
    if len(confirmed):
        distance = binary(cKDTree(confirmed).query(vertices)[0], "<f4")
    return dict(labels=binary(labels, "u1"), distance=distance, **surfaces)


def same_grid(a, b):
    return a.GetSize() == b.GetSize() and all(
        np.allclose(x, y, atol=1e-4, rtol=0)
        for x, y in [(a.GetOrigin(), b.GetOrigin()), (a.GetSpacing(), b.GetSpacing()),
                     (a.GetDirection(), b.GetDirection())])


def build(key, mesh):
    case = mesh.parents[2]
    ct, mask = [sitk.DICOMOrient(sitk.ReadImage(str(case / f)), "LPS") for f in VOLUMES[:2]]
    if not same_grid(ct, mask):
        raise ValueError("CT and extraction mask grids differ")
    spacing = np.array(ct.GetSpacing())
    direction = np.array(ct.GetDirection()).reshape(3, 3)
    origin = np.array(ct.GetOrigin())
    points, faces = obj_mesh(mesh)
    axis = centerline_path(mesh)
    with np.load(axis) as archive:
        lines = [archive[b] for b in ("trunk", "left", "right")]
    # Native slice links use the aortic bifurcation, even when the viewer uses a graft-refined axis.
    with np.load(case / VOLUMES[2]) as lumen:
        bifurcation = lumen.get("bif")
        if bifurcation is None or bifurcation.shape != (3,) or not np.isfinite(bifurcation).all():
            trunk = lumen["trunk"]
            bifurcation = trunk[0] if len(trunk) and np.isfinite(trunk[0]).all() else None
    voxel = (np.vstack([points, *lines]) - origin) @ direction / spacing
    raw = sitk.GetArrayViewFromImage(mask)
    lower, upper = voxel.min(0), voxel.max(0)
    where = np.nonzero(raw)
    if len(where[0]):
        lower = np.minimum(lower, [i.min() for i in where[::-1]])
        upper = np.maximum(upper, [i.max() for i in where[::-1]])
    start = np.maximum(0, np.floor(lower - 12 / spacing)).astype(int)
    end = np.minimum(ct.GetSize(), np.ceil(upper + 12 / spacing) + 1).astype(int)
    if np.any(end <= start):
        raise ValueError("Geometry outside CT field of view")
    slices = tuple(slice(a, b) for a, b in zip(start[::-1], end[::-1]))
    labels = raw[slices]
    hu = sitk.GetArrayViewFromImage(ct)[slices]
    anchor = origin + direction @ (start * spacing)

    def local(p):
        return (p - anchor) @ direction

    markers = []
    marker_file = case / "centerlines/marker.json"
    if marker_file.is_file():
        points_mm = json.loads(marker_file.read_text()).get("points_mm", {})
        for leg in ("left", "right"):
            for field, kind in (("metal_end", 7), ("ext_start", 5), ("ext_end", 6)):
                point = points_mm.get(leg, {}).get(field)
                if point is not None:
                    markers.append(dict(leg=leg, type=kind, point=(local(np.array(point))/spacing).tolist()))
    vertices = local(points)
    pipeline = mask_payload(labels, spacing, vertices)
    gt = gt_payload(key[1], vertices, faces, local)
    payload = dict(axis=str(axis.relative_to(case)), key=key, source=str(mesh.relative_to(case)), size=(end-start).tolist(),
                   offset=start.tolist(), full_size=list(ct.GetSize()), markers=markers,
                   spacing=spacing.tolist(), origin=anchor.tolist(), direction=direction.tolist(),
                   bifurcation=local(bifurcation).tolist() if bifurcation is not None else None,
                   center=local(points).mean(axis=0).tolist(), ct=binary(np.rint(hu).clip(-32768, 32767), "<i2"),
                   template=pack_mesh(vertices, faces),
                   lines=[local(line).tolist() for line in lines], gt=gt, **pipeline)
    return base64.b64encode(gzip.compress(json.dumps(payload, separators=(",", ":")).encode(),
                                          compresslevel=2, mtime=0)).decode()


def source_stamp(paths):
    return hashlib.sha256(repr([(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                                for p in paths]).encode()).hexdigest()[:16]


@contextmanager
def atomic_html(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=SCRATCH, prefix="stent-review-", delete=False) as tmp:
        try:
            yield tmp
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def cache_hit(path, marker):
    if not path.exists():
        return False
    with path.open() as f:
        return f.readline() == marker


def viewer_page():
    return (HERE/"viewer.html").read_text().replace("/*BUNDLE*/", (HERE/"viewer.bundle.js").read_text())


def scan_preview_cache(key, mesh, out):
    case = mesh.parents[2]
    sources = [mesh, centerline_path(mesh), *(case / f for f in VOLUMES), Path(__file__), HERE/"viewer.html", HERE/"viewer.bundle.js"]
    marker_file = case / "centerlines/marker.json"
    if marker_file.is_file():
        sources.append(marker_file)
    annotated = [f for files in gt_files(key[1]).values() for f in files]
    if annotated:
        sources += annotated + list(gt_orientation(key[1]))
    stamp = source_stamp(sources)
    return out.joinpath(*key[:3], f"{key[3]}.html"), f"<!-- review {stamp} -->\n"


def preview(key, mesh, out):
    path, marker = scan_preview_cache(key, mesh, out)
    with LOCK:
        if not cache_hit(path, marker):
            before, after = viewer_page().split("PACKED_CASE")
            with atomic_html(path) as tmp:
                tmp.write(marker + before)
                tmp.write(build(key, mesh))
                tmp.write(after)
    return path


def patient_metrics(report, entries):
    reference_key = report["visits"][report["reference"]]["key"]
    reference_mesh = entries[reference_key]
    vertices, faces = obj_mesh(reference_mesh)
    reference_side, reference_offset = renal_landmark(reference_mesh, vertices)
    result = []
    reference = None
    for visit in report["visits"]:
        key = visit["key"]
        if key is None:
            result.append(dict(status="Awaiting reviewable results"))
            continue
        if key == reference_key:
            result.append(dict(status="Reference", median_mm=0, p95_mm=0,
                               renal_side=reference_side, renal_mm=reference_offset,
                               renal_delta_mm=0 if reference_side else None))
            continue
        mesh = entries[key]
        try:
            points, triangles = obj_mesh(mesh)
            side, offset = renal_landmark(mesh, points)
            row = dict(renal_side=side, renal_mm=offset)
            if key[2:] != reference_key[2:]:
                row["status"] = "Different template or stage"
            else:
                if reference is None:
                    reference = Surface(vertices, faces)
                row.update(shape_metrics(reference, Surface(points, triangles)))
                row["status"] = "Compared"
                if reference_side and side == reference_side:
                    row["renal_delta_mm"] = offset - reference_offset
                elif reference_side and side:
                    row["status"] = "Shape compared · lowest renal side changed"
            result.append(row)
        except (ValueError, np.linalg.LinAlgError):
            result.append(dict(status="Mesh could not be measured"))
    return result


def script_json(value):
    return json.dumps(value, separators=(",", ":")).replace("<", "\\u003c")


def patient_html(report, *, offline=False, metrics=None):
    return ((HERE/"patient.html").read_text()
            .replace("/*PATIENT_SCRIPT*/", (HERE/"patient.js").read_text())
            .replace("MESH_COMPARISON_WORKER", script_json((HERE/"mesh-comparison.js").read_text()))
            .replace("PATIENT_REPORT_JSON", script_json({**report, "offline": offline, "metrics": metrics})))


def patient_preview(report, entries, out):
    sources = [HERE / n for n in ("patient.html", "patient.js", "follow_up.py", "mesh-comparison.js", "server.py")]
    scans = []
    for i, visit in enumerate(report["visits"]):
        key = visit["key"]
        if key is None:
            continue
        mesh = entries[key]
        preview_path, preview_marker = scan_preview_cache(key, mesh, out)
        scans.append((i, key, mesh, preview_path, preview_marker))
        landmark = renal_path(mesh)
        if landmark.is_file():
            sources.append(landmark)
    scan_markers = [scan[4] for scan in scans]
    stamp = hashlib.sha256((source_stamp(sources) + script_json([report, scan_markers])).encode()).hexdigest()[:16]
    marker = f"<!-- follow-up review {stamp} -->\n"
    path = out / report["run"] / "patients" / report["patient"] / f'{report["device"]}__{report["stage"]}.html'
    with LOCK:
        if cache_hit(path, marker):
            return path
        page = patient_html(report, offline=True, metrics=patient_metrics(report, entries))
        before, after = page.split("<!-- OFFLINE_DATA -->")
        with atomic_html(path) as tmp:
            tmp.write(marker + before)
            tmp.write('<script id="offline-viewer" type="application/json">')
            tmp.write(script_json(viewer_page()))
            tmp.write('</script>\n')
            for i, key, mesh, preview_path, preview_marker in scans:
                # Reuse a current viewer opened in the dashboard when available.
                # Otherwise write the scan data directly to the patient HTML.
                packed = None
                if cache_hit(preview_path, preview_marker):
                    with preview_path.open() as source:
                        for line in source:
                            if line.startswith('<script id="data" '):
                                packed = source.readline().strip()
                                break
                tmp.write(f'<script id="visit-data-{i}" type="application/octet-stream">')
                tmp.write(packed or build(key, mesh))
                tmp.write('</script>\n')
            tmp.write(after)
    return path


def download_patient(path, filename, view):
    """Insert the opening layout while streaming the cached report and its scan data."""
    try:
        opening = json.loads(view) if view and len(view) <= 8192 else None
    except ValueError:
        opening = None
    if not isinstance(opening, dict):
        return send_file(path, as_attachment=True, download_name=filename, max_age=0)

    def stream():
        with path.open("rb") as source:
            for line in source:
                if line.startswith(b'<script id="patient-report" '):
                    yield ('<script id="patient-opening" type="application/json">'
                           + script_json(opening) + '</script>\n').encode()
                    yield line
                    break
                yield line
            yield from iter(lambda: source.read(1024 * 1024), b"")

    return Response(stream(), mimetype="text/html",
                    headers={"Content-Disposition": f'attachment; filename="{secure_filename(filename)}"',
                             "Cache-Control": "no-store"})


def serve(out, port):
    app = Flask(__name__)

    @app.get("/")
    def index():
        return send_file(HERE/"dashboard.html")

    @app.get("/catalog")
    def listing():
        return [list(k) for k in catalog()]

    @app.get("/gt")
    def annotated():
        scans = {key[1] for key in catalog()}
        return {scan: list(files) for scan in sorted(scans) if (files := gt_files(scan))}

    @app.get("/patients")
    def patient_list():
        return patients(run_dirs(), catalog())

    @app.get("/patient")
    def show_patient():
        run, patient = (request.args.get(n, "") for n in ("run", "patient"))
        entries = catalog()
        visits = patients(run_dirs(), entries).get(run, {}).get(patient)
        if not visits:
            abort(404)
        report = patient_report(entries, run, patient, visits,
                                request.args.get("device", ""), request.args.get("stage", "local"))
        if "metrics" in request.args and request.args.get("version") != report["version"]:
            abort(409)
        try:
            if "download" in request.args:
                path = patient_preview(report, entries, out)
                return download_patient(path, f"{run}__{patient}__{path.name}", request.args.get("opening"))
            if "metrics" in request.args:
                return patient_metrics(report, entries)
            return Response(patient_html(report), mimetype="text/html")
        except Exception as exc:
            app.logger.exception("Patient report failed")
            return Response(f"Patient report failed: {exc}", 500, mimetype="text/plain")

    @app.get("/case")
    def show():
        key = tuple(request.args.get(n, "") for n in ("run", "scan", "device", "stage"))
        mesh = catalog().get(key)
        if mesh is None:
            abort(404)
        try:
            path = preview(key, mesh, out)
        except Exception as exc:
            app.logger.exception("Preview failed")
            return Response(f"Preview failed: {exc}", 500, mimetype="text/plain")
        return send_file(path, as_attachment="download" in request.args,
                         download_name="__".join(key[:3]) + "__" + path.name, max_age=0)

    app.run(host="127.0.0.1", port=port, threaded=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["serve", "export"])
    parser.add_argument("--port", type=int, default=9005)
    parser.add_argument("--out", type=Path, default=HERE/"previews")
    parser.add_argument("--run", help="exact run directory name")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--scan", help="export a single scan by exact directory name")
    target.add_argument("--patient", help="export a follow-up report by exact patient ID")
    parser.add_argument("--stage", choices=["best", *STAGES], default="best")
    args = parser.parse_args()
    if args.action == "serve":
        serve(args.out.resolve(), args.port)
        return
    entries = catalog()
    count = errors = 0
    grouped = set()
    if not args.scan:
        for run, series in patients(run_dirs(), entries).items():
            if args.run and args.run != run:
                continue
            for patient, visits in series.items():
                if args.patient and args.patient != patient:
                    continue
                grouped.update((run, v["scan"]) for v in visits)
                count += 1
                try:
                    report = patient_report(entries, run, patient, visits, stage=args.stage)
                    print(patient_preview(report, entries, args.out), flush=True)
                except Exception as exc:
                    errors += 1
                    print(f"{run}/{patient}: {exc}", file=sys.stderr)
    for key, mesh in entries.items():
        run, scan, device, stage = key
        if args.patient or (run, scan) in grouped or (args.run and args.run != run) or (args.scan and args.scan != scan):
            continue
        chosen = args.stage
        if chosen == "best":
            chosen = "local" if (run, scan, device, "local") in entries else "registered"
        if stage == chosen:
            count += 1
            try:
                print(preview(key, mesh, args.out), flush=True)
            except Exception as exc:
                errors += 1
                print(f"{key}: {exc}", file=sys.stderr)
    if not count:
        sys.exit("No matching complete inputs")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
