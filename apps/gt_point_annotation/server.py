"""Local CT landmark editor with 3D Slicer Markups output."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from threading import Lock

HERE = Path(__file__).resolve().parent
APPS = HERE.parent
PROJECT = APPS.parents[1]  # project folder that holds CODE, DATA and RESULTS
SCRATCH = Path(os.environ.get("RINGFIT_TMP", Path.home() / "tmp"))
for name in ("TMPDIR", "TMP", "TEMP"):
    os.environ[name] = str(SCRATCH)
sys.path.insert(0, str(HERE))

from landmarks import read_landmarks
import numpy as np
import SimpleITK as sitk
from flask import Flask, Response, abort, request
from werkzeug.exceptions import HTTPException
from werkzeug.serving import make_server

SCHEMA = ("https://raw.githubusercontent.com/slicer/slicer/master/"
          "Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.4.json#")
GROUP = re.compile(r"crown|apices|(?:(?:left|right)_)?ring_(?:0[1-9]|[12][0-9]|30)")
DEFAULT_GT = PROJECT / "DATA" / "Ground_truths_EGJ"


def group_label(group):
    if group == "crown":
        return "Crown"
    if group == "apices":
        return "Apices"
    return group.title().replace("_", " ")


def markup_document(group, points):
    name = group_label(group)
    return {"@schema": SCHEMA, "markups": [{
        "type": "Fiducial", "coordinateSystem": "LPS", "coordinateUnits": "mm",
        "locked": False, "fixedNumberOfControlPoints": False, "labelFormat": "%N-%d",
        "lastUsedControlPointNumber": len(points), "measurements": [],
        "controlPoints": [
            {"id": point_id, "label": f"{name}-{i}", "description": "",
             "associatedNodeID": "", "position": position,
             "orientation": [1, 0, 0, 0, 1, 0, 0, 0, 1], "selected": True,
             "locked": False, "visibility": True, "positionStatus": "defined"}
            for i, (point_id, position) in enumerate(points, 1)
        ]
    }]}


def atomic_json(path, value):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=SCRATCH,
                                     prefix="gt-points-", delete=False) as stage:
        staged = Path(stage.name)
        try:
            json.dump(value, stage, indent=2, allow_nan=False)
            stage.write("\n")
            stage.flush()
            os.fsync(stage.fileno())
            stage.close()
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def signature(paths):
    stat = [path.stat() for path in paths]
    return hashlib.sha256(repr([(s.st_ino, s.st_size, s.st_mtime_ns) for s in stat]).encode()).hexdigest()[:24]


class Volume:
    def __init__(self, name, files, revision, renals):
        scan_path, report, line_path, info_path = files[:4]
        image = sitk.ReadImage(str(scan_path))
        direction = np.array(image.GetDirection()).reshape(3, 3)
        if not np.allclose(direction, np.eye(3), atol=1e-5):
            raise ValueError("Expected an axis-aligned LPS scan")
        self.origin = np.array(image.GetOrigin())
        self.spacing = np.array(image.GetSpacing())
        full_size = np.array(image.GetSize())
        self.z_flip = json.loads(report.read_text())["z_flipped"]
        info = json.loads(info_path.read_text())
        lines, markers = read_landmarks(line_path.parent, info)
        physical = np.concatenate([*lines.values(), *[[m["point"]] for m in markers]])
        indices = (physical - self.origin) / self.spacing
        margin = np.ceil(45 / self.spacing).astype(int)
        low = np.maximum(0, np.floor(indices.min(axis=0)).astype(int) - margin)
        high = np.minimum(full_size, np.ceil(indices.max(axis=0)).astype(int) + margin + 1)
        self.offset = low
        self.size = high - low
        self.full_size = full_size
        self.revision = revision
        roi = tuple(slice(a, b) for a, b in zip(low[::-1], high[::-1]))
        ct = sitk.GetArrayViewFromImage(image)[roi]
        if ct.dtype != np.dtype("<i2"):
            ct = np.clip(ct, -32768, 32767).astype("<i2")
        self.packed = gzip.compress(ct.tobytes(), compresslevel=2, mtime=0)

        def to_crop(points):
            return ((points - self.origin) / self.spacing - low).tolist()

        trunk = lines["trunk"]
        proximal = trunk[round(0.75 * (len(trunk) - 1))]
        if renals.is_file():
            renal = json.loads(renals.read_text())
            if renal.get("found"):
                nearest = np.argmin(np.linalg.norm(trunk - renal["lowest_renal_origin"], axis=1))
                proximal = trunk[nearest]
        self.meta = dict(id=name, source_revision=revision, size=self.size.tolist(),
                         full_size=full_size.tolist(), offset=low.tolist(), spacing=self.spacing.tolist(),
                         flipped=self.z_flip, proximal=to_crop(proximal),
                         lines={key: to_crop(points) for key, points in lines.items()},
                         markers=[dict(m, point=to_crop(m["point"])) for m in markers])

    def mirror(self, indices):
        indices = np.array(indices, dtype=float)
        if self.z_flip:
            indices[2] = self.full_size[2] - 1 - indices[2]
        return indices

    def from_lps(self, point):
        return (self.mirror((point - self.origin) / self.spacing) - self.offset).tolist()

    def to_lps(self, point):
        return (self.origin + self.spacing * self.mirror(point + self.offset)).tolist()


class Annotations:
    """Per-observer storage using the registration dashboard's existing discovery rule."""

    def __init__(self, root, case, observer):
        self.root = root
        self.case = case
        self.observer = observer

    @property
    def directory(self):
        case = self.root / self.case
        folder = case / f"Apexes selected by {self.observer}"
        if case.is_symlink() or folder.is_symlink():
            abort(409, "Annotation directories must be local directories")
        return folder

    def files(self):
        files = sorted(p for p in self.directory.glob("*.mrk.json")
                       if GROUP.fullmatch(p.name.removesuffix(".mrk.json")))
        if any(p.is_symlink() for p in files):
            abort(409, "Annotation files must be local files")
        return files

    def revision(self):
        return signature(self.files())

    def status(self, files):
        if not files:
            return "todo"
        marker = self.directory / ".review.json"
        done = marker.is_file() and json.loads(marker.read_text()).get("revision") == signature(files)
        return "done" if done else "in progress"

    def groups(self, volume):
        result = {}
        for path in self.files():
            group = path.name.removesuffix(".mrk.json")
            [markup] = json.loads(path.read_text())["markups"]
            if markup["coordinateSystem"] != "LPS":
                raise ValueError(f"Expected LPS positions in {path.name}")
            result[group] = [
                {"id": pt["id"], "xyz": volume.from_lps(pt["position"])}
                for pt in markup["controlPoints"] if pt.get("positionStatus", "defined") == "defined"
            ]
        return result

    def save(self, group, points, volume):
        if not isinstance(points, list) or len(points) > 128:
            abort(400, "Expected up to 128 points in a group")
        checked, seen = [], set()
        for point in points:
            if not isinstance(point, dict):
                abort(400, "Invalid point")
            point_id, xyz = point.get("id"), point.get("xyz")
            if not isinstance(point_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", point_id) or point_id in seen:
                abort(400, "Invalid or duplicate point ID")
            if (not isinstance(xyz, list) or len(xyz) != 3 or
                    any(type(x) not in (int, float) or not -0.5 <= x < int(n) - 0.5
                        for x, n in zip(xyz, volume.size))):
                abort(400, "Point lies outside the CT crop")
            seen.add(point_id)
            checked.append((point_id, volume.to_lps(xyz)))
        path = self.directory / f"{group}.mrk.json"
        if path.is_symlink():
            abort(409, "Annotation file must be a local file")
        if not checked:
            path.unlink(missing_ok=True)
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        document = markup_document(group, checked)
        atomic_json(path, document)
        if json.loads(path.read_text()) != document:
            raise OSError("Could not verify saved points")


def create_app(project=PROJECT, gt_root=DEFAULT_GT, observer="Point Annotator"):
    app = Flask(__name__, static_folder=str(HERE / "static"))
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024
    lock = Lock()
    cached = None
    project, gt_root = Path(project), Path(gt_root)
    scans = project / "DATA" / "ALL_scans_oriented"
    prepared = project / "DATA" / "gt_annotation_testing"
    mapping = scans / "device_mapping.json"

    def sources(case):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", case) or case in (".", ".."):
            abort(404, "Unknown case")
        scan = scans / case
        data = prepared / case
        required = [scan / "scan.nii.gz", scan / "orientation.json",
                    data / "centerlines.vtp", data / "case_info.json"]
        if not required[0].is_file():
            abort(404, "Unknown case")
        if not all(path.is_file() for path in required):
            abort(409, "The case is missing its orientation report or prepared centerlines")
        markers = data / "markers.vtp"
        return required + ([markers] if markers.is_file() else [])

    def get_volume(case):
        nonlocal cached
        files = sources(case)
        renals = (project / "RESULTS" / "stents_automatic_ALL_baseline_oriented_m000" /
                  case / "centerlines" / "renals.json")
        revision = signature(files + ([renals] if renals.is_file() else []))
        if cached is None or cached.meta["id"] != case or cached.revision != revision:
            cached = Volume(case, files, revision, renals)
        return cached

    def get_annotations(case):
        return Annotations(gt_root, case, observer)

    @contextmanager
    def gt_lock(write=False):
        with lock:
            if write:
                gt_root.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(gt_root, os.O_DIRECTORY | os.O_RDONLY)
            except FileNotFoundError:
                if write:
                    raise
                yield
                return
            try:
                fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
                yield
            finally:
                os.close(fd)

    @app.errorhandler(HTTPException)
    def http_error(error):
        return {"error": error.description}, error.code

    @app.errorhandler(OSError)
    @app.errorhandler(ValueError)
    def data_error(error):
        app.logger.exception("Point annotation data error")
        return {"error": str(error)}, 500

    @app.after_request
    def no_cache(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/cases")
    def catalog():
        devices = json.loads(mapping.read_text()).get("images", {}) if mapping.is_file() else {}
        queue = prepared / "cases.tsv"
        with gt_lock():
            known = {}
            if queue.is_file():
                with queue.open(newline="") as handle:
                    known = {row["case"]: row["template"] for row in csv.DictReader(handle, delimiter="\t")}
            result = []
            for scan in sorted(scans.glob("*/scan.nii.gz")):
                case = scan.parent.name
                annotations = get_annotations(case)
                files = annotations.files()
                result.append(dict(id=case, group_count=len(files), status=annotations.status(files),
                                   template=known.get(case) or devices.get(case, {}).get("template") or ""))
        return {"observer": observer, "cases": result}

    @app.get("/api/case/<case>")
    def metadata(case):
        with lock:
            volume = get_volume(case)
        with gt_lock():
            annotations = get_annotations(case)
            return dict(volume.meta, groups=annotations.groups(volume), revision=annotations.revision())

    @app.get("/api/case/<case>/volume")
    def volume_bytes(case):
        with lock:
            volume = get_volume(case)
            if request.args.get("revision") != volume.revision:
                abort(409, "Scan files changed. Reopen the case.")
            return Response(volume.packed, mimetype="application/octet-stream", headers={"Content-Encoding": "gzip"})

    def checked_state(case):
        body = request.get_json()
        if not isinstance(body, dict):
            abort(400, "Expected a JSON object")
        volume = get_volume(case)
        annotations = get_annotations(case)
        if body.get("source_revision") != volume.revision or body.get("revision") != annotations.revision():
            abort(409, "The scan or saved points changed. Reopen the case before saving.")
        return body, volume, annotations

    # Lock the shared GT directory for each write so a second server cannot
    # interleave the revision check with another write.
    def change(case, group=None):
        with gt_lock(write=True):
            body, volume, annotations = checked_state(case)
            if group is None:
                if not annotations.files():
                    abort(400, "Save at least one point group before marking done")
                atomic_json(annotations.directory / ".review.json", {"revision": annotations.revision()})
            else:
                annotations.save(group, body.get("points"), volume)
            files = annotations.files()
            return dict(revision=signature(files), status=annotations.status(files), group_count=len(files))

    @app.put("/api/case/<case>/group/<group>")
    def save_group(case, group):
        if not GROUP.fullmatch(group):
            abort(400, "Unknown landmark group")
        return change(case, group)

    @app.post("/api/case/<case>/done")
    def finish(case):
        return change(case)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--gt-root", type=Path, default=DEFAULT_GT)
    parser.add_argument("--observer", default="", help="Name appended to this app's observer folder")
    args = parser.parse_args()
    if args.observer and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,39}", args.observer):
        parser.error("Observer names use 1–40 letters, digits, spaces, hyphens, or underscores")
    observer = f"Point Annotator ({args.observer.strip()})" if args.observer else "Point Annotator"
    app = create_app(gt_root=args.gt_root, observer=observer)
    server = make_server("127.0.0.1", args.port, app, threaded=True)
    print(f"Point Annotator · http://127.0.0.1:{args.port} · {observer}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
