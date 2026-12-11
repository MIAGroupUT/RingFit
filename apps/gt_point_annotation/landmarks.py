"""Centerlines and metal markers of a prepared annotation case (VTP files)."""
from xml.etree import ElementTree

import numpy as np

BRANCHES = ("trunk", "left", "right")


def vtk_array(xml, element, dtype=float):
    node = xml.find(element)
    if node is None or node.get("format") != "ascii":
        raise ValueError("Expected ASCII VTP array")
    return np.fromstring(node.text or "", sep=" ", dtype=dtype)


def read_landmarks(directory, info):
    root = ElementTree.parse(directory / "centerlines.vtp")
    points = vtk_array(root, ".//Points/DataArray").reshape(-1, 3)
    ids = vtk_array(root, ".//Lines/DataArray[@Name='connectivity']", int)
    ends = vtk_array(root, ".//Lines/DataArray[@Name='offsets']", int)
    branches = vtk_array(root, ".//PointData/DataArray[@Name='branch_id']", int)
    lines = {}
    for indices in np.split(ids, ends[:-1]):
        branch = BRANCHES[int(branches[indices[0]])]
        lines[branch] = points[indices]
    markers = []
    if (directory / "markers.vtp").exists():
        root = ElementTree.parse(directory / "markers.vtp")
        points = vtk_array(root, ".//Points/DataArray").reshape(-1, 3)
        types = vtk_array(root, ".//PointData/DataArray[@Name='marker_type']", int)
        marker_info = (info.get("marker_json") or {}).get("points_mm", {})
        for typ, point in zip(types, points):
            key = {5: "ext_start", 6: "ext_end", 7: "metal_end"}[typ]
            known = [(np.linalg.norm(point - marks[key]), leg) for leg, marks in marker_info.items() if key in marks]
            if known and min(known)[0] < 0.1:
                leg = min(known)[1]
            else:
                leg = min(("left", "right"), key=lambda b: np.min(np.linalg.norm(lines[b] - point, axis=1)))
            markers.append({"type": int(typ), "point": point, "leg": leg})
    return lines, markers
