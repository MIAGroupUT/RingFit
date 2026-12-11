"""Exploratory measurements of fitted graft models across visits."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


class Surface:
    def __init__(self, vertices, faces):
        self.vertices = vertices
        self.faces = faces
        self.tree = cKDTree(vertices)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        weights = np.bincount(faces.ravel(), weights=np.repeat(area / 3, 3), minlength=len(vertices))
        if not np.isfinite(weights.sum()) or weights.sum() <= 0:
            raise ValueError("Mesh has no usable surface area")
        # Systematic area-weighted sampling, with one third of each triangle's area at each vertex.
        cumulative = np.cumsum(weights)
        positions = (np.arange(4096) + 0.5) * (cumulative[-1] / 4096)
        self.sample_indices = np.searchsorted(cumulative, positions)
        self.samples = vertices[self.sample_indices]
        self.sample_tree = cKDTree(self.samples)


def rigid_fit(moving, fixed):
    """Map row vectors from moving to fixed with a proper rotation and translation."""
    m, f = moving.mean(axis=0), fixed.mean(axis=0)
    u, _, vt = np.linalg.svd((moving - m).T @ (fixed - f))
    u[:, -1] *= np.linalg.det(u @ vt)
    rotation = u @ vt
    return rotation, f - m @ rotation


def align_surfaces(reference, visit):
    """Return the proper rotation and shift mapping visit LPS row vectors to baseline."""
    rotation = np.eye(3)
    shift = reference.samples.mean(axis=0) - visit.samples.mean(axis=0)

    def correspondences(rotation, shift):
        forward, a = reference.sample_tree.query(visit.samples @ rotation + shift)
        backward, b = visit.sample_tree.query((reference.samples - shift) @ rotation.T)
        error = float((np.mean(forward**2) + np.mean(backward**2)) / 2)
        return error, a, b

    if len(reference.vertices) == len(visit.vertices) and np.array_equal(reference.faces, visit.faces):
        # The pipeline retains template vertex order. Also try that pose when topology agrees,
        # but use it only if the surfaces overlap better (limb assignments can differ).
        candidate = rigid_fit(visit.vertices[reference.sample_indices], reference.samples)
        if correspondences(*candidate)[0] < correspondences(rotation, shift)[0]:
            rotation, shift = candidate

    previous = np.inf
    for _ in range(30):
        error, a, b = correspondences(rotation, shift)
        if abs(previous - error) < 1e-4:
            break
        previous = error
        rotation, shift = rigid_fit(
            np.vstack([visit.samples, visit.samples[b]]),
            np.vstack([reference.samples[a], reference.samples]),
        )
    return rotation, shift


def shape_metrics(reference, visit):
    """Symmetric nearest-vertex distances after rigid, whole-graft ICP in upright LPS."""
    rotation, shift = align_surfaces(reference, visit)
    forward = reference.tree.query(visit.samples @ rotation + shift)[0]
    backward = visit.tree.query((reference.samples - shift) @ rotation.T)[0]
    median, p95 = np.percentile(np.r_[forward, backward], [50, 95])
    return {"median_mm": float(median), "p95_mm": float(p95)}


def renal_path(mesh):
    return mesh.parents[2] / "centerlines/renals.json"


def renal_landmark(mesh: Path, vertices):
    """Return the lowest renal side and signed superior/inferior offset to the model top."""
    try:
        landmarks = json.loads(renal_path(mesh).read_text())
        point = np.asarray(landmarks["lowest_renal_origin"], dtype=float)
    except (OSError, KeyError, ValueError, TypeError):
        return None, None
    if landmarks.get("found") and not landmarks.get("tree_flip_z") and point.shape == (3,) and np.isfinite(point).all():
        origins = landmarks.get("landmarks", {})
        sides = [side for side in ("left", "right")
                 if np.array_equal(origins.get("renal_origin_" + side), point)]
        return (sides[0] if len(sides) == 1 else None), float(vertices[:, 2].max() - point[2])
    return None, None
