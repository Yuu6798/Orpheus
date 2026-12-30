"""Apply sparse, world-space vertex corrections after skinning, including their surface derivatives."""

import math
from dataclasses import dataclass

import numpy as np

from .contract import load_npz


def _indices(name, x, n):
    a = np.asarray(x)
    if a.dtype.kind not in "iu" or (a.size and (a.min() < 0 or a.max() >= n)):
        raise ValueError(f"invalid {name} indices")
    return a


def bracket(poses, at, shot=None):
    """Extrapolate at most half a frame, never sample across a cut."""
    first, last = shot or (0, len(poses) - 1)
    if not (0 <= first <= last < len(poses)) or not math.isfinite(at):
        raise ValueError("expected a finite frame and an in-range shot")
    i = min(max(math.floor(at), first), last)
    j, k = (i + 1, max(at - i, -0.5)) if i < last else (max(i - 1, first), max(i - at, -0.5))
    return i, j, k


def samples(poses, at, shot=None):
    i, j, k = bracket(poses, at, shot)
    a = poses[i].astype(np.float32)
    return a if k == 0 else a + (poses[j].astype(np.float32) - a) * np.float32(k)


class Offsets:
    def __init__(self, table, vertices, frames):
        if set(table) != {"ids", "offsets"}:
            raise ValueError("expected only cloth ids and offsets")
        ids = _indices("cloth vertex", table["ids"], vertices)
        if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError("expected distinct cloth vertex indices")
        offsets = np.asarray(table["offsets"])
        if (
            not frames
            or offsets.shape != (frames, len(ids), 3)
            or offsets.dtype.kind != "f"
            or not np.isfinite(offsets).all()
            or np.max(np.abs(offsets)) > np.finfo(np.float32).max / 4
        ):
            raise ValueError("expected finite cloth offsets [frames, ids, 3]")
        self.offsets = offsets
        self.ids = ids.astype(np.intp, copy=False)
        self.slot = np.full(vertices, len(ids), np.intp)
        self.slot[self.ids] = np.arange(len(ids))

    def faces(self, faces):
        tri = _indices("cloth face", faces, len(self.slot))
        if tri.ndim != 2 or tri.shape[1] != 3:
            raise ValueError("expected mesh triangles")
        touched = (self.slot[tri] < len(self.ids)).any(axis=1)
        if not np.isin(self.ids, tri[touched]).all():
            raise ValueError("a cloth vertex has no incident triangle")
        return tri, touched

    def move(self, positions, which, frame):
        """Adjust a subset in selection order, e.g. foot contacts."""
        slot = self.slot[which]
        active = slot < len(self.ids)
        positions[active, :3] += samples(self.offsets, frame)[slot[active]]


def _area(position, faces):
    # Keep the triangle order of a full area-weighted sum, including every
    # incident triangle at the edge of the corrected patch.
    a, b, c = np.moveaxis(position[faces].astype(float), 1, 0)
    normal = np.cross(b - a, c - a)
    total = np.zeros((len(position), 3))
    for column in faces.T:
        np.add.at(total, column, normal)
    return total


def _transport(x, a, b):
    """Rotate authored normals with the change in the posed surface."""
    lengths = np.linalg.norm
    n0 = lengths(a, axis=1)
    n1 = lengths(b, axis=1)
    ok = (n0 > 1e-18) & (n1 > 1e-18) & np.any(a != b, axis=1)
    keep = x.copy()
    if not ok.any():
        return keep
    u = a[ok] / n0[ok, None]
    v = b[ok] / n1[ok, None]
    source = x[ok].astype(float)
    dot = np.einsum("ni,ni->n", u, v)
    axis = np.cross(u, v)
    sin = lengths(axis, axis=1)
    # For a half turn the axis is ambiguous. Pick a stable perpendicular.
    half = (sin < 1e-12) & (dot < 0)
    if half.any():
        basis = np.eye(3)[np.argmin(np.abs(u[half]), axis=1)]
        axis[half] = np.cross(u[half], basis)
    axis /= np.maximum(1e-30, lengths(axis, axis=1, keepdims=True))
    around = axis * np.einsum("ni,ni->n", axis, source)[:, None]
    moved = around + (source - around) * dot[:, None] + np.cross(axis, source) * sin[:, None]
    keep[ok] = moved / np.maximum(lengths(moved, axis=1, keepdims=True), 1e-30)
    return keep


class MeshOffsets(Offsets):
    def __init__(self, table, vertices, faces, frames):
        super().__init__(table, vertices, frames)
        faces, touched = self.faces(faces)
        affected = np.zeros(vertices, bool)
        affected[faces[touched]] = True
        near = affected[faces].any(axis=1)
        self.index, ids = np.unique(faces[near], return_inverse=True)
        self.faces_near = ids.reshape(-1, 3)
        self.direct = self.faces_near[touched[near]]

    def place(self, position, at, shot=None, normals=None):
        """Apply world-space displacements to a freshly skinned pose at the requested time."""
        delta = samples(self.offsets, at, shot)
        if normals is None:
            position[self.ids] += delta
            return
        before = position[self.index]
        position[self.ids] += delta
        after = position[self.index]
        if np.array_equal(before, after):
            return
        moved = np.any(before != after, axis=1)
        active = np.zeros(len(moved), bool)
        active[self.direct[moved[self.direct].any(1)]] = True
        idx = self.index[active]
        area0 = _area(before, self.faces_near)[active]
        area1 = _area(after, self.faces_near)[active]
        normals[idx] = _transport(normals[idx], area0, area1)


@dataclass(frozen=True)
class Cloth:
    affected: np.ndarray
    corners: np.ndarray
    barycentric: np.ndarray
    gradient: np.ndarray
    offsets: np.ndarray

    @classmethod
    def bind(cls, design, static, frames):
        if "cloth" not in design.data:
            return None
        data = load_npz(design.files[design.data["cloth"]])
        with np.load(design.files[design.data["take"] + "/model.npz"], allow_pickle=False) as model:
            return cls.from_arrays(model, static, data, frames)

    @classmethod
    def from_arrays(cls, model, static, data, frames):
        vertices, faces = model["vertices"], model["faces"]
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or vertices.dtype.kind not in "fi"
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("invalid cloth receiver topology")
        patch = Offsets(data, len(vertices), frames)
        faces, _ = patch.faces(faces)
        if not {"face", "barycentric"} <= static.keys():
            raise ValueError("cloth requires face and barycentric coordinates")
        face, bary = static["face"], static["barycentric"]
        if (
            face.shape != (len(static["mu"]),)
            or not len(face)
            or face.dtype.kind not in "iu"
            or face.min() < 0
            or face.max() >= len(faces)
            or bary.shape != (len(face), 3)
            or bary.dtype.kind not in "fi"
            or not np.isfinite(bary).all()
            or not np.allclose(bary.sum(1), 1)
            or np.any(bary < -1e-7)
        ):
            raise ValueError("invalid splat attachment for cloth")
        # Missing corners contribute exactly zero, including at mixed seams.
        selected = patch.slot[faces[face]]
        affected = np.flatnonzero((selected != len(patch.ids)).any(axis=1))
        triangles = vertices[faces[face[affected]]]
        weights = bary[affected]
        position = np.einsum("ij,ijk->ik", weights, triangles)
        core = static["feather"][affected] == 0
        if not core.any():
            raise ValueError("cloth requires a surface sample beyond feather samples")
        if not np.allclose(position[core], static["mu"][affected[core]], atol=1e-7, rtol=0):
            raise ValueError("cloth and splats must refer to the same mesh")
        edges = triangles[:, 1:] - triangles[:, :1]
        tangent = static["tangent"][affected]
        axes = np.stack([tangent, np.cross(static["normals"][affected], tangent)], axis=1)
        gradient = axes @ np.linalg.pinv(edges, rcond=1e-7)
        if not np.isfinite(gradient).all():
            raise ValueError("nonfinite cloth gradient")
        return cls(affected, selected[affected], weights, gradient, patch.offsets)

    def apply(self, t, mu, du=None, dv=None):
        if not 1 <= t <= len(self.offsets):
            raise ValueError("missing cloth frame")
        values = np.vstack((self.offsets[t - 1], np.zeros((1, 3))))[self.corners]
        mu[self.affected] += np.einsum("ij,ijk->ik", self.barycentric, values)
        if du is not None and dv is not None:
            delta = self.gradient @ (values[:, 1:] - values[:, :1])
            du[self.affected] += delta[:, 0]
            dv[self.affected] += delta[:, 1]
