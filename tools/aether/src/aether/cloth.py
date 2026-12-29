"""Sparse post-skin motion. Positions are in world metres, indices in the source mesh."""

import math

import numpy as np


def _indices(name, x, n):
    a = np.asarray(x)
    if a.dtype.kind not in "iu" or (a.size and (a.min() < 0 or a.max() >= n)):
        raise ValueError(f"invalid {name} indices")
    return a


def samples(poses, at, shot=None):
    """Extrapolate at most half a frame, never sample across a cut."""
    first, last = shot or (0, len(poses) - 1)
    if not (0 <= first <= last < len(poses)) or not math.isfinite(at):
        raise ValueError("expected a finite frame and an in-range shot")
    i = min(max(math.floor(at), first), last)
    j, k = (i + 1, max(at - i, -0.5)) if i < last else (max(i - 1, first), max(i - at, -0.5))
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
        """Apply once at mid-exposure and once at each shutter endpoint."""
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


class ContactField(Offsets):
    """Transfer post-skin offsets and their material derivatives to Gaussians."""

    def __init__(self, model, static, field, *, frames):
        if not {"face", "barycentric"} <= static.keys():
            raise ValueError("cloth requires face and barycentric coordinates")
        vertices = np.asarray(model["vertices"])
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype.kind != "f":
            raise ValueError("expected 3D mesh vertices")
        super().__init__(field, len(vertices), frames)
        faces, touched = self.faces(model["faces"])
        by_face = _indices("splat face", static["face"], len(faces))
        count = len(static["mu"])
        if by_face.shape != (count,) or static["barycentric"].shape != (count, 3):
            raise ValueError("expected one face and three weights per surface sample")
        active = np.flatnonzero(touched[by_face])
        triangles = faces[by_face[active]]
        self.local = self.slot[triangles]
        self.indices = active
        self.weights = np.asarray(static["barycentric"][active])
        if np.any(static["feather"][active]):
            raise ValueError("cloth requires surface-bound samples. Bake affected parts with feather_steps=0")
        xyz = vertices[triangles]
        if self.weights.dtype.kind != "f" or np.any(self.weights < -1e-9) or not np.isfinite(self.weights).all():
            raise ValueError("expected nonnegative barycentric coordinates")
        reconstructed = (self.weights[:, :, None] * xyz).sum(1)
        if (
            not np.isfinite(xyz).all()
            or not np.allclose(self.weights.sum(1), 1.0, atol=1e-9, rtol=0.0)
            or not np.allclose(reconstructed, static["mu"][active], atol=1e-9, rtol=0.0)
        ):
            raise ValueError("static samples and cloth mesh do not match")
        # Express a tangent step in the triangle's bind-space edge basis.
        tangent = static["tangent"][active]
        ref = np.stack([tangent, np.cross(static["normals"][active], tangent)], axis=1)
        self.gradient = ref @ np.linalg.pinv(xyz[:, 1:] - xyz[:, :1], rcond=1e-7)
        self.sig_u = static["du"][active, None]
        self.sig_v = static["dv"][active, None]
        self.thickness = static["eps_n"]
        if not np.isfinite(self.gradient).all():
            raise ValueError("nonfinite cloth gradient")
        # The static field is also hashed by FrameInputs. Include mesh binding
        # data not already covered there, even for a separate pre-baked take.
        self.binding = dict(ids=self.ids, rows=self.indices, map=self.local, gradient=self.gradient)

    def _row(self, frame):
        if type(frame) is not int or not 0 <= frame < len(self.offsets):
            raise ValueError("missing cloth frame")
        row = self.offsets[frame]
        # Unlisted vertices contribute zero on shared faces.
        return np.vstack((row, np.zeros((1, 3))))[self.local]

    def positions(self, mu, frame):
        delta = (self.weights[:, :, None] * self._row(frame)).sum(1)
        mu[self.indices] += delta
        if not np.isfinite(mu[self.indices]).all():
            raise ValueError("non-finite shutter position")
        return mu

    def apply(self, surface, frame):
        """Update an owned surface once, before lighting and projection."""
        ii = self.indices
        rows = self._row(frame)
        delta = (self.weights[:, :, None] * rows).sum(1)
        inc = self.gradient @ (rows[:, 1:] - rows[:, :1])
        old = int(np.count_nonzero(np.linalg.norm(np.cross(surface.d_u[ii], surface.d_v[ii]), axis=1) < 1e-15))
        u = surface.d_u[ii] + inc[:, 0]
        v = surface.d_v[ii] + inc[:, 1]
        normal = np.cross(u, v)
        length = np.linalg.norm(normal, axis=1)
        ok = length >= 1e-15
        normal[ok] /= length[ok, None]
        normal[~ok] = surface.normal[ii[~ok]]
        axes = np.stack([self.sig_u * u, self.sig_v * v, self.thickness * normal], axis=2)
        cov = axes @ axes.transpose(0, 2, 1)
        center = surface.mu[ii] + delta
        if not np.isfinite(cov).all() or not np.isfinite(center).all():
            raise ValueError("non-finite cloth projection")
        surface.mu[ii] = center
        surface.d_u[ii] = u
        surface.d_v[ii] = v
        changed = (inc != 0).any(axis=(1, 2))
        good = ok & changed
        surface.normal[ii[good]] = normal[good]
        surface.cov[ii[good]] = cov[good]
        # No unique tangent plane: retain the pre-correction normal.
        surface.cov[ii[changed & ~ok]] = np.eye(3) * self.thickness**2
        return int(np.count_nonzero(~ok)) - old
