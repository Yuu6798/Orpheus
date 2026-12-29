"""Apply sparse, world-space vertex corrections after skinning, including their surface derivatives."""

from dataclasses import dataclass

import numpy as np

from .contract import load_npz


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
        ids, offsets = data["ids"], data["offsets"]
        with np.load(design.files[design.data["take"] + "/model.npz"], allow_pickle=False) as model:
            vertices, faces = model["vertices"], model["faces"]
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.isfinite(vertices).all()
            or faces.ndim != 2
            or faces.shape[1] != 3
            or faces.dtype.kind not in "iu"
            or not len(faces)
            or faces.min() < 0
            or faces.max() >= len(vertices)
        ):
            raise ValueError("invalid cloth receiver topology")
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= len(vertices)
            or len(np.unique(ids)) != len(ids)
            or offsets.shape != (frames, len(ids), 3)
            or offsets.dtype.kind != "f"
            or not np.isfinite(offsets).all()
        ):
            raise ValueError("expected unique cloth ids and finite offsets [frames, ids, 3]")
        face, bary = static["face"], static["barycentric"]
        if (
            face.shape != (len(static["mu"]),)
            or face.dtype.kind not in "iu"
            or face.min() < 0
            or face.max() >= len(faces)
            or bary.shape != (len(face), 3)
            or not np.isfinite(bary).all()
            or not np.allclose(bary.sum(1), 1)
            or np.any(bary < -1e-7)
        ):
            raise ValueError("invalid splat attachment for cloth")
        # Missing corners contribute exactly zero, including at mixed seams.
        lookup = np.full(len(vertices), len(ids), np.int64)
        lookup[ids] = np.arange(len(ids))
        selected = lookup[faces[face]]
        affected = np.flatnonzero((selected != len(ids)).any(axis=1))
        triangles = vertices[faces[face[affected]]]
        weights = bary[affected]
        position = np.einsum("ij,ijk->ik", weights, triangles)
        core = static["feather"][affected] == 0
        if not len(affected) or not np.allclose(position[core], static["mu"][affected[core]], atol=1e-7, rtol=0):
            raise ValueError("cloth and splats must refer to the same mesh")
        edges = triangles[:, 1:] - triangles[:, :1]
        tangent = static["tangent"][affected]
        axes = np.stack([tangent, np.cross(static["normals"][affected], tangent)], axis=1)
        gradient = axes @ np.linalg.pinv(edges, rcond=1e-7)
        return cls(affected, selected[affected], weights, gradient, offsets)

    def apply(self, t, mu, du=None, dv=None):
        values = np.vstack((self.offsets[t - 1], np.zeros((1, 3))))[self.corners]
        mu[self.affected] += np.einsum("ij,ijk->ik", self.barycentric, values)
        if du is not None and dv is not None:
            delta = self.gradient @ (values[:, 1:] - values[:, :1])
            du[self.affected] += delta[:, 0]
            dv[self.affected] += delta[:, 1]
