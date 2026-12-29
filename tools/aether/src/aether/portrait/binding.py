"""Material anchors for a portrait study on a single posed mesh."""

from dataclasses import dataclass, fields

import numpy as np

from ..lighting import unit
from ..raster import Gaussians

ROLES = frozenset(
    [
        "face",
        "ear",
        "neck",
        "bangs",
        "thin",
        "temple",
        "locks",
        "pearl",
        "metal",
        "beads",
        "stone",
        "chain",
        "lash",
        "ink",
        "brow",
        "tassel",
        "flowers",
        "iris",
    ]
)
LAYERS = frozenset(("skin", "hair", "trim", "gem", "contour"))


@dataclass(frozen=True)
class Landmarks:
    """Positions in the unposed head, in mm. Z is up, -Y points forward."""

    centre_x: float
    front_y: float
    eye_x: float
    eye_z: float
    brow_z: float
    fringe_z: float
    nose_x: float
    nose_z: float
    mouth_z: float
    neck_z: float
    stroke_z: float
    lock_z: float
    profile_z: float
    fade_z: float

    def __post_init__(self):
        values = [getattr(self, k.name) for k in fields(self)]
        if any(type(x) not in (int, float) or not np.isfinite(x) for x in values):
            raise ValueError("expected finite rest coordinates in millimetres")
        if not (
            self.neck_z < self.mouth_z < self.nose_z < self.eye_z <= self.brow_z < self.fringe_z
            and self.fade_z <= self.profile_z
            and self.eye_x > 0
        ):
            raise ValueError("invalid face landmarks")


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2 * t)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def position(model, indices, mat):
    v = model["vertices"][indices]
    w = model["weights"][indices] / 4095.0
    j = model["joints"][indices]
    posed = mat[j]
    points = np.einsum("nijk,nk->nij", posed[:, :, :3, :3], v) + posed[:, :, :3, 3]
    n = np.einsum("nijk,nk->nij", posed[:, :, :3, :3], model["normals"][indices])
    return np.einsum("ni,nij->nj", w, points), unit(np.einsum("ni,nij->nj", w, n))


def stack(parts):
    if not parts:
        return Gaussians(np.empty((0, 3)), np.empty((0, 3, 3)), np.empty((0, 3)), np.empty(0))
    return Gaussians(*(np.concatenate([piece[i] for piece in parts]) for i in range(4)))


class Binding:
    """Exact part names. One part cannot receive two different finishes."""

    def __init__(self, model, static, roles, landmarks):
        if not isinstance(roles, dict) or set(roles) - ROLES or not isinstance(landmarks, Landmarks):
            raise ValueError("provide a portrait role map and landmarks")
        labels = {}
        for role, names in roles.items():
            if not isinstance(names, (tuple, list)):
                raise ValueError("bind a sequence of part names to each role")
            for name in names:
                if not isinstance(name, str) or not name or name in labels:
                    raise ValueError("expected distinct, nonempty part names")
                labels[name] = role
        for layer in (model, static):
            names = list(layer["part_names"])
            which = layer["part"]
            if (
                which.ndim != 1
                or which.dtype.kind not in "iu"
                or not len(which)
                or which.min() < 0
                or which.max() >= len(names)
                or len(set(names)) != len(names)
                or set(labels) - set(names)
            ):
                raise ValueError("portrait names and part ids must exist on the mesh and bake")
        faces = model["faces"]
        n = len(model["vertices"])
        m = len(static["mu"])
        if (
            len(model["part"]) != n
            or len(static["part"]) != m
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or faces.dtype.kind not in "iu"
            or faces.min() < 0
            or faces.max() >= n
            or not np.all(model["part"][faces] == model["part"][faces[:, :1]])
        ):
            raise ValueError("expected faces within a single material")
        ids = static["face"]
        if ids.shape != (m,) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(faces):
            raise ValueError("expected a triangle for every baked sample")
        lut = {name: i for i, name in enumerate(static["part_names"])}
        if set(model["part_names"]) - set(lut):
            raise ValueError("mesh and bake parts disagree")
        group = np.asarray([lut[name] for name in model["part_names"]])
        if not np.array_equal(group[model["part"][faces[ids, 0]]], static["part"]):
            raise ValueError("inconsistent material binding")
        self.model = model
        self.static = static
        self.anchors = landmarks
        self.labels = labels

    def parts(self, *roles):
        return tuple(k for role in roles for k, v in self.labels.items() if v == role)

    def pick(self, *roles):
        names = self.parts(*roles)
        return np.flatnonzero(np.array([n in names for n in self.static["part_names"]])[self.static["part"]])

    def mesh(self, role):
        model = self.model
        labels = self.parts(role)
        keep = np.array([name in labels for name in model["part_names"]])[model["part"]]
        ids = np.flatnonzero(keep)
        tri = model["faces"]
        tri = tri[keep[tri[:, 0]]]
        return ids, np.searchsorted(ids, tri)

    def validate(self, mat):
        mesh = self.model
        n = len(mesh["part"])
        if (
            mat.ndim != 3
            or mat.shape[1:] != (4, 4)
            or not np.isfinite(mat).all()
            or mesh["joints"].shape != mesh["weights"].shape
            or mesh["joints"].ndim != 2
            or len(mesh["joints"]) != n
            or mesh["joints"].dtype.kind not in "iu"
            or mesh["joints"].min() < 0
            or mesh["joints"].max() >= len(mat)
            or mesh["weights"].dtype.kind not in "iu"
            or mesh["weights"].min() < 0
            or not np.all(mesh["weights"].sum(axis=1) == 4095)
        ):
            raise ValueError("invalid skin binding")
        for key, width in (("vertices", 3), ("normals", 3), ("uv", 2)):
            if mesh[key].shape != (n, width) or not np.isfinite(mesh[key]).all():
                raise ValueError(f"expected valid {key}")
