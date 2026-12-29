"""Numerical inputs for the static checks. No assembly, textures or playback."""

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .contract import MANIFEST, digest, read
from .coords import Coords
from .rig.skinning import LEVELS, blend


def row(check, status, summary, metrics=None, problems=()):
    return dict(check=check, status=status, summary=summary, metrics=metrics or {}, problems=list(problems))


def number(value, label, minimum=0):
    if type(value) not in (float, int) or not minimum <= value < float("inf"):
        raise ValueError(f"invalid {label}")
    return float(value)


def object_field(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"expected {label} object")
    return value


def vector(value):
    a = np.asarray(value, float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("expected a finite three-vector")
    return a


def transform(matrices, points):
    return np.einsum("...ij,...j->...i", matrices[..., :3, :3], points) + matrices[..., :3, 3]


def _rate(value):
    if isinstance(value, list) and len(value) == 2:
        value = number(value[0], "fps") / number(value[1], "fps denominator", 1)
    return number(value, "fps", 1)


def _npz(path, fields):
    try:
        with np.load(path, allow_pickle=False) as arrays:
            if len(set(arrays.files)) != len(arrays.files):
                raise ValueError("duplicate NPZ entry")
            return {name: arrays[name] for name in fields if name in arrays}
    except (BadZipFile, EOFError, AttributeError) as exc:
        raise ValueError(f"invalid NPZ: {path.name}") from exc


def _poses(path, names, fps):
    if path is None:
        return np.tile(np.eye(4), (1, len(names), 1, 1)), _rate(30 if fps is None else fps)
    if path.suffix.lower() == ".npz":
        data = _npz(path, ("matrices", "fps", "names"))
    elif path.suffix.lower() == ".json":
        data = read(path)
        if isinstance(data, list):
            data = {"matrices": data}
    else:
        raise ValueError("poses must be NPZ or JSON")
    if not isinstance(data, dict) or "matrices" not in data:
        raise ValueError("expected poses.matrices")
    if "names" in data and np.asarray(data["names"]).tolist() != names:
        raise ValueError("pose bone order differs from take")
    matrices = np.asarray(data["matrices"])
    if matrices.dtype.kind not in "fiu":
        raise ValueError("expected numerical poses")
    matrices = matrices.astype(float, copy=False)
    if matrices.shape[1:] != (len(names), 4, 4) or not len(matrices) or not np.isfinite(matrices).all():
        raise ValueError("expected finite poses [frames, bones, 4, 4]")
    r = matrices[..., :3, :3]
    if (
        not np.allclose(matrices[..., 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0)
        or not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=1e-5, rtol=0)
        or (np.linalg.det(r) < 0).any()
    ):
        raise ValueError("expected rigid skinning transforms")
    return matrices, _rate(np.asarray(data.get("fps", 30)).tolist() if fps is None else fps)


def _mesh(path, count):
    mesh = _npz(
        path, ("vertices", "joints", "weights", "weight_levels", "faces", "part", "part_names", "materials")
    )
    v, j, w = (mesh[k] for k in ("vertices", "joints", "weights"))
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("invalid mesh vertices")
    if (
        j.shape != w.shape
        or j.ndim != 2
        or len(j) != len(v)
        or j.dtype.kind not in "iu"
        or ((j < 0) | (j >= count)).any()
    ):
        raise ValueError("invalid skinning joints")
    levels = float(mesh.get("weight_levels", LEVELS if w.dtype.kind in "iu" else 1))
    if not np.isfinite(levels) or levels <= 0 or (w < 0).any() or not np.allclose(w.sum(1), levels):
        raise ValueError("invalid skinning weights")
    mesh["weights"] = w / levels
    if "faces" in mesh:
        faces = mesh["faces"]
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or faces.dtype.kind not in "iu"
            or ((faces < 0) | (faces >= len(v))).any()
        ):
            raise ValueError("invalid mesh faces")
    if "part" in mesh and "part_names" in mesh:
        part = mesh["part"]
        if (
            part.shape != (len(v),)
            or part.dtype.kind not in "iu"
            or ((part < 0) | (part >= len(mesh["part_names"]))).any()
        ):
            raise ValueError("invalid part labels")
    return mesh


@dataclass
class Track:
    skeleton: dict
    mesh: dict
    matrices: np.ndarray
    fps: float
    spec: dict
    recast: dict

    def __post_init__(self):
        self.names = self.skeleton["names"]
        if not isinstance(self.names, list) or any(not isinstance(n, str) or not n for n in self.names):
            raise ValueError("invalid bone names")
        self.index = {name: i for i, name in enumerate(self.names)}
        self.rest = np.asarray(self.skeleton["rest"], float)
        self.parent = np.asarray(self.skeleton["parent"])
        n = len(self.names)
        if not n or len(self.index) != n or self.rest.shape != (n, 3) or not np.isfinite(self.rest).all():
            raise ValueError("invalid skeleton")
        if (
            self.parent.shape != (n,)
            or self.parent.dtype.kind not in "iu"
            or ((self.parent < -1) | (self.parent >= np.arange(n))).any()
        ):
            raise ValueError("invalid skeleton hierarchy")
        self.points = transform(self.matrices, self.rest)
        self.frames = len(self.matrices)
        self.coords = Coords(**self.spec["coords"]) if "coords" in self.spec else None
        self.rig = object_field(self.spec.get("rig", {}), "rig")
        for key in ("chains", "sway"):
            for bones in object_field(self.skeleton.get(key, {}), key).values():
                if not isinstance(bones, list) or any(b not in self.index for b in bones):
                    raise ValueError(f"invalid {key} bones")
        self.links = {r["name"]: r for r in self.recast.get("bones", [])}

    def carried(self, bone, rest):
        return transform(self.matrices[:, self.index[bone]], vector(rest))

    def apply_cloth(self, path):
        data = _npz(path, ("ids", "offsets"))
        ids, offsets = data["ids"], data["offsets"]
        size = len(self.mesh["vertices"])
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.max() >= size
            or ids.min() < 0
            or len(np.unique(ids)) != len(ids)
            or offsets.shape != (self.frames, len(ids), 3)
            or offsets.dtype.kind != "f"
            or not np.isfinite(offsets).all()
        ):
            raise ValueError("expected unique vertex ids and finite cloth offsets [frames, ids, 3]")
        self.lookup = np.full(size, -1, np.int64)
        self.lookup[ids] = np.arange(len(ids))
        self.offsets = offsets

    def vertices(self, frame, ids=slice(None)):
        v, j, w = (self.mesh[k][ids] for k in ("vertices", "joints", "weights"))
        points = blend(v, j, w, self.matrices[frame])
        if hasattr(self, "lookup"):
            selected = self.lookup[ids]
            used = selected >= 0
            points[used] += self.offsets[frame, selected[used]]
        return points


class Inputs:
    """Authenticate just the entries we consume. A full take verification opens artwork."""

    def __init__(self, take):
        folder = Path(take).resolve(strict=True)
        if not (folder / "manifest.json").is_file() and (folder / "take" / "manifest.json").is_file():
            folder /= "take"
        self.folder = folder
        self.records = {}
        self.paths = set()
        path = self.record("take", folder / "manifest.json")
        manifest = object_field(read(path), "manifest")
        if manifest.get("schema_version") != MANIFEST or manifest.get("accepted") is not False:
            raise ValueError("invalid take manifest")
        self.files = object_field(manifest["files"], "manifest.files")

    def record(self, key, path, relative=None):
        if path is None:
            self.records[key] = None
            return None
        path = Path(path)
        self.paths.add(path.resolve(strict=True))
        self.records[key] = dict(name=relative or path.name, sha256=digest(path))
        return path

    def member(self, key, name):
        path = self.folder / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"invalid take member: {name}")
        self.record(key, path, name)
        if self.records[key]["sha256"] != self.files.get(name):
            raise ValueError(f"take hash mismatch: {name}")
        return path

    def optional(self, key, path):
        if path is None:
            self.record(key, None)
            return None
        return read(self.record(key, path))

    def track(self, poses, fps, *, use_default=True):
        sk = object_field(read(self.member("skeleton", "skeleton.json")), "skeleton")
        spec = {}
        if "source/spec.json" in self.files:
            spec = object_field(read(self.member("spec", "source/spec.json")), "spec")
        recast = {}
        if "recast.json" in self.files:
            recast = object_field(read(self.member("rig", "recast.json")), "recast")
            if recast.get("schema_version") != "daedalus-recast-rig/0.1" or recast.get("accepted") is not False:
                raise ValueError("invalid numerical rig")
        if poses is not None and Path(poses).resolve() != self.folder / "poses.npz":
            path = self.record("poses", poses)
        elif poses is not None or (use_default and "poses.npz" in self.files):
            path = self.member("poses", "poses.npz")
        else:
            path = self.record("poses", None)
        matrices, fps = _poses(path, sk["names"], fps)
        mesh = _mesh(self.member("model", "model.npz"), len(sk["names"]))
        return Track(sk, mesh, matrices, fps, spec, recast)
