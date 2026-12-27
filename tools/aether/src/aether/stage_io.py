"""3DGS PLY, packed SPLAT, frame-tagged SPLAT4D and numeric NPZ stages."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .contract import keys, load_npz, number, vector
from .lighting import C0, radiance
from .raster import Gaussians

PLY_TYPES = {
    "char": "i1",
    "uchar": "u1",
    "short": "i2",
    "ushort": "u2",
    "int": "i4",
    "uint": "u4",
    "float": "f4",
    "double": "f8",
    "int8": "i1",
    "uint8": "u1",
    "int16": "i2",
    "uint16": "u2",
    "int32": "i4",
    "uint32": "u4",
    "float32": "f4",
    "float64": "f8",
}
SPLAT = [("positions", "<f4", 3), ("scales", "<f4", 3), ("rgba", "u1", 4), ("quat", "u1", 4)]


def _header(stream):
    if stream.readline(64).strip() != b"ply":
        raise ValueError("invalid PLY signature")
    fmt, count, element = None, None, None
    fields = []
    while True:
        raw = stream.readline(4096)
        if not raw or len(raw) == 4096:
            raise ValueError("invalid PLY header")
        tokens = raw.decode("ascii").split()
        if not tokens or tokens[0] in ("comment", "obj_info"):
            continue
        if tokens[0] == "end_header":
            break
        if tokens[0] == "format" and len(tokens) == 3 and tokens[2] == "1.0":
            fmt = tokens[1]
        elif tokens[0] == "element":
            element = tokens[1]
            if element == "vertex" and count is None:
                count = int(tokens[2])
            elif count is None or element == "vertex":
                raise ValueError("expected one leading PLY vertex block")
        elif tokens[0] == "property" and element == "vertex":
            if len(tokens) != 3 or tokens[1] not in PLY_TYPES:
                raise ValueError("expected scalar PLY vertex properties")
            fields.append((tokens[2], PLY_TYPES[tokens[1]]))
    orders = {"binary_little_endian": "<", "binary_big_endian": ">", "ascii": "="}
    if fmt not in orders or not count or count < 1 or not fields:
        raise ValueError("missing PLY format or vertices")
    return fmt, count, np.dtype([(name, orders[fmt] + kind) for name, kind in fields])


def _ply(path):
    with path.open("rb") as stream:
        fmt, count, dtype = _header(stream)
        if fmt == "ascii":
            vertices = np.loadtxt(stream, dtype=dtype, max_rows=count, ndmin=1)
        else:
            if count * dtype.itemsize > path.stat().st_size - stream.tell():
                raise ValueError("truncated binary PLY")
            vertices = np.fromfile(stream, dtype=dtype, count=count)
    if len(vertices) != count:
        raise ValueError("truncated PLY")

    if not np.isfinite(vertices["opacity"]).all():
        raise ValueError("invalid PLY opacity")

    def columns(prefix, n):
        return np.column_stack([vertices[f"{prefix}_{i}"] for i in range(n)]).astype(float)

    n = sum(name.startswith("f_rest_") for name in dtype.names)
    if n not in (0, 9, 24, 45):
        raise ValueError("invalid 3DGS SH coefficient count")
    sh = columns("f_dc", 3)[:, None, :]
    if n:
        # Graphdeco flattens the remaining coefficients channel first.
        rest = columns("f_rest", n).reshape(count, 3, -1).transpose(0, 2, 1)
        sh = np.concatenate([sh, rest], axis=1)
    with np.errstate(over="raise", invalid="raise"):
        return dict(
            positions=np.column_stack([vertices[key] for key in "xyz"]),
            scales=np.exp(columns("scale", 3)),
            rotations=columns("rot", 4),
            opacity=expit(vertices["opacity"].astype(float)),
            sh=sh,
        )


def _packed(path, t):
    dynamic = path.suffix.lower() == ".splat4d"
    dtype: np.dtype = np.dtype([("T", "<u4"), *SPLAT] if dynamic else SPLAT)
    with path.open("rb") as stream:
        if dynamic and stream.read(8) != b"SPLAT4D1":
            raise ValueError("expected SPLAT4D1 or an NPZ sequence")
        if (path.stat().st_size - stream.tell()) % dtype.itemsize:
            raise ValueError("truncated SPLAT")
        rows = np.fromfile(stream, dtype=dtype)
    if dynamic:
        if (rows["T"] == 0).any():
            raise ValueError("SPLAT4D uses one-based T")
        rows = rows[rows["T"] == t]
    if not len(rows):
        raise ValueError(f"no packed splats for T={t}")
    return dict(
        positions=rows["positions"],
        scales=rows["scales"],
        rotations=(rows["quat"].astype(float) - 128) / 128,
        colors=rows["rgba"][:, :3] / 255,
        opacity=rows["rgba"][:, 3] / 255,
    )


DIMS = {"positions": 2, "offsets": 2, "scales": 2, "rotations": 2, "colors": 2, "opacity": 1, "sh": 3}


def _arrays(path):
    data = load_npz(path)
    for alias, key in (("means", "positions"), ("xyz", "positions"), ("rgb", "colors"), ("opacities", "opacity")):
        if alias in data:
            if key in data:
                raise ValueError(f"duplicate {key} array")
            data[key] = data.pop(alias)
    if "schema_version" in data and data.pop("schema_version").item() != "aether-stage/0.1":
        raise ValueError("invalid stage NPZ version")
    keys(data, ("T", "positions", "offsets", "scales", "rotations", "colors", "sh", "opacity"), "stage NPZ")
    if ("sh" in data) == ("colors" in data):
        raise ValueError("expected either SH or colors")
    if data["positions"].ndim not in (2, 3) or data["positions"].shape[-1] != 3:
        raise ValueError("expected stage positions (N,3) or (F,N,3)")
    n = data["positions"].shape[-2]
    # (F, 1) for a single animated point is distinct from (N, 1) for a static column.
    opacity = data["opacity"]
    if opacity.ndim in (2, 3) and opacity.shape[-2:] == (n, 1):
        data["opacity"] = opacity[..., 0]
    return data


def _sequence(arrays, t):
    """Each attribute may be static or have a leading time dimension."""
    dynamic = [key for key in arrays if key in DIMS and arrays[key].ndim == DIMS[key] + 1]
    frames = arrays.get("T")
    if frames is not None:
        if (
            frames.ndim != 1
            or frames.dtype.kind not in "iu"
            or (frames < 1).any()
            or len(np.unique(frames)) != len(frames)
        ):
            raise ValueError("expected distinct positive NPZ frame numbers")
        found = np.flatnonzero(frames == t)
        if not len(found):
            raise ValueError(f"stage NPZ lacks frame T={t}")
        index, length = int(found[0]), len(frames)
    else:
        index, length = t - 1, len(arrays[dynamic[0]]) if dynamic else 0
    if dynamic and (index >= length or any(len(arrays[k]) != length for k in dynamic)):
        raise ValueError(f"inconsistent dynamic arrays or missing frame T={t}")
    row = {k: a[index] if k in dynamic else a for k, a in arrays.items() if k != "T"}
    if "offsets" in row:
        offsets = row.pop("offsets")
        if offsets.shape != row["positions"].shape:
            raise ValueError("invalid stage offsets")
        row["positions"] = np.asarray(row["positions"], float) + offsets
    return row


def _transform(config):
    keys(config, ("translate_m", "rotate_deg", "scale"), "transform")
    shift = vector(config.get("translate_m", [0, 0, 0]), 3, "translate_m")
    angles = vector(config.get("rotate_deg", [0, 0, 0]), 3, "rotate_deg")
    rot = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    scale = config.get("scale", 1)
    if isinstance(scale, list):
        scale = vector(scale, 3, "scale", positive=True)
    else:
        scale = number(scale, "scale", positive=True)
    return rot, rot * scale, np.array(shift)


@dataclass(frozen=True)
class Stage:
    mu: np.ndarray
    cov: np.ndarray
    sh: np.ndarray
    opacity: np.ndarray
    rotation: np.ndarray

    def cloud(self, camera):
        rgb = radiance(self.sh, (self.mu - camera.position) @ self.rotation)
        return Gaussians(self.mu, self.cov, rgb, self.opacity)


def _world(row, transform):
    n = len(row["positions"])
    if not n:
        raise ValueError("empty stage")

    def array(name, shape):
        raw = row[name]
        if raw.shape != (n, *shape) or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
            raise ValueError(f"invalid stage {name}")
        return raw.astype(float, copy=False)

    positions, scales = array("positions", (3,)), array("scales", (3,))
    opacity = array("opacity", ())
    if (scales <= 0).any() or (opacity < 0).any() or (opacity > 1).any():
        raise ValueError("invalid stage scales or opacity")
    if "sh" in row:
        degree_count = row["sh"].shape[1]
        if degree_count not in (1, 4, 9, 16):
            raise ValueError("unsupported SH degree")
        sh = array("sh", (degree_count, 3))
    else:
        colors = array("colors", (3,))
        if (colors < 0).any():
            raise ValueError("stage colors must be nonnegative")
        with np.errstate(over="raise"):
            sh = (colors[:, None, :] - 0.5) / C0
    rot, linear, shift = transform
    local = np.eye(3)
    if "rotations" in row:
        local = Rotation.from_quat(array("rotations", (4,)), scalar_first=True).as_matrix()
    axes = (linear @ local) * scales[:, None, :]
    cov = axes @ axes.transpose(0, 2, 1)
    mu = positions @ linear.T + shift
    if not np.isfinite(mu).all() or not np.isfinite(cov).all() or (cov.trace(axis1=1, axis2=2) <= 0).any():
        raise ValueError("invalid transformed stage")
    return Stage(mu, cov, sh, opacity, rot)


def _is_npz(path):
    with path.open("rb") as stream:
        return stream.read(4) == b"PK\x03\x04"


class StageSource:
    """Keep only the current file in memory. A static file is decoded and transformed once."""

    def __init__(self, design):
        stage = design.data["stage"]
        if isinstance(stage, str):
            stage = {"file": stage}
        self.files = design.files
        self.default = stage.get("file")
        self.frames = {f["T"]: f["file"] for f in stage.get("frames", [])}
        self.transform = _transform(stage.get("transform", design.data.get("transform", {})))
        self.path = self.static = self.arrays = None

    def at(self, t):
        name = self.frames.get(t, self.default)
        if name is None:
            raise ValueError(f"stage lacks frame T={t}")
        path = self.files[name]
        if self.path != path:
            self.static = self.arrays = None
            suffix = path.suffix.lower()
            if suffix == ".ply":
                self.static = _world(_ply(path), self.transform)
            elif suffix == ".npz" or (suffix in (".splat", ".splat4d") and _is_npz(path)):
                arrays = _arrays(path)
                if "T" not in arrays and all(a.ndim == DIMS[k] for k, a in arrays.items()):
                    self.static = _world(_sequence(arrays, t), self.transform)
                else:
                    self.arrays = arrays
            elif suffix == ".splat":
                self.static = _world(_packed(path, t), self.transform)
            elif suffix != ".splat4d":
                raise ValueError(f"unsupported stage file: {path.name}")
            self.path = path
        if self.static is not None:
            return self.static
        row = _sequence(self.arrays, t) if self.arrays is not None else _packed(path, t)
        return _world(row, self.transform)
