"""World-space joint rotations relative to the bind pose. Metres, +Z up, +Y away."""

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

MAX_FRAMES = 36_000
SIDES = ("R", "L")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
BODY = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")
LIMB = ("Clavicle", "UpperArm", "Forearm", "Hand", "Thigh", "Shin", "Foot", "Toe")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_hash(data):
    """Hash the logical state, independent of ZIP timestamps. Compatible with take.json."""
    digest = hashlib.sha256()
    for name in sorted(data):
        digest.update(name.encode("utf8"))
        digest.update(data[name].tobytes())
    return digest.hexdigest()


def fingerprint(data):
    """Bind names, shape and dtype as well as values for new operations."""
    digest = hashlib.sha256()
    for name in sorted(data):
        array = data[name]
        digest.update(json.dumps([name, array.shape, array.dtype.str], separators=(",", ":")).encode())
        digest.update(hashlib.sha256(array.tobytes()).digest())
    return digest.hexdigest()


def arrays(path: Path):
    # Only numeric and fixed-width string arrays. Never import code from a take.
    with zipfile.ZipFile(path) as archive:
        items = archive.infolist()
        if len(items) > 128 or sum(entry.file_size for entry in items) > 768 * 1024**2:
            raise ValueError("motion archive too large")
        names = [entry.filename for entry in items]
        if len(set(names)) != len(names) or not all(re.fullmatch(r"[A-Za-z_]\w*\.npy", key) for key in names):
            raise ValueError("expected unique named .npy arrays")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    if any(a.dtype.kind not in "biufU" for a in data.values()):
        raise ValueError("unsupported dtype in motion archive")
    return data


def require(data, *keys):
    if not isinstance(data, dict):
        raise ValueError("expected a mapping")
    if missing := set(keys) - data.keys():
        raise ValueError("missing fields: " + ", ".join(sorted(missing)))


def number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    return value


def rate(pair) -> Fraction:
    if isinstance(pair, list) and not all(type(v) is int for v in pair):
        raise ValueError("fps must be a pair of positive integers")
    a = np.asarray(pair)
    if a.shape != (2,) or a.dtype.kind not in "iu" or a.min() <= 0 or a.max() > 10**8:
        raise ValueError("fps must be a pair of positive integers")
    result = Fraction(*map(int, a))
    if not 1 <= result <= 240:
        raise ValueError("fps must be between 1 and 240")
    return result


def numeric(data, key, shape, *, integral=False):
    array = data[key]
    if (
        array.shape != tuple(shape)
        or array.dtype.kind not in ("iu" if integral else "fiu")
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{key}: expected finite {'integer ' if integral else ''}array of shape {shape}")
    return array


def labels(data):
    a = data["names"]
    if a.ndim != 1 or not 1 <= len(a) <= 256 or a.dtype.kind != "U":
        raise ValueError("expected a list of joint names")
    names = a.tolist()
    if len(set(names)) != len(names) or not all(re.fullmatch("[a-zA-Z_][a-zA-Z_0-9.-]{0,95}", n) for n in names):
        raise ValueError("joint names must be unique ASCII identifiers")
    return names


def mv(matrix, vector):
    return (matrix @ np.asarray(vector)[..., None])[..., 0]


def forward(rest, parent, rotations, root):
    """Each parent rotation is already in world space."""
    result = np.empty((len(rotations), len(rest), 3))
    result[:, 0] = root
    for i, p in enumerate(parent[1:], 1):
        result[:, i] = result[:, p] + mv(rotations[:, p], rest[i] - rest[p])
    return result


@dataclass
class Motion:
    data: dict[str, np.ndarray]

    def __post_init__(self):
        a = self.data
        require(a, "names", "parent", "rest", "tips", "rotations", "points", "fps", "support")
        self.names = labels(a)
        self.fps = rate(a["fps"])
        self.count = a["points"].shape[0] if a["points"].ndim else 0
        n, b = self.count, len(self.names)
        if not 3 <= n <= MAX_FRAMES:
            raise ValueError(f"expected 3 to {MAX_FRAMES} frames")
        self.parent = numeric(a, "parent", (b,), integral=True).astype(int)
        if self.parent[0] != -1 or np.any(self.parent[1:] < 0) or np.any(self.parent[1:] >= np.arange(1, b)):
            raise ValueError("expected one root and parents preceding their children")
        self.rest = numeric(a, "rest", (b, 3))
        self.tips = numeric(a, "tips", (b, 3))
        self.points = numeric(a, "points", (n, b, 3))
        self.rotations = numeric(a, "rotations", (n, b, 3, 3))
        if any(
            x.dtype.kind != "f" or x.itemsize not in (4, 8)
            for x in (self.rest, self.tips, self.points, self.rotations)
        ):
            raise ValueError("rest, tips, points and rotations must use float32 or float64")
        self.support = numeric(a, "support", (n, 2), integral=True)
        if np.any(self.support < 0):
            raise ValueError("support IDs must be nonnegative")
        self.index = {key: i for i, key in enumerate(self.names)}
        require(self.index, *BODY, *(f"{name}.{s}" for s in SIDES for name in LIMB))
        if self.names[0] != "Hips":
            raise ValueError("expected Hips as the motion root")
        if "cam" in a:
            numeric(a, "cam", (5,))
        if "height" in a:
            numeric(a, "height", (n, 2))
        r = self.rotations
        if not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), rtol=0, atol=1e-5) or np.any(np.linalg.det(r) < 0):
            raise ValueError("invalid rotation matrices")
        expected = forward(self.rest, self.parent, r, self.points[:, 0])
        self.fk_error_m = float(np.linalg.norm(expected - self.points, axis=-1).max())
        if self.fk_error_m > 1e-5:
            raise ValueError(f"skeleton and rotations disagree by {self.fk_error_m:.6g} m")

    def point(self, name):
        return self.points[:, self.index[name]]

    def rotation(self, name):
        return self.rotations[:, self.index[name]]

    @property
    def dt(self):
        return float(1 / self.fps)

    @property
    def times(self):
        return np.arange(self.count) * self.fps.denominator / self.fps.numerator
