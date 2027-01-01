"""Carry opaque RGB drawings through one perspective shot. Never predict deliverable depths."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from . import mapping
from .edges import cracks, edge_only
from .followers import offset
from .tiles import build_inspection_record


def protection(info, marks):
    left, r, chin, nose, bl, br = marks
    eye = (left + r) / 2
    sy = max(5.0, float(np.linalg.norm(chin - eye)))
    sx = max(float(np.linalg.norm(left - r)) * 0.87, sy * 0.68)
    center = eye * 0.81 + chin * 0.19
    y = (chin - eye) / sy
    x = np.array([y[1], -y[0]])
    d = info[:, :2] + 0.5 - center
    u = d @ x / sx
    v = d @ y / (sy * 0.91)
    s = np.clip((np.sqrt(u * u + v * v) - 1.0) / 0.36, 0.0, 1.0)
    return (1 - s * s * (3.0 - 2.0 * s)).astype("f")


def transform(marks, goal):
    x = marks - marks.mean(0)
    y = goal - goal.mean(0)
    p = x[:, 0] + 1j * x[:, 1]
    q = y[:, 0] + 1j * y[:, 1]
    if (np.abs(p) ** 2).sum() <= 1e-12:
        raise ValueError("coincident landmarks")
    z = q @ np.conj(p) / (np.abs(p) ** 2).sum()
    z = z / max(1e-9, abs(z)) * np.clip(abs(z), 0.83, 1.16)
    d = complex(*goal.mean(0)) - z * complex(*marks.mean(0))
    return z.real - 1.0, z.imag, d.real, d.imag


def reconstruct(ops, left, right, t, bg, points):
    image, mask = ops.blend(left, right, t, bg)
    support = ops.occupancy(points, *mask.shape)
    holes = cracks(support, mask)
    ops.propagate(image, mask, holes, left, right)
    edge_only(image, mask)
    return image, int(holes.sum()), int(np.sum(holes * (1 - mask)))


class Exposure:
    def __init__(self, ops, image, depth, xyz, features, group, back, near, far):
        self.ops = ops
        self.image = image
        self.xyz = xyz
        self.features = features
        self.ix, self.w, self.info = ops.bind(xyz, depth, image, back, near, far, group)
        self.guard = np.zeros(len(self.info), np.float32) if features is None else protection(self.info, features)

    def carry(self, xyz, goal):
        rigid = (0.0, 0.0, 0.0, 0.0) if self.features is None else transform(self.features, goal)
        return self.ops.transport(self.image, self.ix, self.w, self.info, self.guard, xyz - self.xyz, rigid)

    def warp_magnitude(self, xyz, goal):
        rigid = (0.0, 0.0, 0.0, 0.0) if self.features is None else transform(self.features, goal)
        return self.ops.displacement(self.image, self.ix, self.w, self.info, self.guard, xyz - self.xyz, rigid)


class Drawing(NamedTuple):
    frame: int
    rgb: np.ndarray
    z16: np.ndarray | None
    gaps: int
    unfilled: int


class Operators(NamedTuple):
    bind: Callable
    transport: Callable
    blend: Callable
    occupancy: Callable
    propagate: Callable
    displacement: Callable = mapping.displacement


def kernels(specialize=None):
    """Optionally specialize only the numerical loops, with strict arithmetic."""
    functions = (
        mapping.bind,
        mapping.transport,
        mapping.blend,
        mapping.occupancy,
        mapping.propagate,
        mapping.displacement,
    )
    return Operators(*functions) if specialize is None else Operators(*(specialize(f) for f in functions))


def _pixels(values, name):
    a = np.asarray(values)
    if a.dtype.kind != "f" or not np.isfinite(a).all() or np.max(np.abs(a)) > 2**28:
        raise ValueError(f"expected finite {name} in pixel coordinates")
    return a


def preview(
    keys,
    read,
    tracks,
    face,
    parts,
    *,
    background,
    near,
    far,
    followers=None,
    ops=None,
    tile_sink=None,
    tile_area_fraction=0.05,
    tile_min_disp_px=0.25,
):
    """Yield a preview of one continuous shot. Read exactly the requested keys.

    Tracks are projected markers [F,N,3] in pixels and positive camera metres.
    Six facial landmarks [F,6,2] protect the eyes, chin, nose and brow points.
    For a mesh without those features, face=None leaves only surface motion.
    The callback supplies (opaque RGB8, reverse linear depth16) for a direct
    drawing. Zero depth is background. All other frames omit depth by design.
    """
    keys = tuple(keys)
    if (
        len(keys) < 2
        or any(type(i) is not int for i in keys)
        or keys[0] != 0
        or tuple(sorted(set(keys))) != keys
        or not callable(read)
    ):
        raise ValueError("supply a key reader and increasing keys starting at zero")
    n = keys[-1] + 1
    parts = np.asarray(parts)
    tracks = np.asarray(tracks)
    if face is not None:
        face = np.asarray(face)
    if (
        parts.ndim != 1
        or not len(parts)
        or parts.dtype.kind not in "iu"
        or parts.min() < 0
        or len(parts) >= 2**31
        or tracks.shape != (n, len(parts), 3)
        or (face is not None and face.shape != (n, 6, 2))
    ):
        raise ValueError("track dimensions must agree with the shot and marker count")
    if face is not None:
        _pixels(face, "landmarks")
        if np.any(np.linalg.norm(face - face.mean(axis=1, keepdims=True), axis=(1, 2)) <= 1e-6):
            raise ValueError("coincident face landmarks")
    if not np.isfinite([near, far]).all() or not 0 <= near < far <= 1e6:
        raise ValueError("expected ordered non-negative depth limits")
    near, far = float(near), float(far)
    bg = np.asarray(background)
    if bg.shape != (3,) or bg.dtype.kind not in "iu" or bg.min() < 0 or bg.max() > 255:
        raise ValueError("expected an RGB8 background")
    bg = bg.astype(np.uint8)
    lag = mix = None
    if followers is not None:
        lag, mix = map(np.asarray, followers)
        if (
            lag.ndim != 3
            or lag.shape[0] != n
            or lag.shape[2] != 2
            or mix.shape != (len(parts), lag.shape[1])
            or lag.dtype.kind != "f"
            or mix.dtype.kind != "f"
            or not np.isfinite(lag).all()
            or not np.isfinite(mix).all()
            or np.any(lag[list(keys)])
        ):
            raise ValueError("followers must be finite and vanish on the supplied keys")
    ops = kernels() if ops is None else ops
    if not isinstance(ops, Operators):
        raise ValueError("use kernels() to select the numerical operators")

    def points(t):
        xyz = tracks[t] if followers is None else offset(tracks, lag, mix, t)
        _pixels(xyz, "projected markers")
        if (xyz[:, 2] <= 0).any():
            raise ValueError("every marker must be in front of the camera")
        return xyz

    def direct(t, size):
        rgb, z = map(np.asarray, read(t))
        if (
            z.ndim != 2
            or min(z.shape) < 1
            or z.size >= 2**31
            or (size is not None and z.shape != size)
            or rgb.shape != (*z.shape, 3)
            or z.dtype != np.uint16
            or rgb.dtype != np.uint8
        ):
            raise ValueError("expected one size of RGB8 and depth16 key frames")
        return Drawing(t, rgb.copy(), z.copy(), 0, 0)

    def bind(key, xyz):
        marks = None if face is None else face[key.frame]
        return Exposure(ops, key.rgb, key.z16, xyz, marks, parts, bg, near, far)

    a = direct(0, None)
    coords = points(0)
    left = None
    for lo, hi in zip(keys[:-1], keys[1:], strict=True):
        b = direct(hi, a.rgb.shape[:2])
        target = points(hi)
        if hi == lo + 1:
            left = None
            yield a
        else:
            if left is None:
                left = bind(a, coords)
            right = bind(b, target)
            # Keep the private copies until both of their intervals are complete.
            yield Drawing(lo, a.rgb.copy(), a.z16, 0, 0)
            for t in range(lo + 1, hi):
                xyz = points(t)
                goal = None if face is None else face[t]
                first = left.carry(xyz, goal)
                last = right.carry(xyz, goal)
                picture, gaps, pending = reconstruct(ops, first, last, (t - lo) / (hi - lo), bg, xyz)
                if tile_sink is not None:
                    disp = np.maximum(left.warp_magnitude(xyz, goal), right.warp_magnitude(xyz, goal))
                    tile_sink.append(
                        build_inspection_record(
                            t,
                            picture,
                            area_fraction=tile_area_fraction,
                            flow_mag_px=disp,
                            min_disp_px=tile_min_disp_px,
                        )
                    )
                yield Drawing(t, picture, None, gaps, pending)
                del first, last
            left = right
        a, coords = b, target
    yield a
