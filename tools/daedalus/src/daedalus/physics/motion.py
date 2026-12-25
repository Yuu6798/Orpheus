"""Terpsichore file reader. Playback only. Body retargeting is performed upstream."""

from fractions import Fraction

import numpy as np
from scipy.spatial.transform import Rotation

from ..exporters.glb import BASIS
from ..exporters.terpsichore import TARGET
from ..rig.skeleton import BODY, LIMBS, SIDES, frames

ACTOR = (*BODY, *(f"{name}.{s}" for s in SIDES for name in LIMBS))
MAX_FRAMES = 36000


def rate(pair):
    x = np.asarray(pair)
    if x.dtype.kind not in "iu" or x.shape != (2,) or min(x) <= 0:
        raise ValueError("expected fps [numerator, denominator]")
    fps = Fraction(*map(int, x))
    if not 1 <= fps <= 240:
        raise ValueError("fps outside 1..240")
    return (fps.numerator, fps.denominator)


def validate_motion(names, points, matrices, *, target):
    required = TARGET if target else ACTOR
    if len(names) != len(set(names)) or set(required) - set(names) or len(names) > 256:
        raise ValueError("missing or duplicate Terpsichore joints")
    n = len(names)
    if not 3 <= len(points) <= MAX_FRAMES or points.shape != (len(points), n, 3):
        raise ValueError("invalid motion points")
    d = 4 if target else 3
    if matrices.shape != (len(points), n, d, d) or not np.isfinite(points).all() or not np.isfinite(matrices).all():
        raise ValueError("invalid motion matrices")
    r = matrices[:, :, :3, :3]
    if not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), rtol=0, atol=1e-5) or (np.linalg.det(r) < 0).any():
        raise ValueError("motion contains a non-rotation")


def read_npz(sk, path, clock=None):
    with np.load(path, allow_pickle=False) as data:
        target = "mat" in data
        names = data["names"].tolist()
        points = data["points"].astype(float)
        values = data["mat" if target else "rotations"].astype(float)
        validate_motion(names, points, values, target=target)
        if target:
            if clock is None:
                raise ValueError("target.npz has no clock, set motion.fps to match its Terpsichore job")
            if not (values[:, :, 3] == [0, 0, 0, 1]).all():
                raise ValueError("expected affine target matrices")
            # Reject different rest geometry, even if the bone names happen to agree.
            resolved = {name: values[:, i] for i, name in enumerate(names) if name != "Root"}
            for name, matrix in resolved.items():
                actual = matrix[:, :3, :3] @ sk.rest[sk.index(name)] + matrix[:, :3, 3]
                if not np.allclose(actual, points[:, names.index(name)], rtol=0, atol=1e-5):
                    raise ValueError(f"target bind mismatch at {name}")
            return frames(sk, points[:, names.index("Hips")], {}, targets=resolved), rate(clock), "target"
        fps = rate(data["fps"])
        if clock is not None and rate(clock) != fps:
            raise ValueError("requested clock differs from motion.npz")
        parent, rest = data["parent"], data["rest"]
        n = len(names)
        if (
            names[0] != "Hips"
            or parent.dtype.kind not in "iu"
            or parent.shape != (n,)
            or parent[0] != -1
            or (parent[1:] < 0).any()
            or (parent[1:] >= np.arange(1, n)).any()
            or rest.shape != (n, 3)
        ):
            raise ValueError("invalid motion hierarchy")
        for i in range(1, n):
            p = parent[i]
            if not np.allclose(points[:, p] + values[:, p] @ (rest[i] - rest[p]), points[:, i], rtol=0, atol=1e-5):
                raise ValueError(f"motion positions disagree with {names[i]}")
    rotations = {name: values[:, i] for i, name in enumerate(names)}
    return frames(sk, points[:, 0], rotations), fps, "actor"


def hierarchy(lines):
    tokens = iter(" ".join(lines).split())
    names = []
    parents = []

    def consume(expected=None):
        value = next(tokens, None)
        if value is None or expected is not None and value != expected:
            raise ValueError(f"invalid BVH hierarchy, expected {expected}")
        return value

    def offset():
        consume("OFFSET")
        xyz = np.asarray([float(consume()) for _ in range(3)])
        if not np.isfinite(xyz).all():
            raise ValueError("nonfinite BVH offset")
        return xyz

    def branch(parent):
        index = len(names)
        name = consume()
        if name in names or index >= 256:
            raise ValueError("duplicate joint or BVH hierarchy too large")
        names.append(name)
        parents.append(parent)
        consume("{")
        delta = offset()
        consume("CHANNELS")
        if parent < 0:
            if name != "Hips" or np.any(delta):
                raise ValueError("expected Terpsichore Hips and absolute root translation")
            for item in ("6", "Xposition", "Yposition", "Zposition"):
                consume(item)
        else:
            consume("3")
        for key in ("Zrotation", "Xrotation", "Yrotation"):
            consume(key)
        token = consume()
        if token == "End":
            consume("Site")
            consume("{")
            offset()
            consume("}")
            consume("}")
        else:
            if token != "JOINT":
                raise ValueError("BVH joint is missing its children")
            while token == "JOINT":
                branch(index)
                token = consume()
            if token != "}":
                raise ValueError("invalid BVH hierarchy")

    consume("HIERARCHY")
    consume("ROOT")
    branch(-1)
    if next(tokens, None) is not None or set(ACTOR) - set(names):
        raise ValueError("incomplete Terpsichore BVH")
    return names, parents


def read_bvh(sk, path, clock=None):
    """Terpsichore's centimetre, Y-up, intrinsic ZXY format. Reject other conventions."""
    lines = path.read_text("ascii").splitlines()
    split = lines.index("MOTION")
    names, parents = hierarchy(lines[:split])
    count = lines[split + 1].split()
    frame = lines[split + 2].split()
    if len(count) != 2 or count[0] != "Frames:" or len(frame) != 3 or frame[:2] != ["Frame", "Time:"]:
        raise ValueError("invalid BVH motion header")
    n = int(count[1])
    dt = float(frame[2])
    if not 3 <= n <= MAX_FRAMES or len(lines) != split + 3 + n or not np.isfinite(dt) or dt <= 0:
        raise ValueError("invalid BVH duration")
    freq = Fraction(1 / dt).limit_denominator(100000)
    fps = rate(clock if clock is not None else [freq.numerator, freq.denominator])
    if abs(fps[1] / fps[0] - dt) > 1e-10:
        raise ValueError("clock differs from BVH")
    rows = np.asarray([row.split() for row in lines[split + 3 :]], dtype=float)
    if rows.shape != (n, 3 + 3 * len(names)) or not np.isfinite(rows).all():
        raise ValueError("invalid BVH channels")
    root = rows[:, :3] @ BASIS / 100
    rotations = {}
    for i, (name, parent) in enumerate(zip(names, parents, strict=True)):
        local = Rotation.from_euler("ZXY", rows[:, 3 + 3 * i : 6 + 3 * i], degrees=True).as_matrix()
        q = BASIS.T @ local @ BASIS
        rotations[name] = rotations[names[parent]] @ q if parent >= 0 else q
    return frames(sk, root, rotations), fps, "bvh"
