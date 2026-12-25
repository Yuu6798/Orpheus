"""Deterministic secondary motion, in metres. Keep scalar operations in sync with viewer/swing.js."""

import math

import numpy as np

HZ = 120


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def sub(a, b):
    return [a[k] - b[k] for k in range(3)]


def lerp(a, b, t):
    return [a[k] + (b[k] - a[k]) * t for k in range(3)]


def project(p, a, b, r):
    d = sub(b, a)
    t = max(0.0, min(1.0, dot(sub(p, a), d) / max(dot(d, d), 1e-30)))
    q = lerp(a, b, t)
    v = sub(p, q)
    length = math.sqrt(dot(v, v))
    if length >= r:
        return p
    if length < 1e-12:
        return [q[0] + r, q[1], q[2]]
    return [q[k] + v[k] * (r / length) for k in range(3)]


def simulate(driver):
    """Advance a 120 Hz Verlet state; sample and interpolate targets using an integer frame clock."""
    targets, obstacles = driver["targets"], driver["capsules"]
    numerator, denominator = driver["fps"]
    step = HZ * denominator
    lengths = driver["lengths"]
    drag = 1.0 - driver["drag"] / HZ
    stiffness = driver["stiffness"]
    acceleration = driver["acceleration"]
    now = [p[:] for p in targets[0]]
    previous = now
    result = [now]
    tick = 0
    for frame in range(1, len(targets)):
        while (tick + 1) * numerator <= frame * step:
            tick += 1
            i = min(len(targets) - 2, (tick * numerator) // step)
            t = (tick * numerator - i * step) / step
            goal = [lerp(a, b, t) for a, b in zip(targets[i], targets[i + 1], strict=True)]
            clips = [
                (lerp(a[0], b[0], t), lerp(a[1], b[1], t), a[2])
                for a, b in zip(obstacles[i], obstacles[i + 1], strict=True)
            ]
            updated = [goal[0]]
            for j, length in enumerate(lengths, 1):
                point = now[j]
                p = [
                    point[k]
                    + (point[k] - previous[j][k]) * drag
                    + ((goal[j][k] - point[k]) * stiffness + acceleration[k]) / (HZ * HZ)
                    for k in range(3)
                ]
                base = updated[j - 1]
                for _ in range(5):
                    d = sub(p, base)
                    scale = length / max(math.sqrt(dot(d, d)), 1e-12)
                    p = [base[k] + d[k] * scale for k in range(3)]
                    for a, b, r in clips:
                        p = project(p, a, b, r)
                updated.append(p)
            previous, now = now, updated
        result.append(now)
    return result


def driven(sk, track, index, point):
    mat = track[:, index]
    return mat[:, :3, :3] @ point + mat[:, :3, 3]


def rotation(a, b):
    """Shortest rotation a -> b. The same deterministic axis is used for opposite directions."""
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-14)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-14)
    axis = np.cross(a, b)
    x, y, z = axis.T
    o = np.zeros(len(a))
    k = np.stack([o, -z, y, z, o, -x, -y, x, o], axis=1).reshape(-1, 3, 3)
    den = 1 + (a * b).sum(1)
    result = np.eye(3) + k + (k @ k) / np.maximum(den, 1e-8)[:, None, None]
    for i in np.flatnonzero(den < 1e-8):
        d = np.cross(a[i], np.eye(3)[np.argmin(abs(a[i]))])
        d /= np.linalg.norm(d)
        result[i] = 2 * np.outer(d, d) - np.eye(3)
    return result


def apply(sk, base, fps, coords, config):
    """Bake exactly the same chains that the interactive viewer evaluates from the base track."""
    track = base.copy()
    drivers = []
    points = []
    obstacles = [[] for _ in base]
    for item in config.get("capsules", []):
        i = sk.index(item["bone"])
        a, b = [driven(sk, base, i, coords.points(item[key])) for key in ("a", "b")]
        radius = item["radius"] * coords.px_to_m
        if radius <= 0:
            raise ValueError("invalid capsule radius")
        for j, row in enumerate(obstacles):
            row.append([a[j].tolist(), b[j].tolist(), radius])
    for name, chain in sk.chains.items():
        ids = [sk.index(n) for n in chain]
        opt = config["chains"][name]
        targets = np.stack([driven(sk, base, i, sk.rest[i]) for i in ids], 1)
        driver: dict = dict(
            ids=ids,
            rest=sk.rest[ids].tolist(),
            lengths=np.linalg.norm(np.diff(sk.rest[ids], axis=0), axis=1).tolist(),
            fps=list(fps),
            targets=targets.tolist(),
            capsules=obstacles,
            drag=opt.get("drag", 7.5),
            stiffness=opt.get("stiffness", 85.0),
            acceleration=opt.get("acceleration", [0.0, 0.0, -1.2]),
        )
        if not (
            0 <= driver["drag"] <= HZ and 0 <= driver["stiffness"] < HZ * HZ and len(driver["acceleration"]) == 3
        ):
            raise ValueError("invalid spring settings")
        drivers.append(driver)
        p = np.asarray(simulate(driver))
        points.append(p)
        for j, i in enumerate(ids):
            if j + 1 < len(ids):
                swing = rotation(targets[:, j + 1] - targets[:, j], p[:, j + 1] - p[:, j])
            track[:, i, :3, :3] = swing @ base[:, i, :3, :3]
            track[:, i, :3, 3] = p[:, j] - track[:, i, :3, :3] @ sk.rest[i]
    return track, drivers, points
