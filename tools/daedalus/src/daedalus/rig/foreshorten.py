"""Shot-local endpoint exaggeration for the render rig, after physics and before Jacobian LBS."""

import numpy as np

_ALLOWED = tuple(f"{link}.{side}" for side in ("R", "L") for link in ("Hand", "Foot", "Shin", "Forearm"))


def envelope(keys, frame, fps, *, seconds=0.4):
    """Cosine shoulders. Short overlapping shoulders use one C1 bridge, exact at each key."""
    if not keys or not np.isfinite([frame, fps, seconds]).all() or min(fps, seconds) <= 0:
        raise ValueError("expected non-empty keys and positive finite rate and radius")
    times = [k["frame"] for k in keys]
    if not all(type(t) is int for t in times) or sorted(set(times)) != times:
        raise ValueError("key frames must be strictly increasing integers")
    values = [k.get("foreshortening", {}) for k in keys]
    for row in values:
        if (
            not isinstance(row, dict)
            or not row.keys() <= set(_ALLOWED)
            or any(type(v) not in (int, float) or not 1 <= v <= 12 for v in row.values())
        ):
            raise ValueError("invalid endpoint or scale")
    radius = seconds * fps
    section = int(np.searchsorted(times, frame))
    if section < len(keys) and frame == times[section]:
        return dict(values[section])
    if 0 < section < len(keys) and times[section] - times[section - 1] <= 2 * radius:
        left, right = values[section - 1], values[section]
        mix = (frame - times[section - 1]) / (times[section] - times[section - 1])
    else:
        nearest = min(range(len(keys)), key=lambda i: abs(frame - times[i]))
        mix = abs(frame - times[nearest]) / radius
        if mix >= 1:
            return {}
        left, right = values[nearest], {}
    u = 0.5 * (1 - np.cos(np.pi * mix))
    return {n: float(left.get(n, 1) * (1 - u) + right.get(n, 1) * u) for n in _ALLOWED if n in left or n in right}


def apply(sk, transforms, scales, camera_matrix):
    """Return a copy, with each endpoint subtree dilated in the camera plane at its own pivot.

    Parent exaggeration stops at an explicit distal joint. The intended bend lives
    only in the drawing. Neither the neutral lengths nor any carry state is changed.
    """
    matrix = np.asarray(camera_matrix, float)
    drawn = np.array(transforms, float, copy=True)
    if drawn.shape != (len(sk.names), 4, 4) or matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("expected a posed rig and a camera-to-world matrix")
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6):
        raise ValueError("expected orthonormal camera axes")
    plane = matrix[:3, :2] @ matrix[:3, :2].T
    changes = {}
    for name, amount in scales.items():
        if (
            name not in _ALLOWED
            or name not in sk.names
            or type(amount) not in (int, float)
            or not 1 <= amount <= 12
        ):
            raise ValueError("invalid endpoint or scale")
        i = sk.index(name)
        pivot = drawn[i, :3, :3] @ sk.rest[i] + drawn[i, :3, 3]
        m = np.eye(4)
        m[:3, :3] += (amount - 1) * plane
        m[:3, 3] = pivot - m[:3, :3] @ pivot
        changes[i] = m
    for i, parent in enumerate(sk.parent):
        if i not in changes and parent in changes:
            changes[i] = changes[parent]
        if i in changes:
            drawn[i] = changes[i] @ drawn[i]
    return drawn
