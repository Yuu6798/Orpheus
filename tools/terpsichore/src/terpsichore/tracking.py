"""Fuse native and mirrored detections from a single camera using two-way optical flow."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solveh_banded
from scipy.ndimage import maximum_filter1d, median_filter

from .kinematics import blur, norm
from .motion import MAX_FRAMES, numeric, require

# Guide, prior, detector, speed and curvature scales in a 540-pixel-wide reference plane.
WEIGHTS = {
    "wrist": (2.5, 12, 11, 0.69, 1.7),
    "ankle": (2.4, 8, 6, 0.55, 1.13),
    "knee": (3.7, 12, 5.5, 0.73, 1.06),
    "elbow": (6.8, 16, 9, 1.15, 1.38),
    "eyes": (2.25, 11, 8, 0.57, 0.81),
    "torso": (7, 12, 4, 0.75, 0.77),
}
PATCH = np.array([[0, 0], [5, 0], [-5, 0], [0, 5], [0, -5], [4, -4], [-4, 4], [4, 4], [-4, -4]])


def sample(field, direction, points):
    """Bilinear interpolation at the centres of 4 by 4 image cells. Flow unit is 1/32 pixel."""
    h, w = field.shape[2:4]
    uv = np.clip((points - 1.5) * 0.25, 0, [w - 1.01, h - 1.01])
    cell = uv.astype(int)
    x, y = np.moveaxis(cell, -1, 0)
    dx, dy = np.moveaxis(uv - cell, -1, 0)
    frames = np.arange(len(points)).reshape((-1,) + (1,) * (x.ndim - 1))

    def value(u, v):
        return field[frames, direction, y + v, x + u].astype(float) / 32

    return (1 - dx)[..., None] * ((1 - dy)[..., None] * value(0, 0) + dy[..., None] * value(0, 1)) + dx[
        ..., None
    ] * ((1 - dy)[..., None] * value(1, 0) + dy[..., None] * value(1, 1))


def velocity(field, path, scale):
    before = (path[:-1, None] + PATCH) * scale
    after = (path[1:, None] + PATCH) * scale
    f, b = sample(field, 0, before), sample(field, 1, after)
    error = (
        np.concatenate([norm(f + sample(field, 1, before + f)), norm(b + sample(field, 0, after + b))], axis=1)
        / scale
    )
    v = np.concatenate([f, -b], axis=1) / scale
    centre = np.median(v, axis=1)
    spread = norm(v - centre[:, None])
    weights = 1 / (1 + (error / 1.6) ** 2 + (spread / (1.6 + 0.085 * norm(centre)[:, None])) ** 2)
    return np.average(v, axis=1, weights=np.broadcast_to(weights[..., None], v.shape)), weights.mean(axis=1)


def solve_track(position, precision, acceleration, movement, support):
    """Solve the banded normal equations of the position, velocity and curvature terms."""
    diagonals = np.zeros((3, len(position)))
    main, first, second = diagonals
    main[:] = precision
    rhs = precision[:, None] * position
    main[:-1] += support
    main[1:] += support
    first[:-1] -= support
    rhs[:-1] -= support[:, None] * movement
    rhs[1:] += support[:, None] * movement
    main[:-2] += acceleration
    main[1:-1] += 4 * acceleration
    main[2:] += acceleration
    first[:-2] -= 2 * acceleration
    first[1:-1] -= 2 * acceleration
    second[:-2] += acceleration
    return solveh_banded(diagonals, rhs, lower=True)


def track(field, detector, confidence, guide, keys, kind, scale):
    direct, prior, noise, motion, curvature = WEIGHTS[kind]
    speed = norm(np.gradient(guide, axis=0))
    weight = 1 / (prior + 0.31 * speed) ** 2
    weight[keys] += 1 / direct**2
    path = guide.copy()
    if kind == "torso":
        path = blur(median_filter(path, (5, 1), mode="nearest"), 1.75)
        weight[:] = 0.0025
    smooth = maximum_filter1d(blur(speed, 1.6), 5)
    acceleration = 1 / (curvature + 0.115 * smooth[1:-1]) ** 2
    for _ in range(4):
        movement, reliability = velocity(field, path, scale)
        wd = 1 / noise**2 * np.minimum(1.0, 1.72 * confidence) / (1 + (norm(detector - path) / 13) ** 2)
        if kind in ("wrist", "elbow", "ankle", "eyes"):
            wd *= 1 / (1 + (norm(detector - guide) / (17 + 0.27 * speed)) ** 2)
        w = weight + wd
        position = (guide * weight[:, None] + detector * wd[:, None]) / w[:, None]
        error = norm(np.diff(path, axis=0) - movement)
        support = (
            reliability**1.35
            / (motion + 0.036 * norm(movement)) ** 2
            / (1 + (error / (3.2 + 0.5 * speed[:-1])) ** 2)
        )
        if kind in ("wrist", "elbow"):
            support *= 1 / (1 + (norm(path[:-1] - guide[:-1]) / 14) ** 2)
        path = solve_track(position, w, acceleration, movement, support)
    return path, np.r_[reliability[0], reliability]


def guide_curve(values, n, minimum):
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < minimum + 1 or not np.isfinite(values).all():
        raise ValueError("invalid guide table")
    keys = values[:, 0]
    if np.any(keys != keys.astype(int)) or keys[0] < 0 or keys[-1] >= n or np.any(np.diff(keys) <= 0):
        raise ValueError("guide indices must be strictly increasing, zero-based and in the take")
    curve = PchipInterpolator(keys, values[:, 1:])(np.arange(n).clip(keys[0], keys[-1]))
    return keys.astype(int), curve


def fuse(detections, field, guides, pixels):
    """COCO order. All four passes must already use the same screen coordinates."""
    require(detections, "raw", "full")
    n = detections["raw"].shape[1]
    w, h = pixels
    if not 3 <= n <= MAX_FRAMES or min(pixels) < 8 or w % 4 or h % 4:
        raise ValueError("invalid tracking dimensions")
    if field.shape != (n - 1, 2, h // 4, w // 4, 2) or field.dtype != np.int16:
        raise ValueError("expected forward and backward int16 flow on a quarter-resolution grid")
    raw = numeric(detections, "raw", (4, n, 17, 4))
    full = numeric(detections, "full", (2, n, 133, 4))
    if not np.array_equal(raw[2:], full[:, :, :17]):
        raise ValueError("inconsistent whole-body detections")
    if set(guides) - {"upper", "lower", "body", "boxes", "confidence", "bias"}:
        raise ValueError("unknown tracking control")
    scale = w / 540
    observed = raw.transpose(1, 0, 2, 3)
    xy = observed[..., :2].astype(float)
    if "bias" in guides:
        xy += numeric(guides, "bias", (4, 17, 2))
    score = observed[..., 3]
    centre = np.median(xy, axis=1)
    reliability = np.clip((score - 0.25) / 0.55, 0, 1) / (1 + (norm(xy - centre[:, None]) / (18 * scale)) ** 2)
    points = np.average(xy, axis=1, weights=np.repeat((reliability + 0.01)[..., None], 2, axis=-1))
    confidence = reliability.mean(1)
    gain = numeric(guides, "confidence", (n, 17)) if "confidence" in guides else np.ones((n, 17))
    if np.min(gain) < 0 or np.max(gain) > 1:
        raise ValueError("confidence multipliers must be in [0,1]")
    controls, auxiliary = {}, {}
    for key, name, indices in [
        ("upper", "up", (10, 9, 8, 7)),
        ("lower", "low", (16, 15, 14, 13)),
        ("body", "body", (0,)),
    ]:
        if key in guides:
            keys, dense = guide_curve(guides[key], n, 2 * len(indices))
            auxiliary[name] = dense
            for i, j in enumerate(indices):
                controls[j] = (keys, dense[:, i * 2 : i * 2 + 2] / scale)
    path = np.zeros_like(points)
    quality = np.zeros(points.shape[:2])
    kinds = {
        0: "eyes",
        7: "elbow",
        8: "elbow",
        9: "wrist",
        10: "wrist",
        13: "knee",
        14: "knee",
        15: "ankle",
        16: "ankle",
    }
    for j in range(17):
        det, conf = points[:, j] / scale, confidence[:, j]
        if j == 0:
            det = points[:, 1:3].mean(1) / scale
            conf = confidence[:, 1:3].mean(1)
        if 1 <= j < 5:
            path[:, j] = blur(median_filter(det, (5, 1), mode="nearest"), 2.1)
            continue
        if j in controls:
            keys, base = controls[j]
        else:
            keys, base = [], blur(median_filter(det, (5, 1), mode="nearest"), 2)
        path[:, j], quality[:, j] = track(
            field, det, np.maximum(0.01, conf) * gain[:, j], base, keys, kinds.get(j, "torso"), scale
        )
    return dict(
        xy=path * scale,
        quality=quality,
        net=points,
        net_conf=confidence,
        z=observed[:, 2:, :, 2].mean(1),
        raw=raw,
        full=full,
        trial=np.array(False),
        **auxiliary,
    )
