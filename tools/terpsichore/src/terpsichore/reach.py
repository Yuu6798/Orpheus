"""Opt-in clavicle, elbow and wrist fit with rig-specific clearance guides."""

import numpy as np

from .armfit import segment_distance
from .motion import DIGITS, SIDES, mv, number
from .temporal import columns, optimize
from .wrist import sightline


def _dot(a, b):
    # Always xyz here. Avoid a reduction over many short vectors in the fitting loop.
    p = a * b
    return p[..., 0] + p[..., 1] + p[..., 2]


def _norm(a):
    return np.sqrt(_dot(a, a))


def _unit(a):
    return a / np.maximum(_norm(a)[..., None], 1e-9)


def guides(profile, chest, rotation):
    """Centres are offsets from Chest in rest axes. Radii already include sleeve allowance."""
    data = profile.get("arm_clearance", {})
    if not isinstance(data, dict) or set(data) - {"chest_spheres", "upper_start", "hand_radius_m"}:
        raise ValueError("invalid arm_clearance fields")
    raw = data.get("chest_spheres", [])
    if not isinstance(raw, list) or len(raw) > 16:
        raise ValueError("expected at most 16 chest_spheres")
    for row in raw:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("expected chest_spheres of [x,y,z,radius] in metres")
        for v in row[:3]:
            number(v, "sphere offset", -2, 2)
        number(row[3], "sphere radius", 0.0001, 1)
    start = number(data.get("upper_start", 0), "upper_start", 0, 1)
    radius = number(data.get("hand_radius_m", 0), "hand_radius_m", 0, 0.2)
    if "arm_clearance" in profile and not (raw or radius):
        raise ValueError("arm_clearance requires chest_spheres or hand_radius_m")
    if not raw and "upper_start" in data:
        raise ValueError("upper_start requires chest_spheres")
    local = np.array(raw, float).reshape(-1, 4)
    centres = chest[:, None] + mv(rotation[:, None], local[:, :3])
    return centres, local[:, 3], start, radius


def _arm_gaps(shoulders, elbows, wrists, guides):
    centres, radii, start, _ = guides
    gaps = {}
    if len(radii):
        arm = shoulders + start * (elbows - shoulders)
        for part, a, b in (("upper", arm, elbows), ("lower", elbows, wrists)):
            gaps[part] = segment_distance(centres[:, None], a[:, :, None], b[:, :, None]) - radii
    return gaps


def _hand_gaps(a, b, radius):
    return _norm(a[:, :, None] - b[:, None, :]) - 2 * radius


def clearance_report(at, guides):
    def pair(bone):
        return np.stack([at(f"{bone}.{s}") for s in SIDES], axis=1)

    gaps = _arm_gaps(pair("UpperArm"), pair("Forearm"), pair("Hand"), guides)
    if guides[3]:
        fingers = np.stack([pair(f"{d}2") for d in DIGITS], axis=2)
        gaps["hands"] = _hand_gaps(fingers[:, 0], fingers[:, 1], guides[3])
    return {
        key: {"minimum_gap_mm": float(gap.min() * 1000),
              "negative_frames": int(np.count_nonzero(gap.reshape(len(gap), -1).min(axis=1) < 0))}
        for key, gap in gaps.items()
    }


def framing(camera, at):
    """Count joint centres outside pixel edges, without changing the supplied camera."""
    def measure(names):
        xyz = np.stack([at(f"{name}.{side}") for name in names for side in SIDES], axis=1)
        try:
            xy = camera.project(xyz)
        except ValueError:
            return {"unavailable": "projection_plane"}
        # Camera coordinates are pixel centres. Pixel 0 spans [-0.5, 0.5).
        right = np.asarray(camera.pixels) - 0.5
        outside = np.any((xy < -0.5) | (xy >= right), axis=(1, 2))
        indices = np.flatnonzero(outside)
        return {
            "outside_frames": len(indices),
            "first_frame": int(indices[0]) + 1 if len(indices) else None,
            "max_overflow_px": float(max(0, (-0.5 - xy).max(), (xy - right).max())),
        }

    return {"wrists": measure(["Hand"]), "fingers": measure([f"{d}{i}" for d in DIGITS for i in (1, 2)])}


def _carry(old, new, offsets):
    """Shortest arc swing of second finger joints. The lower arm can turn at most 45 degrees."""
    axis = np.cross(old, new)[:, :, None]
    cross = np.cross(axis, offsets)
    return offsets + cross + np.cross(axis, cross) / (1 + _dot(old, new))[:, :, None, None]


def _penalty(gap):
    # Resist contact starting 3 mm before the surface. The remaining signed
    # distance is measured again after manual edits.
    return np.minimum(0, gap - 0.003) / 0.00075


def _paired_differences(parts, radius, x, values, epsilon):
    """Perturb matching axes together. Only finger distances couple the two arms."""
    n, width = x.shape
    stride = width // 2
    jac = [np.zeros((*v.shape, width)) for v in values]
    tips = parts(x)[1] if radius else None

    def block(k, start, both, axis):
        # Every term in this block depends only on the parameters of its own side.
        size = both.size // (2 * n)
        stop = start + 2 * size
        diff = (both.reshape(n, -1) - values[k][:, start:stop]) / epsilon
        jac[k][:, start:start + size, axis] = diff[:, :size]
        jac[k][:, start + size:stop, axis + stride] = diff[:, size:]
        return stop

    for j in range(stride):
        perturbed = x.copy()
        perturbed[:, j::stride] += epsilon
        local, moved, velocity, curvature = parts(perturbed)
        pos = 0
        for term in local:
            pos = block(0, pos, term, j)
        if tips is not None:
            # Use the unperturbed opposite hand for each derivative.
            for side, (a, b) in enumerate(((moved[:, 0], tips[:, 1]), (tips[:, 0], moved[:, 1]))):
                test = _penalty(_hand_gaps(a, b, radius)).reshape(n, -1)
                jac[0][:, pos:, j + side * stride] = (test - values[0][:, pos:]) / epsilon
        block(1, 0, velocity, j)
        block(2, 0, curvature, j)
    return jac


def fit(arms, lengths, goals, offsets, guards, fps, limit, camera, loop):
    """Fit both sides together. Fixed link lengths and bounded swings are hard constraints."""
    if np.min(lengths) < 1e-8:
        raise ValueError("assisted alignment requires nonzero clavicle and arm lengths")
    pad = max(2, round(0.25 * fps)) if loop else 0
    indices = np.arange(-pad, len(arms) + pad) % len(arms)
    root, start, upper, lower = np.moveaxis(arms[indices], 2, 0)
    first = np.stack((_unit(start - root), upper, lower), axis=2)
    goals, offsets = goals[indices], offsets[indices]
    guards = (guards[0][indices], *guards[1:])
    hinge = np.cross(upper, lower)
    normal, margin = _unit(hinge), np.minimum(_norm(hinge), 0.05)
    scale = np.array([np.tan(np.deg2rad(limit)), 1, 1])
    prior = np.repeat([0.18, 0.32, 0.32], 3)
    dynamics = np.repeat([1.25, 1, 1], 3)
    if camera is not None:
        _, ray = sightline(goals, camera)

    def rotate(x):
        d = x.reshape(first.shape)
        tangent = d - _dot(first, d)[..., None] * first
        return _unit(first + tangent / np.sqrt(1 + _dot(tangent, tangent) / scale**2)[..., None])

    def parts(x):
        axes = rotate(x)
        shoulder, elbow, wrist = np.moveaxis(
            root[:, :, None] + np.cumsum(axes * lengths[None, :, :, None], axis=2), 2, 0
        )
        error = wrist - goals
        # 3 mm in the image plane. Allow 15 mm along the viewing ray for short arms.
        if camera is not None:
            error = error - 0.8 * _dot(error, ray)[..., None] * ray
        pole = np.minimum(0.0, _dot(np.cross(axes[:, :, 1], axes[:, :, 2]), normal) - margin)
        local = [error / 0.003, x.reshape(len(x), 2, 9) / prior, pole / 0.008]
        tips = wrist[:, :, None] + _carry(lower, axes[:, :, 2], offsets) if guards[3] else None
        local.extend(_penalty(gap) for gap in _arm_gaps(shoulder, elbow, wrist, guards).values())
        # Smooth changes of actual directions. A clipped tangent can be much larger.
        delta = ((axes - first).reshape(len(x), 2, 9) * dynamics).reshape(x.shape)
        step = 60 / fps
        return local, tips, delta / (0.018 * step), delta / (0.003 * step**2)

    def terms(x):
        local, tips, velocity, curvature = parts(x)
        if tips is not None:
            local.append(_penalty(_hand_gaps(tips[:, 0], tips[:, 1], guards[3])))
        return columns(*local), velocity, curvature

    def derivatives(x, values, epsilon):
        return _paired_differences(parts, guards[3], x, values, epsilon)

    solution, _ = optimize(np.zeros((len(root), 18)), terms, 16, np.full(18, 0.25), derivatives=derivatives)
    return rotate(solution)[pad : len(root) - pad]
