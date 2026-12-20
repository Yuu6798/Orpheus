"""Optional, fixed-pose camera suggestions for the actual edit, never an automatic reframe."""

from dataclasses import replace

import numpy as np

from .motion import DIGITS, MAX_FRAMES, SIDES, number


def validate(options, camera):
    expected = {"margin_px", "threshold_px", "offset_frames", "shots"}
    if not isinstance(options, dict) or set(options) != expected:
        raise ValueError("invalid framing settings")
    number(options["margin_px"], "margin_px", 0, (min(camera.pixels) - 1) / 2)
    number(options["threshold_px"], "threshold_px", 0, 65536)
    start, shots = options["offset_frames"], options["shots"]
    if type(start) is not int or start < 0 or not isinstance(shots, list) or not shots:
        raise ValueError("invalid framing offset or shots")
    seen = set()
    for shot in shots:
        if not isinstance(shot, dict) or set(shot) != {"id", "frames"}:
            raise ValueError("invalid framing shot")
        key, count = shot["id"], shot["frames"]
        if not isinstance(key, str) or not key.strip() or key in seen or type(count) is not int or count < 1:
            raise ValueError("invalid framing shot id or duration")
        seen.add(key)
        start += count
        if start > MAX_FRAMES:
            raise ValueError("framing shots exceed the maximum frame count")


def _fit(points, camera, margin, threshold):
    try:
        xy, depth = camera.project_with_depth(points)
    except ValueError:
        return {"unavailable": "projection_plane"}
    if not np.isfinite(xy).all() or not np.isfinite(depth).all():
        return {"unavailable": "projection_plane"}
    edge = np.asarray(camera.pixels) - 0.5
    outside = np.any((xy < -0.5) | (xy >= edge), axis=(1, 2))
    signed = float(max((-0.5 - xy).max(), (xy - edge).max()))
    unsafe = np.any((xy < -0.5 + margin) | (xy >= edge - margin), axis=(1, 2))
    row = {
        "outside_frames": int(outside.sum()), "max_overflow_px": max(0.0, signed),
        "unsafe_frames": int(unsafe.sum()), "max_excess_px": max(0.0, signed + margin),
    }
    # Trigger against the requested safe area, including when a sleeve could extend
    # past a joint that is still just inside the image. The upper edge is open.
    if not row["unsafe_frames"] or (threshold and row["max_excess_px"] <= threshold):
        return row

    def excess(origin):
        # A tiny reserve keeps the right and bottom pixel edges open after reprojection.
        low, high = -0.5 + margin + 1e-5, edge - margin - 1e-5
        point = np.array([camera.center, origin])
        if not np.all((low < point) & (point < high)):
            return None
        return np.maximum((xy - point) / (high - point), (point - xy) / (point - low)).max(axis=2)

    def fits(candidate):
        new = candidate.project(points)
        return bool(np.all((new >= -0.5 + margin) & (new < edge - margin)))

    # Keep tilt fixed. Reducing focal length scales offsets about the principal point,
    # including the horizon's displacement from the vertical midpoint.
    middle = (camera.pixels[1] - 1) / 2
    factors = excess(middle)
    if factors is not None:
        scale = 1 / float(factors.max())
        focal = camera.focal * scale
        horizon = middle + (camera.horizon - middle) * scale
        if focal > 0 and fits(replace(camera, focal=focal, horizon=horizon)):
            row["zoom_out"] = {"focal_px": focal, "horizon_px": horizon, "percent": 100 * (1 - scale)}

    # Holding the lens fixed instead scales each joint around the vanishing point
    # by depth / (depth + extra). Different joints can have different depths.
    factors = excess(camera.horizon)
    if factors is not None:
        extra = float(np.max(depth * (factors - 1)))
        distance = camera.distance + extra
        if np.isfinite(distance) and fits(replace(camera, distance=distance)):
            row["move_back"] = {"distance_m": distance, "extra_m": extra}
    if "move_back" not in row and "zoom_out" not in row:
        row["unavailable"] = "recenter"
    return row


def _needs_review(row):
    return any(k in row for k in ("unavailable", "zoom_out", "move_back"))


def advise(options, camera, target):
    """Use the saved target precision. Exclude the padded beats before and after the edit."""
    first = options["offset_frames"]
    shots = options["shots"]
    stop = first + sum(s["frames"] for s in shots)
    if stop > len(target["points"]):
        raise ValueError("framing shots exceed the generated take")
    names = target["names"].tolist()
    arm = ["UpperArm", "Forearm", "Hand", *(f"{d}{i}" for d in DIGITS for i in (1, 2))]
    indices = [names.index(f"{joint}.{side}") for joint in arm for side in SIDES]
    points = target["points"][first:stop, indices].astype(float)
    margin, threshold = options["margin_px"], options["threshold_px"]
    entire = _fit(points, camera, margin, threshold)
    affected = []
    if _needs_review(entire):
        start = 0
        for shot in shots:
            end = start + shot["frames"]
            row = _fit(points[start:end], camera, margin, threshold)
            if _needs_review(row):
                affected.append({"id": shot["id"], **row})
            start = end
    return {
        "scope": "target_arm_joint_centres", "applied": False, "take_frames": [first, stop],
        "threshold_px": threshold, "margin_px": margin, "whole_edit": entire, "shots": affected,
    }
