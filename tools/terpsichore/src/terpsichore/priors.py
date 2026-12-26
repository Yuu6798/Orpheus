"""Weak frontal priors for a stationary camera and optional per-take numerical constraints."""

import numpy as np
from scipy.ndimage import label

from .kinematics import blur, norm
from .motion import number, numeric


def pair(points, first):
    """COCO left/right to the skeleton's right/left order."""
    return np.stack([points[:, first + 1], points[:, first]], axis=1)


def floor_depth(camera, image_y, height):
    tilt = (camera.horizon - (camera.pixels[1] - 1) * 0.5) / camera.focal
    cos = (1 + tilt * tilt) ** -0.5
    drop = camera.height - height
    return (
        camera.focal * drop / (np.maximum(1.0, image_y - camera.horizon) * cos**2) + drop * tilt - camera.distance
    )


def contact_groups(candidates, minimum):
    ids = np.zeros_like(candidates, dtype=int)
    for side in range(2):
        groups, count = label(candidates[:, side])
        size = np.bincount(groups, minlength=count + 1)
        ids[:, side] = np.where(size[groups] >= minimum, groups, 0)
    return ids


def defaults(xy, body, camera, fps):
    """A regularization starting point. Single-view depth, contacts and directions remain ambiguous."""
    n = len(xy)
    hip = xy[:, 11:13].mean(1)
    shoulder = xy[:, 5:7].mean(1)
    scale = camera.pixels[0] / 540
    # In the absence of a specific guide assume a frontal subject, looking towards -Y.
    trunk = hip - shoulder
    roll = blur(np.arctan2(-trunk[:, 0], np.maximum(25 * scale, trunk[:, 1])), 2.7)
    angle = np.zeros((n, 9))
    angle[:, 3] = roll
    angle[:, 5] = 0.6 * roll
    angle[:, 7] = roll
    depth = blur(camera.focal * body.trunk / np.maximum(norm(trunk), 10 * scale) - camera.distance, 4)
    depth = np.clip(depth, -0.45 * camera.distance, 0.65 * camera.distance)
    feet = pair(xy, 15)
    z0 = body.ankle_height
    ground = floor_depth(camera, feet[..., 1], z0)
    depth_foot = np.clip(ground, depth[:, None] - 0.32, depth[:, None] + 0.32)
    sample = camera.inverse(feet, depth_foot)
    speed = norm(np.gradient(feet, axis=0)) * float(fps) / scale
    stable = (speed < 34) & (abs(sample[..., 2] - z0) < 0.035) & (feet[..., 1] > camera.horizon)
    stamps = contact_groups(stable, max(2, round(float(fps) / 12)))
    for side in range(2):
        for group in np.unique(stamps[:, side]):
            if group > 0:
                ix = stamps[:, side] == group
                sample[ix, side] = np.median(sample[ix, side], axis=0)
    contact = blur((stamps > 0).astype(float), 1.4)
    height = np.maximum(z0, blur(sample[..., 2], 1.4))
    height[stamps > 0] = z0
    sigma_z = np.where(stamps > 0, 0.00055, 0.020)
    wrist = pair(xy, 9)
    lift = 0.026 * np.clip((shoulder[:, 1:2] - wrist[..., 1] + 38 * scale) / (148 * scale), 0, 1)
    sigma = np.tile([6, 6, 6.7, 6.7, 4.6, 4.6, 3.05, 3.05, 5.2, 5.3, 5.4], (n, 1)) * scale
    return {
        "angles": angle,
        "root_depth": depth,
        "shoulder_lift": blur(lift, 2.5),
        "shoulder_forward": np.zeros((n, 2)),
        "shoulder_radius": np.array(body.sternum + body.collar),
        "foot": np.zeros((n, 2, 2)),
        "height": height,
        "height_sigma": sigma_z,
        "stamps": stamps,
        "contact": contact,
        "anchors": sample,
        "foot_depth": blur(depth_foot, 2),
        "lift_cm": (height - z0) * 100,
        "knee_yaw": np.tile(np.deg2rad([-6.0, 8.0]), (n, 1)),
        "image_sigma": sigma,
        "toe_weight": np.zeros(n),
        "knee_weight": np.zeros(n),
        "pivot_weight": np.zeros(n),
        "accel_weight": np.zeros(n),
        "pivot_side": np.array(0),
        "wrist_sigma": np.full((n, 2), 2.45 * scale),
        "elbow_sigma": np.full((n, 2), 6.6 * scale),
        "wrist_forward": np.full((n, 2), 0.16),
        "elbow_forward": np.full((n, 2), 0.065),
        "touch_weight": np.zeros(n),
        "touch_depth": np.zeros((2, 2)),
        "touch_offset": np.zeros((4, 3)),
        "touch_sigma": np.full((4, 3), 0.05),
    }


def discontinuities(xy, fps, image_width):
    """Look for abrupt changes of image velocity, independent of optical flow."""
    # At a width of 540 px allow a 4 px noise floor plus the displacement
    # expected under acceleration. This is a heuristic in the image plane.
    threshold = image_width / 540 * (4 + 6 * (60 / float(fps)) ** 2)
    jump = norm(np.diff(xy, n=2, axis=0))
    gate = np.zeros(xy.shape[:2])
    gate[1:-1] = np.clip((jump - threshold) / threshold, 0, 1)
    return gate


def manual_visibility(marks, quality):
    """An explicit mask survives a re-solve even when a hidden trajectory looks smooth."""
    if "manual_visibility" not in marks:
        return None
    state = numeric(marks, "manual_visibility", quality.shape, integral=True)
    if (
        not np.isin(state, (-1, 0, 1)).all()
        or np.any(state[:, 1:5])
        or np.any(quality[state == -1] != 0)
        or np.any(quality[state == 1] != 1)
    ):
        raise ValueError("manual_visibility must agree with the fitted landmark weights")
    return state


def observations(xy, quality, weight, fps, *, mode="flow", image_width=540, visibility=None):
    """Limit the leverage of inconsistent two-way flow, including on seeds and motion priors."""
    if not weight:
        return xy, None
    if quality.min() < 0 or quality.max() > 1:
        raise ValueError("quality must be in [0,1]")
    # Confidence in flow is not a visibility probability. Keep a finite data term
    # even when the entire track is weak and there are no neighbours to bridge.
    reliability = 1 - weight * (1 - quality.astype(float))
    cleaned = xy.astype(float, copy=True)
    gate = discontinuities(cleaned, fps, image_width) if mode == "discontinuity" else None
    for j in (0, *range(5, 17)):
        good = np.flatnonzero(quality[:, j] >= 0.5)
        weak = np.flatnonzero(quality[:, j] < 0.5)
        if len(good) < 2 or not len(weak):
            continue
        # Avoid holding the first/last sample or inventing long straight paths.
        weak = weak[(weak > good[0]) & (weak < good[-1])]
        right = np.searchsorted(good, weak)
        short = good[right] - good[right - 1] - 1 <= float(fps) / 4
        weak, right = weak[short], right[short]
        if gate is not None:
            # A smooth fast swing can have low flow consistency throughout.
            # Bridge a short excursion only when both boundaries show a break.
            a, b = good[right - 1], good[right]
            entry = np.maximum(gate[a, j], gate[a + 1, j])
            exit_ = np.maximum(gate[b - 1, j], gate[b, j])
            gate[weak, j] = np.minimum(entry, exit_)
        # A short bridge is a useful but weaker constraint than direct tracking.
        # Give it half the precision scale of the two bracketing observations.
        support = np.minimum(quality[good[right], j], quality[good[right - 1], j])
        reliability[weak, j] = np.maximum(reliability[weak, j], 0.5 * support)
        for k in range(2):
            track = cleaned[:, j, k]
            bridge = np.interp(weak, good, track[good])
            track[weak] += weight * (1 - 2 * quality[weak, j]) * (bridge - track[weak])
    precision = 0.1 + 0.9 * reliability
    if gate is not None:
        if visibility is not None:
            # An operator's explicit exclusion takes priority over the detector's continuity heuristic.
            gate[visibility == -1] = 1
        cleaned = xy + gate[..., None] * (cleaned - xy)
        precision = 1 - gate * (1 - precision)
    return cleaned, precision


GOAL_KEYS = {"goal_indices", "goals", "goal_weight", "goal_sigma"}


def _apply_goal_overrides(overrides, tracks, n):
    if not GOAL_KEYS.intersection(overrides):
        return
    if not GOAL_KEYS.issubset(overrides):
        raise ValueError("incomplete solve goals")
    m = len(overrides["goal_indices"])
    idx = numeric(overrides, "goal_indices", (m,), integral=True)
    # Ordered feature slots are pelvis xyz, shoulder centre xyz, 9 angles,
    # both knees xyz, both ankles xyz and the chosen ball of the foot xy.
    if not 1 <= m <= 64 or np.any((idx < 0) | (idx >= 29)):
        raise ValueError("unknown solve goal feature")
    tracks["goal_indices"] = idx
    for k in ("goals", "goal_weight", "goal_sigma"):
        tracks[k] = numeric(overrides, k, (n, m))
    if np.any(tracks["goal_sigma"] <= 0) or np.any(tracks["goal_weight"] < 0):
        raise ValueError("invalid goal precision")


def prepare(xy, body, camera, fps, overrides, *, precision=None):
    tracks = defaults(xy, body, camera, fps)
    shoulders = None
    if precision is not None:
        # Match the columns in bodyfit.solve_body. Explicit per-track sigmas below win.
        hips, shoulders, knees, ankles = (pair(precision, i) for i in (11, 5, 13, 15))
        tracks["image_sigma"] /= np.column_stack(
            (hips, shoulders, knees, ankles, precision[:, 0], hips.min(1), shoulders.min(1))
        )
        tracks["elbow_sigma"] /= pair(precision, 7)
        tracks["wrist_sigma"] /= pair(precision, 9)
    n = len(xy)
    extra = set(overrides) - set(tracks) - GOAL_KEYS - {"initial_body", "initial_arms"}
    if extra:
        raise ValueError(f"unknown solve priors: {sorted(extra)}")
    for key, value in tracks.items():
        if key in overrides:
            tracks[key] = numeric(overrides, key, value.shape, integral=key in ("stamps", "pivot_side"))
        a = tracks[key]
        if key.endswith("_sigma") and np.min(a) <= 0:
            raise ValueError(f"{key} must be positive")
        if (key.endswith("_weight") or key == "contact") and (np.min(a) < 0 or np.max(a) > 1):
            raise ValueError(f"{key} outside [0,1]")
    number(float(tracks["shoulder_radius"]), "shoulder_radius", 0.01, 1.0)
    if int(tracks["pivot_side"]) not in (0, 1) or np.min(tracks["stamps"]) < 0:
        raise ValueError("invalid contact side or stamp")
    for key, width in [("initial_body", 20), ("initial_arms", 16)]:
        if key in overrides:
            tracks[key] = numeric(overrides, key, (n, width))
    _apply_goal_overrides(overrides, tracks, n)
    if shoulders is not None:
        tracks["arm_shoulder_sigma"] = 10.6 * (camera.pixels[0] / 540) / shoulders
    return tracks
