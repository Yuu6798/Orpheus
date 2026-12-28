"""Reviewed landmarks supply the sparse exposure sheet. No detector or media dependency."""

import numpy as np

from ..io import atomic_json, read_json, sha256
from ..validate import require
from .pose_pnp import scalar, solve_anchored_pose, template


def load(path, source, spans):
    if path is None:
        return None
    digest = sha256(path)
    doc = read_json(path, finite_floats=True)
    require(
        isinstance(doc, dict) and sha256(path) == digest and doc.get("source_sha256") == source["source_sha256"],
        "指定した関節表と動画の SHA-256 が一致しません",
    )
    rows = doc.get("anchors")
    require(
        isinstance(rows, list) and all(isinstance(k, dict) and type(k.get("frame")) is int for k in rows),
        "anchors にキメのコマを指定してください",
    )
    frames = [r["frame"] for r in rows]
    require(
        frames and frames == sorted(set(frames)) and 0 <= frames[0] <= frames[-1] < source["total_frames"],
        "キメの番号は動画内の昇順にしてください",
    )
    grouped = []
    cursor = 0
    for first, last in spans:
        selected = []
        while cursor < len(rows) and rows[cursor]["frame"] <= last:
            selected.append(rows[cursor])
            cursor += 1
        require(1 <= len(selected) <= 3, f"区間 {first}〜{last} のキメを1〜3枚にしてください")
        grouped.append(selected)
    return {"height_m": scalar(doc.get("height_m", 1.65), 0.3, 4, "height_m"), "sha256": digest}, grouped


def _performance(mark):
    data = {}
    for key in ("head_yaw_deg", "head_pitch_deg", "body_yaw_deg"):
        if key in mark:
            data[key] = scalar(mark[key], -180, 180, key)
    for key in ("face_height_ratio", "blink", "mouth_open"):
        if key in mark:
            data[key] = scalar(mark[key], 0, 1, key)
    if "expression" in mark:
        label = mark["expression"]
        require(isinstance(label, str) and label.isprintable() and 0 < len(label) <= 64, "表情名が不正です")
        data["expression"] = label
    feet = mark.get("contacts", [])
    require(
        isinstance(feet, list) and all(f in ("R", "L") for f in feet) and len(set(feet)) == len(feet),
        "接地足は R または L を指定してください",
    )
    data["contacts"] = feet
    return data


def _portrait_view(keys, cameras):
    """Check all sight lines between anchors, including the eased camera translation."""
    times = [k["frame"] for k in keys]
    frames = [cam["T"] - 1 for cam in cameras]

    def angle(name):
        return np.interp(frames, times, [k.get(name, 0) for k in keys])

    # The source head is the best available center until the new artwork is built.
    # Aether checks the final center after placement and breathing.
    total = angle("head_yaw_deg") + angle("body_yaw_deg")
    if np.any(np.abs(total) > 15):
        return False
    yaw = np.deg2rad(total)
    pitch = np.deg2rad(angle("head_pitch_deg"))
    eye = np.array([cam["matrix"] for cam in cameras])[:, :3, 3]
    x, y, z = (np.array([cam["dancer"] for cam in cameras]) - eye).T
    right = np.cos(yaw) * x + np.sin(yaw) * y
    flat = -np.sin(yaw) * x + np.cos(yaw) * y
    front = np.cos(pitch) * flat + np.sin(pitch) * z
    up = -np.sin(pitch) * flat + np.cos(pitch) * z
    limit = np.deg2rad(15) + 1e-8
    return bool(
        np.all(
            (front > 0)
            & (np.abs(np.arctan2(right, front)) <= limit)
            & (np.abs(np.arctan2(up, np.hypot(right, front))) <= limit)
        )
    )


def _mode(keys, cameras):
    if any(k["foreshortening"] for k in keys):
        return "foreshortened_3d"
    close = all(
        k.get("face_height_ratio", 0) >= 0.45
        and abs(k.get("head_yaw_deg", 180)) <= 15
        and abs(k.get("head_pitch_deg", 0)) <= 15
        for k in keys
    )
    angles = [[k["camera"][a] for k in keys] for a in ("yaw_deg", "pitch_deg", "roll_deg")]
    angles.append([k.get("body_yaw_deg", 0) for k in keys])
    if (
        close
        and all(np.ptp(np.unwrap(row, period=360)) <= 15 + 1e-7 for row in angles)
        and _portrait_view(keys, cameras)
    ):
        return "closeup_25d"
    return "full_3d"


def _cameras(shot, poses, head, res):
    from scipy.spatial.transform import Rotation, Slerp

    first, last = shot["frame_range"]
    keys = shot["key_anchors"]
    times = np.array([k["frame"] for k in keys])
    cameras = [k["camera"] for k in keys]
    matrices = np.array([c["matrix"] for c in cameras])
    rotations = Rotation.from_matrix(matrices[:, :3, :3])
    slerp = Slerp(times, rotations) if len(keys) > 1 else None
    for frame in range(first, last + 1):
        t = int(np.clip(frame, times[0], times[-1]))
        right = min(int(np.searchsorted(times, t)), len(times) - 1)
        left = max(0, right - 1)
        u = float((t - times[left]) / max(1, times[right] - times[left]))
        u = u * u * (3 - 2 * u)
        if t == times[right]:
            matrix = matrices[right].copy()
        else:
            matrix = matrices[left] * (1 - u) + matrices[right] * u
            assert slerp is not None
            matrix[:3, :3] = slerp(times[left] + (times[right] - times[left]) * u).as_matrix()
        focal, distance = [
            cameras[left][name] * (1 - u) + cameras[right][name] * u for name in ("focal_px", "distance_m")
        ]
        dancer = poses[left][head] * (1 - u) + poses[right][head] * u
        yield {
            "T": frame + 1,
            "matrix": matrix.tolist(),
            "focal_px": focal,
            "principal_px": [v / 2 for v in res],
            "lens_mm": 24 * focal / res[1],
            "distance_m": distance,
            "dancer": dancer.tolist(),
            "x_shot_id": shot["shot_id"],
        }


def fit(root, record, marks):
    info, groups = marks
    record["landmarks"] = info
    source = record["source_provenance"]
    res = source["resolution"]
    neutral = template(info["height_m"])
    head = list(neutral).index("Head")
    poses, confidence, frames = [], [], []
    for shot, group in zip(record["shots"], groups, strict=True):
        for key, mark in zip(shot["key_anchors"], group, strict=True):
            metrics, pose, weights = solve_anchored_pose(mark, res, info["height_m"])
            key.update(metrics, **_performance(mark))
            poses.append(pose)
            confidence.append(weights)
        shot["mode_basis"] = "reviewed_landmarks"
        track = list(_cameras(shot, poses[-len(group) :], head, res))
        shot["render_mode"] = _mode(shot["key_anchors"], track)
        frames.extend(track)
    cameras = root / "cameras.json"
    payload = {
        "schema_version": "model3d-cameras/0.1",
        "unit": "m",
        "resolution": res,
        "sensor_height_mm": 24.0,
        "fps": source["fps"],
        "frames": frames,
        "x_ledger": {"accepted": False},
    }
    atomic_json(cameras, payload)
    record["cameras_sha256"] = sha256(cameras)
    return dict(
        joint_names=np.array(list(neutral)),
        rest_m=np.asarray(list(neutral.values()), dtype="<f8"),
        joints_m=np.asarray(poses, dtype="<f8"),
        confidence=np.asarray(confidence, dtype="<f8"),
    )
