"""Compile camera keys in metres into a model3d-cameras/0.1 track. Z is up."""

import math
from bisect import bisect_right
from pathlib import Path

import numpy as np

from .contract import _file, canonical, keys, load_npz, number, read, relative, shot_id
from .deform import load_poses
from .lighting import unit
from .skin import array

SHOT_SCHEMA = "aether-shot/0.1"
FRAMINGS = {
    "closeup": (0.76, 1.03),
    "bust": (0.58, 1.04),
    "waist": (0.45, 1.04),
    "knee": (0.25, 1.04),
    "full": (0.0, 1.0),
}


def _key(row, floor, height, sensor_h):
    keys(
        row,
        (
            "u",
            "framing",
            "yaw_deg",
            "pitch_deg",
            "lens_mm",
            "margin_top",
            "margin_bottom",
            "target_x_m",
            "target_y_m",
        ),
        "shot key",
    )
    framing = row.get("framing", "full")
    if framing not in FRAMINGS:
        raise ValueError(f"unknown framing: {framing}")
    low, high = FRAMINGS[framing]
    lens = number(row.get("lens_mm", 45), "lens_mm", positive=True)
    pitch = number(row.get("pitch_deg", 0), "pitch_deg", lower=-80, upper=80)
    angle = math.radians(pitch)

    # Solve the two perspective projections on the subject's vertical axis.
    # With pitch, the top and bottom of the subject are at different camera depths.
    def extent(name, sign):
        margin = number(row.get(name, 0.08), name, lower=0, upper=0.4)
        slope = (0.5 - margin) * sensor_h / lens
        denominator = math.cos(angle) + sign * slope * math.sin(angle)
        if denominator <= 0:
            raise ValueError("pitch and field of view cannot frame this vertical slice")
        return slope / denominator

    above = extent("margin_top", 1)
    below = extent("margin_bottom", -1)
    distance = height * (high - low) / (above + below)
    params = np.array(
        [
            number(row.get("target_x_m", 0), "target_x_m"),
            number(row.get("target_y_m", 0), "target_y_m"),
            floor + height * low + distance * below,
            distance,
            number(row.get("yaw_deg", 0), "yaw_deg"),
            pitch,
            lens,
        ]
    )
    return number(row["u"], "key.u", lower=0, upper=1), params


def _interpolate(times, values, u, ease):
    right = bisect_right(times, u)
    if right == 0 or right == len(times):
        return values[0 if right == 0 else -1]
    left = right - 1
    t = (u - times[left]) / (times[right] - times[left])
    if ease == "smoothstep":
        t = t * t * (3 - 2 * t)
    elif ease == "smootherstep":
        t = t**3 * (t * (t * 6 - 15) + 10)
    return values[left] * (1 - t) + values[right] * t


def _camera(t, params, resolution, sensor_w, dancer):
    width, height = resolution
    distance, yaw_deg, pitch_deg, lens = params[3:]
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    forward = np.array([-math.cos(pitch) * math.sin(yaw), math.cos(pitch) * math.cos(yaw), -math.sin(pitch)])
    right = unit(np.cross(forward, [0, 0, 1]))
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([right, np.cross(right, forward), -forward])
    matrix[:3, 3] = params[:3] - distance * forward
    return dict(
        T=t,
        matrix=matrix.tolist(),
        focal_px=lens * width / sensor_w,
        principal_px=[width / 2, height / 2],
        lens_mm=lens,
        distance_m=distance,
        dancer=dancer,
    )


def _settings(doc):
    keys(
        doc,
        (
            "schema_version",
            "accepted",
            "take",
            "resolution",
            "duration_s",
            "frames",
            "sensor_width_mm",
            "shot_id",
            "ease",
            "follow",
            "keys",
        ),
        "shot",
    )
    if doc.get("schema_version") != SHOT_SCHEMA or doc.get("accepted", False) is not False:
        raise ValueError(f"expected {SHOT_SCHEMA} with no acceptance")
    size = doc["resolution"]
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("resolution must be [width, height]")
    if not isinstance(doc["keys"], list) or not doc["keys"]:
        raise ValueError("shot keys must be a non-empty list")
    if doc.get("ease", "smoothstep") not in ("linear", "smoothstep", "smootherstep"):
        raise ValueError("unknown shot ease")
    if "frames" in doc:
        if "duration_s" in doc or type(doc["frames"]) is not int or doc["frames"] <= 0:
            raise ValueError("frames must be a positive integer and excludes duration_s")
    return number(doc.get("sensor_width_mm", 36), "sensor_width_mm", positive=True)


def _follow(row, skeleton, poses, fps):
    """Where a bone is on the floor, frame by frame, without its quick moves."""
    keys(row, ("bone", "smooth_s"), "follow")
    bone, names = row.get("bone", "Hips"), skeleton["names"]
    if bone not in names:
        raise ValueError(f"no bone to follow: {bone}")
    i = names.index(bone)
    way = poses[:, i, :2] @ np.append(np.array(skeleton["rest"][i], float), 1)
    width = number(row.get("smooth_s", 0.5), "follow.smooth_s", lower=0, upper=10) * fps
    if not width:
        return way
    reach = math.ceil(3 * width)
    share = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2)
    long = np.pad(way, ((reach, reach), (0, 0)), mode="edge")
    return np.stack([np.convolve(line, share / share.sum(), "valid") for line in long.T], axis=1)


def compile_shot(spec, target):
    path = Path(spec).resolve(strict=True)
    doc = read(path)
    sensor_w = _settings(doc)
    identifier = shot_id(doc)
    take = relative(doc["take"]).as_posix()
    model = load_npz(_file(path.parent, f"{take}/model.npz"))
    xyz = array(model, "vertices", (len(model["vertices"]), 3))
    floor = float(xyz[:, 2].min())
    # Flat test cards have no vertical extent. Give only those a half-metre reference span.
    height = float(xyz[:, 2].max()) - floor or 0.5
    poses, fps = load_poses(_file(path.parent, f"{take}/poses.npz"))
    requested = doc.get("frames")
    if requested is None:
        requested = max(1, round(number(doc.get("duration_s", 5), "duration_s", positive=True) * fps))
    count = min(requested, len(poses))
    size = doc["resolution"]
    sensor_h = sensor_w * size[1] / size[0]
    keys_by_time = [_key(key, floor, height, sensor_h) for key in doc["keys"]]
    keys_by_time.sort(key=lambda item: item[0])
    times, values = zip(*keys_by_time, strict=True)
    if len(set(times)) != len(times):
        raise ValueError("duplicate shot key u")
    way = np.zeros((len(poses), 2))
    if "follow" in doc:
        way = _follow(doc["follow"], read(_file(path.parent, f"{take}/skeleton.json")), poses, fps)
    frames = []
    for i in range(count):
        params = _interpolate(times, values, i / max(1, count - 1), doc.get("ease", "smoothstep")).copy()
        params[:2] += way[i]
        row = _camera(i + 1, params, size, sensor_w, [*way[i].tolist(), floor + height * 0.86])
        if identifier is not None:
            row["x_shot_id"] = identifier
        frames.append(row)
    # The external camera schema only permits extension fields with an x_ prefix.
    output = dict(
        schema_version="model3d-cameras/0.1",
        unit="m",
        resolution=size,
        sensor_height_mm=sensor_h,
        fps=fps,
        frames=frames,
        x_aether={"accepted": False},
    )
    payload = (canonical(output) + "\n").encode("utf-8")
    out = Path(target)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        stream.write(payload)
    return dict(
        accepted=False,
        frames=count,
        requested_frames=requested,
        fps=fps,
        resolution=size,
        character_height_m=round(height, 4),
        output=out.name,
    )
