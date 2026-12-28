"""Registered colour and depth layers and shot-local acting controls for the new face."""

import math

import numpy as np

from ..contract import write
from ..render import closeup_layers


def layers(folder, mesh, atlas, coords, plan):
    width, height = plan["size"]
    scale = plan["scale"]
    rows = plan["layers"]
    if (
        not all(type(n) is int and 1 <= n <= 4096 for n in [width, height])
        or not 1 <= len(rows) <= 128
        or width * height * len(rows) > 64_000_000
        or type(scale) not in (float, int)
        or not 0 < scale <= 512
    ):
        raise ValueError("invalid closeup size or layer count")
    origin = plan["origin"]
    parts = [name for r in rows for name in r["parts"]]
    if len(parts) != len(set(parts)) or not any(r["kind"] == "iris" for r in rows):
        raise ValueError("need disjoint portrait groups including irises")
    images, depth = closeup_layers(mesh, atlas, coords, [width, height], origin, scale, [r["parts"] for r in rows])
    folder.mkdir()
    np.savez_compressed(folder / "relief.npz", z_relief_m=depth)
    result = []
    for i, (image, row) in enumerate(zip(images, rows, strict=True)):
        name = f"layer-{i:02}.png"
        image.save(folder / name)
        options = {k: row[k] for k in ("part", "kind", "offset_m", "pivot_px", "lines", "sway_px") if k in row}
        result.append(dict(options, rgba="portrait/" + name))
    u, v = (np.array([width, height]) / 2 - origin) / scale
    center = coords.to_xyz(u, 0, v)
    portrait = dict(
        layers=result,
        relief="portrait/relief.npz",
        acting="acting.npz",
        center_m=center.tolist(),
        density_cm2=plan.get("density_cm2", 128),
        width_m=width * coords.px_to_m / scale,
        breath_px=plan.get("breath_px", 0.0),
        hair_sway_px=plan.get("hair_sway_px", 0.0),
    )
    write(folder / "portrait.json", portrait)


def act(shot, fps):
    first, last = shot["frame_range"]
    frames = np.arange(first, last + 1)
    keys = shot["key_anchors"]
    times = np.array([k["frame"] for k in keys])

    def curve(label):
        return np.interp(frames, times, [key.get(label, 0) for key in keys])

    # A single closed-eye key is a blink, not a hold through a long interval.
    distance = abs(frames[:, None] - times)
    weight = np.clip(distance / max(1, 0.095 * fps), 0, 1)
    blink = (0.5 * (1 + np.cos(math.pi * weight)) * np.array([k.get("blink", 0) for k in keys])).max(axis=1)
    smile = np.interp(frames, times, [float(k.get("expression") == "smile") for k in keys])
    yaw = curve("head_yaw_deg") + curve("body_yaw_deg")
    pitch = curve("head_pitch_deg")
    if np.max(np.abs([yaw, pitch])) > 15:
        raise ValueError("closeup angle out of range, use full_3d")
    return np.column_stack([blink, smile, curve("mouth_open")]), dict(
        yaw_deg=yaw.tolist(), pitch_deg=pitch.tolist()
    )
