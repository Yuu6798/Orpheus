"""Geometric diagnostics. Never assign an artistic score or claim a sensor measurement."""

import csv
from pathlib import Path

import numpy as np

from .camera import Camera
from .kinematics import norm
from .motion import SIDES, Motion, numeric

LANDMARKS = {
    "wrist": "Hand",
    "ankle": "Foot",
    "elbow": "Forearm",
    "knee": "Shin",
    "shoulder": "UpperArm",
    "hip": "Thigh",
}


def anchors(m: Motion, points, names):
    """Maximum excursion from the first frame of each *continuous* positive anchor."""
    result = []
    for k, side in enumerate(SIDES):
        ids = m.support[:, k]
        boundaries = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, m.count]
        for begin, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            if ids[begin] == 0:
                continue
            xy = points[begin:stop, names.index("Foot." + side), :2]
            travel = norm(xy - xy[0])
            result.append(
                {
                    "side": side,
                    "id": int(ids[begin]),
                    "first": int(begin + 1),
                    "last": int(stop),
                    "peak_frame": int(begin + 1 + travel.argmax()),
                    "max_ankle_drift_mm": float(travel.max() * 1000),
                }
            )
    return result


def percentiles(values):
    v = np.asarray(values)
    return {
        "n": len(v),
        "median_px": float(np.median(v)),
        "p90_px": float(np.percentile(v, 90)),
        "max_px": float(v.max()),
    }


def audit(m: Motion, camera: Camera, markers: Path, output: Path, target=None):
    """Map both stages through the same camera; rows are observed visible landmarks."""
    stages = {"actor": (camera.project(m.points), m.names)}
    if target is not None:
        stages["target"] = (camera.project(target["points"].astype(float)), target["names"].tolist())
    values = {key: {} for key in stages}
    seen = set()
    rows = []
    with markers.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"frame", "landmark", "visual_x", "visual_y"} <= set(reader.fieldnames or []):
            raise ValueError("audit needs frame,landmark,visual_x,visual_y")
        for row in reader:
            frame = int(row["frame"])
            label = row["landmark"]
            part, side = label.split(".")
            key = (frame, label)
            xy = np.array([row["visual_x"], row["visual_y"]], float)
            if (
                part not in LANDMARKS
                or side not in SIDES
                or frame < 1
                or frame > m.count
                or key in seen
                or not np.isfinite(xy).all()
                or np.any(xy < 0)
                or np.any(xy >= camera.pixels)
            ):
                raise ValueError(f"invalid or repeated marker at row {reader.line_num}")
            seen.add(key)
            entry = [frame, f"{(frame - 1) * m.dt:.9f}", label, *xy]
            for stage, (projected, names) in stages.items():
                pos = projected[frame - 1, names.index(LANDMARKS[part] + "." + side)]
                error = float(norm(pos - xy))
                values[stage].setdefault(part, []).append(error)
                entry.extend([*pos, error])
            rows.append(entry)
    if not rows:
        raise ValueError("no observed markers")
    with output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["frame", "time_s", "landmark", "visual_x", "visual_y"]
            + [s + "_" + label for s in stages for label in ("x", "y", "gap_px")]
        )
        writer.writerows(rows)
    return {
        "pixels": list(camera.pixels),
        "sampled_frames": len({key[0] for key in seen}),
        "observations": len(seen),
        "stages": {s: {k: percentiles(v) for k, v in table.items()} for s, table in values.items()},
    }


def reprojection(m: Motion, marks, path: Path):
    """Per-frame residual vs fitted tracking inputs (different from the manual audit)."""
    xy = numeric(marks, "xy", (m.count, 17, 2))
    quality = numeric(marks, "quality", (m.count, 17))
    projected = numeric(m.data, "project", (m.count, 17, 2))
    labels = ["Eye_centre", None, None, None, None]
    labels.extend(
        f"{name}.{side}" for name in ("Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle") for side in ("L", "R")
    )
    delta = norm(projected - xy)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frame",
                "time_s",
                "point",
                "track_x_px",
                "track_y_px",
                "projection_x_px",
                "projection_y_px",
                "fit_gap_px",
                "flow_consistency",
            ]
        )
        for i, t in enumerate(m.times):
            for j, name in enumerate(labels):
                if name:
                    row = [*xy[i, j], *projected[i, j], delta[i, j], quality[i, j]]
                    writer.writerow([i + 1, "%.9f" % t, name, *("%.7f" % x for x in row)])
