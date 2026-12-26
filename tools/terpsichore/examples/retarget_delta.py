"""Split a wrist/ankle displacement into signed screen-space contributions.

Run from a source checkout with the Terpsichore environment. Uses only a verified take
with a marker audit and a target rig. An optional job supplies a missing camera.
"""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from terpsichore.camera import Camera
from terpsichore.jobs import Job, read, write
from terpsichore.motion import Motion, arrays, sha256
from terpsichore.pipeline import verify

CHAINS = {"wrist": ("UpperArm", "Forearm", "Hand"), "ankle": ("Thigh", "Shin", "Foot")}


def size(x):
    return np.linalg.norm(x, axis=-1)


def split(original, moved):
    """The projected start shift and the two vector changes sum to the endpoint shift."""
    delta = moved - original
    offset = delta[-1]
    length = size(offset)
    contributions = np.vstack((delta[0], np.diff(delta, axis=0)))
    axis = offset / length if length > 0 else np.zeros(2)
    return float(length), (contributions @ axis).tolist()


def compare(take: Path, job_path: Path | None = None):
    receipt = verify(take)
    if not {"audit", "target"} <= set(receipt["outputs"]):
        raise ValueError("requires an audited take with a target rig")
    m = Motion(arrays(take / "motion.npz"))
    target = arrays(take / "target.npz")
    pixels = read(take / "report.json")["audit"]["pixels"]
    if "cam" in m.data:
        camera = Camera(*m.data["cam"], pixels)
    elif job_path is not None and sha256(job_path) == receipt["inputs"]["job"]:
        camera = Job(job_path).camera
    else:
        raise ValueError("supply the matching --job for this camera")
    if camera is None:
        raise ValueError("missing projection camera")
    names = target["names"].tolist()
    world = target["points"].astype(float)
    actor_view, target_view = camera.project(m.points), camera.project(world)
    rows: list[dict[str, Any]] = []
    with (take / "markers.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            part, side = row["landmark"].split(".")
            if part not in CHAINS:
                continue
            frame = int(row["frame"])
            i = frame - 1
            path = [f"{joint}.{side}" for joint in CHAINS[part]]
            src = [m.index[j] for j in path]
            dst = [names.index(j) for j in path]
            original, moved = actor_view[i, src], target_view[i, dst]
            gap, shares = split(original, moved)
            observed = np.array([row["visual_x"], row["visual_y"]], float)
            errors = [float(size(points[-1] - observed)) for points in (original, moved)]
            if not np.allclose(
                errors, [float(row["actor_gap_px"]), float(row["target_gap_px"])], rtol=0, atol=1e-5
            ):
                raise ValueError("projected points differ from the take's audit")
            rows.append(
                {
                    "frame": frame,
                    "time_s": float(i * m.dt),
                    "joint": row["landmark"],
                    "part": part,
                    "side": side,
                    "actor_px": errors[0],
                    "target_px": errors[1],
                    "between_px": gap,
                    "between_mm": float(1000 * size(world[i, dst[-1]] - m.points[i, src[-1]])),
                    "along_shift_px": shares,
                    "original_length_mm": (size(np.diff(m.points[i, src], axis=0)) * 1000).tolist(),
                    "moved_length_mm": (size(np.diff(world[i, dst], axis=0)) * 1000).tolist(),
                }
            )
    if not rows:
        raise ValueError("audit has no visible wrists or ankles")
    stats = {}
    for part in CHAINS:
        data = [row for row in rows if row["part"] == part]
        if not data:
            continue
        stats[part] = {
            "samples": len(data),
            "between_px_median": float(np.median([r["between_px"] for r in data])),
            "between_mm_median": float(np.median([r["between_mm"] for r in data])),
            "actor_median_px": float(np.median([r["actor_px"] for r in data])),
            "target_median_px": float(np.median([r["target_px"] for r in data])),
            "target_larger_count": sum(r["actor_px"] < r["target_px"] for r in data),
            "peak": max(data, key=lambda r: r["target_px"]),
        }
    return {
        "schema_version": "terpsichore-retarget-delta/0.1",
        "run_sha256": sha256(take / "run.json"),
        "pixels": pixels,
        "summary": stats,
        "measurements": rows,
        "contribution_order": ["start_point", "proximal_segment", "distal_segment"],
        "interpretation": "Signed projections along actor-to-target endpoint displacement. No causal attribution.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    write(args.output, compare(args.take, args.job))
