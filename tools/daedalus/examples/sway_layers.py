"""Two seconds of layered Sway, with the same one-second lookahead on both runs.

    uv run --project tools/daedalus python tools/daedalus/examples/sway_layers.py

Add --stress to also vary the motion, wind, rest gap and correspondences
without lookahead. All inputs are synthetic.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import SKIRT, Feel, Sway
from daedalus.physics.layer_guard import audit, tips
from daedalus.rig.skeleton import humanoid

ANGLES = np.linspace(-0.75, 0.75, 6)
AXES = np.column_stack((np.sin(ANGLES), -np.cos(ANGLES), np.zeros(len(ANGLES))))
PAIRS = [dict(inner=f"in{i}", outer=f"out{i}", outward=n.tolist(), gap_mm=1.5) for i, n in enumerate(AXES)]
SOFT = Feel(0.3, 1.9, 0.45, 0.08, 75)


@dataclass(frozen=True)
class Case:
    travel: float = 1.0
    kick: float = 1.0
    wind: float = 1.0
    turn: float = 1.0
    gap: float = 10.0
    neighbors: bool = False


def skirt(pairs, outer, case, lookahead):
    coords = Coords(0.001, 1730)
    sw = Sway(Frame(coords), rate=240, settle=0, lookahead=lookahead, layers=pairs)
    sw.bar("body", "Hips", [0, 0, 770], [0, 0, 1010], 115)
    for bone, x in (("Thigh.R", -65), ("Thigh.L", 65)):
        sw.bar("body", bone, [x, 0, 870], [x, -50, 1190], 68)
    for name, r, feel in (("in", 145, SKIRT), ("out", 145 + case.gap, outer)):
        sheet = []
        for j, (x, y, _) in enumerate(AXES):
            nodes = [[(r + 12 * i) * x, (r + 12 * i) * y, 810 + 55 * i] for i in range(5)]
            sheet.append(sw.chain(f"{name}{j}", nodes, "Hips", feel, avoid="body"))
        sw.sheet(sheet)
    return sw, sw.grow(humanoid(coords, {}))


def track(sk, case):
    t = np.arange(120) / 60
    yaw = 0.55 * np.sin(2 * np.pi * 0.85 * t) + 0.35 * np.exp(-(((t - 1.25) / 0.12) ** 2))
    turn = Rotation.from_euler("z", case.turn * yaw[:, None]).as_matrix()
    y = -case.travel * (0.22 * np.tanh(8 * (t - 0.45)) + 0.14 * np.sin(2 * np.pi * 2.2 * t))
    shift = np.column_stack((0 * t, y, 0.025 * np.sin(2 * np.pi * 3 * t)))
    pose = np.tile(np.eye(4), (len(t), len(sk.names), 1, 1))
    pose[:, :, :3, :3] = turn[:, None]
    pose[:, :, :3, 3] = shift[:, None]
    stride = 0.1 * np.sin(2 * np.pi * 2.5 * t)
    for bone, x, kick in (
        ("Thigh.R", -0.065, 0.24 * np.exp(-(((t - 0.5) / 0.13) ** 2)) + stride),
        ("Thigh.L", 0.065, 0.26 * np.exp(-(((t - 1.26) / 0.12) ** 2)) - stride),
    ):
        hip = np.array([x, 0, 0.86])
        angle = -np.arctan2(0.05 + case.kick * kick, 0.32) + np.arctan2(0.05, 0.32)
        swing = turn @ Rotation.from_euler("x", angle[:, None]).as_matrix()
        pose[:, sk.index(bone), :3, :3] = swing
        pose[:, sk.index(bone), :3, 3] = shift + turn @ hip - swing @ hip
    gust = 4.2 * np.exp(-(((t - 0.52) / 0.11) ** 2)) + 5.2 * np.exp(-(((t - 1.28) / 0.1) ** 2))
    return pose, np.column_stack((np.zeros_like(gust), case.wind * gust))


def measure(pairs, outer, case=None):
    lookahead = dict(lead_s=1.0) if case is None else None
    case = case or Case()
    sway, sk = skirt(pairs, outer, case, lookahead)
    base, air = track(sk, case)
    saved = base.copy()
    start = time.perf_counter()
    motion, report = sway.run(sk, base, (60, 1), air)
    elapsed = time.perf_counter() - start
    if base.tobytes() != saved.tobytes():
        raise ValueError("Sway changed the body track")
    if pairs:
        saved[:, -len(sway.bones) :] = motion
        audit(sway.layers, sk.record(), saved, tips(sway))

    def endpoints(key):
        points = np.array([b[key] for b in sway.bones])
        return np.einsum("fbij,bj->fbi", motion[:, :, :3, :3], points) + motion[:, :, :3, 3]

    head, tail = endpoints("head"), endpoints("tail")
    normals = np.einsum("fij,bj->fbi", base[:, sk.index("Hips"), :3, :3], np.repeat(AXES, 4, axis=0))
    gaps = 1000 * np.sum((tail[:, 24:] - tail[:, :24]) * normals, axis=2)
    error = np.abs(np.linalg.norm(tail - head, axis=2) - np.hypot(0.055, 0.012))
    return dict(
        crossings=int((gaps <= 0).sum()),
        frames_with_crossing=int((gaps <= 0).any(axis=1).sum()),
        min_gap_mm=float(gaps.min()),
        max_length_error_m=float(error.max()),
        inside_mm=report["inside_mm"],
        apart_mm=report["apart_mm"],
        events=len(report["lookahead"]["events"]) if lookahead else None,
        seconds=round(elapsed, 3),
        sha256=hashlib.sha256(motion.tobytes()).hexdigest(),
    )


def compare(outer, case=None):
    pairs = list(PAIRS)
    if case and case.neighbors:
        pairs.extend(
            dict(p, inner=f"in{j}", gap_mm=0.5)
            for i, p in enumerate(PAIRS)
            for j in (i - 1, i + 1)
            if 0 <= j < len(PAIRS)
        )
    baseline = measure([], outer, case)
    guarded = measure(pairs, outer, case)
    if not (
        (case is not None or baseline["crossings"] > 0)
        and guarded["min_gap_mm"] >= 1.5 - 1e-7
        and guarded["inside_mm"] <= 0.5
        and guarded["apart_mm"] <= max(0.0, baseline["apart_mm"]) + 1e-4
        and guarded["max_length_error_m"] < 1e-12
    ):
        raise ValueError((case, baseline, guarded))
    result = dict(baseline=baseline, guarded=guarded)
    if case is None:
        reverse = measure(pairs[::-1], outer)
        if guarded["sha256"] != reverse["sha256"]:
            raise ValueError("changing pair order changed the motion")
        result["reversed_identical"] = True
    return result


def stress():
    cases = [
        Case(0, 0, 0, 0),
        Case(0.25, 0.6, 0.5, 1.5),
        Case(0.65, 1, 0.5, gap=3),
        Case(1.2, 1.1, 1.5),
        Case(1.4, 1.5, 2, 1.4),
        Case(0.9, 1.2, 2, 1.3, neighbors=True),
        Case(gap=1.5),
    ]
    return [dict(case=asdict(c), same=compare(SKIRT, c), soft=compare(SOFT, c)) for c in cases]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true", help="also run fourteen cases without lookahead")
    options = parser.parse_args()
    run = dict(accepted=False, same=compare(SKIRT), soft=compare(SOFT))
    if options.stress:
        run["stress"] = stress()
    print(json.dumps(run, indent=2))
