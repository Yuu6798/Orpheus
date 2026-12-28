"""Drive a layered drawing with the standard 3D rig, including planted ankles."""

import csv
from dataclasses import dataclass

import numpy as np

from ..coords import Coords
from ..craft import sway
from ..craft.pieces import Frame
from ..craft.posing import MAIN, Poser
from ..inbetween.motion import follower, spline
from ..rig import quaternion
from ..rig.skeleton import frames, humanoid

COLUMNS = ("shift", "hips", "spine", "neck", "arm.L", "arm.R", "leg.L", "leg.R")
POSE_SPACE = Coords(0.0045, 346)


def read_beats(path, fps, count):
    pulses = {}
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if not {"time_s", "type"} <= set(rows.fieldnames or []):
            raise ValueError("expected time_s and type in the beat sheet")
        for row in rows:
            if row["time_s"].startswith("#") or row["type"] not in {
                "kick",
                "snare",
                "beat",
                "section",
                "final_hit",
            }:
                continue
            frame = int(np.floor(float(row["time_s"]) * fps + 0.5))
            if 0 <= frame < count:
                strength = float(row.get("strength") or 1)
                if not 0 <= strength <= 1:
                    raise ValueError("expected a beat strength in [0,1]")
                events = pulses.setdefault(row["type"], {})
                events[frame] = max(strength, events.get(frame, 0.0))
                if row["type"] == "kick" and row.get("label") in ("on", "off"):
                    group = pulses.setdefault("kick_" + row["label"], {})
                    group[frame] = max(strength, group.get(frame, 0.0))
    return pulses


def pulse(events, frame, width):
    return max(
        (s * np.exp(-0.5 * ((frame - f) / width) ** 2) for f, s in events.items() if abs(frame - f) <= 4 * width),
        default=0.0,
    )


def controls(keys, count, fps, breath_s):
    times = [row["frame"] for row in keys]
    if (
        not 2 <= len(times) <= 128
        or any(type(v) is not int for v in times)
        or times != sorted(set(times))
        or times[0] != 0
        or times[-1] != count - 1
    ):
        raise ValueError("pose keys must be ordered and cover both endpoints")
    table = np.array([[r.get(k, [0, 0, 0]) for k in COLUMNS] for r in keys], float)
    if (
        table.shape != (len(times), len(COLUMNS), 3)
        or not np.isfinite(table).all()
        or any(set(r) - {"frame", *COLUMNS} for r in keys)
    ):
        raise ValueError("expected three numbers per pose control")
    values = spline(times, table)(np.arange(count))
    values[times] = table
    if breath_s:
        if not 1 <= breath_s <= 30:
            raise ValueError("invalid breath period")
        strength = np.sin(2 * np.pi * np.arange(count) / (fps * breath_s))
        values[:, 2, 1] += 1.2 * strength
        values[:, 4:6, 0] += 0.9 * strength[:, None]
    out: dict = {k: tuple(values[:, i].T) for i, k in enumerate(COLUMNS[:4])}
    out["arm"] = {
        s: dict(zip(("raised", "ahead", "elbow"), values[:, 4 + i].T, strict=True))
        for i, s in enumerate(("L", "R"))
    }
    out["leg"] = {s: {"shift": tuple(values[:, 6 + i].T)} for i, s in enumerate(("L", "R"))}
    return times, out


def secondary(rig, turns, offset, centre, fps, wind, rate, lookahead):
    """Five long locks, two short ribbons. Keep the real 3D constraint report."""
    ropes = sway.Sway(Frame(POSE_SPACE), rate=rate, lookahead=lookahead)
    for name, width, row, radius in (("Chest", 13, 120, 17), ("Spine", 11, 155, 16)):
        ropes.bar("torso", name, (-width, 0, row), (width, 0, row), radius)
    for index, angle in enumerate(np.radians([-135, -160, 180, 160, 135])):
        x, z = 26 * np.sin(angle), 10 - 26 * np.cos(angle)
        path = [(x, z, y) for y in (56, 86, 118, 150, 182)]
        ropes.chain(
            f"hair.{index}",
            np.array(path),
            "Head",
            feel=sway.LONG_HAIR,
            hang="UpperChest",
            gap=4.0,
            avoid=("torso",),
        )
    for sign, side in ((1, "L"), (-1, "R")):
        path = [(sign * (18 + 0.5 * i), -6, 66 + 12 * i) for i in range(3)]
        ropes.chain("tassel." + side, np.asarray(path), "Head", feel=sway.RIBBON)
    body = ropes.grow(rig)
    rotations = {name: quaternion.matrix(q) for name, q in turns.items()}
    base = frames(body, rig.rest[0] + offset, rotations, local=True)
    matrices, report = ropes.run(body, base, (fps, 1), air=wind)
    ends = np.array([b["tail"] for b in ropes.bones])
    xyz = np.einsum("tnij,nj->tni", matrices[..., :3, :3], ends) + matrices[..., :3, 3]
    tips = np.cumsum([len(c.bones) for c in ropes.chains.values()]) - 1
    tips_xyz = xyz[:, tips] - centre[:, None, :]
    return tips_xyz - tips_xyz[:1], report


@dataclass
class Motion:
    xyz: np.ndarray
    rest: np.ndarray
    yaw: np.ndarray
    lag: np.ndarray
    tips: np.ndarray
    report: dict

    def save(self, path):
        np.savez(path, joints=MAIN, xyz=self.xyz, rest=self.rest, yaw_deg=self.yaw, lag=self.lag, tips=self.tips)

    def joint(self, name):
        return self.xyz[:, MAIN.index(name)]

    def pose(self, frame, rest):
        """Displace the registered drawing in its own units. Preserve its proportions."""
        index = MAIN.index
        span = self.rest[index("Head"), 2] - self.rest[index("Hips"), 2]
        unit = (rest["Hips"][1] - rest["Head"][1]) / span
        if not unit > 0:
            raise ValueError("head must be above hips")
        delta = (self.xyz[frame] - self.rest)[:, [0, 2]] * [unit, -unit]
        return {name: np.asarray(p) + delta[index(name)] for name, p in rest.items()}, unit


def solve(plan):
    fps, count = plan["fps"], plan["frames"]
    times, numbers = controls(plan["poses"], count, fps, plan.get("breath_s", 3.6))
    rig = humanoid(POSE_SPACE, {"helpers": "full"})
    artist = Poser(rig)
    turns, offset = artist.turns(numbers)
    _, xyz = artist.solve(turns, offset)
    head = xyz[:, MAIN.index("Head")]
    relative = head - xyz[:, MAIN.index("Hips")]
    lag = follower(times, relative[times][:, [0, 2]], fps)
    wind = np.zeros((count, 2))
    for gust in plan.get("wind", []):
        start, end = gust["range"]
        if not (0 <= start < end <= count):
            raise ValueError("invalid wind interval")
        wind[start:end] += np.asarray(gust["velocity"], float)
        wind[start:end, 0] += gust.get("wave", 0) * np.sin(np.arange(start, end) * gust.get("frequency", 1) / fps)
    tips, report = secondary(
        rig,
        turns,
        offset,
        head,
        fps,
        wind,
        plan.get("rate", 240),
        plan.get("lookahead", dict(limit_mm=0.5, lead_s=1.0, warmup_s=2.0)),
    )
    if not all(np.all(np.isfinite(a)) for a in (xyz, tips, lag)):
        raise ValueError("non-finite rig motion")
    return Motion(xyz, artist.rest, numbers["hips"][0], lag, tips, report)
