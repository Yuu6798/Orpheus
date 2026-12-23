"""Periodic step and arm patterns written as data. Built in, or supplied in a job."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from .kinematics import X, Z, ease, turn
from .motion import SIDES, number
from .phrasing import WAYPOINTS, arm_path

GRID = 48  # samples per beat for the weight transfer
MAX_BEATS = 64


def alternate(count):
    return [{"foot": "LR"[i % 2], "beat": i + 1, "to": [0, 0], "lift": 0.16, "take": 0.8} for i in range(count)]


PATTERNS: dict[str, dict] = {
    # Both feet stay planted. The weight changes sides every two beats and the arms take turns.
    "groove": {
        "beats": 8,
        "right": ["LOW", "FOLD", "OUT", "FOLD", "GUARD", "HIGH", "GUARD", "LOW"],
        "left": ["GUARD", "HIGH", "GUARD", "LOW", "LOW", "FOLD", "OUT", "FOLD"],
        "sway": [0, 1, 0.5, 0.9, 0, -1, -0.5, -0.9],
    },
    # Step to the left, close, return, close; then the mirrored half.
    "step_touch": {
        "beats": 8,
        "right": ["LOW", "FOLD", "CUT", "LOW", "OUT", "OPEN", "HIGH", "GUARD"],
        "left": ["OUT", "OPEN", "HIGH", "GUARD", "LOW", "FOLD", "CUT", "LOW"],
        "steps": [
            {"foot": "L", "beat": 1, "to": [1.2, 0]},
            {"foot": "R", "beat": 2, "to": [-1.2, 0]},
            {"foot": "R", "beat": 3, "to": [0, 0]},
            {"foot": "L", "beat": 4, "to": [0, 0]},
            {"foot": "R", "beat": 5, "to": [1.2, 0]},
            {"foot": "L", "beat": 6, "to": [-1.2, 0]},
            {"foot": "L", "beat": 7, "to": [0, 0]},
            {"foot": "R", "beat": 8, "to": [0, 0]},
        ],
    },
    # Lift one knee per beat and answer with the opposite arm.
    "march": {
        "beats": 8,
        "right": ["LOW", "GUARD", "LOW", "GUARD", "LOW", "HIGH", "LOW", "GUARD"],
        "left": ["GUARD", "LOW", "GUARD", "LOW", "HIGH", "LOW", "GUARD", "LOW"],
        "steps": alternate(8),
    },
}


def waypoint(value):
    if isinstance(value, str):
        if value not in WAYPOINTS:
            raise ValueError(f"unknown arm waypoint {value}, use one of {sorted(WAYPOINTS)}")
        return WAYPOINTS[value]
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("an arm waypoint is a name or [outwards, y, up] in arm lengths")
    point = [number(v, "arm waypoint", -1, 1) for v in value]
    if not 0.15 <= np.linalg.norm(point) <= 1.1:
        raise ValueError("an arm waypoint must stay between 0.15 and 1.1 arm lengths from the shoulder")
    return point


@dataclass
class Pattern:
    data: dict

    def __post_init__(self):
        d = self.data
        if not isinstance(d, dict) or set(d) - {"beats", "right", "left", "steps", "sway"}:
            raise ValueError("a pattern has beats, right, left and optional steps and sway")
        beats = d.get("beats")
        if type(beats) is not int or not 2 <= beats <= MAX_BEATS or beats % 2:
            raise ValueError(f"pattern beats must be an even integer from 2 to {MAX_BEATS}")
        self.beats: int = beats
        self.arms = {}
        for sign, key in ((-1, "right"), (1, "left")):
            rows = d.get(key)
            if not isinstance(rows, list) or len(rows) != self.beats:
                raise ValueError(f"pattern {key} needs one arm waypoint per beat")
            self.arms[sign] = tuple(tuple(waypoint(v)) for v in rows)
        self.steps = {side: [] for side in SIDES}
        steps = d.get("steps", [])
        if not isinstance(steps, list):
            raise ValueError("pattern steps is a list")
        for step in steps:
            self._add(step)
        for side, rows in self.steps.items():
            rows.sort()
        self._check_support()
        self.sway = self._sway(d.get("sway"))

    def _add(self, step):
        if not isinstance(step, dict) or not {"foot", "beat", "to"} <= set(step) <= {
            "foot", "beat", "to", "lift", "take"
        }:
            raise ValueError("a step has foot, beat, to and optional lift and take")
        if step["foot"] not in SIDES:
            raise ValueError("a step moves foot R or L")
        land = number(step["beat"], "step beat", 0, self.beats)
        take = number(step.get("take", 0.75), "step take", 0.25, 4)
        if take > self.beats:
            raise ValueError(f"step take must not exceed the {self.beats} beats of the pattern")
        lift = number(step.get("lift", 0.06), "step lift", 0.01, 0.35)
        to = step["to"]
        if not isinstance(to, list) or len(to) != 2:
            raise ValueError("a step goes to [outwards, forwards] in units of travel_m")
        to = [number(v, "step target", -3, 3) for v in to]
        self.steps[step["foot"]].append((float(land % self.beats), float(take), *map(float, to), float(lift)))

    def _airborne(self, side, grid):
        up = np.zeros(len(grid), bool)
        for land, take, *_ in self.steps[side]:
            t = (grid - (land - take)) % self.beats
            inside = (t > 1e-9) & (t < take - 1e-9)
            if np.any(up & inside):
                raise ValueError(f"steps of foot {side} overlap")
            up |= inside
        return up

    def _check_support(self):
        grid = np.arange(self.beats * GRID) / GRID
        self.air = {side: self._airborne(side, grid) for side in SIDES}
        if np.any(self.air["R"] & self.air["L"]):
            raise ValueError("both feet are off the floor, jumps are not supported")

    def _sway(self, rows):
        """Weight between the feet, -1 right to 1 left, on a periodic grid."""
        if rows is not None:
            if not isinstance(rows, list) or len(rows) != self.beats:
                raise ValueError("sway needs one number per beat")
            rows = [number(v, "sway", -1, 1) for v in rows]
            around = np.arange(-2, self.beats + 3)
            pad = PchipInterpolator(around, np.take(rows, around, mode="wrap"))
            weight = pad(np.arange(self.beats * GRID) / GRID)
            if any(np.any(self.air[s] & (weight * k > 0.2)) for s, k in (("R", -1), ("L", 1))):
                raise ValueError("sway puts the weight on a lifted foot")
        else:
            weight = self.air["R"].astype(float) - self.air["L"]
        return gaussian_filter1d(weight, 0.22 * GRID, mode="wrap")

    def weight(self, beat):
        phase = (beat % self.beats) * GRID
        i = np.floor(phase).astype(int)
        t = phase - i
        n = len(self.sway)
        return self.sway[i % n] * (1 - t) + self.sway[(i + 1) % n] * t

    def arm(self, beat, sign):
        return arm_path(beat, sign, self.arms[sign])

    def leg(self, beat, sign, body, travel):
        """Ankle, support stamp and foot rotation. A planted foot does not move or turn."""
        side = "R" if sign < 0 else "L"
        pace = (body.thigh + body.shank) / 0.81
        rows = self.steps[side]
        place = np.zeros((len(beat), 2))
        lift = np.zeros(len(beat))
        if rows:
            phase = beat % self.beats
            previous = np.array(rows[-1][2:4])
            place += previous
            for land, take, x, y, height in rows:
                target = np.array([x, y])
                # A step that lands on the first beats of a cycle takes off at the end of the one before.
                for start in (land - take, land - take + self.beats):
                    t = np.clip((phase - start) / take, 0, 1)
                    place += ease(t)[:, None] * (target - previous)
                    lift += height * np.sin(np.pi * t) ** 2
                previous = target
        planted = lift < 1e-12
        lift[planted] = 0
        x = sign * (body.hip_radius + 0.042 * pace + travel * place[:, 0])
        foot = np.column_stack((x, -travel * place[:, 1], body.ankle_height + pace * lift))
        groups = np.cumsum(planted & ~np.r_[False, planted[:-1]])
        yaw = sign * (7.0 + 8 * np.clip(place[:, 0], -1, 2))
        return foot, np.where(planted, groups, 0), turn(Z, yaw) @ turn(X, 80 * lift)

    def center(self, beat, feet):
        """Horizontal pelvis goal between the ankles, closer to the loaded foot."""
        right, left = (f[:, :2] for f in feet)
        w = 0.5 + 0.36 * self.weight(beat)[:, None]
        return (1 - w) * right + w * left


def resolve(arrangement, pattern):
    if pattern is not None:
        if arrangement is not None:
            raise ValueError("use either arrangement or pattern")
        return Pattern(pattern)
    return Pattern(PATTERNS[arrangement]) if arrangement in PATTERNS else None
