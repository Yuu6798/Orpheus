"""Postures that show where a figure comes apart, one after the other: write `"pose": "tour"` in the design.

They go from the arms over the trunk to the legs, which is also a good order to look at them. The numbers are those
of `posing.Poser`. They are the same for every figure, and lengths grow with its legs. Each posture is reached in
`go` seconds and kept for `hold` seconds, so that hair and cloth come to rest before anybody looks.
"""

from itertools import pairwise
from typing import Any

import numpy as np

from ..rig import quaternion as Q
from ..rig.skeleton import SIDES, frames
from .gait import LEG
from .posing import FINGERS, ORIGIN, Poser, ramp

ARM = ("roll", "elbow", "palm", "wrist", "tilt", "shrug", "reach")
FOOT = ("yaw", "pitch", "roll", "knee", "toe")
STEP = 0.15  # how high a foot is lifted between two places, as a share of the way


def both(**numbers):
    return dict.fromkeys(SIDES, numbers)


def fingers(bend, thumb, **more):
    return both(**dict.fromkeys(FINGERS, bend), Thumb=thumb, **more)


# heel   how far a foot stands on its ball, instead of a shift upward and a pitch
TRIES: dict[str, tuple[str, dict[str, Any]]] = dict(
    arms_side=("腕を横へ", dict(arm=both(raised=90, ahead=0))),
    arms_up=("腕を上へ", dict(arm=both(raised=172, ahead=10, roll=-20, elbow=12), hand=fingers(0.06, 0.1))),
    arms_front=("腕を前へ", dict(arm=both(raised=92, ahead=84, roll=-25, elbow=6))),
    arms_back=("腕を後ろへ", dict(arm=both(raised=48, ahead=-60, elbow=4))),
    elbows=("ひじを曲げて握る", dict(arm=both(raised=60, ahead=60, roll=20, elbow=120), hand=fingers(1, 1))),
    wrists=(
        "手首を曲げて開く",
        dict(
            arm=dict(
                L=dict(raised=60, ahead=60, roll=-20, elbow=70, wrist=60),
                R=dict(raised=60, ahead=60, roll=-20, elbow=70, wrist=-60, tilt=15),
            ),
            hand=fingers(0, 0, spread=1),
        ),
    ),
    twist=(
        "ひねる",
        dict(
            hips=(-12, 0, 0),
            spine=(52, 0, 0),
            neck=(-30, 0, 0),
            arm=dict(L=dict(raised=80, ahead=-10, elbow=20), R=dict(raised=78, ahead=88, roll=10, elbow=40)),
        ),
    ),
    bend=(
        "前へ倒す",
        dict(
            shift=(0, 0.09, -0.03),
            hips=(0, 28, 0),
            spine=(0, 46, 0),
            neck=(0, -20, 0),
            arm=both(raised=70, ahead=70, elbow=10),
        ),
    ),
    side=(
        "横へ倒す",
        dict(
            shift=(-0.05, 0, -0.01),
            hips=(0, 0, 8),
            spine=(0, 0, 34),
            neck=(0, 0, 12),
            arm=dict(L=dict(raised=40, ahead=0, elbow=30), R=dict(raised=165, ahead=0, roll=-50, elbow=30)),
        ),
    ),
    squat=(
        "しゃがむ",
        dict(
            shift=(0, 0.10, -0.36),
            hips=(0, 18, 0),
            spine=(0, 16, 0),
            neck=(0, -16, 0),
            arm=both(raised=70, ahead=72, elbow=40),
            leg=dict(L=dict(shift=(0.05, 0, 0), yaw=14, knee=18), R=dict(shift=(-0.05, 0, 0), yaw=14, knee=18)),
        ),
    ),
    lunge=(
        "踏み出す",
        dict(
            shift=(0, -0.04, -0.27),
            spine=(0, 4, 0),
            arm=dict(L=dict(raised=120, ahead=70, elbow=20), R=dict(raised=70, ahead=-40, elbow=16)),
            leg=dict(L=dict(shift=(0, 0.42, 0), heel=52), R=dict(shift=(0, -0.46, 0))),
        ),
    ),
    knee_up=(
        "ひざを上げる",
        dict(
            shift=(-0.05, 0, 0),
            arm=dict(L=dict(raised=60, ahead=60, elbow=70), R=dict(raised=95, ahead=0, elbow=20)),
            leg=dict(L=dict(shift=(-0.02, -0.18, 0.46), pitch=34), R=dict(shift=(0.02, 0, 0))),
        ),
    ),
    kick=(
        "足を横へ上げる",
        dict(
            shift=(-0.07, 0, 0),
            hips=(0, 0, -14),
            spine=(0, 0, 16),
            arm=dict(L=dict(raised=80, ahead=0), R=dict(raised=130, ahead=10, elbow=20)),
            leg=dict(L=dict(shift=(0.52, -0.10, 0.60), pitch=40, roll=-30), R=dict(shift=(0.02, 0, 0))),
        ),
    ),
)


def whole(poser, numbers, size):
    """Every number of a posture for one figure, so that two of them can be mixed. Feet that stand reach the floor."""
    out: dict[str, Any] = {k: np.array(numbers.get(k, ORIGIN), float) for k in ("shift", "hips", "spine", "neck")}
    out["shift"] *= size
    out |= dict(arm={}, leg={})
    turn, high = Q.about([0, 0, 1], out["hips"][0]), []
    turn = Q.multiply(turn, Q.multiply(Q.about([1, 0, 0], out["hips"][1]), Q.about([0, 1, 0], out["hips"][2])))
    for s in SIDES:
        arm, foot = (numbers.get(k, {}).get(s, {}) for k in ("arm", "leg"))
        raised, ahead = (arm["raised"], arm.get("ahead", 0)) if "raised" in arm else poser.hang[s]
        out["arm"][s] = dict(raised=float(raised), ahead=float(ahead)) | {k: float(arm.get(k, 0)) for k in ARM}
        leg, shift = poser.legs[s], np.array(foot.get("shift", ORIGIN), float) * size
        out["leg"][s] = {k: float(foot.get(k, 0)) for k in FOOT}
        stands = shift[2] == 0
        if heel := foot.get("heel"):
            ball = poser.at[f"Toe.{s}"]
            shift += ball + Q.rotate(Q.about(leg.left, heel), leg.ankle - ball) - leg.ankle
            out["leg"][s] |= dict(pitch=float(heel), toe=float(heel))
        out["leg"][s]["shift"] = shift
        if stands:  # how high the hips may be for this leg
            ankle = leg.ankle + shift
            hip = poser.at["Hips"] + out["shift"] + Q.rotate(turn, leg.hip - poser.at["Hips"])
            far = np.linalg.norm((ankle - hip)[:2])
            high.append(ankle[2] + np.sqrt(max(leg.span(poser.straight) ** 2 - far**2, 0)) - hip[2])
    out["shift"][2] += min([0.0, *high])
    return out


def mixed(a, b, k):
    """Numbers on the way from one posture to the next, one for each share in k. The shares are the last axis."""
    if isinstance(a, dict):
        return {n: mixed(a[n], b[n], k) for n in a}
    return np.asarray(a)[..., None] + np.multiply.outer(np.subtract(b, a), k)


def tour(skeleton, names=None, *, fps=(30, 1), go=0.5, hold=0.5):
    """The matrices of every frame, and [{"name", "label", "frame": the last one that keeps the posture}].

    names  some of `TRIES`, in the order to play them. The figure stands before the first and after the last.
    """
    names = list(TRIES if names is None else names)
    if unknown := set(names) - set(TRIES):
        raise ValueError(f"unknown posture {sorted(unknown)}, use {list(TRIES)}")
    poser = Poser(skeleton)
    size = np.mean([np.linalg.norm(leg.thigh) + np.linalg.norm(leg.shin) for leg in poser.legs.values()]) / LEG
    asked = [{}, *(TRIES[n][1] for n in names), {}]
    stops = [whole(poser, numbers, size) for numbers in asked]
    hands = [
        {b: q for s in poser.palm for b, q in poser.hand(s, numbers.get("hand", {}).get(s, {})).items()}
        for numbers in asked
    ]
    going, kept = (max(1, round(t * fps[0] / fps[1])) for t in (go, hold))
    # Twice, so that it also slows down in a knee, which opens with the root of the last way that is left
    k = ramp(ramp(np.arange(1, going + kept + 1) / going, 0, 1), 0, 1)
    turns, shifts = [], []
    for (a, b), (left, right) in zip(pairwise(stops), pairwise(hands), strict=True):
        way = mixed(a, b, k)
        for s in SIDES:  # a step, not a slide
            far = np.linalg.norm(np.subtract(b["leg"][s]["shift"], a["leg"][s]["shift"]))
            way["leg"][s]["shift"][2] += STEP * far * 4 * k * (1 - k)
        now, shift = poser.turns(way)
        fingers_now = {
            bone: Q.slerp(np.broadcast_to(left.get(bone, Q.STILL), (len(k), 4)), right.get(bone, Q.STILL), k)
            for bone in dict.fromkeys([*left, *right])
        }
        turns.append({**now, **fingers_now})
        shifts.append(shift)
    bones = list(dict.fromkeys(b for t in turns for b in t))
    still = np.broadcast_to(Q.STILL, (len(k), 4))
    first = max(1, kept)
    rows = {
        b: np.concatenate([np.broadcast_to(Q.STILL, (first, 4)), *(t.get(b, still) for t in turns)]) for b in bones
    }
    root = skeleton.rest[0] + np.concatenate([np.zeros((first, 3)), *shifts])
    marks = [dict(name=n, label=TRIES[n][0], frame=first + (i + 1) * len(k) - 1) for i, n in enumerate(names)]
    return frames(skeleton, root, {b: Q.matrix(q) for b, q in rows.items()}, local=True), marks
