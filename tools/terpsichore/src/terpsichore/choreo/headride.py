"""How a head rides on a moving body.

A dancer's head neither stays upright like a gimbal nor sits on the trunk like a block. It swings after the
trunk, 0.15 to 0.25 s late, with a tilt and a nod of its own of about ten degrees (standard deviation; heads
that only follow written keys had one to three). ``measured.RIDE`` holds how that part depends on the rest of
the body: ridge regressions over captured dancers, tested on a take that was left out.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .measured import RIDE

LAGS = (-0.05, 0.0, 0.05, 0.10, 0.15)  # seconds
SIDE = (
    "trunk_side", "shoulder_line", "hip_line", "hips_x", "side_speed", "side_acc", "chest_turn", "turn_speed",
    "hands_up", "hands_side", "head_yaw",
)  # fmt: skip
NOD = ("trunk_fwd", "height", "height_speed", "height_acc", "fwd_speed", "fwd_acc", "hands_high")
LEG = 0.85  # metres, the leg the regressions were scaled to
# The swing passes, the look returns to where the dancer looks: this much of a tilt that lasts stays in the head.
LASTS, SLOW = dict(side=0.45, nod=0.25), 0.36  # share, seconds
FOLLOW = dict(side=0.6, nod=1.0)  # share kept of the part that simply repeats the trunk
GAIN = dict(side=1.20, nod=1.95)  # a fit is shyer than what it was fitted to
MOST = 22.0  # degrees of own tilt


def _heading(P):
    across = P["shL"] - P["shR"]
    h = np.unwrap(np.arctan2(across[:, 1], across[:, 0]))
    return h, np.stack([np.cos(h), np.sin(h)], 1), np.stack([np.sin(h), -np.cos(h)], 1)


def _lean(v, side, front):
    """Angles (degrees) of a direction towards the dancer's left and front."""
    left, ahead = (v[:, :2] * side).sum(1), (v[:, :2] * front).sum(1)
    return np.degrees(np.arctan2(left, v[:, 2])), np.degrees(np.arctan2(ahead, v[:, 2]))


def _tilt(a, b):
    return np.degrees(np.arctan2(a[:, 2] - b[:, 2], np.linalg.norm((a - b)[:, :2], axis=1)))


def _wrap(v):
    return (v + 180) % 360 - 180


def signs(P, head_yaw, rate, leg):
    """What the rest of the body does, in comparable units. ``P``: eight joints, z up; ``head_yaw`` in radians."""
    k = LEG / leg

    def slope(v):
        return np.gradient(gaussian_filter1d(v, 0.025 * rate, mode="nearest")) * rate

    h, side, front = _heading(P)
    sh, hp, an = ((P[a + "L"] + P[a + "R"]) / 2 for a in ("sh", "hip", "an"))
    trunk_side, trunk_fwd = _lean(sh - hp, side, front)
    pelvis = P["hipL"] - P["hipR"]
    turn = np.degrees(h - np.unwrap(np.arctan2(pelvis[:, 1], pelvis[:, 0])))
    look = np.degrees(head_yaw - h)
    vel = np.stack([slope(sh[:, 0]), slope(sh[:, 1])], 1) * k
    vs, vf = (vel * side).sum(1), (vel * front).sum(1)
    up = {s: (P["wr" + s][:, 2] - P["sh" + s][:, 2]) * k for s in "LR"}
    out = {s: ((P["wr" + s] - sh)[:, :2] * side).sum(1) * k for s in "LR"}
    z = hp[:, 2] * k
    return dict(
        trunk_side=trunk_side / 10,
        shoulder_line=_tilt(P["shL"], P["shR"]) / 10,
        hip_line=_tilt(P["hipL"], P["hipR"]) / 10,
        hips_x=((hp - an)[:, :2] * side).sum(1) * k * 10,
        side_speed=vs,
        side_acc=slope(vs) / 10,
        chest_turn=_wrap(turn) / 20,
        turn_speed=slope(np.degrees(h)) / 200,
        hands_up=(up["L"] - up["R"]) * 3,
        hands_side=(out["L"] + out["R"]) * 3,
        head_yaw=_wrap(look) / 30,
        trunk_fwd=trunk_fwd / 10,
        height=(z - 0.84) * 10,
        height_speed=slope(z),
        height_acc=slope(slope(z)) / 10,
        fwd_speed=vf,
        fwd_acc=slope(vf) / 10,
        hands_high=(up["L"] + up["R"]) * 2,
    )


def table(s, keys, rate):
    n = len(s[keys[0]])
    pick = [np.clip(np.arange(n) - round(lag * rate), 0, n - 1) for lag in LAGS]
    return np.stack([s[k][i] for k in keys for i in pick], 1)


def ride(m, R, rate, body, soft=0.030):
    """Heading of the chest (radians), and tilt to the left and nod (degrees) of a head that rides on the motion ``m``."""
    joints = dict(sh="UpperArm.", hip="Thigh.", an="Foot.", wr="Hand.")
    P = {k + s: m.point(v + s) for k, v in joints.items() for s in "LR"}
    head = R["Head"]
    s = signs(P, np.unwrap(np.arctan2(head[:, 1, 0], head[:, 0, 0])), rate, body.thigh + body.shank)
    out = []
    for name, keys, base in (("side", SIDE, s["trunk_side"]), ("nod", NOD, s["trunk_fwd"])):
        f = RIDE[name]
        v = (table(s, keys, rate) - np.array(f["mean"])) / np.array(f["scale"]) @ np.array(f["weight"]) + f["level"]
        own = GAIN[name] * (v - f["follow"] * base * 10)
        own = MOST * np.tanh(gaussian_filter1d(own, soft * rate, mode="nearest") / MOST)
        v = FOLLOW[name] * f["follow"] * base * 10 + own
        out.append(v - (1 - LASTS[name]) * gaussian_filter1d(v, SLOW * rate, mode="nearest"))
    return _heading(P)[0], out[0], out[1]
