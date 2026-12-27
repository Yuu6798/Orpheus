"""Shapes of a hand, and how it sits on the forearm."""

import numpy as np

from ..hands import fingers
from ..kinematics import X, Y, Z, blend, mv, swing, turn, unit
from . import limb

# How far the fingers are curled in every shape (0 straight, 1 closed).
CURL = {
    "open": 0.02,
    "relaxed": 0.24,
    "spread": 0.04,
    "fist": 0.96,
    "point": 0.87,
    "clap": 0.045,
    "pinch": 0.44,
    "heart": 0.09,
    "loose_fist": 0.96,
    "loose_point": 0.87,
    "laid": 0.16,
}
SHUT = ("fist", "loose_fist")  # shapes without a finger that sticks out
# Seconds a loose hand trails its forearm; the others follow at once.
DRAG = {"relaxed": 0.034, "spread": 0.032, "open": 0.026}
# How firmly the hand is held on its wrist, as the frequency (Hz) of a spring: about 4 loose, about 11 in a fist.
WRIST = {"relaxed": 4.3, "spread": 4.8, "open": 5.4, "point": 9.0, "fist": 9.5, "clap": 11.0, "laid": 9.0}
# Yaw and pitch (degrees) of the fingers against the hand.
SPREAD = {
    "pinch": {"Thumb": (-24, 30), "Index": (-18, 32)},
    "spread": {"Index": (-18, -9), "Middle": (-6, -5), "Ring": (8, -4), "Little": (23, -2)},
    "heart": {"Thumb": (-42, 17), "Index": (-22, 31), "Middle": (-8, 34), "Ring": (4, 39), "Little": (15, 45)},
    "clap": {"Index": (-3, 1), "Middle": (-1, 1), "Ring": (1, 2), "Little": (3, 3)},
}
# A closed fist, for hands with two joints in every finger: yaw, first joint, second joint (degrees).
CLOSED = {"Index": (2, 84, 106), "Middle": (0, 86, 108), "Ring": (-2, 86, 108), "Little": (-4, 84, 106)}
# Directions of the two bones of the right thumb: over the closed fingers, and along the edge of the palm.
THUMB_OVER = ((-0.69, -0.19, -0.71), (-0.55, 0.80, -0.22))
THUMB_SIDE = ((-0.86, -0.50, -0.06), (-0.93, -0.36, -0.06))
# A hand laid on a hip: palm, fingers and thumb touch it. ``LAID``: degrees for both bones of the thumb, away from the
# fingers, towards the palm, and how much more towards the palm for a ``curl`` of 1. ``FAN``: a hip gets wider downwards,
# so the index finger bends this much more in each joint than the middle of the hand, and the little finger less.
LAID = ((15.0, 0.0, 40.0), (15.0, 34.0, 100.0))
FAN = 11.4


def attitude(pose, u, v, sign, fore, law):
    """The rotation of the hand in a written pose.

    ``wrist``: turn of the forearm (0 = thumb up when the elbow is bent, + = palm down), bend towards the palm,
    and bend towards the thumb, in degrees. ``fingers`` and ``palm``: where the fingers point and the palm looks
    (right arm, frame of the chest). Neither: a hand that simply prolongs the forearm.
    """
    mirror = np.array([-sign, 1, 1])
    if "wrist" in pose:
        frame, _ = limb.attitude(u[None], v[None], law, (0.545 * u + 0.455 * v)[None] * limb.ARM)
        hinge = sign * frame[0, :, 2]
        hinge = unit(hinge - v * (hinge @ v))
        turned, flexed, aside = pose["wrist"]
        p = hinge * np.cos(np.radians(turned)) + sign * np.cross(v, hinge) * np.sin(np.radians(turned))
        x, z = sign * v, -p
        return np.stack([x, np.cross(z, x), z], 1) @ turn(Z, -sign * aside) @ turn(Y, sign * flexed)
    if "fingers" in pose:
        x = sign * unit(np.array(pose["fingers"]) * mirror)
        y = unit(np.cross(np.array(pose["palm"]) * mirror, x))
        return np.stack([x, y, np.cross(x, y)], 1)
    return fore @ turn(Y, sign * 6) @ turn(X, -sign * 8)


def _thumb(hand, sign, rest, aim, j):
    mirror = np.array([-sign, 1.0, 1.0])
    return hand @ swing(unit(np.array(rest[j - 1]) * mirror)[None], unit(np.array(aim[j - 1]) * mirror)[None])[0]


def _laid(hand, sign, rest, curl, j):
    """The thumb of a hand that lies on something."""
    mirror = np.array([-sign, 1.0, 1.0])
    away, down, more = np.radians(LAID[j - 1])
    down = down + more * np.asarray(curl)
    aim = np.stack([-np.cos(away) * np.cos(down), -np.sin(away) * np.cos(down), -np.sin(down)], -1)
    return hand @ swing(np.broadcast_to(unit(np.array(rest[j - 1]) * mirror), aim.shape), aim * mirror)


def shape(hand, sign, curl, mixed, names, thumb):
    """Rotations of all fingers. ``mixed`` blends one number for every row of the sheet over the frames.

    ``thumb``: directions of the two bones of the right thumb in the character's bind pose.
    """

    def amount_of(name):
        return mixed([float(n == name) for n in names])

    out = fingers(hand, sign, curl, np.c_[mv(hand, sign * X), amount_of("loose_point")])
    # Local shaping of the palm: a pinch, a spread, a heart or a clap without twisting the wrist.
    for name, targets in SPREAD.items():
        amount = amount_of(name)
        if not amount.any():
            continue
        for finger, (yaw, pitch) in targets.items():
            p = hand @ turn(Z, sign * yaw) @ turn(Y, sign * pitch)
            out[finger + "1"] = blend(out[finger + "1"], p, amount)
            bent = p @ turn(Y, sign * (48 if name in ("pinch", "heart") else 5))
            out[finger + "2"] = blend(out[finger + "2"], bent, amount)
    amount = amount_of("clap")
    if amount.any():
        for j in (1, 2):
            out[f"Thumb{j}"] = blend(out[f"Thumb{j}"], _thumb(hand, sign, thumb, THUMB_SIDE, j), amount)
    amount = amount_of("laid")
    if amount.any():
        for j in (1, 2):
            out[f"Thumb{j}"] = blend(out[f"Thumb{j}"], _laid(hand, sign, thumb, curl, j), amount)
            for h, finger in enumerate(("Index", "Middle", "Ring", "Little")):
                more = turn(Y, sign * j * FAN * (1 - h / 1.5))
                out[finger + str(j)] = blend(out[finger + str(j)], hand @ more @ hand.swapaxes(1, 2) @ out[finger + str(j)], amount)
    for name in ("fist", "point"):
        amount = amount_of(name)
        if amount.any():
            _close(out, hand, sign, thumb, name == "point", amount)
    return out


def _close(out, hand, sign, thumb, pointing, amount):
    """A real fist, or one straight finger over a real fist."""
    for finger, bend in CLOSED.items():
        yaw, one, two = (0, -2, 3) if pointing and finger == "Index" else bend
        # Joint by joint. Both joints together bend past 180 degrees, and there the short way round is backwards:
        # the end of the finger would flip through the back of the hand.
        old, tip = out[finger + "1"], out[finger + "2"]
        out[finger + "1"] = blend(old, hand @ turn(Z, sign * yaw) @ turn(Y, sign * one), amount)
        closed = np.broadcast_to(turn(Y, sign * two), old.shape)
        out[finger + "2"] = out[finger + "1"] @ blend(old.swapaxes(1, 2) @ tip, closed, amount)
    for j in (1, 2):
        out[f"Thumb{j}"] = blend(out[f"Thumb{j}"], _thumb(hand, sign, thumb, THUMB_OVER, j), amount)


def forearm_part(hand, wrist=12.0, soft=25.0):
    """Degrees of the hand's turn about the forearm's long axis that belong to the forearm.

    Turning the palm is the work of the forearm; the wrist itself keeps no more than ``wrist``.
    """
    w = np.sqrt(np.maximum(0.0, 1 + hand[:, 0, 0] + hand[:, 1, 1] + hand[:, 2, 2])) / 2
    x = (hand[:, 2, 1] - hand[:, 1, 2]) / np.maximum(4 * w, 1e-9)
    roll = np.rad2deg(np.unwrap(2 * np.arctan2(x, w)))
    return roll - wrist * np.tanh(roll / soft)
