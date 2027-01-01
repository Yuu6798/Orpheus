"""Shapes of a hand, and the order in which its fingers close: the little finger first, the thumb last."""

import numpy as np

from .geometry import cross, ease, matrix, mv, unit
from .skeleton import DIGITS, SIGN

# Degrees for each finger: at the knuckle, the middle joint, the last joint, and spread towards the thumb.
SHAPES = {
    "relaxed": ((10, 14, 10, 10), (18, 24, 14, 3), (24, 30, 18, 0), (29, 36, 22, -3), (34, 40, 25, -7)),
    "fist": ((38, 46, 42, -6), (84, 96, 62, 0), (86, 98, 64, 0), (88, 99, 66, -2), (90, 100, 68, -4)),
    "grip": ((30, 38, 30, -4), (62, 74, 46, 1), (68, 80, 52, 0), (74, 85, 56, -1), (78, 88, 60, -3)),
    "thumb_out": ((4, -4, -4, 18), (64, 76, 48, 2), (72, 84, 54, 0), (78, 88, 58, -2), (82, 92, 62, -4)),
    "spread": ((-8, 4, 4, 26), (-6, 10, 6, 12), (-8, 8, 5, 3), (-5, 12, 8, -8), (-3, 14, 10, -18)),
    "open": ((6, 8, 8, 16), (8, 14, 8, 6), (14, 20, 12, 0), (20, 26, 16, -4), (26, 32, 20, -10)),
}
LATE = {"Little": 0.0, "Ring": 0.011, "Middle": 0.022, "Index": 0.033, "Thumb": 0.040}


def bends(row, t):
    """[frames, 5 fingers, 4 angles] for a row of (begin, end, shape)."""
    out = np.broadcast_to(np.array(SHAPES[row[0][2]], float), (len(t), 5, 4)).copy()
    for begin, end, name in row[1:]:
        goal = np.array(SHAPES[name], float)
        for k, digit in enumerate(DIGITS):
            closing = goal[k, :2].sum() >= np.array(SHAPES["open"][k][:2]).sum()
            late = LATE[digit] if closing else 0.040 - LATE[digit]
            u = ease((t - begin - late) / max(end - begin, 1e-3))[:, None]
            out[:, k] += (goal[k] - out[:, k]) * u
    return out


def curl(rig, side, wrist, hand, row, t):
    """Yield (name, points, turns) for the fifteen finger bones of a hand."""
    (far, thumb, palm), sign = rig.hands[side][0].T, SIGN[side]
    angles = np.radians(bends(row, t))
    for k, digit in enumerate(DIGITS):
        names = [f"{digit}{i}.{side}" for i in (1, 2, 3)]
        knuckle, middle, last, spread = angles[:, k].T
        if k == 0:
            # The thumb first comes around in front of the palm, then it bends towards the index finger.
            first = sign * far
            way = unit(rig.way(names[0], names[1]))
            fold = unit(cross(way, 0.55 * palm - 0.8 * thumb + 0.35 * far))
        else:
            first = fold = -sign * thumb
        local = matrix(first * knuckle[:, None]) @ matrix(sign * palm * spread[:, None])
        at, now = wrist + mv(hand, rig.offset(names[0])), hand @ local
        yield names[0], at, now
        for name, bend in ((names[1], middle), (names[2], last)):
            at = at + mv(now, rig.offset(name))
            now = now @ matrix(fold * bend[:, None])
            yield name, at, now
