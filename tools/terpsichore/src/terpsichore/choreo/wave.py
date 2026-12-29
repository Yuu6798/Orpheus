"""A wave that runs through both arms, written as rows for a sheet.

It enters at the fingertips of one hand and leaves at those of the other: finger, wrist, elbow, shoulder, the middle
of the body, shoulder, elbow, wrist, finger, one after the other in equal steps of time. (In a filmed dancer the
steps from joint to joint were equal within two frames of sixty, although the bones between them are not equally
long.) Every joint rises while the wave is in it and dips a little before and after. The elbow never bends below the
line from shoulder to hand: a hinge that points up cannot, and that is what makes a wave look like one.

``rows`` returns the poses and the rows; both go into the sheet. The arms keep to the horizon and not to the chest.
"""

import numpy as np

OTHER = {"R": "L", "L": "R"}
LINKS = dict(upper=0.525, fore=0.475, hand=0.36)  # arm lengths
LIFT = dict(tip=0.05, wrist=0.13, elbow=0.20)  # arm lengths a joint rises while the wave is in it
BASE = dict(upper=-4.0, fore=-2.0, hand=2.0)  # degrees above the horizon while nothing passes
SHRUG = 11.0  # degrees the shoulder rises
CROOK = 9.0  # degrees an elbow stays bent, with its point up
WRIST = 44.0  # degrees a wrist bends at most


def pulse(x):
    """How much a joint rises, ``x`` steps after the wave was in it: up once, with a small dip before and after."""
    return (1 - x * x / 2.4) * np.exp(-x * x / 2)


def pose(phase, *, front=20.0, size=1.0):
    """One arm while the wave is ``phase`` steps from its fingertips: 0 in the fingers, 1 in the wrist, 3 in the shoulder."""
    y = {name: size * LIFT[name] * pulse(phase - k) for k, name in enumerate(("tip", "wrist", "elbow"))}

    def slope(name, a, b):
        return BASE[name] + np.degrees(np.arcsin(np.clip((b - a) / LINKS[name], -0.9, 0.9)))

    upper = slope("upper", 0.0, y["elbow"])
    fore = min(slope("fore", y["elbow"], y["wrist"]), upper - CROOK)
    hand = np.clip(slope("hand", y["wrist"], y["tip"]), fore - WRIST, fore + WRIST)
    out = np.array([np.cos(np.radians(front)), np.sin(np.radians(front)), 0.0])

    def way(angle):
        a = np.radians(angle)
        return np.cos(a) * out + np.array([0, 0, np.sin(a)])

    def rounded(v):
        return [round(float(x), 4) for x in v]

    elbow = LINKS["upper"] * way(upper)
    at = elbow + LINKS["fore"] * way(fore)
    line = at / np.linalg.norm(at)
    point = elbow - line * (elbow @ line)
    return dict(
        at=rounded(at), elbow=rounded(point / np.linalg.norm(point)), fingers=rounded(way(hand)),
        palm=rounded(way(hand + 90)), hand="open",
        feel=dict(part=0, apart=0, bow=0, plumb=1, grip=0.004, weight=0, girdle=0.6, firm=1.8,
                  shrug=round(float(SHRUG * size * max(0.0, pulse(phase - 3))), 2)),
    )  # fmt: skip


def rows(start, end, first="L", *, step=0.2, before=0.0, after=0.0, name="wave", **shape):
    """Poses and rows of a wave that enters at the hand ``first`` on beat ``start`` and leaves at the other on ``end``.

    ``before``, ``after``: beats during which the arms already, or still, wait on the line. ``shape``: see ``pose``.
    """
    if not end - start > 0.5 or not step > 0.05:
        raise ValueError("a wave needs half a beat at least, and rows that are a twentieth of a beat apart")
    n = max(4, round((end - start) / step))
    beats = [start + (end - start) * i / n for i in range(n + 1)]
    if before:
        beats.insert(0, start - before)
    if after:
        beats.append(end + after)
    poses, out = {}, []
    for k, beat in enumerate(beats):
        done = 8 * (beat - start) / (end - start)
        for arm, phase in ((first, done), (OTHER[first], 8 - done)):
            label = f"{name}_{arm}{k}"
            poses[label] = pose(phase, **shape)
            out.append(dict(beat=round(beat, 4), arm=arm, pose=label, how="pass"))
    return poses, out
