"""Standing, and alive: the loop that a figure goes through in the viewer while it stands in the posture it was drawn in.

Nobody who stands stands still. The chest fills in two fifths of a breath and empties in three, the shoulders rise
with it, the head stays level over it, and the weight drifts a little over the feet. All of it is about a degree: it
should be felt more than seen.

The hips, the legs and the feet do not move at all, so nothing can slide on the floor.
"""

import numpy as np

from ..rig import quaternion as Q
from ..rig.skeleton import frames
from .posing import SIGN, turned

SECONDS = 4.4  # one breath of a body at rest
FILLS = 0.4  # the share of a breath that goes in
REST = 0.4  # how full the chest is in the posture that the figure was drawn in
BREEZE = 0.15  # metres per second: enough that hair and cloth are not of wood, and too little to lean on

# Degrees at a full chest against the bone before: the trunk opens, and the neck and the head make up for it
OPENS = {"Spine": -0.3, "Chest": -0.65, "UpperChest": -0.85, "Neck": 0.8, "Head": 0.7}
RISES = 1.5  # degrees that a collar bone rises. The upper arm turns back by most of that, and keeps hanging


def wave(phase, turns, begins):
    """A slow drift that closes with the loop: it goes round `turns` times in it."""
    return np.sin(2 * np.pi * turns * phase + begins)


def filled(phase):
    """How full the chest is over one breath, 0 to 1 and back."""
    k = np.asarray(phase) % 1
    goes_in, goes_out = k / FILLS, (k - FILLS) / (1 - FILLS)
    return np.where(k < FILLS, 0.5 - 0.5 * np.cos(np.pi * goes_in), 0.5 + 0.5 * np.cos(np.pi * goes_out))


def breathing(skeleton, fps=(30, 1), *, breaths=3, much=1.0, breeze=BREEZE):
    """The loop: (matrices of every frame, the air that hair and cloth feel in metres per second, across and back).

    breaths  in one loop. The body drifts once to three times in it, so with more of them it repeats less often
    much     1 is a body at rest, 2 is out of breath
    """
    if breaths < 1 or breaths != int(breaths):
        raise ValueError("a loop needs one whole breath or more")
    n = round(breaths * SECONDS * fps[0] / fps[1])
    t = np.arange(n) / n
    air = much * (filled(breaths * t) - REST)
    side = much * (0.6 * wave(t, 1, 1.3) + 0.3 * wave(t, 2, 0.0))  # the weight, over one foot and the other
    front = much * 0.3 * wave(t, 2, 0.4)
    look = much * (1.5 * wave(t, 1, 0.5) + 0.8 * wave(t, 2, 2.0))  # the head turns, nods and leans by itself
    nod = much * (0.8 * wave(t, 1, 1.0) + 0.35 * wave(t, 3, 0.0))
    lean = much * 0.9 * wave(t, 1, 2.6)
    opens = {bone: degrees * air for bone, degrees in OPENS.items()}
    turns = {  # to the left, forward, down on the left side
        "Spine": turned(0, opens["Spine"] + front, side),
        "Chest": turned(0.1 * look, opens["Chest"], -0.5 * side),
        "UpperChest": turned(0.1 * look, opens["UpperChest"], -0.3 * side),
        "Neck": turned(0.3 * look, opens["Neck"] + 0.35 * nod, 0.4 * lean - 0.1 * side),
        "Head": turned(0.5 * look, opens["Head"] + 0.65 * nod - 0.6 * front, 0.6 * lean - 0.1 * side),
    }
    for s, k in SIGN.items():
        turns[f"Clavicle.{s}"] = turned(0, 0, -k * RISES * air)
        turns[f"UpperArm.{s}"] = turned(0, -0.7 * front, 0.73 * k * RISES * air - 0.5 * side)
    blows = breeze * (0.55 + 0.3 * wave(t, 2, 0.0) + 0.15 * wave(t, 3, 2.0))
    root = np.broadcast_to(skeleton.rest[0], (n, 3))
    return (
        frames(skeleton, root, {bone: Q.matrix(q) for bone, q in turns.items()}, local=True),
        np.stack([blows, 0.35 * blows], 1),
    )
