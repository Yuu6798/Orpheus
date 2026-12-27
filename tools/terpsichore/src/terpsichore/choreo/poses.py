"""Where a hand can be: the poses a sheet may name.

A pose is written for the right arm; the left arm is its mirror image. Every direction is (out, front, up): away
from the middle of the body, to the front, upwards. A written pose has

* ``at``      the place of the wrist in arm lengths (1 = the whole arm), from the shoulder. With ``about`` it is
              measured from another mark, so that hands meet and rest where they should on every body: ``middle``
              (between the shoulders), ``hip`` (the hip joint of that side) or ``head`` (the joint of the head);
* ``elbow``   the direction the elbow points to, and ``elbow_share``, how much of that is kept against the
              place where an elbow goes by itself (1 = all of it);
* the hand:   ``wrist`` = degrees the forearm is turned (+ palm down), bent to the palm, bent to the thumb;
              or ``fingers`` and ``palm`` = where the fingers point and where the back of the hand looks (the
              palm itself looks the other way: (0, -1, 0) shows it to the front, (0, 0, 1) to the floor);
* ``hand``    the shape of the hand if a row of the sheet does not say another;
* ``feel``    options that belong to the pose whoever uses it (``strokes.MANNER``, ``arms.Arm``): a fist on the
              hip is held there (``pin``), a hanging arm follows gravity and not the chest (``plumb``).

Wrists are bent on purpose. A hand that only prolongs the forearm is the first thing that looks like a doll.
"""

import numpy as np

from ..motion import number
from . import limb

MARKS = ("shoulder", "middle", "hip", "head")
FIELDS = {"at", "about", "elbow", "elbow_share", "wrist", "fingers", "palm", "hand", "feel", "note"}
OUT = np.array([-1.0, -1.0, 1.0])  # (out, front, up) of the right arm in the frame of the chest: x left, y back, z up
ELBOW = (0.5, -0.4, -0.75)  # where an elbow points if nothing is written
NEARLY = 0.0063  # share of the arm by which the longest reach stays short of a straight arm

POSES = dict(
    rest=dict(
        at=(0.378, 0.151, -0.832), elbow=(0.8, -0.6, -0.1), elbow_share=0.3, wrist=(8, 18, -8), hand="relaxed",
        feel=dict(plumb=0.65),
    ),
    breath=dict(
        at=(0.542, 0.265, -0.757), elbow=(0.8, -0.55, -0.2), elbow_share=0.4, wrist=(6, 21, -8), hand="relaxed",
        feel=dict(plumb=0.5),
    ),
    wind_up=dict(
        at=(0.378, -0.378, -0.593), elbow=(0.65, -1, 0.05), elbow_share=0.55, wrist=(-22, -18, 8), hand="fist",
    ),
    low_front=dict(
        at=(0.189, 0.378, -0.631), elbow=(0.45, -0.9, -0.3), elbow_share=0.4, wrist=(-24, 13, -5), hand="fist",
    ),
    chin_front=dict(
        at=(0.189, 0.542, 0.202), elbow=(0.55, -0.1, -1), elbow_share=0.4, wrist=(4, 5, 0), hand="fist",
    ),
    fist_up=dict(at=(0.214, 0.189, 0.938), elbow=(1, 0.2, 0), wrist=(48, -10, 5), hand="fist"),
    hip=dict(
        at=(0.297, -0.045, 0.398), about="hip", elbow=(1, -0.32, 0.05), wrist=(2, 36, -3), hand="fist",
        feel=dict(pin=1.0),
    ),
    hip_out=dict(
        at=(0.247, 0.353, -0.429), elbow=(1, -0.5, -0.2), elbow_share=0.3, wrist=(4, -13, 5), hand="fist",
    ),
    chest_in=dict(
        at=(0.013, 0.593, -0.114), elbow=(1, 0.25, -0.55), elbow_share=0.4, wrist=(22, 39, -13), hand="relaxed",
    ),
    gather_high=dict(
        at=(0.239, 0.661, -0.126), about="middle", elbow=(1, 0.1, -0.55), elbow_share=0.4, wrist=(8, -13, 5),
        hand="relaxed",
    ),
    gather_low=dict(
        at=(0.39, 0.56, -0.424), about="middle", elbow=(1, -0.1, -0.6), elbow_share=0.4, wrist=(-34, 10, -3),
        hand="relaxed",
    ),
    point_ready=dict(
        at=(0.277, 0.328, 0.24), elbow=(1, -0.25, -0.4), elbow_share=0.5, wrist=(30, -21, 13), hand="point",
    ),
    point_front=dict(
        at=(0.404, 0.878, -0.03), elbow=(0.6, -0.1, -0.8), fingers=(0.42, 0.907, -0.02), palm=(0, 0, 1),
        hand="point",
    ),
    run_up=dict(
        at=(0.151, 0.542, 0.232), elbow=(0.75, -0.05, -1), elbow_share=0.2, wrist=(6, -23, 10), hand="fist",
        feel=dict(bow=0.15),
    ),
    run_up_low=dict(
        at=(0.214, 0.454, 0.02), elbow=(0.75, -0.05, -1), elbow_share=0.2, wrist=(2, -18, 8), hand="fist",
        feel=dict(bow=0.15),
    ),
    run_down=dict(
        at=(0.24, 0.378, -0.835), elbow=(0.8, -0.7, -0.1), elbow_share=0.3, wrist=(16, 10, -16), hand="fist",
        feel=dict(bow=0.15),
    ),
    run_down_back=dict(
        at=(0.341, 0.177, -0.792), elbow=(0.8, -0.7, -0.1), elbow_share=0.3, wrist=(20, 8, -13), hand="fist",
        feel=dict(bow=0.15),
    ),
    side_high=dict(
        at=(0.772, 0.245, 0.553), elbow=(0.3, -0.4, -0.9), elbow_share=0.7, fingers=(0.72, 0.22, 0.66),
        palm=(0, -1, 0.2), hand="open",
    ),
    side_up=dict(
        at=(0.933, 0.247, 0.151), elbow=(0.1, -0.5, -1), elbow_share=0.5, fingers=(0.8, 0.24, 0.55),
        palm=(0, -1, 0.25), hand="open",
    ),
    side=dict(
        at=(0.945, 0.259, 0.039), elbow=(0.1, -0.5, -1), elbow_share=0.5, fingers=(0.9, 0.28, 0.34),
        palm=(0, -1, 0.25), hand="open",
    ),
    side_down=dict(
        at=(0.933, 0.265, -0.101), elbow=(0.1, -0.5, -1), elbow_share=0.5, fingers=(0.93, 0.34, 0.14),
        palm=(0, -1, 0.3), hand="open",
    ),
    side_low=dict(
        at=(0.694, 0.252, -0.593), elbow=(0.3, -0.8, -0.4), elbow_share=0.5, wrist=(14, 23, -8), hand="open",
    ),
    side_front=dict(
        at=(0.832, 0.454, -0.088), elbow=(0.2, -0.5, -1), elbow_share=0.4, wrist=(40, 10, -8), hand="open",
    ),
    side_back=dict(
        at=(0.858, -0.05, -0.227), elbow=(0.2, -0.6, -1), elbow_share=0.4, wrist=(18, 18, -5), hand="open",
    ),
    wide=dict(
        at=(0.941, 0.193, 0.193), elbow=(0.1, -0.4, -1), elbow_share=0.5, fingers=(0.94, 0.2, 0.27),
        palm=(-0.12, -0.99, -0.139), hand="open",
    ),
    cross_out=dict(
        at=(-0.051, 0.757, 0.088), about="middle", elbow=(1, 0.3, -0.1), elbow_share=0.45, wrist=(22, 21, -10),
        hand="open",
    ),
    cross_in=dict(
        at=(0.012, 0.618, -0.358), about="middle", elbow=(1, 0.18, -0.3), elbow_share=0.45, wrist=(4, 23, -10),
        hand="open",
    ),
    clap=dict(
        at=(0.09, 0.681, -0.088), about="middle", elbow=(1, -0.05, -0.6), elbow_share=0.3,
        fingers=(0, 0.62, 0.78), palm=(1, 0.06, 0), hand="clap",
    ),
    diag_up=dict(
        at=(0.757, 0.202, 0.605), elbow=(0.3, -0.4, -0.9), fingers=(0.77, 0.2, 0.6), palm=(0, -1, 0.25),
        hand="open",
    ),
    diag_down=dict(
        at=(0.732, 0.189, -0.643), elbow=(0.3, -0.7, -0.2), fingers=(0.75, 0.18, -0.63),
        palm=(0.45, -0.45, 0.75), hand="open",
    ),
    burst=dict(
        at=(0.807, 0.29, 0.467), elbow=(0.3, -0.4, -0.9), elbow_share=0.7, fingers=(0.66, 0.18, 0.73),
        palm=(0, -1, 0.18), hand="spread",
    ),
    fall_high=dict(
        at=(0.883, 0.303, 0.126), elbow=(0.2, -0.4, -0.9), elbow_share=0.4, fingers=(0.8, 0.25, 0.54),
        palm=(0, -1, 0.3), hand="spread",
    ),
    fall_low=dict(
        at=(0.807, 0.328, -0.303), elbow=(0.3, -0.5, -0.8), elbow_share=0.4, fingers=(0.86, 0.32, 0.1),
        palm=(0, -0.8, 0.6), hand="spread",
    ),
    sweep_out=dict(
        at=(0.898, 0.328, -0.166), elbow=(0.6, -0.2, -1), elbow_share=0.4, wrist=(34, 18, -8), hand="open",
        feel=dict(plumb=0.75),
    ),
    sweep_mid=dict(
        at=(0.303, 0.53, -0.739), elbow=(0.6, -0.7, -0.4), elbow_share=0.4, wrist=(10, 21, -8), hand="relaxed",
    ),
    sweep_in=dict(
        at=(0.11, 0.646, -0.416), about="middle", elbow=(1, 0.1, -0.6), elbow_share=0.4, wrist=(-14, -23, 8),
        hand="open",
    ),
    call_in=dict(
        at=(0.269, 0.366, -0.315), about="head", elbow=(1, 0.1, -1.1), fingers=(-0.1, 0.14, 0.985),
        palm=(0.93, 0.36, 0.045), hand="relaxed", feel=dict(mouth=1.0, girdle=0.4),
    ),
    call_side=dict(
        at=(0.385, 0.378, -0.411), about="head", elbow=(1, 0.1, -1.1), fingers=(-0.02, 0.16, 0.985),
        palm=(0.9, 0.43, -0.052), hand="relaxed", feel=dict(mouth=0.8, girdle=0.4),
    ),
    voice_out=dict(
        at=(0.669, 0.593, 0.303), elbow=(0.4, -0.3, -1), elbow_share=0.5, fingers=(0.7, 0.55, 0.46),
        palm=(-0.35, -0.906, -0.423), hand="open",
    ),
    voice_far=dict(
        at=(0.757, 0.505, 0.416), elbow=(0.4, -0.3, -1), elbow_share=0.5, fingers=(0.72, 0.42, 0.55),
        palm=(-0.3, -0.9, 0.29), hand="open",
    ),
    drum_up=dict(
        at=(0.252, 0.416, 0.505), elbow=(1, 0.1, -0.75), elbow_share=0.6, wrist=(-30, -16, 18), hand="fist",
        feel=dict(bow=0.18),
    ),
    drum_mid=dict(
        at=(0.076, 0.57, 0.328), elbow=(1, 0.1, -0.75), elbow_share=0.6, wrist=(-20, -10, 13), hand="fist",
        feel=dict(bow=0.18),
    ),
    drum_down=dict(
        at=(0.189, 0.467, -0.747), elbow=(1, -0.75, 0.05), elbow_share=0.35, wrist=(-10, 8, -18), hand="fist",
        feel=dict(bow=0.18),
    ),
    melt=dict(
        at=(0.631, 0.479, -0.378), elbow=(0.6, -0.3, -0.8), elbow_share=0.4, wrist=(18, 34, -10), hand="relaxed",
    ),
    melt_low=dict(
        at=(0.681, 0.353, -0.505), elbow=(0.6, -0.3, -0.8), elbow_share=0.4, wrist=(16, 31, -10), hand="relaxed",
    ),
    one_ready=dict(
        at=(0.05, 0.429, -0.126), elbow=(1, -0.1, -0.5), elbow_share=0.4, wrist=(12, -18, 10), hand="point",
    ),
    one=dict(
        at=(0.189, 0.467, 0.618), elbow=(0.8, -0.2, -0.9), elbow_share=0.6, fingers=(0, 0.1, 1),
        palm=(0, -1, 0.1), hand="point",
    ),
    down_hit=dict(
        at=(0.341, 0.277, -0.87), elbow=(0.8, -0.8, 0), elbow_share=0.35, wrist=(8, 13, -18), hand="fist",
    ),
    up_ready=dict(
        at=(0.151, 0.479, 0.277), elbow=(1, -0.1, -0.5), elbow_share=0.5, wrist=(16, -23, 13), hand="point",
    ),
    point_up=dict(
        at=(0.265, 0.139, 0.923), elbow=(1, 0.1, -0.2), fingers=(0.22, 0.1, 0.97), palm=(0, -1, 0.1),
        hand="point",
    ),
    turn_in=dict(
        at=(0.259, 0.56, -0.05), about="middle", elbow=(1, 0.2, -0.5), elbow_share=0.4, wrist=(14, -16, 8),
        hand="fist",
    ),
    turn_in_low=dict(
        at=(0.264, 0.568, -0.416), about="middle", elbow=(1, 0, -0.4), elbow_share=0.4, wrist=(6, -13, 5),
        hand="fist",
    ),
    high_v=dict(
        at=(0.593, 0.227, 0.744), elbow=(1, -0.3, -0.3), elbow_share=0.6, fingers=(0.54, 0.22, 0.82),
        palm=(0, -1, 0.25), hand="spread",
    ),
    push=dict(
        at=(0.227, 0.82, -0.025), elbow=(0.6, -0.2, -0.8), elbow_share=0.4, wrist=(62, -52, 0), hand="open",
    ),
    crown=dict(at=(0.303, 0.227, 0.883), elbow=(1, 0.1, 0), elbow_share=0.5, wrist=(40, 16, 0), hand="open"),
    # Arms for a dance that shows the feet: small, below the chest, swinging against the legs.
    jog_front=dict(
        at=(0.20, 0.47, -0.27), elbow=(0.6, -0.5, -1), elbow_share=0.3, wrist=(4, -14, 6), hand="loose_fist",
        feel=dict(bow=0.15),
    ),
    jog_low=dict(
        at=(0.25, 0.42, -0.48), elbow=(0.6, -0.6, -0.9), elbow_share=0.3, wrist=(4, -10, 5), hand="loose_fist",
        feel=dict(bow=0.15),
    ),
    jog_back=dict(
        at=(0.36, -0.08, -0.74), elbow=(0.6, -1, -0.2), elbow_share=0.35, wrist=(18, 12, -12), hand="loose_fist",
        feel=dict(bow=0.15),
    ),
    swing_out=dict(
        at=(0.63, 0.24, -0.55), elbow=(0.4, -0.8, -0.5), elbow_share=0.4, wrist=(18, 26, -10), hand="relaxed",
        feel=dict(plumb=0.4),
    ),
    hip_low=dict(
        at=(0.36, -0.02, 0.19), about="hip", elbow=(1, -0.7, -0.3), wrist=(0, 30, -4), hand="relaxed",
        feel=dict(pin=1.0),
    ),
)


def mark(who, about):
    """A mark on the body that stands straight, seen from the right shoulder (metres, frame of the chest)."""
    still = {k: np.eye(3)[None] for k in ("Hips", "Spine", "Chest", "UpperChest")}
    shoulder = who.shoulder_on(still, np.eye(3)[None], -1)[0]
    if about == "middle":
        return shoulder * [-1, 0, 0]
    if about == "hip":
        return who.hip * [-1, 1, 1] - shoulder
    if about == "head":
        return who.head_rest - shoulder
    return np.zeros(3)


def check(name, pose):
    """Refuse a pose that cannot be read."""
    if not isinstance(pose, dict) or set(pose) - FIELDS or "at" not in pose:
        raise ValueError(f"pose {name}: needs at, and may have {', '.join(sorted(FIELDS - {'at'}))}")
    if pose.get("about", "shoulder") not in MARKS:
        raise ValueError(f"pose {name}: about must be one of {', '.join(MARKS)}")
    if ("fingers" in pose) != ("palm" in pose) or ("fingers" in pose and "wrist" in pose):
        raise ValueError(f"pose {name}: write either wrist, or fingers and palm")
    for key in ("at", "elbow", "wrist", "fingers", "palm"):
        v = np.asarray(pose.get(key, (1, 1, 1)))
        if v.shape != (3,) or v.dtype.kind not in "if" or not np.isfinite(v).all() or (key != "wrist" and not v.any()):
            raise ValueError(f"pose {name}: {key} has to be three numbers, and a direction is not 0 0 0")
    number(pose.get("elbow_share", 1.0), f"pose {name}: elbow_share", 0, 1)
    if not isinstance(pose.get("feel", {}), dict):
        raise ValueError(f"pose {name}: feel holds options of the arms")


def directions(pose, who):
    """Directions of the upper arm and the forearm of the right arm (frame of the chest) that put the hand there."""
    arm = who.upper + who.fore
    up, fore = who.upper / arm, who.fore / arm
    t = mark(who, pose.get("about", "shoulder")) / arm + np.asarray(pose["at"], float) * OUT
    d = np.linalg.norm(t)
    if d > 1 - NEARLY:
        t, d = t * ((1 - NEARLY) / d), 1 - NEARLY
    d = max(d, abs(up - fore) + NEARLY)
    a = t / np.linalg.norm(t)
    own = who.elbow(-1)(t[None] * limb.ARM)[0]
    want = np.asarray(pose.get("elbow", ELBOW), float) * OUT
    want = want - a * (want @ a)
    want /= max(np.linalg.norm(want), 1e-9)
    turn = np.arctan2(np.cross(own, want) @ a, own @ want) * pose.get("elbow_share", 1.0)
    pole = own * np.cos(turn) + np.cross(a, own) * np.sin(turn)
    along = (up**2 + d**2 - fore**2) / (2 * d)
    elbow = a * along + pole * np.sqrt(max(0.0, up**2 - along**2))
    return elbow / up, (a * d - elbow) / fore


def row(pose, who):
    """What ``arms.Arm`` wants to know about a pose."""
    upper, fore = directions(pose, who)
    out = dict(upper=upper.tolist(), fore=fore.tolist())
    if "wrist" in pose:
        out["wrist"] = list(pose["wrist"])
    if "fingers" in pose:
        out.update({k: (np.asarray(pose[k], float) * OUT).tolist() for k in ("fingers", "palm")})
    return out
