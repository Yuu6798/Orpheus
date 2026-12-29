"""What the choreography has to know about the body that will dance it.

The dance is worked out on Terpsichore's own dancer and then moved onto a character. Arms, legs and head of
the two differ, so hands would miss the hip and the support point would leave the shoe, unless the choreography
already knows the character. Almost everything is read from the character's bind pose: the lengths of trunk and
arms, the way the thumb points, the outline of the soles. What a bind pose cannot tell (clothes, thick sleeves,
a stiff collar, horns) may be written in a small file. Without it the arms are bare.
"""

from dataclasses import replace

import numpy as np

from ..biomechanics import balance
from ..kinematics import X, blend, fraction, mv, swing, unit
from ..motion import labels, number
from ..retarget import neutral_pitch, retarget
from . import limb
from .footwork import pad

SCHEMA = "terpsichore-character/0.1"
FIELDS = {"schema_version", "clothes", "hand", "keep_out", "collar_deg", "press_m", "elbow"}
KEEP_OUT = {"torso", "head", "above", "hair", "margin"}
BALL = 0.090  # metres from the dancer's ankle forward to the joint of the toes
HEELS = (0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.75, 1.5, 3, 4, 5, 6, 8, 10, 13, 17, 25, 40)  # degrees a heel is raised
MASS = 60.0  # kg. Balance does not depend on the mass of a body; the weights of the solver are written for this one
FIT = -0.005, 0.15  # the dancer's legs may be this much (metres) shorter, or this share longer, than the character's
LEG_ROOM = 0.004, 0.006  # metres left below a straight leg (see ``retarget``): the sheet plans the height itself
# A bare hand, as balls: along the hand from the wrist, towards the thumb, towards the palm, half thickness
# there (metres of an arm of 0.40 m), and whether it is there only while the fingers are open.
HAND = (
    (-0.110, 0, 0, 0.030, 0), (-0.060, 0, 0, 0.026, 0), (0.0, 0, 0, 0.024, 0), (0.050, 0, 0, 0.026, 0),
    (0.088, 0, 0, 0.026, 0), (0.135, 0.020, 0, 0.012, 1), (0.135, -0.022, 0, 0.012, 1), (0.170, 0, 0, 0.010, 1),
    (0.055, 0.045, 0.030, 0.012, 1), (0.082, 0.066, 0.044, 0.010, 1),
)  # fmt: skip


def contact_patch(samples, tip, heel, near=0.0005):
    """How far a sole touches the floor in front of and behind the joint of the toes, with the heel up by ``heel`` degrees.

    The toes stay flat. ``samples``: the sole's points (forward -Y, height, toe weight) seen from the ankle;
    ``tip``: the joint of the toes seen from the ankle.
    """
    y, z, w = samples.T
    y0, z0 = tip[1:]
    a = np.radians(heel)
    theta = a - 2 * np.arctan2(w * np.sin(a / 2), 1 - w + w * np.cos(a / 2))
    joint = y0 * np.cos(a) - z0 * np.sin(a)
    along = joint + (y - y0) * np.cos(theta) - (z - z0) * np.sin(theta)
    up = y0 * np.sin(a) + z0 * np.cos(a) + (y - y0) * np.sin(theta) + (z - z0) * np.cos(theta)
    on = up < up.min() + near
    return joint - along[on].min(), along[on].max() - joint


def wrap(points, centre=(0.0, 0.02), z0=None, dz=0.02, da=10.0):
    """A table for ``clothes`` from the vertices of a jacket or a skirt in the bind pose (metres): how far they reach."""
    p = np.asarray(points, float)
    x, y = p[:, 0] - centre[0], p[:, 1] - centre[1]
    z0 = float(np.floor(p[:, 2].min() / dz) * dz) if z0 is None else z0
    row, col = ((p[:, 2] - z0) / dz).astype(int), (np.degrees(np.arctan2(y, x)) % 360 / da).astype(int)
    table = np.full((row.max() + 1, round(360 / da)), np.nan)
    np.fmax.at(table, (row, col), np.hypot(x, y))
    return dict(z0=z0, dz=dz, da=da, r=[[None if np.isnan(v) else round(float(v), 4) for v in r] for r in table])


def _numbers(value, *shape):
    """Whether these are finite numbers of this shape. None: at least one."""
    try:
        v = np.asarray(value)
    except ValueError:  # rows of different lengths
        return False
    if v.dtype.kind not in "iuf" or v.ndim != len(shape):
        return False
    return all(n > 0 if m is None else n == m for n, m in zip(v.shape, shape, strict=True)) and bool(np.isfinite(v).all())


def _checked(notes):
    """The optional file, refused with a reason instead of a crash far inside the calculation."""
    notes = dict(notes or {})
    if set(notes) - FIELDS or notes.get("schema_version", SCHEMA) != SCHEMA:
        raise ValueError(f"a character file needs schema_version {SCHEMA} and only {', '.join(sorted(FIELDS))}")
    for name, size in (("press_m", 2), ("collar_deg", 4)):
        if name in notes and not _numbers(notes[name], size):
            raise ValueError(f"{name} needs {size} numbers")
    if "hand" in notes and not _numbers(notes["hand"], None, 5):
        raise ValueError("hand: every ball needs along, towards the thumb, towards the palm, half thickness, open only")
    clothes = notes.get("clothes")
    if clothes is not None:
        fields = set(clothes) if isinstance(clothes, dict) else set()
        if not {"centre", "top", "low"} <= fields <= {"centre", "top", "low", "air"} or not _numbers(clothes["centre"], 2):
            raise ValueError("clothes needs centre (x, y), top and low, and may have air")
        air = clothes.get("air", {})
        if not isinstance(air, dict) or set(air) - {"top", "low"} or not all(_numbers(v) for v in air.values()):
            raise ValueError("clothes.air: metres for top and low")
    keep_out = notes.get("keep_out")
    if keep_out is not None and (not isinstance(keep_out, dict) or set(keep_out) != KEEP_OUT):
        raise ValueError("keep_out needs torso, head, above, hair and margin")
    return notes


def _table(g, name):
    if not isinstance(g, dict) or set(g) != {"z0", "dz", "da", "r"} or not _numbers([g[k] for k in ("z0", "dz", "da")], 3):
        raise ValueError(f"clothes.{name} needs z0, dz, da and r")
    if min(g["dz"], g["da"]) <= 0:
        raise ValueError(f"clothes.{name}: dz and da are the steps of the table")
    r = np.array([[np.nan if v is None else v for v in row] for row in g["r"]], float)
    if r.ndim != 2 or len(r) < 2 or r.shape[1] != round(360 / g["da"]):
        raise ValueError(f"clothes.{name}: every row of r needs one radius for each {g['da']} degrees")
    return dict(z0=float(g["z0"]), dz=float(g["dz"]), da=float(g["da"]), r=r)


class Character:
    """``bind`` and ``profile`` are those of a retargeting; ``notes`` is the content of the optional file."""

    def __init__(self, body, bind, profile, notes=None):
        notes = _checked(notes)
        if profile.get("wrist_alignment", "none") != "none":
            raise ValueError("a dance already knows the character's arms: leave out wrist_alignment")
        self.body, self.bind, self.profile = body, bind, profile
        self.given = body, bind, profile, notes  # enough to make it once more in another process
        names, rest = labels(bind), np.asarray(bind["rest"], float)
        at = {n: rest[i] for i, n in enumerate(names)}
        trunk = {"Hips", "Spine", "Chest", "Neck", "Head", "Clavicle.L", "UpperArm.L", "Forearm.L", "Hand.L"}
        missing = (trunk | {"Thigh.L", "Shin.L", "Foot.L", "Toe.L", "Foot.R", "Toe.R"}) - set(at)
        if missing:
            raise ValueError("the bind pose lacks " + ", ".join(sorted(missing)))
        self.hips, self.ribs = at["Hips"], at["Chest"]
        self.spine, self.chest = at["Spine"] - at["Hips"], at["Chest"] - at["Spine"]
        self.collar, self.shoulder = at["Clavicle.L"] - at["Chest"], at["UpperArm.L"] - at["Clavicle.L"]
        self.neck, self.head = at["Neck"] - at["Chest"], at["Head"] - at["Neck"]
        self.hip = at["Thigh.L"] - at["Hips"]
        self.upper = float(np.linalg.norm(at["Forearm.L"] - at["UpperArm.L"]))
        self.fore = float(np.linalg.norm(at["Hand.L"] - at["Forearm.L"]))
        arm = self.upper + self.fore
        # How much further than the dancer's this shoulder moves for the same angle, in arm lengths.
        self.stretch = 0.86 * float(np.linalg.norm(self.shoulder)) / arm / (body.collar / (body.upper_arm + body.forearm))
        one = unit(at["Thumb2.L"] - at["Thumb1.L"]) if "Thumb2.L" in at else unit(0.74 * X - np.array([0, 0.52, 0.3]))
        self.thumb = (one * [-1, 1, 1],) * 2  # both bones of the right thumb, in the bind pose
        self.soles(bind, at, notes)
        self.stand = self.standing(bind, at)
        self.dress(notes, arm)
        grid = notes.get("elbow") and limb.Measured.check(notes["elbow"])
        self.elbow = (lambda sign: limb.Measured(sign, grid)) if grid else limb.Hanging

    def soles(self, bind, at, notes):
        """The pitch at which each shoe stands flat, and the part of it that touches while the heel comes up."""
        shoes = {s: np.asarray(bind[s], float) for s in "RL"}
        tips = {s: at["Toe." + s] - at["Foot." + s] for s in "RL"}
        self.neutral = neutral_pitch(bind)
        patches = []
        for s, pitch in zip("RL", self.neutral, strict=True):
            flat = tilted(shoes[s], tips[s], pitch)
            # Both feet meet at the ball: distances from the dancer's joint of the toes.
            shift = np.array([-1.0, 1.0]) * (BALL + flat[1][1])
            patches.append([np.add(contact_patch(*flat, h), shift) for h in HEELS])
        ahead, behind = np.min(patches, axis=0).T
        # The shorter shoe counts, and a patch never grows again while the heel comes up.
        ahead, behind = (np.maximum(np.minimum.accumulate(v), 0.003) for v in (ahead, behind))
        lifted = next((h for h, b in zip(HEELS, behind, strict=True) if b < 0.02), HEELS[-1])
        self.pads = dict(ahead=(HEELS, tuple(ahead)), behind=(HEELS, tuple(behind)), lifted=lifted)
        raised = np.interp(20.0, HEELS, ahead) - np.interp(20.0, HEELS, behind)
        self.press = tuple(notes.get("press_m") or (BALL + (ahead[0] - behind[0]) / 2, BALL + raised / 2))

    def standing(self, bind, at):
        """Height of the pelvis (metres) at which the legs are just straight: the character's and the dancer's.

        The dancer keeps its own legs while they fit (``FIT``). Shorter ones would hold a tall character in its
        knees, with the pelvis 20 cm too far back; much longer ones fold under a small one until the feet cannot
        carry it. Then the dancer gets legs like the character's.
        """
        bones = [np.linalg.norm(at[b + ".L"] - at[a + ".L"]) for a, b in (("Thigh", "Shin"), ("Shin", "Foot"))]
        legs = sum(bones)
        ankle = -min(tilted(np.asarray(bind[s], float), at["Toe." + s] - at["Foot." + s], pitch)[0][:, 1].min()
                     for s, pitch in zip("RL", self.neutral, strict=True))  # fmt: skip
        own = legs + ankle + self.profile.get("clearance_m", 0.0003) - self.profile.get("pelvis_lift_m", 0.0)
        body = self.body
        reach = body.thigh + body.shank + body.ankle_height
        if not own + FIT[0] <= reach <= own * (1 + FIT[1]):
            size = (own - body.ankle_height) / legs
            self.body = replace(body, thigh=float(bones[0] * size), shank=float(bones[1] * size))
            reach = own
        return float(min(own, reach)) - 0.03

    def dress(self, notes, arm):
        clothes = notes.get("clothes")
        self.clothes = clothes and dict(
            centre=tuple(clothes["centre"]),
            air={"top": 0.017, "low": 0.018, **clothes.get("air", {})},
            **{k: _table(clothes[k], k) for k in ("top", "low")},
        )
        size = arm / 0.40
        self.hand = notes.get("hand") or [(*(v * size for v in row[:4]), row[4]) for row in HAND]
        self.keep_out = notes.get("keep_out")
        if self.keep_out is not None:
            self.keep_out = {k: number(v, k, 0, 0.45) for k, v in self.keep_out.items()}
        self.collar_deg = notes.get("collar_deg")

    @property
    def head_rest(self):
        """The joint of the head seen from the pelvis, standing straight."""
        return self.spine + self.chest + self.neck + self.head

    def ribs_on(self, R):
        """The joint of the chest seen from the pelvis, and the chest's rotation, for the trunk in ``R``.

        The same steps as in ``retarget``, so that a hand meets the hip of the character and not of the dancer.
        """
        hips, spine, chest = R["Hips"], R["Spine"], R["UpperChest"]
        middle = (self.collar + self.shoulder) * [0, 1, 1]
        line = unit(mv(hips, self.spine) + mv(spine, self.chest) + mv(chest, middle))
        aim = unit(0.218 * spine[:, :, 2] + (self.body.trunk - 0.218) * R["Chest"][:, :, 2])
        fix = fraction(swing(line, aim), np.full(len(line), 0.66))
        spine, chest = fix @ spine, fix @ chest
        return mv(hips, self.spine) + mv(spine, self.chest), chest

    def shoulder_on(self, R, clavicle, sign):
        """The joint of the shoulder seen from the pelvis. ``clavicle``: its rotation in the frame of the chest."""
        m = np.array([sign, 1.0, 1.0])
        joint, chest = self.ribs_on(R)
        collar = blend(chest, R["UpperChest"] @ clavicle, np.full(len(chest), 0.86))
        return joint + mv(chest, self.collar * m) + mv(collar, self.shoulder * m)

    def head_on(self, R):
        """The joint of the head seen from the pelvis."""
        joint, chest = self.ribs_on(R)
        neck = blend(chest, R["Head"], np.full(len(R["Head"]), 0.55))
        return joint + mv(chest, self.neck) + mv(neck, self.head)

    def fitted(self, m):
        """Tell the transfer which point of the sole is planted, and that the sheet has planned the height of the pelvis."""
        m.data["pad_offset"] = pad(self.body)
        m.data["leg_room"] = np.array(LEG_ROOM)
        return m

    def pose(self, m):
        """The character in the motion ``m``: what ``retarget`` makes of it."""
        return retarget(self.fitted(m), self.bind, self.profile)[0]

    def beyond(self, m, spot):
        """What the character needs beyond the dancer, per frame: moment about ``spot`` (3), force (3)."""
        rate = float(m.fps)
        t = self.pose(m)
        need = []
        for p, q, names in (
            (t["points"].astype(float), t["mat"][:, :, :3, :3].astype(float), t["names"].tolist()),
            (m.points, m.rotations, m.names),
        ):
            d = balance(p, q, names, rate, MASS)
            need.append(np.c_[d.moment - np.cross(spot, d.force), d.force])
        return need[0] - need[1]


def tilted(samples, tip, pitch):
    """A sole and its joint of the toes after the foot has been pitched by ``pitch`` degrees about the ankle."""
    c, s = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    q = samples.copy()
    q[:, 0], q[:, 1] = c * samples[:, 0] - s * samples[:, 1], s * samples[:, 0] + c * samples[:, 1]
    return q, np.array([tip[0], c * tip[1] - s * tip[2], s * tip[1] + c * tip[2]])


def neutral_bind(body):
    """The bind pose of Terpsichore's own dancer with plain shoes: to work on a dance before there is a character."""
    names, rest, at = ["Root"], [np.zeros(3)], {None: np.zeros(3)}
    for name, parent, offset, _ in body.bones():
        at[name] = at[parent] + offset
        if name != "UpperChest":
            names.append(name)
            rest.append(at[name])
    low = -body.ankle_height
    y = np.r_[np.linspace(0.055, 0.045, 5), np.linspace(0.04, -0.14, 37), np.linspace(-0.145, -0.165, 5)]
    z = low + np.r_[np.linspace(0.008, 0.0, 5), np.zeros(37), np.linspace(0.001, 0.012, 5)]
    toe = np.clip((-0.075 - y) / 0.03, 0, 1)
    sole = np.c_[y, z, toe]
    return dict(names=np.array(names), rest=np.array(rest), R=sole, L=sole.copy())
