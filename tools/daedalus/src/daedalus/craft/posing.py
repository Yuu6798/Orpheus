"""Postures from numbers that are easy to choose: how high an arm is raised, where a foot stands, how far a knee opens.

The numbers of a posture are a dict. Each one is a value, or a value for every frame. Angles are in degrees, lengths
in metres, +x to the figure's left, +y back, +z up. What is left out stays as the figure stands at rest.

    shift   (x, y, z) of the hips
    hips, spine, neck   (yaw, pitch, roll): to the left, forward, down on the left side. `spine` is shared out over
            three bones and `neck` over the neck and the head
    arm     {"L": {...}, "R": {...}}
            raised  0 straight down, 90 level, 180 straight up
            ahead   0 to the side, 90 to the front, negative to the back
            roll, elbow, palm   turned inward, bent, the palm turned down and back
            wrist, tilt         towards the palm, towards the thumb
            shrug, reach        of the shoulder, on top of what the arm asks of it
    hand    {"L": {"Thumb": 0 open to 1 closed, "Index": ..., "spread": 0 to 1}}
    leg     {"L": {...}}
            shift               (x, y, z) of the ankle from where it stands
            yaw, pitch, roll    of the foot in the world: toes out, toes down, onto its outer edge
            knee, toe           the knee opened outward, the toes bent up

A leg is solved from the place of its ankle. A foot out of reach is drawn in, so that a knee never bends backwards.
"""

from functools import partial

import numpy as np

from ..rig import quaternion as Q
from ..rig.skeleton import BODY, DIGITS, LIMBS, SIDES

UP, FRONT, LEFT, BACK = np.array([[0, 0, 1.0], [0, -1.0, 0], [1.0, 0, 0], [0, 1.0, 0]])
SIGN = {"L": 1.0, "R": -1.0}
FINGERS = DIGITS[1:]
# bends of the three joints of a finger, straight hand and fist, and how far it goes to the thumb's side when spread
OPEN = dict(Index=(-4, 2, 1), Middle=(-3, 3, 2), Ring=(-3, 4, 2), Little=(-4, 4, 2))
FIST = dict(Index=(72, 98, 58), Middle=(78, 100, 60), Ring=(80, 100, 60), Little=(80, 96, 58))
SPREAD = dict(Index=7.0, Middle=1.0, Ring=-5.0, Little=-11.0)
MAIN = (*BODY, *(f"{bone}.{side}" for side in SIDES for bone in LIMBS))
CARRIER = {"Clavicle": "UpperChest", "Thigh": "Hips"}
ORIGIN = (0.0, 0.0, 0.0)
NUMBERS = dict(
    arm=("raised", "ahead", "roll", "elbow", "palm", "wrist", "tilt", "shrug", "reach"),
    hand=("Thumb", *FINGERS, "spread"),
    leg=("shift", "yaw", "pitch", "roll", "knee", "toe"),
)


def unit(v):
    return v / np.linalg.norm(v)


def ramp(v, a, b):
    k = np.clip((v - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def turned(yaw, pitch, roll):
    return Q.multiply(Q.about(UP, yaw), Q.multiply(Q.about(LEFT, pitch), Q.about(BACK, roll)))


def number(c, name):
    return np.asarray(c.get(name, 0.0), float)


def shared(numbers, name, *share):
    """A part of a yaw, a pitch and a roll, as one turn."""
    return turned(*(np.asarray(v, float) * k for v, k in zip(numbers.get(name, ORIGIN), share, strict=True)))


def known(numbers):
    """A number with a wrong name would be left out without a word."""

    def only(names, have, part):
        if unknown := set(have) - set(names):
            raise ValueError(f"{part} has no {sorted(unknown)}, only {list(names)}")

    only(("shift", "hips", "spine", "neck", *NUMBERS), numbers, "a posture")
    for part, names in NUMBERS.items():
        only(SIDES, numbers.get(part, {}), part)
        for side, one in numbers.get(part, {}).items():
            only(names, one, f"{part}.{side}")
    for side, one in numbers.get("arm", {}).items():
        if "ahead" in one and "raised" not in one:
            raise ValueError(f"arm.{side} goes ahead, so it needs raised as well")


def flat(v):
    return v * [1.0, 1.0, 0.0]


def shoulder_of(raised, ahead):
    """The shoulder goes up with an arm that is raised, and forward with an arm that reaches out (degrees)."""
    front = np.clip(np.sin(np.radians(ahead)), -0.8, 1) * np.sin(np.radians(raised))
    return 40.0 * ramp(raised, 35, 190), 16.0 * front * ramp(raised, 20, 90)


class Leg:
    """The lengths of a leg and the axis of its knee, from the joints at rest."""

    def __init__(self, hip, knee, ankle, ball):
        self.hip, self.ankle = hip, ankle
        self.thigh, self.shin = knee - hip, ankle - knee
        self.ahead = unit(flat(ball - ankle))
        self.left = -np.cross(self.ahead, UP)
        line = unit(ankle - hip)
        self.axis = unit(self.left - line * (self.left @ line))
        t, s = (v - self.axis * (v @ self.axis) for v in (self.thigh, self.shin))
        self.along = (self.thigh + self.shin) @ self.axis
        self.a, self.b = np.linalg.norm(t), np.linalg.norm(s)
        self.bent = np.degrees(np.arctan2(np.cross(t, s) @ self.axis, t @ s))

    def span(self, knee):
        """From the hip to the ankle at a bend of the knee, 0 is straight."""
        c = np.cos(np.radians(knee))
        return np.sqrt(self.along**2 + self.a**2 + self.b**2 + 2 * self.a * self.b * c)

    def bend(self, span):
        c = (np.asarray(span) ** 2 - self.along**2 - self.a**2 - self.b**2) / (2 * self.a * self.b)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))


class Poser:
    """
    joints    a skeleton of `rig.skeleton.humanoid`, or {bone: place}
    straight  the least bend that a knee keeps
    """

    def __init__(self, joints, *, straight=1.0):
        names = getattr(joints, "names", None)
        at = dict(zip(names, joints.rest, strict=True)) if names is not None else joints
        self.at = {n: np.asarray(p, float) for n, p in at.items()}
        self.straight = straight
        self.legs = {s: Leg(*(self.at[f"{b}.{s}"] for b in ("Thigh", "Shin", "Foot", "Toe"))) for s in SIDES}
        self.upper, self.fore, self.elbow, self.palm, self.curl = {}, {}, {}, {}, {}
        self.hang, self.settled = {}, {}  # how an arm hangs at rest, and what its shoulder does then
        for s in SIDES:
            shoulder, elbow, hand = (self.at[f"{b}.{s}"] for b in ("UpperArm", "Forearm", "Hand"))
            self.upper[s], self.fore[s] = unit(elbow - shoulder), unit(hand - elbow)
            # an elbow bends to the front and a little inward
            self.elbow[s] = unit(np.cross(self.upper[s], FRONT - 0.36 * SIGN[s] * LEFT))
            down = np.degrees(np.arccos(-self.upper[s][2]))
            self.hang[s] = down, np.degrees(np.arctan2(-self.upper[s][1], self.upper[s][0] * SIGN[s]))
            self.settled[s] = shoulder_of(*self.hang[s])
            if f"Middle1.{s}" in self.at:
                self._hand(s)
        self.parent = [-1]
        for name in MAIN[1:]:
            bone, _, side = name.partition(".")
            if side:
                before = CARRIER.get(bone) or f"{LIMBS[LIMBS.index(bone) - 1]}.{side}"
            else:
                before = BODY[BODY.index(bone) - 1]
            self.parent.append(MAIN.index(before))
        self.rest = np.stack([self.at[n] for n in MAIN])

    def _hand(self, s):
        """Fingers, thumb side and back of the hand, and how far the fingers are curled at rest."""
        rows = {f: [self.at[f"{f}{i}.{s}"] for i in (1, 2, 3)] for f in FINGERS}
        along = unit(rows["Middle"][0] - self.at[f"Hand.{s}"])
        across = rows["Index"][0] - rows["Little"][0]
        across = unit(across - along * (across @ along))
        back = -np.cross(along, across) * SIGN[s]
        self.palm[s] = along, across, back
        axis = np.cross(along, -back)
        for f in FINGERS:
            line = [along, *(unit(b - a) for a, b in zip(rows[f], rows[f][1:], strict=False))]
            bends = [
                np.degrees(np.arctan2(np.cross(u, v) @ axis, u @ v)) for u, v in zip(line, line[1:], strict=False)
            ]
            self.curl[f, s] = (*bends, 0.6 * bends[1])

    # ------------------------------------------------------------------------------------------------ arms and hands
    def arm(self, s, c):
        """Turns of a clavicle, an upper arm, a forearm and a hand, each against the bone that carries it."""
        k, rest = SIGN[s], self.upper[s]
        g = partial(number, c)
        raised, ahead = (g("raised"), g("ahead")) if "raised" in c else self.hang[s]
        r, a = np.radians(raised), np.radians(ahead)
        way = np.stack(np.broadcast_arrays(k * np.cos(a) * np.sin(r), -np.sin(a) * np.sin(r), -np.cos(r)), axis=-1)
        shrug, reach = (
            now - rest + g(name)
            for now, rest, name in zip(shoulder_of(raised, ahead), self.settled[s], ("shrug", "reach"), strict=True)
        )
        clavicle = Q.multiply(Q.about(UP, -k * reach), Q.about(BACK, -k * shrug))
        way = Q.rotate(Q.back(clavicle), way)
        side = LEFT * k  # an arm never points against this, see `rig.skeleton.swing_twist`
        swing = Q.multiply(Q.arc(side, way), Q.back(Q.arc(side, rest)))
        out = {
            f"Clavicle.{s}": clavicle,
            f"UpperArm.{s}": Q.multiply(swing, Q.about(rest, k * g("roll"))),
            f"Forearm.{s}": Q.about(self.elbow[s], g("elbow")),
        }
        if s in self.palm:
            along, across, back = self.palm[s]
            lean = Q.multiply(
                Q.about(np.cross(along, across), g("tilt")), Q.about(np.cross(along, -back), g("wrist"))
            )
            out[f"Hand.{s}"] = Q.multiply(Q.about(self.fore[s], k * g("palm")), lean)
        return out

    def hand(self, s, c):
        """Turns of the joints of the fingers. A finger without a number stays as it is."""
        along, across, back = self.palm[s]
        out, spread = {}, np.asarray(c.get("spread", 0.0), float)
        for f in FINGERS:
            if f not in c and "spread" not in c:
                continue
            for i in range(3):
                bend = 0.0
                if f in c:
                    bend = OPEN[f][i] + (FIST[f][i] - OPEN[f][i]) * np.asarray(c[f], float) - self.curl[f, s][i]
                q = Q.about(np.cross(along, -back), bend)
                if i == 0:
                    apart = SPREAD[f] * spread * (1 - np.clip(c.get(f, 0.0), 0, 1))
                    q = Q.multiply(Q.about(np.cross(along, across), apart), q)
                out[f"{f}{i + 1}.{s}"] = q
        if "Thumb" in c:
            close = np.asarray(c["Thumb"], float) - 0.35  # 0.35 is how it lies at rest
            over = unit(np.cross(along, unit(-0.55 * across - 0.85 * back)))
            fold = unit(np.cross(along, unit(-0.92 * across - 0.38 * back)))
            roll = Q.about(along * SIGN[s], 26.0 * np.maximum(close, 0))
            out[f"Thumb1.{s}"] = Q.multiply(Q.about(over, np.where(close > 0, 48.0, 34.0) * close), roll)
            out[f"Thumb2.{s}"] = Q.about(fold, np.where(close > 0, 62.0, 40.0) * close)
            out[f"Thumb3.{s}"] = Q.about(fold, np.where(close > 0, 78.0, 46.0) * close)
        return out

    # ------------------------------------------------------------------------------------------------ legs
    def leg(self, s, c, hips, place):
        """Turns of a thigh, a shin, a foot and its toes. hips, place: the turn and the place of the hips."""
        k, leg = SIGN[s], self.legs[s]
        g = partial(number, c)
        ankle = leg.ankle + np.stack(
            np.broadcast_arrays(*(np.asarray(v, float) for v in c.get("shift", ORIGIN))), -1
        )
        inward = Q.back(hips)
        u = Q.rotate(inward, ankle - (place + Q.rotate(hips, leg.hip - self.at["Hips"])))
        span = np.linalg.norm(u, axis=-1)
        bend = np.clip(leg.bend(np.minimum(span, leg.span(self.straight))), self.straight, 155.0)
        shin = Q.about(leg.axis, bend - leg.bent)
        v = leg.thigh + Q.rotate(shin, leg.shin)
        q = Q.arc(v, u)
        u = u / span[..., None]
        # the knee goes with the foot, for seven tenths of its yaw
        yaw = g("yaw")
        want = Q.rotate(inward, Q.rotate(Q.about(UP, k * (g("knee") + 0.7 * yaw)), leg.ahead))
        now = Q.rotate(q, leg.ahead)
        now, want = (w - u * (w * u).sum(-1, keepdims=True) for w in (now, want))
        angle = np.degrees(np.arctan2((np.cross(now, want) * u).sum(-1), (now * want).sum(-1)))
        thigh = Q.multiply(Q.about(u, angle), q)
        foot = Q.multiply(
            Q.about(UP, k * yaw), Q.multiply(Q.about(leg.left, g("pitch")), Q.about(leg.ahead, k * g("roll")))
        )
        carried = Q.multiply(Q.multiply(hips, thigh), shin)
        return {
            f"Thigh.{s}": thigh,
            f"Shin.{s}": shin,
            f"Foot.{s}": Q.multiply(Q.back(carried), foot),
            f"Toe.{s}": Q.about(leg.left, -g("toe")),
        }

    # ------------------------------------------------------------------------------------------------ the whole figure
    def turns(self, numbers):
        """The turn of every bone against the one that carries it, {bone: (..., 4)}, and the shift of the hips."""
        known(numbers)
        part = partial(shared, numbers)
        shift = np.stack(np.broadcast_arrays(*(np.asarray(v, float) for v in numbers.get("shift", ORIGIN))), -1)
        out = dict(Hips=part("hips", 1, 1, 1))
        for bone, k in (("Spine", 0.30), ("Chest", 0.34), ("UpperChest", 0.36)):
            out[bone] = part("spine", k, k, k)
        out |= dict(Neck=part("neck", 0.45, 0.45, 0.5), Head=part("neck", 0.55, 0.55, 0.5))
        for s in SIDES:
            out |= self.arm(s, numbers.get("arm", {}).get(s, {}))
            if s in self.palm:
                out |= self.hand(s, numbers.get("hand", {}).get(s, {}))
            if s in numbers.get("leg", {}) or "shift" in numbers or "hips" in numbers:
                out |= self.leg(s, numbers.get("leg", {}).get(s, {}), out["Hips"], self.at["Hips"] + shift)
        size = np.broadcast_shapes(shift.shape[:-1], *(q.shape[:-1] for q in out.values()))
        return {n: np.broadcast_to(q, (*size, 4)) for n, q in out.items()}, np.broadcast_to(shift, (*size, 3))

    def solve(self, turns, shift):
        """Turns in the world and places of the joints of `MAIN`, (..., bones, 4) and (..., bones, 3)."""
        size = shift.shape[:-1]
        world, place = np.empty((*size, len(MAIN), 4)), np.empty((*size, len(MAIN), 3))
        for i, (name, p) in enumerate(zip(MAIN, self.parent, strict=True)):
            q = turns.get(name, Q.STILL)
            if p < 0:
                world[..., i, :], place[..., i, :] = q, self.rest[i] + shift
            else:
                world[..., i, :] = Q.multiply(world[..., p, :], q)
                place[..., i, :] = place[..., p, :] + Q.rotate(world[..., p, :], self.rest[i] - self.rest[p])
        return world, place
