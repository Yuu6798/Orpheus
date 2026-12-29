"""Both arms from the rows of the sheet.

The sheet says where the hand is on which beat, how the palm looks and how firmly the pose is reached. Between
the poses this module does what the body of a dancer does by itself:

* every joint gets its own stroke, and the strokes overlap (``strokes``);
* the collar bone follows the direction of the arm, and the arm is bent so that the hand still arrives;
* upper arm and forearm have weight: the way between the poses is the one with the least change of torque,
  and the elbow is a hinge (``limb``);
* the hand sits on a sprung wrist: it stays behind when the arm starts and swings through when it stops;
* turning the palm is the work of the forearm.

Directions are in the frame of the upper chest, x to the dancer's left, y back, z up.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from ..hands import transported
from ..kinematics import X, Y, Z, blend, dot, fraction, mv, norm, swing, turn, two_link, unit
from . import fingers, limb, strokes
from .clothes import dressed, guard
from .measured import GIRDLE

# Seconds: an arm has weight, so it follows a turning or tilting chest a little later. In the manners below it
# is held more firmly, and only this share of the delay is left.
BEHIND = dict(upper=0.042, fore=0.074)
FIRM = {"hit": 0.22, "strong": 0.15, "stop": 0.22, "hold": 0.25, "beat": 0.70}
TRAIL = 0.030  # seconds the forearm is behind the upper arm in a loop
LOOP = 0.022  # seconds: the way out to the side is evened out where one stroke goes over into the next
FOLD = (118.0, 131.0)  # degrees between upper arm and forearm: an elbow yields from the first, never passes the second
# How firmly the hand is held to the written path, in metres of an arm of 0.50 m: at a hit, in a pose that is kept,
# at a pose that is only passed, and between them. The rest of the way belongs to the weight of the arm.
GRIP = dict(hit=0.003, hold=0.003, passing=0.022, loose=0.070, ramp=0.075, still=0.05, elbow=0.60, pose=0.22, set=0.20)
EFFORT = dict(ds=130.0, de=60.0, unit=0.25, twist=1.0, swing=1.0, fold=0.8)
TURN = 0.60  # share of the upper arm's turn about its own length that its bone shows; the rest goes into the elbow
SWAY = dict(damping=0.62, length=0.120, most=38.0)  # length: inertia over first moment of a hand (metres); degrees
WRIST_END = dict(bend=66.0, side=31.0, ease=0.75)  # degrees to the palm or the back, and to the thumb or little finger
WRIST_MOST = 55.0  # degrees between hand and forearm that no pose may pass
ROLL_SMOOTH_MS = 1000 / 30
UNEVEN = (101, 0.006), (211, 0.017)  # seed and width (seconds) of the small unevenness: of the arrival, and of the joints


def _terms(x, y, z):
    return np.stack([np.ones_like(x), x, y, z, z * z, y * y, x * z, y * z, z**3, y * y * z], -1)


def _soft(v, lo, hi):
    return np.where(v < 0, lo * np.tanh(v / lo), hi * np.tanh(v / hi))


def girdle(u, sign):
    """Lift and forward turn of the collar bone (degrees) that belong to the direction of the upper arm."""
    here = _terms(sign * u[:, 0], u[:, 1], u[:, 2]) - _terms(*(np.array([v]) for v in GIRDLE["rest"]))
    up, forward = (np.degrees(np.arcsin(np.clip(here @ np.array(GIRDLE[k]), -0.9, 0.9))) for k in ("up", "forward"))
    return _soft(up, -6.0, 24.0), _soft(forward, -10.0, 20.0)


def _collar(sign, lift, forward):
    return turn(Y, -sign * lift) @ turn(Z, -sign * forward)


def settled(u, v, sign, body, who, share):
    """The written directions put the hand where it belongs with the shoulder at rest. When the shoulder moves
    along, bend the arm a little differently, so that the hand still arrives. An arm that is nearly straight
    reaches further instead."""
    axis = sign * X
    out_u, out_v = u.copy(), v.copy()
    goal = body.upper_arm * u + body.forearm * v
    far = np.clip((norm(goal) / (body.upper_arm + body.forearm) - 0.86) / 0.11, 0, 1)
    far = far * far * (3 - 2 * far)
    for _ in range(5):
        lift, forward = girdle(out_u, sign)
        moved = who.stretch * body.collar * (mv(_collar(sign, share * lift, share * forward), axis) - axis)
        want = goal - (1 - far)[:, None] * moved
        elbow, tip = two_link(np.zeros_like(want), want, body.upper_arm, body.forearm, u)
        out_u = np.where((far < 1)[:, None], unit(elbow), u)
        out_v = np.where((far < 1)[:, None], unit(tip - elbow), v)
    return out_u, out_v


def among(part, values):
    """What belongs to each moment when several poses share it: their values, mixed by how much of each there is."""
    return part / np.maximum(part.sum(1, keepdims=True), 1e-9) @ np.asarray(values, float)


def unfolded(u, v):
    """A sleeve has thickness: open the forearm a little where a swing would fold the elbow flat."""
    a, b = FOLD
    x = np.degrees(np.arccos(np.clip(dot(u, v), -1, 1)))
    y = np.where(x > a, a + (b - a) * np.tanh((x - a) / (b - a)), x)
    return mv(fraction(swing(u, v), y / np.maximum(x, 1e-3)), u)


def fold_turn(u, v, fold, up0):
    """How far (radians) the upper arm is turned about its own length, so that the elbow folds at its front.

    A nearly straight arm keeps the way that its weight has chosen (``fold``).
    """
    side = v - u * dot(u, v)[:, None]
    size = norm(side)
    s = np.clip((size - 0.12) / 0.30, 0, 1)
    s = (s * s * (3 - 2 * s))[:, None]
    w = s * side / np.maximum(size, 1e-6)[:, None] + (1 - s) * fold
    w = unit(w - u * dot(w, u)[:, None])
    a = mv(up0, -Y)
    return np.unwrap(np.arctan2(dot(u, np.cross(a, w)), dot(a, w)))


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def swaying(aim, wrist, firm, rate, steps=4):
    """Directions of a hand (room axes) on a sprung wrist.

    ``aim``: where it would point if nothing moved; ``wrist``: the path of the wrist (metres); ``firm``: the
    spring in Hz. The muscles carry the weight of the hand. What is left is its inertia: it stays behind when
    the arm starts, swings through when the arm stops, and settles.
    """
    n = len(aim)
    acc = limb.second(wrist, 1 / rate)
    h = 1 / rate / steps
    d, w = aim[0].copy(), np.zeros(3)
    turning = np.cross(aim[:-1], aim[1:]) * rate  # speed of the aim
    turning = np.r_[turning, turning[-1:]]
    out = np.empty_like(aim)
    out[0] = d
    z, length = SWAY["damping"], SWAY["length"]
    for i in range(1, n):
        for k in range(steps):
            f = (k + 1) / steps
            goal = aim[i - 1] * (1 - f) + aim[i] * f
            a = acc[i - 1] * (1 - f) + acc[i] * f
            o = 2 * np.pi * (firm[i - 1] * (1 - f) + firm[i] * f)
            pull, push = _cross(d, goal), _cross(d, a)
            w = (w + h * (o * o * pull + 2 * z * o * turning[i - 1] - 1 / length * push)) / (1 + 2 * z * o * h)
            d = d + h * _cross(w, d)
            d /= np.sqrt(d @ d)
        out[i] = d
    # A wrist has an end.
    x = np.degrees(np.arccos(np.clip(dot(aim, out), -1, 1)))
    y = SWAY["most"] * np.tanh(x / SWAY["most"])
    return mv(fraction(swing(aim, out), y / np.maximum(x, 1e-3)), aim)


def within(hand, v, axis):
    """A wrist bends far to the palm and to the back, but only a little sideways. The last quarter gets stiff."""
    r = Rotation.from_matrix(swing(mv(hand.swapaxes(1, 2), v), np.broadcast_to(axis, v.shape))).as_rotvec(degrees=True)
    far = np.hypot(r[:, 1] / WRIST_END["bend"], r[:, 2] / WRIST_END["side"])
    e = WRIST_END["ease"]
    kept = np.where(far > e, e + (1 - e) * np.tanh((far - e) / (1 - e)), far)
    return hand @ Rotation.from_rotvec(-r * (1 - kept / np.maximum(far, 1e-6))[:, None], degrees=True).as_matrix()


def unevenness(side, n):
    """For every row of an arm, seconds: when its stroke arrives, and how late its joints are."""
    return np.stack([strokes.jitter(seed + (side == "L"), n, width) for seed, width in UNEVEN], 1)


class Arm:
    """One arm of the sheet. What does not depend on the moving trunk is worked out once, here."""

    def __init__(self, score, side, t, seconds, body, who):
        self.sign = sign = -1 if side == "R" else 1
        self.axis = sign * X
        self.t, self.body, self.who = t, body, who
        self.rate = 1 / (t[1] - t[0])
        self.law = who.elbow(sign)
        self.rows = rows = score["arms"][side]
        self.M = M = [{**strokes.MANNER[r["how"]], **r["options"]} for r in rows]
        self.poses()
        self.S, late, wrist, finger = self.timing(score, side, np.asarray(seconds([r["beat"] for r in rows]), float))
        self.upper, self.turning, self.digit = self.S.shares(), self.S.shares(*wrist), self.S.shares(*finger)
        self.names = [r["hand"] for r in rows]
        self.curl = self.mixed([m.get("curl", fingers.CURL[k]) for k, m in zip(self.names, M, strict=True)])
        self.open = self.mixed([float(k not in fingers.SHUT) for k in self.names])
        firm = [np.log(fingers.WRIST.get(k, 6.0) * m.get("firm", 1.0)) for k, m in zip(self.names, M, strict=True)]
        self.firm = np.exp(self.mixed(firm))
        drag = self.mixed([fingers.DRAG.get(k, 0.004) * m.get("drag", 1.0) for k, m in zip(self.names, M, strict=True)])

        # The forearm swings out a moment after the upper arm, so the loop runs through the arm.
        self.u = self.loop(self.S.sides(), strokes.direction(self.upper, self.U))
        self.v = self.loop(self.S.sides(back=TRAIL), strokes.direction(self.S.shares(*late), self.V))
        # A loose hand trails: it still points where the forearm pointed a moment ago.
        self.past = self.loop(self.S.sides(back=drag + TRAIL), strokes.direction(self.S.shares(*late, back=drag), self.V))
        self.offset = strokes.rotation(self.turning, self.O)

        self.girdle, self.shrug = self.lane("girdle", 1.0), self.lane("shrug")
        self.roll = strokes.scalar(self.turning, [m.get("roll", 0.0) for m in M])
        firm = [m.get("weight", FIRM.get(r["how"], 1.0)) for m, r in zip(M, rows, strict=True)]
        self.weight = strokes.scalar(self.upper, firm)[:, None]
        over = zip(self.upper, M[1:], strict=True)
        self.arc = sum((np.sin(np.pi * s) * m.get("arc", 0.0) for s, m in over), np.zeros(len(t)))
        self.on_hip, self.at_mouth, self.in_room = self.resting("pin"), self.resting("mouth"), self.resting("room")
        self.placed = np.clip(self.on_hip[2] + self.at_mouth[2], 0, 1)
        self.held = np.clip(self.placed + self.in_room[2], 0, 1)
        self.close = self.placed * np.clip(self.lane("close"), 0, 1)
        self.touch = np.maximum(self.in_room[2], self.close)  # how much the hand is held by something it touches
        # A hand that stays with something else than the chest moves against the chest, also while its pose is kept.
        self.apart = [m.get("room", 0) > 0 or (m.get("pin", 0) > 0 and g) for m, g in zip(M, self.given, strict=True)]

    def lane(self, name, default=0.0):
        """An option of the rows as a track."""
        return strokes.scalar(self.upper, [m.get(name, default) for m in self.M])

    def mixed(self, values):
        """One number per row, carried by the fingers."""
        return strokes.scalar(self.digit, values)

    def loop(self, sides, way):
        bow = np.array([m["bow"] for m in self.M])[1:]
        return strokes.loops(sides, self.tip, bow, self.sign, LOOP / (self.t[1] - self.t[0])).apply(way)

    def straight(self, u, v):
        """The rotation of a hand that simply prolongs its forearm."""
        return swing(u, v) @ swing(np.broadcast_to(self.axis, u.shape), u)

    def poses(self):
        """Directions of both bones, and how the hand sits on the forearm, for every row."""
        sign, body = self.sign, self.body
        mirror = np.array([-sign, 1, 1])
        U, V, O = [], [], []
        for r in self.rows:
            u, v = unit(np.asarray(r["upper"]) * mirror), unit(np.asarray(r["fore"]) * mirror)
            fore = self.straight(u[None], v[None])[0]
            U.append(u)
            V.append(v)
            O.append(fore.T @ fingers.attitude(r, u, v, sign, fore, self.law))
        U, V, O = np.array(U), np.array(V), np.array(O)
        self.palm = self.straight(U, V) @ O
        self.U, self.V = settled(U, V, sign, body, self.who, np.array([m.get("girdle", 1.0) for m in self.M]))
        # A palm that was given a direction keeps it although the elbow has moved a little.
        self.given = np.array(["fingers" in r for r in self.rows])
        self.O = self.palms(self.straight(self.U, self.V), O)
        self.tip = self.U * body.upper_arm + self.V * body.forearm

    def palms(self, shown, O):
        return np.where(self.given[:, None, None], shown.swapaxes(1, 2) @ self.palm, O)

    def timing(self, score, side, times):
        """The strokes, and how much later than the shoulder elbow, wrist and fingers begin and end theirs."""
        rows, M, U, V, body, n = self.rows, self.M, self.U, self.V, self.body, len(self.rows)
        how = [r["how"] for r in rows]
        size = np.r_[0.0, norm(np.diff(self.tip, axis=0))] / (body.upper_arm + body.forearm)
        self.same = [False] + [
            bool(norm(U[k] - U[k - 1]) + norm(V[k] - V[k - 1]) < 1e-6 and how[k] == "hold") for k in range(1, n)
        ]
        # A row that has kept its unevenness from an earlier version of the dance does not change when others come or go.
        uneven = np.array([r.get("uneven", v) for r, v in zip(rows, unevenness(side, n), strict=True)]).T
        # Which arm goes first where both move to the same beat.
        other = score["arms"]["L" if side == "R" else "R"]
        twins = np.array([min((abs(r["beat"] - q["beat"]) for q in other), default=9.0) < 0.09 for r in rows])
        first = np.array([[s for b, s in score["lead"] if b <= r["beat"] + 1e-6][-1] == side for r in rows])
        apart = np.array([m["apart"] for m in M]) * twins * np.where(first, -0.5, 0.5)
        apart += uneven[0] * (np.array([m["apart"] for m in M]) > 0)
        self.times = times + apart
        S = strokes.lay_out(self.t, self.times, how, size, [r["options"] for r in rows], self.same)
        # Elbow after the shoulder when the arm opens, before it when the arm folds; then the wrist, then the fingers.
        bend = np.degrees(np.arccos(np.clip(np.sum(U * V, 1), -1, 1)))
        change = np.r_[0.0, np.diff(bend)]
        part = np.array([m["part"] for m in M])
        self.hit = hit = np.array([m["hit"] for m in M])
        late = np.where(change < 0, 0.048, -0.024) * np.minimum(1, abs(change) / 38)
        late = np.clip((late + uneven[1]) * part, -0.110, 0.150)
        wrist = late + np.where(hit, 0.010, 0.022) * part
        finger = wrist + np.where(hit, 0.012, 0.030) * part
        ends = np.where(hit, 0.55, 1.0)
        return (S, *((d[1:], (d * ends)[1:]) for d in (late, wrist, finger)))

    def resting(self, name):
        """Every row that rests on the hip or beside the mouth: which, how much of each at each moment, together."""
        ks = np.flatnonzero([m.get(name, 0.0) > 0 for m in self.M])
        n = len(self.M)
        part = [np.clip(strokes.scalar(self.upper, [self.M[k][name] * (j == k) for j in range(n)]), 0, 1) for k in ks]
        part = np.stack(part, 1) if len(ks) else np.zeros((len(self.t), 0))
        return ks, part, np.clip(part.sum(1), 0, 1)

    def clavicle(self, u, breath):
        lift, forward = girdle(u, self.sign)
        return _collar(self.sign, breath + self.shrug + self.girdle * lift, self.girdle * forward)

    def spot(self, ks, part, zero=None):
        """Where the hand of the resting rows is, seen from the pelvis of a body that stands straight."""
        still = {k: np.eye(3)[None] for k in ("Hips", "Spine", "Chest", "UpperChest")}
        u, share = self.U[ks], np.array([self.M[k].get("girdle", 1.0) for k in ks])
        lift, forward = girdle(u, self.sign)
        joint = self.who.shoulder_on(still, _collar(self.sign, share * lift, share * forward), self.sign)
        hand = joint + self.who.upper * u + self.who.fore * self.V[ks]
        return among(part, hand if zero is None else hand - zero), unit(among(part, u) + 1e-9)

    def bent_to(self, u, v, want, pole, weight):
        """The arm towards a place (frame of the chest), as far as ``weight`` (0..1) says."""
        elbow, tip = two_link(np.zeros_like(want), want, self.who.upper, self.who.fore, pole)
        a, b = unit(elbow), unit(tip - elbow)
        return mv(fraction(swing(u, a), weight), u), mv(fraction(swing(v, b), weight), v)

    def holding(self, ks, part, base, share):
        """Palms that belong to the hip or the head: one after the other, so that together they weigh what they should."""
        out = []
        for i, k in enumerate(ks):
            w = np.clip(part[:, i] / np.maximum(1 - part[:, i + 1 :].sum(1), 1e-6), 0, 1) * share[i]
            out.append((w, base @ self.palm[k]))
        return out

    def taken(self, k):
        """The row in which the hand took hold of what it holds in the row ``k``, and the frame of that moment."""
        while self.same[k]:  # a pose that is kept still holds what it took hold of
            k -= 1
        return k, int(np.clip(round((self.times[k] - self.t[0]) * self.rate), 0, len(self.t) - 1))

    def holds(self):
        """Every hold of something in the room: the frame that decides on its place, and the first one after it."""
        ks, part, _ = self.in_room
        end: dict = {}
        for k, share in zip(ks, part.T, strict=True):
            if len(on := np.flatnonzero(share > 1e-6)):
                took = self.taken(k)[1]
                end[took] = max(end.get(took, 0), int(on[-1]) + 1)
        return sorted(end.items())

    def grasped(self, R, clav, carry, ks):
        """Where the hands of the rows ``ks`` take hold of something in the room, and how they lie there (room axes)."""
        chest, places, palms = R["UpperChest"], [], []
        joint = carry + self.who.shoulder_on(R, clav, self.sign)
        for k in ks:
            first, i = self.taken(k)
            base = chest[i]
            if self.M[first].get("plumb", 0.0) >= 0.5:
                base = turn(Z, np.degrees(np.arctan2(chest[i, 1, 0], chest[i, 0, 0])))
            place = joint[i] + base @ (self.who.upper * self.U[first] + self.who.fore * self.V[first])
            if self.M[first].get("high", 0.0):
                place[2] = self.M[first]["high"]
            places.append(place)
            palms.append(base @ self.palm[first])
        return np.array(places), np.array(palms), joint

    def follow(self, R, clav, carry=None):
        """The written arm on the moving trunk: directions of both bones, and the palms that something else holds."""
        chest, held = R["UpperChest"], []
        frame = chest.swapaxes(1, 2)
        # When the chest turns under the arms, they stay behind for a moment: upper arm first, forearm later.
        u, v = (
            Rotation.from_rotvec(self.weight * strokes.behind(chest, self.t, BEHIND[k])).apply(d)
            for k, d in (("upper", self.u), ("fore", self.v))
        )
        plumb = self.lane("plumb")
        if np.any(plumb > 0):
            # An arm that only hangs follows gravity and not the leaning chest. The same for one that points at
            # the viewer: it points there whatever the chest does.
            yaw = np.degrees(np.unwrap(np.arctan2(chest[:, 1, 0], chest[:, 0, 0])))
            upright = frame @ turn(Z, yaw)
            level = fraction(upright, plumb)
            u, v = mv(level, u), mv(level, v)
            for k, m in enumerate(self.M):
                if self.given[k] and m.get("plumb", 0.0):
                    share = strokes.scalar(self.upper, [m["plumb"] * (j == k) for j in range(len(self.M))])
                    held.append((share, upright @ self.palm[k]))
        ks, part, there = self.on_hip
        if len(ks):
            # A hand on the hip stays on the hip while the chest moves over it.
            spot, key = self.spot(ks, part)
            want = mv(frame, mv(R["Hips"], spot) - self.who.shoulder_on(R, clav, self.sign))
            u, v = self.bent_to(u, v, want, mv(frame @ R["Hips"], key), there)
            # A wrist written in words of the forearm goes with the forearm: only a part of it belongs to the hip.
            held += self.holding(ks, part, frame @ R["Hips"], [1.0 if self.given[k] else 0.3 for k in ks])
        ks, part, there = self.at_mouth
        if len(ks):
            # Hands that call from beside the mouth stay there while the head moves.
            spot, key = self.spot(ks, part, self.who.head_rest)
            place = self.who.head_on(R) + mv(R["Head"], spot) - self.who.shoulder_on(R, clav, self.sign)
            u, v = self.bent_to(u, v, mv(frame, place), np.broadcast_to(key, u.shape), there)
            held += self.holding(ks, part, frame @ R["Head"], [1.0] * len(ks))
        ks, part, there = self.in_room
        if len(ks) and carry is not None:
            # A hand that holds a rope or leans on a wall stays there while the body moves on.
            places, palms, joint = self.grasped(R, clav, carry, ks)
            u, v = self.bent_to(u, v, mv(frame, among(part, places) - joint), unit(among(part, self.U[ks]) + 1e-9), there)
            for i, k in enumerate(ks):
                w = np.clip(part[:, i] / np.maximum(1 - part[:, i + 1 :].sum(1), 1e-6), 0, 1)
                held.append((w * (1.0 if self.given[k] else 0.3), frame @ palms[i]))
        return u, unfolded(u, v), held

    def grips(self):
        """How far (metres) the hand may be from the written path at every time, and in which frames it rests."""
        t, times, M = self.t, self.times, self.M
        free = np.log(GRIP["loose"])
        out, rest = np.full(len(t), free), np.zeros(len(t), bool)

        def window(a, b, size):
            d = np.clip(np.maximum(np.maximum(a - t, t - b), 0) / GRIP["ramp"], 0, 1)
            out[:] = np.minimum(out, np.log(size) + (free - np.log(size)) * d * d * (3 - 2 * d))

        window(t[0] - 1, times[0], GRIP["hold"])
        window(times[-1], t[-1] + 1, GRIP["hold"])
        for k in range(1, len(times)):
            if self.same[k]:
                a = times[k - 1] + (0.045 if M[k - 1]["hit"] else 0.05)
                window(min(a, times[k]), times[k], GRIP["hold"])
                if not self.apart[k]:
                    rest |= (t >= a) & (t < times[k] - 0.01)
            elif M[k]["hit"]:
                window(times[k] - 0.006, times[k] + 0.070, M[k].get("grip", GRIP["hit"]))
            else:
                window(times[k] - 0.010, times[k] + 0.010, M[k].get("grip", GRIP["passing"]))
        out = np.minimum(out, free + (np.log(GRIP["hold"]) - free) * self.held)
        return np.exp(out), rest

    def heavy(self, R, u, v, carry, breath):
        """The same places of the hand, with the way between them left to an arm that has weight."""
        who, sign, rate = self.who, self.sign, self.rate
        chest = R["UpperChest"]
        frame = chest.swapaxes(1, 2)
        whole = who.upper + who.fore
        split, k = who.upper / whole, limb.ARM / whole
        sigma, rest = self.grips()
        still = np.flatnonzero(rest[:-1] & rest[1:])
        goal = limb.ARM * (split * u + (1 - split) * v)
        first = mv(frame, who.shoulder_on(R, self.clavicle(u, breath), sign))
        a, b, a0, H = u, v, u, None
        q = np.sqrt(1 / rate / EFFORT["unit"])
        for _ in range(2):
            joint = who.shoulder_on(R, self.clavicle(a, breath), sign)
            x = goal + k * (first - mv(frame, joint))
            x = x * np.minimum(1, (limb.ARM - 0.002) / np.maximum(norm(x), 1e-6))[:, None]
            base = limb.second(k * (carry + joint), 1 / rate) + limb.G
            size = GRIP["elbow"] / np.maximum(0.02, self.law.sure(x))
            # In a pose the elbow is where the pose has it; on the way it is where elbows belong for that hand.
            firm = np.clip(np.log(GRIP["loose"] / sigma) / np.log(GRIP["loose"] / GRIP["passing"]), 0, 1) ** 2
            side = split * a0 - x * (dot(a0, x) / np.maximum(dot(x, x), 1e-9))[:, None] * split
            far = norm(side)
            firm = firm * np.clip(far / 0.16, 0, 1)
            side = side / np.maximum(far, 1e-6)[:, None] * firm[:, None]
            size = 1 / ((1 - firm) / size + firm / GRIP["pose"])
            a, b, H = limb.solve(
                mv(chest, a), mv(chest, b), base, chest, 1 / rate, split, EFFORT,
                place=(np.arange(len(u)), x, sigma / q), elbow=(self.law, size, side),
                rest=(still, GRIP["still"], GRIP["set"]), rounds=12,
            )  # fmt: skip
            a, b = mv(frame, a), mv(frame, b)
        return a, b, H[:, :, 1]

    def arrived(self, u, v):
        """The arm's weight has moved the elbow a little: a palm with a given direction still looks there on arrival."""
        there = np.searchsorted(self.t, self.times + np.where(self.hit, 0.045, 0.0))
        there = np.clip(there, 0, len(self.t) - 1)
        return strokes.rotation(self.turning, self.palms(self.straight(u[there], v[there]), self.O))

    def sprung(self, R, hand, clav, rot, u, v, carry):
        """The hand on its wrist."""
        chest, who = R["UpperChest"], self.who
        firm = self.firm * (1 + 2 * self.held)
        spot = carry + who.shoulder_on(R, clav, self.sign) + mv(chest @ rot, who.upper * u + who.fore * v)
        aim = mv(chest, mv(hand, self.axis))
        hand = chest.swapaxes(1, 2) @ swing(aim, swaying(aim, spot, firm, self.rate)) @ chest @ hand
        return within(hand, v, self.axis)

    def clear(self, R, clav, u, v, offset):
        """The arm's swing over its path, and out of the trunk, the head and what is on it."""
        rot = turn(Y, -self.sign * self.arc)
        if not self.who.keep_out:
            return rot
        body, axis = self.body, self.axis
        origin = body.sternum * axis + mv(clav, body.collar * axis)
        elbow = origin + body.upper_arm * mv(rot, u)
        wrist = elbow + body.forearm * mv(rot, v)
        tips = wrist + 0.137 * mv(rot @ self.straight(u, v) @ offset, axis)
        head = mv(R["UpperChest"].swapaxes(1, 2) @ R["Neck"], 0.058 * Z)
        out = guard(self.who.keep_out, origin, elbow, wrist, tips, self.sign, head, self.rate)
        return (fraction(out, 1 - self.close) if self.close.any() else out) @ rot

    def dance(self, R, breath, carry=None):
        """Write the rotations of the whole arm into ``R``; returns the curl of the fingers.

        ``breath``: lift of the shoulder (degrees). With ``carry``, the path of the pelvis (metres), the arm has
        weight. The first drafts of a dance do without, because they do not know that path yet.
        """
        sign, axis = self.sign, self.axis
        clav = self.clavicle(self.u, breath)
        u, v, held = self.follow(R, clav, carry)
        offset, past, fold = self.offset, self.past, None
        if carry is not None:
            u, v, fold = self.heavy(R, u, v, carry, breath)
            clav, past = self.clavicle(u, breath), v
            offset = self.arrived(u, v)
        joint = self.who.shoulder_on(R, clav, sign)
        u, v = dressed(self.who, R, joint, sign, (u, v), offset, past, self.open, 1 - self.placed, self.rate)
        v = unfolded(u, v)
        rot = self.clear(R, clav, u, v, offset)
        up = swing(mv(clav, axis), u) @ clav
        turned = np.zeros(len(u)) if fold is None else fold_turn(u, v, fold, up)
        fore = swing(u, v) @ Rotation.from_rotvec(turned[:, None] * u).as_matrix() @ up
        up = Rotation.from_rotvec(TURN * turned[:, None] * u).as_matrix() @ up
        hand = swing(v, past if carry is None else v) @ self.straight(u, v) @ offset @ turn(X, sign * self.roll)
        for share, palm in held:
            hand = blend(hand, palm, share)
        if carry is not None:
            hand = self.sprung(R, hand, clav, rot, u, v, carry)
        off = np.rad2deg(np.arccos(np.clip(dot(v, mv(hand, axis)), -1, 1)))
        kept = fraction(swing(v, mv(hand, axis)), np.minimum(1.0, WRIST_MOST / np.maximum(0.0001, off)))
        hand = kept @ swing(mv(hand, axis), v) @ hand
        fore = fore @ turn(X, fingers.forearm_part(fore.swapaxes(1, 2) @ hand))
        rots = {"Clavicle": clav, "UpperArm": rot @ up, "Forearm": rot @ fore, "Hand": rot @ hand}
        for name in ("Forearm", "Hand"):
            q = rots[name]
            rots[name] = transported(axis, mv(q, axis), q, ROLL_SMOOTH_MS * self.rate / 1000)
        rots.update(fingers.shape(rots["Hand"], sign, self.curl, self.mixed, self.names, self.who.thumb))
        side = ".R" if sign < 0 else ".L"
        R.update({name + side: R["UpperChest"] @ q for name, q in rots.items()})
        return self.curl
