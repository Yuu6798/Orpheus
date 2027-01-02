"""From a plan to bones. Feet first, then the trunk they carry, then the weapon, then the arms that hold it."""

from typing import Any

import numpy as np

from .fingers import curl
from .geometry import (
    FORWARD,
    Z,
    across,
    arc,
    blend,
    blend_over,
    cross,
    dot,
    ease,
    hump,
    matrix,
    mv,
    norm,
    quaternion,
    rotvec,
    turn,
    two_link,
    unit,
)
from .skeleton import JOINTS, SIDES, SIGN
from .timeline import in_turn

GRAVITY = 9.80665
BREATH_S = 3.4
KNEE_ROOM, HEEL_LIMIT = 0.985, 64.0
SWIVELS = np.arange(-168.0, 169.0, 6.0)  # all around, or an elbow could be left without a way to go on
ELBOW_SPEED = 13.0  # metres per second
ROUGH = SWIVELS[::2]  # enough to judge a pose


def breath(plan, t):
    """Nobody stands perfectly still. Height of the hips in metres, and degrees of the chest and the head."""
    share = np.ones(len(t))
    for begin, end, value in plan.calm:
        share += (value - share) * ease((t - begin) / max(end - begin, 1e-6))
    wave = np.sin(2 * np.pi * t / BREATH_S)
    return 0.0038 * plan.size * wave * share, -1.35 * wave * share, 0.75 * wave * share


def lean(plan, t):
    """Degrees by which a body has to lean into its own acceleration: forward, and to its left."""
    if not plan.leans:
        return np.zeros((2, len(t)))
    push = np.mean([plan.root.bend(t + d) for d in np.linspace(-0.05, 0.05, 7)], axis=0)
    a = np.radians(plan.yaw(t))
    left = push[:, 0] * np.cos(a) + push[:, 1] * np.sin(a)
    ahead = push[:, 0] * np.sin(a) - push[:, 1] * np.cos(a)
    out = np.zeros((2, len(t)))
    for begin, end, most, least in plan.leans:
        w = ease((t - begin) / 0.07) * (1 - ease((t - end) / 0.12))
        out[0] += w * np.clip(np.degrees(np.arctan2(ahead, GRAVITY)), -least, most)
        out[1] += w * np.clip(np.degrees(np.arctan2(left, GRAVITY)), -36, 36)
    return out


def body_turn(yaw, lean_turn):
    """A turn from degrees forward, to the left and around, in the heading of the fighter."""
    return turn("z", yaw + lean_turn[:, 2]) @ turn("y", lean_turn[:, 1]) @ turn("x", lean_turn[:, 0])


def trunk(plan, t, drop=0.0):
    """Places and turns from the hips to the neck, and the middle of the shoulders."""
    rig = plan.rig
    lift, chest_breath, _ = breath(plan, t)
    yaw = plan.yaw(t)
    forward, left = lean(plan, t)
    pelvis, chest = plan.pelvis(t), plan.chest(t)
    pelvis[:, 0] += 0.45 * forward
    pelvis[:, 1] += 0.5 * left
    chest[:, 0] += 0.55 * forward + chest_breath
    chest[:, 1] += 0.75 * left
    hips_turn, chest_turn = body_turn(yaw, pelvis), body_turn(yaw, chest)
    shift = plan.shift(t)
    hips = np.column_stack([plan.root(t), plan.hips(t) * rig.stand + plan.air(t) + lift - drop])
    hips += mv(turn("z", yaw), np.column_stack([shift[:, 0], -shift[:, 1], np.zeros(len(t))]) * plan.size)
    out: dict[str, Any] = dict(hips=hips, hips_turn=hips_turn, Hips=(hips, hips_turn))
    at, now = hips, hips_turn
    shares = (0.5, 1.0, 1.0) if rig.stiff_chest else (0.35, 0.72, 1.0)
    for name, share in zip(("Spine", "Chest", "UpperChest"), shares, strict=True):
        at = at + mv(now, rig.offset(name))
        now = blend(hips_turn, chest_turn, np.full(len(t), share))
        out[name] = at, now
    for s in SIDES:
        base = at + mv(now, rig.offset(f"Clavicle.{s}"))
        out[f"Clavicle.{s}"] = base
        out[f"shoulder.{s}"] = base + mv(now, rig.offset(f"UpperArm.{s}"))
    out["shoulders"] = (out["shoulder.R"] + out["shoulder.L"]) / 2
    out["chest_turn"] = chest_turn
    return out


def look(plan, t, place, upper):
    """Places and turns of neck and head. They stay as upright as the neck allows, whatever the chest does."""
    nod, forward = plan.head(t), lean(plan, t)[0]
    head = turn("z", plan.yaw(t) + nod[:, 1]) @ turn("x", nod[:, 0] + 0.35 * forward + breath(plan, t)[2])
    away = rotvec(np.swapaxes(upper, 1, 2) @ head)
    size = np.degrees(norm(away))
    soft = 50 * np.tanh(size / 50)  # runs into its limit instead of hitting it
    away = unit(away) * np.radians(np.where(size > 1e-9, soft, 0))[:, None]
    neck = place + mv(upper, plan.rig.offset("Neck"))
    half = upper @ matrix(away * 0.45)
    return neck, half, neck + mv(half, plan.rig.offset("Head")), upper @ matrix(away)


def smooth_cap(need, t, width=0.09):
    """A smooth curve that is never below `need`: the highest value nearby, averaged over the same neighbourhood."""
    if not (need > 0).any():
        return np.zeros_like(need)
    low, high = np.searchsorted(t, t - width), np.searchsorted(t, t + width, side="right")
    peak = np.array([need[a:b].max() for a, b in zip(low, high, strict=True)])
    out = np.empty_like(need)
    for i, (a, b) in enumerate(zip(low, high, strict=True)):
        w = np.cos(np.pi * (t[a:b] - t[i]) / (2 * width)) ** 2 + 1e-9
        out[i] = np.sum(w * peak[a:b]) / np.sum(w)
    return np.maximum(out, need)


def limb_turns(rig, name, start, middle, end, side):
    """Turns of both bones of an arm or a leg that share one hinge. `side` is where the middle joint sticks out."""
    a, hinge, b, hinge_b = rig.limbs[name]
    along = unit(end - start, -Z)
    axis = unit(cross(side, along))
    out = []
    for rest, rest_axis, now in ((a, hinge, unit(middle - start)), (b, hinge_b, unit(end - middle))):
        q = unit(across(axis, now))
        world = np.stack([now, q, cross(now, q)], axis=-1)
        local = np.stack([rest, rest_axis, cross(rest, rest_axis)], axis=-1)
        out.append(world @ local.T)
    return out


def ankle_over(rig, s, ball, heading, heel):
    """Where the ankle is when a foot stands on its ball, and the turn of the foot."""
    foot = turn("z", heading) @ turn("x", heel)
    return ball - mv(foot, rig.roll[s]), foot


def on_heel(rig, s, heel):
    """How high the ball of a foot is when it stands on its heel, toes up. `heel` is negative then."""
    y, z, _ = rig.soles[s].T
    lowest = (turn("x", heel)[2] @ (np.column_stack([np.zeros(len(y)), y, z]) - rig.roll[s]).T).min()
    return float(-lowest)


def raise_heel(rig, s, hip, ball, heading, heel):
    """Raise the heel until the leg reaches, and say how far the hips are still too high."""
    reach = KNEE_ROOM * sum(rig.lengths[f"Thigh.{s}"])

    def over(raised):
        return norm(ankle_over(rig, s, ball, heading, heel + raised)[0] - hip) - reach

    low, high = np.zeros(len(ball)), np.maximum(0, HEEL_LIMIT - heel)
    need = over(low) > 0
    for _ in range(30):
        middle = (low + high) / 2
        far = over(middle) > 0
        low, high = np.where(far, middle, low), np.where(far, high, middle)
    raised = np.where(need, high, 0.0)
    ankle = ankle_over(rig, s, ball, heading, heel + raised)[0]
    top = ankle[:, 2] + np.sqrt(np.maximum(0, reach**2 - norm((ankle - hip)[:, :2]) ** 2))
    return raised, np.where(over(raised) > 1e-6, np.maximum(0, hip[:, 2] - top), 0.0)


def sink(plan, now, feet, down):
    """How far the hips have to come down so that the feet that stand can stay where they are."""
    more = np.zeros(len(now["hips"]))
    for s in SIDES:
        hip = now["hips"] + mv(now["hips_turn"], plan.rig.offset(f"Thigh.{s}"))
        need = raise_heel(plan.rig, s, hip, feet[s][0], *feet[s][1].T)[1]
        more = np.maximum(more, np.where(down[s], need, 0.0))
    return more


def held(plan, s, t):
    """For every moment the number of the hold that keeps a foot on the floor, from 1, or 0."""
    out = np.zeros(len(t), int)
    for i, h in enumerate(plan.holds[f"Foot.{s}"]):
        out[(t >= h.begin - 1e-9) & (t <= (np.inf if h.end is None else h.end + 1e-9))] = i + 1
    return out


class Stage:
    """One fighter, solved for every frame. `look` gives a weapon the body it is carried by.

    A sketch stops before the arms. It is enough to judge where the hands would have to go.
    """

    def __init__(self, plan, t, sketch=False):
        self.plan, self.rig, self.t = plan, plan.rig, t
        n = len(t)
        self.points = np.zeros((n, len(JOINTS), 3))
        self.turns = np.broadcast_to(np.eye(3), (n, len(JOINTS), 3, 3)).copy()
        self.support = np.zeros((n, 2), int)
        self.lower = {}  # turns of the forearms, as far as they are known
        self._stand(legs=not sketch)
        plan.stage = self
        self._arm()
        if not sketch:
            self._reach()
            self._look()

    def put(self, name, point, turned):
        i = self.rig.index[name]
        self.points[:, i], self.turns[:, i] = point, turned

    def at(self, name):
        return self.points[:, self.rig.index[name]]

    def turned(self, name):
        return self.turns[:, self.rig.index[name]]

    def look(self, t):
        i = np.minimum(np.searchsorted(self.t, t), len(self.t) - 1)
        return {k: tuple(p[i] for p in v) if isinstance(v, tuple) else v[i] for k, v in self.trunk.items()}

    # Legs

    def _stand(self, legs):
        plan, t = self.plan, self.t
        feet = {s: plan.feet[s](t) for s in SIDES}
        down = {s: self._held(s) for s in SIDES}
        drop = np.zeros(len(t))
        for _ in range(3):
            more = sink(plan, trunk(plan, t, drop), feet, down)
            if not (more > 1e-7).any():
                break
            drop = smooth_cap(drop + more, t)
        self.drop, self.trunk = drop, trunk(plan, t, drop)
        for name in ("Hips", "Spine", "Chest", "UpperChest"):
            self.put(name, *self.trunk[name])
        for s in SIDES if legs else ():
            self._leg(s, *feet[s], down[s])

    def _held(self, s):
        self.support[:, SIDES.index(s)] = held(self.plan, s, self.t)
        return self.support[:, SIDES.index(s)] > 0

    def _leg(self, s, ball, angles, down):
        rig, now = self.rig, self.trunk
        heading, heel = angles.T
        hip = now["hips"] + mv(now["hips_turn"], rig.offset(f"Thigh.{s}"))
        above = np.clip((ball[:, 2] - self.plan.ball_height) / (0.06 * self.plan.size), 0, 1)
        # A foot in the air that is too far away just trails behind the leg, its heel does not have to help.
        heel = heel + raise_heel(rig, s, hip, ball, heading, heel)[0] * (1 - above)
        toes = turn("z", heading) @ turn("x", np.where(heel > 0, 0.7 * above * heel, heel))
        ankle, foot = ankle_over(rig, s, ball, heading, heel)
        # No part of a shoe may go through the floor while the foot is on its way.
        y, z, w = rig.soles[s].T
        sole = np.column_stack([np.zeros(len(y)), y, z])
        toe = rig.offset(f"Toe.{s}")
        low = (1 - w) * (foot[:, 2] @ sole.T) + w * ((toes[:, 2] @ (sole - toe).T) + (foot[:, 2] @ toe)[:, None])
        rise = np.where(down, 0.0, np.maximum(0, -(ankle[:, 2:3] + low).min(axis=1)))
        ankle[:, 2] += rise
        pole = unit(mv(turn("z", heading), FORWARD + SIGN[s] * 0.10 * np.array([1.0, 0, 0])))
        pole = pole + 1.2 * mv(now["hips_turn"], FORWARD + SIGN[s] * 0.16 * np.array([1.0, 0, 0]))
        knee, ankle = two_link(hip, ankle, *rig.lengths[f"Thigh.{s}"], pole)
        thigh, shin = limb_turns(rig, f"Thigh.{s}", hip, knee, ankle, unit(across(pole, unit(ankle - hip, -Z))))
        self.put(f"Thigh.{s}", hip, thigh)
        self.put(f"Shin.{s}", hip + mv(thigh, rig.offset(f"Shin.{s}")), shin)
        self.put(f"Foot.{s}", self.at(f"Shin.{s}") + mv(shin, rig.offset(f"Foot.{s}")), foot)
        self.put(f"Toe.{s}", self.at(f"Foot.{s}") + mv(foot, toe), toes)

    # Weapon

    def _arm(self):
        plan, t = self.plan, self.t
        self.drawn = np.clip(plan.drawn(t), 0, 1)
        self.scale, self.span = np.maximum(1.0, plan.scale(t)), plan.span(t)
        self.blade: Any = plan.blade(t) if plan.blade else None
        for begin, end, point in plan.limits:
            # A construct gets shorter on its way down: what is left of the way to the point is never used up early.
            on = (t >= begin) & (t <= end)
            room = norm(point - self.blade[0][on]) / plan.weapon.length_m
            self.scale[on] = np.maximum(1.0, np.minimum(self.scale[on], 1 + 0.85 * (room - 1)))
        self.sheath = plan.scabbard(t) if plan.weapon is not None and plan.weapon.kind == "katana" else None
        self.state = np.zeros(len(t), int)
        for begin, state in plan.states:
            self.state[t >= begin - 1e-9] = state

    # Arms

    def _reach(self):
        for s in SIDES:
            chest = self.turned("UpperChest")
            fore = unit(mv(chest, np.array([0.1 * SIGN[s], -0.7, -0.6])))
            for _ in range(3):
                wrist, order, firm = self.want(s, fore)
                root, clavicle = collar(self.rig, s, chest, self.trunk, wrist)
                elbow, wrist, upper, lower = self._swivel(s, root, wrist, order, firm)
                fore, self.lower[s] = unit(wrist - elbow), lower
            shoulder = root
            self.put(f"Clavicle.{s}", self.trunk[f"Clavicle.{s}"], clavicle)
            self.put(f"UpperArm.{s}", shoulder, upper)
            self.put(f"Forearm.{s}", shoulder + mv(upper, self.rig.offset(f"Forearm.{s}")), lower)
            wrist = self.at(f"Forearm.{s}") + mv(lower, self.rig.offset(f"Hand.{s}"))
            hand = loosen(self.rig, s, lower, order, np.clip(firm, 0, 1))
            self.put(f"Hand.{s}", wrist, hand)
            for name, point, turned in curl(self.rig, s, wrist, hand, self.plan.fingers[s], self.t):
                self.put(name, point, turned)

    def want(self, s, fore):
        """Hand over between the things a hand does. Returns wrists, turns and how binding these turns are."""
        t = self.t
        value, before = None, self.plan.hands[s].items[0][2]
        for (begin, end, item), needed in in_turn(self.plan.hands[s].items, t):
            on = np.ones(len(t), bool) if value is None else (t > begin) & (t <= needed)
            if not on.any():
                continue
            new = item.grasp(self, t[on], fore[on], on)
            if value is None:
                value, before = [np.array(v, float) for v in new], item
                continue
            u = (t[on] - begin) / (end - begin) if end > begin else np.ones(int(on.sum()))
            w = ease(u)
            wrist, order, firm = value
            wrist[on] += (new[0] - wrist[on]) * w[:, None]
            old, now = firm[on] * (1 - w), new[2] * w
            if before.thing == item.thing and min(firm[on][0], new[2][-1]) > 0.5:
                order[on] = blend_over(order[on], new[1], now / np.maximum(old + now, 1e-12))
                firm[on] = old + now
            else:
                order[on], firm[on] = self._over(s, on, u, order[on], firm[on], new[1], new[2], old + now)
            done = np.flatnonzero(on)[u >= 1]
            wrist[done], order[done], firm[done] = (v[u >= 1] for v in new)
            before = item
        return value

    def _over(self, s, on, u, order, firm, new, tight, between):
        """Let go, or take hold, or both: then a hand follows its arm for a moment before it takes hold of something else."""
        if min(firm[0], tight[-1]) > 0.5:
            late = u >= 0.5
            between = np.where(late, tight, firm) * (1 - hump(u))
        else:
            late = np.full(len(u), tight[-1] > firm[0])
        if s not in self.lower:
            return np.where(late[:, None, None], new, order), between
        # Seen from the arm a hand keeps its turn when it lets go, and has the one it will need when it arrives. What it
        # leaves and what it comes to may spin meanwhile. Only the last of its way follows what it takes hold of.
        arm, last = self.lower[s][on], min(int(np.searchsorted(u, 1.0)), len(u) - 1)
        turned = arm @ np.where(late[:, None, None], arm[last].T @ new[last], arm[0].T @ order[0])
        return blend_over(turned, new, late * ease(2 * u - 1)), between

    def _swivel(self, s, root, wrist, order, firm):
        """Choose where the elbow goes: one smooth path through all frames that spares the wrist and the trunk."""
        rig, t = self.rig, self.t
        chest, trunk_line = self.turned("UpperChest"), (self.at("Spine"), self.trunk["shoulders"])
        sides, elbows = elbow_choices(rig, s, root, wrist, chest)
        cost = strain(rig, s, root, elbows, wrist, sides, order, firm, trunk_line)
        # Seen from the chest: a fall or a spin takes the elbows along and is no reason to move them.
        seen = mv(np.swapaxes(chest, -1, -2), elbows - root)
        path = _shortest(cost, seen, t, 1.0 / sum(rig.arm) ** 2)
        along = unit(wrist - root, -Z)
        chosen = swing_over(sides[path, np.arange(len(t))], along, t, 0.030)
        elbow, end = two_link(root, wrist, *rig.lengths[f"UpperArm.{s}"], chosen)
        return elbow, end, *limb_turns(rig, f"UpperArm.{s}", root, elbow, end, chosen)

    # Head

    def _look(self):
        neck, half, top, head = look(self.plan, self.t, self.at("UpperChest"), self.turned("UpperChest"))
        self.put("Neck", neck, half)
        self.put("Head", top, head)


def collar(rig, s, chest, now, wrist):
    """The collar bone helps: a little always, more when the arm gets short. Gives the shoulder and the turn of the bone."""
    base, bone = now[f"Clavicle.{s}"], rig.offset(f"UpperArm.{s}")
    rest = mv(chest, unit(bone))
    far = norm(wrist - now[f"shoulder.{s}"]) / sum(rig.arm)
    want = rotvec(arc(rest, unit(wrist - base)))
    size = np.minimum(np.degrees(norm(want)) * (0.10 + 0.5 * ease((far - 0.72) / 0.4)), 24.0)
    turned = matrix(unit(want) * np.radians(size)[:, None]) @ chest
    return base + mv(turned, bone), turned


def elbow_choices(rig, s, root, wrist, chest, swivels=SWIVELS):
    """[choices, frames, 3]: where the elbow may stick out, and where it is then."""
    upper, lower = rig.lengths[f"UpperArm.{s}"]
    along = unit(wrist - root, -Z)
    side = unit(across(mv(chest, np.array([0.55 * SIGN[s], 0.42, -0.72])), along), FORWARD)
    a = np.radians(swivels)[:, None, None]
    sides = np.cos(a) * side + np.sin(a) * cross(along, side)
    far = np.clip(norm(wrist - root), abs(upper - lower) + 1e-6, upper + lower - 1e-9)
    flat = (far**2 + upper**2 - lower**2) / (2 * far)
    return sides, root + flat[:, None] * along + np.sqrt(np.maximum(0, upper**2 - flat**2))[:, None] * sides


def strain(rig, s, root, elbows, wrist, sides, order, firm, trunk_line, swivels=SWIVELS):
    """What every choice of the elbow asks of the wrist, and how much it gets in the way of the body."""
    k, n = elbows.shape[:2]
    flat = [np.broadcast_to(v, elbows.shape).reshape(-1, 3) for v in (root, elbows, wrist, sides)]
    _, fore = limb_turns(rig, f"UpperArm.{s}", *flat)
    bend = wrist_angles(rig, s, fore, np.broadcast_to(order, (k, n, 3, 3)).reshape(-1, 3, 3)).reshape(k, n, 3)
    cost = firm * comfort(bend)
    # Keep the elbow out of the trunk, off the height of the ear, and near the place where it hangs by itself.
    a, b = trunk_line
    axis = b - a
    u = np.clip(dot(elbows - a, axis) / np.maximum(dot(axis, axis), 1e-9), 0, 1)
    gap = norm(elbows - a - u[..., None] * axis) / (0.16 * rig.height / 1.62)
    high = (elbows[..., 2] - root[:, 2]) / (0.2 * rig.reach)
    cost = cost + 6 * np.maximum(0, 1.05 - gap) ** 2 + 0.9 * np.maximum(0, high) ** 2
    apart = np.abs(swivels[:, None])
    return cost + 0.10 * (apart / 90) ** 2 + 3.0 * (np.maximum(0, apart - 105) / 45) ** 2


def comfort(bend):
    """How much a wrist dislikes its three angles. About 1 where it begins to pull."""
    roll, flex, sway = np.moveaxis(bend, -1, 0)
    return (
        (roll / 75) ** 4 + (flex / 62) ** 4 + np.where(sway > 0, sway / 24, sway / 34) ** 4
        + 0.15 * (roll / 75) ** 2 + 0.1 * (flex / 62) ** 2
    )  # fmt: skip


def wrist_angles(rig, s, fore, hand):
    """Degrees of a hand against its forearm: palm turned up, bent to the palm, bent to the thumb.

    The forearm turns first and takes the two axes of the wrist along.
    """
    _, thumb, palm = rig.hands[s][0].T
    axis = rig.limbs[f"UpperArm.{s}"][2]
    q = quaternion(np.swapaxes(fore, -1, -2) @ hand)
    w, v = q[..., :1], q[..., 1:]
    along = (v @ axis)[..., None]
    half = np.arctan2(along, w)
    # What is left after the turn about the forearm has been taken away in front.
    c, d = np.cos(half), np.sin(half)
    rest = c * v - d * (w * axis + cross(axis, v))
    size = norm(rest)[..., None]
    swing = np.degrees(rest * 2 * np.arctan2(size, c * w + d * along) / np.maximum(size, 1e-300))
    roll = np.degrees(2 * half[..., 0])
    return np.stack([-SIGN[s] * roll, -SIGN[s] * (swing @ thumb), SIGN[s] * (swing @ palm)], axis=-1)


def loosen(rig, s, fore, hand, firm):
    """What is left of a grip: both turns of a wrist get smaller by themselves, so neither of them grows on the way."""
    axis = rig.limbs[f"UpperArm.{s}"][2]
    grip = np.swapaxes(fore, -1, -2) @ hand
    q = quaternion(grip)
    roll = 2 * np.arctan2(dot(q[..., 1:], axis), q[..., 0])
    swing = rotvec(np.swapaxes(matrix(roll[:, None] * axis), -1, -2) @ grip)
    part = (firm > 1e-3) & (firm < 1)
    for first, last in np.flatnonzero(np.diff(np.r_[0, part, 0])).reshape(-1, 2):
        # While it is loose the hand does not change its mind about which way it has been turned.
        way = np.unwrap(roll[first:last])
        firmest = int(np.argmax(firm[first:last]))
        roll[first:last] = way - way[firmest] + roll[first + firmest]
    left = fore @ matrix((roll * firm)[:, None] * axis) @ matrix(swing * firm[:, None])
    return np.where((firm >= 1)[:, None, None], hand, left)


def _shortest(cost, elbows, t, scale):
    """The way of an elbow through the candidates of all frames."""

    def hop(i):
        dt, far = max(t[i] - t[i - 1], 1e-3), norm(elbows[:, None, i] - elbows[None, :, i - 1])
        # Nobody throws an elbow around faster than this, however uncomfortable the way is.
        return scale * (0.5 * far**2 / dt + 400 * np.maximum(0, far - ELBOW_SPEED * dt) ** 2)

    share = 60 * np.r_[1 / 60, np.maximum(np.diff(t), 1e-3)]
    return cheapest(cost * share, hop)


def cheapest(cost, hop):
    """The cheapest way through the candidates of all moments (dynamic programming). `hop(i)` is the price to get to i."""
    k, n = cost.shape
    total, back = cost[:, 0].copy(), np.zeros((k, n), int)
    for i in range(1, n):
        step = total[None] + hop(i)
        back[:, i] = np.argmin(step, axis=1)
        total = step[np.arange(k), back[:, i]] + cost[:, i]
    path = np.empty(n, int)
    path[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[path[i], i]
    return path


def swing_over(side, along, t, sigma):
    """Smooth a direction across a moving line by its angle around it.

    As an average of directions it would flip within a single frame whenever it goes over to the other side.
    """
    zero = [side[0]]  # a direction that the line takes along without a turn of its own
    for turned in arc(along[:-1], along[1:]):
        zero.append(turned @ zero[-1])
    zero = unit(across(np.array(zero), along))
    over = cross(along, zero)
    angle = soften(np.unwrap(np.arctan2(dot(side, over), dot(side, zero)))[:, None], t, sigma)
    return np.cos(angle) * zero + np.sin(angle) * over


def soften(values, t, sigma):
    """Average over neighbouring moments. Frames in which the clock stands still count once."""
    once = np.r_[True, np.diff(t) > 1e-9]
    at, rows = t[once], values[once]
    low, high = np.searchsorted(at, t - 3 * sigma), np.searchsorted(at, t + 3 * sigma, side="right")
    out = np.empty_like(values)
    for i, (a, b) in enumerate(zip(low, high, strict=True)):
        w = np.exp(-0.5 * ((at[a:b] - t[i]) / sigma) ** 2)
        out[i] = w @ rows[a:b] / w.sum()
    return out
