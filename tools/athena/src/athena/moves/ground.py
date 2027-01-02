"""Standing, dashing, vanishing and braking."""

from typing import Any

import numpy as np

from ..fit import SPIKE, burden, fitted
from ..geometry import about, mv, turn
from ..plan import (
    OTHER,
    STANCES,
    Behind,
    Carried,
    Gripping,
    Holding,
    Relay,
    Resting,
    Scabbard,
    Sheathed,
    Still,
    Touching,
)
from ..skeleton import SIDES, SIGN
from ..timeline import Curve, owned

BODY = ("hips", "shift", "pelvis", "chest", "head")
SWORD: dict[str, Any] = dict(place=(-0.02, 0.40, -0.27), along=(0.02, 0.93, 0.37), twist=0.5, tilt=0.3)
SPEAR: dict[str, Any] = dict(place=(-0.136, 0.29, -0.29), along=(0.10, 0.97, 0.20), twist=0.0, tilt=0.25)
HILT = 0.26  # the hilt that the guard above is made for, in lengths of the neutral arm
# A mean burden below EASY needs no better way, below GOOD no second search, and above HARD one hand lets go.
EASY, GOOD, HARD = 1.5, 2.0, 3.0
CLOSE_S = 0.028  # how far apart the moments are at which a way is looked at
PIVOT = 25.0  # a body that turns further than this turns its feet on the spot, too
FOOT_SPEED = 3.3  # how much faster than the body a foot may swing
# Hips (share of the standing height), and degrees of pelvis and chest: forward, to the left, turned to the left.
READY: dict[str, Any] = {
    "natural": (1.0, (1, 0, 0), (2, 0, 0)),
    "sword": (0.95, (4, 0, -4), (5, 0, -6)),
    "spear": (0.90, (4, 0, -34), (8, 0, -46)),
}


def ready(plan):
    """The stance that fits what is in the hands."""
    if plan.weapon is None or plan.away:
        return "natural"
    if plan.weapon.kind == "spear":
        return "spear"
    return "sword" if plan.out else "natural"


def carry(plan):
    """How a drawn weapon is held on guard.

    A hilt that is long for these arms is held further away from the belly, and so is any hilt in front of a body
    whose hips are further ahead of its shoulders than those of the neutral one.
    """
    if plan.weapon.kind == "spear":
        return Carried(plan, **SPEAR)
    held = Carried(plan, **SWORD)
    left, forward, up = held.place
    long = max(0.0, plan.weapon.tail_m / plan.reach - HILT)
    held.place = left, forward + min(long + plan.rig.belly / plan.reach, 0.10), up
    return held


def begin(plan):
    """What is true before the first frame."""
    plan.out = plan.weapon is not None and plan.weapon.kind == "spear"
    name = ready(plan)
    hips, pelvis, chest = READY[name]
    plan.ready = name
    for s in SIDES:
        ball, heading, heel = plan.place(name, s, 0.0)
        plan.feet[s] = Relay(Still(ball, heading, heel))
        plan.holds[f"Foot.{s}"][0].point = ball
    plan.hips.start = np.asarray(hips, float)
    plan.pelvis.start, plan.chest.start = np.array(pelvis, float), np.array(chest, float)
    if plan.weapon is None:
        return
    if plan.weapon.kind == "katana":
        plan.scabbard = Relay(Scabbard(plan))
        plan.blade = Relay(Sheathed(plan))
        plan.hands["L"].items = [(-1.0, -1.0, Holding(plan))]
        plan.fingers["L"] = [(-1.0, 0.0, "grip")]
    else:
        plan.blade = Relay(carry(plan))
        for s in SIDES:
            plan.hands[s].items = [(-1.0, -1.0, Gripping(plan, s))]
            plan.fingers[s] = [(-1.0, 0.0, "grip")]


def guard(plan, start, end, feet=True):
    """Come to rest, ready for whatever is next."""
    name = ready(plan)
    hips, pelvis, chest = READY[name]
    plan.cut(start, *BODY)
    plan.pose(end, hips=hips, shift=0.0, pelvis=pelvis, chest=chest, head=0.0)
    if feet:
        plan.stand(name, start + 0.1 * (end - start), end)
    hands(plan, start, end)
    plan.breathe(start, end, 1.0)


def hands(plan, start, end):
    """Hands and weapon go back to where they are carried."""
    if plan.weapon is None or plan.away:
        for s in SIDES:
            plan.hands[s].to(start, end, Resting(plan, s))
            plan.finger(s, start, "relaxed", 0.2)
    elif plan.out:
        whole = end - start
        plan.span.cut(start)
        plan.span.to(end, plan.weapon.grip_span_m)
        # Both hands let the handle turn on its way back, and close again.
        loose = Curve(1.0).to(start, 1.0).to(start + 0.25 * whole, 0.0).to(start + 0.72 * whole, 0.0).to(end, 1.0)
        take_hold(plan, start, end, loose)
        lead(plan, start, end, carry(plan))
    else:
        plan.hands["R"].to(start, end, Resting(plan, "R"))
        plan.finger("R", start, "relaxed", 0.2)
        plan.hands["L"].to(start, end, Holding(plan))
        plan.finger("L", start, "grip", 0.2)


def take_hold(plan, begin, end, firm=1.0, upright=False, sides="LR"):
    """Both hands hold the weapon in one way. A hand that has to turn around on it lets go first, one after the other."""
    for i, s in enumerate(sides):
        held, new = plan.hands[s].items[-1][2], Gripping(plan, s, firm, upright)
        if not isinstance(held, Gripping):
            plan.hands[s].to(begin, end, new)
            plan.finger(s, max(begin, end - 0.08), "grip")
        elif held.upright != upright:
            # Open on the shaft until it lies almost as it will in the end: half way no wrist could hold it.
            whole, late = end - begin, 0.10 * i * (end - begin)
            shut = begin + 0.58 * whole + late
            plan.hands[s].to(begin + late, begin + 0.34 * whole + late, Touching(plan, s, firm, held.upright))
            plan.hands[s].to(shut, shut + 0.32 * whole, new)
            plan.finger(s, begin + late, "open", 0.05)
            plan.finger(s, shut + 0.32 * whole - 0.05, "grip", 0.06)
        elif held.firm != firm:
            plan.hands[s].to(begin, begin, new)


def taken_along(plan, t, move=(0, 0, 0), swing=None, roll=0.0):
    """The weapon as it is held at this moment, from then on carried by the body. It may be moved and turned a little."""
    now = np.array([t])
    place, turned = plan.blade(now)
    body = plan.carriage(now, 0.6, 0.35)[0].T
    near = body @ (place[0] - plan.body(now)["shoulders"][0]) / plan.reach + move
    swing = np.eye(3) if swing is None else swing
    along = swing @ body @ turned[0, :, 2]
    edge = about(along, roll) @ swing @ body @ -turned[0, :, 1]
    near, along, edge = (tuple(v * [1, -1, 1]) for v in (near, along, edge))
    return Carried(plan, near, along, edge)


def lead(plan, start, end, goal):
    """Bring a held weapon to somewhere else, around the body.

    The straight way is often one that no wrist can go, or it runs through the ground. Then look for a place to go by,
    and if no way is good for both hands, let one of them go and take hold again at the end.
    """
    whole, middle = end - start, (start + end) / 2
    times = np.linspace(start, end, max(9, int(np.ceil(whole / CLOSE_S)) + 1))[1:-1]
    sides = [s for s in SIDES if isinstance(plan.hands[s].items[-1][2], Gripping)]

    def cost(other, sides):
        """How hard a way is on the whole, or at its worst moment."""
        each = (burden(other, times, sides).reshape(-1, len(times)) ** 2).sum(axis=0)
        return float(max(each.mean(), each.max() / SPIKE))

    ways = []
    for far in (False, True):  # sometimes a wrist can only go the longer way around
        straight = plan.fork()
        straight.blade.hand(start, end, owned(goal, straight), around=Behind(straight), far=far)
        ways.append((cost(straight, sides), straight))
        if ways[-1][0] < EASY:
            plan.blade.hand(start, end, goal, around=Behind(plan), far=far)
            return
        straight.stage = None

    def by(straight):
        def write(other, x):
            stop = taken_along(straight, middle, x[:3], turn("z", x[3]) @ turn("x", x[4]), x[5])
            other.blade.hand(start, start + 0.62 * whole, owned(stop, other), around=Behind(other))
            other.blade.hand(start + 0.38 * whole, end, owned(goal, other), around=Behind(other))

        return write

    def around(sides):
        """The best way by somewhere else: how hard it still is, and what to write."""
        best = np.inf, None, None
        for _, straight in sorted(ways, key=lambda way: way[0]):
            write, other = by(straight), plan.fork()
            x = fitted(plan, write, np.zeros(6), [0.10, 0.10, 0.10, 28, 28, 45], times, sides)
            write(other, x)
            best = min(best, (cost(other, sides), write, x), key=lambda way: way[0])
            if best[0] < GOOD:
                break
        return best

    best = around(sides)
    if best[0] > HARD and len(sides) == 2 and whole > 0.2:
        for keep, free in ("R", "L"), ("L", "R"):
            found = around([keep])
            if found[0] < 0.5 * best[0]:
                best = found
                _let_go(plan, free, start, end)
                break
    _, write, x = best
    write(plan, x)


def keep_clear(plan, begin, end):
    """A weapon that is just taken along may get in the way of a body that bends. Then hold it somewhere else."""
    if plan.weapon is None or not plan.out or plan.away:
        return
    times = np.linspace(begin, end, max(6, int(np.ceil((end - begin) / CLOSE_S)) + 1))
    sides = [s for s in SIDES if isinstance(plan.hands[s].items[-1][2], Gripping)]
    if np.sum(burden(plan.fork(), times, sides) ** 2) < EASY * len(times):
        return
    now = plan.fork()

    def write(other, x):
        by = taken_along(now, begin, x[:3], turn("z", x[3]) @ turn("x", x[4]))
        other.blade.hand(begin, begin + 0.3 * (end - begin), owned(by, other))

    write(plan, fitted(plan, write, np.zeros(5), [0.08, 0.08, 0.08, 20, 20], times, sides))


def _let_go(plan, side, start, end):
    """Take one hand off the weapon, and take hold again in time."""
    grip, whole = plan.hands[side].items[-1][2], end - start
    plan.hands[side].to(start, start + 0.36 * whole, Resting(plan, side, (0.10, 0.28, -0.22)))
    plan.hands[side].to(start + 0.56 * whole, end, grip)
    plan.finger(side, start, "open", 0.05)
    plan.finger(side, end - 0.07, "grip", 0.07)


def heading_to(now, goal):
    """The same heading as `goal`, reached from `now` by the shorter turn."""
    return now + (goal - now + 180) % 360 - 180


def heading_of(way):
    """The heading that looks along a direction on the ground."""
    return float(np.degrees(np.arctan2(way[0], -way[1])))


def ahead(yaw):
    a = np.radians(yaw)
    return np.array([np.sin(a), -np.cos(a)])


def burst_dash(plan, act):
    """Sink, lean so far that the body falls, kick off from the rear foot, and run under it."""
    d = act.data
    start, wait, seconds, far = d["start_s"], d["anticipation_s"], d["duration_s"], d["distance_m"]
    kick, stop = start + wait, start + wait + seconds
    now = float(plan.yaw(start))
    yaw = heading_to(now, now if d["direction_deg"] is None else d["direction_deg"])
    way, origin = ahead(yaw), plan.root(start)
    leave = 0.0
    if act.next_kind == "slide_brake" and act.follow <= stop + 0.06:
        leave = 2.4 * act.next_data["skid_m"] / act.next_data["duration_s"]
    rise, fall = min(0.16, 0.36 * seconds), min(0.16, 0.34 * seconds)
    top = (far - 0.5 * leave * fall) / (seconds - 0.5 * rise - 0.5 * fall)

    plan.cut(start, "root", "yaw", *BODY)
    plan.yaw.to(start + 0.8 * wait, yaw)
    if abs(yaw - now) > PIVOT:  # feet that stay as they are would wring the hips
        for s in SIDES:
            plan.pivot(s, start, start + 0.8 * wait)
    dip = -0.025 * plan.size
    plan.root.to(start + 0.5 * wait, origin + dip * way)
    plan.root.to(kick + rise, origin + 0.5 * top * rise * way, top * way)
    plan.root.to(stop - fall, origin + (far - 0.5 * (top + leave) * fall) * way, top * way)
    plan.root.to(stop, origin + far * way, leave * way)
    plan.pose(start + 0.7 * wait, hips=0.80, shift=0.0, pelvis=(14, 0, 0), chest=(24, 0, 0), head=(-6, 0))
    plan.pose(kick + rise, hips=0.88, shift=0.0, pelvis=(19, 0, 0), chest=(33, 0, 0), head=(6, 0))
    plan.pose(stop, hips=0.90, shift=0.0, pelvis=(10, 0, 0), chest=(16, 0, 0), head=(0, 0))
    plan.leans.append((kick - 0.06, stop - 0.02, d["lean_max_deg"], 24.0))
    plan.breathe(start, kick, 0.2)

    balls = {s: plan.feet[s](np.array([start]))[0][0, :2] @ way for s in SIDES}
    rear = min(SIDES, key=lambda s: balls[s])
    act.rest = _run(plan, rear, origin, way, yaw, far, kick, stop, sliding=leave > 0)
    spot = plan.feet[rear](np.array([start]))[0][0]
    plan.cue("dash_burst_kick", kick, origin_m=[*spot[:2], 0.0], direction=[*way, 0.0], foot=rear)
    keep_clear(plan, start, stop)
    act.done = stop


def _run(plan, rear, origin, way, yaw, far, kick, stop, sliding):
    """Put the feet down where the body comes by, one after the other."""
    times = np.linspace(kick - 0.05, stop, 800)
    gone = np.maximum.accumulate((plan.root(times) - origin) @ way)
    size = plan.size
    # A foot that overtakes the body is fast, but not faster than this.
    fastest = max(FOOT_SPEED * float(np.max(np.gradient(gone, times))), 8.0 * size)

    def when(distance):
        return float(np.interp(distance, gone, times))

    def put(side, begin, land, ball, heading, heel=0.0, lift=0.17):
        near = plan.feet[side](np.array([begin]))[0][0, :2]
        land = max(land, begin + 1.875 * float(np.hypot(*(ball[:2] - near))) / fastest)
        plan.step(side, begin, land, ball, heading, heel, lift=lift * size)
        return land

    count = int(np.clip(round(far / (1.25 * size)), 1, 60))
    spots = [far * (i + 1) / (count + 1) for i in range(count)]
    behind = float((plan.feet[rear](np.array([kick]))[0][0, :2] - origin) @ way)
    side, free = OTHER[rear], {rear: when(min(behind + 0.50 * size, 0.34 * size)), OTHER[rear]: kick - 0.07}
    for spot in spots:
        ball = mv(turn("z", yaw), np.array([SIGN[side] * 0.06 * size, 0, plan.ball_height]))
        ball[:2] += origin + (spot + 0.06 * size) * way
        land = put(side, free[side], when(spot - 0.18 * size), ball, yaw + SIGN[side] * 3)
        plan_arms(plan, side, land - 0.06, land + 0.05)
        free[side] = max(when(spot + 0.44 * size), land + 0.03)
        side = OTHER[side]
    if not sliding:
        name = ready(plan)
        goals = {s: plan.place(name, s, stop, origin + far * way, yaw) for s in SIDES}
        land = put(side, free[side], stop - 0.03, *goals[side], lift=0.12)
        side = OTHER[side]
        land = put(side, free[side], land + 0.10, *goals[side], lift=0.08)
        plan.ready = name
    plan.loose = free  # a slide takes the feet over from here
    return stop if sliding else land


def reach_out(plan, begin, end, **places):
    """Empty hands go somewhere. Hands that hold something keep holding it."""
    for s, place in places.items():
        if isinstance(plan.hands[s].items[-1][2], Resting):
            plan.hands[s].to(begin, end, Resting(plan, s, place))
            plan.finger(s, begin, "open")


def plan_arms(plan, side, begin, end):
    """Empty hands swing against the legs."""
    for s in SIDES:
        holds = plan.hands[s].items[-1][2]
        if isinstance(holds, Resting):
            place = (0.05, 0.27, -0.20) if s != side else (0.13, -0.27, -0.22)
            plan.hands[s].to(max(begin, plan.hands[s].items[-1][1]), end + 0.05, Resting(plan, s, place))


def blink_step(plan, act):
    """Crouch, and be somewhere else a few frames later. Both feet leave the floor and arrive together."""
    d = act.data
    start, leave = d["start_s"], d["start_s"] + d["coil_s"]
    land = leave + d["travel_s"]
    origin = plan.root(start)
    offset = np.array(d["offset_xy_m"])
    yaw = float(plan.yaw(start))
    local = mv(turn("z", -yaw), np.array([*offset, 0.0])) / max(float(np.hypot(*offset)), 1e-6)
    plan.cut(start, "root", "yaw", *BODY)
    plan.root.to(leave, origin).to(land, origin + offset)
    plan.yaw.to(leave, yaw).to(land, yaw + d["yaw_delta_deg"])
    hips, pelvis, chest = READY[ready(plan)]
    bow = (-22 * local[1], 16 * local[0], 0)
    plan.pose(leave, hips=0.80 * hips, shift=0.0, pelvis=np.add(pelvis, np.multiply(0.5, bow)),
              chest=np.add(chest, bow), head=0.0)  # fmt: skip
    plan.pose(
        land, hips=0.84 * hips, shift=0.0, pelvis=pelvis, chest=np.add(chest, np.multiply(0.5, bow)), head=0.0
    )
    leap(plan, leave, land, ready(plan))
    plan.warp(leave, land, origin_m=[*origin, plan.rig.stand], target_m=[*(origin + offset), plan.rig.stand])
    act.done = land
    rest = min(land + 0.24, act.follow)
    if rest > land + 0.06:
        plan.pose(rest, hips=hips, shift=0.0, pelvis=pelvis, chest=chest, head=0.0)
    keep_clear(plan, start, max(rest, land))


def leap(plan, leave, land, stance, up=0.06):
    """Take both feet along and put them down in a stance."""
    for s in SIDES:
        out, forward, toes, _ = STANCES[stance][s]
        plan.ride(s, leave, leave + 0.45 * (land - leave), SIGN[s] * out, forward + 0.1, up, SIGN[s] * toes, 12.0)
        ball, heading, heel = plan.place(stance, s, land)
        plan.step(s, leave + 0.5 * (land - leave), land, ball, heading, heel, lift=0.0)
    plan.ready = stance


def slide_brake(plan, act):
    """Turn sideways and let both edges eat the speed."""
    d = act.data
    start, stop = d["start_s"], d["start_s"] + d["duration_s"]
    speed = plan.root.slope(start)
    fast = float(np.hypot(*speed))
    yaw = float(plan.yaw(start))
    way = speed / fast if fast > 0.2 else ahead(yaw)
    origin = plan.root(start)
    plan.cut(start, "root", "yaw", *BODY)
    plan.root.to(stop, origin + d["skid_m"] * way)
    plan.yaw.to(start + 0.75 * d["duration_s"], yaw + d["turn_yaw_deg"])
    for s in SIDES:
        out, forward, toes, _ = STANCES["wide"][s]
        free = min(getattr(plan, "loose", {}).get(s, start), start + 0.02)
        plan.ride(s, free, start + 0.07, SIGN[s] * out, forward + 0.1, 0.0, SIGN[s] * toes, 0.0, slide=True)
        plan.plant(s, stop)
    plan.pose(
        start + 0.5 * d["duration_s"], hips=0.70, shift=0.0, pelvis=(20, 0, 0), chest=(30, 0, 0), head=(-4, 0)
    )
    plan.pose(stop + 0.05, hips=0.74, shift=0.0, pelvis=(12, 0, 0), chest=(16, 0, 0), head=(0, 0))
    plan.leans.append((start + 0.02, stop, 10.0, 24.0))
    reach_out(plan, start, start + 0.14, R=(0.34, -0.12, -0.20), L=(0.26, 0.24, -0.26))
    plan.cue("slide_brake_spray", start, end_s=stop, origin_m=[*origin, 0.0], skid_m=d["skid_m"])
    keep_clear(plan, start, stop)
    act.done = stop
