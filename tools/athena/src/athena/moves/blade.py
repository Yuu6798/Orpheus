"""Sword work: the draw that is already a cut, cuts from a raised blade, shaking it off, putting it back, and a clash."""

import numpy as np

from ..fit import fitted
from ..geometry import Z, cross, mv, turn, unit
from ..plan import Behind, Carried, Fixed, Gripping, Holding, Plane, Resting, Scabbard, Sheathed
from ..skeleton import SIDES
from ..timeline import Curve
from .ground import BODY, READY, ahead, carry, lead, take_hold, taken_along

BELT = np.array([0.19, 0.0, 0.025])  # where the belt holds the scabbard: left, forward and up from the hips
PULL = 0.14  # how far the left hand may pull the scabbard back
SWEET = 0.74  # where a blade should meet what it cuts, as a share of its length
LUNGE = 0.56  # how far ahead of the back foot the hips can get in a cut
WINDUP = dict(slash=1.3, iai_draw_slash=1.35)  # how long before the hit it all wants to begin, in windups


def plane_axes(heading, steep, way):
    """Straight ahead, and the way of the cut: to the right for +1, to the left for -1, coming down by `steep` degrees."""
    a = np.radians(steep)
    side = mv(turn("z", heading), np.array([-way, 0.0, 0.0]))
    return np.array([*ahead(heading), 0.0]), np.cos(a) * side - np.sin(a) * Z


def spoke(plane, degrees):
    """A direction in the plane of a cut."""
    a = np.radians(degrees)
    return np.cos(a) * plane[0] + np.sin(a) * plane[1]


def polar(plane, centre, point):
    """Heading and distance of a point in the plane, seen from the centre."""
    v = point - centre
    return float(np.degrees(np.arctan2(v @ plane[1], v @ plane[0]))), float(np.hypot(v @ plane[0], v @ plane[1]))


def crossing(lateral, length):
    """The heading at which the best part of the blade crosses the line straight ahead of the body."""
    return -float(np.degrees(np.arcsin(np.clip(lateral / (SWEET * length), -0.85, 0.85))))


def passing(plan, track, first, last, kind):
    """Note the time in which the blade really cuts."""
    times = np.linspace(track.blade.pieces[0][0], track.blade.head[0], 2000)
    speed = np.gradient(track.blade(times), times)  # at the end of its way a blade only follows the hands
    on = (track.blade(times) >= first) & (track.blade(times) <= last) & (speed > 0.2 * speed.max())
    plan.cuts.append((float(times[on][0]), float(times[on][-1]), kind))


def slash(plan, act):
    """Raise the blade, step in, and let it fall through the target."""
    d = act.data
    hit = d["impact_s"]
    windup = min(d["windup_s"], (hit - act.begin) / WINDUP["slash"])  # the action before may leave less time
    top = hit - 0.62 * windup
    # In a hurry the blade is not held up high, it swings around into the cut.
    up = min(top + 0.12 * windup, max(top - 0.02, act.begin + 0.15))
    plan.breathe(act.begin, top, 0.1)
    first, last = d["arc_deg"]
    way = 1.0 if last > first else -1.0
    first, last, steep = way * first, way * last, d["cut_angle_deg"]
    two = d["two_handed"] >= 0.5
    yaw = float(plan.yaw(act.begin))
    origin, step, reach, length = plan.root(act.begin), d["step_m"], plan.reach, plan.weapon.length_m
    plane = plane_axes(yaw, steep, way)
    low = 1.0 if steep >= 0 else 0.93
    behind = float((origin - plan.feet["L"](np.array([act.begin]))[0][0][:2]) @ ahead(yaw))
    far = min(step, max(0.0, LUNGE * plan.size - behind))  # the hips wait for the back foot when the step is long
    shoulder = "shoulders" if two else "shoulder.R"

    def write(plan, x):
        aside, hands, radii, turns, bows, ends = x[0], x[1:4], x[4:7] * reach, x[7:10], x[10:13], x[13:15]
        plan.cut(act.begin, "root", "yaw", *BODY)
        plan.root.to(top, origin + 0.25 * far * ahead(yaw))
        plan.root.to(hit + 0.05, origin + far * ahead(yaw))
        if far < step:
            plan.root.to(hit + 0.24, origin + step * ahead(yaw))
        for t, hips, pelvis, bow, turned in zip(
            (top - 0.02, hit - 0.01, hit + 0.16), (0.95, 0.90, 0.88), (0, 8, 10), bows, -way * turns, strict=True
        ):
            plan.pose(t, hips=hips * low, shift=(0, 0.02), pelvis=(pelvis, 0, 0.45 * turned), chest=(bow, 0, turned),
                      head=(3, 0))  # fmt: skip
        _step_in(plan, top, hit, yaw)

        def centre(t):
            return plan.torso(t)[shoulder]

        middle = centre(hit)[0] + aside * reach * cross(*plane)
        whole, swing = hit - top, hands[1] - hands[0]
        hand = Curve(hands[0]).to(top, hands[0]).to(hit, hands[1], 1.7 * swing / whole)
        radius = Curve(radii[0]).to(top, radii[0]).to(hit, radii[1], 1.2 * (radii[1] - radii[0]) / whole)
        lateral = radii[1] * np.sin(np.radians(hands[1])) - (plan.torso(hit)["shoulders"][0] - middle) @ plane[1]
        meet = crossing(float(lateral), length)
        fast = 2.1 * (meet - ends[0]) / whole
        gone = max(0.06, 2.0 * (ends[1] - meet) / fast)
        blade = Curve(ends[0]).to(top, ends[0]).to(hit, meet, fast)
        blade.to(hit + gone, ends[1], 0.05 * fast).to(hit + gone + 0.14, ends[1] + 2)
        hand.to(hit + 1.1 * gone, hands[2])
        radius.to(hit + 1.1 * gone, radii[2])
        track = Plane(centre, middle, *plane, blade, hand, radius)
        plan.blade.hand(act.begin, up, track)
        for s in SIDES:
            if s == "R" or two:
                take_hold(plan, act.begin, min(hit - 0.02, act.begin + 0.16), sides=s)
        return track

    liked, spread = _cut_shape(steep, way, two, first, last)
    times = np.r_[np.linspace(top, hit, 5), hit + np.array([0.02, 0.04, 0.06, 0.09, 0.13, 0.20, 0.30])]
    chosen = fitted(plan, write, liked, spread, times, "RL" if two else "R")
    track = write(plan, chosen)
    lead(plan, act.begin, up, track)
    passing(plan, track, max(first, chosen[13]), min(last, chosen[14]), "slash")
    if not two:
        plan.hands["L"].to(act.begin, top, Resting(plan, "L", (0.24, 0.12, -0.24)))
    plan.cue(
        "sword_slash_apex",
        hit,
        mode="slash",
        cut_angle_deg=steep,
        rising=steep < 0,
        to="right" if way > 0 else "left",
    )
    act.done, act.through, act.rest = hit, plan.cuts[-1][1], hit + d["zanshin_s"]


def _cut_shape(steep, way, two, first, last):
    """The numbers a cut starts its search from. A broad search over many cuts found them to spare the arms.

    The plane beside the shoulders; then for raised, hit and end: heading of the hands, their distance, the turn of the
    chest and its bow; and the heading of the raised blade and of its end. The hands are always ahead of the blade.
    """
    level, down = np.cos(np.radians(steep)), max(steep, 0.0)
    left = way < 0
    if two:
        hands = -22 - 0.7 * down, 44 - 0.12 * down, (110 - 0.5 * down) if left else (105 - 0.15 * down)
        turns = (-36, 28 * level, 62 * level) if left else (-20, 44 * level, 62 * level)
        aside, radii, bows = 0.03, (0.44, 0.50, 0.46), (-2, 15 + 0.12 * down, 20 + 0.2 * down)
    else:
        hands = -44 - 0.25 * down, 46 if left else 35, 105 if left else 115
        turns, aside = (-34, 14 * level, 52 * level), 0.07 - 0.002 * down
        radii, bows = (0.37, 0.52, 0.43), (-4, 11 + 0.1 * down, 17 + 0.1 * down)
    back = np.clip(first - 24 - 0.45 * down, -165, -96)
    liked = [aside, *hands, *radii, *turns, *bows, back, min(last, 52.0 - 0.15 * down)]
    return liked, [0.05, 14, 8, 12, 0.05, 0.03, 0.05, 12, 10, 14, 6, 7, 8, 12, 8]


def _step_in(plan, top, hit, yaw):
    """The right foot lands just before the blade does, the left one is drawn after it."""
    place = {s: plan.place("sword", s, hit + 0.05, heading=yaw) for s in SIDES}
    plan.step("R", top - 0.02, hit - 0.02, *place["R"])
    plan.step("L", hit + 0.05, hit + 0.24, *place["L"], lift=0.02 * plan.size)
    plan.ready = "sword"


def iai_draw_slash(plan, act):
    """Hand to the hilt, turn the scabbard into the plane of the cut, draw along it, and let the blade whip around."""
    d = act.data
    hit = d["impact_s"]
    windup = min(d["windup_s"], (hit - act.begin) / WINDUP["iai_draw_slash"])
    grab, out = hit - 0.90 * windup, hit - 0.30 * windup
    plan.breathe(act.begin, grab, 0.1)
    yaw, root = float(plan.yaw(act.begin)), plan.root(act.begin)
    size, reach, length = plan.size, plan.reach, plan.weapon.length_m
    first, last = d["arc_deg"]
    plane = plane_axes(yaw, d["cut_angle_deg"], 1.0)
    normal = cross(*plane)
    place = {s: plan.place("low", s, hit, at=root + 0.16 * size * ahead(yaw), heading=yaw) for s in SIDES}

    def write(plan, x):
        start, turns, hips, bows, belt, hands, radii, end, more = (
            x[0], x[1:5], x[5:7], x[7:10], x[10:13], x[13:15], x[15:17] * reach, x[17], x[18:21]
        )  # fmt: skip
        plan.cut(act.begin, "root", "yaw", *BODY)
        plan.root.to(grab, root).to(hit + 0.04, root + 0.16 * size * ahead(yaw))
        plan.pose(
            grab, hips=0.87, shift=0.0, pelvis=(8, 0, 0.45 * turns[0]), chest=(bows[0], 0, turns[0]), head=(-4, 0)
        )
        plan.pose(out, hips=0.85, shift=0.0, pelvis=(7, 0, hips[0]), chest=(bows[1], 0, turns[1]), head=(-2, 0))
        plan.pose(
            hit, hips=0.85, shift=(0, 0.02), pelvis=(6, 0, hips[1]), chest=(bows[2], 0, turns[2]), head=(0, 0)
        )
        plan.pose(hit + 0.18, hips=0.85, shift=(0, 0.02), pelvis=(6, 0, 0.45 * turns[3]), chest=(bows[2], 0, turns[3]),
                  head=(1, 0))  # fmt: skip
        plan.step("L", act.begin + 0.02, grab + 0.04, *place["L"])
        plan.step("R", grab, hit - 0.02, *place["R"])
        # At `out` the scabbard lies in the plane of the cut, and the blade has just left it.
        now = plan.torso(out)
        body = now["hips_turn"][0]
        ray = spoke(plane, start), spoke(plane, start + 90)
        seen = [v @ body * [1, -1, 1] for v in (-ray[0], ray[1])]
        # The scabbard slides and turns in the belt, but it stays there.
        hole = BELT + [belt[1], 0, belt[2]] + max(belt[0], -PULL) * seen[0]
        mouth = now["hips"][0] + body @ (hole * [1, -1, 1]) * size
        plan.scabbard.hand(grab - 0.04, out, Scabbard(plan, tuple(hole), *map(tuple, seen)))
        plan.scabbard.hand(out + 0.04, hit + 0.45, Scabbard(plan))
        speed = 1.9 / (out - grab)
        plan.drawn.cut(grab)
        plan.drawn.to(out, 1.0, speed).to(out + 0.02, 1.0)
        turned = np.stack([cross(-ray[1], ray[0]), -ray[1], ray[0]], axis=1)
        slide = plan.weapon.slide(1.0)
        guard, along = mouth + turned @ slide[:3, 3], (turned @ slide[:3, :3])[:, 2]

        def centre(t):
            return plan.torso(t)["shoulder.R"]

        middle = centre(out)[0]
        middle = middle - ((middle - mouth) @ normal) * normal
        heading, far = polar(plane, middle, guard)
        leave = polar(plane, np.zeros(3), along)[0]
        a = np.radians(leave - 180 - heading)  # the guard leaves along the blade, away from the scabbard
        hand = Curve(heading).to(out, heading, np.degrees(speed * length * np.sin(a) / far) * 0.5)
        radius = Curve(far).to(out, far, speed * length * np.cos(a) * 0.5)
        _by_way_of(hand, hit, hands[0], 1.4 * (hands[0] - heading) / (hit - out), more[1]).to(hit + 0.14, hands[1])
        _by_way_of(radius, hit, radii[0], 0.0, more[2] * reach).to(hit + 0.14, radii[1])
        aside = (now["shoulders"][0] - centre(hit)[0]) @ plane[1]
        meet = crossing(float(radii[0] * np.sin(np.radians(hands[0])) - aside), length)
        fast = 2.1 * (meet - leave) / (hit - out)
        gone = max(0.06, 2.0 * (end - meet) / fast)
        blade = _by_way_of(Curve(leave).to(out, leave), hit, meet, fast, more[0])
        blade.to(hit + gone, end, 0.05 * fast).to(hit + gone + 0.14, end + 2)
        track = Plane(centre, mouth, *plane, blade, hand, radius)
        plan.blade.hand(out, out + 0.35 * (hit - out), track)
        firm = Curve(0.0).to(grab, 0.0).to(out + 0.5 * (hit - out), 1.0)
        take_hold(plan, act.begin, grab, firm, sides="R")
        plan.hands["L"].to(act.begin, grab, Holding(plan))
        return track

    # The more level the cut, the further the body bows, or the arm would not get from the belt to the front.
    bow = 27 + 0.5 * max(0.0, d["cut_angle_deg"] + 26)
    liked = [min(first, -128.0), 37, -2, -17, -20, -10, -26, 5, bow, 33, -0.03, 0, 0, 49, 90, 0.48, 0.56, min(last, 46.0),
             18, -11, -0.03]  # fmt: skip
    spread = [10, 12, 14, 14, 14, 12, 12, 6, 10, 9, 0.05, 0.015, 0.03, 10, 12, 0.03, 0.04, 8, 16, 10, 0.05]
    times = np.r_[
        np.linspace(grab, out, 5), np.linspace(out, hit, 4)[1:], hit + np.array([0.03, 0.06, 0.10, 0.16, 0.22])
    ]
    chosen = fitted(plan, write, liked, spread, times, "RL", hard=6.0)
    track = write(plan, chosen)
    passing(plan, track, -85.0, chosen[17], "iai")
    plan.ready, plan.out = "low", True
    plan.finger("L", act.begin, "thumb_out")
    plan.cue("sword_slash_apex", hit, mode="iai_draw_slash", cut_angle_deg=d["cut_angle_deg"],
             rising=d["cut_angle_deg"] < 0, to="right")  # fmt: skip
    # The left hand can only join once the sword comes back in front of the body.
    act.done, act.through = hit, plan.cuts[-1][1]
    act.rest = hit + d["zanshin_s"] * (0.6 if d["two_handed"] >= 0.5 else 1.0)


def _by_way_of(curve, t, value, slope, more):
    """Go on to a key, but pass the middle of the way a little further on or a little less far."""
    straight = curve.copy().to(t, value, slope)
    middle = (curve.head[0] + t) / 2
    return curve.to(middle, straight(middle) + more, straight.slope(middle), straight.bend(middle)).to(
        t, value, slope
    )


def chiburi_noto(plan, act):
    """Flick the blade off to the lower right, bring its tip to the mouth of the scabbard, and slide it in."""
    d = act.data
    start, whole = d["start_s"], d["duration_s"]
    raised, flicked, leave, fore, at, home = (start + k * whole for k in (0.12, 0.26, 0.34, 0.48, 0.62, 0.95))
    plan.breathe(start, flicked, 0.5)
    yaw, reach = float(plan.yaw(start)), plan.reach
    plane = plane_axes(yaw, 48.0, 1.0)

    def flick(plan, x):
        hands, radii, turns, blade = x[:2], x[2:4] * reach, x[4:6], x[6:8]
        plan.cut(start, *BODY)
        plan.pose(raised, hips=0.94, shift=0.0, pelvis=(3, 0, 0.45 * turns[0]), chest=(3, 0, turns[0]), head=(2, 0))
        plan.pose(
            flicked, hips=0.91, shift=0.0, pelvis=(5, 0, 0.45 * turns[1]), chest=(8, 0, turns[1]), head=(8, -6)
        )

        def centre(t):
            return plan.torso(t)["shoulder.R"]

        ways = (Curve(v[0]).to(raised, v[0]).to(flicked, v[1]) for v in (blade, hands, radii))
        plan.blade.hand(start, raised, Plane(centre, centre(flicked)[0], *plane, *ways), around=Behind(plan))
        plan.hands["L"].to(start, raised + 0.05, Holding(plan))
        loosen = Curve(0.3).to(raised, 1.0).to(leave, 1.0).to(at, 0.0)
        plan.hands["R"].to(start, start + 0.02, Gripping(plan, "R", loosen))

    def sheathe(plan, x):
        belt, twist, turns, hips, bow, by, look = x[:3], x[3:5], x[5:7], x[7], x[8], x[9:12], x[12:14]
        plan.cut(flicked, *BODY)
        plan.pose(
            fore, hips=0.91, shift=0.0, pelvis=(5, 0, 0.45 * turns[0]), chest=(bow, 0, turns[0]), head=(12, 8)
        )
        plan.pose(at, hips=0.91, shift=0.0, pelvis=(5, 0, hips), chest=(bow, 0, turns[1]), head=(14, 14))
        plan.pose(home, hips=0.97, shift=0.0, pelvis=(2, 0, 2), chest=(4, 0, 8), head=(8, 8))
        way = _look(-twist[0], twist[1])
        hole = BELT + [belt[1], 0, belt[2]] + max(belt[0], -0.06) * np.array(way)
        plan.scabbard.hand(leave, at, Scabbard(plan, tuple(hole), way, (0.35, 0.0, 1.0)))
        plan.scabbard.hand(at + 0.25 * (home - at), home, Scabbard(plan))
        edge = (0.5, 0.0, 1.0)
        plan.blade.hand(leave, fore, Carried(plan, tuple(by), _look(*look), edge, 0.5, 0.3), around=Behind(plan))
        plan.blade.hand(fore - 0.3 * (fore - leave), at, Sheathed(plan))
        plan.drawn.cut(at)
        plan.drawn.to(home, 0.0)

    flick_liked = [4, 62, 0.50, 0.55, 16, -8, -44, 42]
    flick_times = np.r_[np.linspace(start, raised, 4)[1:], np.linspace(raised, flicked, 4)[1:]]
    flick(plan, fitted(plan, flick, flick_liked, [14, 12, 0.05, 0.04, 12, 12, 14, 12], flick_times, "RL"))
    liked = [0.03, 0, 0, 50, 36, 32, 15, 8, 18, -0.23, 0.42, -0.18, 90, 22]
    spread = [0.03, 0.015, 0.015, 12, 10, 12, 14, 12, 7, 0.08, 0.06, 0.08, 20, 14]
    times = np.r_[np.linspace(leave, at, 7), np.linspace(at, home, 6)[1:]]
    sheathe(plan, fitted(plan, sheathe, liked, spread, times, "RL", hard=6.0))
    plan.finger("L", start, "thumb_out")
    plan.cue("blade_flick", flicked)
    plan.cue("blade_sheathed", home)
    plan.out = False
    act.done = act.rest = home


def _look(left, up):
    """A direction as the fighter sees it, from degrees to the left and up."""
    a, b = np.radians([left, up])
    return float(np.sin(a) * np.cos(b)), float(np.cos(a) * np.cos(b)), float(np.sin(b))


def blade_clash(plan, act):
    """Cut down from the right at a point that another blade reaches in the same frame. Press, then give way."""
    d = act.data
    hit, top, part = d["clash_s"], d["clash_s"] - 0.17, d["clash_s"] + 0.10
    plan.breathe(act.begin, top, 0.1)
    yaw, reach, size, length = float(plan.yaw(act.begin)), plan.reach, plan.size, plan.weapon.length_m
    root, point = plan.root(act.begin), np.array(d["clash_point_m"])
    gap = float((point[:2] - root) @ ahead(yaw))

    def write(plan, x):
        hands, radii, turns, bows, steep, back, step = x[:2], x[2:4] * reach, x[4:6], x[6:8], x[8], x[9], x[10]
        plan.cut(act.begin, "root", "yaw", *BODY)
        there = root + step * size * ahead(yaw)
        plan.root.to(hit, there)
        plan.pose(top, hips=0.94, shift=0.0, pelvis=(0, 0, 0.45 * turns[0]), chest=(bows[0], 0, turns[0]), head=0.0)
        plan.pose(
            hit, hips=0.88, shift=(0, 0.04), pelvis=(8, 0, 0.45 * turns[1]), chest=(bows[1], 0, turns[1]), head=0.0
        )
        plan.pose(
            part,
            hips=0.87,
            shift=(0, 0.05),
            pelvis=(9, 0, 0.45 * turns[1]),
            chest=(bows[1] + 2, 0, turns[1]),
            head=0.0,
        )
        place = {s: plan.place("sword", s, hit, at=there, heading=yaw) for s in SIDES}
        plan.step("L", act.begin + 0.02, top, *place["L"])
        plan.step("R", top - 0.02, hit - 0.01, *place["R"])
        plane = plane_axes(yaw, steep, -1.0)
        normal = cross(*plane)

        def centre(t):
            return plan.torso(t)["shoulders"]

        middle = centre(hit)[0]
        middle = middle - ((middle - point) @ normal) * normal
        grip = middle + radii[1] * spoke(plane, hands[1])
        heading, far = polar(plane, grip, point)
        # Edge meets edge. The other fighter does the same from the other side, so each blade stays half the thickness
        # of two blades behind the point, and the curve of the blade counts.
        mine, edge = spoke(plane, heading), spoke(plane, heading + 90)
        between = unit(cross(mine, mine * [-1, -1, 1]))
        behind = min(0.005 / max(abs(edge @ between), 0.1), 0.015)
        bow = plan.weapon.curve(np.clip(far / length, 0, 1))[1]
        heading -= float(np.degrees(np.arctan2(behind - bow, max(far, 0.05))))
        whole = hit - top
        blade = Curve(back).to(top, back).to(hit, heading, 1.9 * (heading - back) / whole)
        hand = Curve(hands[0]).to(top, hands[0]).to(hit, hands[1], 1.5 * (hands[1] - hands[0]) / whole)
        radius = Curve(radii[0]).to(top, radii[0]).to(hit, radii[1])
        track = Plane(centre, point, *plane, blade, hand, radius)
        plan.blade.hand(act.begin, top - 0.02, track)
        take_hold(plan, act.begin, top - 0.02)
        stuck = track(np.array([hit]))
        plan.blade.hand(hit, hit, Fixed(stuck[0][0], stuck[1][0]))
        plan.worries = [2.0 * max(0.0, abs(far / length - 0.5) - 0.14) / 0.1, (heading + 36) / 14]
        return track, far

    liked = [-62, 2, 0.38, 0.47, -34, 4, -3, 14, 46, -122, np.clip((gap - 0.86 * size) / size, -0.3, 0.5)]
    spread = [14, 12, 0.05, 0.05, 12, 12, 7, 7, 7, 12, 0.12]
    times = np.r_[np.linspace(top, hit, 6), part]
    track, far = write(plan, fitted(plan, write, liked, spread, times, "RL"))
    if not 0.25 * length < far < 0.85 * length:
        raise ValueError(
            f"{np.hypot(*(point[:2] - root)):.2f} m away from the clash a blade cannot meet the other one there. "
            f"About {0.9 * size:.2f} m is right"
        )
    stuck = plan.blade.later[-1]
    lead(plan, act.begin, top - 0.02, track)
    plan.blade.hand(*stuck[:3])
    plan.cuts.append((top + 0.5 * (hit - top), hit, "clash"))
    # Steel stops steel: both press against each other, and then both are thrown back.
    back, there = part + 0.26, plan.root(part)
    plan.root.halt()
    plan.root.to(part, there).to(back, there - d["recoil_m"] * ahead(yaw))
    plan.pose(part + 0.18, hips=0.90, shift=0.0, pelvis=(-3, 0, 0), chest=(-8, 0, -6), head=0.0)
    # Nobody waits leaning back: the belly would come too near to the hilt that is held in front of it.
    hips, pelvis, chest = READY["sword"]
    plan.pose(back + 0.10, hips=hips, shift=0.0, pelvis=pelvis, chest=chest, head=0.0)
    place = {s: plan.place("sword", s, back, heading=yaw) for s in SIDES}
    plan.step("L", part - 0.01, part + 0.13, *place["L"])
    plan.step("R", part + 0.10, back + 0.02, *place["R"])
    plan.blade.hand(part, part + 0.05, taken_along(plan, part))
    plan.blade.hand(part + 0.06, back + 0.08, carry(plan), around=Behind(plan))
    plan.ready = "sword"
    if act.leads:
        plan.cue("blade_clash_sparks", hit, origin_m=list(d["clash_point_m"]), peer=act.peer)
    act.done, act.rest = part, back + 0.10
