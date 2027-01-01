"""Spear work: sweeps with the whole body, a throw that anchors, and a field between planted anchors."""

from dataclasses import dataclass

import numpy as np

from ..fit import fitted
from ..geometry import Z, cross, frame, mv, norm, turn, unit
from ..plan import Aimed, Behind, Fixed, Gripping, Hand, Hold, Pass, Plan, Plane, Relay, Resting, Still, Touching
from ..skeleton import SIDES
from ..solve import GRAVITY
from ..timeline import Curve
from ..weapons import FLYING, HELD, PLANTED, RECALLED
from .ground import BODY, CLOSE_S, READY, ahead, carry, heading_of, heading_to, lead, leap, take_hold, taken_along

WIDE = 0.92  # hands that are further apart than this share of an arm cannot swing around the body
STUCK_M = 0.06  # how deep the tip of a spear goes into the ground


def polearm_sweep(plan, act):
    """Coil, turn, and let the spear come around last. From 270 degrees on the body turns all the way with it."""
    d = act.data
    hit, whole = d["impact_s"], d["duration_s"]
    first, last = hit - 0.65 * whole, hit + 0.35 * whole
    plan.breathe(act.begin, first, 0.1)
    spin = abs(d["spin_yaw_deg"])
    way = 1.0 if d["spin_yaw_deg"] >= 0 else -1.0  # +1 turns to the left
    rounds = max(1, round(spin / 360)) if spin >= 270 else 0
    yaw, origin = float(plan.yaw(act.begin)), plan.root(act.begin)
    size, reach, length = plan.size, plan.reach, plan.weapon.length_m
    span = plan.weapon.grip_span_range_m[0 if d["grip_mode"] == "extended" else 1]
    span = max(plan.weapon.grip_span_range_m[0], min(span, WIDE * sum(plan.rig.arm)))
    side = mv(turn("z", yaw), np.array([way, 0.0, 0.0]))
    # Behind the body a tilted circle comes down as far as it went up in front. It may not reach the ground.
    low = 1.02 * size - 0.34 * reach - 0.04  # from the ground to the middle of the circle, and a little less
    most = float(np.degrees(np.arcsin(min(0.95, max(0.0, low) / (length + 0.48 * reach))))) if rounds else 90.0
    if abs(d["cut_tilt_deg"]) > most + 0.5:
        plan.remarks.append(
            f"polearm_sweep at {hit:.2f} s is tilted by {most:.0f} instead of {abs(d['cut_tilt_deg']):.0f} degrees, "
            "or the spear would go through the ground behind the body"
        )
    tilt = np.radians(np.clip(d["cut_tilt_deg"], -most, most))
    plane = np.array([*ahead(yaw), 0.0]), np.cos(tilt) * side - np.sin(tilt) * Z
    finish = spin if rounds else 0.0
    end = yaw + way * finish
    step = d["step_m"] * ahead(yaw)
    pivot = plan.place("spear", "L", act.begin, at=origin + step, heading=yaw)
    goal = origin + step
    if rounds:  # the hips go over the foot they turn on, and back behind it
        goal = pivot[0][:2] - mv(turn("z", end), plan.local(0.10, 0.40))[:2]
    # While both feet are down the hips are halfway between them, or one leg of a long step is too short.
    far, behind = d["step_m"], plan.feet["R"](np.array([act.begin]))[0][0][:2]
    halfway = float((0.5 * (behind + pivot[0][:2]) - origin) @ ahead(yaw)) - 0.02 * size
    between = float(np.clip(halfway, 0.7 * far, far)) if far > 0 else 0.7 * far

    def write(plan, x):
        hands, radii, turns, lift, leads = x[:3], x[3:6] * reach, x[6:9], x[9] * reach, x[10:13]
        plan.cut(act.begin, "root", "yaw", "span", *BODY)
        plan.span.to(first, span)
        plan.root.to(first + 0.02, origin + between * ahead(yaw))
        if rounds:
            over = pivot[0][:2] - 0.10 * size * ahead(yaw)
            plan.root.to(first + 0.42 * whole, over)
            plan.yaw.to(first, yaw - way * 10)
            there = 360.0 * rounds - leads[1]
            plan.yaw.to(hit, yaw + way * there, way * 0.9 * there / (hit - first)).to(last, end)
        else:
            plan.yaw.to(first, yaw)
        plan.root.to(hit + 0.04, goal)
        for t, hips, bow, turned in zip(
            (first, hit, last), (0.84, 0.80, 0.84), (10, 14, 12), way * turns, strict=True
        ):
            plan.pose(
                t, hips=hips, shift=0.0, pelvis=(0.5 * bow, 0, 0.45 * turned), chest=(bow, 0, turned), head=0.0
            )
        _feet(plan, act, first, hit, last, yaw, end, goal, pivot, bool(rounds))

        def centre(t):
            return plan.torso(t)["shoulders"] + lift * Z

        middle = centre(hit)[0]
        # Both the spear and the front hand go around with the body, each with a lead of its own.
        whole_turns, swing = 360.0 * rounds, hit - first

        def with_body(lead):
            return lambda t: way * (plan.yaw(t) - yaw) - whole_turns + lead(t)

        lead = Curve(leads[0]).to(first, leads[0])
        lead.to(hit, leads[1], (1.3 if rounds else 2.1) * (leads[1] - leads[0]) / swing).to(last, leads[2])
        hand = Curve(hands[0]).to(first, hands[0]).to(hit, hands[1], 1.2 * (hands[1] - hands[0]) / swing)
        hand.to(last, hands[2])
        radius = Curve(radii[0]).to(first, radii[0]).to(hit, radii[1]).to(last, radii[2])
        track = Plane(centre, middle, *plane, with_body(lead), with_body(hand), radius)
        plan.blade.hand(act.begin, first, track)
        return track

    if rounds:
        left = way > 0
        liked = ([-5, 20, 20, 0.36, 0.52, 0.43, 15, -10, 20, -0.34, -70, 30, 95] if left else
                 [5, 10, 28, 0.38, 0.47, 0.36, 5, 5, 5, -0.34, -62, 20, 98])  # fmt: skip
    else:
        half = float(np.clip(spin / 2, 50, 118))
        liked = [-20, -8, 32, 0.43, 0.48, 0.38, -20, 0, 26, -0.40, -half, 0, min(half, 98.0)]
    spread = [14, 12, 14, 0.05, 0.05, 0.06, 14, 14, 14, 0.05, 14, 14 if rounds else 1e-6, 14]
    times = np.linspace(first, last, int(np.ceil(whole / CLOSE_S)) + 1)
    track = write(plan, fitted(plan, write, liked, spread, times, "RL"))
    lead(plan, act.begin, first, track)
    dense = np.linspace(first, last, 2000)
    on = np.abs(track.blade(dense)) <= 70
    plan.cuts.append((float(dense[on][0]), float(dense[on][-1]), "sweep"))
    take_hold(plan, act.begin, first)
    plan.cue("polearm_ring_sweep", hit, origin_m=middle_of(plan, hit), radius_m=round(length + 0.45 * reach, 4),
             normal=cross(*plane).tolist(), spin_yaw_deg=d["spin_yaw_deg"])  # fmt: skip
    act.done, act.rest = last, last + 0.10


def middle_of(plan, t):
    return [*plan.root(t).tolist(), float(plan.torso(t)["shoulders"][0, 2]) - 0.26 * plan.reach]


def _feet(plan, act, first, hit, last, yaw, end, goal, pivot, around):
    """Step onto the front foot. Either turn on it and bring the other one around, or just draw the other one after it."""
    near = plan.feet["L"](np.array([act.begin]))[0][0]
    if np.linalg.norm(near[:2] - pivot[0][:2]) > 0.02 * plan.size or near[2] > plan.ball_height + 1e-6:
        plan.step("L", act.begin, first + 0.02, *pivot)
    else:
        plan.step("L", act.begin, act.begin + 0.06, *pivot, lift=0.02 * plan.size)
    last_place = plan.place("spear", "R", last, at=goal, heading=end)
    if around:
        plan.pivot("L", first + 0.03, last)
        plan.ride("R", first + 0.06, first + 0.20, -0.13, -0.14, 0.07, -20.0, 30.0)
        plan.step("R", hit - 0.13, hit - 0.015, *last_place, lift=0.05 * plan.size)
    else:
        plan.step("R", first + 0.04, hit - 0.01, *last_place)
    plan.ready = "spear"


@dataclass
class Brace:
    """How a fighter stands behind a spear that has just gone into the ground."""

    high: float  # the front hand above the ground
    far: float  # and in front of the hips
    aside: float  # and to the left of them
    hips: float
    bow: float
    turned: float

    def pose(self, **more):
        """Keys for the body in this pose. `more` gives other values."""
        return dict(
            hips=self.hips, shift=(0, 0.02), pelvis=(0.5 * self.bow, 0, 0.45 * self.turned),
            chest=(self.bow, 0, self.turned), head=(4, 0),
        ) | more  # fmt: skip

    def planted(self, plan, target, heading):
        """Where to stand to drive the tip into a point on the ground, the tip there, and the spear as it stands then."""
        length, size = plan.weapon.length_m, plan.size
        tip = np.array([target[0], target[1], -STUCK_M])
        flat = np.sqrt(max(length**2 - (self.high * size + STUCK_M) ** 2, (0.2 * length) ** 2))
        hand = np.array([*(tip[:2] - flat * ahead(heading)), -STUCK_M + np.sqrt(length**2 - flat**2)])
        root = hand[:2] - size * (self.far * ahead(heading) + self.aside * ahead(heading + 90))
        return root, tip, Fixed(hand, frame(unit(tip - hand), -Z))


def brace(plan):
    """The stance behind a planted spear that is easiest for both arms. It is the same for every strike.

    Both thumbs point up the shaft, as on a pole. With the thumbs down no wrist could follow a spear this steep.
    """
    if plan.braced is None:
        still = Plan(plan.rig, plan.clock, (0.0, 0.0), 0.0, plan.weapon, "strike")
        still.hands = {s: Hand([(-1.0, -1.0, Gripping(still, s, upright=True))]) for s in SIDES}

        def write(sketch, x):
            stance = Brace(*x)
            root, _, stuck = stance.planted(sketch, (0.0, 0.0), 0.0)
            sketch.root = Curve(root)
            for name, value in stance.pose().items():
                setattr(sketch, name, Curve(value))
            for s in SIDES:
                ball, heading, heel = sketch.place("strike", s, 0.0)
                sketch.feet[s] = Relay(Still(ball, heading, heel))
            sketch.blade, sketch.into = Relay(stuck), stuck
            pull_out(sketch, 1.0, 1.4, stuck)

        liked, spread = [0.94, 0.46, 0.06, 0.64, 16, -30], [0.05, 0.07, 0.06, 0.05, 10, 12]
        plan.braced = Brace(*map(float, fitted(still, write, liked, spread, np.array([0.5, 1.5]), "RL")))
    return plan.braced


def aimed(plan, t, target, place):
    """Point the spear at something, held near `place` where both wrists can do it in the pose of this moment."""

    def write(sketch, x):
        sketch.blade.hand(t - 1e-3, t - 1e-3, Aimed(sketch, tuple(x), target))

    return Aimed(plan, tuple(fitted(plan, write, place, [0.07, 0.07, 0.07], np.array([t]), "RL")), target)


def pull_out(plan, begin, end, stuck):
    """Take the tip out of the ground the way it went in."""
    along = stuck.turn[:, 2]
    plan.blade.hand(begin, end, Fixed(stuck.place - (STUCK_M + 0.05) * along, stuck.turn))


@dataclass
class Thrown:
    """Flies along a parabola from where it left the hand, and looks where it goes.

    It leaves the hand with its nose going down and has stopped turning when it arrives. Otherwise the tip would be
    torn sideways through the ground.
    """

    start: np.ndarray
    velocity: np.ndarray
    begin: float
    seconds: float

    def __call__(self, t):
        h = np.clip(t - self.begin, 0, self.seconds)[:, None]
        fall = -GRAVITY * Z
        ahead = 2 * h - h**2 / self.seconds
        return self.start + self.velocity * h + 0.5 * fall * h**2, frame(self.velocity + fall * ahead, -Z)


@dataclass
class Along:
    """Pushed along itself: over the shoulder and to the front."""

    start: np.ndarray
    turned: np.ndarray
    way: Curve

    def __call__(self, t):
        place = self.start + self.way(t)[:, None] * self.turned[:, 2]
        return place, np.broadcast_to(self.turned, (len(t), 3, 3)).copy()


def ballistic(hand, behind, tip, length, seconds):
    """Release so that the spear, which looks along its path all the time, arrives with its tip at a point.

    None if there is no such way: a spear that is slow drops, and does not arrive point first.
    """
    fall = -GRAVITY * Z
    along = end = unit(tip - hand)
    for _ in range(400):
        start = hand + behind * along
        velocity = (tip - length * end - start) / seconds - 0.5 * fall * seconds
        # Each direction decides where the other one has to be. Halfway steps settle, full ones may swing for ever.
        along, end = unit(along + unit(velocity)), unit(end + unit(velocity + fall * seconds))
    if norm(along - unit(velocity)) > 1e-6 or norm(end - unit(velocity + fall * seconds)) > 1e-6:
        return None
    return start, velocity


def _flight(hand, behind, tip, length, go, land):
    """The same, or an error that says when the spear could arrive."""
    if found := ballistic(hand, behind, tip, length, land - go):
        return found
    later = (land + k * 0.05 for k in range(1, 21) if ballistic(hand, behind, tip, length, land - go + k * 0.05))
    could = next(later, None)
    raise ValueError(
        f"a spear of {length + behind:.2f} m has no way to fly to a target that is {norm(tip - hand):.2f} m from the "
        f"hand in {land - go:.2f} s. "
        + (f"It could land at {could:.2f} s" if could else "Choose a target that is further away")
    )


def throw_weapon_anchor(plan, act):
    """Run the spear past the ear, let go, and leave it standing where it strikes."""
    d = act.data
    go, land, back = d["throw_s"], d["land_s"], d["throw_s"] - 0.15
    target = np.array(d["target_xyz_m"])
    tip = np.array([*target[:2], -STUCK_M if target[2] <= 0.1 else target[2]])
    spot, yaw = plan.root(act.begin), float(plan.yaw(act.begin))
    way = tip[:2] - spot
    if np.hypot(*way) > 0.3:
        yaw = heading_to(yaw, heading_of(way))
    plan.breathe(act.begin, back, 0.2)
    plan.cut(act.begin, "root", "yaw", "span", *BODY)
    plan.root.to(go, spot + 0.12 * plan.size * ahead(yaw))
    plan.yaw.to(back, yaw)
    place = {s: plan.place("throw", s, go, heading=yaw) for s in SIDES}
    plan.step("R", act.begin, act.begin + 0.12, *place["R"])
    plan.step("L", act.begin + 0.10, go - 0.03, *place["L"])
    plan.ready = "throw"
    span = plan.weapon.grip_span_m
    plan.span.to(back, span)
    plan.hands["L"].to(act.begin, back, Resting(plan, "L", (0.06, 0.46, 0.04), 0.4, 0.2))

    def wind_up(plan, x):
        plan.cut(act.begin, *BODY)
        plan.pose(back, hips=0.90, shift=(0, -0.05), pelvis=(-4, 0, 0.45 * x[0]), chest=(x[1], 0, x[0]), head=0.0)
        plan.pose(
            go, hips=0.92, shift=(0, 0.05), pelvis=(8, 0, 6), chest=Pass((x[3], 0, x[2]), (60, 0, 160)), head=0.0
        )
        plan.pose(go + 0.16, hips=0.90, shift=(0, 0.06), pelvis=(12, 0, 10), chest=(30, 0, 30), head=(-4, 0))

    def draw_back(plan, x):
        wind_up(plan, x)
        run = x[4] * plan.reach
        speed = min(float(np.linalg.norm(velocity)), 2.2 * run / (go - back))
        drawn = Along(start, held, Curve(-run).to(back, -run).to(go, 0.0, speed))
        plan.blade.hand(back - 1e-3, back - 1e-3, drawn)
        return drawn

    # The right hand alone throws, from where it holds the balance of the shaft. Where it lets go decides the flight.
    liked = [-52, -12, 18, 18, 0.62]
    wind_up(plan, liked)
    hand = plan.torso(go)["shoulder.R"][0] + plan.world(go, -0.02, 0.36, 0.26, arm=True)
    start, velocity = _flight(hand, span, tip, plan.weapon.length_m, go, land)
    held = frame(unit(velocity), -Z)
    drawn = draw_back(plan, fitted(plan, draw_back, liked, [14, 12, 12, 10, 0.1], np.linspace(back, go, 6), "R"))
    lead(plan, act.begin, back, drawn)
    plan.blade.hand(go, go, Thrown(start, velocity, go, land - go))
    plan.finger("L", act.begin, "open")
    plan.hands["L"].to(go - 0.06, go + 0.14, Resting(plan, "L", (0.20, -0.22, -0.26)))
    # The fingers open first, the wrist is free from then on and follows the spear for a moment.
    plan.hands["R"].to(go - 0.05, go, Touching(plan, "R"))
    plan.hands["R"].to(go, go + 0.08, Resting(plan, "R", (0.02, 0.46, -0.06), 0.5, 0.3))
    plan.finger("R", go - 0.02, "open", 0.05)
    plan.state(go, FLYING)
    plan.state(land, PLANTED)
    plan.planted.append(Hold("Weapon", land, "pin", tip, d["recall_s"]))
    plan.cue("weapon_anchor_pinned", land, anchor_id=d["anchor_id"], anchor_xyz_m=tip.tolist())
    plan.away = True
    act.done, act.rest = go, go + 0.20


def recall_weapon(plan, act):
    """Be where the spear stands and pull it out, or let it come back to the hand."""
    d = act.data
    now, grip = act.begin, d["recall_s"]
    place, turned = plan.blade(np.array([now]))
    place, along = place[0], turned[0, :, 2]
    plan.away = False
    if not d["warp_to_weapon"]:
        plan.planted[-1].end = now
        plan.state(now, RECALLED)
        plan.blade.hand(now, grip, carry(plan))
        take_hold(plan, grip - 0.10, grip)
        plan.cut(now, *BODY)
        hips, pelvis, chest = READY["spear"]
        plan.pose(grip, hips=hips, shift=0.0, pelvis=pelvis, chest=chest, head=0.0)
        plan.stand("spear", now, grip)
        plan.state(grip, HELD)
        act.done = act.rest = grip
        return
    origin, yaw = plan.root(now), float(plan.yaw(now))
    leave, there, out, free = grip - 0.08, grip, grip + 0.07, grip + 0.19
    stuck = Fixed(place, turned[0])
    flat = along[:2] / max(np.hypot(*along[:2]), 1e-9)
    face = heading_to(yaw, heading_of(flat) if np.hypot(*along[:2]) > 0.05 else yaw)
    plan.breathe(now, leave, 0.1)

    def write(plan, x):
        plan.cut(now, "root", "yaw", *BODY)
        look = face + x[2]
        goal = place[:2] - plan.size * (x[0] * ahead(look) + x[1] * ahead(look + 90))
        plan.root.to(leave, origin).to(there, goal)
        plan.yaw.to(leave, yaw).to(there, look)
        plan.pose(leave, hips=0.80, shift=0.0, pelvis=(10, 0, 0), chest=(18, 0, 0), head=0.0)
        bow, turned = np.array([0.4, 1.0]) * x[4], np.array([0.45, 1.0]) * x[5]
        for t in (there, out):
            plan.pose(
                t, hips=x[3], shift=0.0, pelvis=(bow[0], 0, turned[0]), chest=(bow[1], 0, turned[1]), head=(4, 0)
            )
        leap(plan, leave, there, "strike")
        take_hold(plan, leave, there, upright=True)
        pull_out(plan, out, free, stuck)

    high = float(np.clip(0.55 + 0.45 * (place[2] / plan.size - 0.35) / 0.6, 0.52, 0.95))
    liked, spread = [0.36, 0.0, 0.0, high, 24, -24], [0.08, 0.08, 20, 0.08, 14, 16]
    write(plan, fitted(plan, write, liked, spread, np.array([there, out, free]), "RL"))
    goal = plan.root(there)
    plan.state(there, HELD)
    plan.planted[-1].end = out
    plan.warp(
        leave, there, origin_m=[*origin, plan.rig.stand], target_m=[*goal, plan.rig.stand], to_weapon=d["anchor_id"]
    )
    act.done = act.rest = free


def deploy_polygon_field(plan, act):
    """Appear at one corner after the other, plant an anchor at each, and set the field off from the last one."""
    d = act.data
    start, boom, count = d["start_s"], d["detonate_s"], d["vertices"]
    centre, radius = np.array(d["center_xy_m"]), d["radius_m"]
    beat = (boom - start - 0.20) / count
    still = 1.1 / plan.clock.fps  # every anchor stands for a frame at least
    least = max(0.34, 0.24 + still + 0.12)
    if beat < least:
        raise ValueError(f"{count} anchors need at least {least * count + 0.2:.2f} s from start_s to detonate_s")
    stance = brace(plan)
    corners = [centre + radius * ahead(d["rotation_deg"] + 360.0 * i / count) for i in range(count)]
    names = [f"corner_{i + 1}" for i in range(count)]
    plan.breathe(act.begin, start, 0.1)
    plan.cut(act.begin, "root", "yaw", "span", *BODY)
    for i, corner in enumerate(corners):
        leave = start + i * beat
        there, strike = leave + 0.07, leave + max(0.24, min(0.34, 0.62 * beat, beat - 0.13 - still))
        origin, yaw = plan.root(leave - 0.08), float(plan.yaw(leave - 0.08))
        aim = heading_to(yaw, heading_of(centre - corner))
        goal, tip, stuck = stance.planted(plan, corner, aim)
        plan.cut(leave - 0.08, *BODY)
        plan.root.to(leave, origin).to(there, goal)
        plan.yaw.to(leave, yaw).to(there, aim)
        if i:  # the body comes up together with the spear
            plan.pose(leave, **stance.pose(hips=stance.hips + 0.02))
        else:
            plan.pose(leave, hips=0.80, shift=0.0, pelvis=(8, 0, -12), chest=(14, 0, -18), head=0.0)
        leap(plan, leave, there, "strike")
        take_hold(plan, leave - 0.08 if i else act.begin, leave if i else leave - 0.01, upright=True)
        plan.warp(leave, there, origin_m=[*origin, plan.rig.stand], target_m=[*goal, plan.rig.stand])
        # The body takes the spear along, raises it there and drives it down.
        if not i:
            high = plan.torso(leave)["shoulders"][0]
            down = float(
                np.clip((high[2] - 0.15 * plan.size) / plan.weapon.length_m, 0.3, 0.92)
            )  # short of the floor
            front = high + 30 * np.array([*(np.sqrt(1 - down**2) * ahead(yaw)), -down])
            lead(plan, act.begin, leave - 0.01, aimed(plan, leave - 0.01, front, (0.05, 0.42, 0.06)))
        plan.blade.hand(leave - 0.01, leave, taken_along(plan, leave - 0.01))

        plan.into = stuck

        def drive(plan, x, leave=leave, there=there, strike=strike, tip=tip, stuck=stuck):
            plan.cut(leave, *BODY)
            plan.pose(there, hips=0.90, shift=0.0, pelvis=(0, 0, 0.5 * x[4]), chest=(x[3], 0, x[4]), head=(8, 0))
            plan.pose(strike, **stance.pose(hips=Pass(stance.hips + 0.03, -0.6)))
            plan.pose(strike + 0.08, **stance.pose())
            plan.blade.hand(there - 0.03, strike - 0.09, Aimed(plan, tuple(x[:3]), tip), around=Behind(plan))
            plan.blade.hand(strike - 0.10, strike, stuck)

        times = np.linspace(there, strike, int(np.ceil((strike - there) / CLOSE_S)) + 1)
        drive(plan, fitted(plan, drive, [0.05, 0.42, 0.06, -6, -30], [0.08, 0.08, 0.08, 12, 14], times, "RL"))
        end = boom + 0.12 if i == count - 1 else max(strike + still, leave + beat - 0.13)
        pull_out(plan, end, end + 0.12, stuck)
        plan.planted.append(Hold("Weapon", strike, "pin", tip, end))
        plan.cue("anchor_planted", strike, anchor_id=names[i], anchor_xyz_m=[*corner, 0.0])
        if i:
            plan.cue("tether_edge_connected", strike, edge=[names[i - 1], names[i]], from_xyz_m=[*corners[i - 1], 0.0],
                     to_xyz_m=[*corner, 0.0])  # fmt: skip
    plan.cue("tether_edge_connected", strike + 0.05, edge=[names[-1], names[0]], from_xyz_m=[*corners[-1], 0.0],
             to_xyz_m=[*corners[0], 0.0])  # fmt: skip
    plan.fields.append(centre)
    plan.cue("polygon_field_detonation", boom, center_xyz_m=[*centre, 0.0], radius_m=radius,
             vertices_xyz_m=[[*c, 0.0] for c in corners])  # fmt: skip
    plan.into = None
    plan.pose(boom - 0.03, **stance.pose(hips=stance.hips - 0.02, head=(10, 0)))
    plan.pose(boom + 0.10, **stance.pose(hips=stance.hips + 0.02, head=(-6, 0)))
    act.done, act.rest = boom, boom + 0.24
