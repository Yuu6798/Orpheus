"""In the air: a fall that ends on two feet and a fist, and a vault that comes down spear first."""

import numpy as np

from ..fit import fitted
from ..plan import STANCES, Aimed, Behind, Carried, Gripping, Hold, Pass, Pressing, Relay, Resting, Riding
from ..skeleton import SIDES, SIGN
from .ground import BODY, CLOSE_S, READY, heading_of, heading_to, lead, ready, take_hold
from .spear import aimed, brace, pull_out

# For each foot: left, forward and up from the hips (metres), toes outwards and heel up (degrees).
HANGING = {"R": (-0.10, 0.00, 0.10, -8.0, 42.0), "L": (0.11, 0.22, 0.25, 8.0, 26.0)}
TRAILING = {"R": (-0.09, -0.46, 0.30, -4.0, 62.0), "L": (0.10, -0.30, 0.42, 6.0, 62.0)}
WINGS = {"R": (0.33, -0.04, 0.12), "L": (0.31, 0.05, 0.20)}


def fall(curve, start, end, high, power, slope=0.0):
    """Bring a height to zero, faster and faster. Three keys follow the power law to a few hundredths of a percent."""
    whole = end - start
    weight = (high + slope * whole) / whole**power
    for share in (0.35, 0.7, 1.0):
        t = share * whole
        curve.to(
            start + t,
            high + slope * t - weight * t**power,
            slope - weight * power * t ** (power - 1),
            -weight * power * (power - 1) * t ** (power - 2),
        )


def aloft(plan, high):
    """A take may begin in the air."""
    plan.air.start = np.array(float(high))
    for s in SIDES:
        plan.feet[s] = Relay(Riding(plan, s, HANGING[s][:3], *HANGING[s][3:]))
        plan.holds[f"Foot.{s}"].clear()
        if isinstance(plan.hands[s].items[-1][2], Resting):
            plan.hands[s].items = [(-1.0, -1.0, Resting(plan, s, WINGS[s], 1.0, 0.8))]
            plan.fingers[s] = [(-1.0, 0.0, "open")]
    plan.hips.start, plan.head.start = np.array(1.0), np.array([14.0, 0.0])
    plan.pelvis.start, plan.chest.start = np.array([-4.0, 0.0, 0.0]), np.array([-12.0, 0.0, 0.0])


def spring(plan, begin, leave):
    """Bend the knees and push off. Both feet hang a moment later."""
    hips, pelvis, chest = READY[ready(plan)]
    plan.pose(begin + 0.6 * (leave - begin), hips=0.72 * hips, shift=0.0, pelvis=np.add(pelvis, (14, 0, 0)),
              chest=np.add(chest, (22, 0, 0)), head=0.0)  # fmt: skip
    plan.pose(leave + 0.05, hips=1.0, shift=0.0, pelvis=(0, 0, pelvis[2]), chest=(-6, 0, chest[2]), head=(8, 0))
    for s in SIDES:
        plan.ride(s, leave, leave + 0.16, *HANGING[s])


def touch_down(plan, t, stance, begin):
    """Bring both feet to where they will stand, and stop everything that falls."""
    for s in SIDES:
        out, forward, toes, heel = STANCES[stance][s]
        plan.ride(s, begin, t - 0.35 * (t - begin), SIGN[s] * out, forward + 0.1, 0.0, SIGN[s] * toes, heel)
        plan.plant(s, t)
    plan.ready = stance
    plan.air.halt()
    plan.root.halt()


def aerial_slam(plan, act):
    """Hang, fall faster and faster, and land deep on two feet, with a fist or without."""
    d = act.data
    start, hit, end = d["start_s"], d["impact_s"], d["recover_end_s"]
    plan.breathe(act.begin, start, 0.0)
    high, size, stand = d["drop_height_m"], plan.size, plan.rig.stand
    fist = d["landing"] == "three_point_fist_R"
    carried = plan.out and not plan.away  # a sword in its scabbard can be let go of
    free = [s for s in SIDES if not (carried and isinstance(plan.hands[s].items[-1][2], Gripping))]
    if fist and "R" not in free:
        raise ValueError('a hand that holds a weapon cannot land on its fist, use landing "crouch"')
    loose, sunk, rise = start + d["hang_ratio"] * (hit - start), hit + 0.085, hit + 0.45 * (end - hit)
    yaw, spot = float(plan.yaw(act.begin)), plan.root(act.begin)
    if act.first:
        aloft(plan, high)
    else:
        plan.cut(act.begin, "root", "yaw", "air", *BODY)
        plan.root.to(start - 0.04, spot)
        plan.yaw.to(start - 0.04, yaw)
        spring(plan, act.begin, start - 0.04)
        plan.air.to(start - 0.04, 0.0).to(start + 0.04, high)
        plan.warp(start - 0.04, start + 0.04, origin_m=[*spot, stand], target_m=[*spot, high + stand])
    for s in free:
        plan.hands[s].to(act.begin, start + 0.1, Resting(plan, s, WINGS[s], 1.0, 0.8))
        plan.finger(s, act.begin, "open", 0.15)
    plan.air.cut(max(start, act.begin) + (0.0 if act.first else 0.04))
    drift = min(1.0, 0.12 * high)
    slope = -1.25 * drift / (loose - start)
    plan.air.to(loose, high - drift, slope)
    fall(plan.air, loose, hit, high - drift, d["accel_power"], slope)
    speed = -float(plan.air.head[2])

    deep, give = (0.41 if fist else 0.46) * size / stand, d["compression_m"] * size / stand
    hang, tuck = start + 0.4 * (loose - start), hit - 0.3 * (hit - loose)
    plan.pose(hang, hips=1.0, shift=0.0, pelvis=(-5, 0, 0), chest=(-14, 0, 0), head=(16, 0))
    plan.pose(loose, hips=0.99, shift=0.0, pelvis=(4, 0, 0), chest=(-8, 0, 0), head=(20, 0))
    plan.pose(tuck, hips=0.84, shift=0.0, pelvis=(24, 0, 0), chest=(38, 0, 0), head=(10, 0))

    touch_down(plan, hit, "landed" if fist else "deep", loose)

    def land(plan, x):
        bent, left, ahead, down = x[:3], x[3], x[4], deep + x[5]
        plan.cut(tuck, *BODY)
        plan.pose(hit, hips=Pass(down + give, -1.7 * give / (sunk - hit)), shift=(0, -0.02), pelvis=(34, 0, 0),
                  chest=Pass(0.8 * bent, (160, 0, 0)), head=(2, 0))  # fmt: skip
        plan.pose(sunk, hips=down, shift=(0, -0.04), pelvis=(42, 0, 0), chest=bent, head=(-8, 0))
        plan.pose(
            sunk + 0.2, hips=1.03 * down, shift=(0, -0.04), pelvis=(41, 0, 0), chest=0.98 * bent, head=(-6, 0)
        )
        if fist:
            point = np.array([*spot, 0.0]) + plan.world(hit, left, ahead)
            plan.hands["R"].to(hit - 0.16, sunk, Pressing(plan, "R", point, yaw))

    if fist:
        liked, spread = [76, 8, -8, -0.11, 0.48, 0.0], [5, 6, 8, 0.05, 0.06, 0.02]
        land(plan, fitted(plan, land, liked, spread, np.array([sunk, sunk + 0.1, sunk + 0.2]), "R"))
        plan.finger("R", hit - 0.2, "fist", 0.12)
        plan.planted.append(Hold("Hand.R", sunk, "pin", plan.hands["R"].items[-1][2].point, rise))
        plan.hands["L"].to(hit - 0.16, sunk, Resting(plan, "L", (0.33, -0.28, 0.16), 1.0, 0.7))
    else:
        land(plan, np.array([58.0, 0, 0, 0, 0, 0]))
        for s in free:
            plan.hands[s].to(hit - 0.10, sunk + 0.04, Resting(plan, s, (0.26, 0.04, -0.34), 1.0, 0.4))
    plan.cue("aerial_slam_impact", hit, origin_m=[*spot, 0.0], drop_height_m=high, speed_mps=round(speed, 3))
    act.done, act.rest, act.home = hit, rise, end


def vault_hover_dive(plan, act):
    """Jump, spin or aim up there, and come down with the spear in front. The tip strikes exactly at the target."""
    d = act.data
    jump, hover, dive, hit, end = (
        d[k] for k in ("start_s", "hover_start_s", "dive_start_s", "impact_s", "recover_end_s")
    )
    plan.breathe(act.begin, jump, 0.0)
    origin, yaw = plan.root(act.begin), float(plan.yaw(act.begin))
    apex, top = origin + d["apex_offset_xyz_m"][:2], d["apex_offset_xyz_m"][2]
    target = np.array([*d["target_xy_m"], 0.0])
    way = target[:2] - apex
    aim = heading_to(yaw, heading_of(way)) if np.hypot(*way) > 0.2 else yaw
    stance = brace(plan)
    land, buried, stuck = stance.planted(plan, target, aim)

    plan.cut(act.begin, "root", "yaw", "air", "scale", *BODY)
    plan.root.to(jump, origin)
    plan.yaw.to(jump, yaw)
    plan.air.to(jump, 0.0)
    spring(plan, act.begin, jump)
    plan.air.to(hover, top, 0.0, -2 * top / (hover - jump) ** 2)
    plan.root.to(hover, apex)
    plan.air.to(dive, top)
    fall(plan.air, dive, hit, top, 2.4)
    plan.root.to(dive, apex)
    for share in (0.35, 0.7, 1.0):  # the same law as the height, so the way down is straight
        h, done = share * (hit - dive), share**2.4 * (land - apex)
        plan.root.to(dive + h, apex + done, 2.4 * done / h, 2.4 * 1.4 * done / h**2)
    ready_air = dive - 0.16
    if d["hover_mode"] == "helicopter_spin":
        turns = max(1, round((ready_air - jump) * 2.1))
        plan.yaw.to(ready_air, aim + 360.0 * turns)
        aim += 360.0 * turns
        above = Carried(plan, (0.17, 0.06, 0.47), (1.0, 0.1, 0.0), (0, 0, -1), 1.0, 0.2)
        plan.pose(hover, hips=1.0, shift=0.0, pelvis=(2, 0, 0), chest=(-4, 0, 0), head=(6, 0))
        plan.pose(ready_air, hips=1.0, shift=0.0, pelvis=(4, 0, 0), chest=(-2, 0, 0), head=(14, 0))
        lead(plan, act.begin + 0.1, hover, above)
    else:
        plan.yaw.to(hover, aim)
        take_hold(plan, jump, hover, upright=True)
        plan.pose(hover, hips=1.0, shift=0.0, pelvis=(0, 0, -24), chest=(-10, 0, -44), head=(18, 0))
        plan.pose(ready_air, hips=1.0, shift=0.0, pelvis=(-4, 0, -28), chest=(-16, 0, -52), head=(22, 0))
        lead(plan, jump, hover, aimed(plan, hover, buried, (-0.10, 0.36, 0.10)))
    grown = d["construct_scale"]
    if grown > 1:
        plan.scale.to(hover, 1.0).to(hover + 0.7 * (dive - hover), grown).to(dive, grown).to(hit, 1.0)
        plan.limits.append((hover, hit, buried))
    plan.yaw.to(dive, aim)
    point, bent = dive + 0.3 * (hit - dive), dive + 0.45 * (hit - dive)
    take_hold(plan, ready_air, point, upright=True)
    for s in SIDES:
        plan.ride(s, dive, bent, *TRAILING[s])
    touch_down(plan, hit, "strike", bent)

    def drive(plan, x):
        """Point the spear down, fold over it, and from the strike on hold on to it where it stands."""
        plan.cut(dive, *BODY)
        plan.pose(bent, hips=0.98, shift=0.0, pelvis=(38, 0, 0.5 * x[4]), chest=(x[3], 0, x[4]), head=(-10, 0))
        plan.pose(hit, **stance.pose(hips=Pass(stance.hips + 0.08, -1.5)))
        plan.pose(hit + 0.10, **stance.pose())
        thrust = Aimed(plan, tuple(x[:3]), buried)
        plan.blade.hand(ready_air, point, thrust, around=Behind(plan))
        home(plan)
        return thrust

    def home(plan):
        plan.blade.hand(bent, hit - 0.1 * (hit - dive), Aimed.through(plan, hit, stuck.place, buried))
        plan.blade.hand(hit, hit, stuck)

    plan.into = stuck
    times = np.linspace(point, hit, int(np.ceil((hit - point) / CLOSE_S)) + 1)
    chosen = fitted(plan, drive, [-0.06, 0.44, 0.06, 52, -20], [0.08, 0.08, 0.08, 12, 14], times, "RL")
    lead(plan, ready_air, point, drive(plan, chosen))
    home(plan)
    rest = hit + max(0.4 * (end - hit), min(0.12, 0.5 * (end - hit)))
    plan.planted.append(Hold("Weapon", hit, "pin", buried, rest))
    pull_out(plan, rest, rest + 0.12, stuck)
    plan.into = None
    plan.cue("meteor_spear_crater_impact", hit, origin_m=target.tolist(), construct_scale=grown, drop_height_m=top)
    act.done, act.rest, act.home = hit, rest + 0.12, end
