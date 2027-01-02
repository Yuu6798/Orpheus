"""Measure a take from its files. Nothing here knows what the engine had in mind, only what came out.

Every gate gives `pass` true, false, or null when there was nothing to measure, together with the worst value, its
limit and the frame. A pass is technical: it says that nothing is torn, slipped or stuck, not that it looks good.
"""

from typing import Any

import numpy as np

from .body import HEAD, KNUCKLE, NAMES, TRUNK, soles, volumes
from .geometry import between, cross, dot, mv, norm, rotvec, segment_gap, unit
from .skeleton import BODY, LIMB, SIDES, SIGN
from .solve import wrist_angles
from .weapons import HELD, PLANTED, RECALLED

LIMITS: dict[str, Any] = dict(
    bones_mm=0.01,
    pins_mm=0.05,
    skating_mm=12.0,
    floor_mm=5.0,
    hole_mm=20.0,
    palms_mm=5.0,
    scabbard_mm=1.0,
    edge_deg=3.0,
    clearance_mm=0.0,
    still_mm=1e-6,
    turn_deg_s=6500.0,
    reach_mm=60.0,
    through_mm=5.0,
    shock_m=2.0,
    clash_mm=(-6.0, 3.0),
)
# What the joints of a body allow, in degrees. Those of the wrist include what the shoulder adds when an arm turns.
JOINT_LIMITS = dict(
    elbow=(-5.0, 156.0), knee=(-5.0, 162.0), neck=(0.0, 56.0), hip_twist=(-62.0, 72.0),
    palm_up=(-150.0, 150.0), to_palm=(-90.0, 90.0), to_thumb=(-60.0, 50.0),
)  # fmt: skip
FOLLOW_S = 0.40  # so long after a hit the weapon may still be in the body it has hit
CUTS = ("iai_draw_slash", "slash", "polearm_sweep")
SWEET = 0.74
SLOW_M_S = 2.0  # a blade that is slower than this does not cut


class Take:
    """One fighter as it stands in the files."""

    def __init__(self, name, rig, motion, contacts, warps, weapon: Any = None, props: Any = None, cuts=()):
        self.name, self.rig, self.weapon, self.props, self.cuts = name, rig, weapon, props, cuts
        self.points, self.turns = motion["points"], motion["rotations"]
        self.fps = motion["fps"][0] / motion["fps"][1]
        self.contacts = contacts
        n = len(self.points)
        self.count = n
        self.warped = np.zeros(n, bool)
        for first, last in warps:
            self.warped[max(first - 1, 0) : last + 2] = True
        self.body = volumes(rig, self.points, self.turns)
        if props is not None:
            self.place, self.turned = props["weapon_matrices"][:, :3, 3], props["weapon_matrices"][:, :3, :3]
            self.scale = props["construct_scale"]
            self.state = props["attachment_state"]
            self.drawn = props["draw_fraction"]

    def at(self, name):
        return self.points[:, self.rig.index[name]]

    def turned_by(self, name):
        return self.turns[:, self.rig.index[name]]

    def ball(self, side):
        """The point of a foot that stays on the floor when the heel comes up."""
        return self.at(f"Foot.{side}") + mv(self.turned_by(f"Foot.{side}"), self.rig.roll[side])

    def blade(self, share, frames=slice(None)):
        """Points of the weapon in the world, [frames, shares, 3], or [shares, 3] for a single frame."""
        share = np.atleast_1d(np.asarray(share, float))
        scale = np.asarray(self.scale[frames])[..., None]
        local = self.weapon.curve(np.broadcast_to(share, (*scale.shape[:-1], len(share))), scale)
        return self.place[frames][..., None, :] + mv(self.turned[frames][..., None, :, :], local)


def _gate(values, limit, frames=None, *, low=False, unit_name="", none=None, **more):
    """The worst of some values against a limit."""
    values = np.asarray(values, float)
    if not values.size:
        return {"pass": None, "reason": none or "nothing to measure", "limit": limit}
    i = int(np.argmin(values) if low else np.argmax(values))
    worst = float(values.reshape(-1)[i])
    row = int(np.unravel_index(i, values.shape)[0])
    frame = int(frames[row]) if frames is not None else row
    good = worst >= limit if low else worst <= limit
    return {"pass": bool(good), "worst": round(worst, 6), "limit": limit, "frame": frame, "unit": unit_name} | more


def bones(take):
    """Every bone keeps its length, and turns and places tell the same story."""
    rig, parent = take.rig, take.rig.parent
    moved = take.points[:, parent[1:]] + mv(take.turns[:, parent[1:]], rig.rest[1:] - rig.rest[parent[1:]])
    off = norm(moved - take.points[:, 1:]) * 1000
    square = np.abs(np.swapaxes(take.turns, -1, -2) @ take.turns - np.eye(3)).max(axis=(1, 2, 3))
    return _gate(off, LIMITS["bones_mm"], unit_name="mm", not_orthogonal=float(square.max()))


def pins(take):
    """What is said to stay stays, and where it is said to: the ball of a foot, a tip, and the knuckles of a fist."""
    worst, frames, parts = [], [], []
    for c in take.contacts:
        if c["kind"] not in ("pin", "pivot"):
            continue
        rows, aim = np.arange(c["first"], c["last"] + 1), np.array(c["point_m"])
        if c["part"] == "Weapon":
            where = take.blade(1.0, rows)[:, 0]
        elif c["part"].startswith("Hand"):
            where = take.at(c["part"].replace("Hand", "Middle1"))[rows] - [0, 0, KNUCKLE * take.rig.size]
        else:
            where = take.ball(c["part"][-1])[rows]
        off = norm(where - aim) * 1000
        worst.append(off.max())
        frames.append(rows[off.argmax()])
        parts.append(c["part"])
    out = _gate(worst, LIMITS["pins_mm"], frames, unit_name="mm", contacts=len(worst))
    return out | (dict(part=parts[int(np.argmax(worst))]) if worst else {})


def skating(take):
    """A foot that is on the floor without a contact in the list may not wander. What is said to slide is added up."""
    worst, frames, slid = [], [], 0.0
    low = soles(take.rig, take.points, take.turns).min(axis=2)
    for k, s in enumerate(SIDES):
        ball = take.ball(s)[:, :2]
        step = np.r_[0, norm(np.diff(ball, axis=0))] * 1000
        known = take.warped.copy()
        for c in take.contacts:
            if c["part"] == f"Foot.{s}":
                known[c["first"] : c["last"] + 1] = True
                slid += step[c["first"] + 1 : c["last"] + 1].sum() if c["kind"] == "slide" else 0.0
        # On its way a foot only brushes the floor, so a single frame at either end does not count.
        on = (low[:, k] < 0.002) & ~known
        on &= np.r_[False, on[:-1]]
        total = 0.0
        for i in range(take.count):
            total = total + step[i] if on[i] else 0.0
            worst.append(total)
            frames.append(i)
    return _gate(worst, LIMITS["skating_mm"], frames, unit_name="mm", declared_slides_mm=round(float(slid), 1))


def floor(take):
    """Neither the body nor a weapon goes through the ground. A planted tip may."""
    low = np.minimum(take.body[:, :, 2], take.body[:, :, 5]) - take.body[:, :, 6]
    feet = soles(take.rig, take.points, take.turns).min(axis=2)
    rows = [low, feet]
    names = [*(f"{part} {i}" for i, (part, _) in enumerate(NAMES)), "sole right", "sole left"]
    if take.weapon is not None:
        ends = take.blade([1.0, -1.0])[:, :, 2]
        ends[_in_its_hole(take) | np.isin(take.state, (PLANTED, RECALLED))] = np.inf
        rows.append(ends)
        names += ["tip", "end of the handle"]
    every = np.concatenate(rows, axis=1) * 1000
    out = _gate(every, -LIMITS["floor_mm"], low=True, unit_name="mm")
    return out | dict(part=names[int(np.unravel_index(np.argmin(every), every.shape)[1])])


def _in_its_hole(take):
    """Frames in which a tip is in the ground without tearing it up: planted, or going in and out along the shaft."""
    tip, along = take.blade(1.0)[:, 0], take.turned[:, :, 2]
    inside = np.zeros(take.count, bool)
    for c in take.contacts:
        if c["part"] != "Weapon":
            continue
        first, last = c["first"], c["last"]
        inside[first : last + 1] = True
        for start, way in (first, -1), (last, 1):
            far = tip - tip[start]
            aside = norm(far - dot(far, along[start])[:, None] * along[start]) * 1000
            k = start + way
            while 0 <= k < take.count and tip[k, 2] < 0 and aside[k] <= LIMITS["hole_mm"]:
                inside[k] = True
                k += way
    return inside


def joints(take):
    """No joint goes where a body has none."""
    rig, found = take.rig, {}
    for s in SIDES:
        for name, a, b, c in ("elbow", "UpperArm", "Forearm", "Hand"), ("knee", "Thigh", "Shin", "Foot"):
            upper = take.at(f"{b}.{s}") - take.at(f"{a}.{s}")
            lower = take.at(f"{c}.{s}") - take.at(f"{b}.{s}")
            hinge = mv(take.turned_by(f"{a}.{s}"), rig.limbs[f"{a}.{s}"][1])
            bend = np.degrees(np.arctan2(dot(cross(upper, lower), hinge), dot(upper, lower)))
            found.setdefault(name, []).append(bend)
        wrist = wrist_angles(rig, s, take.turned_by(f"Forearm.{s}"), take.turned_by(f"Hand.{s}"))
        for name, column in zip(("palm_up", "to_palm", "to_thumb"), wrist.T, strict=True):
            found.setdefault(name, []).append(column)
        local = np.swapaxes(take.turned_by("Hips"), -1, -2) @ take.turned_by(f"Thigh.{s}")
        found.setdefault("hip_twist", []).append(SIGN[s] * _around(local))
    chest = np.swapaxes(take.turned_by("UpperChest"), -1, -2) @ take.turned_by("Head")
    found["neck"] = [np.degrees(norm(rotvec(chest)))]
    out, good = {}, True
    for name, columns in found.items():
        low, high = JOINT_LIMITS[name]
        values = np.stack(columns, axis=1)[~take.warped]
        over = np.maximum(low - values, values - high)
        i = np.unravel_index(np.argmax(over), over.shape)
        frame = int(np.flatnonzero(~take.warped)[i[0]])
        fine = bool(over[i] <= 1e-6)
        good &= fine
        out[name] = dict(
            low=round(float(values.min()), 2), high=round(float(values.max()), 2), limit=[low, high], frame=frame
        ) | ({} if fine else dict(over_deg=round(float(over[i]), 2), frames_over=int((over > 0).any(axis=1).sum())))
    return {"pass": good, "unit": "deg", "angles": out}


def _around(local):
    """Degrees that a thigh is turned about itself, after it has been bent forward and then to the side."""
    return np.degrees(np.arctan2(-local[:, 0, 1], local[:, 0, 0]))


def smooth(take):
    """Outside of warps nothing flips from one frame to the next."""
    names = [*BODY, *(f"{n}.{s}" for s in SIDES for n in LIMB)]
    rows = [take.rig.index[n] for n in names]
    step = np.degrees(norm(rotvec(np.swapaxes(take.turns[:-1, rows], -1, -2) @ take.turns[1:, rows]))) * take.fps
    step[take.warped[1:] | take.warped[:-1]] = 0
    out = _gate(step, LIMITS["turn_deg_s"], unit_name="deg/s")
    return out | dict(joint=names[int(np.unravel_index(np.argmax(step), step.shape)[1])])


def palms(take):
    """A hand that is said to hold the handle holds it, in the middle of the palm."""
    worst, frames = [], []
    for k, s in enumerate(SIDES):
        on = np.flatnonzero(take.props["holding"][:, k] & (take.state == HELD) & ~take.warped)
        behind = np.broadcast_to(take.weapon.grip(s, take.props["live_grip_span_m"]), take.count)
        rest, palm = take.rig.hands[s]
        middle = take.at(f"Hand.{s}") + mv(take.turned_by(f"Hand.{s}") @ rest, palm)
        point = take.place - behind[:, None] * take.turned[:, :, 2]
        off = norm(middle - point)[on] * 1000
        worst += off.tolist()
        frames += on.tolist()
    return _gate(worst, LIMITS["palms_mm"], frames, unit_name="mm", none="no hand holds a weapon")


def scabbard(take):
    """While a blade is on its way it runs through the mouth, and what is inside lies in the sheath."""
    if "scabbard_matrices" not in take.props:
        return _gate([], LIMITS["scabbard_mm"], none="no scabbard")
    inside = np.flatnonzero((take.drawn < 1 - 1e-6) & ~take.warped)
    if not len(inside):
        return _gate([], LIMITS["scabbard_mm"], none="the blade is never in the scabbard")
    mouth = take.props["scabbard_matrices"]
    shares = np.linspace(0, 1, 201)
    blade = take.blade(shares, inside)
    local = mv(np.swapaxes(mouth[inside, None, :3, :3], -1, -2), blade - mouth[inside, None, :3, 3])
    # The sheath has the curve of the blade. Compare every point that is in it with the curve at the same depth.
    deep, bow = np.clip(local[:, :, 2], 0, take.weapon.length_m), take.weapon.bow
    depth = (bow * np.arcsin(deep / bow) if bow else deep) / take.weapon.length_m
    off = norm((local - take.weapon.curve(depth)) * [1, 1, 0]) * 1000
    off[local[:, :, 2] < 0] = 0
    return _gate(off, LIMITS["scabbard_mm"], inside, unit_name="mm", moving=len(inside))


def edge(take, cuts, asked=0):
    """In a cut the edge looks where the blade goes. Measured on the best part of the blade from frame to frame.

    `asked` is how many cuts the score wants. One that is missing in the notes cannot pass unseen.
    """
    sweet = take.blade(SWEET)[:, 0]
    move = np.zeros_like(sweet)
    move[1:-1] = (sweet[2:] - sweet[:-2]) * take.fps / 2
    forward, back = np.r_[norm(np.diff(sweet, axis=0)), 0], np.r_[0, norm(np.diff(sweet, axis=0))]
    along, looks = take.turned[:, :, 2], -take.turned[:, :, 1]
    flat = move - dot(move, along)[:, None] * along
    running = (norm(flat) > SLOW_M_S) & (forward > 1e-9) & (back > 1e-9) & ~take.warped
    worst, frames, measured = [], [], []
    for first, last, kind in cuts:
        rows = np.arange(first + 1, last)  # the way is measured from the frame before to the frame after
        rows = rows[running[rows]]
        measured.append(dict(kind=kind, first=first, last=last, frames=len(rows)))
        worst += between(unit(flat[rows]), looks[rows]).tolist()
        frames += rows.tolist()
    out = _gate(worst, LIMITS["edge_deg"], frames, unit_name="deg", none="no blade cuts", cuts=measured)
    if len(cuts) < asked:
        out |= {"pass": False, "reason": f"the score asks for {asked} cuts, the notes name {len(cuts)}"}
    elif any(not c["frames"] for c in measured):  # unknown, but what has been measured as wrong stays wrong
        out |= {"pass": False if out["pass"] is False else None, "reason": "a cut is too short to be measured"}
    return out


def clearance(take):
    """The own weapon keeps away from trunk and head."""
    on = np.flatnonzero((take.drawn > 1 - 1e-6) & (take.state == HELD) & ~take.warped)
    if not len(on):
        return _gate([], LIMITS["clearance_mm"], none="no weapon is drawn")
    near = range(len(TRUNK) + len(HEAD))
    gaps = np.stack([_gap(take.props["capsules_m"][on], take.body[on][:, [v]]) for v in near], axis=1) * 1000
    out = _gate(gaps, LIMITS["clearance_mm"], on, low=True, unit_name="mm")
    return out | dict(part=NAMES[int(np.unravel_index(np.argmin(gaps), gaps.shape)[1])][0])


def _gap(a, b):
    """The smallest distance between two sets of capsules in every frame."""
    p, q = a[:, :, None], b[:, None]
    gap, _, _ = segment_gap(p[..., :3], p[..., 3:6], q[..., :3], q[..., 3:6])
    return (gap - p[..., 6] - q[..., 6]).min(axis=(1, 2))


def asked(spec, name):
    """What the score wants of one fighter: (frame, frames held) for every stop, and the number of cuts."""
    found, pairs, cuts = {}, [], 0

    def note(who, second, frames):
        key = who, round(second * spec["fps"])
        found[key] = max(found.get(key, 0), frames)
        return key

    for actor in spec["actors"]:
        for event in actor["events"]:
            if "hitstop_frames" in event:
                note(actor["name"], event["impact_s"], event["hitstop_frames"])
            if actor["name"] == name and event["kind"] in CUTS:
                cuts += event["impact_s"] * spec["fps"] < round(spec["duration_s"] * spec["fps"]) - 1
    for row, second, keys in (
        *((c, c["clash_s"], ("actor_a", "actor_b")) for c in spec["clashes"]),
        *((h, h["impact_s"], ("attacker", "victim")) for h in spec["hits"]),
    ):
        pairs.append([note(row[key], second, row["hitstop_frames"]) for key in keys])
    share(found, pairs)
    return sorted((frame, held) for (who, frame), held in found.items() if who == name and held), cuts


def share(stops, pairs):
    """Whoever belongs to the same blow stands still for the longest stop of them all, in whatever order they come."""
    for _ in pairs:
        for one, other in pairs:
            stops[one] = stops[other] = max(stops[one], stops[other])


def stops(take, wanted):
    """At a hit the whole body stands still for the number of frames in the score, and then goes on."""
    worst, frames = [], []
    for first, count in wanted:
        last = min(first + count, take.count - 1)
        worst.append(float(np.abs(take.points[first : last + 1] - take.points[first]).max() * 1000))
        frames.append(first)
    return _gate(worst, LIMITS["still_mm"], frames, unit_name="mm", none="no stop", stops=len(worst))


def blow(attacker, victim, hit, frame, field=None, strike=None):
    """Does what is said to hit really get there in this frame?"""
    here = victim.body[frame : frame + 1]
    cause = hit["cause"]
    out = dict(attacker=attacker.name, victim=victim.name, frame=frame, mode=hit["mode"], cause=cause)
    if cause == "weapon":
        if attacker.weapon is None:
            return out | {"pass": False, "reason": "the attacker carries no weapon"}
        gap = float(_gap(attacker.props["capsules_m"][frame : frame + 1], here)[0]) * 1000
        out |= {"pass": gap <= LIMITS["reach_mm"], "gap_mm": round(gap, 2), "limit_mm": LIMITS["reach_mm"]}
        if gap > LIMITS["reach_mm"]:
            out["move_attacker_by_m"] = _closer(attacker, victim, frame, gap / 1000)
        return out
    spot = victim.at("Hips")[frame, :2]
    if cause == "field":
        if field is None or abs(field["frame"] - frame) > 1:
            return out | {"pass": False, "reason": "no polygon field goes off in this frame"}
        inside = _inside(spot, np.array(field["vertices_xyz_m"])[:, :2])
        return out | {"pass": bool(inside), "reason": "inside the field" if inside else "outside of the field"}
    if strike is None or abs(strike["frame"] - frame) > 1:
        return out | {"pass": False, "reason": "nothing strikes the ground in this frame"}
    far = float(np.hypot(*(spot - np.array(strike["origin_m"][:2]))))
    return out | {"pass": far <= LIMITS["shock_m"], "distance_m": round(far, 3), "limit_m": LIMITS["shock_m"]}


def through(one, other, hits):
    """Stretches of frames in which the weapon of one is inside the body of the other without a blow that says so.

    `hits` are (frame, stop) of the blows with the weapon. A cut may go on through the body for a moment.
    """
    gap = np.full(one.count, np.inf)
    on = np.flatnonzero((one.drawn > 1 - 1e-6) & ~one.warped & ~other.warped)
    for frame, stop in hits:
        on = on[(on < frame - 2) | (on > frame + stop + FOLLOW_S * one.fps)]
    if len(on):
        gap[on] = _gap(one.props["capsules_m"][on], other.body[on]) * 1000
    inside = np.r_[False, gap < -LIMITS["through_mm"], False]
    found = []
    for first, last in np.flatnonzero(inside[1:] != inside[:-1]).reshape(-1, 2):
        deep = first + int(np.argmin(gap[first:last]))
        part = np.argmin(
            [_gap(one.props["capsules_m"][[deep]], other.body[[deep]][:, [v]])[0] for v in range(len(NAMES))]
        )
        found.append(dict(weapon_of=one.name, body_of=other.name, first=int(first), last=int(last) - 1, frame=deep,
                          depth_mm=round(-float(gap[deep]), 2), part=NAMES[part][0]))  # fmt: skip
    return found


def _closer(attacker, victim, frame, missing):
    """Where the attacker would have to stand, as a step on the ground."""
    weapon, body = attacker.props["capsules_m"][frame][:, None], victim.body[frame][None]
    gap, s, t = segment_gap(weapon[..., :3], weapon[..., 3:6], body[..., :3], body[..., 3:6])
    i, j = np.unravel_index(np.argmin(gap - weapon[..., 6] - body[..., 6]), gap.shape)
    a = weapon[i, 0, :3] + s[i, j] * (weapon[i, 0, 3:6] - weapon[i, 0, :3])
    b = body[0, j, :3] + t[i, j] * (body[0, j, 3:6] - body[0, j, :3])
    way = unit((b - a) * [1, 1, 0], np.zeros(3))
    return (way[:2] * missing).round(3).tolist()


def _inside(point, corners):
    edges = np.roll(corners, -1, axis=0) - corners
    side = edges[:, 0] * (point[1] - corners[:, 1]) - edges[:, 1] * (point[0] - corners[:, 0])
    return (side > 0).all() or (side < 0).all()


def crossing(a, b, clash, frame):
    """Both blades meet in the frame of the clash, steel on steel and not through it."""
    low, high = LIMITS["clash_mm"]
    blades = [t.props["capsules_m"][:, :4] for t in (a, b)]
    near = np.array([_gap(blades[0][k : k + 1], blades[1][k : k + 1])[0] for k in (frame - 1, frame)]) * 1000
    out = dict(actor_a=a.name, actor_b=b.name, frame=frame, gap_mm=round(float(near[1]), 3), limit_mm=[low, high])
    spot = np.array(clash["clash_point_m"])
    far = [float(segment_gap(t.place[frame], t.blade(1.0, frame)[0], spot, spot)[0]) * 1000 for t in (a, b)]
    return out | {"pass": bool(low <= near[1] <= high and near[0] > high), "point_off_mm": round(max(far), 2)}
