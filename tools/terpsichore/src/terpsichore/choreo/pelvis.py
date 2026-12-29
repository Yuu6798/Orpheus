"""Where the pelvis goes: a first path that carries the body, and how deep it can sit.

The sheet writes the height of the pelvis and the steps. Sideways and forward the pelvis follows from them:
it has to be where the body's weight and its accelerations press on the declared contact point.
"""

import numpy as np
from scipy.linalg import solve_banded, solveh_banded
from scipy.ndimage import convolve1d, maximum_filter1d

from ..biomechanics import balance
from ..kinematics import X, Z, blend, blur, dot, hinged, leg, mv, norm, swing, turn, two_link, unit
from ..motion import SIDES
from ..retarget import pelvis_correction, sole_depth
from ..skeleton import assemble, heavy, weighty
from .character import LEG_ROOM, MASS
from .footwork import KNEE_FOLLOWS, pad, smoother, under
from .trunk import FOLD_HIPS

LIGHTEST = 1.333  # N/kg: below this force the body is as good as in the air
ANKLE = 22.8  # degrees a planted ankle folds before the pelvis has to stay higher
FEET = ("support", "ground", "roll", "plantar", "right", "pivot", "slide", "height", "heeled", "level")
LEG = "Thigh", "Shin", "Foot"
IN_FRONT = 0.8  # cosine between the way of the leg and the knee, from which this counts in full. Not for a leg at the side
KICKED = 0.12, 0.26  # metres above the floor: from the first a free foot begins to give way to its leg
ALMOST, STRAIGHT = 0.955, 0.994  # share of the leg: from the first the foot gives way, the second it never passes
TRAIL, MOST_TRAIL = 0.022, 20.0  # a loose foot follows its shin so many seconds later, by so many degrees at most
CLEAR = 0.014  # metres between the lowest point of a swinging foot and the floor, in the middle of the swing
# Radius (share of the leg) of a thigh in its middle and at the knee, of a shin below the knee and above the ankle.
THIGH, SHIN = (0.090, 0.057), (0.063, 0.046)
MOST_OPEN = 30.0  # degrees both knees may open so that crossing legs go round each other
MOST_TWIST = 25.0  # degrees a foot on the floor may be turned against its shin before the knees stop opening


class Joints:
    """A quick estimate of the character's ankles and knees while the dance is still on the dancer.

    It never changes a motion and does not replace the check of the finished take.
    """

    def __init__(self, m, who):
        names, rest = [str(n) for n in who.bind["names"]], np.asarray(who.bind["rest"], float)
        at = {n: rest[i] for i, n in enumerate(names)}
        center = (at["Thigh.R"] + at["Thigh.L"]) / 2
        toe_pad = pad(who.body)
        self.legs, self.freeze, self.drop = [], False, None
        for i, s in enumerate(SIDES):
            a, b, c, d = [p + "." + s for p in ("Thigh", "Shin", "Foot", "Toe")]
            samples = np.asarray(who.bind[s], float)
            shoe, end = (m.rotation(k) @ turn(X, who.neutral[i]) if who.neutral[i] else m.rotation(k) for k in (c, d))
            tip = at[d] - at[c]
            offset = m.rest[m.index[d]] - m.rest[m.index[c]] + toe_pad
            offset[2] = samples[:, 1].min()
            goal = m.point(d) + mv(m.rotation(d), toe_pad) - mv(shoe, tip) - mv(end, offset - tip)
            goal[:, 2] = sole_depth(samples, shoe, end, tip) + 0.0003
            goal[:, 2] += np.maximum(0.0, m.point(c)[:, 2] - m.data["height"][:, i])
            lengths = norm(at[b] - at[a]), norm(at[c] - at[b])
            self.legs.append((a, b, c, shoe, goal, at[a] - center, *lengths))

    def estimate(self, m):
        """Per foot: fold of the ankle (negative when the shin comes forward), its turn, and the knee's side angle."""
        starts, gaps = [], []
        for *_, goal, vec, upper, lower in self.legs:
            origin = m.point("Spine") + mv(m.rotation("Hips"), vec)
            starts.append(origin)
            reach2 = (upper + lower - 0.00065) ** 2 - norm((goal - origin)[:, :2]) ** 2
            gaps.append(goal[:, 2] + np.sqrt(np.maximum(0.001, reach2)) - origin[:, 2])
        if not self.freeze:
            self.drop = Z * pelvis_correction(gaps, m.fps, room=LEG_ROOM)[:, None]
        values = []
        for p, (a, b, c, shoe, goal, _, upper, lower) in zip(starts, self.legs, strict=True):
            start = p + self.drop
            joint, ankle, thigh, shin = leg(start, m.point(c), m.rotation(a), m.rotation(b), goal, upper, lower)
            rel = shin.transpose(0, 2, 1) @ shoe
            fold = np.degrees(np.arctan2(rel[:, 2, 1], rel[:, 2, 2]))
            yaw = np.degrees(np.arctan2(rel[:, 1, 0], rel[:, 0, 0]))
            side = np.rad2deg(np.arcsin(np.clip((thigh[:, :, 0] * unit(ankle - joint)).sum(1), -1, 1)))
            values.extend([fold, yaw, side])
        return np.column_stack(values)


def folded(m, who):
    """How far both ankles fold (degrees, n x 2)."""
    return -Joints(m, who).estimate(m)[:, ::3]


def carried(level, cap, rate, up=0.62, down=0.52, near=0.010):
    """The height of the pelvis that two legs can carry (metres, one per frame).

    As close as possible to ``level``, never above ``cap`` (where a leg would be too short), pushed up by at
    most ``up`` g and falling by at most ``down`` g.
    """
    n = len(level)
    r2 = rate * rate
    keep, stiff, push = 1 / near**2, 1 / 0.0002**2, 1 / 0.22**2
    d3 = np.array([-1.0, 3.0, -3.0, 1.0]) * rate**3 / 260.0
    base = np.zeros((4, n))
    base[0] = keep
    for i in range(4):
        for j in range(i + 1):
            base[i - j, j : n - 3 + j] += d3[i] * d3[j]
    d2 = np.array([1.0, -2.0, 1.0]) * r2
    z = np.minimum(level, cap)
    last = None
    for _ in range(40):
        acc = np.convolve(z, [1.0, -2.0, 1.0], "valid") * r2
        state = (z > cap, acc > up * 9.81, acc < -down * 9.81)
        if last is not None:
            # Once touched, a limit stays in the fit while the solution leans on it.
            state = (
                state[0] | (last[0] & (z > cap - 2e-4)),
                state[1] | (last[1] & (acc > up * 9.81 - 0.05)),
                state[2] | (last[2] & (acc < -down * 9.81 + 0.05)),
            )
            if all(np.array_equal(a, b) for a, b in zip(state, last, strict=True)):
                break
        last = state
        ab = base.copy()
        rhs = keep * level
        ab[0] += stiff * state[0]
        rhs = rhs + stiff * state[0] * cap
        for on, limit in ((state[1], up * 9.81), (state[2], -down * 9.81)):
            w = push * on
            for i in range(3):
                rhs[i : n - 2 + i] += w * d2[i] * limit
                for j in range(i + 1):
                    ab[i - j, j : n - 2 + j] += w * d2[i] * d2[j]
        z = solveh_banded(ab, rhs, lower=True)
    return z


def _heading(r):
    return np.arctan2(r[:, 1, 0], r[:, 0, 0])


def _poles(hip, feet):
    """Where each knee points: between the pelvis and the foot. Blended on the circle, not as Euler angles."""
    out = []
    for i, s in enumerate((-1, 1)):
        a = _heading(hip)
        heading = a + KNEE_FOLLOWS * np.angle(np.exp(1j * (_heading(feet["foot"][i]) - a)))
        n = len(a)
        v = np.c_[s * np.tan(np.deg2rad(feet["knees"][:, i])), -np.ones(n), np.zeros(n)]
        out.append(mv(turn(Z, np.rad2deg(heading)), v))
    return out


def lifted(pole, line, held):
    """The knee of a hanging leg points where pelvis and foot look, the knee of a leg that is kicked high lies above it.

    With one direction for both, a small angle between that direction and the leg turns the knee aside more and more as
    the leg comes level, and at the height of the hip it folds the wrong way. The knee changes over little by little,
    while the leg rises and while it comes round to the front: a quick turn of the knee would jerk the whole body.
    """
    ahead, flat = unit(pole * [1, 1, 0]), line * [1, 1, 0]
    level = norm(flat)  # 0 for a leg that hangs, 1 for one that is level
    out = flat / np.maximum(level, 1e-9)[:, None]
    share = np.where(line[:, 2] > 0, 1.0, level**2) * smoother(2 * held) * smoother(dot(out, ahead) / IN_FRONT)
    along = unit(ahead + share[:, None] * (out - ahead))
    return pole + share[:, None] * (level[:, None] * Z - line[:, 2:] * along - pole)


def yielding(start, ankle, free, length):
    """The ankle of a free foot, never further from its hip than the leg is long. The knee gets straight softly."""
    line = ankle - start
    d, near = norm(line), ALMOST * length
    room = (STRAIGHT - ALMOST) * length
    short = near + room * (1 - np.exp(-np.maximum(d - near, 0) / room))
    given = (free > 0) & (d > near)
    return np.where(given[:, None], start + line * (1 + free * (short / np.maximum(d, 1e-9) - 1))[:, None], ankle)


def hanging(shin, foot, toe, held, point, rate):
    """A foot in the air belongs to its shin, not to the floor: only at the ends of the swing the floor has a say.

    The ankle is loose, so the foot follows a moment later. It points while the leg swings up, and at the top, where
    the shin stops, its toes come up and the sole shows.
    """
    turned = shin[:-1].swapaxes(1, 2) @ shin[1:]
    spin = np.rad2deg(turned[:, 2, 1] - turned[:, 1, 2]) / 2 * rate
    late = MOST_TRAIL * np.tanh(-TRAIL * blur(np.r_[spin, spin[-1:]], 0.013 * rate) / MOST_TRAIL)
    kept = shin @ turn(X, point + late)
    return blend(foot, kept, held), blend(toe, kept, held)


def _stand(body, fps, rot, level, feet, fist, root, side, poles, rough=False, bones=None):
    """The whole body with its pelvis over ``root`` and both feet where the steps have them.

    ``rough``: the pelvis is still on its way, and a leg that is too short for it only points at its foot.
    ``bones``: only these (``skeleton.heavy``).
    """
    rate, hip, length = float(fps), rot["Hips"], body.thigh + body.shank
    held = feet.get("held", np.zeros((len(root), 2)))
    # A foot high in the air goes as far as its leg, not to a place on the floor. It never pulls the pelvis down.
    free = np.stack([held[:, i] * smoother((foot[:, 2] - body.ankle_height - KICKED[0]) / (KICKED[1] - KICKED[0]))
                     for i, foot in enumerate(feet["ankle"])], 1)  # fmt: skip
    bounds = []
    for i, (foot, off) in enumerate(zip(feet["ankle"], side, strict=True)):
        sq = (length - 0.005) ** 2 - norm((foot - root - off)[:, :2]) ** 2
        bad = (sq <= 0) & (free[:, i] < 1)
        if bad.any() and not rough:
            raise ValueError(f"a step is out of the reach of the legs at {np.argmax(bad) / rate:.2f} s")
        bounds.append(foot[:, 2] - off[:, 2] + np.sqrt(np.maximum(sq, 0)) + free[:, i])
    cap = np.minimum(*bounds)
    root[:, 2] = np.minimum(cap + 0.002, carried(level, cap, rate))
    height = feet["height"]
    for i, s in enumerate((".R", ".L")):
        start, foot, toe = root + side[i], feet["foot"][i], feet["toe"][i]
        ankle = yielding(start, feet["ankle"][i], free[:, i], length)
        for again in range(2 if held[:, i].any() else 1):
            pole = lifted(poles[i], unit(ankle - start), held[:, i]) if held[:, i].any() else poles[i]
            knee, end = two_link(start, ankle, body.thigh, body.shank, pole)
            if (far := norm(end - ankle) > 1e-7).any() and not rough:
                raise ValueError(f"a foot is out of the reach of its leg at {np.argmax(far) / rate:.2f} s")
            thigh = hinged(swing(-hip[:, :, 2], unit(knee - start)) @ hip, start, knee, end, pole)
            shin = swing(unit(knee - start), unit(end - knee)) @ thigh
            if not held[:, i].any():
                break
            foot, toe = hanging(shin, feet["foot"][i], feet["toe"][i], held[:, i], feet["point"][:, i], rate)
            low = under(foot, toe, body)
            if not again:  # a foot that hangs steeper needs more height for its toes
                short = np.maximum(low + CLEAR * held[:, i] ** 2 - ankle[:, 2], 0) * (held[:, i] > 0)
                round_it = blur(maximum_filter1d(short, 3), 0.02 * rate) * np.minimum(4 * held[:, i], 1)
                ankle = ankle + Z * np.maximum(round_it, short)[:, None]
        if held[:, i].any():
            height = np.where(np.arange(2) == i, np.where(held[:, i] > 0, low, height[:, i])[:, None], height)
        rot.update({"Thigh" + s: thigh, "Shin" + s: shin, "Foot" + s: foot, "Toe" + s: toe})
    if bones:
        return weighty(bones, fps, root - 0.03 * hip[:, :, 2], rot)
    more = {**{k: feet[k] for k in FEET}, "height": height, **({"free": free} if "held" in feet else {})}
    if "fold" in feet:
        more["fold"] = feet["fold"]
    return assemble(body, fps, root - 0.03 * hip[:, :, 2], rot, fist=fist, **more)


def stand(body, fps, rot, level, feet, fist, root):
    """The body on its legs with its pelvis where it is known to belong (``root``: one place per frame)."""
    hip = rot["Hips"]
    side = [mv(hip, s * body.hip_radius * X) for s in (-1, 1)]
    return _stand(body, fps, rot, level, feet, fist, root.copy(), side, _poles(hip, feet))


def lower(body, fps, rot, level, feet, fist):
    """The body on its legs: move the pelvis until the body presses on the declared contact point."""
    rate, bones = float(fps), heavy(body)
    hip = rot["Hips"]
    side = [mv(hip, s * body.hip_radius * X) for s in (-1, 1)]
    root = np.c_[blur(feet["ground"], rate / 6), level]
    root[:, 1] += 0.09
    poles = _poles(hip, feet)
    for _ in range(9):
        m = _stand(body, fps, rot, level, feet, fist, root, side, poles, "held" in feet, bones)
        d = balance(m.points, m.rotations, m.names, rate, MASS)
        fz = np.maximum(d.force[:, 2], MASS * LIGHTEST)
        error = feet["ground"] - np.c_[-d.moment[:, 1], d.moment[:, 0]] / fz[:, None]
        root[:, :2] += lean(error, d.com[:, 2], fz, rate)
    return _stand(body, fps, rot, level, feet, fist, root, side, poles)


def lean(error, height, fz, rate):
    """How far the pelvis has to move so that a body like an upright pendulum presses ``error`` metres further."""
    error[[0, -1]] = error[[1, -2]]
    k = np.clip(height * MASS / fz, 0.021, 0.28) * rate**2
    band = np.vstack([np.r_[0, -k[:-1]], 1 + 2 * k, np.r_[-k[1:], 0]])
    band[1, [0, -1]] -= k[[0, -1]]
    return 0.89 * np.clip(solve_banded((1, 1), band, error), -0.083, 0.083)


def _nearest(a, b, c, d):
    """Distance of the lines a-b and c-d, and where on them (0..1) they are nearest."""
    p, q, r = b - a, d - c, a - c
    pp, qq, pq, pr, qr = dot(p, p), dot(q, q), dot(p, q), dot(p, r), dot(q, r)
    s = np.clip((pq * qr - pr * qq) / np.maximum(pp * qq - pq * pq, 1e-12), 0, 1)
    t = np.clip((pq * s + qr) / qq, 0, 1)
    s = np.clip((pq * t - pr) / pp, 0, 1)
    return norm(r + s[:, None] * p - t[:, None] * q), s, t


def between(pose, opened=0.0):
    """Metres between the skins of both legs of the character (below 0 they go through each other).

    ``pose``: its points and their names (``Character.pose``). ``opened``: degrees by which its knees open further.
    """
    limbs, names, points = [], pose["names"].tolist(), pose["points"].astype(float)
    for sign, s in zip((1, -1), SIDES, strict=True):
        hip, knee, ankle = (points[:, names.index(f"{part}.{s}")] for part in LEG)
        size = float(np.median(norm(knee - hip) + norm(ankle - knee)))
        axis = unit(ankle - hip)
        along = dot(knee - hip, axis)[:, None] * axis
        off, a = knee - hip - along, np.deg2rad(sign * np.broadcast_to(opened, len(points)))[:, None]
        knee = hip + along + np.cos(a) * off + np.sin(a) * np.cross(axis, off)
        limbs.append(((hip + knee) / 2, knee, ankle))
    (rm, rk, ra), (lm, lk, la) = limbs
    out = []
    for a, b, ra_ in ((rm, rk, THIGH), (rk, ra, SHIN)):
        for c, d, rb_ in ((lm, lk, THIGH), (lk, la, SHIN)):
            gap, s, t = _nearest(a, b, c, d)
            out.append(gap - size * (ra_[0] + (ra_[1] - ra_[0]) * s + rb_[0] + (rb_[1] - rb_[0]) * t))
    return np.min(out, axis=0)


def open_knees(m, who, before, room, still=()):
    """Degrees by which both knees open so that legs that cross go round each other, ``room`` metres apart.

    With the knees over the toes, a leg that crosses in front goes through the other one at the knee: there both legs
    are in the same place. A dancer lets the knees open, and the legs cross further down, where one foot is in front
    of the other. ``before``: the answer of the round before, which is in ``m`` already.

    A knee that opens over a foot on the floor turns the ankle. Where that has no more room, the knees stop, and the
    legs come closer than ``room``: such a cross has to be written with the toes, or the pelvis, turned another way.
    """
    tried, pose = np.arange(0.0, MOST_OPEN + 1, 3.0), who.pose(m)
    gaps = np.stack([between(pose, a - before) for a in tried])
    enough = gaps >= room
    first = np.where(enough.any(0), enough.argmax(0), gaps.argmax(0))
    rate, j = float(m.fps), np.arange(m.count)
    need = tried[first]
    # Between two of the angles that were tried, the gap goes in a straight line.
    low, high = gaps[np.maximum(first - 1, 0), j], gaps[first, j]
    part = np.clip((high - room) / np.maximum(high - low, 1e-9), 0, 1) * ((first > 0) & (high >= room) & (low < room))
    need = need - 3.0 * part
    spare = MOST_TWIST - Joints(m, who).estimate(m)[:, [1, 4]] * [1, -1]
    most = np.where(m.support > 0, before[:, None] + spare, MOST_OPEN).min(1)

    def around(v):
        near = maximum_filter1d(v, 2 * round(0.045 * rate) + 1)
        return blur(steady(near, still, round(0.085 * rate)), 0.045 * rate)

    return blur(np.minimum(around(need), -around(-np.clip(most, 0, MOST_OPEN))), 0.02 * rate)


def hang(m, who, extra, comfort=20.0, most=38.0):
    """How much more a free foot has to point (degrees) so that its ankle never folds past ``comfort``.

    Zero at every landing and on a foot that carries weight: only the way the free foot hangs changes.
    """
    n, fps = m.count, float(m.fps)
    fold = folded(m, who)
    out = np.zeros_like(fold)
    window, near = np.hanning(2 * round(0.1 * fps) + 1)[1:-1], 2 * round(fps / 30) + 1
    j = np.arange(n)
    for i in range(2):
        off = m.support[:, i] == 0
        edge = np.flatnonzero(np.diff(np.r_[0, off.astype(int), 0]))
        room = np.zeros(n)
        for a, b in zip(edge[::2], edge[1::2], strict=True):
            lead = np.clip((j - (a - 0.16 * fps)) / (0.12 * fps), 0, 1)
            tail = np.clip((b - 1 - j) / (0.12 * fps), 0, 1)
            room = np.maximum(room, (lead * lead * (3 - 2 * lead)) * (tail * tail * (3 - 2 * tail)) * (j < b))
        need = np.where(room > 0, np.clip(extra[:, i] + fold[:, i] - comfort, 0, most), 0)
        out[:, i] = convolve1d(maximum_filter1d(need, near), window / window.sum(), mode="nearest") * room
    return out


def allowed(m, most):
    """Degrees the planted ankles may fold in every frame: ``most``, or what a glide says."""
    return np.maximum(m.data["fold"], most)[:, None] if "fold" in m.data else most


def steady(need, still, margin):
    """The same value all through each stop (first, last frame) and ``margin`` frames around it: nothing drifts there."""
    out = need.copy()
    for a, b in still:
        out[max(a - margin, 0) : b + margin + 1] = need[a : b + 1].max()
    return out


def sit(m, who, raised, still=(), gain=0.0058):
    """How much higher than written the pelvis has to stay (metres) so that no planted ankle folds too far.

    A dancer sits as deep as the ankles allow, and that depends on the lean of the trunk and on how far the feet
    are turned out. The written height is kept wherever it is possible. ``raised``: the answer of the round before.
    """
    rate = float(m.fps)
    over = np.where(m.support > 0, folded(m, who) - allowed(m, ANKLE), -99.0).max(1)
    need = np.maximum(raised + gain * np.clip(over, -4.0, 25.0), 0)
    near = maximum_filter1d(need, 2 * round(rate / 30) + 1)
    return blur(steady(near, still, round(0.085 * rate)), 0.034 * rate)


def reached(raised, m, level, room=0.005):
    """``raised`` without what no leg can do: in a glide at most ``room`` metres above the height the pelvis has.

    At the end of a slide the leg is stretched and its ankle folded, and both cannot be cured by asking for more
    height. Asked again in every round it would pile up, and throw the pelvis up as soon as the leg is free.
    """
    now = m.points[:, 0, 2] + 0.03 * m.rotation("Hips")[:, 2, 2]
    return np.where(m.data["level"] > 0, np.minimum(raised, np.maximum(now - level, 0) + room), raised)


def bow(rot, bent, share):
    """The trunk with everything it carries bent forward at the hips by ``bent`` degrees; the face stays where it looks."""
    facing = _heading(rot["Hips"])
    c, s = np.cos(facing), np.sin(facing)
    K = np.zeros((len(bent), 3, 3))
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = s, -c, -s, c
    out = dict(rot)
    for name, r in rot.items():
        if name == "Head" or name.startswith(("Thigh", "Shin", "Foot", "Toe")):
            continue
        part = {"Hips": share, "Spine": (1 + share) / 2, "Neck": 0.6}.get(name, 1.0)
        q = np.deg2rad(bent * part)[:, None, None]
        out[name] = (np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)) @ r
    return out


def hinge(who, fps, rot, level, feet, fist, still=(), most=13.0, comfort=22.0, gain=1.5, rounds=6):
    """How far the trunk has to bend forward (degrees) so that the hips can sit back and reach the written height
    without folding an ankle past ``comfort``. Only a deep sit needs it."""
    rate = float(fps)
    bent = np.zeros(len(level))
    for _ in range(rounds):
        m = lower(who.body, fps, bow(rot, bent, FOLD_HIPS), level, feet, fist)
        over = np.where(m.support > 0, folded(m, who) - allowed(m, comfort), -99.0).max(1)
        need = np.clip(bent + gain * np.clip(over, -3.0, 6.0), 0, most)
        near = maximum_filter1d(need, 2 * round(rate / 30) + 1)
        after = blur(steady(near, still, round(0.140 * rate)), 0.060 * rate)
        change = abs(after - bent).max()
        bent = after
        if change < 0.3:
            break
    return bent
