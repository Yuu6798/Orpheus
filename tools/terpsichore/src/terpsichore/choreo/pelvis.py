"""Where the pelvis goes: a first path that carries the body, and how deep it can sit.

The sheet writes the height of the pelvis and the steps. Sideways and forward the pelvis follows from them:
it has to be where the body's weight and its accelerations press on the declared contact point.
"""

import numpy as np
from scipy.linalg import solve_banded, solveh_banded
from scipy.ndimage import convolve1d, maximum_filter1d

from ..biomechanics import balance
from ..kinematics import X, Z, blur, hinged, leg, mv, norm, swing, turn, two_link, unit
from ..motion import SIDES
from ..retarget import pelvis_correction, sole_depth
from ..skeleton import assemble
from .character import LEG_ROOM, MASS
from .footwork import KNEE_FOLLOWS, pad
from .trunk import FOLD_HIPS

LIGHTEST = 1.333  # N/kg: below this force the body is as good as in the air
ANKLE = 22.8  # degrees a planted ankle folds before the pelvis has to stay higher
FEET = ("support", "ground", "roll", "plantar", "right", "pivot", "slide", "height", "heeled", "level")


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


def _stand(body, fps, rot, level, feet, fist, root, side, poles):
    """The whole body with its pelvis over ``root`` and both feet where the steps have them."""
    rate, hip = float(fps), rot["Hips"]
    bounds = []
    for foot, off in zip(feet["ankle"], side, strict=True):
        sq = (body.thigh + body.shank - 0.005) ** 2 - norm((foot - root - off)[:, :2]) ** 2
        if np.min(sq) <= 0:
            raise ValueError(f"a step is out of the reach of the legs at {np.argmin(sq) / rate:.2f} s")
        bounds.append(foot[:, 2] - off[:, 2] + np.sqrt(sq))
    cap = np.minimum(*bounds)
    root[:, 2] = np.minimum(cap + 0.002, carried(level, cap, rate))
    for i, s in enumerate((".R", ".L")):
        start = root + side[i]
        knee, end = two_link(start, feet["ankle"][i], body.thigh, body.shank, poles[i])
        if norm(end - feet["ankle"][i]).max() > 1e-7:
            raise ValueError("unreachable foot")
        thigh = hinged(swing(-hip[:, :, 2], unit(knee - start)) @ hip, start, knee, end, poles[i])
        shin = swing(unit(knee - start), unit(end - knee)) @ thigh
        rot.update({"Thigh" + s: thigh, "Shin" + s: shin, "Foot" + s: feet["foot"][i], "Toe" + s: feet["toe"][i]})
    return assemble(body, fps, root - 0.03 * hip[:, :, 2], rot, fist=fist, **{k: feet[k] for k in FEET})


def lower(body, fps, rot, level, feet, fist):
    """The body on its legs: move the pelvis until the body presses on the declared contact point."""
    rate = float(fps)
    hip = rot["Hips"]
    side = [mv(hip, s * body.hip_radius * X) for s in (-1, 1)]
    root = np.c_[blur(feet["ground"], rate / 6), level]
    root[:, 1] += 0.09
    poles = _poles(hip, feet)
    for _ in range(9):
        m = _stand(body, fps, rot, level, feet, fist, root, side, poles)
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
    over = np.where(m.support > 0, folded(m, who) - ANKLE, -99.0).max(1)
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
        over = np.where(m.support > 0, folded(m, who) - comfort, -99.0).max(1)
        need = np.clip(bent + gain * np.clip(over, -3.0, 6.0), 0, most)
        near = maximum_filter1d(need, 2 * round(rate / 30) + 1)
        after = blur(steady(near, still, round(0.140 * rate)), 0.060 * rate)
        change = abs(after - bent).max()
        bent = after
        if change < 0.3:
            break
    return bent
