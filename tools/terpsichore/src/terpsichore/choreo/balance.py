"""The dance made possible: small moves of pelvis and trunk until the feet can carry every frame.

The steps, the contacts and their times never change here, and neither do the arms against the chest. Unknown
are seven small numbers per frame: a shift and a turn of the pelvis, and a lean, a pitch and a twist by which the
trunk gives way. They are chosen so that force and moment of the whole body fit into what the soles can press
(friction cone on the exact contact patch), joints stay in their range, and everything stays smooth.

Two bodies matter. The solver moves its own dancer, but the character has other arms, legs and a bigger head.
What it needs beyond the dancer hardly depends on the path of the pelvis: it is measured on the character
(``Character.beyond``), added to the dancer's need, and the pelvis is solved again.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import convolve1d, maximum_filter1d
from scipy.optimize import linprog
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, QhullError
from scipy.special import expit

from ..biomechanics import external, masses, neighbors, segments, spins
from ..kinematics import X, Z, ease, hinged, mv, norm, swing, turn, two_link, unit
from ..motion import SIDES, Motion
from ..skeleton import assemble, heavy, weighty
from .character import BALL, MASS
from .pelvis import LIGHTEST, Joints, allowed, carried, lean, yielding

FRICTION = 0.62  # what the finished dance is checked against
TARGET = 0.49  # what the solver aims for, so that a margin is left
LEAST, MOST = 4.0, 17.5  # N per kg of the body: the vertical force the solver aims for
FREE = 3.0  # Nm: how freely the point of pressure moves inside the feet
HEEL_PART = 0.024  # metres of a heel that touch the floor while the toes are up
INSIDE = 0.002  # metres: a dance that fails its test by a hair is solved on with soles that are so much narrower
MEND, HOLD = 1.5, 6  # seconds before and after a frame that fails, solved again alone; frames that are held at both ends
SEAM = 0.4  # seconds from there to the place where a stretch that is solved anew begins
WHOLE = ("names", "parent", "rest", "tips", "fps", "pad_offset", "leg_room")  # what a motion has once, not per frame
GUARD, RESERVE = 1.5, 6.0  # how hard the joints and the last 2.5 mm of a leg push back
ENTRY, SETTLE, COAST = 1.0, 1.2, 2.0  # goals at both ends: the first step is prepared, and the last landing comes to rest
LEVEL = 2.5  # how much harder the height of the pelvis is held in a glide, where every bob shows
RELAX, NEAR_HIT = 0.16, 75.0  # around an accent (ms) the body may jerk: the share of the smoothness that is left
STEPS, ROUNDS = 16, 3
# The exact contact stage: (softness of the cone in N, steps). What the character needs is read again before each.
STAGES = (((3.0, 7), (0.7, 8), (0.22, 9)), ((3.0, 7), (0.7, 8), (0.22, 9)), ((0.7, 5), (0.22, 9)))
# How the trunk gives way: share of the lean and of the twist. The head stays.
GIVE = (("Spine", 0.5, 0.35), ("Chest", 0.85, 0.75), ("Top", 1.0, 1.0), ("Neck", 0.5, 0.5))
LEGS = ("Thigh", "Shin", "Foot", "Toe")
SOLE = 24.0  # degrees a planted ankle may fold, where a glide does not allow it more
SMALL = 3.0  # a cost of a surrounding second that is not worth another step (0.3 Nm in one frame)
WIDTH = 7
KEPT = ("ground", "roll", "right", "pivot", "plantar", "slide", "heeled", "level")


def _soft(v, soft=0.04):
    return soft * np.logaddexp(v / soft, 0)


def _give(a, facing):
    """A small lean (to the dancer's left), pitch (forward) and twist (to the left) in the frame of the pelvis."""
    c, s = np.cos(facing), np.sin(facing)
    v = a[:, :1] * np.c_[-s, c, 0 * c] + a[:, 1:2] * np.c_[c, s, 0 * c] + a[:, 2:3] * Z
    q = norm(v)
    k = v / np.maximum(q, 1e-12)[:, None]
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K -= K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(q)[:, None, None] * K + (1 - np.cos(q))[:, None, None] * (K @ K)


class Dancer:
    """The body as a function of the seven numbers, and what the floor has to do for it."""

    def __init__(self, m, who):
        self.m, self.body, self.joints = m, who.body, Joints(m, who)
        P, at = m.points, m.index
        self.root = P[:, 0].copy()
        self.beyond = np.zeros((m.count, 6))
        self.spot = np.c_[m.data["ground"], np.zeros(m.count)]
        self.free = m.data.get("free", np.zeros((m.count, 2)))  # 1 for a foot that is kicked as far as its leg goes
        self.feet, hips, knees = (P[:, [at[f"{k}.{s}"] for s in SIDES]] for k in ("Foot", "Thigh", "Shin"))
        # The plane in which each leg bends.
        axis = unit(self.feet - hips)
        self.pole = unit((knees - hips) - axis * np.sum((knees - hips) * axis, axis=2)[:, :, None])
        self.hip = h = m.rotation("Hips")
        self.facing = np.arctan2(h[:, 1, 0], h[:, 0, 0])
        self.parts = {k: [k] for k in ("Spine", "Chest", "Neck")}
        self.parts["Top"] = ["UpperChest"] + [n for n in m.names if n[-2:] in (".R", ".L") and not n.startswith(LEGS)]
        self.heavy, self.masses = heavy(self.body), masses(MASS)

    def posed(self, x, names):
        """The bones ``names`` for the numbers in ``x``: place of the hips, rotations, and how far each leg has to reach."""
        m, body = self.m, self.body
        z = turn(Z, np.rad2deg(x[:, 3]))
        rots = {n: z @ m.rotation(n) for n in names}
        for part, tilt, twist in GIVE:
            r = _give(x[:, 4:] * [tilt, tilt, twist], self.facing)
            for n in self.parts[part]:
                if n in rots:
                    rots[n] = r @ rots[n]
        base = self.root + x[:, :3]
        reach = []
        hip = rots["Hips"]
        for i, (sign, s) in enumerate(((-1, ".R"), (1, ".L"))):
            joint = base + mv(hip, 0.03 * Z + sign * body.hip_radius * X)
            foot = yielding(joint, self.feet[:, i], self.free[:, i], body.thigh + body.shank)
            pole = mv(z, self.pole[:, i])
            reach.append(norm(foot - joint))
            knee, end = two_link(joint, foot, body.thigh, body.shank, pole)
            v = unit(knee - joint)
            thigh = hinged(swing(-hip[:, :, 2], v) @ hip, joint, knee, end, pole)
            rots["Thigh" + s], rots["Shin" + s] = thigh, swing(v, unit(end - knee)) @ thigh
            rots["Foot" + s], rots["Toe" + s] = m.rotation("Foot" + s), m.rotation("Toe" + s)
        return base, rots, np.stack(reach, axis=1)

    def build(self, x):
        """The motion for the numbers in ``x``, and how far each leg has to reach."""
        m = self.m
        base, rots, reach = self.posed(x, m.names)
        return assemble(self.body, m.fps, base, rots, **{k: m.data[k] for k in ("support", "height", "fist")}), reach

    def measure(self, x):
        """What the floor and the joints want to know of every pose: segments (3 arrays), reach and joints.

        No frame knows of another here, as long as the joints are frozen (``Joints``).
        """
        base, rots, reach = self.posed(x, [n for n, *_ in self.heavy])
        moved = weighty(self.heavy, self.m.fps, base, rots)
        return (*segments(moved.points, moved.rotations, moved.names), reach, self.joints.estimate(moved))

    def asked(self, x, omega, inertia, reach, joints):
        """What poses that follow one another need: see ``need``."""
        force, moment = (v.sum(1) for v in external(x, inertia, omega, self.masses, float(self.m.fps)))
        r = np.c_[moment - np.cross(self.spot, force), force, reach, joints]
        r[:, :6] += self.beyond
        return r

    def need(self, x):
        """Per frame: moment about the contact point (3), force (3), reach of both legs (2), and the joints (6)."""
        place, q, *rest = self.measure(x)
        return self.asked(place, spins(*neighbors(q, False), float(self.m.fps)), *rest)

    def cap(self, spare):
        """The highest pelvis from which both legs still reach their feet with ``spare`` metres in hand."""
        z = np.full(self.m.count, np.inf)
        for i, s in enumerate((-1, 1)):
            off = mv(self.hip, 0.03 * Z + s * self.body.hip_radius * X)
            flat = norm((self.feet[:, i] - self.root - off)[:, :2])
            long = np.maximum((self.body.thigh + self.body.shank - spare) ** 2 - flat**2, 0.01)
            z = np.minimum(z, self.feet[:, i, 2] - off[:, 2] + np.sqrt(long) + self.free[:, i])
        return z

    def lead(self, who, rate, rounds=12):
        """Move the pelvis until the character, not only the dancer, presses on the declared contact point.

        The same pendulum as in ``pelvis.lower``. The fit then starts from a path that already balances;
        otherwise a quick accent of the arms sends it into a poor corner.
        """
        zero = np.zeros((self.m.count, WIDTH))
        for _ in range(rounds):
            r = self.need(zero)[:, :6] + who.beyond(self.build(zero)[0], self.spot)
            fz = np.maximum(r[:, 5], MASS * LIGHTEST)
            self.root[:, :2] += lean(np.c_[r[:, 1], -r[:, 0]] / fz[:, None], self.root[:, 2], fz, rate)
            # The pelvis has moved sideways over planted feet: lower it, smoothly, where a leg would now be too short.
            if np.maximum(self.root[:, 2] - self.cap(0.0075), 0).max() > 0:
                self.root[:, 2] = np.minimum(self.cap(0.004), carried(self.root[:, 2], self.cap(0.0075), rate))


def smoothness(n, rate, accents, level=None):
    """The weights that keep the seven numbers small and smooth: value, speed, acceleration and jerk.

    ``level``: 1 in the frames of a glide, 0 in the others.
    """

    def gate(order):
        """Around an accent a body is allowed to jerk."""
        t = (np.arange(n - order) + order / 2) / rate
        g = np.ones_like(t)
        for a in accents:
            g = np.minimum(g, 1 - (1 - RELAX) * np.exp(-0.5 * ((t - a) / (0.00045 * NEAR_HIT)) ** 2))
        return sp.diags(np.sqrt(g))

    one = sp.eye(n, format="csr")
    d1 = (one[1:] - one[:-1]) * rate
    d2 = (d1[1:] - d1[:-1]) * rate
    d3 = (d2[1:] - d2[:-1]) * rate
    # Metres and radians: shift sideways and ahead, height, turn; then lean, pitch and twist of the trunk.
    blocks = (
        (one, (0.032, 0.032, 0.015, 0.103), 0.030),
        (d1, (0.28, 0.28, 0.115, 0.97), 0.36),
        (gate(2) @ d2, (4.0, 4.0, 2.0, 22.0), 7.0),
        (gate(3) @ d3, (195.0, 195.0, 138.0, 1460.0), 330.0),
    )
    parts = [sp.kron(A, sp.diags(1 / np.array([*w, v, v, 1.7 * v]))) for A, w, v in blocks]
    result = sp.vstack(parts, format="csr")
    if level is None or not level.any():
        return result
    held = np.ones((result.shape[0] // WIDTH, WIDTH))
    frames = np.concatenate([np.arange(n - order) + order / 2 for order in range(4)])
    held[:, 2] += (LEVEL - 1) * np.interp(frames, np.arange(n), level)
    return (sp.diags(held.ravel()) @ result).tocsr()


def ends(m, root, begins=True, closes=True):
    """Goals at both ends of the dance, as rows of a sparse matrix over (shift, height, turn) of every frame.

    The weight is over the standing foot in time for the first step, and after the last landing the knees and the
    pelvis come to rest instead of being cut off in the middle of a rise. ``begins``, ``closes``: whether ``m`` has
    the first and the last frame of the dance.
    """
    n, rate = m.count, float(m.fps)
    path = m.points[:, 0]
    rows, cols, values, goals = [], [], [], []

    def goal(terms, value, scale):
        for frame, axis, coeff in terms:
            rows.append(len(goals))
            cols.append(frame * WIDTH + axis)
            values.append(coeff * scale)
        goals.append(float(value * scale))

    swinging = np.flatnonzero((m.support == 0).any(1))
    if begins and len(swinging):
        lift = int(swinging[0])
        fixed = 1 - int(np.argmin(m.support[lift]))
        feet = m.points[lift, [m.index["Foot." + s] for s in SIDES], :2]
        # Across the pelvis only: staggered feet should not pull the trunk forward or back.
        across = m.rotation("Hips")[0, :2, 0]
        across = across / max(np.linalg.norm(across), 1.0e-8)
        center = feet.mean(0)
        for i, ratio, strength in ((0, 0.25, 0.75), (lift, 0.64, 1.0)):
            aim = center + (feet[fixed] - center) * ratio
            goal([(i, a, across[a]) for a in range(2)], (aim - path[i, :2]) @ across, strength * ENTRY / 0.004)
    if closes and n >= 4 and (m.support[-2:] > 0).all():
        for i, weight in ((n - 1, 1.0), (n - 2, 0.40), (n - 3, 0.12)):
            goal([(i, 2, rate), (i - 1, 2, -rate)], -(path[i, 2] - path[i - 1, 2]) * rate, SETTLE * weight / 0.012)
    for i in range(max(1, n - round(rate * 0.075)), n) if closes else ():
        fade = max(0, 1 - (n - 1 - i) / (rate * 0.075))
        for a in range(2):
            goal([(i, a, rate), (i - 1, a, -rate)], -(path[i, a] - path[i - 1, a]) * rate, COAST / 0.021 * fade)
    matrix = sp.coo_matrix((values, (rows, cols)), shape=(len(goals), WIDTH * n)).tocsr()
    # The goals speak of the path itself, wherever the zero of the numbers is.
    ahead = np.zeros((n, WIDTH))
    ahead[:, :3] = root - path
    return matrix, np.asarray(goals, dtype=float) - matrix @ ahead.ravel()


def residual(r, span, radius, most=SOLE):
    """What the floor and the joints would like to be different, each on its own scale.

    ``most``: degrees a planted ankle may fold, for the dance or for every frame.
    """
    mx, my, mz, fx, fy, fz, pr, pl = r[:, :8].T
    twist = np.sqrt(mz**2 + 0.25) / radius
    stress = twist + np.sqrt(fx**2 + fy**2 + 0.25) - TARGET * fz
    joint = r[:, 8:]
    ankle = _soft((0.05 - most - joint[:, ::3]), 0.25) / 0.145
    turned = _soft(abs(joint[:, 1::3]) - 28.95, 0.20) / 0.125
    knee = _soft(abs(joint[:, 2::3]) - 4.65, 0.065) / 0.072
    return np.c_[
        mx / FREE,
        my / FREE,
        _soft(stress, 11.0) / 6,
        _soft(LEAST * MASS - fz, 12.0) / 14,
        _soft(fz - MOST * MASS, 14.0) / 22,
        _soft(pr - span + 0.007, 0.001) / 0.0008,
        _soft(pl - span + 0.007, 0.001) / 0.0008,
        np.c_[ankle, turned, knee] * GUARD,
        # A second, steeper barrier in the last 2.5 mm before a leg is straight.
        RESERVE * _soft(r[:, 6:8] - span + 0.0025, 0.0004) / 0.00016,
    ]


def workers():
    """Threads for the derivatives. The numbers do not depend on it."""
    return int(os.environ.get("TERPSICHORE_THREADS", "0")) or min(6, os.cpu_count() or 1)


def slopes(x, dancer, base, terms):
    """The Jacobian of ``terms(need)``: every frame only depends on the two before and after it, so 35 evaluations do.

    A pose does not depend on other frames at all. So all frames take the 7 small steps at once, and every fifth of
    these poses is put among the old ones.
    """
    n, width = x.shape
    e = terms(base)
    K = e.shape[1]
    fps, i = float(dancer.m.fps), np.arange(n)
    after, before = np.minimum(i + 1, n - 1), np.maximum(i - 1, 0)

    def pose(y):
        place, q, *rest = dancer.measure(y)
        return q, (place, *rest)

    def shifted(a):
        step = 3e-7 if a < 3 else 1e-6
        y = x.copy()
        y[:, a] += step
        q, moved = pose(y)
        later, earlier = spins(q[after], still[before], fps), spins(still[after], q[before], fps)
        columns = []
        for b in range(5):
            omega = omegas.copy()
            omega[after % 5 == b], omega[before % 5 == b] = later[after % 5 == b], earlier[before % 5 == b]
            parts = [v.copy() for v in old]
            for v, w in zip(parts, moved, strict=True):
                v[b::5] = w[b::5]
            columns.append((terms(dancer.asked(parts[0], omega, *parts[1:])) - e) / step)
        return columns

    pairs = [(a, b) for a in range(width) for b in range(5)]
    dancer.joints.freeze = True
    try:
        still, old = pose(x)
        omegas = spins(still[after], still[before], fps)
        with ThreadPoolExecutor(workers()) as pool:
            columns = [g for some in pool.map(shifted, range(width)) for g in some]
    finally:
        dancer.joints.freeze = False
    row, col, val = [], [], []
    j = np.arange(n)
    for (a, b), g in zip(pairs, columns, strict=True):
        i = (j - b + 2) // 5 * 5 + b
        ok = (i >= 0) & (i < n)
        row.append((j[ok, None] * K + np.arange(K)).ravel())
        col.append(np.repeat(i[ok] * width + a, K))
        val.append(g[ok].ravel())
    entries = (np.concatenate(val), (np.concatenate(row), np.concatenate(col)))
    return sp.coo_matrix(entries, shape=(n * K, width * n)).tocsr()


class LocalStep:
    """Damping that differs along the dance.

    A Gauss-Newton step is accepted or shortened as a whole. In a long song one difficult second then holds back
    every other second. All terms couple only frames that lie close together, so here each stretch has its own
    damping (Levenberg-Marquardt): where the cost of the surrounding second would rise, the step is damped and
    solved again; elsewhere the full step stays.
    """

    def __init__(self, n, reach):
        self.n, self.reach = n, reach
        self.box = np.ones(2 * reach + 1)
        self.damp = np.zeros(n)

    def smooth_rows(self):
        """Frame of every row of ``smoothness``."""
        n = self.n
        return np.concatenate([np.repeat(np.arange(m) + (n - m) // 2, WIDTH) for m in (n, n - 1, n - 2, n - 3)])

    def goal_rows(self, goals):
        """Frame of every row of ``ends``."""
        m = goals.tocsr()
        spans = zip(m.indptr[:-1], m.indptr[1:], strict=True)
        return np.array([m.indices[a:b].max() // WIDTH if b > a else 0 for a, b in spans], int)

    def spread(self, owner, values):
        return np.bincount(np.clip(owner, 0, self.n - 1), values, self.n)

    def around(self, v):
        return convolve1d(v, self.box, mode="constant")

    def fresh(self):
        self.damp[:] = 0.0

    def step(self, x, matrix, gradient, old, judge, tries=8, free=None):
        """Solve ``matrix d = -gradient`` with local damping. ``judge(y)``: the need, and the cost of every frame.

        ``free``: the only numbers that may change (all of them without it).

        Returns (y, its need, whether any stretch still gains or was held back), or None when nothing helps.
        """
        scale = np.median(matrix.diagonal().reshape(x.shape), axis=0)
        base = self.around(old)
        room = 0.002 * base + SMALL
        best = None
        for _ in range(tries):
            damped = (matrix + sp.diags((self.damp[:, None] * scale).ravel())).tocsc()
            if free is None:
                d = spsolve(damped, -gradient)
            else:
                d = np.zeros(x.size)
                d[free] = spsolve(damped[:, free][free], -gradient[free])
            y = x + d.reshape(x.shape)
            r, c = judge(y)
            c = np.where(np.isfinite(c), c, 1e12)
            rise = self.around(c - old)
            worse = rise > room
            score = rise[worse].sum() + c.sum()
            if best is None or score < best[3]:
                best = (y, r, c, score, worse)
            if not worse.any():
                break
            hit = maximum_filter1d(worse.astype(float), self.reach) > 0
            self.damp[hit] = np.maximum(self.damp[hit], 0.004) * 5.0
        assert best is not None  # there is always a first try
        y, r, c, _, worse = best
        if c.sum() >= old.sum() + SMALL:
            return None
        gain = self.around(old - c)
        still = (gain > 0.01 * base + SMALL) | worse | ((self.damp > 0.5) & (base > 40 * SMALL))
        self.damp[~worse] *= 0.12
        self.damp[self.damp < 1e-3] = 0.0
        return y, r, bool(still.any())


def _faces(raw):
    """The facets of the bounded cone. Two soles on one floor give many points in one plane; when Qhull cannot merge
    them it is asked again with its own remedy, a shift of the points far below a micrometre."""
    try:
        return ConvexHull(raw).equations
    except QhullError:
        return ConvexHull(raw, qhull_options="QJ1e-9 Pp").equations


def _patch(m, name, side, dx, ys, z):
    """Corners of a part of the sole in the room: four points per frame."""
    k = name + "." + side
    q = m.rotation(k)
    spots = [np.stack(np.broadcast_arrays(np.float64(x), y, z), -1) for x in (-dx, dx) for y in ys]
    return np.stack([m.point(k) + mv(q, v) for v in spots], 1)


def soles(m, who):
    """The part of the character's own soles that touches, by how far each heel has come up: four corners per foot."""
    table, ankle = who.pads, who.body.ankle_height
    cloud = []
    for i, side in enumerate(SIDES):
        roll = m.data["roll"][:, i]
        ahead, behind = (np.interp(roll, *table[k]) for k in ("ahead", "behind"))
        flat = _patch(m, "Foot", side, 0.040, (-BALL - ahead, -BALL + behind), -ankle)
        toe = _patch(m, "Toe", side, 0.038, (-ahead, np.full(len(roll), 0.002)), 0.072 - ankle)
        part = np.where((roll > table["lifted"])[:, None, None], toe, flat)
        if (back := (m.data["heeled"][:, i] > 0) & (roll < 0)).any():  # toes up: only the edge of the heel touches
            edge = table["behind"][1][0] - BALL
            heel = _patch(m, "Foot", side, 0.034, (edge - HEEL_PART, edge), -ankle)
            heel[m.support[:, i] > 0, :, 2] = 0.0
            part[back] = heel[back]
        cloud.append(part)
    cloud = np.stack(cloud, 1)
    cloud[..., 2] = np.where(abs(cloud[..., 2]) < 0.007, 0.0, cloud[..., 2])  # the first degrees of a rising heel
    return cloud


def narrower(cloud, inside):
    """The same parts of the soles with every edge moved inwards by ``inside`` metres."""
    if not inside:
        return cloud
    return cloud + inside * (unit(cloud[..., [2, 3, 0, 1], :] - cloud) + unit(cloud[..., [1, 0, 3, 2], :] - cloud))


class Cones:
    """Every force and moment the soles can press, frame by frame: facets of the exact wrench cone."""

    def __init__(self, m, who, inside=0.0):
        a = (np.arange(8) + 0.5) * np.pi / 4
        rays = np.c_[np.cos(a) * TARGET, np.sin(a) * TARGET, np.ones(8)]
        cloud, blocks = narrower(soles(m, who), inside), []
        for frame, active in enumerate(m.support):
            spots = cloud[frame, active > 0].reshape(-1, 3)
            if len(spots) < 4 or np.max(abs(spots[:, 2])) >= 1.0e-6:
                raise ValueError("a loaded sole has to touch the floor")
            spots[:, :2] -= m.data["ground"][frame]
            p, f = np.repeat(spots, 8, axis=0), np.tile(rays, (len(spots), 1))
            # The cross-section at unit vertical load is a bounded hull in five dimensions.
            planes = np.unique(_faces(np.c_[np.cross(p, f) / 0.07, f[:, :2]]).round(10), axis=0)
            planes[:, :3] /= 0.07
            blocks.append(sp.csr_matrix(planes))
        self.A = sp.block_diag(blocks, format="csr")
        self.begin = np.r_[0, np.cumsum([b.shape[0] for b in blocks])[:-1]]


class Fit:
    """``held``: frames that keep their numbers, when ``m`` is only a stretch of the dance. ``whole``: see ``ends``."""

    def __init__(self, m, who, accents, start=None, held=None, whole=(True, True)):
        self.m, self.who = m, who
        self.rate, n = float(m.fps), m.count
        self.dancer = Dancer(m, who)
        self.span = who.body.thigh + who.body.shank
        self.x = np.zeros((n, WIDTH))
        if start is None:
            self.dancer.lead(who, self.rate)
        else:
            # Go on from an earlier solution: its path is the new zero, its turns are kept.
            self.dancer.root[:] = start["root"]
            self.x[:, 3:] = start["turn"]
        self.prior = smoothness(n, self.rate, accents, m.data["level"])
        # The first, rough solve measures its goals from the path before the lead. It only shows how the trunk gives way.
        self.goals, self.aim = ends(m, m.points[:, 0] if start is None else self.dancer.root, *whole)
        self.free = None if held is None else np.flatnonzero(np.repeat(~held, WIDTH))
        self.radius, self.fold = self.levers(), allowed(m, SOLE)
        self.local = LocalStep(n, round(self.rate / 2))
        self.owners = self.local.smooth_rows(), self.local.goal_rows(self.goals)
        self.H = self.prior.T @ self.prior + self.goals.T @ self.goals
        self.bias = self.goals.T @ self.aim

    def levers(self):
        """How well the feet can turn the body (metres): little on a ball, more on a sole, much between two feet."""
        m = self.m
        ball = np.all((m.support == 0) | (m.data["roll"] > 1e-7), axis=1)
        radius = np.where(ball, 0.037, 0.069)
        a, b = (m.point("Toe." + s)[:, :2] for s in SIDES)
        share, both = m.data["right"], np.all(m.support > 0, axis=1)
        return radius + both * 2 * share * (1 - share) * norm(a - b)

    def read(self):
        """Measure again what the character needs beyond the dancer."""
        self.dancer.beyond = self.who.beyond(self.dancer.build(self.x)[0], self.dancer.spot)

    def kept(self, y):
        """Cost of every frame for moving at all, and for the goals at both ends."""
        return (
            self.local.spread(self.owners[0], (self.prior @ y.ravel()) ** 2),
            self.local.spread(self.owners[1], (self.goals @ y.ravel() - self.aim) ** 2),
        )

    def roughly(self, rounds):
        """First with one friction disc under each foot."""

        def terms(r):
            return residual(r, self.span, self.radius, self.fold)

        def judge(y):
            r = self.dancer.need(y)
            move, goal = self.kept(y)
            return r, np.sum(terms(r) ** 2, axis=1) + move + goal

        for _ in range(rounds):
            self.read()
            self.local.fresh()
            for _ in range(STEPS):
                base = self.dancer.need(self.x)
                J = slopes(self.x, self.dancer, base, terms)
                before = judge(self.x)[1]
                g = J.T @ terms(base).ravel() + self.H @ self.x.ravel() - self.bias
                found = self.local.step(self.x, self.H + J.T @ J, g, before, judge, free=self.free)
                if found is not None:
                    self.x = found[0]
                if found is None or not found[2]:
                    break

    def exactly(self, inside=0.0, stages=None):
        """Then with every facet of the real contact patches. ``inside``: from a solution that is nearly there."""
        cones = Cones(self.m, self.who, inside)
        for stages in stages or (STAGES[-2:] if inside and self.free is None else STAGES):
            self.read()
            r = self.dancer.need(self.x)
            for softness, count in stages:
                self.local.fresh()
                r = self.press(cones, r, softness, count)

    def press(self, cones, r, softness, count):
        n, x = self.m.count, self.x
        width = r.shape[1]
        columns = np.arange(n * width).reshape(n, width)
        forces, vertical = columns[:, :6].ravel(), columns[:, 5]
        one = sp.eye(n, format="csr")
        calm = (one[1:] - one[:-1]) / 116.0 * (self.rate / 60)  # the vertical force changes smoothly

        def terms(r):
            t = residual(r, self.span, self.radius, self.fold)
            t[:, 2] *= 1.0 - 0.982  # the cone now does the work of the friction disc
            return t

        def judge(y):
            q = self.dancer.need(y)
            e = np.logaddexp(cones.A @ q[:, :6].ravel() / softness, 0.0)
            move, goal = self.kept(y)
            c = np.sum(terms(q) ** 2, axis=1) + np.add.reduceat(e * e, cones.begin) + move
            c[1:] += (calm @ q[:, 5]) ** 2
            c += goal
            return q, c

        for _ in range(count):
            J = slopes(x, self.dancer, r, lambda v: np.c_[v, terms(v)])
            rows = np.arange(J.shape[0]).reshape(n, -1)
            need, soft = J[rows[:, :width].ravel()], J[rows[:, width:].ravel()]
            gap = cones.A @ r[:, :6].ravel()
            active = gap > -softness * 7.0
            scaled = gap[active] / softness
            Q = (cones.A[active] @ need[forces]).multiply(expit(scaled)[:, None] / softness).tocsr()
            E = calm @ need[vertical]
            H = self.H + soft.T @ soft + E.T @ E + Q.T @ Q
            g = (self.H @ x.ravel() - self.bias + soft.T @ terms(r).ravel() + E.T @ (calm @ r[:, 5])
                 + Q.T @ np.logaddexp(0.0, scaled))  # fmt: skip
            found = self.local.step(x, H, g, judge(x)[1], judge, free=self.free)
            if found is None:
                break
            x, r = found[0], found[1]
            if not found[2]:
                break
        self.x = x
        return r


def finish(m, who, accents, start=None, brief=False, inside=0.0):
    """The motion ``m`` in balance. Returns it, and the solution (a later call may go on from it).

    ``accents``: seconds around which the body may jerk. ``brief``: a shorter solve without the exact contact
    stage, to learn how the trunk will move. ``inside``: only the end of the exact stage, on soles that are narrower.
    """
    fit = Fit(m, who, accents, start)
    if not inside:
        fit.roughly(2 if brief else ROUNDS)
    if not brief:
        fit.exactly(inside)
    done = planted(m, fit.dancer, fit.x)
    return done, dict(root=done.points[:, 0].copy(), turn=fit.x[:, 3:].copy())


def planted(m, dancer, x):
    """The motion for the numbers in ``x``, with every foot where ``m`` has it."""
    done = dancer.build(x)[0]
    feet = [m.index[f"{k}.{s}"] for s in SIDES for k in ("Foot", "Toe")]
    off = norm(done.points[:, feet] - m.points[:, feet])
    off = np.where(np.repeat(dancer.free, 2, axis=1) > 0, 0.0, off).max(1)  # a kicked foot goes with its leg
    if off.max() > 1.0e-7 or not np.array_equal(done.support, m.support):
        at = np.flatnonzero(off > 1e-7)[:12] / float(m.fps)
        raise ValueError(f"a leg cannot reach its foot at {', '.join(f'{v:.2f}' for v in at)} s: lower the pelvis there")
    for k in (*KEPT, "free"):
        if k in m.data:
            done.data[k] = m.data[k]
    return done


def mend(m, who, accents, zero, path, frames, inside=INSIDE, anew=None):
    """The solution ``path`` with only the stretches around ``frames`` solved again; everything else stays as it is.

    A step is taken or refused for the dance as a whole, and every stretch gets the same number of them. In a long
    dance a difficult second may be left before it has settled. Alone, between frames that are held, it settles as it
    would in a short dance. ``zero``: the path from which the solve of the whole dance measured its shifts.

    ``anew``: a solution from before that solve. The stretches start from it again, with the rough stage. The solve of a
    long dance can lead a stretch to a place from which small steps do not lead out.
    """
    n, rate = m.count, float(m.fps)
    reach, near = round(MEND * rate), np.zeros(n, bool)
    for i in frames:
        near[max(0, i - reach) : i + reach + 1] = True
    root, turned = path["root"].copy(), path["turn"].copy()
    for a, b in np.flatnonzero(np.diff(np.r_[0, near.astype(int), 0])).reshape(-1, 2):
        lo, hi = max(0, a - HOLD), min(n, b + HOLD)
        piece = Motion({k: v if k in WHOLE else v[lo:hi] for k, v in m.data.items()})
        from_here = dict(root=zero[lo:hi], turn=turned[lo:hi])
        fit = Fit(piece, who, [t - lo / rate for t in accents], from_here, ~near[lo:hi], (lo == 0, hi == n))
        fit.x[:, :3] = root[lo:hi] - zero[lo:hi]
        if anew is not None:
            i = np.arange(lo, hi)
            far = np.minimum(i - a if a else np.full(hi - lo, n), b - 1 - i if b < n else np.full(hi - lo, n))
            early = np.c_[anew["root"][lo:hi] - zero[lo:hi], anew["turn"][lo:hi]]
            fit.x += ease(np.clip(far / (SEAM * rate), 0, 1))[:, None] * (early - fit.x)
            fit.roughly(ROUNDS)
        fit.exactly(inside)
        root[a:b] = (zero[lo:hi] + fit.x[:, :3])[a - lo : b - lo]
        turned[a:b] = fit.x[a - lo : b - lo, 3:]
    dancer = Dancer(m, who)
    dancer.root[:] = root
    return planted(m, dancer, np.c_[np.zeros((n, 3)), turned]), dict(root=root, turn=turned)


def supported(m, who, d, friction=FRICTION, frames=None):
    """Can the character's soles carry every frame? A test of its own: all six components, positive forces at the corners.

    ``d``: what the character needs (``biomechanics.balance``). The friction cone is an octagon inside the real one.
    ``frames``: only these, when the answer for the others is known.
    """
    frames = range(m.count) if frames is None else frames
    theta = np.arange(8) * np.pi / 4
    cone = np.column_stack((np.cos(theta), np.sin(theta), np.full(8, -friction * np.cos(np.pi / 8))))
    corners = soles(m, who)
    failed, worst = [], 0.0
    for i in frames:
        points = corners[i, m.support[i] > 0].reshape(-1, 3)
        demand = np.r_[d.force[i], d.moment[i]]
        if not len(points) or np.max(abs(points[:, 2])) > 1.0e-6:
            failed.append(int(i) + 1)
            continue
        n = len(points)
        matrix = np.vstack((np.tile(np.eye(3), (1, n)), np.cross(points[:, None, :], np.eye(3)).reshape(-1, 3).T))
        found = linprog(
            np.zeros(n * 3), A_ub=np.kron(np.eye(n), cone), b_ub=np.zeros(n * 8), A_eq=matrix, b_eq=demand,
            bounds=[(None, None), (None, None), (0, None)] * n, method="highs",
        )  # fmt: skip
        error = float(abs(matrix @ found.x - demand).max()) if found.success else np.inf
        if error > 1.0e-5:
            failed.append(int(i) + 1)
        else:
            worst = max(worst, error)
    return dict(friction=friction, checked=len(frames), failed_frames=failed, max_equation_error=worst)
