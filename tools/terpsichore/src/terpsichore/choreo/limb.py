"""An arm that has weight. The sheet says where the hand has to be and when; muscles decide the way.

Upper arm and forearm (with the hand) are two rigid links hanging on a shoulder that the dancing body carries.
Of all the ways that pass the written places, take the one along which the torques at shoulder and elbow change
least (Uno, Kawato and Suzuki 1989), with a little weight on where an elbow belongs for that place of the hand.
What the usual rules describe one by one - slower in a bend, shoulder before elbow before hand, an elbow that
swings after a turning chest, arcs instead of corners - comes out of this one sum. It is not drawn in.

An elbow is a hinge: it folds one way only, towards the front of the upper arm. To bring the forearm somewhere
else the upper arm has to turn about its own length, and that costs (viscosity of the joint). So the unknowns
are the upper arm's whole attitude and the fold of the elbow: four numbers for every frame.

Everything is computed for an arm of 0.50 m on a body of 60 kg, so that the weights checked on captured dancers
mean the same on every body. Gauss-Newton on a banded system: a whole song takes seconds.
"""

import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

G = np.array([0.0, 0.0, 9.81])
ARM = 0.50
BODY = 60.0
MASS = dict(upper=0.0263, fore=0.0150, hand=0.0058)  # share of the body (de Leva 1996, between women and men)


class Links:
    """Moments of a two-link arm of total length ARM; ``split`` is the share of the upper arm."""

    def __init__(self, split=0.545):
        mu, mf, mh = (BODY * MASS[k] for k in ("upper", "fore", "hand"))
        lu, lf = ARM * split, ARM * (1 - split)
        self.lu, self.lf = lu, lf
        low = mf + mh
        c = (mf * 0.457 * lf + mh * (lf + 0.07)) / low
        inertia = mf * (0.27 * lf) ** 2 + mf * (0.457 * lf - c) ** 2 + mh * (lf + 0.07 - c) ** 2 + mh * 0.03**2
        self.ff = low * c * c + inertia  # forearm about the elbow
        self.fe = low * c * lu  # what the elbow's acceleration does to the forearm, and the other way round
        self.fs = low * c
        self.us = mu * 0.577 * lu + low * lu
        self.uu = mu * (0.577 * lu) ** 2 + mu * (0.27 * lu) ** 2 + low * lu * lu


class Hanging:
    """Where an elbow belongs: below, outside and a little behind the line from the shoulder to the hand.

    ``sign`` is -1 for the right arm. The rule is a plain sentence, not a measurement. Against a table made from
    captured dancers it is 15 degrees off where that direction is well defined (median), and it gives up where the
    arm itself points that way: ``sure`` says how much it counts.
    """

    def __init__(self, sign, pole=(-0.5, 0.4, -0.75)):
        self.pole = np.array(pole, float) / np.linalg.norm(pole) * [-sign, 1.0, 1.0]

    def across(self, x):
        a = x / np.maximum(np.linalg.norm(x, axis=1), 1e-9)[:, None]
        return self.pole - a * (a @ self.pole)[:, None]

    def __call__(self, x):
        """Direction of the elbow, at right angles to the line to the hand. ``x``: hands in the frame of the chest."""
        e = self.across(x)
        return e / np.maximum(np.linalg.norm(e, axis=1), 1e-6)[:, None]

    def sure(self, x):
        return 0.8 * (self.across(x) ** 2).sum(1)


class Measured(Hanging):
    """The same from a table of your own captures: the mean direction of the elbow on a grid of places of the hand.

    ``start``, ``step`` and ``shape`` describe the grid in arm lengths for the left arm (x to the left, y back, z up);
    the right arm is its mirror image. ``v`` holds three numbers for every node. The length of an entry says how much
    the dancers agree: 0 where nobody has been.
    """

    def __init__(self, sign, grid):
        self.start, self.pace, self.shape = np.array(grid["start"]), grid["step"], tuple(map(int, grid["shape"]))
        self.table = np.array(grid["v"]).reshape(*self.shape, 3)
        self.mirror = np.array([sign, 1.0, 1.0])

    @staticmethod
    def check(grid):
        """Refuse a table that is not what this class reads."""
        try:
            start, step, shape, v = (np.array(grid[k], float) for k in ("start", "step", "shape", "v"))
            fits = start.shape == shape.shape == (3,) and step.shape == () and step > 0
            fits = fits and shape.min() >= 2 and not (shape % 1).any() and v.size == 3 * shape.prod()
            fits = fits and all(np.isfinite(a).all() for a in (start, step, v))
        except (KeyError, TypeError, ValueError):
            fits = False
        if not fits:
            raise ValueError("an elbow table needs start, step, shape and three numbers for every node")
        return grid

    def entry(self, x):
        p = (x * self.mirror / ARM - self.start) / self.pace
        top = np.array(self.shape) - 1
        p = np.clip(p, 0, top - 1e-6)
        i = p.astype(int)
        w = p - i
        w = w * w * (3 - 2 * w)
        out = np.zeros((len(x), 3))
        for c in np.ndindex(2, 2, 2):
            share = np.prod(np.where(c, w, 1 - w), 1)
            out += share[:, None] * self.table[tuple((i + c).T)]
        return out * self.mirror

    def across(self, x):
        a = x / np.maximum(np.linalg.norm(x, axis=1), 1e-9)[:, None]
        e = self.entry(x)
        return e - a * (e * a).sum(1)[:, None]

    def sure(self, x):
        return np.linalg.norm(self.across(x), axis=1)


def _each(M, v):
    return np.einsum("nij,nj->ni", M, v)


def _unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def cross_matrix(v):
    o = np.zeros(v.shape[:-1])
    return np.stack([
        np.stack([o, -v[..., 2], v[..., 1]], -1),
        np.stack([v[..., 2], o, -v[..., 0]], -1),
        np.stack([-v[..., 1], v[..., 0], o], -1),
    ], -2)  # fmt: skip


def second(x, h):
    """Second difference; the ends repeat their neighbour."""
    d = np.empty_like(x)
    d[1:-1] = (x[2:] - 2 * x[1:-1] + x[:-2]) / h**2
    d[0], d[-1] = d[1], d[-2]
    return d


def torques(k, base, u, f, h):
    """Torque of the shoulder and of the elbow (room axes) that carries the arm along u(t), f(t).

    ``base``: acceleration of the shoulder and gravity.
    """
    au, af = second(u, h), second(f, h)
    be = k.fs * base + k.fe * au + k.ff * af
    bs = k.us * base + k.uu * au + k.fe * af
    te = np.cross(f, be)
    return np.cross(u, bs) + te, te, bs, be


class Sum:
    """Block-banded normal equations; every residual touches a few neighbouring frames."""

    def __init__(self, n, width=4):
        self.n, self.w = n, width
        self.H = np.zeros((n, width, 4, 4))  # H[t, d] = block (t, t + d)
        self.g = np.zeros((n, 4))
        self.cost = 0.0

    def add(self, first, blocks, r):
        """Residuals r (m, k) at rows whose block j (m, k, 4) belongs to frame first + j."""
        self.cost += float((r * r).sum())
        m = len(r)
        for i, A in enumerate(blocks):
            at = first + i
            push = np.einsum("mki,mk->mi", A, r)
            if np.ndim(first):
                np.add.at(self.g, at, push)
            else:
                self.g[at : at + m] += push
            for j in range(i, len(blocks)):
                B = np.einsum("mki,mkj->mij", A, blocks[j])
                if np.ndim(first):
                    np.add.at(self.H, (at, j - i), B)
                else:
                    self.H[at : at + m, j - i] += B

    def step(self, damp):
        n, w = self.n, self.w
        band = np.zeros((4 * w, 4 * n))
        for d in range(w):
            for i in range(4):
                for j in range(4):
                    off = 4 * d + j - i
                    if off < 0:
                        continue
                    col = np.arange(n - d) * 4 + i
                    band[off, col] = self.H[: n - d, d, i, j]
        band[0] += damp + 1e-9
        return -solveh_banded(band, self.g.reshape(-1), lower=True, check_finite=False).reshape(n, 4)


def attitude(u, f, law, x):
    """A first guess from two directions: the upper arm's frame (along it, where the elbow folds to, its hinge) and the fold."""
    c = np.clip((u * f).sum(1), -1, 1)
    side = f - u * c[:, None]
    size = np.linalg.norm(side, axis=1)
    e = -law(x)  # the elbow lies towards the law's direction, so the forearm folds away from it
    e = e - u * (e * u).sum(1)[:, None]
    e /= np.maximum(np.linalg.norm(e, axis=1), 1e-6)[:, None]
    s = np.clip((size - 0.10) / 0.35, 0, 1)
    s = (s * s * (3 - 2 * s))[:, None]
    w = s * side / np.maximum(size, 1e-6)[:, None] + (1 - s) * e
    w = w - u * (w * u).sum(1)[:, None]
    w /= np.maximum(np.linalg.norm(w, axis=1), 1e-6)[:, None]
    return np.stack([u, w, np.cross(u, w)], -1), np.arccos(c)


def between(A, B):
    """Rotation vectors from A to B in A's axes, and how they change with a small turn of A and of B in their own axes."""
    p = Rotation.from_matrix(A.swapaxes(1, 2) @ B).as_rotvec()
    K = cross_matrix(p)
    one = np.eye(3)[None]
    return p, -(one - 0.5 * K + K @ K / 12), one + 0.5 * K + K @ K / 12


def _padded(M):
    """The three turns of the upper arm, and nothing for the fold."""
    return np.concatenate([M, np.zeros((len(M), 3, 1))], -1)


def solve(u, f, base, chest, h, split, weights, place, elbow, rest=None, bend=(5.0, 128.0), rounds=30):
    """Directions (room axes) of upper arm and forearm with the least change of torque, and the upper arm's whole attitude.

    base     acceleration of the shoulder joint and gravity, for an arm of 0.50 m (n, 3)
    chest    rotation of the chest (n, 3, 3): torques are counted in its axes, places are given in it
    h        seconds of one frame;  split  share of the upper arm in the length of the arm
    weights  ds, de (Nm/s): scale of the change of torque per ``unit`` seconds;
             twist, swing, fold (Nm s/rad): viscosity of the joints
    place    (frames, points (chest axes, metres of a 0.50 m arm), sigma in metres): where the wrist has to be
    elbow    (law, sigma in radians (n,), written (n, 3)): where the elbow belongs. A written direction counts beside
             the law's by its length (0: only the law)
    rest     (frames, metres per second, radians per second): between these frames and the next neither the wrist
             moves against the chest nor do the joints turn
    """
    k = Links(split)
    n = len(u)
    q = np.sqrt(h / weights["unit"])
    Ct = chest.swapaxes(1, 2)
    u, f = _unit(u), _unit(f)
    lo, hi = np.radians(bend[0]), np.radians(bend[1])
    at, goal, sigma = place
    sigma = np.broadcast_to(np.asarray(sigma, float).reshape(len(at), -1), (len(at), 3))
    law, loose, written = elbow
    H, a = attitude(_each(Ct, u), _each(Ct, f), law, _each(Ct, k.lu * u + k.lf * f))
    a = np.clip(a, lo, hi)
    k2 = 1 / h**2

    def evaluate(H, a):
        S = Sum(n)
        A = chest @ H  # in the room
        fb = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
        u, f = A[:, :, 0], _each(A, fb)
        U = np.zeros((n, 3, 4))
        U[:, :, :3] = -A @ cross_matrix(np.array([[1.0, 0, 0]]))
        V = np.zeros((n, 3, 4))
        V[:, :, :3] = -A @ cross_matrix(fb)
        V[:, :, 3] = _each(A, np.stack([-np.sin(a), np.cos(a), 0 * a], -1))
        ts, te, bs, be = torques(k, base, u, f, h)
        inner = slice(1, n - 1)
        cs, ce = Ct @ cross_matrix(u), Ct @ cross_matrix(f)
        Js, Je = [], []
        for i, c in enumerate((1.0, -2.0, 1.0)):  # the frames before, at and after a second difference
            s = slice(i, n - 2 + i)
            upper, lower = k.uu * cs[inner] + k.fe * ce[inner], k.fe * cs[inner] + k.ff * ce[inner]
            Js.append(c * k2 * (upper @ U[s] + lower @ V[s]))
            Je.append(c * k2 * ce[inner] @ (k.fe * U[s] + k.ff * V[s]))
        Js[1] = Js[1] - Ct[inner] @ (cross_matrix(bs[inner]) @ U[inner] + cross_matrix(be[inner]) @ V[inner])
        Je[1] = Je[1] - Ct[inner] @ cross_matrix(be[inner]) @ V[inner]
        cts, cte = (_each(Ct, v)[inner] for v in (ts, te))
        for J, c, name in ((Js, cts, "ds"), (Je, cte, "de")):
            w = q / (h * weights[name])
            change = -J[0][:-1], J[0][1:] - J[1][:-1], J[1][1:] - J[2][:-1], J[2][1:]
            S.add(0, [v * w for v in change], (c[1:] - c[:-1]) * w)
        # Viscosity: the change of the joints' own speeds.
        p, Pa, Pb = between(H[:-1], H[1:])
        w = np.array([weights["twist"], weights["swing"], weights["swing"]]) * k2 * q / weights["ds"]
        blocks = [_padded(M * w[None, :, None]) for M in (-Pa[:-1], Pa[1:] - Pb[:-1], Pb[1:])]
        S.add(0, blocks, (p[1:] - p[:-1]) * w)
        w = weights["fold"] * k2 * q / weights["de"]
        one = np.zeros((n - 2, 1, 4))
        one[:, 0, 3] = w
        S.add(0, [one, -2 * one, one], ((a[2:] - 2 * a[1:-1] + a[:-2]) * w)[:, None])
        # The hand.
        x = _each(Ct, k.lu * u + k.lf * f)
        Jx = Ct @ (k.lu * U + k.lf * V)
        S.add(at, [Jx[at] / sigma[:, :, None]], (x[at] - goal) / sigma)
        if rest is not None and len(rest[0]):
            t0, slow, calm = rest
            w = q / (h * np.broadcast_to(slow, len(t0)))[:, None]
            S.add(t0, [-Jx[t0] * w[:, :, None], Jx[t0 + 1] * w[:, :, None]], (x[t0 + 1] - x[t0]) * w)
            w = q / (h * calm)
            S.add(t0, [_padded(M[t0] * w) for M in (Pa, Pb)], p[t0] * w)
        # The elbow: how far the way it folds is turned away from where it belongs.
        size = np.linalg.norm(written, axis=1)[:, None]
        e = (1 - size) * -law(x) - written
        e = e - H[:, :, 0] * (e * H[:, :, 0]).sum(1)[:, None]
        off = np.arctan2(-(e * H[:, :, 2]).sum(1), (e * H[:, :, 1]).sum(1))
        w = q / loose
        J = np.zeros((n, 1, 4))
        J[:, 0, 0] = w
        S.add(0, [J], (off * w)[:, None])
        for over, sign in ((lo - a, -1.0), (a - hi, 1.0)):
            J = np.zeros((n, 1, 4))
            J[:, 0, 3] = sign * (over > 0) / 0.03 * q
            S.add(0, [J], (np.maximum(over, 0) / 0.03 * q)[:, None])
        return S, u, f

    S, u, f = evaluate(H, a)
    damp = 1e-2
    diagonal = [0, 1, 2, 3]
    for _ in range(rounds):
        d = S.step(damp * np.median(np.abs(S.H[:, 0, diagonal, diagonal])))
        d *= np.minimum(1, 0.4 / np.maximum(np.abs(d).max(1), 1e-9))[:, None]
        new = H @ Rotation.from_rotvec(d[:, :3]).as_matrix(), a + d[:, 3]
        T, *way = evaluate(*new)
        if T.cost < S.cost:
            gain = (S.cost - T.cost) / S.cost
            (H, a), S, (u, f) = new, T, way
            damp = max(damp / 5, 1e-9)
            if gain < 1e-5 or abs(d).max() < 1e-4:
                break
        else:
            damp = max(damp * 8, 1e-6)
            if damp > 1e4:
                break
    return u, f, H
