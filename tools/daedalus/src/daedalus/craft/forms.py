"""Shapes read from a sheet: stacked rings, sleeves, pleats, frills, rods and hand-made distance fields.

Points are (across, back, row) in sheet pixels: across grows to the character's left, back grows away from the
viewer, row grows downwards. Grids have rows from top to bottom and columns from left to right as seen from outside.
"""

import numpy as np
from scipy.interpolate import CubicSpline, LinearNDInterpolator, PchipInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import KDTree

from ..layers import coverage
from .curves import resample, smin, smoothstep, unit
from .pieces import Piece, grid_normals, quads, upright, volume


class Rings:
    """Closed rings stacked from top to bottom, read from three views.

    rows: (half width, front, back, widest, front power, back power, front row, side row, back row). front, back
    and widest are depths. A power of 2 is an ellipse, larger is squarer. The three rows let a hem or a neckline
    dip in front or behind. Angle 0 faces the viewer and +90 the character's left. s counts table rows and may be
    a fraction. warp(points, angle, s) adds what a table cannot say, such as a chest or slack cloth.
    """

    def __init__(self, rows, warp=None, *, dip=1.6):
        self.r = np.array(rows, float)
        self.top = len(self.r) - 1
        self.f, self.warp, self.dip, self._near = PchipInterpolator(np.arange(len(self.r)), self.r), warp, dip, {}

    def __call__(self, angle, s, lift=0.0):
        """Points on the surface, lifted outwards by pixels. Layers on the same table keep their order."""
        angle, s = np.broadcast_arrays(np.asarray(angle, float), np.asarray(s, float))
        p = self.raw(angle, s)
        if np.any(lift):
            e = 0.02
            du = self.raw(angle + 1.0, s) - self.raw(angle - 1.0, s)
            dv = self.raw(angle, np.minimum(s + e, self.top)) - self.raw(angle, np.maximum(s - e, 0))
            p = p + upright(unit(np.cross(upright(dv), upright(du)))) * np.asarray(lift, float)[..., None]
        return p

    def raw(self, angle, s):
        a, tf, tb, tc, nf, nb, yf, ys, yb = np.moveaxis(self.f(np.clip(s, 0, self.top)), -1, 0)
        q = np.radians(angle)
        c, sn = np.cos(q), np.sin(q)
        n = np.where(c > 0, nf, nb)
        x = a * np.sign(sn) * np.abs(sn) ** (2 / n)
        t = tc - np.sign(c) * np.where(c > 0, tc - tf, tb - tc) * np.abs(c) ** (2 / n)
        y = ys + (np.where(c > 0, yf, yb) - ys) * np.abs(c) ** self.dip
        p = np.stack([x, t, y], axis=-1)
        return self.warp(p, angle, s) if self.warp else p

    def grid(self, columns, rows, s0=0.0, s1=None, start=-180.0):
        """Angles, table positions and a (rows, columns, 3) ring grid that starts at the back."""
        angle = start + 360.0 * np.arange(columns) / columns
        s = np.linspace(s0, self.top if s1 is None else s1, rows)
        return angle, s, self(angle[None], s[:, None])

    def near(self, view="front"):
        """A function from (across, row) seen from the front or back to (angle, s). Outside it returns NaN."""
        if view not in self._near:
            angle = np.linspace(-94, 94, 189) + (0 if view == "front" else 180)
            a, s = np.meshgrid(angle, np.linspace(0, self.top, 40 * self.top + 1))
            p = self.raw(a, s)
            self._near[view] = LinearNDInterpolator(
                p[..., [0, 2]].reshape(-1, 2), np.stack([a, s], -1).reshape(-1, 2)
            )
        return self._near[view]

    def drawn(self, points):
        """(angle, s) of (across, row) points of the front view. Points beside the outline take the nearest place."""
        points = np.asarray(points, float)
        k = self.near()(points)
        bad = np.isnan(k[:, 0])
        if bad.any():
            a, s = np.meshgrid(np.linspace(-92, 92, 185), np.linspace(0, self.top, 300))
            _, i = KDTree(self.raw(a, s)[..., [0, 2]].reshape(-1, 2), leafsize=16).query(points[bad])
            k[bad] = np.stack([a.ravel()[i], s.ravel()[i]], axis=1)
        return k

    def tree(self):
        """A search tree over the surface, and the (angle, s) of its points."""
        if "tree" not in self._near:
            a, s = np.meshgrid(np.arange(-180, 180, 1.0), np.linspace(0, self.top, 30 * self.top + 1))
            self._near["tree"] = (
                KDTree(self.raw(a, s).reshape(-1, 3), leafsize=16),
                np.stack([a, s], axis=-1).reshape(-1, 2),
            )
        return self._near["tree"]

    def at_row(self, angle, row):
        """The table position where the surface reaches a sheet row at an angle."""
        angle, row = np.broadcast_arrays(np.asarray(angle, float), np.asarray(row, float))
        s = np.linspace(0, self.top, 121)
        y = self.raw(angle.ravel()[:, None], s[None])[..., 2]
        return np.array([np.interp(q, a, s) for q, a in zip(row.ravel(), y, strict=True)]).reshape(angle.shape)


def seam(surface, points, n=1200):
    """A line on a surface through (angle, s) points. Returns `line(count)`, evenly spaced, and its true length."""
    points = np.asarray(points, float)

    def along(q):
        p = surface(q[:, 0], q[:, 1])
        return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]

    d = along(points)
    q = PchipInterpolator(d / d[-1], points)(np.linspace(0, 1, n))
    e = along(q)

    def line(count):
        s = np.linspace(0, e[-1], count)
        return np.stack([np.interp(s, e, q[:, i]) for i in range(2)], axis=1)

    return line, e[-1]


def strip(surface, inner, outer, lift, columns=260, rows=7, *, scallop=0.0, period=6.4, puff=0.5):
    """A band between two `seam` lines that follows a surface, such as a lapel. scallop bites waves into its edge."""
    (fi, _), (fo, length) = inner, outer
    a, b = fi(columns), fo(columns)
    w = np.linalg.norm(surface(b[:, 0], b[:, 1]) - surface(a[:, 0], a[:, 1]), axis=1)
    if scallop:
        s = np.linspace(0, length, columns)
        k = scallop * (1 - np.abs(np.sin(np.pi * s / period)) ** 0.8) * smoothstep(6, 14, w)
        b = b + (a - b) * (k / np.maximum(w, 1e-3))[:, None]
    v = np.linspace(0, 1, rows)[:, None]
    angle = a[None, :, 0] + (b[:, 0] - a[:, 0])[None] * v
    s = a[None, :, 1] + (b[:, 1] - a[:, 1])[None] * v
    p = surface(angle, s, lift + puff * np.sin(np.pi * v))
    out = surface(angle, s, 1.0) - surface(angle, s)
    return p if (grid_normals(p) * out).sum(-1).mean() > 0 else p[:, ::-1]


# Pleats, sleeves, frills


def pleats(valleys, half=1.55, inside=(0.06, 0.2, 0.4, 0.6, 0.8, 0.94)):
    """Columns for a pleated ring, crowded beside every valley so that creases stay crisp.

    valleys are angles in rising order. Returns for each column its angle, 1 in a valley or 0 on a face, the
    position across the face, and the number of the face.
    """
    out, e = [], np.r_[valleys[-1] - 360, valleys]
    for k, (a, b) in enumerate(zip(e[:-1], e[1:], strict=True)):
        g = half
        out += [(a, 1.0, 0.0, k), (a + 0.62 * g, 1.0, 0.0, k), (a + g, 0.0, 0.0, k)]
        out += [(a + g + (b - a - 2 * g) * f, 0.0, f, k) for f in inside]
        out += [(b - g, 0.0, 1.0, k), (b - 0.62 * g, 1.0, 1.0, k)]
    return tuple(np.array(out, float).T)


def pleat_lift(valley, position, amount, deep=6.4, crown=1.5):
    """How far each column moves outwards: valleys sink, faces bulge a little. amount grows from waist to hem."""
    return amount * (-deep * valley + crown * (1 - valley) * np.sin(np.pi * np.clip(position, 0, 1)) ** 0.7)


class Sleeve:
    """A tube read as two lines of one view. Its depth comes from another.

    rows: (outer across, outer row, inner across, inner row, depth of the middle, half depth) from the shoulder
    down. Angle 0 is the outer line, 90 the back and -90 the front. d is the length along the middle. tilt is
    (how far the back of the end hangs lower, the share of the length where that starts). slack(angle in radians,
    d) moves the cloth outwards; waves with different counts along and around keep a sleeve from looking like a pipe.
    """

    def __init__(self, rows, tilt=(0.0, 0.62), slack=None):
        r = np.asarray(rows, float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(0.5 * (r[:, :2] + r[:, 2:4]), axis=0), axis=1))]
        self.at, self.length, self.tilt, self.slack = PchipInterpolator(d, r), float(d[-1]), tilt, slack

    def _down(self, across, d):
        """The sheet direction that is square to `across` and runs down the arm, hanging or raised."""
        a, b = (self.at(np.clip(d + e * self.length, 0, self.length)) for e in (-0.005, 0.005))
        way = (b - a)[..., 0:2] + (b - a)[..., 2:4]
        down = np.stack([-across[..., 1], across[..., 0]], axis=-1)
        return down * np.where((down * way).sum(-1, keepdims=True) < 0, -1.0, 1.0)

    def __call__(self, angle, d, side=1, lift=0.0):
        """side=-1 mirrors the sleeve; reverse its columns as well."""
        angle, d, lift = np.broadcast_arrays(*(np.asarray(q, float) for q in (angle, d, lift)))
        q, a = self.at(np.clip(d, 0, self.length)), np.radians(angle)
        c, h = 0.5 * (q[..., 0:2] + q[..., 2:4]), 0.5 * (q[..., 0:2] - q[..., 2:4])
        hl = np.linalg.norm(h, axis=-1, keepdims=True)
        h = h * (1 + lift[..., None] / np.maximum(hl, 1))
        xy = c + h * np.cos(a)[..., None]
        t = q[..., 4] + (q[..., 5] + lift) * np.sin(a)
        size = np.linalg.norm(h, axis=-1, keepdims=True)
        down = self._down(h, d) / size
        k = self.tilt[0] * np.sin(a) * smoothstep(self.tilt[1] * self.length, self.length, d)
        w = self.slack(a, d) if self.slack else np.zeros(d.shape)
        xy = xy + down * k[..., None] + (h / size) * (w * np.cos(a))[..., None]
        return np.stack([side * xy[..., 0], t + w * np.sin(a), xy[..., 1]], axis=-1)

    def cuff(
        self, angle, k, length, side=1, *, inside=7.0, waves=11, scallop=3.6, cut=3.4, wide=((0, -2.4), (0.22, -1.3), (1, 2.6)),
        flutter=1.5, lean=0.075,
    ):  # fmt: skip
        """A lace ring that comes out of the end. k is 0 inside the sleeve and 1 at the scalloped edge.

        wide gives (k, pixels beyond the sleeve's radius). flutter waves the edge, lean moves it back.
        """
        angle, k = np.broadcast_arrays(np.asarray(angle, float), np.asarray(k, float))
        a, q = np.radians(angle), self.at(self.length)
        c, h = 0.5 * (q[0:2] + q[2:4]), 0.5 * (q[0:2] - q[2:4])
        hl = np.linalg.norm(h)
        u = h / hl
        down = self._down(u, self.length)
        edge = np.abs(np.sin(waves * a / 2 + 0.3)) ** 0.75
        far = -inside + k * (length + inside - cut + scallop * edge)
        r = np.interp(k, *np.array(wide, float).T) + flutter * k**2 * np.sin(5 * a + 0.6)
        xy = c + u * ((hl + r) * np.cos(a))[..., None] + down * (far + self.tilt[0] * np.sin(a))[..., None]
        t = q[4] + (q[5] + r) * np.sin(a) + lean * far
        return np.stack([side * xy[..., 0], t, xy[..., 1]], axis=-1)


def gather(k, waves):
    """The phase of gathered folds along 0..1. Their spacing is a little uneven."""
    k = np.asarray(k, float)
    return (
        2
        * np.pi
        * (waves * k + 0.16 * np.sin(2 * np.pi * 2.3 * k + 0.7) + 0.10 * np.sin(2 * np.pi * 4.1 * k + 2.0))
    )


def frill(
    edge, k, w, hang, length, waves, *, deep=3.5, sideways=1.95, drop=3.0, rise=1.4, tuck=(0.7, 0.35, 0.09)
):  # fmt: skip
    """Cloth gathered along an edge. The folds also swing sideways, like an omega, so each one covers the next.

    edge(k) gives the sewn points for k in 0..1, hang the direction of fall and length its reach at every k. w is
    0 at the edge and 1 at the hem. drop lengthens the crests, rise lifts the hem. tuck hides the first rows
    under the cloth above, or two edges with different columns make a jagged gap.
    """
    k, w = np.broadcast_arrays(np.asarray(k, float), np.asarray(w, float))
    e, d, ph = np.sin(np.pi * k) ** 0.6, unit(hang), gather(k, waves)
    t = unit(edge(np.clip(k + 0.004, 0, 1)) - edge(np.clip(k - 0.004, 0, 1)))
    n = unit(np.cross(t, d))
    a = w**1.05 * (0.25 + 0.75 * e) * (1 + 0.20 * np.sin(2 * np.pi * 2.6 * k + 1))
    p = (
        edge(k)
        + d * (length * w + drop * w**1.5 * e * np.sin(ph) ** 3)[..., None]
        + n * (deep * a * np.sin(ph) + rise * w * e)[..., None]
        - t * (sideways * a * np.sin(2 * ph + 0.30))[..., None]
    )
    return p - (tuck[0] * d + tuck[1] * n) * np.clip(1 - w / tuck[2], 0, 1)[..., None]


# Rods and distance fields. All distances are negative inside


def cone(p, a, b, ra, rb):
    """A round bar whose radius changes from ra at a to rb at b."""
    ab = b - a
    k = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - k[..., None] * ab, axis=-1) - (ra + (rb - ra) * k)


def limb(p, joints, radii, n=15):
    """Bars along a smooth curve through the joints. Straight bars between joints show corners in the outline."""
    j = np.asarray(joints, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(j, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    c, r = CubicSpline(d, j, bc_type="natural")(s), PchipInterpolator(d, radii)(s)
    out = np.full(p.shape[:-1], 1e3)
    for a, b, ra, rb in zip(c[:-1], c[1:], r[:-1], r[1:], strict=True):
        out = np.minimum(out, cone(p, a, b, ra, rb))
    return out


def rod(p, centres, radii, n=420):
    """A limb that is wider from the front than from the side. radii are (half width, half depth) at the centres."""
    c = np.asarray(centres, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    e = np.linspace(0, s[-1], n)
    line, w = CubicSpline(s, c, bc_type="natural")(e), PchipInterpolator(s, radii)(e)
    t = np.gradient(line, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    i = KDTree(line, leafsize=16).query(p.reshape(-1, 3), workers=-1)[1]
    q = p.reshape(-1, 3) - line[i]
    along = (q * t[i]).sum(-1)
    q = q - np.where((i > 0) & (i < n - 1), along, 0)[:, None] * t[i]
    deep = q[:, 1]
    wide = np.sqrt(np.maximum((q**2).sum(-1) - deep**2, 0))
    r = np.sqrt((wide / w[i, 0]) ** 2 + (deep / w[i, 1]) ** 2 + 1e-9)
    return ((r - 1) * w[i].min(axis=1)).reshape(p.shape[:-1])


class Hand:
    """A hand as a field, negative inside: a flat palm that widens towards the knuckles, and fingers bent joint by joint.

    axes    unit vectors towards the fingertips, towards the thumb, and out of the back of the hand
    palm    rows (along, half width, half thickness, shift to the thumb, rise to the back), wrist to knuckles
    fingers {name: (base, bends, lengths, radii, splay)}. Bends are degrees that add up from joint to joint, and
            radii has one value more than bends. A relaxed hand bends more and more towards the little finger.
    thumb   (points, radii)

    All points are pixels from the wrist in the hand's own axes. chain() also gives the joints for the skeleton.
    """

    def __init__(self, wrist, axes, palm, fingers, thumb, *, power=2.6, web=1.7, root=4.2):
        self.wrist, self.axes = np.asarray(wrist, float), np.asarray(axes, float)
        self.palm, self.power, self.web, self.root = np.asarray(palm, float), power, web, root
        self.fingers, self.thumb = dict(fingers), (np.asarray(thumb[0], float), thumb[1])

    def local(self, p):
        q = p - self.wrist
        return np.stack([q @ a for a in self.axes], axis=-1)

    def world(self, q):
        return self.wrist + np.asarray(q, float) @ self.axes

    def chain(self, name):
        """The joints of one finger in the hand's own axes, and its radii."""
        if name == "thumb":
            return self.thumb
        base, bends, lengths, radii, splay = self.fingers[name]
        points, turn = [np.array(base, float)], 0.0
        for bend, length in zip(bends, lengths, strict=True):
            turn += np.radians(bend)
            step = np.array([np.cos(turn), np.sin(np.radians(splay)), -np.sin(turn)])
            points.append(points[-1] + length * step)
        return np.array(points), radii

    def __call__(self, p, arm=None, soft=6.0):
        """The hand at p, joined to the distance of the arm if it is given."""
        q = self.local(p)
        d, r, n = np.moveaxis(q, -1, 0)
        wide, thick, shift, rise = (np.interp(d, self.palm[:, 0], column) for column in self.palm.T[1:])
        past = np.maximum(np.maximum(self.palm[0, 0] - 1.0 - d, d - self.palm[-1, 0] - 0.5), 0)
        e = self.power
        g = ((np.abs((r - shift) / wide) ** e + np.abs((n - rise) / thick) ** e + 1e-9) ** (1 / e) - 1) * thick
        out = np.sqrt(np.maximum(g, 0) ** 2 + past**2) + np.minimum(g, 0)
        out = out if arm is None else smin(arm, out, soft)
        out = smin(out, limb(q, *self.thumb), self.root)
        for name in self.fingers:
            out = smin(out, limb(q, *self.chain(name)), self.web)
        return out


def shoot(field, centres, across, away, angles, reach=70.0, step=2.0, rounds=26):
    """A clean (rows, columns, 3) grid on a distance field, by rays from a centre line. Returns it with the radii.

    Rays go along cos(angle) * across + sin(angle) * away and stop at the first exit, so a bent tube never picks
    up its own far side. Every ray has to come out within reach.
    """
    a = np.radians(angles)
    d = np.cos(a)[None, :, None] * across[:, None] + np.sin(a)[None, :, None] * away[:, None]
    size = d.shape[:2]

    def inside(r):
        return field(*np.moveaxis(centres[:, None] + r[..., None] * d, -1, 0))

    hit, done = np.full(size, 0.3), np.zeros(size, bool)
    for q in np.arange(0.0, reach + step, step):
        new = (~done) & (inside(np.full(size, q)) > 0)
        hit[new], done[new] = max(q - step, 0.0), True
    if not done.all():
        raise ValueError(f"{(~done).sum()} of {done.size} rays are still inside after {reach}: give a larger reach")
    lo, hi = hit, hit + step
    for _ in range(rounds):
        m = 0.5 * (lo + hi)
        within = inside(m) < 0
        lo, hi = np.where(within, m, lo), np.where(within, hi, m)
    r = 0.5 * (lo + hi)
    return centres[:, None] + r[..., None] * d, r


# Laying one thing on another


class Facing:
    """The depth of the first surface that the front view meets. Eyes, brows and a fringe are laid on it.

    field(across, depth, row) is negative inside. across and rows are (first, last) and depths runs from in front
    of the face to behind it, which is also the answer where nothing is met.
    """

    def __init__(self, field, across, rows, depths, *, step=0.5, stride=2.0, rounds=16):
        self.x, self.y = np.arange(across[0], across[1] + step, step), np.arange(rows[0], rows[1] + step, step)
        x, y = np.meshgrid(self.x, self.y, indexing="ij")
        t, free = np.full(x.shape, float(depths[1])), np.ones(x.shape, bool)
        for s in np.arange(*depths, stride):
            i = np.nonzero(free)
            hit = field(x[i], np.full(len(i[0]), s), y[i]) < 0
            j = i[0][hit], i[1][hit]
            t[j], free[j] = s, False
        lo, hi = t - stride, t
        for _ in range(rounds):
            m = 0.5 * (lo + hi)
            inside = field(x, m, y) < 0
            lo, hi = np.where(inside, lo, m), np.where(inside, m, hi)
        self.t, self.step = hi, step

    def __call__(self, across, row):
        x, y = np.broadcast_arrays(np.asarray(across, float), np.asarray(row, float))
        at = [(x.ravel() - self.x[0]) / self.step, (y.ravel() - self.y[0]) / self.step]
        return map_coordinates(self.t, at, order=1, mode="nearest").reshape(x.shape)


class Under:
    """The depth of a dense cloud of surface points at an (across, row) seen from the front or the back."""

    def __init__(self, points, view="front"):
        v, toward = np.asarray(points, float), 1 if view == "front" else -1
        i, j = np.round(v[:, 2]).astype(int), np.round(v[:, 0]).astype(int)
        i0, j0 = i.min(), j.min()
        z = np.full((i.max() - i0 + 1, j.max() - j0 + 1), np.nan)
        order = np.argsort(-toward * v[:, 1], kind="stable")  # the nearest point is written last
        z[i[order] - i0, j[order] - j0] = v[order, 1]
        row, column = np.nonzero(np.isfinite(z))
        q = np.c_[column + j0, row + i0].astype(float)
        self.z, self.f, self.k = z[row, column], LinearNDInterpolator(q, z[row, column]), KDTree(q, leafsize=16)

    def __call__(self, across, row):
        q = np.stack(np.broadcast_arrays(np.asarray(across, float), np.asarray(row, float)), -1)
        r = self.f(q)
        return np.where(np.isnan(r), self.z[self.k.query(np.where(np.isfinite(q), q, 0))[1]], r)


def flank(grid, n=400):
    """How far out the left side of a head reaches at (back, row). grid is its (rows, columns, 3) rings.

    For a head that is a distance field, `Facing` does the same with across and back exchanged.
    """
    backs, table = np.linspace(grid[..., 1].min(), grid[..., 1].max(), n), np.empty((len(grid), n))
    for line, ring in zip(table, grid, strict=True):
        q = ring[ring[:, 0] >= -1e-6]
        line[:] = np.interp(backs, *q[np.argsort(q[:, 1]), 1::-1].T)
    rows = grid[..., 2].mean(axis=1)

    def out(back, row):
        i, j = np.interp(row, rows, np.arange(len(rows))), np.interp(back, backs, np.arange(n))
        i, j = np.broadcast_arrays(i, j)
        return map_coordinates(table, [i.ravel(), j.ravel()], order=1).reshape(i.shape)

    return out


def ear(outline, hole, skin, box, *, side=1, turn=30.0, rim=0.03, groove=0.025, bowl=0.06, thick=0.035, around=144):
    """An ear: rings from the hole to the drawn outline, bent into a rim, a groove, a ridge and a bowl.

    outline  closed (back, row) points read in the profile; hole is the (back, row) of the deepest place
    skin     skin(back, row) tells how far out the head reaches there, as `flank`
    box      (left, top, right, bottom) in (back, row) of its picture, painted as `pen.Field.over(box, ...)`
    turn     degrees by which it leaves the head towards the back
    rim, groove, bowl, thick   heights as shares of the ear's height
    """
    edge, hole = resample(outline, around, closed=True), np.asarray(hole, float)
    s = np.r_[np.linspace(0, 0.8, 17), 0.86, 0.91, 0.95, 0.98, 1.0][:, None]
    p = hole + s[..., None] * (edge - hole)
    front, wide, tall = edge[:, 0].min(), np.ptp(edge[:, 0]), np.ptp(edge[:, 1])
    free = smoothstep(front + 0.1 * wide, front + 0.5 * wide, edge[:, 0])  # the front edge runs into the cheek

    def fold(at, width):
        return free * np.exp(-(((s - at) / width) ** 2))

    root = skin(front + 0.1 * wide, p[..., 1])
    flat = 0.6 * np.median(root) + 0.4 * root + np.tan(np.radians(turn)) * (p[..., 0] - front) - 0.03 * tall
    relief = rim * fold(0.92, 0.065) - groove * fold(0.76, 0.07) + 0.5 * rim * fold(0.62, 0.07)
    top = flat + tall * (relief - bowl * np.exp(-((s / 0.35) ** 2)))
    below = np.minimum(flat, top) - tall * thick * np.interp(s, [0, 0.9, 1], [1, 1, 0.35])
    points = np.concatenate([np.dstack([side * top, p]), np.dstack([side * below, p])[::-1]])
    at = np.concatenate([p, np.repeat(p[-3:-2], len(s), axis=0)]).reshape(-1, 2)  # the back is as plain as the rim
    faces = quads(2 * len(s), around, ring=True)
    points = points.reshape(-1, 3)
    if volume(points, faces) < 0:
        faces = faces[:, ::-1]
    uv = np.stack([(at[:, 0] - box[0]) / (box[2] - box[0]), 1 - (at[:, 1] - box[1]) / (box[3] - box[1])], axis=-1)
    return Piece(points, faces, uv[faces])


def push_out(points, surfaces, gap, reach=9.0):
    """Move points that lie closer than gap to any surface outwards along it. Others stay.

    surfaces are (tree, points, normals). Two edges joined by straight lines sink into a round shoulder; this
    lifts the cloth between them.
    """
    q, gap = points.reshape(-1, 3).copy(), np.broadcast_to(gap, points.shape[:-1]).ravel()
    for tree, at, n in surfaces:
        d, i = tree.query(q, k=6)
        w = 1 / np.maximum(d, 0.3) ** 2
        w = (w / w.sum(1, keepdims=True))[..., None]
        s = (((q[:, None] - at[i]) * n[i]).sum(-1, keepdims=True) * w).sum((1, 2))
        m = unit((n[i] * w).sum(1))
        x = np.where(d[:, 0] < reach, gap - s, -9)
        q = q + m * np.where(x > 0.5, x, np.where(x > -0.5, (x + 0.5) ** 2 / 2, 0))[:, None]
    return q.reshape(points.shape)


def relief_patch(
    mask,
    box,
    surface_fn,
    *,
    thick=1.8,
    lift=0.6,
    bevel=0.35,
    step=2.0,
    view="front",
    threshold=128,
):
    """Project a 2D layer mask onto any 3D craft surface as a closed, beveled, outward-facing 3D relief Piece.

    mask        2D boolean/uint8 array, or a PIL Image with alpha or in greyscale (a shoulder crest, a collar)
    box         (x0, y0, x1, y1) sheet coordinates `(across, row)` that `mask` spans
    surface_fn  callable `(across, row) -> back` giving the underlying surface depth (e.g. `Under(...)` or `Envelope`)
    thick       relief thickness along the local outward surface normal (sheet pixels)
    lift        base clearance above `surface_fn` so the patch never z-fights the underlying garment or skin
    bevel       edge chamfer share in [0, 1] rounding the perimeter into the raised face
    step        sampling grid spacing in sheet pixels
    view        'front' lifts toward -back; 'back' lifts toward +back
    """
    if thick <= 0 or step <= 0 or not (0.0 <= bevel <= 1.0) or view not in ("front", "back"):
        raise ValueError(
            "relief_patch requires positive thick/step, bevel in [0, 1], and view in ('front', 'back')"
        )
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (x0 < x1 and y0 < y1):
        raise ValueError("relief_patch requires box (x0 < x1, y0 < y1)")
    m = coverage(mask, threshold)
    if not m.any():
        raise ValueError("relief_patch found no foreground pixels in mask")

    mh, mw = m.shape
    # Signed distance field in sheet pixels (positive inside mask, negative outside)
    sx = (x1 - x0) / max(mw - 1, 1)
    sy = (y1 - y0) / max(mh - 1, 1)
    sdf = distance_transform_edt(m, sampling=(sy, sx)) - distance_transform_edt(~m, sampling=(sy, sx))

    ys_m, xs_m = np.nonzero(m)
    gx0 = x0 + max(0, int(xs_m.min()) - 1) * sx
    gx1 = x0 + min(mw - 1, int(xs_m.max()) + 1) * sx
    gy0 = y0 + max(0, int(ys_m.min()) - 1) * sy
    gy1 = y0 + min(mh - 1, int(ys_m.max()) + 1) * sy
    nx = max(3, int(np.ceil((gx1 - gx0) / step)) + 1)
    ny = max(3, int(np.ceil((gy1 - gy0) / step)) + 1)
    xs = np.linspace(gx0, gx1, nx)
    ys = np.linspace(gy0, gy1, ny)
    gx, gy = np.meshgrid(xs, ys)

    def _eval_sdf(qx, qy):
        ci = np.clip((qx - x0) / max(sx, 1e-9), 0.0, mw - 1)
        ri = np.clip((qy - y0) / max(sy, 1e-9), 0.0, mh - 1)
        return map_coordinates(sdf, [ri.ravel(), ci.ravel()], order=1, mode="nearest").reshape(qx.shape)

    sd = _eval_sdf(gx, gy)
    # Keep quads whose centre lies inside the mask so curved outlines stay full and crisp
    sd_c = 0.25 * (sd[:-1, :-1] + sd[:-1, 1:] + sd[1:, 1:] + sd[1:, :-1])
    active = sd_c > 0.0
    if not active.any():
        raise ValueError("relief_patch grid step is too coarse for mask area; lower step")

    # Compact active vertices and snap outside-corner boundary verts onto the exact zero-contour
    ri_q, ci_q = np.nonzero(active)
    q_grid = np.stack(
        [
            ri_q * nx + ci_q,
            (ri_q + 1) * nx + ci_q,
            (ri_q + 1) * nx + (ci_q + 1),
            ri_q * nx + (ci_q + 1),
        ],
        axis=1,
    )
    used, inv = np.unique(q_grid.ravel(), return_inverse=True)
    f_front = inv.reshape(-1, 4)
    vx = gx.ravel()[used].copy()
    vy = gy.ravel()[used].copy()
    vsd = sd.ravel()[used].copy()

    # Smooth boundary projection onto SDF = 0 via finite-difference gradient
    eps = 0.35 * step
    out_v = vsd < 0.0
    if out_v.any():
        for _ in range(3):
            sd_now = _eval_sdf(vx[out_v], vy[out_v])
            gx_d = (_eval_sdf(vx[out_v] + eps, vy[out_v]) - _eval_sdf(vx[out_v] - eps, vy[out_v])) / (2.0 * eps)
            gy_d = (_eval_sdf(vx[out_v], vy[out_v] + eps) - _eval_sdf(vx[out_v], vy[out_v] - eps)) / (2.0 * eps)
            g2 = np.maximum(gx_d**2 + gy_d**2, 1e-6)
            step_x = np.clip(-sd_now * gx_d / g2, -step, step)
            step_y = np.clip(-sd_now * gy_d / g2, -step, step)
            vx[out_v] = np.clip(vx[out_v] + step_x, x0, x1)
            vy[out_v] = np.clip(vy[out_v] + step_y, y0, y1)
    vsd_final = np.maximum(_eval_sdf(vx, vy), 0.0)

    # Evaluate underlying 3D surface and local outward normal
    b0 = np.asarray(surface_fn(vx, vy), float)
    d_n = max(0.5, 0.5 * step)
    db_dx = (np.asarray(surface_fn(vx + d_n, vy), float) - np.asarray(surface_fn(vx - d_n, vy), float)) / (
        2.0 * d_n
    )
    db_dy = (np.asarray(surface_fn(vx, vy + d_n), float) - np.asarray(surface_fn(vx, vy - d_n), float)) / (
        2.0 * d_n
    )
    sgn = 1.0 if view == "front" else -1.0
    nrm = unit(np.stack([sgn * db_dx, np.full_like(vx, -sgn), sgn * db_dy], axis=-1))

    base_pts = np.stack([vx, b0, vy], axis=-1)
    chamfer = (1.0 - bevel) + bevel * smoothstep(0.0, 2.0 * step, vsd_final)
    pts_front = base_pts + nrm * (lift + thick * chamfer)[:, None]
    pts_back = base_pts + nrm * float(lift)
    n_v = len(vx)
    pts_all = np.vstack([pts_front, pts_back])

    # Identify directed boundary edges and close perimeter walls as a watertight manifold
    edges = np.vstack([f_front[:, [0, 1]], f_front[:, [1, 2]], f_front[:, [2, 3]], f_front[:, [3, 0]]])
    edge_set = {(int(a), int(b)) for a, b in edges}
    walls = np.array([[b, a, a + n_v, b + n_v] for a, b in edge_set if (b, a) not in edge_set], dtype=int)
    f_back = f_front[:, ::-1] + n_v
    faces = np.vstack([f_front, f_back, walls]) if len(walls) else np.vstack([f_front, f_back])
    if volume(pts_all, faces) < 0:
        faces = faces[:, ::-1]

    uv_v = np.stack([(vx - x0) / (x1 - x0), 1.0 - (vy - y0) / (y1 - y0)], axis=-1)
    uv_all = np.vstack([uv_v, uv_v])
    return Piece(pts_all, faces, uv_all[faces])
