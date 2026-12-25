"""Expressions, second part: a mouth that opens in a finished skin.

A mouth painted on the skin cannot open. Here the skin is cut along the drawn line. Rings of new skin join the cut
to the old skin, and the movement of the lips spreads over them as heat does (Laplace's equation). Behind the cut lie
a bag, two rows of teeth and a tongue. Lines run along the edges of the lips, because lips are drawn as lines.

Every shape has the same points, so shapes may be blended. Places are (across, row) in sheet pixels, seen from the
front, from the corner on the left of the picture to the one on its right. Depths grow towards the back.
"""

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter, maximum_filter1d

from .curves import along, smoothstep
from .patch import Depth, Relax, inside, loops, over, zipper
from .pieces import Piece, quads, square, upright

# The picture of everything within the mouth: (first row, rows). 256 columns
BLOCKS = dict(bag=(0, 48), teeth=(48, 48), teeth_low=(96, 48), tongue=(144, 48), upper=(192, 16), lower=(208, 16))
SIZE = 224, 256
BAG = (0, 0.10, 0.34, 0.6, 0.80, 0.90)


def address(name, u, v):
    """A place within one block of the picture, both 0..1 with v downwards, as a picture address."""
    first, rows = BLOCKS[name]
    x = (1.5 + np.asarray(u) * (SIZE[1] - 3)) / SIZE[1]
    return np.stack([x, 1 - (first + 1.0 + np.asarray(v) * (rows - 2.0)) / SIZE[0]], axis=-1)


def _ramp(k, stops):
    return np.stack([np.interp(k, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], axis=-1)


def enamel(gum, body, near, edge):
    """Colours of a tooth from the gum down, with an even line along its edge: the last row of cells of `Mouth`."""
    return [(0, gum), (0.40, body), (0.62, body), (0.735, near), (0.765, edge), (1, edge)]


def interior(bag, teeth, tongue, crease, upper, lower, *, teeth_low=None):
    """The picture of the bag, the teeth, the tongue and the two lines, RGB 0..255. Show it without any shade.

    bag, tongue   (share, colour) from the lips inwards, and from the upper edge of the tongue down
    teeth         (colours, shade, strength, start, end): (share, colour) from the gum down, see `enamel`, and a shade
                  over both sides, from the share `start` of the way out and down to the share `end`
    crease        colour of the line along the middle of the tongue
    upper, lower  (share, colour) of the lip lines, from the middle to the corners
    """
    im = np.zeros((*SIZE, 3))
    q, v = np.linspace(-1, 1, SIZE[1]), np.linspace(0, 1, 48)[:, None]
    one = np.ones((1, SIZE[1], 1))

    def rows(name):
        first, n = BLOCKS[name]
        return slice(first, first + n)

    im[rows("bag")] = _ramp(v, bag) * one
    for name, row in (("teeth", teeth), ("teeth_low", teeth_low or teeth)):
        stops, side, strength, start, end = row
        w = strength * (smoothstep(start, 1.0, np.abs(q))[None, :, None] * (v < end)[..., None])
        im[rows(name)] = _ramp(v, stops) * one * (1 - w) + np.array(side, float) * w
    w = 0.16 * np.exp(-((q / 0.06) ** 2))[None] * smoothstep(0.05, 0.35, v) * (1 - smoothstep(0.6, 1, v))
    im[rows("tongue")] = _ramp(v, tongue) * one * (1 - w[..., None]) + np.array(crease, float) * w[..., None]
    im[rows("upper")], im[rows("lower")] = _ramp(np.abs(q), upper)[None], _ramp(np.abs(q), lower)[None]
    return im


def level(points, middle=0.0, tilt=0.0):
    """Straighten a mouth that was read off a tilted drawing. tilt is the row per pixel across."""
    return [(x - middle, y - (x - middle) * tilt) for x, y in points]


def whole(half):
    """A symmetric line from its right half, which starts at the middle."""
    q = [tuple(p) for p in half]
    return [(-x, y) for x, y in q[::-1] if x > 0] + q


class Mouth:
    """Build it with `on_grid` or `on_mesh`. `lips` describes one shape as a dict. None is the standing mouth.

    upper, lower   edges of the lips. Without lower the mouth stays closed. Both share their two corners
    jaw            how far the tip of the chin goes down. Draw the lower lip where it ends up, not where it was
    forward        how far the lips come out, as for u and o
    ink            widths of the lines: dict(upper=(middle, corners), lower=(middle, corners), taper=(length, share))
    teeth          (half width, height[, squareness]) of the upper row. Height None closes the teeth
    teeth_low      (share of the lower lip, height[, thinning of its ends])
    fang, fang_low   (away from the middle, length[, sharpness]) on either row
    tongue         (row of the middle, row of the sides[, roundness, half width])
    angular        True keeps the corners between the points, for a mouth drawn with straight lines

    Teeth and tongue that a shape does not name are folded away behind a lip.
    """

    def __init__(self, skin, depth, line, *, hinge, chin, ramp, deep, rings=16, scale=1.0, swing=0.55, corner=12.0,
                 firm=True, unfold=True, edge=0.3, back=0.0, laid="cut", ink=None):  # fmt: skip
        """
        skin    points of the standing skin. depth is its front as a `patch.Depth`
        line    the closed mouth as it is drawn
        hinge   (back, row) of the joint of the jaw, below the ear. chin is the row of the tip of the chin
        ramp    distances below the line from the hinge to the mouth between which the jaw takes hold
        deep    depths between which it takes hold, from the neck to the face
        swing   how far the chin goes back while it goes down, as a share of a true turn
        firm    keeps the painted edge of the lips from being squeezed where the skin folds up
        unfold  lays the rings straight between the lip and the old skin wherever the movement would turn them over,
                as below a mouth that opens further than it is wide
        edge    width of the edge line of the teeth
        back    moves the tongue back, for an upper lip that stands out over the lower one
        laid    "cut" lays the lip lines on the cut and in front of folds, "skin" on the skin around it, which
                suits a regular grid
        ink     widths of the standing line, as in `lips`. Without it the line has to be painted on the skin
        """
        self.old, self.depth, self.line = np.asarray(skin, float), depth, np.asarray(line, float)
        self.hinge, self.chin, self.ramp, self.deep, self.k = hinge, chin, ramp, deep, scale
        # Set by the two ways to open the skin: which old faces go, and what the new ones border on
        self.block, self.window, self.seam = (0, 0, 0, 0), np.zeros(0, int), np.zeros((0, 3), int)
        self.kept, self._gone = np.ones(len(self.old), bool), lambda faces: np.zeros(len(faces), bool)
        self.room = -np.inf, np.inf  # the lips stay between these places
        self.rings, self.swing, self.corner = rings, swing, corner
        self.firm, self.unfold, self.edge, self.back, self.laid, self.ink = firm, unfold, edge, back, laid, ink
        if laid not in ("cut", "skin"):
            raise ValueError('laid is "cut" or "skin"')

    # ---- Two ways to open the skin
    @classmethod
    def on_grid(cls, grid, depth, line, box, *, front, **more):
        """A skin made of a (rows, columns, 3) grid. box = (left, top, right, bottom) around the mouth is replaced.

        The width counts along the row of the mouth, since the columns of a head run together towards the chin. The
        height counts down the middle; above and below the line the same number of rows is taken. front is the depth
        in front of which points belong to the face. The new skin runs straight from the line to the box, and folds
        at the corners when it runs flatter than the line: see `turned`.
        """
        p, rows, columns = np.asarray(grid, float), *np.shape(grid)[:2]
        self = cls(p.reshape(-1, 3), depth, line, **more)
        ahead, at = p[..., 1] < front, self.line[len(self.line) // 2]
        far = np.where(ahead, np.hypot(p[..., 0] - at[0], p[..., 2] - at[1]), np.inf)
        middle, centre = np.unravel_index(int(np.argmin(far)), far.shape)

        def reach(ok, k):
            # The stretch of true values around place k
            no = np.flatnonzero(~ok)
            return max(no[no < k], default=-1) + 1, min(no[no > k], default=len(ok)) - 1

        i0, i1 = reach(ahead[:, centre] & (p[:, centre, 2] > box[1]) & (p[:, centre, 2] < box[3]), middle)
        j0, j1 = reach(ahead[middle] & (p[middle, :, 0] > box[0]) & (p[middle, :, 0] < box[2]), centre)
        h = min(middle - i0, i1 - middle)
        if h < 2 or min(centre - j0, j1 - centre) < 2:
            raise ValueError("the skin is too coarse around the mouth, or the line lies outside the box")
        i0, i1 = middle - h, middle + h
        self.block, self.room = (i0, i1, j0, j1), (p[middle, j0, 0], p[middle, j1, 0])
        a = [(middle - q, j0) for q in range(h)] + [(i0, q) for q in range(j0, j1)]
        a += [(i0 + q, j1) for q in range(h)] + [(middle, j1)]
        b = [(middle + q, j0) for q in range(h)] + [(i1, q) for q in range(j0, j1)]
        b += [(i1 - q, j1) for q in range(h)] + [(middle, j1)]
        ring = np.array(a + b[1:-1][::-1])
        number = np.arange(rows * columns).reshape(rows, columns)
        taken = np.zeros(rows * columns, bool)
        taken[number[i0 : i1 + 1, j0 : j1 + 1]] = True
        self._gone = lambda faces: taken[faces].all(axis=1)
        self.window = number[max(i0 - 2, 0) : i1 + 3, max(j0 - 2, 0) : j1 + 3].ravel()
        self._weave(self.old, ring[:, 0] * columns + ring[:, 1], len(a) - 1)
        return self

    @classmethod
    def on_mesh(cls, points, triangles, depth, line, ring, *, near=2.0, **more):
        """A skin made of any triangles. Everything within the ring (`patch.oval`) is replaced.

        The ring lies between nose and chin, wide enough for the widest shape. near tells the face from what lies
        behind it.
        """
        self = cls(points, depth, line, **more)
        p, f, u = self.old, np.asarray(triangles), self.k
        middle = np.array([0.0, ring[0, 1]])
        far = middle + (ring - middle) * (1 + 1.2 * u / np.linalg.norm(ring - middle, axis=1, keepdims=True))
        face = np.abs(p[:, 1] - depth(p[:, 0], p[:, 2])) < near * u
        cut = (inside(far, p[:, [0, 2]]) & face)[f].any(axis=1)
        for _ in range(30):  # until the border passes every point only once
            e = np.concatenate([f[cut][:, [0, 1]], f[cut][:, [1, 2]], f[cut][:, [2, 0]]]).tolist()
            have = set(map(tuple, e))
            border = np.array([a for a, b in e if (b, a) not in have], int)
            twice = np.flatnonzero(np.bincount(border, minlength=len(p)) > 1)
            if not len(twice):
                break
            cut |= np.isin(f, twice).any(axis=1)
        hole = loops(f[cut])
        if len(hole) != 1:
            raise ValueError(f"the ring opens {len(hole)} holes in the skin instead of one")
        hole = hole[0]

        def turn(q):
            return np.unwrap(np.arctan2(q[:, 1] - middle[1], q[:, 0] - middle[0]))

        a, b = turn(p[hole][:, [0, 2]]), turn(ring)
        if (a[-1] - a[0]) * (b[-1] - b[0]) < 0:
            hole = hole[::-1]
        hole = np.roll(hole, -int(np.argmin(np.linalg.norm(p[hole][:, [0, 2]] - ring[0], axis=1))))
        n = len(p)
        base = np.concatenate([p, np.stack([ring[:, 0], depth(ring[:, 0], ring[:, 1]), ring[:, 1]], axis=1)])
        number = hole, n + np.arange(len(ring))
        between = np.array([[number[k][i] for k, i in t] for t in zipper(p[hole][:, [0, 2]], ring)])
        lo, hi = far.min(axis=0) - 6 * u, far.max(axis=0) + 6 * u
        self.kept, self._gone = ~cut, lambda faces: cut
        self.window = np.flatnonzero(face & (p[:, [0, 2]] > lo).all(axis=1) & (p[:, [0, 2]] < hi).all(axis=1))
        self._weave(base, number[1], len(ring) // 2)
        self.seam = self._facing(between)
        return self

    def _facing(self, faces):
        v = upright(self.points)[faces]
        away = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])[:, 1] > 0
        return np.where(away[:, None], faces[:, ::-1], faces)

    @staticmethod
    def _loop(upper, lower):
        return np.concatenate([upper, lower[1:-1][::-1]])

    def _weave(self, base, outer, half):
        # Rings between the cut and `outer`, which starts at the left, passes the top and is at the right at `half`
        rings, u, depth = self.rings, self.k, self.depth
        self.half, self.around, self.outer = half, len(outer), outer
        b = base[outer][:, [0, 2]]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b[: half + 1], axis=0), axis=1))]
        self.share = 0.5 - 0.5 * np.cos(np.pi * d / d[-1])  # closer together towards the corners
        s = along(self.line, self.share)
        self.cut = self._loop(s, s)
        r = (np.arange(rings) / rings) ** 1.3
        self.places = (self.cut[None] + (b - self.cut)[None] * r[:, None, None]).reshape(-1, 2)
        self.first, n = len(base), rings * self.around
        x, y = self.places.T
        self.points = np.concatenate([base, np.stack([x, depth(x, y), y], axis=1)])
        k = np.concatenate([self.first + np.arange(n).reshape(rings, self.around), outer[None]])
        a, b_ = k[:-1], k[1:]
        f = np.stack([a, b_, np.roll(b_, -1, axis=1), np.roll(a, -1, axis=1)], axis=-1).reshape(-1, 4)
        v = upright(self.points)[f]
        away = np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 1])[:, 1].sum() >= 0
        self.faces = f[:, ::-1] if away else f
        k = np.concatenate([np.arange(n).reshape(rings, self.around), n + np.arange(self.around)[None]])
        ways = np.stack([k, np.roll(k, -1, axis=1)], axis=-1), np.stack([k[:-1], k[1:]], axis=-1)
        fixed = np.r_[np.arange(self.around), n + np.arange(self.around)]
        pairs = np.concatenate([w.reshape(-1, 2) for w in ways])
        self.relax = Relax(np.concatenate([self.places, b]), pairs, np.arange(self.around, n), fixed)
        # Lips slide over the face without its small relief. Teeth and tongue stay behind the deepest skin nearby
        h = depth.h
        self._plain = gaussian_filter(depth.t, 7.0 * u / h)
        self._behind = gaussian_filter(maximum_filter(depth.t, size=int(15 * u / h) | 1), 2.0 * u / h)

    def _on(self, values, x, y):
        return Depth.read(self.depth, values, x, y)

    # ---- The jaw
    def jaw(self, points):
        """How much of the jaw's turn every point takes, 0..1."""
        t, y = points[:, 1], points[:, 2]
        back, row = self.hinge
        here = self.line[len(self.line) // 2, 1]
        c = np.array([self.depth(0.0, here) + self.corner * self.k - back, here - row])
        c = c / np.hypot(*c)
        below = (t - back) * c[1] - (y - row) * c[0]
        return smoothstep(*self.ramp, below) * smoothstep(*self.deep, t)

    def _drop(self, points, lips):
        k = (lips or {}).get("jaw", 0.0)
        if not k:
            return np.zeros(len(points)), np.zeros(len(points))
        back, row = self.hinge
        w = self.jaw(points) * (k / (back - self.depth(0.0, self.chin)))
        return self.swing * w * (points[:, 2] - row), w * (back - points[:, 1])

    # ---- The skin
    def edges(self, lips):
        """The cut edges of the upper and the lower lip."""
        if not lips:
            q = along(self.line, self.share)
            return q, q
        smooth = not lips.get("angular", False)
        upper = along(lips["upper"], self.share, smooth)
        if upper[0, 0] <= self.room[0] or upper[-1, 0] >= self.room[1]:
            raise ValueError("the mouth opens wider than the box around it")
        return upper, along(lips["lower"], self.share, smooth) if "lower" in lips else upper

    def skin(self, lips=None):
        """All points of the skin: the old ones, then the new ones around the mouth."""
        p = self.points.copy()
        if not lips:
            return p
        back, down = self._drop(p, lips)
        cut = self._loop(*self.edges(lips)) - self.cut
        side = np.stack([np.zeros(self.around), down[self.outer]], axis=1)
        x, n, q = np.concatenate([cut, side]), len(self.places), self.places
        move = np.stack([self.relax(x[:, k])[:n] for k in range(2)], axis=1)
        if self.unfold:
            move = self._unfold(move, cut, side)
        if self.firm:
            move = self._firm(move, cut, side)
        own = move - np.stack([np.zeros(n), down[self.first :]], axis=1)
        slid = self._on(self._plain, q[:, 0] + own[:, 0], q[:, 1] + own[:, 1])
        slid = slid - self._on(self._plain, q[:, 0], q[:, 1])
        p[: self.first, 1] += back[: self.first]
        p[: self.first, 2] += down[: self.first]
        fade = np.repeat(1 - (np.arange(self.rings) / self.rings) ** 1.3, self.around)
        old = self.points[self.first :]
        out = old[:, 1] + slid + back[self.first :] - lips.get("forward", 0.0) * smoothstep(0, 0.75, fade)
        p[self.first :] = np.stack([old[:, 0] + move[:, 0], out, old[:, 2] + move[:, 1]], axis=1)
        return p

    def _unfold(self, move, cut, side):
        # The rings of the standing face lie straight between the lip and the old skin, which never fold. Turn to
        # that formula in columns with folds, as little as needed, and let their neighbours follow
        r = np.repeat((np.arange(self.rings) / self.rings) ** 1.3, self.around)[:, None]
        straight = np.tile(cut, (self.rings, 1)) * (1 - r) + np.tile(side, (self.rings, 1)) * r - move
        a = np.zeros(self.around)
        for _ in range(16):
            cells = self.folds(move + straight * np.tile(a, self.rings)[:, None], side, area=True)
            bad = (cells < 0).any(axis=(0, 1))
            bad |= np.roll(bad, 1)
            if not (bad & (a < 1)).any():
                break
            a = np.where(bad, np.minimum(a + 0.125, 1), a)
            a = np.maximum(a, (np.roll(a, 1) + a + np.roll(a, -1)) / 3 - 0.02)
        return move + straight * np.tile(a, self.rings)[:, None]

    def _firm(self, move, cut, side):
        # The red of a lip is painted in a band of a few pixels. It goes with the edge, half of it on the upper lip,
        # and less wherever cells would turn over
        w = 1 - smoothstep(0, 0.62, (np.arange(self.rings) / self.rings) ** 1.3)
        s = np.abs(2 * np.r_[self.share, self.share[1:-1][::-1]] - 1)
        a = (1 - smoothstep(0.45, 0.85, s)) * np.where(np.arange(self.around) <= self.half, 0.5, 1.0)
        d = (np.tile(cut, (self.rings, 1)) - move).reshape(self.rings, self.around, 2)
        for _ in range(40):
            q = move + (d * (w[:, None] * a[None])[..., None]).reshape(-1, 2)
            bad = self.folds(q, side).min(axis=0) < 0.12
            bad |= np.roll(bad, 1)
            if not (bad & (a > 1e-3)).any():
                break
            a = np.where(bad, a * 0.7, a)
            a = np.minimum(a, (np.roll(a, 1) + a + np.roll(a, -1)) / 3 + 0.02)
        return q

    def folds(self, move, side, *, area=False):
        """How much of its area every cell (rings, around) keeps. Negative cells have turned over.

        move belongs to the new points, side to the outer ring. area returns the area itself, for each of the two
        triangles of a cell, negative where it faces away from the viewer.
        """
        rest = np.concatenate([self.places, self.points[self.outer][:, [0, 2]]])
        shape = self.rings + 1, self.around, 2
        now = rest.reshape(shape) + np.concatenate([move, side]).reshape(shape)

        def cells(p):
            a, b, c, d = p[:-1], p[1:], np.roll(p[1:], -1, axis=1), np.roll(p[:-1], -1, axis=1)
            u, v, w = b - a, c - a, d - a
            return np.stack(
                [u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]]
            )

        r, n = cells(rest.reshape(shape)), cells(now)
        if area:
            return 0.5 * n * np.sign(r.sum())
        some = np.abs(r) > 1e-9
        return np.where(some, n / np.where(some, r, 1), 1).min(axis=0)

    def turned(self, lips):
        """The area of skin that faces away in a shape, in square pixels. More than a few of them show beside the
        line. None tells about the standing face, where a flat box folds the corners."""
        d = (self.skin(lips) - self.points)[:, [0, 2]]
        return float(-np.minimum(self.folds(d[self.first :], d[self.outer], area=True), 0).sum())

    def open(self, piece, moves=None):
        """Put the cut into the `Piece` of the skin. Its points must be the ones that this mouth was built on.

        moves, a dict of moved points of the old skin, get the new points too, which stay where they are.
        Returns the piece, or (piece, moves).
        """
        n = len(self.old)
        if len(piece.points) != n:
            raise ValueError("this is not the skin that the mouth was made for")
        faces = square(piece.faces)
        gone = self._gone(faces)
        at = np.zeros((n, 2))
        at[faces.ravel()] = piece.uv.reshape(-1, 2)
        x = self.points[n:]
        uv = np.concatenate([at, self.spread(at)])
        thick = LinearNDInterpolator(self.old[self.window][:, [0, 2]], piece.line[self.window])(x[:, 0], x[:, 2])
        seam = np.hstack([self.seam, -np.ones((len(self.seam), 1), int)])
        out = Piece(
            np.concatenate([piece.points, x]),
            np.concatenate([piece.faces[~gone], seam, self.faces]),
            np.concatenate([piece.uv[~gone], uv[square(seam)], uv[self.faces]]),
            np.concatenate([piece.line, np.where(np.isfinite(thick), thick, 1.0)]),
        )
        if moves is None:
            return out
        return out, {k: np.concatenate([np.asarray(m, float), x]) for k, m in moves.items()}

    def spread(self, values):
        """Values of the new points, from values of the old ones around the mouth. Picture addresses, for example."""
        x = self.points[len(self.old) :]
        old, v = self.old[self.window][:, [0, 2]], np.asarray(values, float)[self.window]
        out = LinearNDInterpolator(old, v)(x[:, 0], x[:, 2])
        if not np.isfinite(out).all():
            raise ValueError("new points of the skin lie outside the old ones")
        return out

    def thin(self, *, corners=(6.8, 9.6), rings=(1, 6)):
        """Factors for the outline of the skin: none at the corners, where it is bent sharply, and less towards the
        lips, which have lines of their own. rings=None keeps it along the lips."""
        x, u = self.points[len(self.old) :], self.k
        d = np.minimum(*(np.linalg.norm(x[:, [0, 2]] - self.cut[k], axis=1) for k in (0, self.half)))
        w = smoothstep(corners[0] * u, corners[1] * u, d)
        if rings is not None:
            more = np.repeat(smoothstep(*rings, np.arange(self.rings)), self.around)
            w = w * np.r_[np.ones(len(x) - len(more)), more]
        return np.r_[np.ones(len(self.old)), w]

    # ---- Within the mouth
    def _frame(self, lips):
        return (*self.edges(lips), self.skin(lips)[self.first : self.first + self.around])

    def bag(self, lips=None):
        """The dark inside, from the cut backwards. The upper and the lower lip cover its rim."""
        (upper, lower, e), n, u = self._frame(lips), self.half, self.k
        x, y = e[:, 0], e[:, 2]
        c = self._loop(0.5 * (upper + lower), 0.5 * (upper + lower))
        middle = 0.5 * (upper[0, 0] + upper[-1, 0])
        angle = np.pi * np.r_[self.share, self.share[1:-1][::-1]]
        sign = np.r_[-np.ones(n + 1), np.ones(n - 1)]
        q = np.stack([x, y], axis=1) + np.stack([-np.cos(angle), sign * np.sin(angle)], axis=1) * (1.3 * u)
        behind = np.maximum(self._on(self._behind, q[:, 0], q[:, 1]) + 1.2 * u, e[:, 1] + 1.0 * u)
        rings = [np.stack([x, e[:, 1] + 0.05 * u, y], axis=1), np.stack([q[:, 0], behind, q[:, 1]], axis=1)]
        for wide, high, deep in ((0.86, 0.97, 6.0), (0.70, 0.90, 10.0), (0.42, 0.60, 13.0), (0.0, 0.0, 14.0)):
            q = np.stack([middle + (x - middle) * wide, c[:, 1] + (y - c[:, 1]) * high], axis=1)
            rings.append(np.stack([q[:, 0], self._on(self._behind, q[:, 0], q[:, 1]) + deep * u, q[:, 1]], axis=1))
        m, turn = len(BAG), np.r_[self.share, self.share[1:-1][::-1]]  # back again below, or one column would wrap
        f = quads(m, self.around, ring=True)[:, [0, 3, 2, 1]]
        uv = address("bag", np.tile(turn, m), np.repeat(np.array(BAG), self.around))
        return Piece(np.stack(rings).reshape(-1, 3), f, uv[f], 0.0)

    def _away(self, upper, lower, n, v, below):
        # Teeth and tongue without a part in this shape lie flat behind the upper or the lower lip
        lip, u, q = lower if below else upper, self.k, np.linspace(-1, 1, n)
        x = np.interp(q, np.linspace(-1, 1, len(lip)), lip[:, 0]) * 0.85
        row = np.interp(x, lip[:, 0], lip[:, 1]) + (2.2 * u if below else -2.2 * u)
        return x, row + (0.4 * u if below else -0.4 * u) * v

    def _fang(self, off, fang):
        away, long, sharp = (*fang, 1)[:3]
        off = off - away
        slope = np.where(off < 0, 1 + off / (3.6 * self.k), 1 - off / (1.9 * self.k))
        return long * np.clip(slope, 0, 1) ** sharp

    def teeth(self, lips=None, *, low=False, n=81, m=5):
        """One row of teeth as a plate: the upper one hangs straight, the lower one follows the lip."""
        g, u = lips or {}, self.k
        upper, lower, _ = self._frame(lips)
        name = "teeth_low" if low else "teeth"
        q, v = np.sin(np.linspace(-1, 1, n) * np.pi / 2), np.linspace(0, 1, m)[:, None]
        if name not in g:
            x, y = self._away(upper, lower, n, v, low)
            x = np.broadcast_to(x, y.shape)
        elif low:
            part, high, thin = (*g[name], 0)[:3]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lower, axis=0), axis=1))]
            r = d[-1] * (0.5 + 0.5 * part * q)
            c = np.stack(
                [gaussian_filter1d(np.interp(r, d, lower[:, k]), 1.5, mode="nearest") for k in range(2)], axis=1
            )
            t = np.gradient(c, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            up = np.stack([t[:, 1], -t[:, 0]], axis=1)
            z = (1 - np.abs(q)) * 0.5 * part * d[-1]
            e = np.sqrt(np.clip(1 - (1 - np.clip(z / (0.5 * high), 0, 1)) ** 2, 0, 1))  # half circles at the ends
            tall = high * (1 - thin * np.abs(q) ** 2.4)
            a = 0.5 * tall * (1 - e) - 1.6 * u * smoothstep(0.35 * high, 1.6 * high, z)
            b = 0.5 * tall * (1 + e)
            if g.get("fang_low"):
                b = b + self._fang(np.abs(c[:, 0] - 0.5 * (lower[0, 0] + lower[-1, 0])), g["fang_low"])
            p = c[None] + up[None] * (a[None] + (b - a)[None] * v)[..., None]
            x, y = p[..., 0], p[..., 1]
        else:
            wide, high, power = (*g[name], 6)[:3]
            middle = 0.5 * (upper[0, 0] + upper[-1, 0])
            x = middle + wide * q
            lip = np.interp(x, upper[:, 0], upper[:, 1])
            if high is None:
                h = np.interp(x, lower[:, 0], lower[:, 1]) - lip + 1.6 * u
            else:
                h = np.maximum(np.interp(middle, x, lip) + high - lip, 0.3 * u)
            h = h * np.sqrt(np.clip(1 - np.abs(q) ** power, 0, 1))
            if g.get("fang"):
                h = h + self._fang(np.abs(x - middle), g["fang"])
            x = np.broadcast_to(x, (m, n))
            y = lip[None] - 1.8 * u + (h + 1.8 * u)[None] * v
        p = np.stack([x, self._on(self._behind, x, y) + (2.2 * u if low else 1.5 * u), y], axis=-1)
        if self.edge:
            p = self._rim(p)
        f = quads(m, n)
        uv = address(name, np.tile(np.linspace(0, 1, n), m), np.repeat(np.linspace(0, 1, m), n))
        return Piece(p.reshape(-1, 3), f, uv[f], 0.0)

    def _rim(self, p):
        # The last row of cells is the edge line. It is equally wide wherever the edge runs askew
        m, n = p.shape[:2]
        d, e = p[-1] - p[0], np.gradient(p[-1][:, [0, 2]], axis=0)
        long = np.maximum(np.linalg.norm(d[:, [0, 2]], axis=1), 1e-6)
        lean = np.abs(e[:, 0] * d[:, 0] + e[:, 1] * d[:, 2]) / (long * np.maximum(np.linalg.norm(e, axis=1), 1e-6))
        k = np.clip(self.edge * self.k / np.sqrt(np.maximum(1 - lean**2, 0.06)) / long, 0, 0.45)
        v = np.concatenate([np.linspace(0, 1, m - 1)[:, None] * (1 - k)[None], np.ones((1, n))])
        return p[0][None] + d[None] * v[..., None]

    def tongue(self, lips=None, *, n=41, m=9):
        """The tongue: an arc above, down to the lower lip."""
        g, u = lips or {}, self.k
        upper, lower, _ = self._frame(lips)
        q, v = np.sin(np.linspace(-1, 1, n) * np.pi / 2), np.linspace(0, 1, m)[:, None]
        half = None
        if "tongue" in g:
            given = dict(enumerate(g["tongue"]))
            top, side, power, half = given[0], given[1], given.get(2, 2.0), given.get(3)
            i = int(np.argmax(lower[:, 1]))
            x0 = np.interp(side, lower[: i + 1, 1], lower[: i + 1, 0])
            x1 = np.interp(side, lower[i:, 1][::-1], lower[i:, 0][::-1])
            x0, x1 = (
                (x0 - 1.6 * u, x1 + 1.6 * u) if half is None else (0.5 * (x0 + x1) - half, 0.5 * (x0 + x1) + half)
            )
            x = 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * q
            arc = np.clip(1 - np.abs(q) ** power, 0, 1) ** (1 / power if half else 1)
            y0 = side - (side - top) * arc
            on = (x > lower[0, 0]) & (x < lower[-1, 0])
            y1 = np.where(on, np.interp(x, lower[:, 0], lower[:, 1]), y0) + 1.8 * u
            y = y0 + np.maximum(y1 - y0, 0.3 * u) * v
        else:
            x, y = self._away(upper, lower, n, v, True)
        x = np.broadcast_to(x, y.shape)
        deep = 3.0 * u + 3.0 * u * (1 - v) ** 2
        if (
            "tongue" in g and half is None
        ):  # its sides stand in front of the wall of the mouth, or that cuts them off
            deep = 0.7 * u + (deep - 0.7 * u) * smoothstep(0, 0.45, 1 - np.abs(q))
        t = self._on(self._behind, x, y) + deep
        k = np.clip((1 - np.abs(q)) / 0.45, 0, 1)
        t = t + self.back * u * k**2 * (3 - 2 * k) * (1 - v)
        f = quads(m, n)
        uv = address("tongue", np.tile(np.linspace(0, 1, n), m), np.repeat(np.linspace(0, 1, m), n))
        return Piece(np.stack([x, t, y], axis=-1).reshape(-1, 3), f, uv[f], 0.0)

    # ---- Lines along the lips
    def ink_of(self, lips, name):
        """(middle, corners) width of a line in this shape."""
        ink = self.ink if lips is None else lips.get("ink")
        return (ink or {}).get(name, (0.0, 0.0))

    def lip(self, lips=None, *, low=False, n=90, columns=5):
        """The line along one lip. At a round or an open corner the outer edges of both lines meet in one point.

        A closed mouth is one line with round ends. A width of 0 hides the line in the skin.
        """
        g, u = lips or {}, self.k
        upper, lower, e = self._frame(lips)
        w, c = self.ink_of(lips, "lower" if low else "upper"), lower if low else upper
        t = np.r_[e[0, 1], e[self.half + 1 :, 1][::-1], e[self.half, 1]] if low else e[: self.half + 1, 1]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        long = max(d[-1], 1e-6)
        r = long * (0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, n)))
        q = np.stack([np.interp(r, d, c[:, k]) for k in range(2)], axis=1)
        way = np.gradient(q, axis=0)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        down = np.stack([-way[:, 1], way[:, 0]], axis=1)
        v = np.linspace(-1, 1, columns)
        f = quads(n, columns)
        name = "lower" if low else "upper"
        uv = address(name, np.repeat(np.linspace(0, 1, n), columns), np.tile(np.linspace(0, 1, columns), n))
        if not max(w):
            p = q[:, None] + down[:, None] * (0.02 * u * v[None])[..., None]
            z = np.interp(r, d, t)[:, None] + 0.12 * u + 0 * p[..., 0]
            return Piece(np.stack([p[..., 0], z, p[..., 1]], axis=-1).reshape(-1, 3), f, uv[f], 0.0)
        k = np.abs(2 * r / long - 1)
        wide = w[0] + (w[1] - w[0]) * np.interp(k, [0, 0.35, 0.82, 1], [0, 0.16, 0.9, 1])
        meet = self._corners(upper, lower) if "lower" in g else {}
        length, slim = ((self.ink if lips is None else g.get("ink")) or {}).get("taper", (1.0 * u, 1.0))
        wide = wide * (slim + (1 - slim) * smoothstep(0, length, np.minimum(r, long - r)))
        cap = max(0.5 * w[1] * slim, 1e-6)
        for j, far in ((0, r), (-1, long - r)):  # one line, and two that lie on each other, end round
            if j not in meet or meet[j][1] < 0.34:
                wide = wide * np.sqrt(np.clip(1 - (1 - np.clip(far / cap, 0, 1)) ** 2, 0, 1))
        wide = np.maximum(wide, 0.02 * u)
        p = q[:, None] + down[:, None] * (0.5 * wide[:, None] * v[None])[..., None]
        outside = v > 0 if low else v < 0
        for j, (out, s) in meet.items():
            if s >= 0.34:
                p[j, outside] = q[j] + out * (0.5 * wide[j] / s * np.abs(v[outside]))[:, None]
        z = self._under(lips, p, np.interp(r, d, t))
        z = z - 0.30 * u - 0.25 * u * (1 - v[None] ** 2) - 0.25 * u * smoothstep(0.8, 1, k)[:, None]
        p = np.stack([p[..., 0], z, p[..., 1]], axis=-1)
        if self.laid == "cut":
            p[..., 1] -= self._sunk(lips, p)
        return Piece(p.reshape(-1, 3), f, uv[f], 0.0)

    def _corners(self, upper, lower):
        # At every corner the direction in which the outer edges of both lines meet, and how open the corner is:
        # 1 in a round mouth, 0 where one line lies on the other
        out = {}
        for j in (0, -1):
            ways = []
            for q, sign in ((upper, 1.0), (lower, -1.0)):
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                a, b = (0.0, 1.6 * self.k) if j == 0 else (d[-1] - 1.6 * self.k, d[-1])
                v = np.array([np.interp(b, d, q[:, i]) - np.interp(a, d, q[:, i]) for i in range(2)])
                v /= max(np.linalg.norm(v), 1e-9)
                ways.append(sign * np.array([v[1], -v[0]]))
            b = ways[0] + ways[1]
            b /= max(np.linalg.norm(b), 1e-9)
            out[j] = b, float(ways[0] @ b)
        return out

    def _under(self, lips, places, cut):
        if self.laid == "cut":
            return cut[:, None] + 0 * places[..., 0]
        p = self.skin(lips)[self.first :]
        linear = LinearNDInterpolator(p[:, [0, 2]], p[:, 1])
        nearest = NearestNDInterpolator(p[:, [0, 2]], p[:, 1])
        t = linear(places[..., 0], places[..., 1])
        return np.where(np.isfinite(t), t, nearest(places[..., 0], places[..., 1]))

    def _sunk(self, lips, p):
        # Skin that is pulled together at a corner folds over the line. Bring the line forward by what is missing,
        # smoothly along it, and for every column alone: the whole line would float off the mouth
        f = self.faces
        faces = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]], self.seam])
        off = np.maximum(p[..., 1] - over(self.skin(lips), faces, p[..., 0], p[..., 2]) + 0.10 * self.k, 0)
        off = maximum_filter1d(off, 5, axis=0, mode="nearest")
        return gaussian_filter1d(off, 1.8, axis=0, mode="nearest")

    def parts(self, lips=None):
        """Everything but the skin, by name. They share the picture of `interior`."""
        return dict(
            bag=self.bag(lips),
            teeth=self.teeth(lips),
            teeth_low=self.teeth(lips, low=True),
            tongue=self.tongue(lips),
            upper=self.lip(lips),
            lower=self.lip(lips, low=True),
        )
