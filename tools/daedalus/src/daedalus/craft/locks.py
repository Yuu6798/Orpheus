"""Locks of hair: thin closed strips between a left and a right edge that were read from the sheet.

Work at the scale of an enlarged head sheet, about 400 pixels from crown to chin, and let `pieces.Frame` shrink
the result. Left and right are as seen from outside, so the left edge has the smaller angle around the head.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d
from scipy.spatial import KDTree

from .. import crew
from . import raster
from .curves import F, noise, smoothstep
from .hairpaint import OUT, Canvas
from .pieces import Piece, join, quads

IN = np.array([0.72, 0.36, 0.0, -0.36, -0.72])
AROUND = np.r_[OUT, IN]
WIDEST = 26.0  # bulge and thickness stop growing with the width here


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Lock:
    """left and right are (n,3) edges from root to tip.

    lift, bulge, thick, snap and curl may be numbers, arrays or functions of (length from the root, centre line).
    snap draws the strip onto the shell. Where it hangs free, `normal` gives its outward direction.
    paint is a painter from `hairpaint` and options are its settings for this lock. fade is the length over which
    the outline appears, so that a parting does not turn into a comb of lines. density counts texture pixels per
    sheet pixel. Beyond the first number of far, a sheet row, only the second share of them is used lengthwise.
    """

    def __init__(
        self, name, left, right, *, paint=None, lift=0.0, bulge=0.22, thick=0.16, snap=1.0, normal=None, curl=0.0,
        seed=0, tone=0.0, density=5.0, ink=1.0, root=18.0, fade=None, group="hair", far=(560.0, 0.45), **options,
    ):  # fmt: skip
        self.name, self.group, self.L, self.R = name, group, np.asarray(left, float), np.asarray(right, float)
        if self.L.shape != self.R.shape or self.L.ndim != 2 or self.L.shape[1] != 3 or len(self.L) < 4:
            raise ValueError(f"lock {name} needs two edges with the same number of points")
        unknown = sorted(set(options) - set(getattr(paint, "SETTINGS", options)))
        if unknown:
            raise ValueError(f"lock {name}: its painter has no setting {', '.join(unknown)}")
        n, c = len(self.L), 0.5 * (self.L + self.R)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        self.w = np.linalg.norm(self.R - self.L, axis=1)

        def along(v):
            return np.broadcast_to(np.asarray(v(self.s, c) if callable(v) else v, float), (n,)).copy()

        self.lift, self.snap, self.curl = along(lift), along(snap), along(curl)
        self.bulge, self.thick = (along(v) * np.minimum(self.w, WIDEST) for v in (bulge, thick))
        self.normal = None if normal is None else unit(np.asarray(normal, float))
        self.seed, self.paint, self.tone, self.k, self.line, self.root = seed, paint, tone, density, ink, root
        self.fade, self.far, self.options = root if fade is None else fade, far, options

    def across(self):
        """The flat strip, before it is bent and thickened."""
        u = AROUND[None, :, None]
        return self.L[:, None] * (0.5 - 0.5 * u) + self.R[:, None] * (0.5 + 0.5 * u)

    def thicken(self, base, normal):
        a = np.abs(AROUND[None])
        outside = np.arange(len(AROUND))[None] < len(OUT)
        h = np.where(outside, self.bulge[:, None] * (1 - a**2.3), -self.thick[:, None] * (1 - a**2))
        return base + normal * (self.lift[:, None] + h)[..., None]

    def mesh(self, shell, push=None):
        """Bend the strip over the shell. push(points, lock) may move the result, away from horns for example."""
        b = self.across()
        n = shell.normal(b.reshape(-1, 3)).reshape(b.shape)
        on = self.snap[:, None, None]
        if self.normal is not None:
            e = unit(self.R - self.L)[:, None]
            free = unit(self.normal[:, None] + e * (self.curl[:, None] * AROUND[None])[..., None])
            n = unit(n * on + free * (1 - on))
        b = b + (shell.snap(b.reshape(-1, 3)).reshape(b.shape) - b) * on
        p = self.thicken(b, n)
        self.P, self.N = (p if push is None else push(p, self)), n
        return self.P

    def edge_ink(self, s, side):
        """How dark the outline is along one edge. It swells and vanishes like a pen line."""
        q = noise(np.asarray(s, F), np.zeros(np.shape(s), F), 85.0, 1.0, self.seed * 2 + 31 + side)
        return 0.18 + 0.82 * smoothstep(0.30, 0.62, q)

    def weight(self):
        """The width of the outline at every point: thin at the root and on narrow tips."""
        w = np.clip(self.w / 7.0, 0.20, 1.0) * (0.12 + 0.88 * smoothstep(0, self.fade, self.s)) * self.line
        q = np.stack([0.50 + 0.50 * self.edge_ink(self.s, e) for e in (0, 1)], axis=1)
        k = AROUND[None] * 0.5 + 0.5
        return w[:, None] * (q[:, :1] * (1 - k) + q[:, 1:] * k)


class FrontLock(Lock):
    """A lock drawn on the front view. Its section is filled in on the sheet first and only then given a depth,
    so that a wide fringe follows the forehead instead of cutting through it.

    depth(x, y, share of the length) returns the depth. free is the share of the edges' own depth that is kept.
    face fixes the outward direction, for locks that hang beside the head but still face the viewer.
    """

    def __init__(self, name, left, right, depth, *, free=None, face=None, **options):
        super().__init__(name, left, right, **options)
        self.depth, self.free = depth, np.zeros(len(self.L)) if free is None else np.asarray(free, float)
        self.face = None if face is None else unit(np.asarray(face, float))

    def mesh(self, shell, push=None):
        b, k = self.across(), self.free[:, None]
        share = np.broadcast_to(self.s[:, None] / self.s[-1], b.shape[:2])
        b[..., 1] = b[..., 1] * k + self.depth(b[..., 0], b[..., 2], share) * (1 - k)
        b[..., 1] = gaussian_filter1d(b[..., 1], 2.5, axis=0, mode="nearest")
        if self.face is None:
            n = shell.normal(b.reshape(-1, 3)).reshape(b.shape)
        else:
            n = np.broadcast_to(self.face, b.shape)
        # Around the side of the head, keep the painted side towards the viewer or the edges turn inside out
        n = unit(n + np.array([0, -0.7, 0]) * smoothstep(0.60, 0.95, np.abs(n[..., :1])))
        p = self.thicken(b, n)
        self.P, self.N = (p if push is None else push(p, self)), n
        return self.P


class Shingle(Lock):
    """Laid like roof tiles: the right edge rises by tilt and the left one sinks. Neighbours that touch at the
    same height leave a dotted line instead."""

    def __init__(self, name, left, right, *, tilt=0.0, **options):
        super().__init__(name, left, right, **options)
        slope = np.asarray(tilt(self.s) if callable(tilt) else tilt, float)
        self.tilt = np.broadcast_to(slope, (len(self.s),)).copy()

    def mesh(self, shell, push=None):
        self.P = super().mesh(shell, push) + self.N * (self.tilt[:, None] * AROUND[None])[..., None]
        return self.P


class Cover:
    """Answers how far points lie above the outside of a finished lock. Beside it there is no answer (nan)."""

    def __init__(self, lock, columns=21):
        o = len(OUT)
        p, n, u = lock.P[:, :o], lock.N[:, :o], np.linspace(-1, 1, columns)
        i = np.linspace(0, len(p) - 1, 2 * len(p) - 1)
        a = np.minimum(i.astype(int), len(p) - 2)
        t = (i - a)[:, None, None]
        j = np.clip(np.searchsorted(OUT, u) - 1, 0, o - 2)
        w = ((u - OUT[j]) / (OUT[j + 1] - OUT[j]))[None, :, None]

        def finer(q):
            q = q[a] * (1 - t) + q[a + 1] * t
            return q[:, j] * (1 - w) + q[:, j + 1] * w

        p, n = finer(p), finer(n)
        self.cell = 0.7 * sum(np.linalg.norm(np.diff(p, axis=k), axis=-1).mean() for k in (0, 1))
        self.p, self.n = p.reshape(-1, 3), n.reshape(-1, 3)
        self.tree, self.lo, self.hi = KDTree(self.p, leafsize=16), self.p.min(0) - 26, self.p.max(0) + 26

    def height(self, q, far=26.0):
        h, m = np.full(len(q), np.nan), np.flatnonzero(((q > self.lo) & (q < self.hi)).all(1))
        if len(m):
            d, i = self.tree.query(q[m], distance_upper_bound=far)
            m, i = m[np.isfinite(d)], i[np.isfinite(d)]
            v = q[m] - self.p[i]
            z = (v * self.n[i]).sum(1)
            ok = np.sqrt(np.maximum((v**2).sum(1) - z**2, 0)) < self.cell
            h[m[ok]] = z[ok]
        return h


def pile(locks, base, shell, gap=0.3, skip=60.0, soft=45.0, core=0.6):
    """Lay locks one after another over `base`. Each rises until its middle clears everything below by gap.

    Two crossing locks whose heights differ by less than their bulge cut through each other, which draws a seam
    across the flow of the hair. The first `skip` pixels stay down, so a lock still grows out of the one below.
    """
    for lock in base:
        lock.mesh(shell)
    under, o, up = [Cover(lock) for lock in base], len(OUT), {}
    for lock in locks:
        lock.mesh(shell)
        m = np.abs(OUT) <= core
        q, need = lock.P[:, :o][:, m].reshape(-1, 3), np.zeros(len(lock.s))
        for c in under:
            h = c.height(q).reshape(-1, m.sum())
            need = np.maximum(need, np.where(np.isfinite(h), gap - h, 0).max(1))
        need = need * smoothstep(skip * 0.5, skip, lock.s)
        step = lock.s[-1] / (len(lock.s) - 1)
        k = int(np.ceil(2 * soft / step))
        r = gaussian_filter1d(maximum_filter1d(need, 2 * k + 1, mode="nearest"), soft / step, mode="nearest")
        lock.lift = lock.lift + r
        lock.mesh(shell)
        under.append(Cover(lock))
        up[lock.name] = float(r.max())
    return up


def split_ends(
    left, right, free, count, seed, width=(2.6, 6.0), spread=(3.0, 9.0), start=(0.22, 0.55), end=(0.80, 1.05), n=40
):
    """Thin strands that leave a lock part of the way down and swing out at the tip. Lists (left, right, free)."""
    rg = np.random.default_rng(seed)
    m = len(left)
    g = np.linspace(0, 1, m)
    c = 0.5 * (left + right)
    e, half = unit(right - left), 0.5 * np.linalg.norm(right - left, axis=1)
    held = np.where((np.arange(m) > m * 0.9)[:, None], e[int(m * 0.9)], e)
    e = gaussian_filter1d(held, 2.0, axis=0, mode="nearest")

    def at(a, t):
        q = np.stack([np.interp(t, g, a[:, j]) for j in range(a.shape[1])], axis=1)
        return q + np.maximum(t - 1, 0)[:, None] * (a[-1] - a[-4]) / (g[-1] - g[-4])

    out = []
    for i in range(count):
        u0, p0, p1 = rg.uniform(-0.75, 0.75), rg.uniform(*start), rg.uniform(*end)
        d = (1 if (i + seed) % 2 else -1) * rg.uniform(*spread)
        t = np.linspace(p0, p1, n)
        q = (t - p0) / (p1 - p0)
        k = smoothstep(0.35, 1.0, q)
        h = np.interp(t, g, half)
        p = at(c, t) + unit(at(e, t)) * (h * u0 * (1 - k) + d * k)[:, None]
        w = rg.uniform(*width) * np.minimum(np.clip(q / 0.25, 0.25, 1), 1 - q**2.4) + 0.05
        o = unit(at(e, t)) * (0.5 * w)[:, None]
        out.append((p - o, p + o, np.interp(t, g, free)))
    return out


def _beside(left, right, spot):
    """How far from its root a lock comes closest to a point. Below 0 before the root, more than its length after it."""
    c = 0.5 * (left + right)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    fine = np.linspace(0, s[-1], 40 * len(s))
    far = np.linalg.norm(np.stack([np.interp(fine, s, c[:, i]) for i in range(3)], axis=1) - spot, axis=1)
    k = int(np.argmin(far))
    return float(fine[k] + (far[k] if k == len(fine) - 1 else -far[k] if k == 0 else 0.0))


def add_split_ends(
    lock,
    *,
    count=2,
    seed=None,
    width=None,
    spread=None,
    start=(0.24, 0.56),
    end=(0.82, 1.06),
    n=28,
    ink=0.72,
    lift_step=0.45,
):
    """Spawn delicate feathered split-end sub-strands branching off a `FrontLock` or `Lock`.

    Auto-scales `width` and `spread` from the parent lock width when omitted so it works identically at any scale.
    Returns `[lock, *children]` ready to pass directly into `settle(...)` and `dress(...)`.
    """
    if count <= 0:
        return [lock]
    w_ref = max(float(lock.w.max()), 1.0)
    w_rng = (0.08 * w_ref, 0.18 * w_ref) if width is None else width
    sp_rng = (0.12 * w_ref, 0.34 * w_ref) if spread is None else spread
    free = lock.free if isinstance(lock, FrontLock) else np.zeros(len(lock.L))
    sd = (lock.seed + 7) if seed is None else int(seed)
    children = []
    opts = dict(lock.options)
    if getattr(lock.paint, "SETTINGS", None) is None or "lines" in lock.paint.SETTINGS:
        opts["lines"] = 0.0
    if getattr(lock.paint, "SETTINGS", None) is None or "hairs" in lock.paint.SETTINGS:
        opts["hairs"] = min(float(opts.get("hairs", 0.18)), 0.16)
    if getattr(lock.paint, "SETTINGS", None) is None or "part" in lock.paint.SETTINGS:
        opts["part"] = False
    base_lift = float(np.median(lock.lift))
    middle, sheen = 0.5 * (lock.L + lock.R), opts.pop("sheen", ())
    down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
    for j, (l_sp, r_sp, f_sp) in enumerate(
        split_ends(lock.L, lock.R, free, count, sd, width=w_rng, spread=sp_rng, start=start, end=end, n=n)
    ):
        if sheen:  # a gloss counts from the root of its own lock, and has to stay beside that of the parent
            spots = [[np.interp(place, down, middle[:, i]) for i in range(3)] for place, *_ in sheen]
            opts["sheen"] = [(_beside(l_sp, r_sp, spot), *q[1:]) for spot, q in zip(spots, sheen, strict=True)]
        common = dict(
            paint=lock.paint,
            lift=base_lift + lift_step * (j + 1),
            bulge=0.28,
            thick=0.16,
            seed=sd + 40 + j,
            tone=lock.tone + 0.06,
            density=lock.k,
            ink=ink,
            root=max(2.0, 0.25 * lock.root),
            fade=max(2.0, 0.5 * lock.fade),
            group=lock.group,
            far=lock.far,
            **opts,
        )
        if isinstance(lock, FrontLock):
            children.append(
                FrontLock(f"{lock.name}.e{j}", l_sp, r_sp, lock.depth, free=f_sp, face=lock.face, **common)
            )
        else:
            snap_m = float(np.median(lock.snap))
            nrm_m = None if lock.normal is None else np.repeat(lock.normal[-1:], len(l_sp), axis=0)
            children.append(Lock(f"{lock.name}.e{j}", l_sp, r_sp, snap=snap_m, normal=nrm_m, **common))
    return [lock, *children]


def overlap(locks):
    """The shadow of the locks above, for every point of the painted side. The closer, the darker."""
    no = len(OUT)
    ident = np.concatenate([np.full(len(lock.P) * no, i) for i, lock in enumerate(locks)])
    p = np.concatenate([lock.P[:, :no].reshape(-1, 3) for lock in locks])
    n = np.concatenate([lock.N[:, :no].reshape(-1, 3) for lock in locks])
    dist, idx = KDTree(p, leafsize=16).query(p, k=min(48, len(p)), distance_upper_bound=15.0, workers=-1)
    ok = np.isfinite(dist)
    idx = np.where(ok, idx, 0)
    dv = p[idx] - p[:, None]
    h = (dv * n[:, None]).sum(-1)
    r = np.sqrt(np.maximum((dv**2).sum(-1) - h**2, 0))
    near = np.exp(-np.maximum(h - 1, 0) / 6.0) * np.clip(1.35 - r / 5.0, 0, 1)
    val = np.where(ok & (ident[idx] != ident[:, None]) & (h > 0.7), near, 0).max(axis=1)
    ends = np.cumsum([len(lock.s) * no for lock in locks])[:-1]
    return [np.clip(gaussian_filter(q.reshape(-1, no), (1.0, 0.8)), 0, 1) for q in np.split(val, ends)]


def buried(locks, reach=1.8):
    """1 where a point lies just under another lock. An outline that swells there breaks through as black dots."""

    def finer(a):
        i = np.arange(2 * len(a) - 1)
        return 0.5 * (a[i // 2] + a[(i + 1) // 2])

    def both(a):
        return finer(np.swapaxes(finer(np.swapaxes(a[:, : len(OUT)], 0, 1)), 0, 1))

    # The very edges are left out: neighbours that meet edge to edge would erase each other's line
    keep = np.abs(finer(OUT[:, None])[:, 0]) < 0.9
    q, m, ident = [], [], []
    for i, lock in enumerate(locks):
        p, g = both(lock.P), both(lock.N)
        n = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
        n = n * np.where((n * g).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        q.append(p[:, keep].reshape(-1, 3))
        m.append(n[:, keep].reshape(-1, 3))
        ident.append(np.full(len(q[-1]), i))
    q, m, ident = np.concatenate(q), np.concatenate(m), np.concatenate(ident)
    p = np.concatenate([lock.P.reshape(-1, 3) for lock in locks])
    own = np.concatenate([np.full(lock.P.shape[0] * lock.P.shape[1], i) for i, lock in enumerate(locks)])
    dist, idx = KDTree(q, leafsize=16).query(p, k=min(40, len(q)), distance_upper_bound=4.0, workers=-1)
    ok = np.isfinite(dist)
    idx = np.where(ok, idx, 0)
    dv = p[:, None] - q[idx]
    d = (dv * m[idx]).sum(-1)
    r = np.sqrt(np.maximum((dv**2).sum(-1) - d**2, 0))
    hit = (ok & (ident[idx] != own[:, None]) & (d < -0.05) & (d > -reach) & (r < 2.0)).any(axis=1).astype(float)
    ends = np.cumsum([len(lock.P) * len(AROUND) for lock in locks])[:-1]
    return [
        np.clip(gaussian_filter1d(maximum_filter1d(h.reshape(-1, len(AROUND)), 3, axis=0), 0.7, axis=0), 0, 1)
        for h in np.split(hit, ends)
    ]


class Shelf:
    """Finished tiles packed row by row into one picture of a fixed width."""

    def __init__(self, width=4096, pad=3):
        self.width, self.pad, self.rects, self.height = width, pad, {}, 0

    def pack(self, sizes):
        """sizes maps a key to (height, width)."""
        x = y = row = 0
        for key, (h, w) in sorted(sizes.items(), key=lambda q: (-q[1][0], str(q[0]))):
            if w + 2 * self.pad > self.width:
                raise ValueError("a tile is wider than the sheet")
            if x + w + 2 * self.pad > self.width:
                x, y, row = 0, y + row, 0
            self.rects[key] = (x + self.pad, y + self.pad, w, h)
            x += w + 2 * self.pad
            row = max(row, h + 2 * self.pad)
        self.height = y + row
        return self

    def compose(self, tiles, fill):
        a = np.empty((self.height, self.width, 3), F)
        a[:] = fill
        p = self.pad
        for key, tile in tiles.items():
            x, y, w, h = self.rects[key]
            a[y - p : y + h + p, x - p : x + w + p] = raster.pad(tile, p)
        return a

    def uv(self, key, u, v):
        """Tile coordinates from its upper left corner to picture coordinates with v=1 at the top."""
        x, y, w, h = self.rects[key]
        return np.stack(
            [(x + np.clip(u, 0, 1) * w) / self.width, 1 - (y + np.clip(v, 0, 1) * h) / self.height], axis=-1
        )


def covers(locks, step=2):
    """The painted sides of settled locks as coarse quads (m,4,3). `tint.warmth` counts how much sky they hide."""
    out = []
    for lock in locks:
        i, j = (np.unique(np.r_[0:n:step, n - 1]) for n in (len(lock.P), len(OUT)))
        q = lock.P[i][:, j]
        out.append(np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], axis=2).reshape(-1, 4, 3))
    return np.concatenate(out)


def settle(locks, shell, push=None):
    """Bend every lock and find where they shade or bury each other. Call it once with all locks of a head."""
    for lock in locks:
        lock.mesh(shell, push)
    for i, (lock, cover, hidden) in enumerate(zip(locks, overlap(locks), buried(locks), strict=True)):
        lock.index, lock.cover, lock.hidden = i, cover, hidden
    return locks


# What bends a lock over the head and where it ended up. It makes no difference to the flat strip that is painted
BENT = set("P N hidden index lift snap curl bulge thick normal depth free face tilt".split())


def flat(lock):
    """A lock as its painter sees it. One that asks for more gets that, too, but then it is there for `crew.pieces` to
    see, and the strip is painted every time."""

    def more(self, name):
        setattr(self, name, getattr(lock, name))
        return getattr(self, name)

    kind = type(lock)
    strip = object.__new__(type(kind.__name__, (kind,), {"__getattr__": more}))
    for k, v in vars(lock).items():
        if k not in BENT:
            setattr(strip, k, v)
    return strip


def dress(
    locks, *, width=4096, fill=(26, 19, 25), lining=(30, 21, 29), inner=(), inside=(0.56, 0.52, 0.58), inset=0.0
):
    """Paint settled locks that share a material. Returns the picture (RGB, 0..255) and one `Piece` per group.

    lining colours the hidden side. For groups named in inner, whose inside does show, it is the lock's own
    picture at half size, darkened by `inside` (a colour factor, or a mapping from group to factor). inset leaves out
    that share of it towards both edges: a painted edge line would be a broad dark stripe there.
    """

    def paint(pair):
        lock, canvas = pair
        tile = lock.paint(canvas, lock.cover)
        half = [max(n // 2, 6) for n in tile.shape[:2]]
        return [tile, raster.shrink(tile, half)] if lock.group in inner else [tile]

    canvases = [Canvas(flat(lock)) for lock in locks]
    work = list(zip(locks, canvases, strict=True))
    painted = crew.pieces("tiles", work, lambda w: [type(w[0]), vars(w[1].lock), w[0].group in inner], paint)
    tiles: dict = {lock.index: tile for lock, (tile, *_) in zip(locks, painted, strict=True)}
    for (lock, canvas), (_, *small) in zip(work, painted, strict=True):
        vars(lock).update(vars(canvas.lock))  # should its painter have left something there
        if small:
            tone = inside.get(lock.group, (0.56, 0.52, 0.58)) if isinstance(inside, dict) else inside
            tiles["in", lock.index] = small[0] * np.array(tone, F)
    tiles["in"] = np.empty((64, 64, 3), F)
    tiles["in"][:] = lining
    shelf = Shelf(width).pack({k: t.shape[:2] for k, t in tiles.items()})
    picture = shelf.compose(tiles, fill)
    groups: dict = {}
    for lock, canvas in zip(locks, canvases, strict=True):
        i, n, nu, no = lock.index, len(lock.s), len(AROUND), len(OUT)
        f = quads(n, nu, ring=True)
        row, col = f // nu, f % nu
        v = canvas.v(lock.s)[row]
        front = np.tile(np.arange(nu), n - 1) < no - 1
        uv = shelf.uv(i, OUT[np.minimum(col, no - 1)] * 0.5 + 0.5, v)
        if ("in", i) in tiles:
            back = shelf.uv(("in", i), AROUND[col] * (0.5 - 0.5 * inset) + 0.5, v)
        else:
            back = shelf.uv("in", np.full(col.shape, 0.5), np.full(col.shape, 0.5))
        line = (lock.weight() * (1 - lock.hidden)).ravel()
        tags = dict(lock=np.full(n * nu, i), length=np.repeat(lock.s, nu))
        piece = Piece(lock.P.reshape(-1, 3), f, np.where(front[:, None, None], uv, back), line, tags)
        groups.setdefault(lock.group, []).append(piece)
    return picture, {g: join(p) for g, p in sorted(groups.items())}
