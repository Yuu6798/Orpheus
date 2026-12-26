"""All the hair of a head, from the locks that were read on its drawings.

Every lock of every drawing is first placed for itself. Where several drawings show the same hair, whole locks of the
one that shows it more squarely stay.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter, maximum_filter1d, minimum_filter1d
from scipy.spatial import KDTree

from ..craft.curves import smoothstep
from ..craft.locks import AROUND, OUT, dress
from .crown import cap, combed, rays, under_picture
from .lines import even
from .mantle import Bare, Hull, Mantle, mantles, temple
from .strands import VIEWS, Read, lock_from, middle, piece_of, rooted

A = np.array
LEAD = 0.2  # the front view rules a little beyond the place where the side view shows a lock as well


class Choice:
    """Which locks stay, when several drawings show the same hair.

    A lock is never cut: where it is worse than those of another drawing over most of its length, it is left out as a
    whole. One by one, the worst first, because the hair that a lock covered has to be covered by somebody else then.
    """

    def __init__(self, count, x0=-330.0, y0=-60.0, step=4.0, size=(260, 170)):
        self.on, self.x0, self.y0, self.step, self.size = np.ones(count, bool), x0, y0, step, size
        self.maps = {v: np.zeros((size[0] * size[1], count), bool) for v in VIEWS}
        self.rows, self.worse = [], {}  # worse: row by row, how much better another drawing covers it

    def cell(self, p, view):
        i = np.clip(((p[..., 2] - self.y0) / self.step).astype(int), 0, self.size[0] - 1)
        j = np.clip(((p[..., 1 - VIEWS[view][0]] - self.x0) / self.step).astype(int), 0, self.size[1] - 1)
        return i * self.size[1] + j

    def add(self, k, view, p, on):
        """The places of a drawing that lock k reaches. p: (rows, positions across, 3), on: which rows count."""
        n = max(2, int(np.ceil(np.linalg.norm(np.diff(p, axis=0), axis=-1).max() / self.step)))
        m = max(2, int(np.ceil(np.linalg.norm(np.diff(p, axis=1), axis=-1).max() / self.step)))
        ok = on[:-1] & on[1:]
        for a in range(n):
            q = ((1 - a / n) * p[:-1] + a / n * p[1:])[ok]
            for b in range(m):
                self.maps[view][self.cell((1 - b / m) * q[:, :-1] + b / m * q[:, 1:], view).ravel(), k] = True

    def spread(self):
        """Neighbouring cells count as reached: locks of one drawing lie edge to edge."""
        for v, g in self.maps.items():
            g = g.reshape(*self.size, -1)
            self.maps[v] = maximum_filter(g, size=(3, 3, 1)).reshape(self.size[0] * self.size[1], -1)

    def judge(self, k, view, p, weight, better):
        """better: per other drawing, by how much it shows each row of lock k more squarely (0 to 1). A lock that is
        not judged stays."""
        self.rows.append((k, weight, {v: (self.cell(p, v), b) for v, b in better.items() if v != view}))

    def settle(self, least=0.25):
        """Leaves out locks until every one that stays is worth it over the part `least` of itself. Returns the parts."""
        count = {v: g.sum(1) for v, g in self.maps.items()}
        good = np.ones(len(self.on))
        while self.rows:
            for k, w, other in self.rows:
                if self.on[k]:
                    worse = np.zeros(len(w))
                    for v, (at, b) in other.items():
                        worse = np.maximum(worse, b * smoothstep(0.35, 0.85, (count[v][at] > 0).mean(1)))
                    good[k] = (w * (1 - worse)).sum() / max(w.sum(), 1e-6)
                    self.worse[k] = worse
            k = int(np.where(self.on, good, 9).argmin())
            if good[k] >= least:
                break
            self.on[k] = False
            for v, g in self.maps.items():
                count[v] = count[v] - g[:, k]
        return good


class Places:
    """Where the hair of every drawing lies along the axis that the drawing does not show.

    `fringe`, `behind`, `rear` and what `flank` returns take points and a further step along that axis, and return the
    missing coordinate.
    """

    def __init__(self, h, head, eye):
        body, masks = h["body"], h["masks"]
        self.head, self.bare, self.hull = head, Bare(head), Hull(masks)
        self.near, self.far, split = mantles(body, head, eye, temple(h))
        self.split, self.low = split, 0.5 * (split + eye)
        self.strand, self.ear, self.rows = body["strand"], masks.get("ear"), A(body["rows"], float)
        self.front = A(body["strand0"]) if self.strand else np.zeros(len(self.rows))
        self.before = A(body["strand1"]) if self.strand else np.zeros(len(self.rows))
        self.edge = self.before + 12 if self.strand else self.before
        self.under = self.ear[0] + 15 if self.ear else eye + 40  # the layer under the locks ends at this row
        self.rim = 0.0
        if self.ear:
            on = (self.rows >= self.ear[0]) & (self.rows <= self.ear[1])
            self.rim = 5 + np.percentile(A(body["mass"])[on], 85)

    def ahead(self, y, r):
        """Whether hair hangs before the ear: where the side view shows it apart from the rest, and below the layer that
        lies under all locks. Above its end a lock lies on that layer and would sink into it. What hangs further in front
        is the fringe over the forehead, and that the front view shows by itself."""
        if not self.strand:
            return np.zeros(np.shape(y), bool)
        end = np.interp(r, self.rows, self.edge)
        end = np.minimum(end, self.rim - 5) if self.ear else end
        start = np.interp(r, self.rows, self.front) - 12
        return (y > start) & (y < end) & (r > max(self.strand[0], self.under)) & (r < self.strand[1])

    def facing(self, p, view):
        """How squarely a drawing shows these points (cosines)."""
        # In front of the hanging lock the fringe is the outside of the hair, behind it the rest
        fringe = p[:, 1] < np.interp(p[:, 2], self.rows, self.edge)
        n = np.where(fringe[:, None], self.near.normal(p), self.far.normal(p))
        return n @ A(VIEWS[view][1], float)

    def clear(self, y, x, r, gap):
        """In front of the skin wherever there is skin behind."""
        w = np.interp(r, self.head.rows, self.head.w)
        s = self.head.depth(np.clip(x, -0.97 * w, 0.97 * w), r)
        k = smoothstep(1.02, 0.94, np.abs(x) / np.maximum(w, 1)) * (r < self.head.rows[-1] - 14)
        return np.where(k > 0, np.minimum(y, y + (np.minimum(y, s - gap) - y) * k), y)

    def fringe(self, p, move=0.0):
        x, r = p[..., 0], p[..., 2]
        y = self.near.front(x, r)
        if self.strand:  # the fringe and the lock before the ear never reach behind it
            s = self.strand[0]
            y = y + np.minimum(np.interp(r, self.rows, self.edge) - y, 0) * smoothstep(s, s + 40, r)
        return self.clear(y + move, x, r, 6.0)

    def gate(self, y, r):
        """Beside the ear this hair begins behind it, where the side view shows its edge."""
        if not self.ear:
            return y
        a, b = self.ear
        k = smoothstep(a - 110, a - 45, r) * smoothstep(b + 45, b + 10, r)
        return y + np.maximum(self.rim - y, 0) * k

    def behind(self, p, move=0.0):
        x, r = np.abs(p[..., 0]), p[..., 2]
        y = self.far.front(x, r)
        w = np.interp(r, self.far.rows, self.far.W)
        # Beside and behind the neck the inner side of the hanging hair shows
        inner = 0.9 * np.maximum(0.60 * w - x, 0) * smoothstep(self.low + 60, self.low + 120, r)
        return np.minimum(
            self.gate(y + inner + move, r), self.far.back(x, r) - 4
        )  # but it never comes out at the back

    def rear(self, p, move=0.0):
        return self.gate(self.far.back(p[..., 0], p[..., 2]), p[..., 2])

    def skull_side(self, y, r):
        """Half the width of the skull at a depth."""
        w, f, m, b, p = (self.bare(r, k) for k in "wfmbp")
        d = np.where(y < m, (m - y) / np.maximum(m - f, 1), (y - m) / np.maximum(b - m, 1))
        return w * np.clip(1 - np.clip(d, 0, 1) ** p, 0, 1) ** (1 / p)

    def flank(self, sign):
        def place(p, move=0.0):
            y, r = p[..., 1], p[..., 2]
            x = np.maximum(self.near.side(y, r) - 7, self.far.side(y, r))
            x = x - 10 * smoothstep(16, 0, x) * smoothstep(150, 110, r)  # both sides overlap along the crown
            # Deeper into the hair only before the face, where nothing but the fringe is, and before the ear
            face = smoothstep(
                15, -10, y - (np.interp(r, self.rows, self.before) if self.strand else self.bare(r, "f"))
            )
            deeper = np.maximum(x + sign * move * face, np.minimum(x, self.skull_side(y, r) + 5))
            return sign * np.where(sign * move < 0, deeper, x + sign * move)

        return place


class Bounds:
    """No lock stands further out than the outlines that the drawings show, and none goes under the skin."""

    def __init__(self, places, eye):
        near, far = places.near, places.far
        self.near, self.bare, self.last, self.eye = near, places.bare, places.head.rows[-1], eye
        wide = np.maximum(near.W, np.interp(near.rows, far.rows, far.W))
        front = np.minimum(near.F, np.interp(near.rows, far.rows, far.F))
        back = np.maximum(near.B, np.interp(near.rows, far.rows, far.B))
        self.outline = []
        for axis, lo, hi in ((0, -wide, wide), (1, front, back)):
            top = np.linspace(lo[0], hi[0], 64)[1:-1]  # the first row is as wide as the crown is flat
            ring = np.column_stack(
                [np.r_[lo[::-1], top, hi], np.r_[near.rows[::-1], np.full(len(top), near.rows[0]), near.rows]]
            )
            self.outline.append((axis, lo, hi, ring, KDTree(ring, leafsize=16)))

    def inside(self, p, free, soft=3.0):
        """Pulls points back over the outlines, but for tips that leave them (free 1)."""
        p, near = p.copy(), self.near
        for axis, lo, hi, ring, tree in self.outline:
            a, r = p[..., axis], p[..., 2]
            out = (a < np.interp(r, near.rows, lo)) | (a > np.interp(r, near.rows, hi)) | (r < near.top)
            out &= r < near.end - 8
            if not out.any():
                continue
            q = np.stack([a, r], -1)[out]
            d, i = tree.query(q)
            c = ring[i]
            t = np.where(d > 1e-6, soft * (1 - np.exp(-d / soft)) / np.maximum(d, 1e-6), 1.0)
            t = 1 + (t - 1) * (1 - np.broadcast_to(free[:, None], a.shape)[out])
            q = c + (q - c) * t[:, None]
            p[..., axis][out], p[..., 2][out] = q[:, 0], q[:, 1]
        return p

    def outward(self, p, gap):
        """Moves points out until they lie `gap` over the skin."""
        r = np.clip(p[..., 2], 60, self.last)
        w, f, m, b, e = (self.bare(r, k) for k in "wfmbp")
        d = np.where(p[..., 1] < m, m - f, b - m)
        v = (np.abs(p[..., 0]) / (w + gap)) ** e + (np.abs(p[..., 1] - m) / (d + gap)) ** e
        k = np.maximum(v, 1e-6) ** (-1 / e)
        k = (np.clip(k, 1, 1.35) - 1) * smoothstep(70, 110, p[..., 2])
        k = 1 + k * smoothstep(self.eye + 60, self.eye + 20, p[..., 2])
        q = p.copy()
        q[..., 0] *= k
        q[..., 1] = m + (p[..., 1] - m) * k
        return q

    def __call__(self, p, lock):
        """The points of a lock in bounds, however deep it lies among the others."""
        gap = 2.6 + 0.3 * np.clip(lock.lift + 12, 0, 14)[:, None] + 0.8 * (np.arange(p.shape[1]) < len(OUT))
        p = self.inside(p, lock.free)
        if lock.strip:
            p[..., 0] = lock.strip(p[..., 0], p[..., 2], soft=3.0)
        for ornament, side in lock.past:
            p[..., 0] = ornament.past(p, side)
        return self.outward(p, gap)


class Strip:
    """The run of hair that the front view shows, row by row, where a lock hangs before the ear. A lock that is wide from
    the side and narrow from the front hangs edge on there: it is turned until it fits in, not cut."""

    def __init__(self, row, ends):
        i = np.argsort(row)
        self.row, self.ends = row[i], [gaussian_filter1d(v[i], 2.0, mode="nearest") for v in ends]

    def __call__(self, x, r, margin=0.0, soft=0.0):
        """What is outside comes in: up to the margin, or so that no more than `soft` stays outside and things that lie
        on each other keep their order."""
        s, e = (np.interp(r, self.row, v) for v in self.ends)
        margin = np.minimum(margin, 0.25 * (e - s))
        out = x - np.clip(x, s + margin, e - margin)
        if soft:
            out -= np.sign(out) * soft * (1 - np.exp(-np.abs(out) / soft))
        a, b = self.row[[0, -1]]
        return x - out * smoothstep(a - 24, a, r) * smoothstep(b + 24, b, r)

    def turned(self, place, margin=4.0):
        return lambda p, move=0.0: self(place(p, move), p[..., 2], margin)


class Beside:
    """An ornament that the front view shows before all hair although some hair hangs in front of it, like an earring
    behind the lock before the ear. That hair passes beside it. q: an entry of `parts.json`."""

    def __init__(self, q, step=4.0, reach=40.0):
        e = np.concatenate([even(v, 1.0, closed=True) for v in q["paint"]["edge"]])
        near = {r: e[np.abs(e[:, 1] - r) <= step, 0] for r in np.arange(e[:, 1].min(), e[:, 1].max() + step, step)}
        near = {r: v for r, v in near.items() if len(v)}  # it may be drawn in two parts, one below the other
        self.row = A(list(near))
        lo = minimum_filter1d([v.min() for v in near.values()], 9)
        hi = maximum_filter1d([v.max() for v in near.values()], 9)
        self.ends = [gaussian_filter1d(v, 2.0, mode="nearest") for v in (lo, hi)]
        self.face, self.reach = q["at"][1] - 14.0, reach  # as thick as a small ornament is

    def shown(self, p):
        """Its two edges at these points, and how much it counts there: not for what lies on it or far before it."""
        x, y, r = p[..., 0], p[..., 1], p[..., 2]
        a, b = self.row[[0, -1]]
        k = smoothstep(a - self.reach, a, r) * smoothstep(b + self.reach, b, r)
        return x, *(np.interp(r, self.row, v) for v in self.ends), k * ((y < self.face - 8) & (y > self.face - 90))

    def side(self, p, most=16.0):
        """Where a lock passes: 1 on the character's left, -1 on the right, 0 when it is not in the way, or hangs right
        over it. p: its points, row by row."""
        x, lo, hi, k = self.shown(p)
        on = (k > 0.99).any(1) & (x.max(1) > lo.min(1)) & (x.min(1) < hi.max(1))
        if not on.any():
            return 0
        c = x[on].mean(1)
        right, left = (c - lo[on].mean(1)).max(), (hi[on].mean(1) - c).max()
        return 0 if min(right, left) > most else -1 if right < left else 1

    def past(self, p, side, soft=3.0):
        """The points of a lock beside it. What lay on each other keeps its order."""
        x, lo, hi, k = self.shown(p)
        d = np.maximum((hi - x) if side > 0 else (x - lo), 0)
        return x + side * k * (d - soft * (1 - np.exp(-d / soft)))


@dataclass
class Found:
    """One lock of one drawing, and what the other drawing says about it."""

    key: str  # which reading it comes from
    view: str  # the side that it was drawn from
    place: Callable
    shell: Mantle
    lift: float
    index: int
    entry: dict  # what was read
    middle: np.ndarray  # its middle line in the round
    wide: np.ndarray
    move: np.ndarray  # how far it goes along the axis that its drawing does not show
    free: np.ndarray  # 1 where it leaves the outline
    ebb: np.ndarray  # 1 where another drawing shows that it cannot be
    pulled: tuple  # how much of its left and its right half is left, or (None, None)
    points: np.ndarray
    strip: Strip | None  # where the front view shows it before the ear


def across(q, view, place, move, at=(-0.8, -0.4, 0.0, 0.4, 0.8)):
    """Points of a lock in the round, several across every row."""
    axis = VIEWS[view][0]
    left, right = A(q["left"], float), A(q["right"], float)
    u = 0.5 + 0.5 * A(at)
    v = left[:, None] * (1 - u)[None, :, None] + right[:, None] * u[None, :, None]
    p = np.zeros((*v.shape[:2], 3))
    p[..., 1 - axis], p[..., 2] = v[..., 0], v[..., 1]
    p[..., axis] = place(p, np.reshape(np.broadcast_to(move, len(left)), (-1, 1)))
    return p


def steps(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1)


def find(places, eye, key, view, place, shell, lift, index, q):
    """Where a lock lies, and where the other drawing shows that it cannot be. None when it is no lock."""
    c, w = middle(q, view, place)
    axis, hull, shown = VIEWS[view][0], places.hull, places.ear
    if w.max() < 3.5 and not (axis == 1 and (np.abs(c[:, 0]) > np.interp(c[:, 2], shell.rows, shell.W) + 3).any()):
        return None  # a single hair: nothing says how far out it is
    if steps(0.5 * (A(q["left"]) + A(q["right"]))).sum() < 0.9 * w.max():
        return None  # wider than long: no lock, but a place where the reading got lost
    if q["fill"] and steps(c).sum() < 100:
        return None  # a patch between two locks: the layer underneath has its colour
    back = dict(least=20.0, stay=120.0) if key == "back" and shown else {}
    out_way = {"left": 1, "right": -1}.get(view, 0)
    before = places.ahead(c[:, 1], c[:, 2])
    before &= before.sum() > 4  # a tip that only just hangs there says nothing
    drawn = "side" if axis == 1 else hull.layer(c[:, 0], c[:, 2], before)
    move, off = hull.path(drawn, c[:, axis], c[:, 2], out=out_way, **back)
    if view == "rear":
        move = np.zeros(len(c))
    fringe = np.asarray(drawn) == "fringe"
    strip = None
    if fringe.any():
        strip = Strip(c[fringe, 2], hull.nearest("fringe", (c[:, 0] + move)[fringe], c[fringe, 2]))
        place = strip.turned(place)
    if key == "bangs":
        move = move + hull.rest(c[:, 1] + move, c[:, 2], np.linspace(0, 1, len(c)))
    c, _ = middle(q, view, place, move)

    # A tip that leaves the outline is drawn on this view alone. It is free from a little before that place on
    if axis == 1:
        out_by = np.abs(c[:, 0]) - np.interp(c[:, 2], shell.rows, shell.W)
    else:
        out_by = np.where(np.median(w) < 12, c[:, 1] - np.interp(c[:, 2], shell.rows, shell.B), -99.0)
    s = np.r_[0, np.cumsum(steps(c))]
    free = np.zeros(len(s))
    gone = np.flatnonzero(out_by > 3)
    if len(gone) and gone[-1] >= 0.85 * (len(s) - 1):  # out there up to its very tip, not only in passing
        runs = np.split(gone, np.flatnonzero(np.diff(gone) > 3) + 1)
        free = smoothstep(-60, -20, s - s[runs[-1][0]])

    ebb = np.zeros(len(s))
    if view != "front":  # the other drawing shows skin here
        ebb = np.maximum(ebb, smoothstep(4, 12, off))
    else:  # or an ear, on the side that was drawn
        bounds = (3, 9) if key == "back" else (10, 22)
        side = smoothstep(0.0, 0.25, places.facing(c, "left") - places.facing(c, view))
        ebb = np.maximum(ebb, smoothstep(*bounds, off) * side)
    if "own" in q:  # nor is there hair where its own drawing has none
        own = np.interp(np.linspace(0, 1, len(c)), np.linspace(0, 1, len(q["own"])), q["own"])
        ebb = np.maximum(ebb, smoothstep(0.45, 0.20, own))
    if key == "back":  # behind the ear, the jaw and the neck it was never drawn
        below = shown[0] if shown else eye - 30
        ebb = np.maximum(ebb, A(q["hidden"]) * smoothstep(below - 12, below + 12, c[:, 2]))
    pulled = None, None
    if axis == 0:  # nor may its edges lie on what the front view shows as skin
        u = np.linspace(0, 1, 9)
        p = across(q, view, place, move, np.r_[-u[::-1], u[1:]])
        behind = p[..., 1] > np.interp(p[..., 2], places.far.rows, places.near.mid) - 10
        whole, layer = (hull.drawn(k, p[..., 0], p[..., 2]) > 0.65 for k in ("front", "fringe"))
        on = np.where(fringe[:, None], layer, whole) | behind
        halves = ((np.cumprod(v, 1).sum(1) - 1).clip(0) / 8 for v in (on[:, 8::-1], on[:, 8:]))
        calm = (minimum_filter1d(v, 3, mode="nearest") for v in halves)
        pulled = tuple(gaussian_filter1d(v, 1.2, mode="nearest").clip(0.02, 1) for v in calm)
        ebb = np.maximum(ebb, 1 - smoothstep(0.04, 0.30, 0.5 * (pulled[0] + pulled[1])))
    points = across(q, view, place, move)
    return Found(key, view, place, shell, lift, index, q, c, w, move, free, ebb, pulled, points, strip)


def choose(places, found):
    """Where several drawings show the same hair, whole locks of the better one stay."""
    choice = Choice(len(found))
    for k, f in enumerate(found):
        choice.add(k, f.view, f.points, (f.ebb < 0.4) & (f.free < 0.5))
        own = places.facing(f.middle, f.view)
        # What the fringe hides was never drawn
        shown = f.wide * (1 - f.ebb) * (1 - f.free) * (1 - 0.9 * A(f.entry["hidden"]) if f.key == "back" else 1.0)
        better = {}
        for v in VIEWS:
            if v != f.view:
                lead = LEAD * ((v == "front") - (f.view == "front"))
                better[v] = smoothstep(0.0, 0.25, places.facing(f.middle, v) - own + lead)
        choice.judge(k, f.view, f.points, shown, better)
    choice.spread()
    return choice, choice.settle()


def stretches(f, least=0.12):
    """The parts of a lock that no other drawing speaks against, as (first, last) row, and the smoothed ebb."""
    ebb = gaussian_filter1d(f.ebb * (1 - f.free), 1.5, mode="nearest")
    thread = (ebb > 0.5) & ((1 - ebb) * f.wide < 3)  # so little is left that it would be a loose hair
    out = []
    for a, b in np.flatnonzero(np.diff(np.r_[0, ((ebb < 0.93) & ~thread).astype(int), 0])).reshape(-1, 2):
        a, b = max(a - 1, 0), min(b, len(ebb) - 1)
        kept = ((1 - ebb) * f.wide)[a : b + 1].sum()
        out.append((a, b) if b - a >= 4 and kept >= max(least * f.wide.sum(), 40) else None)
    return out, ebb


def blunt(q, ebb, least=5.0):
    """How much a lock has to narrow, row by row, so that it is not cut off straight. A tip that was drawn stays as it
    is: two strips of one lock share the edge between them, and narrowed they would show the skin there."""
    s = np.r_[0, np.cumsum(steps(0.5 * (q["left"] + q["right"])))]
    left, drawn = s[-1] - s, np.linalg.norm(q["left"] - q["right"], axis=1)
    wide = drawn * (1 - ebb)
    most = wide[-max(3, len(wide) // 6) :].max()
    if most <= least:
        return np.zeros(len(s))
    straight = smoothstep(0.75, 0.95, np.interp(0.25 * most, left[::-1], wide[::-1]) / most)
    reach = (0.8 + 0.5 * straight) * most
    want = max(most, wide[left < reach].max()) * np.sqrt(np.clip(left / reach, 0, 1))
    return np.where((left < reach) & (drawn > 1e-3), 1 - np.clip(want / np.maximum(drawn, 1e-3), 0, 1), 0.0)


def head_of_hair(h, head, eye, density=3.2, worn=()):
    """All locks of a head from the reading h. head: see `bust.Head`. eye: the row of the eyes. worn: the ornaments of
    `parts.json`.

    Returns the locks, the piece underneath with its picture, and per reading how many locks of it stayed.
    """
    places = Places(h, head, eye)
    near, far, bounds = places.near, places.far, Bounds(places, eye)
    paint, line = Read(h["ink"], h["levels"], h["grain"]), h["rim"]["width"]
    # Both drawings show the one place where the hair starts
    a, b = h["root"], h["side_root"]
    start = A([a[0], b[0], 0.5 * (a[1] + b[1])], float)
    source = {"front": (start, a), "left": (start, b), "right": (start, b)}
    # One that the side view does not show lies on the hair
    hung = [q for q in worn if q["kind"] == "cushion" and q["view"] == "front" and q["at"][1] is not None]
    hung = [Beside(q) for q in hung if max(q["wide"]) < 80]

    found, kept, most = [], {}, {}
    for key, view, place, shell, lift in (
        ("rear", "rear", places.rear, far, -1.0),
        ("left", "left", places.flank(1), far, 1.0),
        ("mirror", "right", places.flank(-1), far, 1.0),
        ("back", "front", places.behind, far, 2.0),
        ("bangs", "front", places.fringe, near, 5.0),
    ):
        entries = h.get("left" if key == "mirror" else key) or (combed(h, far) if key == "rear" else None)
        if not entries:
            continue
        kept[key], most[key] = [0, len(entries)], max(q["over"] for q in entries)
        for i, q in enumerate(entries):
            f = find(places, eye, key, view, place, shell, lift, i, q)
            if f is not None:
                found.append(f)

    choice, good = choose(places, found)
    out = []
    for k, f in enumerate(found):
        if not choice.on[k] and f.free.max() < 0.5:  # a flick beside the outline is drawn nowhere else
            continue
        parts, ebb = stretches(f)
        worse = gaussian_filter1d(choice.worse.get(k, np.zeros(len(ebb))), 2.0, mode="nearest")
        # The less of it another drawing leaves to a lock, the deeper it lies as a whole. And of two locks the one that
        # was seen more squarely lies above
        own = (places.facing(f.middle, f.view) * f.wide * (1 - ebb)).sum()
        own = float(own / max((f.wide * (1 - ebb)).sum(), 1e-6))
        order = 6.0 * (f.entry["over"] + 1) / (most[f.key] + 1) if not f.entry["fill"] else -3.0
        group = {"bangs": "front", "left": "side", "mirror": "side"}.get(f.key, f.key)
        for n, part in enumerate(parts):
            if part is None:
                continue
            entry, at = piece_of(f.entry, *part, *f.pulled)
            under = 0.0
            if part[0] == 0 and f.middle[0, 2] > f.shell.top + 60 and np.linalg.norm(f.middle[0] - start) > 70:
                seen = {"front": "front", "left": "side", "right": "side"}.get(f.view)
                entry, at, under = rooted(entry, at, seen and partial(places.hull.drawn, seen))
            row, eb, free, deep = (
                np.interp(at, np.arange(len(v)), v) for v in (f.middle[:, 2], ebb, f.free, worse)
            )
            high = 0.3 + 0.7 * smoothstep(f.shell.top + 10, f.shell.top + 90, row)  # flat over the crown
            up = (f.lift + order) * high + 7.0 * smoothstep(0.70, 0.97, own) * (f.key != "bangs")
            up = up - (4.0 * smoothstep(0.92, 0.55, good[k]) + 10.0 * deep) * (1 - free)
            lock = lock_from(
                f"{f.key}.{f.index}" + ("" if n == 0 else "bcdefgh"[min(n - 1, 6)]),
                entry,
                f.view,
                f.place,
                move=np.interp(at, np.arange(len(f.move)), f.move),
                ebb=np.maximum(eb, blunt(entry, eb)),
                free=free,
                lift=up,
                paint=paint,
                group=f"hair.{group}",
                mirror=f.key == "mirror",
                source=source.get(f.view),
                seed=len(out),
                shell=f.shell,
                density=density,
                bulge=0.12,
                thick=0.10,
                root=10.0,
                fade=16.0,
                edge=0.36 * line,
                pen=(line / 1.25) ** 0.5,
                shadow=0.10,
            )
            lock.good, lock.push, lock.under, lock.strip = float(good[k]), bounds, under, f.strip
            lock.past = [(v, side) for v in hung if (side := v.side(f.points))]
            # The fringe only where it begins: further down it hangs before the forehead
            lock.solid = f.shell.top + 65 if f.key == "bangs" else f.shell.low + 25
            out.append(lock)
            kept[f.key][0] += n == 0
    look = dict(paint=paint, density=density, root=4.0, fade=8.0, edge=0.32 * line, shadow=0.0)
    out += rays(h, far, start, min(places.split, eye) - 130, **look)
    beside = places.under if places.ear else None
    low = cap(far, -5.0, h["masks"], places.clear, eye + 40, places.hull.loose(), start, beside=beside)
    low.points[:] = bounds.outward(low.points, 1.6)
    return out, (low, under_picture(h, far)), {k: tuple(v) for k, v in kept.items()}


def finish(locks, palette, width=4096):
    """Bend the locks each on its own shell and paint them. Returns the picture and one piece per group.

    palette: the colours of the hair from dark to bright. The side of a lock that faces the head is as much darker than
    its front as the darkest colour is darker than the middle one.
    """
    for i, lock in enumerate(locks):
        lock.mesh(lock.shell, lock.push)
        lock.index, lock.cover, lock.hidden = i, None, np.zeros((len(lock.s), len(AROUND)))
    dark, _, fill, middle = palette[:4]
    inside = tuple(0.5 + 0.5 * a / max(b, 1) for a, b in zip(dark, middle, strict=True))
    lining, groups = tuple(0.9 * v for v in dark), {lock.group for lock in locks}
    return dress(locks, width=width, fill=tuple(fill), lining=lining, inner=groups, inside=inside, inset=0.3)
