"""One chain or ribbon around the head from the stretches of it that the drawings show.

A drawing shows a stretch of a cord and the pendants on it. The cord becomes one band, pulled tight over the hair as it
was built, and every pendant hangs from its own place. What no drawing shows goes on like the stretch beside it. A cord
is round, and a wide one is flat: it lies on the hair from its upper edge to the lower one.
"""

from copy import copy
from dataclasses import dataclass
from itertools import cycle

import numpy as np
from scipy import ndimage as N

from ..craft.fitting import Band
from ..craft.pieces import Piece, join
from ..craft.trims import tube
from .maps import painted
from .solids import around, blown, field_of, mesh_of, on_box

STEP = 0.5
DEPTH = 4.0  # half the thickness that a pendant can have
TURNS = 360  # directions in which a band is known
SWING = 60.0  # degrees: a chain does not go up and down within less
UNDER = 5  # degrees that it runs on below what covers it
FLAT = 2.0  # half the thickness that a cord can have


def runs(on, bridge=0):
    """(first, last + 1) of every stretch of True. Gaps up to `bridge` count as part of it."""
    ends = np.flatnonzero(np.diff(np.r_[0, np.asarray(on, int), 0])).reshape(-1, 2)
    out = [list(ends[0])] if len(ends) else []
    for a, b in ends[1:]:
        if a - out[-1][1] <= bridge:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def follow(cols, mid, steep=2.0):
    """The columns of a line without those that belong to something else: from its longest stretch to both sides, no
    steeper than `steep`. mid: the row in every column."""
    a, b = max(np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1), key=len)[[0, -1]]
    out = list(range(a, b + 1))
    for way in (cols[cols > b], cols[cols < a][::-1]):
        last = b if len(way) and way[0] > b else a
        for c in way:
            if abs(mid[c] - mid[last]) <= steep * abs(c - last) + 2:
                out.append(c)
                last = c
    return np.sort(out)


@dataclass
class Pendant:
    """What hangs at one place of a cord, bead and all."""

    at: float  # where along the drawing
    row: float  # the row of the cord there
    bead: tuple  # from where to where the bead covers the cord
    field: np.ndarray  # its outline, see `solids.field_of`
    corner: tuple  # where the field starts
    deep: float  # how far it hangs down
    whole: bool = True  # nothing of it is missing in the drawing, and nothing else sticks to it
    plain: bool = True  # no larger than the others: one that may be repeated


def evenness(field):
    """How much an outline and its own mirror picture share, at the axis where that is most: 1 for an even one."""
    on = np.pad(field > 0.5, ((0, 0), (field.shape[1], field.shape[1])))
    share = [
        (on & (v := np.roll(on[:, ::-1], k, axis=1))).sum() / (on | v).sum()
        for k in range(-on.shape[1] // 3, on.shape[1] // 3)
    ]
    return max(share)


class Strand:
    """A stretch of a chain as one drawing shows it. paint: its reading, see `maps.paint`."""

    def __init__(self, paint):
        self.paint = paint
        a, x0, y0 = field_of(paint, STEP)
        m = a > 0.5
        name, n = N.label(m, np.ones((3, 3)))
        ends = [np.nonzero(name == i + 1)[1] for i in range(n)]
        ends = sorted(((v.min(), v.max(), i + 1) for i, v in enumerate(ends)), key=lambda q: q[0] - q[1])
        main, taken = np.zeros_like(m), np.zeros(m.shape[1], bool)
        for a0, a1, i in ends:  # the cord, and where it goes on behind something: what hangs from it lies below it
            if not taken[a0 : a1 + 1].any():
                main |= name == i
                taken[a0 : a1 + 1] = True
        cols = np.flatnonzero(main.any(0))
        top = main.argmax(0)
        run = (~main & (np.arange(len(m))[:, None] > top)).argmax(0) - top
        # Where nothing hangs the drawing is as thick as the cord. There it tells the row of the middle
        mid = top + 0.5 * (run - 1)
        cord = follow(cols[run[cols] < 1.7 * np.percentile(run[cols], 30)], mid)
        self.thick = float(np.median(run[cord])) * STEP
        mid = np.interp(np.arange(m.shape[1]), cord, mid[cord])
        mid = N.gaussian_filter1d(N.median_filter(mid, int(6 / STEP) + 1, mode="nearest"), 2 / STEP, mode="nearest")
        cols = np.arange(max(cord[0] - int(4 / STEP), cols[0]), min(cord[-1] + int(4 / STEP), cols[-1]) + 1)
        self.x, self.rows = x0 + cols * STEP, y0 + mid[cols] * STEP
        gaps = [q for q in runs(~taken[cols]) if q[1] - q[0] > 2 / STEP]
        self.gaps = [(self.x[a], self.x[b - 1]) for a, b in gaps]  # something else lies before the cord there
        high = np.where(main.any(0), mid - top, 0) * STEP
        low = (len(m) - 1 - m[::-1].argmax(0) - mid) * STEP * m.any(0)
        hangs = low > 2.2 * self.thick + 1
        hangs[: max(cols[0] - int(4 / STEP), 0)] = hangs[cols[-1] + int(4 / STEP) :] = False
        self.pendants = [
            self._pendant(a, m, mid, high, *q, x0, y0) for q in runs(hangs, int(2 / STEP)) if q[1] - q[0] > 2 / STEP
        ]
        if self.pendants:  # whole is what looks like the others. A larger one may be meant so, if it is even
            size = np.array([self._size(q) for q in self.pendants])
            share = size / np.median(size, axis=0)
            for q, s in zip(self.pendants, share, strict=True):
                there = (q.field > 0.5).any(1)
                holes = runs(~there[there.argmax() : len(there) - there[::-1].argmax()])
                torn = max((b - a for a, b in holes), default=0) * STEP > 3
                q.plain = bool(np.all(s < 1.45))
                q.whole = bool(np.all(s > 0.65)) and not torn and (q.plain or evenness(q.field) > 0.6)

    @staticmethod
    def _size(q):
        """Area, height and width."""
        on = q.field > 0.5
        return on.sum() * STEP**2, q.deep, on.any(0).sum() * STEP

    def _pendant(self, a, m, mid, high, i, j, x0, y0):
        """The pendant that hangs down between two columns, with the bead that it hangs from."""
        row = np.arange(len(m))[:, None]
        w = int(3 / STEP)
        near = slice(max(i - w, 0), j + w)
        k = near.start + int(np.argmax(N.gaussian_filter1d(high, 1.5 / STEP)[near]))
        round_ = high > 0.5 * self.thick + 0.5
        if round_[k]:
            b0, b1 = next(q for q in runs(round_) if q[0] <= k < q[1])
        else:  # it hangs from the cord itself, there where it begins
            link = m & (row > mid + self.thick / STEP) & (row < mid + (self.thick + 6) / STEP)
            at = np.flatnonzero(link[:, i:j].any(0))
            k = i + int(np.median(at)) if len(at) else (i + j) // 2
            b0 = b1 = k
        c0, c1 = max(min(i, b0) - 1, 0), max(j, b1) + 1
        on = row > mid + (0.5 * self.thick + 0.5) / STEP
        on[:, b0:b1] = True
        mask = np.zeros_like(m)
        mask[:, c0:c1] = (m & on)[:, c0:c1]
        name, _ = N.label(mask, np.ones((3, 3)))
        size = np.bincount(name.ravel())
        mask &= size[name] * STEP**2 > 4
        r = np.flatnonzero(mask.any(1))
        r0, r1 = max(r[0] - 2, 0), r[-1] + 3
        c0, c1 = max(c0 - 2, 0), c1 + 2
        soft = np.where(N.binary_dilation(mask), a, 0)[r0:r1, c0:c1]
        return Pendant(
            at=x0 + (0.5 * (b0 + b1 - 1) if b1 > b0 else k) * STEP,
            row=y0 + mid[k] * STEP,
            bead=(x0 + b0 * STEP, x0 + b1 * STEP),
            field=soft,
            corner=(x0 + c0 * STEP, y0 + r0 * STEP),
            deep=float((r[-1] - mid[k]) * STEP),
        )

    def row(self, x):
        """The row of the cord, nan beside the drawing and where something else lies before it."""
        row = np.interp(x, self.x, self.rows, left=np.nan, right=np.nan)
        for a, b in self.gaps:
            row = np.where((x >= a) & (x <= b), np.nan, row)
        return row

    def stretches(self):
        """The parts of the cord between two beads, or all of it."""
        cuts, first, last = sorted([q.bead for q in self.pendants] + self.gaps), self.x[0], self.x[-1]
        end = min(0.5 * self.thick, 0.25 * (last - first)) if self.thick > 12 else 2  # a ribbon may have round ends
        if self.gaps:
            cuts = [(first, first + end - 1), *cuts, (last - end + 1, last)]
        between = [(p[1] + 1, q[0] - 1) for p, q in zip(cuts, cuts[1:], strict=False)]
        return [v for v in between if v[1] - v[0] > 4] or [(first + end, last - end)]

    def cord(self, picture, px, stretch, count, wide=12):
        """Colours of a part of the cord, (wide, count, 3): from its upper edge to the lower one, and along it."""
        x = np.linspace(*stretch, count)
        slope = np.interp(x, self.x, np.gradient(self.rows, self.x))
        off = np.linspace(-0.42, 0.42, wide)[:, None] * self.thick * np.sqrt(1 + slope**2)
        b = self.paint["box"]
        at = [
            (np.interp(x, self.x, self.rows) + off - b[1]) * px - 0.5,
            np.broadcast_to((x - b[0]) * px - 0.5, off.shape),
        ]
        return np.stack([N.map_coordinates(picture[..., i], at, order=1, mode="nearest") for i in range(3)], -1)


def settled(values, weight):
    """The calmest closed line through values that count as much as their weight. It bridges what nobody knows."""
    n = len(values)
    bend = np.eye(n)
    for _ in range(3):
        bend = np.roll(bend, -1, axis=0) - bend
    stiff = (SWING * n / 360 / (2 * np.pi)) ** 6
    return np.linalg.solve(np.diag(weight) + stiff * bend.T @ bend, weight * values)


class Ring:
    """Where a chain runs. front: a `Strand`, sides: those of the left view, hair: a `fitting.Reach`."""

    def __init__(self, front, sides, hair):
        self.front, self.sides, self.hair = front, sides, hair
        self.half = 0.5 * front.thick
        self.lift = min(self.half, FLAT) + 1.0
        self.thick = self.lift + min(self.half, FLAT)  # how far it stands out of the hair
        strands = [front, *sides]
        deep = max((q.deep for s in strands for q in s.pendants), default=0.0)
        angle = np.arange(TURNS) * 360 / TURNS
        ahead = np.cos(np.radians(angle))
        row = np.full(TURNS, float(np.median(np.concatenate([s.rows for s in strands]))))
        for _ in range(16):  # where it runs tells what the drawings say, and that tells where it runs
            p = Band(hair, row).at(angle, lift=self.lift)
            # A drawing counts as much as it looks straight at the place. They need not agree: no two drawings do
            said = [(front.row(p[:, 0]), np.maximum(ahead, 0) ** 2)]
            said += [(s.row(p[:, 1]), 1 - ahead**2) for s in sides]
            weight = np.array([np.where(np.isfinite(v), w, 0) for v, w in said])
            total = weight.sum(0)
            mean = (weight * np.nan_to_num([v for v, _ in said])).sum(0) / np.maximum(total, 1e-9)
            row = 0.4 * row + 0.6 * settled(mean, total)
        # The band is its upper edge, and from there on down everything lies on the hair or hangs plumb
        self.band, known = Band(hair, row - self.half, deep=deep + self.half), total > 1e-3
        self.angle = (angle + 180) % 360 - 180
        low, high = np.min(self.angle[known]), np.max(self.angle[known])
        # A ring where it was drawn far enough around the back. If it ends at all, it does there: what lies before it
        # in a drawing does not cut it
        self.closed = bool(sides) and max(-low, high) > 130
        self.shown = self.free = (self.angle >= low) & (self.angle <= high) | self.closed
        self.dip = np.zeros(TURNS)

    def outside(self):
        """Points of the side of the cord that is seen, close to each other."""
        angle, drop = np.arange(0, 360, 0.5), np.linspace(0, 2 * self.half, 2 + round(self.half))
        angle = angle[self.shown[angle.astype(int)]]
        lift = self.height(angle) + self.thick - self.lift
        return self.band.at(angle[:, None], drop, lift[:, None]).reshape(-1, 3)

    def under(self, over):
        """The chain with something worn on top of it. It ends there, as it does in the drawings: nothing hangs from it
        any more, and its cord goes down under that thing, but not into the hair, and ends a little further in, where
        nobody sees that it does. The tip of a petal that lies in the hair itself covers nothing. over: a
        `fitting.Reach`."""
        angle = np.arange(TURNS) * 360 / TURNS
        p = self.band.at(angle, np.array([[0], [1], [2]]) * self.half)
        room, high = self.hair.above(p), over.above(p)  # how deep the hair lies under it, and that thing
        on = over.covers(angle, p[1, :, 2]) & (high[1] < room[1] - 1)
        on = N.binary_closing(np.tile(on, 3), np.ones(9))
        deep = N.binary_erosion(on, np.ones(2 * UNDER + 1))
        on, deep = (v[TURNS : 2 * TURNS] for v in (on, deep))
        dip = N.maximum_filter1d(np.where(on, np.maximum(high.max(0) + 2 * self.lift, 0), 0), 5, mode="wrap")
        most = N.minimum_filter1d(room.min(0), 5, mode="wrap")
        dip, most = (N.gaussian_filter1d(v, 1.0, mode="wrap", truncate=2.0) for v in (dip, most))
        out = copy(self)
        out.dip = np.minimum(dip, most)
        out.free, out.shown = self.shown & ~on & (out.dip < 1), self.shown & ~deep
        return out

    def height(self, angle):
        """How far the middle of the cord lies over the band."""
        return self.lift - np.interp(
            np.asarray(angle) % 360, np.arange(TURNS + 1) * 360 / TURNS, np.r_[self.dip, self.dip[0]]
        )

    def facing(self, x):
        """The angles at which the front view shows places across."""
        a = np.linspace(-100, 100, 401)
        p = self.band.at(a, self.half, self.lift)[:, 0]
        i = slice(int(np.argmin(p)), int(np.argmax(p)) + 1)
        return np.interp(x, p[i], a[i])

    def beside(self, y):
        """The angles at which the side view shows places from front to back."""
        a = np.linspace(0, 180, 361)
        p = self.band.at(a, self.half, self.lift)[:, 1]
        i = slice(int(np.argmin(p)), int(np.argmax(p)) + 1)
        return np.interp(y, p[i], a[i])

    def places(self):
        """Every pendant as (place along the band, strand, pendant, mirrored), in order."""
        step, whole = self.step(), self.band.length
        # Each drawing gives the pendants that it shows more from the front than the other one does
        out = [(a, self.front, q, False) for q in self.front.pendants if abs(a := float(self.facing(q.at))) < 45]
        apart = 0.75 * min(step * 360 / whole, 45.0)
        last = {s: max((s * q[0] + apart for q in out), default=-1) for s in (1, -1)}
        for strand in self.sides:
            # One that hangs alone is no part of a row: nothing says that there is another one on the right
            both = (1, -1) if len(strand.pendants) > 1 else (1,)
            for q in strand.pendants:
                a = float(self.beside(q.at))
                out += [(s * a, strand, q, s < 0) for s in both if a > last[s] and (a < 178 or s > 0)]
        out = sorted(((float(self.band.place(q[0])), *q[1:]) for q in out), key=lambda q: q[0])
        good = [q for q in out if q[2].whole and q[2].plain] or [q for q in out if q[2].whole] or out
        # One with a fault looks like the nearest one that has none
        out = [q if q[2].whole else (q[0], *min(good, key=lambda v: abs(v[0] - q[0]))[1:]) for q in out]
        # Between two that were drawn far apart there are more of the same
        more = []
        for a, b in zip(out, out[1:] + [(out[0][0] + whole, *out[0][1:])] if out else [], strict=True):
            k = round((b[0] - a[0]) / step)
            for i in range(1, k):
                more.append((a[0] + (b[0] - a[0]) * i / k, *good[len(more) % len(good)][1:]))
        wide = np.median([q[2].field.shape[1] * STEP for q in out]) if out else 0
        out = [q for q in out if self.seen(q[0])]
        out += [q for q in more if all(self.seen(q[0] + s * wide) for s in (-0.5, 0, 0.5))]
        return sorted(((q[0] % whole, *q[1:]) for q in out), key=lambda q: q[0])

    def seen(self, way):
        """Whether there is a chain at a place along the band that nothing covers."""
        return bool(self.free[int(self.band.angle(way) % 360 * TURNS / 360) % TURNS])

    def cords(self, places):
        """The stretches of the cord: for each one its ends with the places of the pendants between, and if it closes."""
        at = [q[0] for q in places]
        if self.shown.all():
            at = at or [0.0]
            return [([*at, at[0] + self.band.length], True)]
        start = int(np.flatnonzero(~self.shown)[0])
        out = []
        for a, b in runs(np.roll(self.shown, -start)):
            a, b = (float(self.band.place((start + v) * 360 / TURNS)) for v in (a, b))
            inside = [v for q in at if a < (v := q + self.band.length * np.ceil((a - q) / self.band.length)) < b]
            out.append(([a, *sorted(inside), b], False))
        return out

    def step(self):
        """How far apart pendants hang along the band."""
        d = []
        for strand, see in [(self.front, self.facing)] + [(s, self.beside) for s in self.sides]:
            at = self.band.place(see([q.at for q in strand.pendants]))
            d += list(np.abs((np.diff(at) + 0.5 * self.band.length) % self.band.length - 0.5 * self.band.length))
        return float(np.median(d)) if d else np.inf


def lace(ring, way, closed, sides=12):
    """The cord itself between places along the band: a pipe that is pressed flat, and lies on the hair."""
    band, angle = ring.band, ring.band.angle(way)
    t = band.at(angle + 0.5) - band.at(angle - 0.5)
    middle = band.at(angle, ring.half, ring.height(angle))
    out = tube(middle, 1.0, sides, closed=closed, normal=np.stack([t[:, 1], -t[:, 0], 0 * way], -1))
    turn = np.arange(sides) * 2 * np.pi / sides  # from outside over its upper edge to the hair
    drop, lift = ring.half * (1 - np.sin(turn)), min(ring.half, FLAT) * np.cos(turn)
    skin = band.at(angle[:, None], drop, ring.height(angle)[:, None] + lift)
    p = np.vstack([skin.reshape(-1, 3), *([] if closed else [middle[[0, -1]]])])
    uv = np.stack([out.uv[..., 1], 0.5 + 0.48 * np.sin(2 * np.pi * out.uv[..., 0])], axis=-1)
    return Piece(p, out.faces, uv)


def hung(q, ring, way, mirrored, box, rim, step=0.75):
    """A pendant in the round at a place of the ring."""
    a, (x0, y0) = q.field, q.corner
    k = max(1, round(step / STEP))
    a, step = (N.uniform_filter(a, k)[k // 2 :: k, k // 2 :: k], k * STEP) if k > 1 else (a, STEP)
    x0, y0 = x0 + (k // 2) * STEP, y0 + (k // 2) * STEP
    a = np.pad(a, 2)
    x0, y0 = x0 - 2 * step, y0 - 2 * step
    if (a > 0.5).sum() < 6:
        return None
    h = blown(a, step)
    p, tri, edge = mesh_of(a, x0, y0, step)
    up = N.map_coordinates(h, [(p[:, 1] - y0) / step, (p[:, 0] - x0) / step], order=1) * ~edge
    up = DEPTH * np.tanh(up / DEPTH)
    band, angle = ring.band, float(ring.band.angle(way))
    ends = band.at(np.array([angle - 1, angle + 1]))
    t = (ends[1] - ends[0]) * [1, 1, 0]
    t /= np.linalg.norm(t)
    n = np.array([t[1], -t[0], 0.0])
    side = -1 if mirrored else 1
    base = band.at(angle, p[:, 1] - q.row + ring.half, ring.height(angle)) + (side * (p[:, 0] - q.at))[:, None] * t
    m = len(p)
    back = np.where(edge, np.arange(m), m + np.cumsum(~edge) - 1)
    pts = np.vstack([base + up[:, None] * n, (base - up[:, None] * n)[~edge]])
    uv = on_box(around(p, a, DEPTH * np.tanh(h / DEPTH), x0, y0, step, rim + 0.8, near=2.5), box)
    f, c = np.vstack([tri[:, ::-1], back[tri]]), np.vstack([uv[tri[:, ::-1]], uv[tri]])
    return Piece(pts, *((f[:, ::-1], c[:, ::-1]) if mirrored else (f, c)))


def sheet(pictures):
    """Pictures below each other on one, and for each a function that moves its addresses there."""
    high, wide = sum(p.shape[0] + 4 for p in pictures), max(p.shape[1] for p in pictures)
    out, moves, y = np.zeros((high, wide, 3)), [], 0
    for p in pictures:
        h, w = p.shape[:2]
        out[y : y + h + 4, :w] = p[np.minimum(np.arange(h + 4), h - 1)]
        out[y : y + h + 4, w:] = out[y : y + h + 4, w - 1 : w]

        def move(uv, y=y, h=h, w=w):
            return np.stack([uv[..., 0] * w / wide, 1 - (y + (1 - uv[..., 1]) * h) / high], axis=-1)

        moves.append(move)
        y += h + 4
    return out, moves


def chain(ring, px=5.0):
    """The piece and the picture of a chain."""
    strands = [ring.front, *ring.sides]
    places = ring.places()
    drawn = [painted(s.paint, px) for s in strands]
    # The cord: between two beads that hang side by side in a drawing it is drawn as well
    samples = [(s, p, q) for s, p in zip(strands, drawn, strict=True) for q in s.stretches()]
    cords, tiles = [], []
    for ends, closed in ring.cords(places):
        tile = [
            s.cord(p, px, q, max(2, round(2 * (b - a))))
            for a, b, (s, p, q) in zip(ends, ends[1:], cycle(samples), strict=False)
        ]
        way = np.linspace(ends[0], ends[-1], max(8, round((ends[-1] - ends[0]) / 3)), endpoint=not closed)
        cords.append(lace(ring, way, closed))
        tiles.append(np.concatenate(tile, axis=1))
    picture, moves = sheet([*drawn, *tiles])
    for cord, move in zip(cords, moves[len(drawn) :], strict=True):
        cord.uv = move(cord.uv)
    out = cords
    for at, strand, q, mirrored in places:
        piece = hung(q, ring, at, mirrored, strand.paint["box"], strand.paint.get("rim", 1.0))
        if piece is not None:
            piece.uv = moves[strands.index(strand)](piece.uv)
            out.append(piece)
    return join(out), picture
