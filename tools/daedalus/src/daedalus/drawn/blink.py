"""An eye that was read open, closed: where its lines go, and the lid that comes down with them.

No drawing of a closed eye is needed. The lashes come down on the lower lid, which hardly moves, and arrive on the arc
of a parabola that is rolled along it: the corners of a closed eye are flatter than those of an open one. The cut-out
of the lashes holds the line of the fold above them too, often joined to them. It is told apart by its shape: a long
thin stroke with skin between it and the lashes. It sinks a little while they come down.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label, median_filter, minimum_filter1d

from ..craft.curves import smoothstep
from ..craft.pieces import Piece, quads
from . import traced

ARC = 0.15  # how deep the arc of a closed eye hangs at most, as a share of its width
THIN = 0.62  # how thick the lashes are when the eye is closed, as a share of the open eye
TIP = 0.30  # the same at the inner corner, where they end in a point
WEDGE = 0.20  # the same for what hangs below them at the outer corner
STUB = 0.15  # the same for what is left of a link between the lashes and the line above them
FOLD = 0.40  # how far that line follows the lashes, as a share of their way
BAND, CREASE, LOWER, LOOSE = 1, 2, 3, 4
ROUND = np.ones((3, 3))


def runs(column):
    """(first, last) rows of every stretch that a column covers."""
    edge = np.flatnonzero(np.diff(np.r_[False, column, False].astype(int)))
    return edge.reshape(-1, 2) - [0, 1]


class Shut:
    """The lines of one eye open and closed, as (away, row) on the table.

    top, low   both edges of the opening. base is the first of them, straight on where it turns down at the inner
    corner: the lashes do not turn there. end is where the lower edge of the lashes lies when the eye is closed
    """

    def __init__(self, opening, n=240):
        a, b = (traced.lash_line(opening, lower=low) for low in (False, True))
        self.first, self.last = float(a[0, 0]), float(a[-1, 0])
        self.away, self.wide = np.linspace(self.first, self.last, n), self.last - self.first
        self.top, low = (np.interp(self.away, *q.T) for q in (a, b))
        self.low = np.maximum(gaussian_filter1d(low, 0.02 * n, mode="nearest"), self.top)
        far = (self.away[:, None] - self.away) / (0.5 * self.wide)
        self.end = gaussian_filter1d((self.low - ARC * self.wide * far**2).max(axis=1), 0.02 * n, mode="nearest")
        i, j = int(0.08 * n), int(0.2 * n)
        rise = (self.top[j] - self.top[i]) / (self.away[j] - self.away[i])
        self.base = np.where(np.arange(n) < i, self.top[i] + rise * (self.away - self.away[i]), self.top)

    def at(self, away, *names):
        """Rows of some lines. Past the inner corner they run straight on, past the outer one they stay."""
        out = []
        for name in names:
            q = getattr(self, name)
            slope = (q[8] - q[0]) / (self.away[8] - self.away[0]) if name in ("base", "end") else 0.0
            out.append(np.interp(away, self.away, q) + slope * np.minimum(away - self.first, 0))
        return out

    def covers(self, away, row, soft):
        """1 where the lid lies when it is down, falling to 0 over `soft` units around it."""
        top, end = self.at(away, "top", "end")
        out = np.maximum.reduce([self.first - away, away - self.last, top - row, row - end])
        return 1 - smoothstep(0, soft, out)


class Cut:
    """The raster of a lash cut-out, told apart.

    role   what every node belongs to, 0 outside. BAND is the lashes with their tips, CREASE the line above them, LOWER
           what hangs on the lower lid, and LOOSE what is left between the first two where they touch
    high   how far up the lashes cover the skin without a gap, for every column. 0 without lashes
    line   (first, last) away of the crease, or None
    """

    def __init__(self, inside, x, y, shut):
        self.x, self.y, self.step = x, y, x[1] - x[0]
        self.start, self.stop = np.full(len(x), -1), np.full(len(x), -1)
        base = shut.at(x, "base")[0]
        above = np.zeros(inside.shape, bool)
        for j in np.flatnonzero(x < shut.last + 2):
            r = runs(inside[:, j])
            r = r[y[r[:, 0]] < base[j] + 1.5]
            away = np.abs(y[r[:, 1]] - base[j]) - 0.2 * (r[:, 1] - r[:, 0]) * self.step
            i = int(np.argmin(away)) if len(r) else 0
            if len(r) and away[i] < 4:  # the lashes stand on the edge of the opening
                self.start[j], self.stop[j] = r[i]
            elif x[j] > shut.first:
                continue
            else:  # the line above them may reach further in than they do
                i = len(r)
            for a, b in r[:i]:
                above[a : b + 1, j] = True
        have = np.flatnonzero(self.start >= 0)
        whole, _ = label(inside, ROUND)
        self.role = np.where(inside, LOWER, 0)
        self.role[(np.isin(whole, whole[self.start[have], have]) & inside) | above] = BAND
        self.line = None
        fold = self._crease(above, inside, 0.2 * shut.wide)
        if fold is not None:
            self.role[fold] = CREASE
            held, _ = label(self.role == BAND, ROUND)
            self.role[(self.role == BAND) & above & ~np.isin(held, held[self.stop[have], have])] = LOOSE
        self.high = np.zeros(len(x))
        for j in have:
            q = self.role[self.start[j] : self.stop[j] + 1, j]
            self.high[j] = base[j] - y[self.start[j] + int(np.argmax(q == BAND))]

    def _crease(self, above, inside, least):
        """The nodes of the line above the lashes, or None. It may touch them here and there, or run into them."""
        x, y, step = self.x, self.y, self.step
        name, n = label(above, ROUND)
        pieces = []
        for i in range(1, n + 1):
            rows, cols = np.nonzero(name == i)
            js, thick = np.unique(cols, return_counts=True)
            upper = np.full(len(x), len(y))
            np.minimum.at(upper, cols, rows)
            pieces.append((x[js], y[upper[js]], thick * step))
        pieces.sort(key=lambda q: -np.ptp(q[0]))
        if not pieces or np.ptp(pieces[0][0]) < least or np.median(pieces[0][2]) > 0.25 * least:
            return None
        # The line may come in several pieces. The tips of lashes beside it are short, thicker, and go another way
        line = [pieces[0]]
        for q in pieces[1:]:
            px, py, wide = (np.concatenate([t[i] for t in [*line, q]]) for i in range(3))
            fit = np.polyfit(px, py, 2)
            if (
                np.ptp(q[0]) > 0.15 * least
                and np.percentile(np.abs(np.polyval(fit, q[0]) - q[1]), 85) < 1.2
                and np.median(q[2]) < 1.6 * np.median(wide)
                and abs(np.polyfit(q[0], q[1], 1)[0] - np.polyval(np.polyder(fit), q[0].mean())) < 0.25
            ):
                line.append(q)
        px, py, wide = (np.concatenate([t[i] for t in line]) for i in range(3))
        order = np.argsort(px)
        px, py, wide = px[order], py[order], float(np.median(wide))
        a, b = np.flatnonzero((x > px[0] - 0.1 * step) & (x < px[-1] + 0.1 * step))[[0, -1]]
        at = np.interp(x, px, py)
        ends = np.polyfit(px[:14], py[:14], 1)[0], np.polyfit(px[-14:], py[-14:], 1)[0]
        at[:a] = at[a] + ends[0] * (x[:a] - x[a])
        at[b + 1 :] = at[b] + ends[1] * (x[b + 1 :] - x[b])
        self.line = px[0], px[-1]
        out = np.zeros_like(above)
        for direction, last in ((range(a, b + 1), None), (range(b + 1, len(x)), b), (range(a - 1, -1, -1), a)):
            for j in direction:
                deep = wide + step
                if last is not None:  # past its ends it is the upper edge of what it runs into, and thins out
                    beyond = abs(x[j] - x[last]) / least
                    if beyond > 0.8 or self.start[j] < 0 or abs(y[self.start[j]] - at[j]) > 0.8 * wide:
                        break
                    deep *= 1 - beyond / 0.8
                elif x[j] - px[0] < 0.25 * (px[-1] - px[0]):  # it may begin in two or three strokes
                    deep = 3.5 * wide
                out[:, j] = inside[:, j] & (y > at[j] - wide) & (y < at[j] + deep)
        return out


def split(piece, role):
    """A piece cut where neighbouring triangles belong to different roles. Returns it and the role of every point."""
    corners = piece.faces[:, :3]
    own = np.broadcast_to(role[corners].min(axis=1)[:, None], corners.shape)
    pairs, index = np.unique(np.stack([corners, own], -1).reshape(-1, 2), axis=0, return_inverse=True)
    src, tags = pairs[:, 0], {k: v[pairs[:, 0]] for k, v in piece.tags.items()}
    return Piece(piece.points[src], index.reshape(-1, 3), piece.uv[:, :3], piece.line[src], tags), pairs[:, 1]


class Closing:
    """The lashes and the lid of one eye open, and the same points with the eye closed.

    depth(across, row) is the skin. lash is the piece of `traced.laid` from the outlines loops, in the same step.
    plate is how far in front of the skin the white lies: the lid passes before it.
    """

    def __init__(self, depth, side, opening, lash, loops, *, plate=0.3, step=0.5):
        self.depth, self.side, self.plate, self.shut = depth, side, plate, Shut(opening)
        lo, hi = np.min([p.min(0) for p in loops], 0) - 2 * step, np.max([p.max(0) for p in loops], 0) + 2 * step
        cover = traced.cover(loops, (*lo, *hi), step)
        x, y = lo[0] + np.arange(cover.shape[1]) * step, lo[1] + np.arange(cover.shape[0]) * step
        self.cut = Cut(cover >= 0.5, x, y, self.shut)
        near = distance_transform_edt(self.cut.role == 0, return_distances=False, return_indices=True)
        i = np.clip(np.rint((lash.tags["row"] - lo[1]) / step).astype(int), 0, len(y) - 1)
        j = np.clip(np.rint((lash.tags["away"] - lo[0]) / step).astype(int), 0, len(x) - 1)
        self.lash, self.role = split(lash, self.cut.role[tuple(near)][i, j])

    def lift(self, away, row):
        """How far the closed lid stands before the skin. It is round over the eye, and runs out below its edge."""
        top, end = self.shut.at(away, "top", "end")
        root = top - 5.0
        e = np.sqrt(np.sin(np.pi * np.clip((away - self.shut.first) / self.shut.wide, 0, 1)))
        v = (row - root) / np.maximum(end - root, 1.0)
        out = 0.15 + (self.plate + 0.35 + 1.3 * e) * smoothstep(0, 0.35, v) * (0.75 + 0.25 * np.clip(v, 0, 1))
        return np.where(v < 0, 0.15, np.where(v > 1, out * np.exp(-np.maximum(row - end, 0) / 3.0), out))

    def rows(self):
        """The rows of the lashes when the eye is closed."""
        a, y, shut, cut = self.lash.tags["away"], self.lash.tags["row"], self.shut, self.cut
        base, low, end = shut.at(a, "base", "low", "end")
        high = np.where(np.abs(y - base) <= np.abs(y - low), base - y, low - y)
        thin = TIP + (THIN - TIP) * smoothstep(-0.05, 0.3, (a - shut.first) / shut.wide)
        up = thin * high
        if cut.line:  # what linked the lashes to the line above them draws back
            usual = np.interp(a, cut.x, median_filter(cut.high, round(0.3 * shut.wide / cut.step), mode="nearest"))
            on = smoothstep(0.2, 0.3, (a - cut.line[0]) / np.ptp(cut.line)) * smoothstep(4, 0, a - cut.line[1])
            up = up - on * (thin - STUB) * np.maximum(high - usual - 0.5, 0)
        band = end + 0.8 - np.where(high > 0, up, WEDGE * high)
        roles = [self.role == k for k in (CREASE, LOWER, LOOSE)]
        return np.select(roles, [y + FOLD * (end - base), y + end - low, end - 0.5], band)

    def lowered(self, points, behind=False):
        """What lies on the white or along the lower lid, when the eye is closed. Both corners come down with the lid,
        and the lower edge of the white goes with them.

        behind: the lid hides it. Without that, a thread of the white shows in the corners, where no lashes cover the
        edge of the lid
        """
        a, y = self.side * points[:, 0], points[:, 2]
        top, low, end = self.shut.at(a, "top", "low", "end")
        row = y + (end - low) * np.clip((y - top) / np.maximum(low - top, 1e-3), 0, 1)
        if behind:
            row = np.minimum(row, end - 0.5)
        back = points[:, 1] + self.depth(points[:, 0], row) - self.depth(points[:, 0], y)
        return np.column_stack([points[:, 0], back, row])

    def slid(self, away, row, to, n=33):
        """Where tips past the outer corner go when they come down to the rows `to`. They keep their length along the
        skin: the side of the head runs back there, and more so further down."""
        corner = self.shut.last
        reach = np.linspace(0, 1.25 * max(float(np.max(away)) - corner, 1.0), n)

        def along(rows):
            back = self.depth(
                np.broadcast_to(self.side * (corner + reach), (len(rows), n)), np.repeat(rows[:, None], n, 1)
            )
            return np.pad(np.cumsum(np.hypot(np.diff(reach), np.diff(back, axis=1)), axis=1), ((0, 0), (1, 0)))

        out, k = np.array(away, float), np.flatnonzero(away > corner)
        for i, old, new in zip(k, along(row[k]), along(to[k]), strict=True):
            out[i] = corner + np.interp(np.interp(away[i] - corner, reach, old), new, reach)
        return out

    def before(self, points, closed, least=0.15):
        """The closed points, far enough out for the whole way: points of a move travel in straight lines, and the face
        is round."""
        out = np.zeros(len(points))
        for t in np.linspace(0, 1, 13)[1:]:
            p = points + (closed - points) * t
            out = np.maximum(out, (least - self.depth(p[:, 0], p[:, 2]) + p[:, 1]) / t)
        return closed - out[:, None] * [0, 1, 0]

    def lashes(self):
        """The piece, and its points when the eye is closed."""
        p, a, y = self.lash.points, self.lash.tags["away"], self.rows()
        out = self.depth(p[:, 0], p[:, 2]) - p[:, 1]
        lid = np.where(self.role == LOWER, 0.0, self.lift(a, y))
        x = self.side * self.slid(a, p[:, 2], y)
        return self.lash, self.before(p, np.column_stack([x, self.depth(x, y) - lid - out, y]))

    def lid(self, uv_at, *, n=72, m=14, over=1.5):
        """The lid and its closed points. uv_at(across, row) is the place on the picture of the skin."""
        shut, s = self.shut, self.side
        a = np.linspace(shut.first - over, shut.last + over, n)
        (top, end), high = shut.at(a, "top", "end"), np.interp(a, self.cut.x, minimum_filter1d(self.cut.high, 5))
        v = np.linspace(0, 1, m)[:, None]
        # The lid of the open eye is folded away behind the lashes, in front of the white
        y0 = top - 0.5 - np.clip(high - 1.0, 0.15, 2.5) * (1 - v)
        y1 = top - 5.0 + (end - top + 5.0) * v
        a = np.broadcast_to(a, y0.shape)
        p, q = (
            np.stack([s * a, self.depth(s * a, y) - out, y], -1).reshape(-1, 3)
            for y, out in ((y0, self.plate + 0.45), (y1, self.lift(a, y1)))
        )
        f = quads(m, n, flip=s < 0)
        return Piece(p, f, uv_at(q[:, 0], q[:, 2])[f]), self.before(p, q)
