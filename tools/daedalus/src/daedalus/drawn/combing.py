"""The locks of drawn hair: which way it runs, where one lock ends and the next begins, which lies on top."""

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
    maximum_filter1d,
    median_filter,
    minimum_filter1d,
)

from .lines import F, bends, blur, contours, even, heading, look, off, peaks, smooth, wrap


class Hair:
    """Drawn hair brought to a common size: `wide` pixels across. `scale` is working pixels per picture pixel."""

    def __init__(self, picture, mask=None, hidden=None, *, wide=1000.0, pad=24):
        im = picture.convert("RGBA")
        a = np.asarray(im).astype(F) / 255
        m = a[..., 3] if mask is None else np.asarray(mask).astype(F)
        ys, xs = np.nonzero(m > 0.5)
        if not len(xs):
            raise ValueError("the mask is empty: there is no hair to read")
        self.scale = wide / (xs.max() + 1 - xs.min())
        p = pad / self.scale
        box = (xs.min() - p, ys.min() - p, xs.max() + 1 + p, ys.max() + 1 + p)
        size = tuple(round((box[i + 2] - box[i]) * self.scale) for i in (0, 1))
        self.origin = np.array(box[:2])
        no = np.zeros_like(m) if hidden is None else np.asarray(hidden).astype(F)
        bg = np.concatenate([a[..., :3], m[..., None], no[..., None]], -1)
        q = int(math.ceil(p)) + 2
        big = np.pad(bg, ((q, q), (q, q), (0, 0)), mode="edge")
        big[:q, :, 3:] = big[-q:, :, 3:] = 0
        big[:, :q, 3:] = big[:, -q:, 3:] = 0
        at = tuple(v + q for v in box)
        ch = [
            np.asarray(Image.fromarray(big[..., i], "F").resize(size, Image.Resampling.BICUBIC, box=at))
            for i in range(5)
        ]
        self.rgb, self.cover = np.clip(np.stack(ch[:3], -1, dtype=F), 0, 1), np.clip(ch[3], 0, 1)
        self.hidden = gaussian_filter(np.clip(ch[4], 0, 1), 2.5) > 0.05  # what covers it throws a shadow too
        self.inside = self.cover > 0.5
        self.frame = np.concatenate(
            [self.into((0, 0)), self.into(im.size)]
        )  # the picture ends here, the hair may not
        self.deep = distance_transform_edt(self.inside).astype(F)
        self.lum = self.rgb @ np.array([0.299, 0.587, 0.114], F)
        self._flow()

    def out(self, p):
        """Working pixels to pixels of the picture."""
        return np.asarray(p, float) / self.scale + self.origin

    def into(self, p):
        return (np.asarray(p, float) - self.origin) * self.scale

    # ---- the flow and the drawn lines ------------------------------------------------------------------------
    def _flow(self):
        hair, core = self.inside, self.deep
        # The drawing carried on past its edge, its contrast evened out: white and black hair read alike
        safe = (core > 2.0) & ~self.hidden
        i = distance_transform_edt(~safe, return_distances=False, return_indices=True)
        g = np.log(0.05 + gaussian_filter(self.lum, 0.6))[tuple(i)]
        seen = hair & ~self.hidden
        w = blur(seen.astype(F), 20) + 1e-3
        mean = blur(g * seen, 20) / w
        dev = np.sqrt(np.maximum(blur((g - mean) ** 2 * seen, 28) / (blur(seen.astype(F), 28) + 1e-3), 0))
        floor = 0.35 * np.median(dev[seen])
        self.g = ((g - mean) / (dev + floor)).astype(F)
        out = distance_transform_edt(~hair).astype(F)
        sd = gaussian_filter(np.where(hair, core, -out), 1.5)
        ax, ay = np.gradient(sd, axis=1), np.gradient(sd, axis=0)
        n = np.hypot(ax, ay) + 1e-9
        self.inx, self.iny = (ax / n).astype(F), (ay / n).astype(F)  # the way back into the hair
        self.rimc, self.rims = -((ax / n) ** 2 - (ay / n) ** 2), -(2 * ax * ay / n**2)
        self.line, self.strong = np.zeros_like(self.g), 1.0
        for k in range(3):
            c2, s2, coh, en = self._tensor(self.line if k else self.g, 1.5 if k else 1.3, 2.5 if k else 3.0)
            if k == 0:
                e = coh**2 * np.sqrt(np.clip(en / np.percentile(en[seen], 80), 0, 1)) * seen
            else:
                e = coh**2 * np.clip(gaussian_filter(self.line, 1.0) / self.strong, 0, 1) * seen
            near = np.exp(-((core / 3.5) ** 2)) * hair
            c2, s2 = c2 * e + near * self.rimc, s2 * e + near * self.rims
            oc, os_, left = np.zeros_like(c2), np.zeros_like(c2), np.ones_like(c2)
            for s in (3, 6, 12, 24, 48, 96):
                gc, gs = blur(c2, s), blur(s2, s)
                m = np.hypot(gc, gs) + 1e-20
                conf = np.clip(m / 0.10, 0, 1) ** 2 if s < 96 else 1.0
                oc, os_, left = oc + left * conf * gc / m, os_ + left * conf * gs / m, left * (1 - conf)
            m = np.hypot(oc, os_) + 1e-20
            self.c2, self.s2 = (oc / m).astype(F), (os_ / m).astype(F)
            th = 0.5 * np.arctan2(self.s2, self.c2)
            self.tx, self.ty = np.cos(th).astype(F), np.sin(th).astype(F)
            if k < 2:
                self.line = self._along(self._dark(), 9)
                self.strong = float(np.percentile(self.line[seen], 93))
        self.line = self._along(self._dark(), 9)
        self.strong = float(np.percentile(self.line[seen], 93))

    @staticmethod
    def _tensor(g, s, r):
        gx, gy = gaussian_filter(g, s, order=(0, 1)), gaussian_filter(g, s, order=(1, 0))
        xx, yy, xy = (gaussian_filter(v, r) for v in (gx * gx, gy * gy, gx * gy))
        c2, s2 = -(xx - yy), -2 * xy
        n = np.hypot(c2, s2) + 1e-20
        return c2 / n, s2 / n, n / (xx + yy + 1e-20), xx + yy

    def _dark(self):
        """How strongly a dark line runs along the flow at every pixel."""
        best, nx, ny = np.zeros_like(self.g), -self.ty, self.tx
        for s in (1.0, 1.6, 2.4):
            hxx, hyy, hxy = (gaussian_filter(self.g, s, order=o) for o in ((0, 2), (2, 0), (1, 1)))
            best = np.maximum(best, (hxx * nx * nx + hyy * ny * ny + 2 * hxy * nx * ny) * s * s)
        # A line is darker than both of its sides. The rim of a gloss is darker than one side only: it is no line.
        ys, xs = np.nonzero((best > 0) & (self.deep > 1.5) & ~self.hidden)
        g = gaussian_filter(self.g, 0.8)
        here, both = g[ys, xs], np.zeros(len(ys), F)
        for d in (2.5, 4.0, 6.0):
            a, b = (look(g, xs + q * d * nx[ys, xs], ys + q * d * ny[ys, xs]) - here for q in (1, -1))
            both = np.maximum(both, np.minimum(a, b))
        out = np.zeros_like(best)
        out[ys, xs] = np.sqrt(best[ys, xs] * np.maximum(both, 0))
        return out.astype(F)

    def _along(self, f, reach, step=1.5):
        """Average along the flow, which joins the pieces of a broken line. Only pixels of the hair are followed."""
        ys, xs = np.nonzero(self.inside)
        tot, wt = f[ys, xs].copy(), np.ones(len(ys), F)
        n = max(1, round(reach / step))
        for sg in (1, -1):
            x, y = xs.astype(F), ys.astype(F)
            px, py = sg * self.tx[ys, xs], sg * self.ty[ys, xs]
            for i in range(n):
                x, y = x + px * step, y + py * step
                b = (
                    np.clip(np.rint(y).astype(int), 0, f.shape[0] - 1),
                    np.clip(np.rint(x).astype(int), 0, f.shape[1] - 1),
                )
                tx, ty = self.tx[b], self.ty[b]
                s = np.where(tx * px + ty * py < 0, -1, 1).astype(F)
                px, py = tx * s, ty * s
                q = math.exp(-1.5 * ((i + 1) / n) ** 2)
                tot += q * f[b]
                wt += q
        o = np.zeros_like(f)
        o[ys, xs] = tot / wt
        return gaussian_filter(o, 0.6)

    # ---- following a line ------------------------------------------------------------------------------------
    def trace(self, start, way, *, most=1600.0, step=3.0, ahead=18.0, bend=16.0, love=1.0, flow=0.45, root=None):
        """Follow the drawn lines from many starts at once, away from the tips.

        Every step looks along a fan of arcs and takes the one that has the most line under it and the hair running
        its way. A trace ends where the hair ends. Returns a list of (n,2) paths and why each one ended.
        """
        p, a = np.array(start, float), heading(np.asarray(way, float))
        n, turns = len(p), np.radians(np.linspace(-bend, bend, 13))
        t = ahead * np.array([0.12, 0.28, 0.48, 0.72, 1.0])
        wt = np.array([1.0, 1.0, 0.9, 0.7, 0.5])
        wt /= wt.sum()
        c = turns / step
        cc = np.where(np.abs(c) < 1e-6, 1e-6, c)[None, :, None]
        last, live, paths, why = np.zeros(n), np.ones(n, bool), [[q.copy()] for q in p], ["long"] * n
        weight = np.clip(self.line / self.strong, 0, 1.4)
        for _ in range(int(most / step)):
            k = np.flatnonzero(live)
            if not len(k):
                break
            a0 = a[k][:, None, None]
            at = a0 + cc * t[None, None]
            x = p[k, 0][:, None, None] + (np.sin(at) - np.sin(a0)) / cc
            y = p[k, 1][:, None, None] - (np.cos(at) - np.cos(a0)) / cc
            on = look(weight, x, y)
            al = look(self.c2, x, y) * np.cos(2 * at) + look(self.s2, x, y) * np.sin(2 * at)
            inn = look(self.cover, x, y) > 0.5
            score = ((love * on + flow * al) * inn - 0.6 * ~inn) @ wt
            score = (
                score
                - 0.9 * (turns[None] / turns[-1]) ** 2 * 0.12
                - 0.25 * ((turns[None] - last[k][:, None]) / turns[-1]) ** 2 * 0.25
            )
            j = np.argmax(score, axis=1)
            d = turns[j]
            a[k] = a[k] + d
            last[k] = d
            am = a[k] - 0.5 * d
            p[k] = p[k] + step * np.stack([np.cos(am), np.sin(am)], 1)
            gone = look(self.cover, p[k, 0], p[k, 1]) < 0.5
            g = k[gone]
            if len(g):  # running along the outline: slide on it instead of leaving
                bx, by = look(self.inx, p[g, 0], p[g, 1]), look(self.iny, p[g, 0], p[g, 1])
                m = np.hypot(bx, by) + 1e-9
                bx, by = bx / m, by / m
                along = np.cos(a[g]) * -by + np.sin(a[g]) * bx
                keep = np.abs(along) > 0.55
                q = p[g] + 2.2 * np.stack([bx, by], 1)
                keep &= look(self.cover, q[:, 0], q[:, 1]) > 0.5
                p[g[keep]] = q[keep]
                a[g[keep]] = np.arctan2(bx * np.sign(along), -by * np.sign(along))[keep]
                gone[np.flatnonzero(gone)[keep]] = False
            for i, g in zip(k.tolist(), gone.tolist(), strict=True):
                if g and len(paths[i]) > 3:
                    live[i], why[i] = False, "out"
                paths[i].append(p[i].copy())
        return [np.array(q) for q in paths], why


@dataclass
class Strip:
    """One read lock in working pixels. left and right run from the root to the tip."""

    left: np.ndarray
    right: np.ndarray
    over: float = 0.0
    cut: bool = False
    goes: bool = False
    flip: bool = False
    note: str = ""
    lines: list = field(default_factory=list)

    @property
    def middle(self):
        return 0.5 * (self.left + self.right)

    @property
    def width(self):
        return np.linalg.norm(self.right - self.left, axis=1)

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.middle, axis=0), axis=1).sum())


def rungs(a, b, n=64):
    """Two lines that run side by side, matched point to point: the shortest set of rungs between them."""
    k = 72
    p, q = (even(v, max(np.linalg.norm(np.diff(v, axis=0), axis=1).sum(), 1e-6) / (k - 1))[:k] for v in (a, b))
    d = np.linalg.norm(p[:, None] - q[None], axis=-1) ** 2
    # Leaving the diagonal costs a little, or flat ends would hang on one point
    e = np.abs(np.linspace(0, 1, len(p))[:, None] - np.linspace(0, 1, len(q))[None])
    d = d + (0.15 * d.mean()) * e
    t, w = np.full(d.shape, np.inf), np.zeros(d.shape, int)
    t[0, 0] = d[0, 0]
    dl = d.tolist()
    T = t.tolist()
    for i in range(len(p)):
        for j in range(len(q)):
            if i or j:
                c = (
                    T[i - 1][j - 1] if i and j else math.inf,
                    T[i - 1][j] + 0.0 if i else math.inf,
                    T[i][j - 1] if j else math.inf,
                )
                m = min(range(3), key=c.__getitem__)
                T[i][j] = c[m] + dl[i][j] * (1.0 if m == 0 else 0.75)
                w[i, j] = m
    i, j, path = len(p) - 1, len(q) - 1, []
    while True:
        path.append((i, j))
        if not (i or j):
            break
        m = w[i, j]
        i, j = (i - 1, j - 1) if m == 0 else (i - 1, j) if m == 1 else (i, j - 1)
    r = np.array(path[::-1])
    both = np.hstack([p[r[:, 0]], q[r[:, 1]]])
    mid = 0.5 * (both[:, :2] + both[:, 2:])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1) + 1e-6)]
    g = np.linspace(0, s[-1], n)
    o = np.column_stack([np.interp(g, s, both[:, c]) for c in range(4)])
    o[1:-1] = gaussian_filter1d(o, 1.2, axis=0, mode="nearest")[1:-1]
    return o[:, :2], o[:, 2:]


class Comb:
    """The locks of one drawing. root is where the hair springs from, in pixels of the picture, or None."""

    def __init__(self, hair, root=None, *, notch=122.0, small=7.0, around=0.17, widest=120.0, least=700.0):
        self.hair, self.ends, self.around, self.least = hair, [], around * 1000, least
        self.root = None if root is None else hair.into(root)
        for loop in contours(gaussian_filter(hair.cover, 0.8)):
            if len(loop) >= 60:
                self._ends(even(loop, 1.0, closed=True), notch, small)
        self._climb()
        self._strips()
        self._order()
        self._fill()
        self._part(widest)
        for s in self.strips:
            s.lines = self._inner(s)

    def _ends(self, p, notch, small):
        """Split a loop at its notches. Every piece between two of them is the free end of one lock."""
        ang, sg, area = bends(p)
        n, top = len(p), None
        if area < 0:
            return
        x0, y0, x1, y1 = self.hair.frame
        on = (
            np.min([np.abs(p[:, 0] - x0), np.abs(p[:, 0] - x1), np.abs(p[:, 1] - y0), np.abs(p[:, 1] - y1)], 0)
            < 2.5
        )
        rim, k = label(on)  # the pieces of the loop that run along the edge of the picture
        if k > 1 and on[0] and on[-1]:
            rim[rim == k] = rim[0]
        rims = []
        for v in range(1, k + 1):
            i = np.flatnonzero(rim == v)
            if len(i) > 14:
                g = np.flatnonzero(np.diff(i) > 1)
                rims.append((int(i[g[0] + 1]), int(i[g[0]])) if len(g) else (int(i[0]), int(i[-1])))
        cuts = peaks(ang, (sg < 0) & (ang < notch) & ~on, 9)
        if self.root is not None:  # the outline is cut above the root as well: hair falls to both sides of it
            d = np.hypot(p[:, 0] - self.root[0], 2.0 * np.maximum(p[:, 1] - self.root[1], 0))
            up = p[:, 1] < self.root[1] + 5
            near = [
                i for i in cuts if np.linalg.norm(p[i] - self.root) < self.around and p[i, 1] < self.root[1] + 5
            ]
            if near:
                top = min(near, key=lambda i: np.linalg.norm(p[i] - self.root))
            elif up.any() and d[up].min() < self.around:
                top = int(np.flatnonzero(up)[np.argmin(d[up])])
            cuts = sorted(set(i for i in cuts if i not in near) | ({top} if top is not None else set()))
            for (_, i), (j, _) in zip(rims, rims[1:] + rims[:1], strict=True):
                k = (i + np.arange((j - i) % n + 1)) % n  # between two places where it leaves the picture it parts
                if len(rims) > 1 and not np.isin(cuts, k).any():
                    cuts.append(int(k[np.argmin(np.linalg.norm(p[k] - self.root, axis=1))]))
            while found := self._returns(p, sorted(cuts)):
                cuts += found
        if len(cuts) < 2 and top is None:  # nothing shows where one lock ends and the next begins
            return
        cuts = sorted(set(cuts) | set(self._bays(p, cuts, on)))
        again = True
        while again and len(cuts) > 2:  # a piece that hardly sticks out is no lock end
            again = False
            for a, b in zip(cuts, cuts[1:] + cuts[:1], strict=True):
                k = (a + np.arange((b - a) % n + 1)) % n
                if len(k) < 12 or off(p[k], p[a], p[b]).max() < small:
                    worst = [i for i in ((a, b) if ang[a] > ang[b] else (b, a)) if i != top]
                    cuts.remove(worst[0])
                    again = True
                    break
        while True:
            found = [
                self._free(p, ang, sg, a, b, top, rims) for a, b in zip(cuts, cuts[1:] + cuts[:1], strict=True)
            ]
            drop = None
            for i, e in enumerate(found if len(cuts) > 2 else ()):  # no end of its own: a small spur cut it off
                if e["real"]:
                    continue
                last, nxt = found[i - 1], found[(i + 1) % len(found)]
                near = [(len(last["p"]) - last["tip"][1], cuts[i]), (nxt["tip"][0], cuts[(i + 1) % len(cuts)])]
                near = [v for v in near if v[1] != top and v[0] < 45]
                if near:
                    drop = min(near)[1]
                    break
            if drop is None:
                break
            cuts.remove(drop)
        self.ends += found

    def _returns(self, p, cuts, half=0.5):
        """Where the outline comes back more than half of the way to the root between two far ends: there the hair
        parts, however blunt the place is."""
        out, far = [], np.linalg.norm(p - self.root, axis=1)
        for a, b in zip(cuts, cuts[1:] + cuts[:1], strict=True):
            k = (a + np.arange((b - a - 1) % len(p) + 2)) % len(p)
            high = np.minimum(np.maximum.accumulate(far[k]), np.maximum.accumulate(far[k][::-1])[::-1])
            i = int(np.argmin(far[k] / np.maximum(high, 1e-6)))
            if far[k[i]] < half * high[i]:
                out.append(int(k[i]))
        return out

    def _bays(self, p, cuts, on, near=30):
        """Wide round notches, as the one above an ear: hair does not turn round a hole, two locks begin there."""
        wide, sg, _ = bends(p, spans=(40, 55, 70, 90))
        out = []
        for i in peaks(wide, (sg < 0) & (wide < 100) & ~on, 45):
            away = np.abs((np.asarray(cuts) - i + len(p) // 2) % len(p) - len(p) // 2).min()
            if away > near:
                out.append(i)
        return out

    def _free(self, p, ang, sg, a, b, top, rims):
        """The free end between two notches: where its tip lies, and whether it is a lock end at all."""
        n = len(p)
        k = (a + np.arange((b - a - 1) % n + 2)) % n  # with one notch alone it is the whole loop
        q, e = p[k], p[b] - p[a]
        out = off(q, p[a], p[b])
        if top in (a, b):  # beside the crown the outline itself is one edge: measure from the other end
            out = np.linalg.norm(q - p[top], axis=1)
        sharp = np.where(sg[k] > 0, 180 - ang[k], 0)
        inner = np.minimum(np.arange(len(k)), np.arange(len(k))[::-1]) > 5
        worth = np.where(inner, 0.3 * sharp / 105 + 1.6 * out / max(out.max(), 1e-6), -1)
        t = int(np.argmax(worth))
        pair = (t, t)
        for u in peaks(ang[k], (sg[k] > 0) & (ang[k] < 135) & inner, 9):  # a tip cut straight across
            i, j = min(t, u), max(t, u)
            if 25 < j - i < 260 and worth[u] > 0.55 * worth[t]:
                c, g = q[j] - q[i], q[i : j + 1] - q[i]
                if np.abs(g @ np.array([-c[1], c[0]])).max() / np.linalg.norm(c) < 0.05 * (j - i) + 1.5:
                    pair = (i, j)
        goes = False
        for i, j in rims:  # the hair goes on past the edge of the picture
            i, j = (i - a) % n, (j - a) % n
            if i < j < len(k):
                pair, goes = (i, j), True
        chord = np.linalg.norm(e) if top not in (a, b) else np.inf
        tip = sharp[t] > 45 or out[t] > 0.35 * chord or pair[0] != pair[1] or top in (a, b)
        return {"p": q, "tip": pair, "top": (a == top, b == top), "loop": id(p), "real": bool(tip), "goes": goes}

    def _climb(self):
        """From every notch on, both of its locks look for their own way to the root."""
        start, way, who = [], [], []
        for i, e in enumerate(self.ends):
            q, (t, u) = e["p"], e["tip"]
            e["side"], e["path"], e["why"] = [q[: t + 1][::-1], q[u:]], [None, None], ["root", "root"]
            for j, side in enumerate(e["side"]):  # from the tip to its two notches
                if e["top"][j] or len(side) < 3:
                    continue
                k = min(14, len(side) - 1)
                start.append(side[-1])
                way.append(side[-1] - side[-1 - k])
                who.append((i, j))
        for (i, j), (p, w) in zip(who, self._follow(start, way), strict=True):
            self.ends[i]["path"][j], self.ends[i]["why"][j] = p, w
        self._again()
        for e in self.ends:  # an edge that got lost goes on beside its partner
            for j in (0, 1):
                if e["why"][j] != "out" or e["why"][1 - j] != "root" or e["top"][j]:
                    continue
                mine, other = np.vstack([e["side"][j], e["path"][j][1:]]), e["side"][1 - j]
                if e["path"][1 - j] is not None:
                    other = np.vstack([other, e["path"][1 - j][1:]])
                mine, other = even(mine, 3.0), even(other, 3.0)
                if len(other) - len(mine) < 8:
                    continue
                m = len(mine) - 1
                m = int(np.argmin(np.linalg.norm(other[max(m - 40, 0) :] - mine[-1], axis=1))) + max(m - 40, 0)
                rest = other[m:]
                off = (mine[-1] - other[m])[None] * (1 - np.linspace(0, 1, len(rest))[:, None] ** 1.5)
                e["path"][j] = np.vstack([e["path"][j], (rest + off)[1:]])
                e["why"][j] = "beside"

    def _follow(self, start, way):
        """Trace, and stop where a path passes the root."""
        out = []
        for p, w in zip(*(self.hair.trace(start, way) if len(start) else ([], [])), strict=True):
            if self.root is not None:
                d = np.linalg.norm(p - self.root, axis=1)
                near = np.flatnonzero(d < self.around)
                if len(near):
                    m = near[0] + int(np.argmin(d[near[0] : near[0] + 90]))
                    p, w = p[: m + 1], "root"
            out.append((p, w))
        return out

    def _again(self):
        """An edge that never came to the root left the outline too late: try the corners nearer to its tip."""
        if self.root is None:
            return
        h = self.hair
        for e in self.ends:
            for j in (0, 1):
                if e["why"][j] == "root" or not e["real"]:
                    continue
                side = e["side"][j]
                other = e["side"][1 - j]
                if e["path"][1 - j] is not None:
                    other = np.vstack([other, e["path"][1 - j][1:]])
                g = np.minimum(np.arange(len(side)), 8)
                step = np.array([side[min(i + 8, len(side) - 1)] - side[i - k] for i, k in enumerate(g)])
                bend = np.abs(wrap(np.diff(np.unwrap(heading(step)), prepend=heading(step[0]))))
                spots = sorted({0, 4, *peaks(-gaussian_filter1d(bend, 2.0), np.ones(len(side), bool), 10)[:6]})
                starts, ways = [], []
                for i in spots:
                    if i >= len(side) - 2:
                        continue
                    q = other[min(i + 14, len(other) - 1)] - other[min(i, len(other) - 2)]  # as its partner goes
                    starts.append(side[i])
                    ways.append(q)
                best = None
                for i, (p, w) in zip(spots, self._follow(starts, ways), strict=False):
                    if w != "root":
                        continue
                    a, b = even(np.vstack([side[: i + 1], p[1:]]), 6.0), even(other, 6.0)
                    m = max(min(len(a), len(b)) // 2, 4)
                    gap = np.linalg.norm(a[:m, None] - b[None, : 2 * m], axis=2).min(1)
                    on = np.clip(look(h.line, p[:, 0], p[:, 1]) / h.strong, 0, 1).mean()
                    cost = -on + 0.003 * float(gap.mean()) + 0.002 * i + (1.0 if np.median(gap) < 7 else 0.0)
                    if best is None or cost < best[0]:
                        best = (cost, i, p)
                if best is not None:
                    _, i, p = best
                    e["side"][j], e["path"][j], e["why"][j] = side[: i + 1], p, "root"

    def _strips(self, n=64):
        self.strips = []
        self.ends = [e for e in self.ends if e["real"]]
        for e in self.ends:
            a, b = (
                np.vstack([s, p[1:]]) if p is not None and len(p) > 1 else s
                for s, p in zip(e["side"], e["path"], strict=True)
            )
            if min(len(v) and np.linalg.norm(np.diff(v, axis=0), axis=1).sum() for v in (a, b)) < 8:
                e["real"] = False  # one of its edges has no length: nothing to follow
                continue
            a, b = rungs(even(a, 2.0), even(b, 2.0), 4 * n)
            # left is the hand of the smaller x when the hair hangs down
            mid = 0.5 * (a + b)
            d = np.gradient(mid, axis=0)
            d = -smooth(d, 6)
            s = np.sum((b - a) * np.stack([d[:, 1], -d[:, 0]], 1), axis=1) / (np.linalg.norm(d, axis=1) + 1e-9)
            flip = np.median(s) < 0
            if flip:
                a, b, s = b, a, -s
            keep = len(s)
            thin = np.flatnonzero(s < 2.5)  # both edges ran into one line: the root is hidden there
            thin = thin[thin > 0.25 * len(s)]
            if len(thin):
                keep = max(int(thin[0]), 8)
            a, b = a[:keep][::-1], b[:keep][::-1]
            if min(np.linalg.norm(np.diff(v, axis=0), axis=1).sum() for v in (a, b)) < 4:
                e["real"] = False
                continue
            a, b = (
                smooth(even(v, np.linalg.norm(np.diff(v, axis=0), axis=1).sum() / (n - 1))[:n], 0.8) for v in (a, b)
            )
            if self.root is not None:  # a piece whose free end lies at the root was read from below
                first, last = (np.linalg.norm(0.5 * (a[k] + b[k]) - self.root) for k in (0, -1))
                if last < min(self.around, first):
                    a, b = b[::-1], a[::-1]
            cut = e["tip"][0] != e["tip"][1]
            self.strips.append(Strip(a, b, cut=cut, goes=e["goes"], flip=flip, note="/".join(e["why"])))
        self.ends = [e for e in self.ends if e["real"]]

    def _order(self):
        """At a notch the lock whose edge runs smoothly on into a drawn line lies in front of the other."""
        h, self.pairs = self.hair, []
        n = len(self.ends)

        def score(e, j):
            side, path = e["side"][j], e["path"][j]
            if path is None or len(path) < 9:
                return None
            k = min(14, len(side) - 1)
            v, w = side[-1] - side[-1 - k], path[min(9, len(path) - 1)] - path[3]
            turn = abs(float(wrap(heading(w) - heading(v))))
            on = float(np.clip(look(h.line, path[1:10, 0], path[1:10, 1]) / h.strong, 0, 1.4).mean())
            return on - 1.2 * turn

        for i in range(n):
            j = next(
                (
                    q
                    for q in range(n)
                    if self.ends[q]["loop"] == self.ends[i]["loop"]
                    and np.allclose(self.ends[q]["p"][0], self.ends[i]["p"][-1])
                ),
                None,
            )
            if j is None or j == i:
                continue
            a, b = score(self.ends[i], 1), score(self.ends[j], 0)
            if a is not None and b is not None:
                self.pairs.append((i, j, a - b) if a > b else (j, i, b - a))
        level = np.zeros(n)
        for _ in range(n):  # who lies in front rises above everything it covers
            new = level.copy()
            for f, b, sure in self.pairs:
                if sure > 0.05:
                    new[f] = max(new[f], level[b] + 1)
            if (new == level).all() or new.max() > 12:
                break
            level = new
        for s, v in zip(self.strips, level, strict=True):
            s.over = float(v)

    # ---- what no free end showed ---------------------------------------------------------------------------------
    def _under(self, strips):
        im = Image.new("1", self.hair.inside.shape[::-1])
        d = ImageDraw.Draw(im)
        for s in strips:
            d.polygon([tuple(v) for v in np.vstack([s.left, s.right[::-1]])], fill=1)
        return np.asarray(im)

    def covered(self):
        """The part of the hair that lies under at least one lock."""
        return self._under(self.strips)

    def _run(self, seed, part, sign, most=1400, step=3.0):
        """Along the flow from a point, as long as the leftover piece lies near."""
        h, p, out, lost = self.hair, np.array(seed, float), [], 0
        x, y = int(round(p[0])), int(round(p[1]))
        way = sign * np.array([self.tx[y, x], self.ty[y, x]])
        last, turned = way, 0.0
        for _ in range(int(most / step)):
            turned += float(np.arctan2(last[0] * way[1] - last[1] * way[0], last @ way))
            if abs(turned) > 1.9:  # hair does not run round in a ring
                break
            last = way
            p = p + step * way
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= y < part.shape[0] and 0 <= x < part.shape[1]):
                break
            if not h.inside[y, x]:  # it meets the outline at a slant: go on along it
                b = np.array([h.inx[y, x], h.iny[y, x]])
                side = np.array([-b[1], b[0]])
                if abs(side @ way) < 0.5:
                    break
                way = side * np.sign(side @ way)
                p = p + 4.0 * b
                x, y = int(round(p[0])), int(round(p[1]))
                if not (0 <= y < part.shape[0] and 0 <= x < part.shape[1]) or not h.inside[y, x]:
                    break
            q = np.array([self.tx[y, x], self.ty[y, x]])
            q = q if q @ way >= 0 else -q
            way = 0.6 * way + 0.4 * q
            way /= np.linalg.norm(way)
            lost = 0 if part[y, x] else lost + 1
            if lost * step > 45:
                break
            out.append(p.copy())
        return out[: len(out) - lost] if lost else out

    def _between(self):
        """The way the hair runs in places without a drawn line: that of the locks beside them and of the outline."""
        h = self.hair
        hair = h.inside.astype(F)
        ev = np.clip(blur(np.clip(h.line / h.strong, 0, 1) * hair, 14) / (blur(hair, 14) + 1e-3) / 0.10, 0, 1)
        rim = (
            (h.deep > 0) & (h.deep < 2.0) & (h.iny > -0.3)
        )  # locks end where the hair ends below, they do not run along it
        c2, s2 = h.rimc * rim, h.rims * rim
        for s in self.strips:
            for v in (s.left, 0.5 * (s.left + s.right), s.right):
                q = even(v, 1.0)
                d = np.gradient(q, axis=0)
                d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
                x, y = np.rint(q).astype(int).T
                ok = (x >= 0) & (y >= 0) & (x < hair.shape[1]) & (y < hair.shape[0])
                c2[y[ok], x[ok]], s2[y[ok], x[ok]] = (d[:, 0] ** 2 - d[:, 1] ** 2)[ok], (2 * d[:, 0] * d[:, 1])[ok]
        c2, s2 = c2.astype(F), s2.astype(F)
        oc, os_, left = np.zeros_like(c2), np.zeros_like(c2), np.ones_like(c2)
        for s in (4, 10, 24, 60, 150):
            gc, gs = blur(c2, s), blur(s2, s)
            m = np.hypot(gc, gs) + 1e-20
            conf = (
                np.clip(m * s * 8, 0, 1) ** 2 if s < 150 else 1.0
            )  # a single line a width s away gives m * s of about 0.25
            oc, os_, left = oc + left * conf * gc / m, os_ + left * conf * gs / m, left * (1 - conf)
        m = np.hypot(oc, os_) + 1e-20
        c, s = ev * h.c2 + (1 - ev) * oc / m, ev * h.s2 + (1 - ev) * os_ / m
        th = 0.5 * np.arctan2(s, c)
        self.tx, self.ty = np.cos(th), np.sin(th)

    def _fill(self, most=60, n=64):
        """Hair that shows between the locks, without an end of its own, belongs to locks that lie behind them."""
        h = self.hair
        self._between()
        left = h.inside & ~self.covered() & (h.deep > 1.2)
        for _ in range(most):
            name, k = label(left)
            if not k:
                break
            size = np.bincount(name.ravel())[1:]
            i = int(np.argmax(size)) + 1
            if size[i - 1] < self.least:
                break
            part = name == i
            deep = distance_transform_edt(part)
            y, x = np.unravel_index(np.argmax(deep), deep.shape)
            seed = (float(x), float(y))
            mid = np.array(self._run(seed, part, -1)[::-1] + [np.array(seed)] + self._run(seed, part, 1))
            if len(mid) < 14:  # too short for a lock: the layer underneath has its colour
                left &= ~part
                continue
            ends = mid[[0, -1]]
            far = np.linalg.norm(ends - self.root, axis=1) if self.root is not None else ends[:, 1]
            mid = mid if far[0] <= far[1] else mid[::-1]
            mid = smooth(even(mid, max(3.0, 3.0 * len(mid) / 400)), 4)
            d = np.gradient(mid, axis=0)
            nrm = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
            r = np.arange(-140, 141) * 1.0
            on = (
                look(part.astype(F), mid[:, 0, None] + nrm[:, 0, None] * r, mid[:, 1, None] + nrm[:, 1, None] * r)
                > 0.5
            )
            lo, hi = np.full(len(mid), np.nan), np.full(len(mid), np.nan)
            for q in range(len(mid)):  # the run of the piece that lies nearest to the line
                idx = np.flatnonzero(on[q])
                if not len(idx):
                    continue
                cut = np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1)
                run = min(cut, key=lambda c: max(c[0] - 140, 140 - c[-1], 0))
                if max(run[0] - 140, 140 - run[-1], 0) < 30:
                    lo[q], hi[q] = r[run[0]], r[run[-1]]
            ok = np.isfinite(lo)
            if ok.sum() < 5:
                left &= ~part
                continue
            q = np.arange(len(mid))
            lo, hi = (np.interp(q, q[ok], v[ok]) for v in (lo, hi))
            w = max(5, len(mid) // 5)  # nobody sees how far it goes under the others: its own edges are calm
            lo = np.minimum(
                gaussian_filter1d(
                    minimum_filter1d(median_filter(lo, 5, mode="nearest"), w, mode="nearest"),
                    w / 2.5,
                    mode="nearest",
                ),
                lo + 6,
            )
            hi = np.maximum(
                gaussian_filter1d(
                    maximum_filter1d(median_filter(hi, 5, mode="nearest"), w, mode="nearest"),
                    w / 2.5,
                    mode="nearest",
                ),
                hi - 6,
            )
            tuck = 9.0  # it goes on under its neighbours
            a, b = mid + nrm * (lo - tuck)[:, None], mid + nrm * (hi + tuck)[:, None]
            for v in (a, b):  # but never past the outline of the hair
                for _ in range(16):
                    gone = look(h.cover, v[:, 0], v[:, 1]) < 0.5
                    v[gone] += 3.0 * np.stack(
                        [look(h.inx, v[gone, 0], v[gone, 1]), look(h.iny, v[gone, 0], v[gone, 1])], 1
                    )
            if np.median(np.sum((b - a) * np.stack([d[:, 1], -d[:, 0]], 1), axis=1)) < 0:
                a, b = b, a
            a, b = (
                smooth(even(v, np.linalg.norm(np.diff(v, axis=0), axis=1).sum() / (n - 1))[:n], 0.8) for v in (a, b)
            )
            s = Strip(a, b, over=-1.0, note="fill")
            self.strips.append(s)
            left &= ~self._under([s])
            name, k = label(left & part)  # narrow slivers beside it are its own
            for j in range(1, k + 1):
                piece = name == j
                if piece.sum() < self.least:
                    left &= ~piece

    # ---- lines inside a lock -----------------------------------------------------------------------------------------
    def grid(self, s, f, across=41, along=96):
        """A picture seen in the lock's own coordinates: rows run from the root to the tip, columns from left to right."""
        t = np.linspace(0, len(s.left) - 1, along)
        a, b = (
            np.column_stack([np.interp(t, np.arange(len(v)), v[:, i]) for i in (0, 1)]) for v in (s.left, s.right)
        )
        u = np.linspace(0, 1, across)[None]
        x, y = a[:, :1] * (1 - u) + b[:, :1] * u, a[:, 1:] * (1 - u) + b[:, 1:] * u
        return look(f, x, y) if f.ndim == 2 else np.stack([look(f[..., i], x, y) for i in range(f.shape[2])], -1)

    @staticmethod
    def _seam(g, lo, hi, slope=1, bend=0.05):
        """The strongest line through a grid from the first row to the last: a column for every row."""
        m, n = g.shape
        c = np.arange(n)
        cost = np.where((c >= lo) & (c <= hi), -g, 9.0)
        best, came = cost[0].copy(), np.zeros((m, n), int)
        for i in range(1, m):
            opts = np.stack(
                [
                    np.r_[np.full(max(k, 0), 99.0), best[max(-k, 0) : n - max(k, 0)], np.full(max(-k, 0), 99.0)]
                    + bend * abs(k)
                    for k in range(-slope, slope + 1)
                ]
            )
            j = np.argmin(opts, 0)
            came[i] = c - (j - slope)
            best = opts[j, c] + cost[i]
        out = [int(np.argmin(best))]
        for i in range(m - 1, 0, -1):
            out.append(int(came[i][out[-1]]))
        return np.array(out[::-1])

    def _part(self, widest):
        """A lock that is too wide is divided along its strongest inner line."""
        done, todo = [], list(self.strips)
        weight = np.clip(self.hair.line / self.hair.strong, 0, 1.2)
        while todo:
            s = todo.pop()
            if np.percentile(s.width, 85) < widest:
                done.append(s)
                continue
            g = self.grid(s, weight)
            mid = (
                gaussian_filter1d(
                    self._seam(g - 0.35 * np.abs(np.linspace(-1, 1, 41)), 10, 30).astype(float), 3.0, mode="nearest"
                )
                / 40
            )
            t = np.interp(np.linspace(0, 1, len(s.left)), np.linspace(0, 1, len(mid)), mid)[:, None]
            cut = s.left * (1 - t) + s.right * t
            for a, b in ((s.left, cut), (cut, s.right)):
                todo.append(Strip(a, b, over=s.over, cut=s.cut, goes=s.goes, note=s.note + "/part"))
        self.strips = done[::-1]

    def _inner(self, s, most=5, across=41, along=96):
        """The drawn lines that run inside a lock, strongest first: columns (place from root to tip, place across, strength)."""
        if s.width.max() < 14:
            return []
        g = np.clip(self.grid(s, self.hair.line, across, along) / self.hair.strong, 0, 1.4)
        w = np.interp(np.linspace(0, 1, along), np.linspace(0, 1, len(s.left)), s.width)
        u = np.linspace(0, 1, across)[None] * w[:, None]
        g[(u < 4.0) | (w[:, None] - u < 4.0)] = 0  # the edges themselves are drawn apart
        out = []
        for _ in range(most):
            c = self._seam(g, 1, across - 2, bend=0.10)
            v = gaussian_filter1d(g[np.arange(along), c], 2.0)
            on = v > 0.42
            name, k = label(on)
            if not k:
                break
            runs = [np.flatnonzero(name == j) for j in range(1, k + 1)]
            r = max(runs, key=lambda r: v[r].sum())
            if len(r) < 0.12 * along or len(r) / along * s.length < 26:
                break
            cc = gaussian_filter1d(c[r].astype(float), 2.0, mode="nearest") / (across - 1)
            out.append(np.column_stack([r / (along - 1), cc, v[r]]))
            for i, q in zip(r, c[r], strict=True):
                g[i, max(q - 3, 0) : q + 4] = 0
        return out


def spring(h, band=None, centre=0.0, upper=0.45, step=8):
    """Where the hair springs from: the point that the drawn lines around it run towards. In working pixels.

    Every line near a candidate votes with the angle by which it misses it; far lines have bent and count less. The
    place has to lie on the hair, and the hair has to fall from it alike on both sides: on a long arc every place has
    lines that run towards it, but there they rise on one side. centre: how much is lost on the way from the middle to
    the edge, for a drawing with so few lines that several places would do.
    """
    ys, xs = np.nonzero(h.inside)
    top, wide, tall = ys.min(), np.ptp(xs), min(np.ptp(ys), 1.3 * np.ptp(xs))
    w = np.clip(h.line / h.strong, 0, 1.2) * (h.deep > 5)
    k = 5
    yy, xx = np.nonzero(w[::k, ::k] > 0.35)
    yy, xx = yy * k, xx * k
    keep = yy < top + 0.8 * tall
    yy, xx = yy[keep], xx[keep]
    v, tx, ty = w[yy, xx], h.tx[yy, xx], h.ty[yy, xx]
    best, mid = [], 0.5 * (xs.min() + xs.max())
    on = binary_dilation(h.inside, iterations=4)
    for y in np.arange(*(band or (top - 0.03 * wide, top + upper * tall)), step):
        for x in np.arange(xs.min() + 0.15 * wide, xs.max() - 0.15 * wide, step):
            if not on[int(np.clip(y, 0, on.shape[0] - 1)), int(x)]:
                continue
            dx, dy = xx - x, yy - y
            d = np.hypot(dx, dy) + 1e-6
            near = (d > 0.03 * wide) & (d < 0.42 * wide)
            if near.sum() < 40:
                continue
            miss = np.abs(tx * dy - ty * dx)[near] / d[near]
            q = v[near] * np.exp(-d[near] / (0.16 * wide)) / d[near]
            # Lines should leave in many directions, not run past on one side
            a = np.floor((np.arctan2(dy[near], dx[near]) + np.pi) / (np.pi / 8)).astype(int) % 16
            share = np.bincount(a, q, 16)
            spread = np.minimum(share / share.sum(), 1 / 8).sum()
            west = dx[near] < 0
            side = q[west].sum() / q.sum()
            falls = [((dy[near] / d[near] * q)[m].sum() / max(q[m].sum(), 1e-9)) for m in (west, ~west)]
            tilt = max(abs(falls[0] - falls[1]) - 0.1, 0) * min(1, 4 * side, 4 - 4 * side) if centre else 0.0
            best.append(
                (
                    (np.minimum(miss, 0.6) * q).sum() / q.sum()
                    - 0.45 * spread
                    + 0.3 * tilt
                    + 2 * centre * abs(x - mid) / wide,
                    x,
                    y,
                )
            )
    best.sort()
    c = np.array(best[:12])
    return c[:, 1:].mean(0) if np.ptp(c[:, 1]) + np.ptp(c[:, 2]) < 0.15 * wide else c[0, 1:]


@dataclass
class Combed:
    """The locks of one layer, and the pictures they were read from at one byte per value.

    Points are in working pixels: `out` turns them into pixels of the layer.
    """

    strips: list
    root: np.ndarray
    scale: float
    origin: np.ndarray
    rgb: np.ndarray
    cover: np.ndarray
    line: np.ndarray
    deep: np.ndarray
    covered: float = 0.0
    spill: float = 0.0
    filled: float = 0.0

    def out(self, p):
        return np.asarray(p, float) / self.scale + self.origin

    @property
    def pictures(self):
        """Colours 0..1, where there is hair, how strong a line runs there, and the distance from the edge."""
        return self.rgb.astype(F) / 255, self.cover > 127, self.line.astype(F) / 180, self.deep.astype(F)


def comb(picture, root=None, *, rows=None, centre=0.0):
    """Read the locks of a layer that shows nothing but hair.

    root: where the hair springs from, in pixels of the layer. Without it the place is searched for, in the band of
    rows between the two given ones or in the upper part of the hair.
    """
    h = Hair(picture)
    if root is not None:
        root = h.into(np.asarray(root, float))
    else:
        band = None if rows is None else tuple(h.into(np.asarray(p, float))[1] for p in rows)
        root = spring(h, band, centre)
    c = Comb(h, h.out(root))
    inside, covered = h.inside, c.covered()
    size = np.array([s.width.mean() * s.length for s in c.strips])
    blind = np.array([s.note.startswith("fill") for s in c.strips], bool)
    return Combed(
        c.strips,
        root,
        h.scale,
        h.origin,
        (h.rgb * 255).astype("u1"),
        (h.cover * 255).astype("u1"),
        (np.clip(h.line / h.strong, 0, 1.4) * 180).astype("u1"),
        h.deep.astype("f2"),
        float((covered & inside).sum() / inside.sum()),
        float((covered & ~inside).sum() / inside.sum()),
        float(size[blind].sum() / max(size.sum(), 1e-6)),
    )
