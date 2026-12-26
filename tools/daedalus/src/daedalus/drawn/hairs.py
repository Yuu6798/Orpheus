"""The read locks of every view as a table: edges, order, colours, inner lines; and the body of the hair."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_opening,
    gaussian_filter,
    gaussian_filter1d,
    label,
    maximum_filter,
    median_filter,
)

from .combing import comb
from .lines import F, contours, even, lab, look, plain
from .views import Front, Rear, Side, opened, spans

A = np.array
BACK, BANGS, SIDE, REAR, HEAD = (
    ("front", "back"),
    ("front", "bangs"),
    ("left", "hair"),
    ("rear", "hair"),
    ("front", "head"),
)


def combed(kit, face):
    """The locks of every hair layer of a kit: bangs, back, left, rear.

    Bangs and the hair behind them spring from the same place, and only the bangs show it. Its row holds for the side
    view too, so that the search there is short.
    """
    bangs = comb(kit.need(*BANGS), centre=0.1)
    root = bangs.out(bangs.root)
    row, side = Front(face).table(root[None])[0, 1], Side(face)
    rows = [side.picture(A([[0.0, row + d]]))[0] for d in (-14, 14)]
    with ThreadPoolExecutor(3) as pool:
        jobs = {}
        if kit.layer(*BACK) is not None:
            jobs["back"] = pool.submit(comb, kit.need(*BACK), root)
        jobs["left"] = pool.submit(comb, kit.need(*SIDE), rows=rows)
        if kit.layer(*REAR) is not None:
            jobs["rear"] = pool.submit(comb, kit.need(*REAR), centre=0.1)
    return {"bangs": bangs} | {key: job.result() for key, job in jobs.items()}


def alpha(kit, part):
    im = kit.layer(*part)
    return (
        np.asarray((im if im is not None else Image.new("RGBA", kit.need(*BANGS).size)).getchannel("A")).astype(F)
        / 255
    )


def spread(rgb, ok, step=8):
    """The colours of the good pixels carried on over the whole picture, on every eighth pixel: near them their own
    mean, further away that of a wider and wider area. What a transparent pixel holds never counts."""
    h, w = (s // step * step for s in ok.shape)
    m = ok[:h, :w].astype(F)

    def small(v):
        return v.reshape(h // step, step, w // step, step).mean((1, 3))

    m0, c0 = small(m), [small(rgb[:h, :w, j] * m) for j in range(3)]
    acc, wt = np.zeros((*m0.shape, 3)), np.full(m0.shape, 1e-12)
    for s, g in ((1.1, 1.0), (4, 1e-2), (12, 1e-4), (40, 1e-6)):
        acc += g * np.stack([gaussian_filter(c, s) for c in c0], -1)
        wt += g * gaussian_filter(m0, s)
    return acc / wt[..., None]


def filled(rgb, cover, line, deep, far=2.0):
    """Where the colour of the hair itself shows: not on the drawn lines, and not on the outline, however thick that is.

    How thick it is shows in the lightness by the distance from the edge: from there on it is that of the middle.
    What is far brighter than the gloss is paper that was left between the strands.
    """
    v = rgb @ A([0.299, 0.587, 0.114], F)
    by = [np.median(v[m]) if (m := cover & (deep > d) & (deep <= d + 1)).sum() > 50 else np.nan for d in range(24)]
    mid, ink = (
        float(np.median(v[cover & (deep > 18)])) if (cover & (deep > 18)).any() else float(np.median(v[cover])),
        float(np.nanmin(by[:8])),
    )
    usual, gloss = np.percentile(v[cover], [50, 98])
    ok = cover & (line < 0.42) & (deep > far) & (v <= gloss + 0.6 * (gloss - usual))
    if mid - ink < 0.015:
        return ok
    level = ink + 0.7 * (mid - ink)
    wide = next((d for d in range(int(np.nanargmin(by[:8])), 24) if by[d] > level), 24)
    return ok & ~((deep <= wide + 1.5) & (v < level))


def tones(comb, strips, along=44, across=9):
    """For every lock its colours, root to tip and left to right, as far as it is seen (line pixels are left out), how
    much of it is seen, how much of every row has paint under it at all, and how much of a line runs along its two edges.
    """
    rgb, cover, line, deep = comb.pictures
    h, w = cover.shape
    ident = Image.new("I", (w, h), 0)
    d = ImageDraw.Draw(ident)
    for i in np.argsort([s.over for s in strips], kind="stable"):
        s = strips[i]
        d.polygon([tuple(v) for v in np.vstack([s.left, s.right[::-1]])], fill=int(i) + 1)
    ident = np.asarray(ident)
    ok = filled(rgb, cover, line, deep)
    out = []
    fa, fu = 4 * along, 4 * across + 1
    over = spread(rgb, ok)
    rim = np.maximum(
        maximum_filter(line, 9), 1.0 * (maximum_filter(1.0 - cover, 9) > 0)
    )  # the outline is always drawn
    for i, s in enumerate(strips):
        t = np.linspace(0, len(s.left) - 1, fa)
        a, b = (
            np.column_stack([np.interp(t, np.arange(len(v)), v[:, j]) for j in (0, 1)]) for v in (s.left, s.right)
        )
        u = np.linspace(0, 1, fu)[None]
        x, y = a[:, :1] * (1 - u) + b[:, :1] * u, a[:, 1:] * (1 - u) + b[:, 1:] * u
        xi, yi = np.clip(np.rint(x).astype(int), 0, w - 1), np.clip(np.rint(y).astype(int), 0, h - 1)
        c = np.stack([look(rgb[..., j], x, y) for j in range(3)], -1)
        m = (ok[yi, xi] & (ident[yi, xi] == i + 1)).astype(float)
        back = np.stack([look(over[..., j], x / 8 - 0.4375, y / 8 - 0.4375) for j in range(3)], -1) * 0.95
        seen = float(((ident[yi, xi] == i + 1) & cover[yi, xi]).mean())
        if m.sum() < 12:  # nothing but lines: the colours around it count
            m = np.zeros(m.shape)
        acc, wt = np.zeros_like(c, float), np.zeros(m.shape)
        for (sa, su), g in (((1.6, 1.3), 1.0), ((5, 3.5), 0.02)):
            q = gaussian_filter(m, (sa, su), mode="nearest")
            acc += g * np.stack([gaussian_filter(c[..., j] * m, (sa, su), mode="nearest") for j in range(3)], -1)
            wt += g * q
        near = 2e-4
        acc += near * back
        wt += near
        c = acc / (wt[..., None] + 1e-15)
        ia, iu = (
            np.linspace(0, fa - 1, along).round().astype(int),
            np.linspace(0, fu - 1, across).round().astype(int),
        )
        edge = np.stack(
            [gaussian_filter1d(np.clip(rim[yi[:, j], xi[:, j]], 0, 1), 3.0, mode="nearest") for j in (0, -1)], 1
        )
        out.append(
            (c[ia][:, iu], seen, gaussian_filter1d(cover[yi, xi].mean(1), 2.0, mode="nearest")[ia], edge[ia])
        )
    dark = cover & (line > 0.9) & (deep > 3)
    return out, (np.median(rgb[dark], 0) if dark.any() else np.zeros(3)), rgb[ok]


def table(comb, view, *, n=44, over=None):
    """over: a layer that lies in front of these locks; what it hides was never drawn, only made up."""
    strips = [s for s in comb.strips if s.length > 20 and s.width.max() > 2]
    tone, ink, pixels = tones(comb, strips)
    out = []
    for s, (c, seen, own, edge) in zip(strips, tone, strict=True):
        left, right = s.left, s.right
        ring = np.vstack([left, right[::-1]])
        lines = [np.asarray(v, float) for v in s.lines]
        if (
            np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]) > 0
        ):  # left must lie on the left
            left, right, c, edge = right, left, c[:, ::-1], edge[:, ::-1]
            lines = [np.column_stack([v[:, 0], 1 - v[:, 1], v[:, 2:]]) for v in lines]
        a, b = (
            view.table(comb.out(even(v, np.linalg.norm(np.diff(v, axis=0), axis=1).sum() / (n - 1))[:n]))
            for v in (left, right)
        )
        if len(a) < n or len(b) < n:
            continue
        hid = {}
        if over is not None:
            p = view.picture(0.5 * (a + b))
            hid = dict(hidden=np.round(look(np.pad(over, 1), p[:, 0] + 1, p[:, 1] + 1), 2))
        out.append(
            dict(
                **hid,
                left=a,
                right=b,
                over=s.over,
                goes=bool(s.goes),
                fill=s.note.startswith("fill"),
                seen=seen,
                own=np.round(own, 2),
                edge=np.round(edge, 2),
                tones=np.rint(c * 255),
                lines=lines,
            )
        )
    root = view.table(comb.out(comb.root)[None])[0]
    return out, root, ink, pixels


def runs(v, x, least=8.0):
    """The stretches of a row that are hair, as (first, last), leaving out what is thinner than `least`."""
    d = np.diff(np.r_[0, v.astype(int), 0])
    return [
        (x[i], x[j - 1])
        for i, j in zip(np.flatnonzero(d > 0), np.flatnonzero(d < 0), strict=True)
        if x[j - 1] - x[i] >= least
    ]


def fill(rows, v, w=3):
    """Gaps closed along the rows and single spikes taken out."""
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return None
    q = np.interp(rows, rows[ok], v[ok])
    return gaussian_filter1d(median_filter(q, 2 * w + 1, mode="nearest"), 1.5, mode="nearest")


def body(kit, r, front, side):
    """What both outlines say about the volume of the hair, row by row, on the table.

    half: how wide it is from the front (all of it, the bangs alone). From the side:
    front, its foremost edge; strand0 and strand1, the lock that hangs before the ear; mass, where the hair behind
    the ear begins; back.
    """
    rows = np.arange(-40.0, 760.0, 4.0)
    x = np.arange(-420, 521, 1.0)
    al = [alpha(kit, p) for p in (BACK, BANGS)]
    s = r["skull"]
    at = A(s["at"])
    f_skin, m_skin = (np.interp(rows, s["rows"], at[:, i]) for i in (1, 2))
    half = {}
    for key, a in (("all", np.maximum(*al)), ("bangs", al[1])):
        lo, hi, _ = spans(front, a, rows, -420, 420)
        k = np.isfinite(lo)
        v = np.full(len(rows), np.nan)
        v[k] = opened(0.5 * (hi - lo)[k], 4)
        half[key] = v
    l2, h2, v = spans(side, alpha(kit, SIDE), rows, -420, 520)
    v = binary_opening(v, np.ones((1, 7), bool))
    out = {k: np.full(len(rows), np.nan) for k in ("front", "strand0", "strand1", "mass", "back")}
    for i in range(len(rows)):
        q = runs(v[i], x)
        if not q:
            continue
        out["front"][i], out["back"][i] = q[0][0], q[-1][1]
        # Whatever lies over the face is fringe. What follows it hangs before the ear or behind it.
        face = f_skin[i] + 0.30 * (m_skin[i] - f_skin[i])
        rest = [w for w in q if w[1] > face + 10]
        if rest:
            big = max(rest, key=lambda w: w[1] - w[0])
            out["mass"][i] = max(big[0], out["front"][i])
            before = [w for w in rest if w[1] < big[0]]
            if before:
                out["strand0"][i], out["strand1"][i] = before[0][0], before[-1][1]
    # One crown for both drawings: over row 70 the side view is stretched until its top meets that of the front view
    f0, s0 = (rows[np.flatnonzero(np.isfinite(q))[0]] for q in (half["all"], out["back"]))
    at = np.where(rows < 70, 70 - (70 - rows) * (70 - s0) / (70 - f0), rows)
    for key, q in out.items():
        ok = np.isfinite(q)
        if not ok.any():  # hair in one piece from the bangs to the nape has no lock before the ear
            continue
        lo = rows[ok][0]
        out[key] = np.where(
            at < min(lo, 70) - 1e-6, np.nan, np.where((rows < 70), np.interp(at, rows[ok], q[ok]), q)
        )
    k = np.flatnonzero(np.isfinite(half["all"]) & np.isfinite(out["back"]))
    res = dict(
        rows=rows,
        top=rows[k[0]] - 4.0,
        end=float(rows[k[-1]] - 4),
        crown_front=float(np.nanmin(np.where(rows < 60, out["front"], np.nan))),
    )
    for key, q in half.items():
        q[k[-1] - 1 :] = np.nan
        res["half_" + key] = fill(rows, q)
    # Far above the eyes all hair lies on the head: a gap there is one between two locks, and nothing hangs yet. And
    # where the hair comes apart only below the ear, it covers the ear in one piece: those are its tips
    eye = r["eyes"][r["use"]]["iris"]["centre"][1]
    first = eye - 85.0
    has = rows[np.isfinite(out["strand0"])]
    hangs = len(has) > 6 and has[-1] > first + 24 and has[0] < eye + 60
    if not hangs:  # then the front of that piece, below the fringe, takes the place of the lock before the ear
        edge = np.where(out["mass"] > f_skin + 5, out["mass"], np.nan)
        beside = np.isfinite(edge) & (rows > eye) & (rows < eye + 60)
        if beside.sum() > 6 and np.median((edge - m_skin)[beside]) < -10:
            on = (rows > first) & (np.abs(edge - np.median(edge[beside])) < 40)
            has, hangs = rows[on], True
            out["strand0"] = np.where(on, edge, np.nan)
            out["strand1"] = np.minimum(out["strand0"] + 50, 0.5 * (out["strand0"] + out["back"]))
            out["mass"] = np.where(on, out["strand1"], out["mass"])
    res["strand"] = [float(max(has[0], first)), float(has[-1])] if hangs else None
    for key, q in out.items():
        q[k[-1] - 1 :] = np.nan
        res[key] = fill(rows, q)
    return res


def masks(kit, r, front, side, step=4.0):
    """Where hair is drawn, on a coarse table grid: front view and side view, and in the front view the layer of the
    fringe for itself. An ear drawn over the hair behind it counts as no hair."""
    x, y = np.arange(-400, 401, step), np.arange(-30, 700, step)
    X, Y = np.meshgrid(x, y)
    out = {}

    def seen(view, files):
        a = np.maximum.reduce([alpha(kit, p) for p in files])
        p = view.picture(np.column_stack([X.ravel(), Y.ravel()]))
        return (look(np.pad(a, 1), p[:, 0] + 1, p[:, 1] + 1) > 0.5).reshape(X.shape)

    s = r["skull"]
    w = np.interp(y, s["rows"], A(s["at"])[:, 0])
    ear = seen(front, [HEAD]) & ~seen(front, [BANGS]) & (np.abs(X) > 0.97 * w[:, None]) & (Y < s["rows"][-1] - 60)
    ear = binary_opening(ear, np.ones((3, 3), bool))
    v = seen(front, [BACK, BANGS]) & ~ear
    # Layers cut apart leave gaps between them. Over the ears only the opening of the face shows skin
    part, _ = label(~v)
    q = part[(np.abs(X) < 0.5 * w[:, None]) & (Y > 0.55 * s["rows"][-1]) & (Y < 0.95 * s["rows"][-1])]
    face = np.bincount(q[q > 0]).argmax() if (q > 0).any() else 0
    low = y[ear.any(1)].min() if ear.any() else 0.55 * s["rows"][-1]
    between = np.logical_or.accumulate(v, 1) & np.logical_or.accumulate(v[:, ::-1], 1)[:, ::-1]
    v |= between & (part != face) & (Y < low)
    for key, mask in (("front", v), ("fringe", seen(front, [BANGS])), ("side", seen(side, [SIDE]))):
        out[key] = ["".join("1" if q else "0" for q in row) for row in mask]
    shown = None
    if r["ear"] is not None:  # an ear that hair covers in the side view opens nothing
        p = A(r["ear"], float)
        q = 0.5 * (p.min(0) + p.max(0)) + 0.6 * (p - 0.5 * (p.min(0) + p.max(0)))
        q = side.picture(np.vstack([q, 0.5 * (q + q.mean(0))]))
        if np.mean(look(np.pad(alpha(kit, SIDE), 1), q[:, 0] + 1, q[:, 1] + 1) < 0.5) > 0.35:
            shown = [float(p[:, 1].min()), float(p[:, 1].max())]
    return dict(x0=-400, y0=-30, step=step, ear=shown, **out)


def soft(combs, front, side, rear=None, step=5.0):
    """The colours of the hair without its locks: every view on a coarse table grid, blurred, filled beyond its edges."""
    x, y = np.arange(-300, 301, step), np.arange(-30, 700, step)
    X, Y = np.meshgrid(x, y)
    out = {}
    for key, view, files in (
        ("front", front, ("back", "bangs")),
        ("side", side, ("left",)),
        ("rear", rear, ("rear",)),
    ):
        c = w = None
        for f in files:
            if f not in combs or view is None:
                continue
            q = combs[f]
            rgb, hair, line, deep = q.pictures
            ok = filled(rgb, hair, line, deep, 3.0).astype(F)
            p = (view.picture(np.column_stack([X.ravel(), Y.ravel()])) - q.origin) * q.scale + 1
            s = float(np.linalg.norm(np.subtract(*view.picture(A([[step, 200.0], [0.0, 200.0]]))))) * 0.5 * q.scale

            def at(v, s=s, p=p):
                return look(np.pad(gaussian_filter(v, s), 1), p[:, 0], p[:, 1]).reshape(X.shape)

            c1, w1, on = np.stack([at(rgb[..., j] * ok) for j in range(3)], -1), at(ok), at(hair.astype(F))
            c, w = (c1, w1) if c is None else (c * (1 - on[..., None]) + c1, w * (1 - on) + w1)
        if c is None:
            continue
        acc, wt = np.zeros_like(c), np.zeros_like(w)
        for sigma, g in ((1.6, 1.0), (6, 1e-2), (25, 1e-4), (80, 1e-6)):
            acc += g * np.stack([gaussian_filter(c[..., j], sigma) for j in range(3)], -1)
            wt += g * gaussian_filter(w, sigma)
        out[key] = np.rint(np.clip(acc / (wt[..., None] + 1e-12), 0, 1) * 255).astype(int)
    return dict(x0=-300, y0=-30, step=step, **out)


def palette(pix):
    """Colours of the hair from dark to bright: medians along its lightness."""
    v = pix @ A([0.299, 0.587, 0.114])
    q = np.percentile(v, [2, 10, 25, 50, 75, 90, 98])
    return [[float(100 * a), *(np.median(pix[np.abs(v - a) < 0.02 + 1e-3], 0) * 255)] for a in q]


def levels(comb, n=5):
    """The steps of lightness the drawing is made of (k-means on the lightness of the painted places), how much single
    hairs differ from what lies around them, away from the drawn lines, and how much of the hair is free of lines."""
    rgb, cover, line, deep = comb.pictures
    ok = filled(rgb, cover, line, deep, 2.5)
    lum = rgb @ A([0.299, 0.587, 0.114], F)
    v = lum[ok]
    c = np.percentile(v, np.linspace(4, 96, n))
    for _ in range(30):
        i = np.abs(v[:, None] - c).argmin(1)
        c = A([v[i == k].mean() if (i == k).any() else c[k] for k in range(n)])
    calm = cover & (gaussian_filter(np.clip(line, 0, 1), 3) < 0.06) & (deep > 9)
    if calm.sum() < 2000:
        calm = ok
    m = calm.astype(F)
    soft = gaussian_filter(lum * m, 3) / (gaussian_filter(m, 3) + 1e-3)
    d = np.abs(lum - soft)[calm]
    return np.sort(c) * 255, 3 * float(np.percentile(d, 80)) * 255, float(calm.sum() / cover.sum())


def rim(kit, view):
    """How thick the line around the hair is drawn, in units of the table."""
    im = [np.asarray(q).astype(F) / 255 for k in ("back", "bangs") if (q := kit.layer("front", k)) is not None]
    c, a = im[0][..., :3], im[0][..., 3]
    for q in im[1:]:
        c, a = c + (q[..., :3] - c) * q[..., 3:], np.maximum(a, q[..., 3])
    loop = max(contours(gaussian_filter(a, 1.5)), key=len)
    p = even(loop, 4.0, closed=True)
    t = np.gradient(p, axis=0)
    n = np.column_stack([-t[:, 1], t[:, 0]]) / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    far = gaussian_filter(a, 6)
    if look(far, *(p + 8 * n).T).mean() < look(far, *(p - 8 * n).T).mean():
        n = -n
    u = np.linalg.norm(view.table(p[:1] + [100, 0]) - view.table(p[:1])) / 100  # units per pixel
    s = np.arange(0.25, 16, 0.25)  # units
    q = p[:, None] + (s[None, :, None] / u) * n[:, None]
    L = look(lab(c)[..., 0], q[..., 0].ravel(), q[..., 1].ravel()).reshape(q.shape[:2])
    base = np.median(L[:, s > 9], axis=1)
    dark = L < base[:, None] - 0.35 * (base - np.percentile(L[:, s < 4], 10, axis=1))[:, None]
    deep = base - L[:, s < 4].min(1) > 10
    first = np.argmax(dark, axis=1)
    runs = np.array([np.argmax(~np.append(d[i:], False)) for d, i in zip(dark, first, strict=True)]) * 0.25
    ok = deep & (s[first] < 2) & (runs < 7)
    return dict(width=float(np.median(runs[ok])) if ok.sum() > 20 else 1.0, share=float(ok.mean()))


def read(kit, r, combs):
    """The table of the hair. r: the table of the face, combs: the locks of the layers, see `combed`."""
    front, side = Front(r), Side(r)
    out = dict(body=body(kit, r, front, side), masks=masks(kit, r, front, side))
    a, root, ink, pix = table(combs["bangs"], front)
    out.update(bangs=a, root=root, ink=ink * 255, palette=palette(pix))
    out["levels"], out["grain"], out["calm"] = levels(combs["bangs"])
    out["back"] = table(combs["back"], front, over=alpha(kit, HEAD))[0] if "back" in combs else []
    out["left"], out["side_root"], *_ = table(combs["left"], side)
    rows = A([q for s in out["left"] for q in (*s["left"][:, 1], *s["right"][:, 1])])
    low, high = 70.0, float(np.percentile(rows, 0.2))
    for s in out["left"]:  # the crown of the side view meets that of the front view
        for e in ("left", "right"):
            q = s[e]
            q[:, 1] = np.where(
                q[:, 1] < low, low - (low - q[:, 1]) * (low - out["body"]["top"] - 3) / (low - high), q[:, 1]
            )
    rear = None
    if "rear" in combs:
        b = out["body"]
        ok = (A(b["rows"]) > b["top"]) & (A(b["rows"]) < b["end"])
        rear = Rear.fit(alpha(kit, REAR), A(b["rows"])[ok], A(b["half_all"])[ok])
        out["rear"], *_ = table(combs["rear"], rear)
        out["rear_at"] = [*rear.origin, rear.scale]
    out["soft"] = soft(combs, front, side, rear)
    out["rim"] = rim(kit, front)
    return plain(out)
