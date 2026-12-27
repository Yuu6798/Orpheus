"""Everything that is read of the bald head of one character, as small tables in units of the table."""

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, gaussian_filter1d, label

from . import turned
from .features import EyeKit, ear, mouth, mouth_corner, profile_eye
from .heads import DOWN, UP, FrontHead, SideHead
from .lines import F, contours, even, lab, look, plain
from .maps import paint
from .skull import Skull
from .traced import field, lash_line

EYES = ("white", "iris", "lash", "brow")


def rings(a, to, least=60, blur=1.2):
    """Outlines of a cut-out on the table, holes too, as lists of points."""
    out = []
    for q in contours(gaussian_filter(a, blur)):
        if len(q) >= least:
            out.append(to(even(q, max(2.0, len(q) / 900), closed=True)))
    return out


def ellipse(m):
    """Middle, half axes and turn of a blob, as if it were a filled ellipse."""
    ys, xs = np.nonzero(m)
    c = np.array([xs.mean(), ys.mean()])
    v, w = np.linalg.eigh(np.cov(np.vstack([xs, ys])) + np.eye(2) * 1e-6)
    return c, 2 * np.sqrt(v[::-1]), float(np.arctan2(w[1, 1], w[0, 1]))


def iris(rgb, a):
    """The painting of an iris in its own frame, -1..1 from edge to edge: ground, dark ring, pupil and lights."""
    m = a > 0.5
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    c, r = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)]), np.array([0.5 * (x1 - x0), 0.5 * (y1 - y0)])
    y, x = np.mgrid[y0:y1, x0:x1]
    u, v = (x + 0.5 - c[0]) / r[0], (y + 0.5 - c[1]) / r[1]
    q, on = rgb[y0:y1, x0:x1], m[y0:y1, x0:x1]
    L = lab(q)
    rad = np.hypot(u, v)
    inner = on & (rad < 0.93)
    chroma = np.hypot(L[..., 1], L[..., 2])
    base = np.stack(
        [
            gaussian_filter(L[..., i] * inner, 0.14 * r[0]) / (gaussian_filter(inner.astype(F), 0.14 * r[0]) + 1e-3)
            for i in range(3)
        ],
        -1,
    )
    # Lights: clean pale spots; the pupil: the dark spot nearest to the middle
    pale = inner & (L[..., 0] > 82) & (L[..., 0] > base[..., 0] + 9) & (chroma < 34)
    name, k = label(gaussian_filter(pale.astype(F), 0.8) > 0.5)
    lights = []
    for i in range(1, k + 1):
        b = name == i
        if b.sum() > 0.0016 * on.sum():
            e, h, t = ellipse(b)
            lights.append(
                dict(
                    at=((e + [x0, y0] - c) / r).tolist(),
                    radii=(h / r[0]).tolist(),
                    turn=t,
                    colour=(np.median(q[b], 0) * 255).tolist(),
                    area=float(b.sum() / on.sum()),
                )
            )
    lights = sorted(lights, key=lambda d: -d["area"])[:6]
    dark = inner & (rad < 0.62) & (L[..., 0] < base[..., 0] - 7) & ~pale
    name, k = label(gaussian_filter(dark.astype(F), 1.0) > 0.5)
    pupil = None
    if k:

        def worth(i):
            b = name == i
            e, h, _ = ellipse(b)
            away = np.hypot(*((e + [x0, y0] - c) / r))
            return b.sum() * np.exp(-3 * away) / (1 + (h[0] / max(h[1], 1) > 4))

        i = max(range(1, k + 1), key=worth)
        b = name == i
        e, h, t = ellipse(b)
        pupil = dict(
            at=((e + [x0, y0] - c) / r).tolist(),
            radii=(h / r[0]).tolist(),
            turn=t,
            colour=(np.percentile(q[b], 30, axis=0) * 255).tolist(),
        )
    clear = inner & ~binary_dilation(pale, iterations=4)
    if pupil:
        clear &= ~binary_dilation(b, iterations=3)
    # The ground: medians in cells, wide enough that no drawn stroke survives as a copy
    vs, us = np.linspace(-0.92, 0.92, 11), np.linspace(-0.8, 0.8, 7)
    ground = np.zeros((len(vs), len(us), 3))
    w = clear.astype(F)
    for i, vv in enumerate(vs):
        for j, uu in enumerate(us):
            k2 = np.exp(-(((u - uu) / 0.17) ** 2 + ((v - vv) / 0.11) ** 2)) * w + 1e-7 * (on & (rad < 0.93))
            ground[i, j] = (q * k2[..., None]).sum((0, 1)) / k2.sum()
    turn = np.radians(np.arange(0, 360, 22.5))
    ring = [
        q[on & (rad > 0.93) & (np.abs((np.arctan2(v, u) - t + np.pi) % (2 * np.pi) - np.pi) < 0.22)] for t in turn
    ]
    ring = [(np.percentile(g, 35, axis=0) * 255).tolist() if len(g) > 8 else None for g in ring]
    return (
        dict(
            rows=vs.tolist(),
            columns=us.tolist(),
            ground=(ground * 255).tolist(),
            ring=ring,
            pupil=pupil,
            lights=lights,
        ),
        c,
        r,
    )


def own_colours(layer_, a, to, cell=26):
    """The colours of a cut-out as a small map on the table: x, rows, rgb."""
    m = distance_transform_edt(a > 0.8) > 1.5
    ys, xs = np.nonzero(m)
    lo, hi = np.array([xs.min(), ys.min()]) - 4, np.array([xs.max(), ys.max()]) + 5
    c = coarse(layer_[0][lo[1] : hi[1], lo[0] : hi[0]], m[lo[1] : hi[1], lo[0] : hi[0]], 0.3 * cell, cell)
    p = to(np.array([lo, [lo[0], hi[1]], [hi[0], lo[1]]], float))
    return dict(
        at=p[0],
        across=(p[2] - p[0]) / (hi[0] - lo[0]) * cell,
        down=(p[1] - p[0]) / (hi[1] - lo[1]) * cell,
        rgb=c * 255,
    )


def brow_seen(head, k, i):
    """The colour of the brow in the finished drawing. The cut-out was drawn anew and may differ."""
    a = k.brow[1].copy()
    half = a.shape[1] // 2
    a[:, half:] *= i == 1
    a[:, :half] *= i == 0
    m = distance_transform_edt(a > 0.8)
    ys, xs = np.nonzero(m > 0.45 * m.max())
    at = k.onto(np.column_stack([xs, ys])) + k.shift[i]
    c = np.stack([look(head.rgb[..., j], at[:, 0], at[:, 1]) for j in range(3)], -1)
    v = lab(c)[:, 0]
    return np.median(c[v <= np.percentile(v, 15)], 0) * 255


def lid_shade(head, k, pose, eyes):
    """How the finished drawing darkens the eye under the lashes: a factor for every depth below the lash line."""
    out, d = [], np.arange(0.75, 24, 1.5)
    got = [[] for _ in d]
    for i, (side, e) in enumerate(zip((-1, 1), eyes, strict=True)):
        h, w = k.white[1].shape
        half = w // 2
        m = (k.white[1] > 0.9) & (k.lash[1] < 0.02)
        m[:, half:] &= side > 0
        m[:, :half] &= side < 0
        ys, xs = np.nonzero(m)
        pick = np.random.default_rng(5).permutation(len(xs))[:60000]
        ys, xs = ys[pick], xs[pick]
        a = k.iris[1][ys, xs][:, None]
        c = k.white[0][ys, xs] * (1 - a) + k.iris[0][ys, xs] * a
        at = k.onto(np.column_stack([xs, ys])) + k.shift[i]
        seen = np.stack([look(head.rgb[..., j], at[:, 0], at[:, 1]) for j in range(3)], -1)
        q = pose(at)
        top = np.array(e["opening"])
        line = lash_line(top)
        below = q[:, 1] - np.interp(side * q[:, 0], line[:, 0], line[:, 1])
        r = (seen + 0.04) / (c + 0.04)
        for j, v in enumerate(d):
            g = r[(np.abs(below - v) < 0.9) & (a[:, 0] > 0.9)]
            if len(g) > 60:
                got[j].append(np.median(g, 0))
    for v, g in zip(d, got, strict=True):
        if g:
            out.append([float(v), *np.clip(np.mean(g, 0), 0.2, 1.15).tolist()])
    return out


def lower_line(head, pose, e, side):
    """The thin line along the lower lid as the finished drawing has it: points, how strong, and its colour."""
    p = lash_line(np.array(e["opening"]), lower=True)
    p = p[(p[:, 0] > p[0, 0] + 1.0)]
    q = even(p, 1.0)
    t = np.gradient(q, axis=0)
    n = np.column_stack([-t[:, 1], t[:, 0]]) / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    n *= np.sign(n[:, 1:2] + 1e-9)  # downwards
    s = np.arange(-2.5, 3.6, 0.25)
    g = q[:, None] + s[None, :, None] * n[:, None]
    at = pose.back(np.column_stack([side * g[..., 0].ravel(), g[..., 1].ravel()]))
    c = np.stack([look(head.rgb[..., j], at[:, 0], at[:, 1]) for j in range(3)], -1).reshape(*g.shape[:2], 3)
    v = lab(c)[..., 0]
    i = np.argmin(v, axis=1)
    i = np.rint(gaussian_filter1d(i.astype(float), 3)).astype(int)
    r = np.arange(len(q))
    drop = np.clip(lab(head.skin)[0] - v[r, i], 0, 80)
    return dict(
        points=q + n * s[i][:, None],
        drop=gaussian_filter1d(drop, 2.0),
        colours=gaussian_filter1d(c[r, i], 2.0, axis=0) * 255,
    )


def eye(k, pose, side):
    """One eye on the table: away from the middle and row, from the kit's own cut-outs."""
    i = 0 if side < 0 else 1
    half = k.white[1].shape[1] // 2

    def cut(layer_):
        a = layer_[1].copy()
        a[:, half:] *= side > 0
        a[:, :half] *= side < 0
        return a

    def to(p):
        q = pose(k.onto(p) + k.shift[i])
        return np.column_stack([side * q[:, 0], q[:, 1]])

    ed = k.white[1].shape[1] - 1
    lash = cut(k.lash)
    whole = not (lash[:, 0].max() > 0.5 or lash[:, ed].max() > 0.5)  # cut off by the edge of its picture?
    white = cut(k.white)
    out = dict(side=side, whole=bool(whole))
    out["opening"] = max(rings(white, to), key=len)
    out["lash"], out["brow"] = rings(lash, to, 24), rings(cut(k.brow), to, 24)
    out["lash_map"], out["brow_map"] = (own_colours(q, cut(q), to) for q in (k.lash, k.brow))
    painted, c, r = iris(k.iris[0], cut(k.iris))
    out["iris"] = dict(
        painted,
        centre=to(c[None])[0],
        radii=np.abs(to((c + [r[0], 0])[None])[0] - to(c[None])[0])[0] * np.array([1, r[1] / r[0]]),
    )
    # The colour of the white by depth under the lash line
    m = white > 0.5
    top = np.argmax(m, 0)
    ys, xs = np.nonzero(m & (cut(k.iris) < 0.02))
    under = (ys - top[xs]) * k.k * pose.scale
    out["white"] = [
        [float(d), *(np.median(k.white[0][ys, xs][np.abs(under - d) < 1.6], 0) * 255).tolist()]
        for d in np.arange(0.5, 40, 3.0)
        if (np.abs(under - d) < 1.6).sum() > 40
    ]
    rgb = k.lash[0][(lash > 0.8)]
    order = np.argsort(rgb.sum(1))
    out["lash_colours"] = [
        (np.median(rgb[order[int(a * len(order)) : int(b * len(order))]], 0) * 255).tolist()
        for a, b in ((0, 0.4), (0.4, 0.75), (0.75, 0.97))
    ]
    rgb = k.brow[0][cut(k.brow) > 0.8]
    out["brow_colour"] = (np.median(rgb, 0) * 255).tolist()
    return out


def coarse(rgb, m, soft, step, wide=None):
    """Colours under a mask, spread smoothly over the places outside it: a small map, every step-th sample."""
    m = m.astype(float)
    w = gaussian_filter(m, soft) + 1e-6
    s = np.stack([gaussian_filter(rgb[..., i] * m, soft) / w for i in range(3)], -1)
    far = wide or 4.5 * soft
    wd = gaussian_filter(m, far) + 1e-9
    fall = np.stack([gaussian_filter(rgb[..., i] * m, far) / wd for i in range(3)], -1)
    very = gaussian_filter(m, 4 * far) + 1e-12
    last = np.stack([gaussian_filter(rgb[..., i] * m, 4 * far) / very for i in range(3)], -1)
    u = np.clip(wd / 0.02, 0, 1)[..., None]
    fall = fall * u + last * (1 - u)
    u = np.clip(w / 0.08, 0, 1)[..., None]
    return (s * u + fall * (1 - u))[::step, ::step]


def sample(rgb, a, back, xs, ys, blur=1.2):
    """A picture read at the nodes of the table. back(points) turns table points into its pixels."""
    x, y = np.meshgrid(xs, ys)
    at = back(np.column_stack([x.ravel(), y.ravel()]))
    c = np.stack(
        [look(gaussian_filter(rgb[..., i], blur), at[:, 0], at[:, 1]).reshape(x.shape) for i in range(3)], -1
    )
    return x, y, c, look(a, at[:, 0], at[:, 1]).reshape(x.shape)


def bare(c, a, skin, rim, far=26):
    """Where a drawing shows skin and nothing drawn on it."""
    v = lab(c)
    m = (
        (a > 0.5)
        & (distance_transform_edt(a > 0.5) > rim)
        & (np.linalg.norm((v - lab(skin)) * [1.0, 0.7, 0.7], axis=-1) < far)
    )
    slow = np.stack(
        [gaussian_filter(v[..., i] * m, 9) / (gaussian_filter(m.astype(F), 9) + 1e-3) for i in range(3)], -1
    )
    m &= np.linalg.norm(v - slow, axis=-1) < 5
    return distance_transform_edt(m) > 1.5


def skins(front, side, sk, ear_at):
    """Three small maps of the colours of the skin: the face, the neck below the jaw line, and the side view."""
    xs, ys = np.arange(-176, 177, 1.0), np.arange(UP - 4, DOWN + 110, 1.0)
    x, y, c, a = sample(front.rgb, front.a, front.pose.back, xs, ys)
    jaw = front.pose(front.under)
    jaw = jaw[np.argsort(jaw[:, 0])]
    line = np.interp(xs, jaw[:, 0], jaw[:, 1], left=jaw[0, 1], right=jaw[-1, 1])[None]
    m = bare(c, a, front.skin, 5)
    out = dict(face=dict(x=xs[::8], rows=ys[::8], rgb=coarse(c, m & (y < line - 3), 5.0, 8) * 255))
    n = (a > 0.5) & (distance_transform_edt(a > 0.5) > 4) & (y > line + 4) & (np.abs(x) < 80)
    out["neck"] = dict(x=xs[::8], rows=ys[::8], rgb=coarse(c, n, 4.0, 8) * 255)
    xs = np.arange(-190, 190, 1.0)
    x, y, c, a = sample(side.rgb, side.a, sk.from_table, xs, ys)
    m = bare(c, a, side.skin, 6, far=34)
    e = side.eye[1]
    p = sk.to_table(np.array([[e[0], e[1]], [e[2], e[3]]], float))
    m &= ~((x < p[1, 0] + 6) & (y > p[0, 1] - 34) & (y < p[1, 1] + 6))
    if ear_at is not None:
        lo, hi = ear_at.min(0) - 7, ear_at.max(0) + 7
        m &= ~((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]))
    out["side"] = dict(x=xs[::8], rows=ys[::8], rgb=coarse(c, m, 6.0, 8) * 255)
    out["skin"] = front.skin * 255
    return out


def outline(front):
    """How thick the line around the head is drawn, in units of the table, and its colour."""
    p = front.loop
    row = front.pose(p)[:, 1]
    d = distance_transform_edt(front.a > 0.5)
    v = lab(front.rgb)[..., 0]
    keep = (row > 60) & (row < 420)
    t = np.gradient(p, axis=0)
    n = np.column_stack([-t[:, 1], t[:, 0]]) / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    if look(d, *(p + 6 * n).T).mean() < look(d, *(p - 6 * n).T).mean():
        n = -n
    s = np.arange(0.5, 14, 0.5)
    q = p[keep][:, None] + s[None, :, None] * n[keep][:, None]
    light = look(v, q[..., 0].ravel(), q[..., 1].ravel()).reshape(q.shape[:2])
    skin = lab(front.skin)[0]
    dark = light < skin - 14
    wide = np.median(dark.sum(1)) * 0.5 * front.pose.scale
    i = np.argmin(light, axis=1)
    at = q[np.arange(len(q)), i]
    c = np.stack([look(front.rgb[..., j], at[:, 0], at[:, 1]) for j in range(3)], -1)
    return dict(width=float(wide), colour=np.median(c[dark.any(1)], 0) * 255)


def strokes(rgb, m, soft, level, least):
    """Dark marks under a mask as outlines with their colours, holes included. In samples of the array given."""
    v = lab(rgb)[..., 0]
    w = gaussian_filter(m.astype(F), soft) + 1e-3
    d = (gaussian_filter(v * m, soft) / w - v) * m
    out = []
    for q in contours(gaussian_filter((d > level).astype(F), 0.7)):
        area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        if abs(area) > least:
            out.append(even(q, 1.5, closed=True))
    b = d > level
    return out, (np.median(rgb[b], 0) * 255 if b.any() else None)


def ear_inside(side, sk, et):
    """What is drawn inside the ear: a small map of colours and the dark strokes, in table units."""
    k = 3.0
    lo, hi = et.min(0) - 3, et.max(0) + 3
    x, y, c, a = sample(
        side.rgb, side.a, sk.from_table, np.arange(lo[0], hi[0], 1 / k), np.arange(lo[1], hi[1], 1 / k), 0.8
    )
    m = np.zeros(x.shape, bool)
    f = field([et], (*lo, *hi), 1 / k)
    m[: f.shape[0], : f.shape[1]] = f[: m.shape[0], : m.shape[1]] > 0.5
    loops, ink = strokes(c, distance_transform_edt(m) > 1.6 * k, 5 * k, 9, 10)
    v = lab(c)[..., 0]
    base = gaussian_filter(v * m, 5 * k) / (gaussian_filter(m.astype(F), 5 * k) + 1e-3)
    clean = m & (v > base - 7) & (distance_transform_edt(m) > 1.2 * k)
    step = 9
    return dict(
        x=x[0, ::step],
        rows=y[::step, 0],
        rgb=coarse(c, clean, 1.3 * k, step) * 255,
        lines=[lo + q / k for q in loops],
        ink=ink,
    )


def centred(v, off):
    """One eye measured from the middle between both eyes and not from the middle of the head."""
    d = v["side"] * off

    def left(p):
        return np.asarray(p, float) - [d, 0]

    new = {"opening": left(v["opening"])} | {key: [left(q) for q in v[key]] for key in ("lash", "brow")}
    for key, at in (("iris", "centre"), ("low", "points"), ("lash_map", "at"), ("brow_map", "at")):
        new[key] = v[key] | {at: left(v[key][at])}
    return v | new


def middle(front, eyes_row, mouth_row, half, step=0.25, off=0.0):
    """Nose, mouth and the shadow below the lip: lines at steps of lightness over a coarse map of colours.

    half(row) is half the width of the face. The place read stays clear of the eyes and of the line of the jaw. off is
    where the middle of the features lies.
    """
    x, y = np.arange(-56, 56, step), np.arange(eyes_row + 6, DOWN - 6, step)
    xx, yy = np.meshgrid(x, y)
    at = front.pose.back(np.column_stack([xx.ravel() + off, yy.ravel()]))
    c = np.stack([look(front.rgb[..., i], at[:, 0], at[:, 1]).reshape(xx.shape) for i in range(3)], -1) * 255
    t = np.clip((yy - eyes_row - 42) / max(mouth_row - 22 - eyes_row - 42, 1), 0, 1)
    wide = np.minimum(22 + 32 * t * t * (3 - 2 * t), 0.93 * half(yy) - 7)
    a = (np.abs(xx) < wide) & (yy < DOWN - 13)
    return paint(c, gaussian_filter(a.astype(F), 1.0), float(x[0]), float(y[0]), step, 4.0, wide=12.0)


def read(kit):
    """The table of a face from the layers front.head, left.head and those of the eyes."""
    f = FrontHead(kit.need("front", "head"))
    k = EyeKit(*(kit.need("eyes", j) for j in EYES), f)
    f.upright(k.eyes)
    s = SideHead(kit.need("left", "head"))
    top, chin = s.loop[0, 1], s.loop[s.chin, 1]
    at = [top + (np.mean([f.pose(f.loop[j])[1] for j in pr]) - UP) / (DOWN - UP) * (chin - top) for pr in f.ear]
    e = ear(s, at if len(at) == 2 else None)
    row, wide = mouth(f)
    behind = mouth_corner(s)
    lips = None if behind is None else (wide, behind)
    eyes = [eye(k, f.pose, side) for side in (-1, 1)]
    best = next((v for v in reversed(eyes) if v["whole"]), eyes[1])
    sk = Skull(f, s, mouth=row)
    et = None if e is None else sk.to_table(e)
    for i, v in enumerate(eyes):
        v["shade"] = lid_shade(f, k, f.pose, eyes)
        v["low"] = lower_line(f, f.pose, v, (-1, 1)[i])
        v["brow_seen"] = brow_seen(f, k, i)
    # A drawing may set the features a little to one side of the outline. A head is built with them in its middle
    off = float(
        np.mean([v["side"] * q for v in eyes for q in (np.min(v["opening"], 0)[0], np.max(v["opening"], 0)[0])])
    )
    which = eyes.index(best)
    eyes = [centred(v, off) for v in eyes]
    best = eyes[which]
    # Both corners of the eye, as deep as the side view has them
    o, eye_row = np.array(best["opening"]), float(best["iris"]["centre"][1])
    at = profile_eye(s, best["iris"])
    deep = None if at is None else [(v - sk.zero) * sk.k for v in at[:2]]
    if deep is None or not 14 < deep[1] - deep[0] < 80:  # nothing but the end of the lashes to go by
        corner, inner = (o[:, 0].max(), (s.eye[1][2] - sk.zero) * sk.k - 14.0, eye_row), None
    else:
        corner, inner = (o[:, 0].max(), deep[1], eye_row), (o[:, 0].min(), deep[0], eye_row)
    brow = np.vstack(best["brow"])[:, 1].min() if best["brow"] else o[:, 1].min() - 38
    sk = Skull(
        f,
        s,
        mouth=row,
        ear=None if et is None else (et[:, 0].min(), et[:, 0].max(), et[:, 1].min(), et[:, 1].max()),
        corner=corner,
        inner=inner,
        rows=(brow, o[:, 1].min() - 2, o[:, 1].max() + 2),
        lips=lips,
    )
    rim = outline(f)
    seen = turned.read(kit, f, sk, best, off, row, lips, rim["width"])
    neck = []
    p, r = f.pose(f.loop), sk.to_table(s.loop)
    for y in np.arange(sk.throat[1] + 14, DOWN + 120, 6.0):
        a, b = p[np.abs(p[:, 1] - y) < 2.5, 0], r[np.abs(r[:, 1] - y) < 2.5, 0]
        b = b[b > sk.throat[0] - 3] if y < DOWN + 8 else b
        if len(a) > 1 and len(b) > 1:
            neck.append([y, 0.5 * np.ptp(a), b.min(), b.max()])
    return plain(
        dict(
            front=dict(origin=f.pose.origin, scale=f.pose.scale, roll=f.pose.roll),
            side=dict(zero=sk.zero, k=sk.k, top=s.loop[0, 1], chin=s.loop[s.chin, 1], marks=sk.marks),
            skull=dict(rows=sk.rows, at=sk.at, set=sk.set, corners=sk.corners),
            off=off,
            ear=et,
            neck=neck,
            eyes=eyes,
            use=which,
            corner=corner,
            mouth=row,
            lips=lips,
            middle=middle(
                f, best["iris"]["centre"][1], row, lambda y: np.interp(y, sk.rows, np.array(sk.at)[:, 0]), off=off
            ),
            skins=skins(f, s, sk, et),
            outline=rim,
            nape=sk.nape,
            ear_inside=None if et is None else ear_inside(s, sk, et),
            ear_tip=[float(np.abs(p[(p[:, 1] > 200) & (p[:, 1] < 380), 0]).max())],
            **(dict(turned=seen) if seen else {}),
        )
    )
