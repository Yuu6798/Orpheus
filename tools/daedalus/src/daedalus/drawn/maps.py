"""A drawn surface kept as a map with contour lines.

A coarse ground of colours, and the outlines of what is lighter or darker than the ground by certain steps, each with a
coarse map of its own colours. No pixel of the drawing is kept: the picture is painted anew from the lines.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as N
from scipy.interpolate import RegularGridInterpolator

from .lines import area, contours, thin

A = np.array


STEPS = (-60.0, -28.0, -10.0, 10.0, 28.0, 60.0)


def on_table(picture, view, box, step=0.5):
    """A layer on the grid of the table: colours and alpha. box: (left, top, right, bottom)."""
    im = np.asarray(picture.convert("RGBA")).astype(np.float32)
    x, y = np.arange(box[0], box[2], step), np.arange(box[1], box[3], step)
    p = view.picture(np.stack(np.meshgrid(x, y), -1).reshape(-1, 2))
    a = im[..., 3:] / 255
    pre = np.concatenate([im[..., :3] * a, a], -1)
    q = np.stack([N.map_coordinates(pre[..., i], [p[:, 1], p[:, 0]], order=1) for i in range(4)], -1).reshape(
        len(y), len(x), 4
    )
    return q[..., :3] / np.maximum(q[..., 3:], 1e-3), q[..., 3]


def lines(field, level, x0, y0, step, least=1.5, tol=0.14):
    """Closed lines around everything above a level, in units of the table. Holes run the other way."""
    f = np.pad(field, 2, constant_values=min(field.min(), level - 1))
    out = []
    for p in contours(f, level):
        q = np.column_stack([x0 + (A(p)[:, 0] - 2) * step, y0 + (A(p)[:, 1] - 2) * step])
        if len(q) >= 4 and abs(area(q)) >= least:
            out.append(np.round(thin(q, tol), 2).tolist())
    return out


def coarse(c, w, k):
    """Colours averaged over cells k pixels wide where w counts; cells without any take what is near."""
    h = [
        A(
            [
                f[i * k : (i + 1) * k, j * k : (j + 1) * k].sum((0, 1))
                for i in range(-(-f.shape[0] // k))
                for j in range(-(-f.shape[1] // k))
            ]
        ).reshape(-(-f.shape[0] // k), -(-f.shape[1] // k), -1)
        for f in (c * w[..., None], w[..., None])
    ]
    out, got = np.zeros_like(h[0]), np.zeros(h[1].shape)
    for s in (0.6, 1.2, 2.5, 5.0, 12.0, 60.0):
        a, b = (np.stack([N.gaussian_filter(f[..., i], s) for i in range(f.shape[-1])], -1) for f in h)
        t = np.clip(b / (0.15 * k * k * 0.3), 0, 1) * (1 - got)
        out += t * a / np.maximum(b, 1e-6)
        got += t
    return out / np.maximum(got, 1e-6)


def paint(c, a, x0, y0, step=0.5, cell=3.0, wide=None):
    """The reading of a drawn surface. c, a: colours and alpha on the grid that starts at x0, y0."""
    inside = a > 0.5
    core = N.binary_erosion(inside, iterations=1) if inside.sum() > 60 else inside

    def f(v, s):
        return N.gaussian_filter(v * core, s) / np.maximum(N.gaussian_filter(core.astype(float), s), 1e-3)

    lum = c @ A([0.299, 0.587, 0.114])
    wide = wide or 0.10 * np.sqrt(inside.sum()) * step
    ground = f(lum, wide / step)
    # Beyond the edge the picture goes on as it is there, so that no line runs along the outline
    near = N.distance_transform_edt(~core, return_distances=False, return_indices=True)
    lum = lum[tuple(near)]
    rest = N.gaussian_filter(lum - ground[tuple(near)], 0.55)
    k = max(1, round(cell / step))
    band = np.digitize(rest, STEPS)  # 0 darkest ... 3 ground ... 6 lightest
    out = dict(
        box=[x0, y0, x0 + (c.shape[1] - 1) * step, y0 + (c.shape[0] - 1) * step],
        cell=k * step,
        edge=lines(N.gaussian_filter(a, 0.5), 0.5, x0, y0, step, 3.0),
    )

    def plain(g):
        return np.round(g).astype(int).tolist()

    out["ground"] = plain(coarse(c, (core & (band == 3)).astype(float), k))
    # How far the line around the thing reaches inwards
    far, d = N.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1] * step, np.arange(0, 7, step)
    v = c @ A([0.299, 0.587, 0.114])
    u = A([v[(far > a) & (far <= a + step)].mean() if ((far > a) & (far <= a + step)).any() else np.nan for a in d])
    deep = v[far > 6]
    deep = float(np.median(deep)) if deep.size > 40 else float(np.nanmedian(u))
    dark = np.nan_to_num(np.clip(deep - u, 0, None))
    out["rim"] = (
        round(float(d[np.flatnonzero(dark > 0.35 * dark.max())[-1]] + step), 2)
        if dark.max() > 14 and (dark[-4:] < 0.35 * dark.max()).all()
        else 0.8
    )
    room, shapes = core | N.binary_dilation(core, iterations=3), []
    for i in (2, 1, 0, 3, 4, 5):
        j = i if i < 3 else i + 1  # the band beyond this step
        s = -1 if i < 3 else 1
        w = (core & (band == j)).astype(float)
        if w.sum() < 12:
            continue
        g = np.where(room, s * rest, -1e3)
        loops = lines(np.clip(g, abs(STEPS[i]) - 30, None), abs(STEPS[i]), x0, y0, step)
        if loops:
            shapes.append(dict(step=STEPS[i], loops=loops, colours=plain(coarse(c, w, k))))
    return dict(out, shapes=shapes)


def cover(loops, box, scale, over=3):
    """How much of every pixel closed lines cover."""
    w, h = (int(np.ceil((box[2 + i] - box[i]) * scale)) for i in (0, 1))
    im = Image.new("L", (w * over, h * over))
    d = ImageDraw.Draw(im)
    size = [area(A(p)) for p in loops]
    if size:
        s = np.sign(size[int(np.argmax(np.abs(size)))])
        for i in np.argsort(-np.abs(size)):
            q = (A(loops[i]) - box[:2]) * scale * over
            d.polygon([tuple(v) for v in q], fill=255 if np.sign(size[i]) == s else 0)
    return np.asarray(im, np.float32).reshape(h, over, w, over).mean((1, 3)) / 255


def spread(m, cell, box, w, h):
    m = A(m, float)
    x, y = (np.arange(w) + 0.5) / w * (box[2] - box[0]), (np.arange(h) + 0.5) / h * (box[3] - box[1])
    f = RegularGridInterpolator(
        ((np.arange(m.shape[0]) + 0.5) * cell, (np.arange(m.shape[1]) + 0.5) * cell),
        m,
        bounds_error=False,
        fill_value=None,
    )
    g = np.stack(
        np.meshgrid(
            np.clip(y, 0.5 * cell, (m.shape[0] - 0.5) * cell),
            np.clip(x, 0.5 * cell, (m.shape[1] - 0.5) * cell),
            indexing="ij",
        ),
        -1,
    )
    return f(g)


def painted(r, scale=5.0):
    """The picture that a reading describes, drawn anew. scale: pixels per unit of the table."""
    box = r["box"]
    if not r["edge"]:
        return np.zeros((2, 2, 3))
    w, h = (int(np.ceil((box[2 + i] - box[i]) * scale)) for i in (0, 1))
    c = spread(r["ground"], r["cell"], box, w, h)
    for q in r["shapes"]:
        k = cover(q["loops"], box, scale)[..., None]
        c = c + (spread(q["colours"], r["cell"], box, w, h) - c) * k
    return np.clip(c, 0, 255)


def pieces_of(a, step=0.5, near=4.0, least=60.0):
    """Things that hang together, a little apart or not: masks, the largest first."""
    k = max(1, int(round(near / step / 2)))
    lab, n = N.label(N.binary_dilation(a > 0.5, iterations=k))
    size = N.sum(a > 0.5, lab, range(1, n + 1)) * step * step
    return [(lab == i + 1) & (a > 0.02) for i in np.argsort(-size) if size[i] >= least]


def span(m, x0, y0, step=0.5):
    y, x = np.nonzero(m)
    return x0 + x.min() * step, y0 + y.min() * step, x0 + x.max() * step, y0 + y.max() * step


def window(c, a, m, x0, y0, step=0.5, pad=3):
    """Colours and alpha of one thing, cut out of the grid."""
    y, x = np.nonzero(m)
    i0, i1, j0, j1 = max(y.min() - pad, 0), y.max() + pad + 1, max(x.min() - pad, 0), x.max() + pad + 1
    return c[i0:i1, j0:j1], (a * m)[i0:i1, j0:j1], x0 + j0 * step, y0 + i0 * step
