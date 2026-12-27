"""Shapes read as outlines, turned into thin pieces that lie on a surface: lashes, brows, creases, marks."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

from ..craft.pieces import Piece


def field(loops, box, step, over=4):
    """How much of every node of a grid the outlines cover, 0 to 1. Holes run the other way and are cut out."""
    x0, y0, x1, y1 = box
    w, h = int(np.ceil((x1 - x0) / step)) + 1, int(np.ceil((y1 - y0) / step)) + 1
    im = Image.new("L", (w * over, h * over))
    d = ImageDraw.Draw(im)
    size = [0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) for p in loops]
    sign = np.sign(size[int(np.argmax(np.abs(size)))]) if len(loops) else 1
    for i in np.argsort(-np.abs(size)):
        q = ((loops[i] - [x0, y0]) / step + 0.5) * over
        d.polygon([tuple(v) for v in q], fill=255 if np.sign(size[i]) == sign else 0)
    a = np.asarray(im, float).reshape(h, over, w, over).mean((1, 3)) / 255
    return a


def lash_line(opening, lower=False):
    """The upper (or lower) edge of the outline of an eye as (away, row), from the inner to the outer corner."""
    p = np.asarray(opening, float)
    i, j = int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0]))
    a = np.vstack([p, p])[i : (j if j > i else j + len(p)) + 1]
    b = np.vstack([p, p])[j : (i if i > j else i + len(p)) + 1][::-1]
    t = a if (a[:, 1].mean() < b[:, 1].mean()) != lower else b
    return t[np.r_[True, np.diff(np.maximum.accumulate(t[:, 0])) > 1e-6]]


def cover(loops, box, step):
    """The grid that `sheet` cuts its triangles from."""
    return gaussian_filter(field(loops, box, step), 0.6)


def sheet(loops, box, step=0.6, level=0.5):
    """A triangulation of outlined regions: points (n,2), triangles, distance of every point from the edge."""
    a = cover(loops, box, step)
    h, w = a.shape
    inside = a >= level
    far = distance_transform_edt(inside) * step
    ident, pts, dist = {}, [], []

    def node(i, j):
        k = (i, j)
        if k not in ident:
            ident[k] = len(pts)
            pts.append((box[0] + j * step, box[1] + i * step))
            dist.append(far[i, j])
        return ident[k]

    def cut(p, q):
        k = (p, q) if p < q else (q, p)
        if k not in ident:
            (i0, j0), (i1, j1) = k
            t = (level - a[i0, j0]) / (a[i1, j1] - a[i0, j0])
            t = float(np.clip(t, 0.04, 0.96))
            ident[k] = len(pts)
            pts.append((box[0] + (j0 + (j1 - j0) * t) * step, box[1] + (i0 + (i1 - i0) * t) * step))
            dist.append(0.0)
        return ident[k]

    tri = []
    cell = inside[:-1, :-1] | inside[:-1, 1:] | inside[1:, 1:] | inside[1:, :-1]
    for i, j in zip(*(v.tolist() for v in np.nonzero(cell)), strict=True):
        ring = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        poly = []
        for p, q in zip(ring, ring[1:] + ring[:1], strict=True):
            if inside[p]:
                poly.append(node(*p))
            if inside[p] != inside[q]:
                poly.append(cut(p, q))
        tri += [(poly[0], poly[m], poly[m + 1]) for m in range(1, len(poly) - 1)]
    return np.array(pts), np.array(tri), np.array(dist)


def laid(loops, depth, side, *, lift=0.5, bulge=0.5, reach=2.0, step=0.6, box=None, uv=None, extra=None):
    """The outlined region as a piece on the skin. depth(across, row) is the skin; lift is its height above it."""
    lo, hi = np.min([p.min(0) for p in loops], 0) - 2 * step, np.max([p.max(0) for p in loops], 0) + 2 * step
    p, tri, d = sheet(loops, (*lo, *hi), step)
    up = lift + bulge * np.clip(d / reach, 0, 1)
    if extra is not None:
        up = up + extra(p[:, 0], p[:, 1], d)
    x = side * p[:, 0]
    v = np.column_stack([x, depth(x, p[:, 1]) - up, p[:, 1]])
    f = tri if side > 0 else tri[:, ::-1]
    # (across right, rows down) seen from the front needs this turn to face the viewer
    f = f[:, ::-1]
    if box is None:
        c = None
    else:
        c = np.stack([(p[:, 0] - box[0]) / (box[2] - box[0]), 1 - (p[:, 1] - box[1]) / (box[3] - box[1])], -1)[f]
    return Piece(v, f, c, 1.0, dict(away=p[:, 0], row=p[:, 1], edge=d))
