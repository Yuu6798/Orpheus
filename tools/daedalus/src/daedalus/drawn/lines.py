"""Small tools for drawn lines: soft lookups, level lines, evenly spaced points, corners, colours by lightness."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

F = np.float32


def blur(a, s):
    """A Gaussian blur that works on a smaller picture when it is wide."""
    if s < 6:
        return gaussian_filter(a, s)
    k = min(8, int(s // 3))
    h, w = a.shape
    H, W = -(-h // k) * k, -(-w // k) * k
    b = np.pad(a, ((0, H - h), (0, W - w)), mode="edge").reshape(H // k, k, W // k, k).mean((1, 3))
    b = gaussian_filter(b, s / k)
    y, x = (
        np.clip((np.arange(h) + 0.5) / k - 0.5, 0, b.shape[0] - 1),
        np.clip((np.arange(w) + 0.5) / k - 0.5, 0, b.shape[1] - 1),
    )
    i, j = np.minimum(y.astype(int), max(b.shape[0] - 2, 0)), np.minimum(x.astype(int), max(b.shape[1] - 2, 0))
    u, v = (y - i)[:, None].astype(F), (x - j)[None].astype(F)
    i1, j1 = np.minimum(i + 1, b.shape[0] - 1), np.minimum(j + 1, b.shape[1] - 1)
    return (
        (b[i][:, j] * (1 - v) + b[i][:, j1] * v) * (1 - u) + (b[i1][:, j] * (1 - v) + b[i1][:, j1] * v) * u
    ).astype(F)


def look(f, x, y, order=1):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return map_coordinates(f, [y.ravel(), x.ravel()], order=order, mode="nearest").reshape(x.shape)


def contours(field_, level=0.5):
    """The level lines as closed loops of points, the inside always on the same hand, the longest first."""
    f = np.pad(np.asarray(field_, float), 1, constant_values=0.0)
    b = f >= level
    code = b[:-1, :-1] * 1 + b[:-1, 1:] * 2 + b[1:, 1:] * 4 + b[1:, :-1] * 8
    ys, xs = np.nonzero((code > 0) & (code < 15))
    turn = {
        1: [(0, 3)],
        2: [(1, 0)],
        3: [(1, 3)],
        4: [(2, 1)],
        5: [(0, 3), (2, 1)],
        6: [(2, 0)],
        7: [(2, 3)],
        8: [(3, 2)],
        9: [(0, 2)],
        10: [(1, 0), (3, 2)],
        11: [(1, 2)],
        12: [(3, 1)],
        13: [(0, 1)],
        14: [(3, 0)],
    }

    def key(y, x, e):
        return ((y, x, 0), (y, x + 1, 1), (y + 1, x, 0), (y, x, 1))[e]

    nxt = {}
    for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
        for a, c in turn[int(code[y, x])]:
            nxt[key(y, x, a)] = key(y, x, c)

    def at(k):
        y, x, v = k
        p, q = f[y, x], f[y + 1, x] if v else f[y, x + 1]
        t = (level - p) / (q - p)
        return (x, y + t) if v else (x + t, y)

    loops = []
    while nxt:
        s, k = next(iter(nxt.items()))
        ring = [s]
        del nxt[s]
        while k in nxt:
            ring.append(k)
            k = nxt.pop(k)
        loops.append(np.array([at(q) for q in ring]) - 1)
    return sorted(loops, key=lambda r: -len(r))


def even(p, step, closed=False):
    q = np.vstack([p, p[:1]]) if closed else np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-9]
    q, d = q[keep], d[keep]
    n = max(4, int(round(d[-1] / step)) + (0 if closed else 1))
    s = np.linspace(0, d[-1], n, endpoint=not closed)
    return np.column_stack([np.interp(s, d, q[:, i]) for i in range(q.shape[1])])


def heading(v):
    return np.arctan2(v[..., 1], v[..., 0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def smooth(p, s):
    """Smooth an open line and keep both of its ends."""
    if len(p) < 4:
        return p
    k = min(int(4 * s) + 1, len(p) - 1)
    q = np.vstack([2 * p[:1] - p[1 : k + 1][::-1], p, 2 * p[-1:] - p[-k - 1 : -1][::-1]])
    return gaussian_filter1d(q, s, axis=0)[k:-k]


def bends(p, spans=(6, 10, 16, 24)):
    """The sharpest corner at every point of an evenly spaced loop, over several spans: (angle, +1 out / -1 in)."""
    n = len(p)
    best, sign = np.full(n, 180.0), np.zeros(n)
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    for m in spans:
        if 2 * m >= n:
            break
        a, b = np.roll(p, m, 0) - p, np.roll(p, -m, 0) - p
        c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        ang, s = np.degrees(np.arccos(np.clip(c, -1, 1))), np.sign(a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1])
        u = ang < best
        best[u], sign[u] = ang[u], s[u]
    return best, sign, area


def off(q, a, b):
    """How far points lie from the piece of line between a and b."""
    e = b - a
    s = np.clip((q - a) @ e / (e @ e + 1e-9), 0, 1)
    return np.linalg.norm(q - a - s[:, None] * e, axis=1)


def peaks(value, ok, near):
    """Indices on a loop where value is the smallest within `near`, among the points that are ok."""
    n, out = len(value), []
    for i in np.flatnonzero(ok):
        w = (i + np.arange(-near, near + 1)) % n
        v = np.where(ok[w], value[w], np.inf)
        if np.argmin(v + np.abs(np.arange(-near, near + 1)) * 1e-6) == near:
            out.append(int(i))
    return out


def lab(rgb):
    """sRGB 0..1 to CIE Lab."""
    c = np.asarray(rgb, float)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    v = c @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(v > 0.008856, np.cbrt(np.maximum(v, 0)), 7.787 * v + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def pixels(picture):
    a = np.asarray(picture.convert("RGBA")).astype(F) / 255
    return a[..., :3], a[..., 3]


def shrink(a, k):
    """Average k by k pixels."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3))


def disc(r):
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r + 0.5


def thin(p, tol):
    """The points of a closed line that matter (Douglas and Peucker)."""
    p = np.asarray(p, float)
    if len(p) < 8:
        return p
    keep = np.zeros(len(p), bool)
    half = int(np.argmax(((p - p[0]) ** 2).sum(1)))
    keep[[0, half]] = True
    todo = [(0, half), (half, len(p))]
    q = np.vstack([p, p[:1]])
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = q[b] - q[a]
        far = np.hypot(*d)
        m = q[a + 1 : b] - q[a]
        e = np.abs(d[0] * m[:, 1] - d[1] * m[:, 0]) / far if far > 1e-9 else np.hypot(*m.T)
        i = int(np.argmax(e))
        if e[i] > tol:
            keep[a + 1 + i] = True
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return p[keep]


def area(p):
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def plain(v):
    if isinstance(v, dict):
        return {k: plain(q) for k, q in v.items()}
    if isinstance(v, np.ndarray):
        return np.round(v, 3).tolist()
    if isinstance(v, (list, tuple)):
        return [plain(q) for q in v]
    return v.item() if isinstance(v, np.generic) else v
