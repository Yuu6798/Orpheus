"""Small solid things: cords, ropes, beads, turned metal, petals, tassels, flat ornaments, and their tiles.

Points are (across, back, row) pixels of the drawing. Every shape is a closed `Piece` that faces outwards. Its
corner UVs address a tile of its own from the upper left corner, and `Trims` packs all tiles into one picture.
Pieces without a tile are metal or stone: look their colour up by direction with a matcap.
"""

from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import KDTree

from .curves import F, noise, resample, smoothstep, unit
from .locks import Shelf
from .pen import blend, ramp
from .pieces import Piece, join, quads, square, volume

GOLDEN = 2.399963


def outward(points, faces, uv=None):
    """Turn the faces of a closed shape to the outside, together with their picture addresses."""
    f = np.asarray(faces)
    if volume(points, f) >= 0:
        return f, uv
    three = f[:, 3:] < 0
    if uv is not None:
        uv = np.where(three[..., None], uv[:, [2, 1, 0, 0]], uv[:, ::-1])
    return np.where(three, f[:, [2, 1, 0, 3]], f[:, ::-1]), uv


def _ring(sides, along, closed=False):
    """Faces and (around, along) addresses of rings stacked at the given heights."""
    rows = len(along) - 1 if closed else len(along)
    f = quads(rows, sides, ring=True, tube=closed)
    i, j = f[:, 0] // sides, f[:, 0] % sides
    a = np.asarray(along, float)
    at = [np.stack([(j + du) / sides, a[i + dv]], axis=-1) for dv, du in ((0, 0), (1, 0), (1, 1), (0, 1))]
    return f, np.stack(at, axis=1)


def _caps(f, uv, sides, rows, along):
    """Close both ends with fans around two points that follow the rings."""
    j, n = np.arange(sides), rows * sides
    k, none = (j + 1) % sides, np.full(sides, -1)
    first = np.stack([np.full(sides, n), j, k, none], axis=1)
    last = np.stack([np.full(sides, n + 1), (rows - 1) * sides + k, (rows - 1) * sides + j, none], axis=1)

    def fan(a):
        return np.stack([np.stack([q / sides, 0 * j + a], -1) for q in (j + 0.5, j, j + 1, j + 1)], axis=1)

    return np.vstack([f, first, last]), np.vstack([uv, fan(along[0]), fan(along[-1])])


# Round things


def tube(path, radius, sides=10, *, closed=False, normal=None, tip=0.0):
    """A pipe along a path with as little twist as possible. radius may change along the way.

    normal points at the first corner, or gives one direction for every point of the path. tip rounds open ends
    by a share of the radius. UVs run around and along.
    """
    c = np.asarray(path, float)
    m = len(c)
    t = unit(np.roll(c, -1, 0) - np.roll(c, 1, 0) if closed else np.gradient(c, axis=0))
    start = np.eye(3)[np.argmin(np.abs(t[0]))] if normal is None else np.asarray(normal, float)
    if start.ndim == 2:
        n = unit(start - (start * t).sum(axis=1, keepdims=True) * t)
    else:
        n = np.empty((m, 3))
        n[0] = unit(start - (start @ t[0]) * t[0])
        for i in range(1, m):  # carry the first direction along, always square to the path
            q = n[i - 1] - (n[i - 1] @ t[i]) * t[i]
            n[i] = q / max(np.linalg.norm(q), 1e-9)
        if closed:  # share out the twist that is left after one round
            e = unit(n[-1] - (n[-1] @ t[0]) * t[0])
            turn = np.arange(m) / m * np.arctan2(np.cross(e, n[0]) @ t[0], e @ n[0])
            n = n * np.cos(turn)[:, None] + np.cross(t, n) * np.sin(turn)[:, None]
    b, a = np.cross(t, n), np.linspace(0, 2 * np.pi, sides, endpoint=False)
    r = np.broadcast_to(np.asarray(radius, float), (m,))
    around = np.cos(a)[None, :, None] * n[:, None] + np.sin(a)[None, :, None] * b[:, None]
    v = (c[:, None] + r[:, None, None] * around).reshape(-1, 3)
    along = np.linspace(0, 1, m + 1 if closed else m)
    f, uv = _ring(sides, along, closed)
    if not closed:
        v = np.vstack([v, c[0] - tip * r[0] * t[0], c[-1] + tip * r[-1] * t[-1]])
        f, uv = _caps(f, uv, sides, m, along)
    return Piece(v, *outward(v, f, uv))


def rope(path, radius, strand, period, *, strands=2, squash=1.0, sides=9, up=(0.0, 0.0, 1.0)):
    """Pipes twisted around a closed path such as a belt, one Piece each. squash flattens it against the body."""
    p, up = np.asarray(path, float), np.asarray(up, float)
    n = np.cross(unit(np.roll(p, -1, 0) - np.roll(p, 1, 0)), up)
    n = unit(n * np.sign(((p - p.mean(axis=0)) * n).sum(axis=1, keepdims=True)))
    step = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    s = np.r_[0, np.cumsum(step)][:-1] / step.sum()
    turns, out = max(1, round(step.sum() / period)), []
    for k in range(strands):
        a = 2 * np.pi * (turns * s + k / strands)
        c = p + radius * squash * np.cos(a)[:, None] * n + radius * np.sin(a)[:, None] * up
        out.append(tube(c, strand, sides, closed=True, normal=n))
    return out


def turned(start, axis, profile, sides=20, *, wall=False):
    """A shape from a lathe: bells, caps, cut stones. profile is a `(distance along the axis, radius)` table.

    Let both ends nearly close. A profile that turns back makes a wall with an inside. Say wall=True for it, so that
    its tile runs along the profile. Counted along the axis, it would leave the tile beyond the end of the profile.
    """
    d = unit(np.asarray(axis, float))
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 0, 1.0])
    a = unit(a - (a @ d) * d)
    c, q, t = np.cross(d, a), np.asarray(profile, float), np.linspace(0, 2 * np.pi, sides, endpoint=False)
    around = np.cos(t)[None, :, None] * a + np.sin(t)[None, :, None] * c
    v = (np.asarray(start, float) + q[:, None, :1] * d + q[:, None, 1:2] * around).reshape(-1, 3)
    s = q[:, 0] - q[0, 0]
    if wall or abs(s[-1]) <= 1e-6 * np.ptp(s):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return Piece(v, *outward(v, *_ring(sides, s / s[-1])))


def ball(centre, frame, radii, around=14, along=9, power=2.0):
    """A bead with three radii along the three rows of frame. power above 2 turns it into a rounded box."""
    c, fr, r = np.asarray(centre, float), np.asarray(frame, float), np.asarray(radii, float)
    th, ph = np.linspace(0, 2 * np.pi, around, endpoint=False), np.linspace(0, np.pi, along + 2)[1:-1]
    k = np.stack(
        [np.sin(ph)[:, None] * np.cos(th), np.cos(ph)[:, None] * np.ones(around), np.sin(ph)[:, None] * np.sin(th)],
        axis=-1,
    )
    k = k / (np.abs(k) ** power).sum(axis=-1, keepdims=True) ** (1 / power)
    v = np.vstack([(c + (k * r) @ fr).reshape(-1, 3), c + r[1] * fr[1], c - r[1] * fr[1]])
    s = np.linspace(0, 1, along)
    return Piece(v, *outward(v, *_caps(*_ring(around, s), around, along, s)))


def drum(centre, frame, radii, around=20, along=13, power=4.0):
    """A short drum with rounded shoulders along frame[0], for the wraps of a knot.

    Here UVs run along the axis first and around it second, so that threads on the tile wind around the drum.
    """
    c, fr = np.asarray(centre, float), np.asarray(frame, float)
    x = np.sin(np.linspace(-np.pi / 2, np.pi / 2, along)) * 0.999
    k = np.maximum(1 - np.abs(x) ** power, 1e-4) ** 0.5
    a = 2 * np.pi * np.arange(around) / around
    v = (
        c
        + (radii[0] * x)[:, None, None] * fr[0]
        + (k[:, None] * np.cos(a) * radii[1])[..., None] * fr[1]
        + (k[:, None] * np.sin(a) * radii[2])[..., None] * fr[2]
    ).reshape(-1, 3)
    f, uv = _ring(around, 0.5 + 0.5 * x)
    return Piece(v, *outward(v, f, uv[..., ::-1]))


def puff(outline, axis, height, *, crease=0.55, back=1.0, rings=(1.0, 0.94, 0.84, 0.66, 0.42, 0.18, 0.0), n=44):
    """A flat outline raised into a leaf or a metal ornament.

    Points come back as (x, y, height towards the viewer) in the outline's own units. The ridge follows axis,
    two points of the drawing. crease=1 folds it sharply, 0 rounds it.
    """
    o, (p0, p1) = resample(np.asarray(outline, float), n, closed=True), np.asarray(axis, float)
    d = p1 - p0
    k = np.clip(((o - p0) @ d) / (d @ d), 0, 1)
    s = p0 + k[:, None] * d
    top = np.sin(np.pi * np.clip(0.10 + 0.80 * k, 0, 1)) ** 0.5  # both ends stay low
    layers = [np.c_[o, np.full(n, -back)]]
    for r in rings:
        z = height * top * (crease * (1 - r) + (1 - crease) * np.sqrt(np.maximum(1 - r * r, 0)))
        layers.append(np.c_[s + (o - s) * r, z])
    v, f = np.array(layers).reshape(-1, 3), quads(len(layers), n, ring=True)
    facing = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return Piece(v, f[:, ::-1] if facing[n:, 2].sum() > 0 else f)


# Flowers


def facing(azimuth, elevation=0.0):
    """Unit vectors out of a flower, to the viewer's right and up. 0 faces the front, +90 the character's left."""
    a, e = np.radians(azimuth), np.radians(elevation)
    n = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), -np.sin(e)])
    up = np.array([0, 0, -1.0]) - (np.array([0, 0, -1.0]) @ n) * n
    return n, np.array([np.cos(a), np.sin(a), 0.0]), up / np.linalg.norm(up)


def petal(
    length, width, outline, *, rise=0.1, droop=0.1, cup=0.15, fold=0.10, thick=1.0, bend=0.0, lean=0.0, foot=0.0, rows=17,
    columns=9,
):  # fmt: skip
    """One petal in its own space: (towards the tip, sideways, height), with its foot at the origin.

    `place` puts it on a flower and turns its faces outwards. The foot is open, so hide it under the heart.

    outline is a `(share of the length, share of the width)` table. rise lifts the petal in an arc, droop lets the
    tip fall, cup raises both edges, fold presses the middle down, bend curves it sideways. lean raises one edge
    so that neighbours lie over each other instead of crossing. Front and back meet in a sharp edge, where an
    outline drawn around the solid shows. UVs run across and along; both sides share the tile.
    """
    s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, rows))
    s = 0.35 * np.linspace(0, 1, rows) + 0.65 * s
    w = 0.5 * width * CubicSpline(*np.array(outline, float).T)(s).clip(0.01)
    u = np.r_[np.sin(np.linspace(-np.pi / 2, np.pi / 2, columns)), 0.66, 0.0, -0.66]
    arc = length * (rise * np.sin(np.minimum(s * 1.15, 1) * np.pi / 2) - droop * s**3)
    a = np.abs(u)[None]
    crease = fold * np.exp(-((a / 0.16) ** 2)) * np.sin(np.pi * np.clip(s, 0, 1) ** 0.7)[:, None]
    side = np.where(np.arange(len(u)) < columns, 0.5, -0.5)[None]
    body = side * thick * (1 - a**2) * np.minimum(1, w / w.max() * 2)[:, None]
    y = w[:, None] * u[None] + bend * length * (s**2)[:, None]
    z = arc[:, None] + w[:, None] * (cup * a**2 - crease) + body + lean * y * smoothstep(0.0, 0.25, s)[:, None]
    x = np.broadcast_to(length * s[:, None], z.shape) - 0.25 * arc[:, None] + foot
    m, f = len(u), quads(rows, len(u), ring=True)
    at = np.stack([np.tile(u, rows) * 0.5 + 0.5, np.repeat(s, m)], axis=1)
    return Piece(np.stack([x, y, z], axis=-1).reshape(-1, 3), f, at[f], tags={"row": np.repeat(np.arange(rows), m)})


def place(piece, centre, azimuth, elevation, turn, forward=0.0):
    """Put a petal on a flower. turn runs clockwise from the top as the viewer of the flower sees it."""
    n, r, u = facing(azimuth, elevation)
    a, p = np.radians(turn), piece.points
    d, q = np.cos(a) * u + np.sin(a) * r, np.cos(a) * r - np.sin(a) * u
    v = np.asarray(centre, float) + n * forward + p[:, :1] * d + p[:, 1:2] * q + p[:, 2:3] * n
    f, uv = outward(v, piece.faces, piece.uv)
    return replace(piece, points=v, faces=f, uv=uv)


def scatter(count, radius, first=0.4):
    """Evenly spread (right, up) offsets in a disc, as seeds sit in a sunflower."""
    j = np.arange(count)
    q = radius * np.sqrt((j + first) / count)
    return np.stack([q * np.cos(GOLDEN * j), q * np.sin(GOLDEN * j)], axis=1)


def untangle(flowers, *, gap=1.2, passes=3, reach=75.0, near=2.6):
    """Move petals that cut through each other. Returns the largest move for every (moved, nearer) pair.

    flowers run from the front one to the back one: (centre, facing(...), [petal, ...]). A petal that crosses
    moves from the row where it starts to cross to its tip, to the side that needs less, usually behind. Petals
    that only pass each other stay as drawn.
    """
    most = {}
    for _ in range(passes):
        for j, (_, _, mine) in enumerate(flowers):
            for i, (c, (n, r, u), front) in enumerate(flowers[:j]):
                for g in front:
                    a, middle = g.points - c, g.points.mean(axis=0)
                    tree, high = KDTree(np.stack([a @ r, a @ u], axis=1), leafsize=16), np.r_[a @ n, np.nan]
                    for q in mine:
                        if np.linalg.norm(q.points.mean(axis=0) - middle) > reach:
                            continue
                        b = q.points - c
                        d, k = tree.query(np.stack([b @ r, b @ u], axis=1), k=10, distance_upper_bound=near)
                        on = np.isfinite(d[:, 0])
                        if on.sum() < 2:
                            continue
                        h, z = high[k], b @ n
                        lo = np.where(np.isfinite(h), h, np.inf).min(axis=1)
                        hi = np.where(np.isfinite(h), h, -np.inf).max(axis=1)
                        if (z - hi)[on].min() > 0.2 or (lo - z)[on].min() > 0.2:
                            continue
                        back = np.where(on, z - lo + gap, 0).clip(0)
                        ahead = np.where(on, hi - z + gap, 0).clip(0)
                        behind = back.max() <= 1.6 * ahead.max() or i == 0
                        row = q.tags["row"]
                        m = np.zeros(row.max() + 1)
                        np.maximum.at(m, row, back if behind else ahead)
                        m = np.maximum.accumulate(m)
                        m = np.maximum(
                            m, gaussian_filter1d(m, 1.6, mode="nearest")
                        )  # start moving a little earlier
                        q.points = q.points + (-1 if behind else 1) * n * m[row][:, None]
                        most[j, i] = max(most.get((j, i), 0.0), float(m.max()))
    return most


# Tassels


def tassel(
    top, down, front, length, narrow, wide, seed, *, strands=22, inner=0.60, flat=0.35, fill=1.6, belly=0.5, stray=0.3,
    uneven=(0.965, 1.015), kinds=5, rows=15,
):  # fmt: skip
    """Two rings of thin strands that spread from narrow to wide. Returns (piece, kind) pairs.

    kind picks one of a few `strand_tile`s. flat presses the lower part against the body, fill above 1 closes the
    gaps. Uneven ends and a slight sway keep it from looking like a brush.
    """
    rg = np.random.default_rng(seed)
    d = unit(np.asarray(down, float))
    c = unit(np.asarray(front, float) - (np.asarray(front, float) @ d) * d)
    a, s, out = np.cross(d, c), np.linspace(0, 1, rows), []
    u, h = np.array([-1, -0.5, 0, 0.5, 1, 0.5, -0.5]), np.array([0, 0.5, 0.75, 0.5, 0, -0.3, -0.3])
    f0, j = quads(rows, 7, ring=True), np.arange(7)
    tip = np.c_[np.full(7, rows * 7), (rows - 1) * 7 + j, (rows - 1) * 7 + (j + 1) % 7, np.full(7, -1)]
    f0, at = np.vstack([f0, tip]), np.vstack([np.stack([np.tile(u, rows), np.repeat(s, 7)], axis=1), [[0, 1]]])
    for layer, (m, share) in enumerate(((strands, 1.0), (strands - 7, inner))):
        for i in range(m):
            turn = 2 * np.pi * (i + rg.uniform(-0.25, 0.25)) / m
            far = length * rg.uniform(*uneven)
            spread = 0.5 * narrow + 0.5 * (wide - narrow) * (0.70 * s + 0.30 * s**2)
            r = share * (spread + belly * np.sin(np.pi * s) + rg.uniform(-stray, stray) * s)
            q = turn + rg.uniform(-0.10, 0.10) * s
            press = 1 - (1 - flat) * smoothstep(0.0, 0.35, s)
            e = np.cos(q)[:, None] * a + (np.sin(q) * press)[:, None] * c
            line = np.asarray(top, float) + (far * s)[:, None] * d + r[:, None] * e
            t = unit(-np.sin(q)[:, None] * a + (np.cos(q) * press)[:, None] * c)
            o = np.cross(t, np.broadcast_to(d, t.shape))
            o = o * np.sign((o * e).sum(axis=1, keepdims=True) + 1e-9)
            hw = np.pi * r / m * fill * np.interp(s, [0, 0.06, 0.92, 0.98, 1], [0.7, 1, 1, 0.7, 0.22])
            p = line[:, None] + (hw[:, None] * u[None])[..., None] * t[:, None]
            p = p + (hw[:, None] * h[None])[..., None] * o[:, None]
            v = np.vstack([p.reshape(-1, 3), line[-1] + 0.15 * d])
            ink = np.clip(0.5 + 0.5 * smoothstep(0, 0.2, at[:, 1]), 0, 1) * (1.0 if layer == 0 else 0.5)
            uv = (at * [0.5, 1] + [0.5, 0])[square(f0)]
            out.append((Piece(v, *outward(v, f0, uv), ink), int(rg.integers(kinds))))
    return out


# Tiles. Coordinates run from 0 at the top or the foot (s) and across (u). Pictures are float RGB from 0 to 255


def _edge(e, w=0.5):
    return np.clip(e / w + 0.5, 0, 1)


def unrolled(shape, centred=False):
    """(s, u) at the pixel centres of a tile. centred puts u on -1..1."""
    h, w = shape
    u = (np.arange(w) + 0.5) / w
    return np.meshgrid((np.arange(h) + 0.5) / h, u * 2 - 1 if centred else u, indexing="ij")


def petal_space(length, width, outline, density=6.0):
    """What a petal's tile knows about itself: s, u on -1..1, half width and distance to the edge in pixels."""
    s, u = unrolled((max(int(length * density), 24), max(int(width * density), 16)), centred=True)
    half = 0.5 * width * CubicSpline(*np.array(outline, float).T)(s).clip(0.02)
    return s, u, half, (1 - np.abs(u)) * half


def petal_tile(length, width, outline, seed, *, stops, fold, vein, rim, density=6.0, shade=0.55):
    """A petal: dark at the foot, veins that fan out, a darker side past the fold, one glint and one bright edge.

    stops are (share of the length, colour), fold is a colour factor, vein and rim are colours.
    """
    rg = np.random.default_rng(seed)
    s, u, half, edge = petal_space(length, width, outline, density)
    im = ramp(s + 0.05 * np.abs(u) + 0.03 * np.sin(5 * u + seed), stops)
    side = 1 if rg.random() < 0.5 else -1
    k = _edge(side * u * half, 0.6) * smoothstep(0.02, 0.2, s) * (1 - smoothstep(0.75, 1.0, s))
    im = im * (1 + k[..., None] * (np.asarray(fold, F) - 1))
    veins = np.zeros_like(s)
    for q in np.linspace(-0.8, 0.8, 7) + rg.uniform(-0.06, 0.06, 7):
        line = _edge(0.16 - np.abs(u - q * (0.35 + 0.65 * s**0.8)) * half, 0.30)
        end = 1 - smoothstep(0.30 + 0.35 * rg.random(), 0.80, s)
        veins = np.maximum(veins, line * end * smoothstep(0.03, 0.12, s))
    im = blend(im, vein, 0.55 * veins)
    im = blend(im, vein, 0.55 * _edge(0.55 - np.abs(u) * half, 0.5) * (1 - smoothstep(0.55, 0.88, s)))
    foot, tip = (np.asarray(stops[i][1], float) for i in (0, -1))
    im = blend(im, foot * 0.72, shade * (1 - smoothstep(0.10, 0.34, s + 0.10 * np.abs(u))))
    im = blend(im, rim, 0.65 * np.exp(-(((u + 0.42 * side) / 0.20) ** 2) - ((s - 0.56) / 0.15) ** 2))
    im = blend(im, tip * 0.86, 0.45 * (1 - smoothstep(0.3, 2.2, edge)))
    lit = _edge(0.32 - np.abs(edge - 0.85), 0.35) * (side * u < 0) * smoothstep(0.15, 0.4, s)
    return np.clip(blend(im, rim, 0.85 * lit), 0, 255)


def strand_tile(seed, stops, shade, line, edge, shape=(280, 26)):
    """One strand of a tassel: a shaded side, a thin thread and dark edges. No two strands are equally bright."""
    rg = np.random.default_rng(seed)
    s, u = unrolled(shape, centred=True)
    im = ramp(s, stops) * rg.uniform(0.96, 1.01)
    k = _edge((u - rg.uniform(0.1, 0.5)) * 6, 1.0) * 0.8
    im = im * (1 + k[..., None] * (np.asarray(shade, F) - 1))
    im = blend(im, line, 0.6 * _edge(0.09 - np.abs(u - rg.uniform(-0.5, 0.1)), 0.10) * smoothstep(0.05, 0.3, s))
    return np.clip(blend(im, edge, 0.7 * _edge(np.abs(u) - 0.84, 0.10)), 0, 255)


def cord_tile(length, radius, colours, line, *, pitch=2.2, density=9.0, longest=420.0):
    """Twisted thread on an unrolled cord. colours are four, from dark to light. Threads lean around the cord."""
    h, w = int(min(length, longest) * density), max(int(2 * np.pi * radius * density), 24)
    s, u = unrolled((h, w))
    s = s * length
    z = (u * max(1, round(2 * np.pi * radius / pitch)) + s / (pitch * 2.6)) % 1.0
    v = 0.5 - 0.5 * np.cos(2 * np.pi * z) + 0.18 * np.sin(2 * np.pi * (s / 23.0 + u))
    im = ramp(v, list(zip((0, 0.45, 0.8, 1.1), colours, strict=True)))
    return np.clip(blend(im, line, 0.85 * _edge(0.055 - np.minimum(z, 1 - z), 0.05)), 0, 255)


def threads_tile(
    shape, seed, stops, line, glint, *, count=26, tone=(0.80, 1.14), sway=0.25, wander=0.10, gap=(0.70, 0.08, 0.09),
    lines_from=None, share=0.34, shine=(0.85, 0.24, 0.5), lit=(0.28, 0.40, 0.58, 0.74),
):  # fmt: skip
    """Threads side by side, as on satin, on a bell of silk or on wound cord.

    Every thread has a tone of its own, a dark line separates them, and a share of them catches the light between
    the rows of lit. stops run from the top to the bottom. sway bends the threads, wander disturbs the bands.
    """
    rg = np.random.default_rng(seed)
    s, u = unrolled(shape)
    im = ramp(s + wander * (noise(u * 40, s * 10, 3.0, 9.0, seed) - 0.5) if wander else s, stops)
    x = u * count + sway * np.sin(np.pi * s) if sway else u * count
    z, i = x % 1, np.floor(x).astype(int) % count
    im = im * rg.uniform(*tone, count)[i][..., None]
    k = gap[0] * _edge(gap[1] - np.minimum(z, 1 - z), gap[2])
    im = blend(im, line, k * smoothstep(*lines_from, s) if lines_from else k)
    on = rg.uniform(0, 1, count)[i] < share
    k = shine[0] * on * _edge(shine[1] - np.abs(z - shine[2]), 0.12)
    return np.clip(
        blend(im, glint, k * smoothstep(lit[0], lit[1], s) * (1 - smoothstep(lit[2], lit[3], s))), 0, 255
    )


def gem_tile(stops, band, glint, edge, turn=0, shape=(90, 96)):
    """A cut stone with six faces around. Neighbouring faces differ in tone, and the tones change below the girdle.

    Put it on `turned(..., sides=6)`. turn shifts the tones so that stones in a row do not repeat.
    """
    s, u = unrolled(shape)
    k = np.floor(u * 6).astype(int)
    tone = np.array([1.12, 0.84, 1.0, 0.76, 1.06, 0.88])[np.roll(np.arange(6), turn)][k]
    im = ramp(s, stops) * tone[..., None]
    below = im * np.array([0.80, 1.14, 0.90, 1.18, 0.82, 1.08])[k][..., None]
    im, x = np.where((s > 0.60)[..., None], below, im), (u * 6) % 1
    im = blend(im, band, 0.75 * np.exp(-(((s - 0.585) / 0.035) ** 2)))
    im = blend(im, glint, 0.9 * _edge(1 - np.hypot((x - 0.40) / 0.26, (s - 0.50) / 0.055), 0.4) * (tone > 0.95))
    return np.clip(blend(im, edge, 0.55 * _edge(0.05 - np.minimum(x, 1 - x), 0.04)), 0, 255)


class Trims:
    """Gathers small pieces by name. Pieces with a tile share one picture."""

    def __init__(self):
        self.tiles, self.items = {}, {}

    def tile(self, key, picture):
        self.tiles[key] = picture
        return key

    def add(self, name, piece, tile=None):
        self.items.setdefault(name, []).append((piece, tile))
        return piece

    def finish(self, width=2048, fill=(128, 128, 128)):
        """The picture, or None without tiles, and one Piece per name."""
        shelf = Shelf(width).pack({k: v.shape[:2] for k, v in self.tiles.items()})

        def addressed(piece, key):
            return piece if key is None else replace(piece, uv=shelf.uv(key, piece.uv[..., 0], piece.uv[..., 1]))

        named = {name: join(addressed(*q) for q in items) for name, items in self.items.items()}
        return (shelf.compose(self.tiles, fill) if self.tiles else None), named


def rimmed_petal_tile(
    length,
    width,
    outline,
    *,
    stops,
    inner_rim=(226, 146, 62),
    outer_rim=(255, 246, 226),
    rim_width=1.15,
    fold_color=(128, 0, 10),
    sheen_color=None,
    darken=1.0,
    size=512,
):
    """High-craft anime floral petal texture with base-to-tip gradient, delicate veins, and crisp two-tone edge rim.

    Works for crimson/platinum-gold camellias, silver-rimmed matte-black lotus petals, or any stylized anime flower.
    """
    s, u = unrolled((size, size), centred=True)
    hw = 0.5 * float(width) * CubicSpline(*np.asarray(outline, float).T)(s).clip(0.02)
    edge_d = np.minimum((1.0 - np.abs(u)) * hw, (1.0 - s) * float(length) * 0.55)
    im = ramp(s, stops)
    for kv in np.linspace(-0.75, 0.75, 7):
        qv = kv * (0.40 + 0.60 * (s**0.8))
        im = blend(
            im, fold_color, 0.32 * np.exp(-((((u - qv) * hw) / 0.42) ** 2)) * (1.0 - smoothstep(0.45, 0.86, s))
        )
    im = blend(
        im,
        fold_color,
        0.55 * np.exp(-((u * hw / 0.60) ** 2)) * smoothstep(0.04, 0.18, s) * (1.0 - smoothstep(0.66, 0.94, s)),
    )
    if sheen_color is not None:
        im = blend(im, sheen_color, 0.46 * np.exp(-(((u - 0.42) / 0.22) ** 2 + ((s - 0.62) / 0.20) ** 2)))
    im = im * F(darken)
    t_rim = float(rim_width) * smoothstep(0.16, 0.48, s) * (1.0 + 0.45 * smoothstep(0.72, 1.0, s))
    if inner_rim is not None:
        im = blend(im, inner_rim, smoothstep(0.0, 0.35, t_rim * 1.55 - edge_d))
    if outer_rim is not None:
        im = blend(im, outer_rim, smoothstep(0.0, 0.35, t_rim - edge_d))
    return np.clip(im, 0, 255)


def plate_tile(
    base=(25, 22, 27),
    dark=(7, 6, 9),
    rim=(226, 220, 230),
    *,
    sheen=(130, 122, 134),
    groove=0.915,
    rim_at=0.974,
    shape=(240, 512),
    seed=0,
):
    """Armour / obsidian plate texture for `plated_cone` (v=0 tucked upper neck -> v=1 flared lower lip).

    Paints a deep shadow undercut at the top neck (also sampled by the underside return bevel), subtle angled
    specular sheen across the plate body, a crisp dark groove above the lip, and a razor-thin rim catchlight
    without thick zebra stripes.
    """
    h, w = shape
    s, u = unrolled((h, w))
    p_deg = u * 360.0
    im = np.broadcast_to(np.asarray(base, F), (h, w, 3)).copy()
    if sheen is not None:
        up = smoothstep(0.15, 0.55, s) * (1.0 - 0.55 * smoothstep(0.80, 0.97, s))
        n = 2.0 * noise(u * 40.0, s * 3.0, 1.0, 1.0, seed + 31) - 1.0
        a1 = np.exp(-((((p_deg - (176.0 + 6.0 * n) + 180.0) % 360.0 - 180.0) / 28.0) ** 2))
        a2 = np.exp(-((((p_deg - 232.0 + 180.0) % 360.0 - 180.0) / 30.0) ** 2))
        a3 = np.exp(-((((p_deg - (278.0 + 5.0 * n) + 180.0) % 360.0 - 180.0) / 24.0) ** 2))
        im = blend(im, sheen, (0.36 * a1 + 0.18 * a2 + 0.30 * a3) * up)
    # Deep shadow undercut at tucked neck (v < 0.20) + underside return bevel (v = 0.01)
    im = blend(im, dark, 0.90 * (1.0 - smoothstep(0.02, 0.20, s)))
    # Crisp dark bevel groove immediately above the flared rim
    im = blend(im, dark, 0.72 * np.exp(-(((s - groove) / 0.028) ** 2)))
    # Razor-thin rim highlight right on the flared lip (subtle, broken by soft noise -> zero zebra stripes)
    e_n = 0.55 + 0.45 * noise(u * 24.0, s * 0.0, 1.0, 1.0, seed + 77)
    rim_k = smoothstep(rim_at - 0.012, rim_at, s) * (1.0 - smoothstep(rim_at + 0.012, min(1.0, rim_at + 0.024), s))
    return np.clip(blend(im, rim, 0.78 * rim_k * e_n), 0, 255)


def plated_cone(
    spine,
    radii,
    plates,
    *,
    drop=0.14,
    lip=0.12,
    notch=0.0,
    cusp=0.0,
    lobes=4,
    tuck=0.72,
    taper_tip=True,
    rivets=0,
    rivet_radius=0.11,
    sides=28,
    rows=9,
):
    """Overlapping downward-flaring segmented armor plates along a 3D curve (horns, greaves, gauntlets, tails).

    spine      (m, 3) points from base to tip in craft sheet pixels
    radii      (m,) or (m, 2) half-widths (rx, ry) along the spine
    plates     count of overlapping plates, or sequence of (s0, s1) normalized [0, 1] intervals from base to tip
    drop       downward scalloped skirt drop at each plate's lower lip (share of local radius)
    lip        inward upper-neck taper share (0 <= lip < 1); flared outer rim stays at exact 1.0 * radii
    notch      optional scalloped vertical indentation depth along the lower rim
    cusp       optional sharp outward radial points at `lobes` directions near the lower lip (0..0.4)
    lobes      number of radial scallop/cusp points around the lower rim
    tuck       inner return-bevel radius ratio at each plate's underside (0 < tuck < 1); UV v maps to 0.01 dark undercut
    taper_tip  taper the final plate cleanly to a closed tip (False keeps open-ended tubular armor + rivets)
    rivets     number of dome studs placed around each plate's lower band (0 omits studs)
    Returns (plate_pieces, rivet_pieces), every Piece closed and facing outwards.
    """
    c = np.asarray(spine, float)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) < 3:
        raise ValueError("plated_cone requires a (m>=3, 3) spine")
    r_in = np.asarray(radii, float)
    if r_in.ndim == 1:
        r_in = np.column_stack([r_in, r_in])
    if len(r_in) != len(c) or np.any(r_in <= 0):
        raise ValueError("radii must match spine length and stay positive")
    if lobes < 1 or not (0.0 < tuck < 1.0) or not (0.0 <= lip < 1.0) or not (0.0 <= cusp <= 0.5) or sides < 6:
        raise ValueError(
            "plated_cone requires lobes >= 1, 0 < tuck < 1, 0 <= lip < 1, 0 <= cusp <= 0.5, sides >= 6"
        )

    ds = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    s_norm = ds / max(float(ds[-1]), 1e-9)
    f_c = CubicSpline(s_norm, c, bc_type="natural")
    f_r = CubicSpline(s_norm, r_in, bc_type="natural")

    if isinstance(plates, int):
        if plates < 1:
            raise ValueError("plates count must be positive")
        edges = np.linspace(0.0, 1.0, plates + 1)
        spans = [(float(edges[i]), float(min(1.0, edges[i + 1] + 0.14 / plates))) for i in range(plates)]
    else:
        spans = [(float(a), float(b)) for a, b in plates]
        if not spans or any(not (0.0 <= a < b <= 1.0) for a, b in spans):
            raise ValueError("plates intervals must be non-empty and satisfy 0 <= s0 < s1 <= 1")

    # Parallel-transport orthonormal frame along the spine
    s_dense = np.linspace(0.0, 1.0, max(64, len(c) * 4))
    tang_d = unit(f_c(s_dense, 1))
    n_d = np.empty_like(tang_d)
    ref = np.array([1.0, 0.0, 0.0]) if abs(tang_d[0, 0]) < 0.85 else np.array([0.0, 0.0, 1.0])
    n_d[0] = unit(ref - (ref @ tang_d[0]) * tang_d[0])
    for i in range(1, len(s_dense)):
        v = n_d[i - 1] - (n_d[i - 1] @ tang_d[i]) * tang_d[i]
        n_d[i] = unit(v)

    def frame_at(sq):
        sq = np.clip(np.asarray(sq, float), 0.0, 1.0)
        t = unit(f_c(sq, 1))
        n = unit(np.stack([np.interp(sq, s_dense, n_d[:, k]) for k in range(3)], axis=-1))
        n = unit(n - (n * t).sum(axis=-1, keepdims=True) * t)
        b = np.cross(t, n)
        return f_c(sq), np.maximum(f_r(sq), 1e-3), t, n, b

    ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    scallop = np.cos(float(lobes) * ang)
    cusp_ring = np.maximum(0.0, scallop) ** 3

    plate_pieces, rivet_pieces = [], []
    for idx, (s0, s1) in enumerate(spans):
        is_tapered_tip = taper_tip and (idx == len(spans) - 1)
        # Sample from upper tuck -> body -> flared lower rim -> recessed underside return
        tv = np.r_[np.linspace(0.0, 1.0, max(rows, 5)), 1.0]
        # v=0 at upper end (s1), v=1 at flared lower lip (s0), last row tucked cleanly inward
        sq = s1 - (s1 - s0) * tv
        ctr, rad, tang, nrm, binrm = frame_at(sq)
        # Keep the outer flared rim at 1.0 * radii (matches sheet silhouettes) and taper the upper neck inward
        flare = 1.0 - lip * (1.0 - smoothstep(0.65, 1.0, tv))
        flare[-1] = float(tuck)  # crisp recessed underside turn-back bevel
        if is_tapered_tip:
            flare[0] = 0.08
        radial_mod = flare[:, None]
        if cusp > 0.0:
            c_env = (tv[:, None] ** 7.0) * cusp_ring[None, :]
            c_env[-1, :] = 0.0
            # Keep plate body at full 1.0 * radii (matches sheet silhouette 1:1) and flare cusps cleanly outward
            radial_mod = radial_mod * (1.0 + cusp * c_env)
        rx = rad[:, 0:1] * radial_mod
        ry = rad[:, 1:2] * radial_mod
        r_mean = 0.5 * (rad[:, 0] + rad[:, 1])
        skirt_shift = -(drop * r_mean[:, None] * (tv[:, None] ** 5.0)) * (
            1.0 - notch * (0.5 - 0.5 * scallop[None, :])
        )
        pts = (
            ctr[:, None, :]
            + (rx * ca[None, :])[..., None] * nrm[:, None, :]
            + (ry * sa[None, :])[..., None] * binrm[:, None, :]
            + skirt_shift[..., None] * tang[:, None, :]
        )
        v = pts.reshape(-1, 3)
        # Map outer face to v in [0.0..0.995] and underside return bevel to v=0.01 (dark undercut, zero zebra stripe!)
        along = np.r_[np.linspace(0.0, 0.995, len(tv) - 1), 0.01]
        f, uv = _ring(sides, along, closed=False)
        v = np.vstack([v, ctr[0], ctr[-1]])
        f, uv = _caps(f, uv, sides, len(tv), along)
        plate_pieces.append(Piece(v, *outward(v, f, uv)))

        if rivets > 0 and not is_tapered_tip:
            s_rv = s0 + 0.18 * (s1 - s0)
            c_r, r_r, t_r, n_r, b_r = frame_at(np.array([s_rv]))
            rv_rad = float(0.5 * (r_r[0, 0] + r_r[0, 1]) * rivet_radius)
            # Seat rivets flush onto the actual plate surface at tv = 0.82 (zero floating gap)
            r_band = 1.0 - lip * (1.0 - float(smoothstep(0.65, 1.0, 0.82)))
            for k in range(rivets):
                th = 2.0 * np.pi * (k + 0.5) / rivets
                out_dir = unit(np.cos(th) * n_r[0] + np.sin(th) * b_r[0])
                p_rv = (
                    c_r[0] + (r_r[0, 0] * r_band * np.cos(th)) * n_r[0] + (r_r[0, 1] * r_band * np.sin(th)) * b_r[0]
                )
                fr_rv = np.vstack([out_dir, t_r[0], np.cross(out_dir, t_r[0])])
                rivet_pieces.append(ball(p_rv, fr_rv, (rv_rad * 0.75, rv_rad, rv_rad), around=10, along=6))

    return plate_pieces, rivet_pieces
