"""The colour of every pixel: the picture on the surface, the light that its points keep, and what depends on where
one looks from. The formulas for painted surfaces and skin are those of the Daedalus viewer."""

import math
from typing import TYPE_CHECKING

from numba import njit

from .light import DARK, FADE, REAR, ROUND, smooth
from .pictures import between, under

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange

PAINTED, SKIN, MATCAP = 0, 1, 2
# Whole numbers of a part
KIND, PICTURE, GLOSS, HOW, CUBIC, GROUP, LIT = range(7)
# Other numbers of a part: tint of its shadow, where the shadow of a painted part begins and ends, 1 if only a cast
# shadow darkens it, colour of its line, strength of the gloss, four strengths for skin, radius of a sphere picture
TINT, BAND, ONLY, INK, SHINE, FLESH, CAP = 0, 3, 5, 6, 9, 10, 14
# Numbers of a moment: main light, share of the surroundings, light from behind, its direction, how the eyes keep
KEY, SHARE, BACK, FROM = 0, 3, 4, 7


@njit(cache=True, inline="always")
def tone(v):
    """What the eye sees of some light, 0..255. The very brightest parts are held back softly, not cut off."""
    if v > 0.8:
        v = 0.8 + 0.2 * (1 - math.exp(-(v - 0.8) / 0.2))
    return (v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055) * 255


@njit(cache=True, inline="always")
def _weights(S, a, b, c, x, y):
    """Shares of three corners at a pixel, and how the last two change per pixel. All on the screen."""
    ax, ay = S[a, 0], S[a, 1]
    k = 1.0 / ((S[b, 0] - ax) * (S[c, 1] - ay) - (S[b, 1] - ay) * (S[c, 0] - ax))
    ux, uy = (S[c, 1] - ay) * k, -(S[c, 0] - ax) * k
    vx, vy = -(S[b, 1] - ay) * k, (S[b, 0] - ax) * k
    dx, dy = x + 0.5 - ax, y + 0.5 - ay
    return dx * ux + dy * uy, dx * vx + dy * vy, ux, uy, vx, vy, k


@njit(cache=True, inline="always")
def _deep(S, a, b, c, v1, v2):
    """The same shares on the surface itself, where far things are not smaller."""
    w0, w1, w2 = (1 - v1 - v2) * S[a, 2], v1 * S[b, 2], v2 * S[c, 2]
    i = 1.0 / (w0 + w1 + w2)
    return w0 * i, w1 * i, w2 * i


@njit(cache=True, inline="always")
def _read(S, uv, a, b, c, w, data, places, picture, cubic):
    """The picture under a pixel. How it goes on to the next pixels is worked out at this one: the plane of a face
    that is seen from the side may end before it gets there."""
    v1, v2, ux, uy, vx, vy, _ = w
    qa, qb, qc = S[a, 2], S[b, 2], S[c, 2]
    w0, w1, w2 = (1 - v1 - v2) * qa, v1 * qb, v2 * qc
    i = 1.0 / (w0 + w1 + w2)
    u, v = (uv[a, 0] * w0 + uv[b, 0] * w1 + uv[c, 0] * w2) * i, (uv[a, 1] * w0 + uv[b, 1] * w1 + uv[c, 1] * w2) * i
    h0, h1, h2 = -(ux + vx) * qa * i, ux * qb * i, vx * qc * i
    k0, k1, k2 = -(uy + vy) * qa * i, uy * qb * i, vy * qc * i
    return under(
        data,
        places,
        picture,
        u,
        v,
        (uv[a, 0] - u) * h0 + (uv[b, 0] - u) * h1 + (uv[c, 0] - u) * h2,
        (uv[a, 1] - v) * h0 + (uv[b, 1] - v) * h1 + (uv[c, 1] - v) * h2,
        (uv[a, 0] - u) * k0 + (uv[b, 0] - u) * k1 + (uv[c, 0] - u) * k2,
        (uv[a, 1] - v) * k0 + (uv[b, 1] - v) * k1 + (uv[c, 1] - v) * k2,
        cubic,
    )


@njit(cache=True)
def _skin(r, g, b, nx, ny, nz, L, cam, dark, least, f, rim):
    """Light goes round a cheek softly, turns red where it ends, and shines at the edge."""
    ndl = nx * L[0] + ny * L[1] + nz * L[2]
    side = 1 - abs(nx * cam[9] + ny * cam[10] + nz * cam[11])
    through = 1 - dark * smooth(-0.04, 0.20, ndl)
    size = 1.0 / math.sqrt(nx * nx + ny * ny + (nz + 0.30) ** 2)
    up = (nx * L[0] + ny * L[1] + (nz + 0.30) * L[2]) * size
    form = 0.5 * (smooth(-0.30, 0.62, up) + smooth(-0.30, 1.04, up))
    lit = form * (1 + (through - 1) * (1 - least))
    d = f[0] * (0.55 * max(0.95 - lit, 0.0) + 0.07 * (1 - smooth(-1.0, 0.3, nz)) + 0.11 * smooth(0.45, 1.0, side))
    red = f[1] * (through * (1 - through) * 0.40 + form * (1 - form) * 0.22)
    pale = smooth(0.50, 0.78, g / max(r, 0.02))
    r *= math.exp(-d * 0.30)
    g *= math.exp(-d) * (1 - red)
    b *= math.exp(-d * 0.97) * (1 - red * 0.95)
    hx, hy, hz = L[0] - cam[9], L[1] - cam[10], L[2] - cam[11]
    size = 1.0 / max(math.sqrt(hx * hx + hy * hy + hz * hz), 1e-9)  # the light may come from right ahead
    h = max((nx * hx + ny * hy + nz * hz) * size, 0.0)
    sheen = f[2] * (h**26 * 0.26 + h**200 * 0.42) * through
    rear = nx * (0.7796 * cam[3] - 0.4145 * cam[4]) + ny * (0.7796 * cam[4] + 0.4145 * cam[3]) + nz * 0.4695
    edge = max(
        smooth(0.70, 0.96, side) * smooth(-0.1, 0.7, rear) * 0.42,
        smooth(0.58, 0.82, side) * smooth(0.12, 0.55, nz) * 0.50 * through,
    )
    k = min(max((sheen + edge * f[3] * rim) * pale, 0.0), 1.0)
    return r + (1 - r) * k, g + (0.985 - g) * k, b + (0.98 - b) * k, lit


@njit(parallel=True, cache=True)
def shade(
    seen, S, N, uv, ao, faces, part, whole, other, data, places, lights, light, cam, now, hand, plain, rows, out
):
    """Paints out where a face is seen. rows: first and last row to look at. hand: -1 for a mirror image, in which
    pictures of a sphere stay upright: what is bright on top is so in the mirror as well.

    plain: 1 leaves the main light white and the surroundings out, as the viewer does.
    """
    W = seen.shape[1]
    for y in prange(rows[0], rows[1]):
        for x in range(W):
            f = seen[y, x]
            if f < 0:
                continue
            q = part[f]
            o = other[q]
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            w = _weights(S, a, b, c, x, y)
            g0, g1, g2 = _deep(S, a, b, c, w[0], w[1])
            nx = N[a, 0] * g0 + N[b, 0] * g1 + N[c, 0] * g2
            ny = N[a, 1] * g0 + N[b, 1] * g1 + N[c, 1] * g2
            nz = N[a, 2] * g0 + N[b, 2] * g1 + N[c, 2] * g2
            size = 1.0 / max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
            if w[6] * hand > 0:  # the back of a face
                size = -size
            nx, ny, nz = nx * size, ny * size, nz * size
            kind = whole[q, KIND]
            cu = (nx * cam[3] + ny * cam[4] + nz * cam[5]) * o[CAP] + 0.5
            cv = 0.5 - hand * (nx * cam[6] + ny * cam[7] + nz * cam[8]) * o[CAP]
            if kind == MATCAP:
                r, g, bl = between(data, places, whole[q, PICTURE], 0.0, cu, cv)
            else:
                r, g, bl = _read(S, uv, a, b, c, w, data, places, whole[q, PICTURE], whole[q, CUBIC])
            dark = light[a, DARK] * g0 + light[b, DARK] * g1 + light[c, DARK] * g2
            fade = light[a, FADE] * g0 + light[b, FADE] * g1 + light[c, FADE] * g2
            lit = 1.0
            if whole[q, LIT]:
                L = lights[whole[q, GROUP]]
                if kind == PAINTED:
                    lit = 1 - (dark - fade)
                    if not o[ONLY]:
                        lit = smooth(o[BAND], o[BAND + 1], lit * max(nx * L[0] + ny * L[1] + nz * L[2], 0.0))
                    r *= o[TINT] + (1 - o[TINT]) * lit
                    g *= o[TINT + 1] + (1 - o[TINT + 1]) * lit
                    bl *= o[TINT + 2] + (1 - o[TINT + 2]) * lit
                elif kind == SKIN:
                    least = 0.34 * fade / max(dark, 1e-6)
                    r, g, bl, lit = _skin(r, g, bl, nx, ny, nz, L, cam, dark, least, o[FLESH : FLESH + 4], plain)
            if whole[q, HOW]:
                gr, gg, gb = between(data, places, whole[q, GLOSS], 0.0, cu, cv)
                k = o[SHINE]
                if whole[q, HOW] == 1:
                    r, g, bl = 1 - (1 - r) * (1 - gr * k), 1 - (1 - g) * (1 - gg * k), 1 - (1 - bl) * (1 - gb * k)
                else:
                    r, g, bl = r * (1 + (gr - 1) * k), g * (1 + (gg - 1) * k), bl * (1 + (gb - 1) * k)
            k = ao[a] * g0 + ao[b] * g1 + ao[c] * g2
            r, g, bl = r * k, g * k, bl * k
            if not plain:
                rear = light[a, REAR] * g0 + light[b, REAR] * g1 + light[c, REAR] * g2
                side = 1 - abs(nx * cam[9] + ny * cam[10] + nz * cam[11])
                turn = nx * now[FROM] + ny * now[FROM + 1] + nz * now[FROM + 2]
                back = rear * smooth(0.40, 0.94, side) * smooth(-0.40, 0.45, turn)
                e = [0.0, 0.0, 0.0]
                for i in range(3):
                    j = ROUND + 4 * i
                    s = 0.0
                    for h, p in ((g0, a), (g1, b), (g2, c)):
                        s += h * (light[p, j] + nx * light[p, j + 1] + ny * light[p, j + 2] + nz * light[p, j + 3])
                    e[i] = now[KEY + i] + now[SHARE] * max(s, 0.0)
                r = r * e[0] + (0.10 + 0.90 * r) * back * now[BACK]
                g = g * e[1] + (0.10 + 0.90 * g) * back * now[BACK + 1]
                bl = bl * e[2] + (0.10 + 0.90 * bl) * back * now[BACK + 2]
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = r, g, bl


@njit(cache=True)
def appears(p, n, own, w, o, lights, main, around, cam, now):
    """How a point looks in this light, 0..255, without its picture: own is its plain colour. The same formulas as in
    shade, for comparing one light with another in the unit that the eye sees. w, o: whole and other of its part.
    main: DARK, FADE and REAR of the point. around: the rest of its light."""
    ex, ey, ez = cam[0] - p[0], cam[1] - p[1], cam[2] - p[2]
    faces = (n[0] * ex + n[1] * ey + n[2] * ez) / math.sqrt(ex * ex + ey * ey + ez * ez)
    r, g, b = own[0], own[1], own[2]
    dark, fade = main[DARK], main[FADE]
    if w[LIT]:
        L = lights[w[GROUP]]
        if w[KIND] == PAINTED:
            lit = 1 - (dark - fade)
            if not o[ONLY]:
                lit = smooth(o[BAND], o[BAND + 1], lit * max(n[0] * L[0] + n[1] * L[1] + n[2] * L[2], 0.0))
            r *= o[TINT] + (1 - o[TINT]) * lit
            g *= o[TINT + 1] + (1 - o[TINT + 1]) * lit
            b *= o[TINT + 2] + (1 - o[TINT + 2]) * lit
        elif w[KIND] == SKIN:
            least = 0.34 * fade / max(dark, 1e-6)
            r, g, b, lit = _skin(r, g, b, n[0], n[1], n[2], L, cam, dark, least, o[FLESH : FLESH + 4], 0)
    turn = n[0] * now[FROM] + n[1] * now[FROM + 1] + n[2] * now[FROM + 2]
    back = main[REAR] * smooth(0.40, 0.94, 1 - abs(faces)) * smooth(-0.40, 0.45, turn)
    out = [0.0, 0.0, 0.0]
    for i, c in ((0, r), (1, g), (2, b)):
        j = 4 * i
        e = max(around[j] + n[0] * around[j + 1] + n[1] * around[j + 2] + n[2] * around[j + 3], 0.0)
        out[i] = tone(max(c * (now[KEY + i] + now[SHARE] * e) + (0.10 + 0.90 * c) * back * now[BACK + i], 0.0))
    return out[0], out[1], out[2]


@njit(parallel=True, cache=True)
def look(which, P, N, own, part, whole, other, lights, light, cam, now, out):
    """appears for many points. light and out: one row for each of which."""
    for w in prange(len(which)):
        v = which[w]
        q = part[v]
        main, around = light[w, :ROUND], light[w, ROUND:]
        out[w, 0], out[w, 1], out[w, 2] = appears(
            P[v], N[v], own[v], whole[q], other[q], lights, main, around, cam, now
        )


@njit(parallel=True, cache=True)
def plain_colours(uv, part, whole, data, places, level, out):
    """The own colour of every point: its picture, read coarsely; for a sphere picture the middle of it."""
    for v in prange(len(uv)):
        q = part[v]
        k = whole[q, PICTURE]
        x, y = (0.5, 0.5) if whole[q, KIND] == MATCAP else (uv[v, 0], uv[v, 1])
        big = math.log2(max(places[k, 0, 1], places[k, 0, 2]))
        out[v, 0], out[v, 1], out[v, 2] = between(data, places, k, max(big - level, 0.0), x, y)


@njit(parallel=True, cache=True)
def ink(edge, Ze, Z, S, faces, part, other, width, least, light, cam, now, plain, out):
    """Lines over a picture. edge, Ze: their faces and depth, which becomes that of the picture. width: of the line at
    each point, metres; one that had to be widened to least pixels is as much fainter."""
    for y in prange(edge.shape[0]):
        for x in range(edge.shape[1]):
            f = edge[y, x]
            if f < 0 or Ze[y, x] < Z[y, x]:
                continue
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            w = _weights(S, a, b, c, x, y)
            wide = (width[a] * (1 - w[0] - w[1]) + width[b] * w[0] + width[c] * w[1]) * cam[12] * Ze[y, x]
            k = min(max(wide / least, 0.0), 1.0)
            for i in range(3):
                e = 1.0 if plain else now[KEY + i] * 0.8 + now[SHARE] * light[a, ROUND + 4 * i]
                out[y, x, i] = out[y, x, i] * (1 - k) + other[part[f], INK + i] * e * k
            if k > 0.5:
                Z[y, x] = Ze[y, x]


@njit(parallel=True, cache=True)
def through(top, Zt, Z, S, N, uv, faces, part, whole, data, places, light, cam, now, plain, strength, out):
    """Parts that lie over the finished picture: brows that show faintly through a fringe, or a blush, which only
    multiplies the skin (HOW = 2). top, Zt: their faces and depth when they are pulled towards the eye."""
    for y in prange(top.shape[0]):
        for x in range(top.shape[1]):
            f = top[y, x]
            if f < 0 or Zt[y, x] <= Z[y, x]:
                continue
            q = part[f]
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            w = _weights(S, a, b, c, x, y)
            g0, g1, g2 = _deep(S, a, b, c, w[0], w[1])
            colour = _read(S, uv, a, b, c, w, data, places, whole[q, PICTURE], whole[q, CUBIC])
            if whole[q, HOW] == 2:
                for i in range(3):
                    out[y, x, i] *= 1 + (colour[i] - 1) * strength[q]
                continue
            turn = size = 0.0
            for i in range(3):
                n = N[a, i] * g0 + N[b, i] * g1 + N[c, i] * g2
                turn += n * cam[9 + i]
                size += n * n
            k = strength[q] * smooth(0.30, 0.62, abs(turn) / math.sqrt(max(size, 1e-12)))
            for i in range(3):
                e = 1.0 if plain else now[KEY + i] + now[SHARE] * light[a, ROUND + 4 * i]
                out[y, x, i] = out[y, x, i] * (1 - k) + colour[i] * e * k
