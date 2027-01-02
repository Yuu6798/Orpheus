"""Moment-preserving 64-rod line-light packer and closed-form diffuse/GGX/air evaluators.

Packs arbitrary tortuous lightning trees (`cues.Line`) into at most 64 glowing line segments while preserving
total radiant flux, centroid, and second-order spatial moments, and provides both GLSL 3.30 shaders and
matching NumPy reference evaluators verified against numerical quadrature.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .cues import Line

LIMIT = 64
WEIGHT: tuple[float, float, float] = (1.0, 0.37, 0.17)
_II = np.array([0, 1, 2, 0, 0, 1])
_JJ = np.array([0, 1, 2, 1, 2, 2])

HIKARI_GLSL = """
uniform int  uSegN;
uniform vec4 uSegA[64];
uniform vec4 uSegB[64];
uniform vec3 uSegC[64];
#ifndef HIKARI_MIST
#define HIKARI_MIST .02
#endif
#ifndef HIKARI_AHEAD
#define HIKARI_AHEAD .8
#endif
#ifndef HIKARI_SKIP
#define HIKARI_SKIP 200.
#endif
#define HK_PI 3.14159265

float hkArc(float c) {
    float x = abs(c), f = 1. + (1. - x) * (.5707732 + x * (-.4273732 + x * (.3336299 + x * (-.2100594 + .0673249 * x))));
    return c >= 0. ? f : HK_PI * inversesqrt(max(1. - c * c, 1e-9)) - f;
}
float hkField(float u0, float u1, float H, float na, float nb, out float c, out float k) {
    float l = u1 - u0, Ra = inversesqrt(u0 * u0 + H), Rb = inversesqrt(u1 * u1 + H), RR = Ra * Rb; c = (u0 * u1 + H) * RR; k = l * RR;
    return k * (na * Ra + nb * Rb) / (c < 0. ? k * k * H / (1. - c) : 1. + c);
}
vec3 boltDiffuseRange(vec3 P, vec3 N, float wrap, int i0, int i1) {
    vec3 sum = vec3(0.); float w = clamp(wrap, 0., 1.), c, k;
    for (int i = max(i0, 0); i < min(i1, uSegN); i++) {
        vec3 a = uSegA[i].xyz - P, d = uSegB[i].xyz - uSegA[i].xyz; float up = uSegB[i].w, r = max(uSegA[i].w - up, .5 * uSegA[i].w), r2 = r * r, l2 = max(dot(d, d), 1e-8), il = inversesqrt(l2), len = l2 * il; a.z += up;
        vec3 x = cross(a, d) * il; float h2 = dot(x, x), H = sqrt(h2 * h2 + r2 * r2), u0 = dot(a, d) * il, u1 = u0 + len, na = dot(N, a), nb = na + dot(N, d), e = 0.;
        if (w > 0.) { float f = hkField(u0, u1, H, na, nb, c, k); e = w * .5 * (f + k * hkArc(clamp(c, -1., 1.))); }
        if (w < 1. && max(na, nb) > 0.) {
            float m = u0 + len * clamp(na / (na - nb), 0., 1.);
            if (na < 0.) { u0 = m; na = 0.; } else if (nb < 0.) { u1 = m; nb = 0.; }
            e += (1. - w) * hkField(u0, u1, H, na, nb, c, k);
        }
        sum += uSegC[i] * (e > 0. && e < 1e6 ? e : 0.);
    }
    return sum / HK_PI;
}
float hkAtan(float y, float x) {
    float m = abs(x), z = min(m, y) / max(max(m, y), 1e-30), q = z * z, t = z * (.9999733 + q * (-.3318045 + q * (.1857339 + q * (-.0927561 + q * .0242784))));
    t = y > m ? 1.57079633 - t : t; return x < 0. ? HK_PI - t : t;
}
vec3 boltSpecRange(vec3 P, vec3 N, vec3 V, float rough, int i0, int i1) {
    vec3 sum = vec3(0.); float al = max(rough * rough, 1e-4), a1 = al * al, nv = dot(N, V); vec3 X = V - N * nv; float vx = length(X);
    X = vx > 1e-3 ? X / vx : normalize(cross(N, abs(N.z) < .9 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))); mat3 M = mat3(X, cross(N, X), N); float vz = max(nv, .01);
    for (int i = max(i0, 0); i < min(i1, uSegN); i++) {
        vec3 a = (uSegA[i].xyz - P) * M, d = (uSegB[i].xyz - uSegA[i].xyz) * M; float r = uSegA[i].w, r2 = r * r, bz = a.z + d.z;
        if (max(a.z, bz) <= 0.) continue;
        float k = a.z / (a.z - bz), s0 = a.z < 0. ? k : 0., s1 = bz < 0. ? k : 1.;
        float l2 = dot(d, d), ad = dot(a, d), aR = a.z * vz - a.x * vx + r, dR = d.z * vz - d.x * vx, den = aR * l2 - dR * ad, num = dR * dot(a, a) - aR * ad;
        float s = den > 1e-6 * l2 ? clamp(num / den, s0, s1) : (num > 0. ? s1 : s0);
        vec3 L = a + d * s + .5 * r * vec3(-vx, 0., vz); float iq = inversesqrt(dot(L, L) + .5 * r2); vec3 l = L * iq; vec2 T = vec2(l.x + vx, l.y); float a0 = l.z + vz, r3 = r2 * iq * iq;
        if (dot(T, T) > HIKARI_SKIP * (a1 * a0 * a0 + r3)) continue;
        float dl = dot(d, l); vec3 E = d - l * dl; float x0 = (s0 - s) * iq, x1 = (s1 - s) * iq; x0 /= max(1. + x0 * dl, .02); x1 /= max(1. + x1 * dl, .02);
        float e2 = E.z * E.z, t2 = max(l2 - dl * dl, 1e-6 * l2), al2 = min(a1 + r3 / (a0 * a0), 1.);
        vec2 g = a0 * E.xy - E.z * T; float cr = T.x * E.y - T.y * E.x, S = cr * cr + al2 * dot(g, g) + 1e-12 * l2, k2 = dot(E.xy, E.xy) + al2 * e2, k1 = dot(T, E.xy) + al2 * a0 * E.z;
        float Y0 = k2 * x0 + k1, Y1 = k2 * x1 + k1, P0 = Y0 * Y0 + S, P1 = Y1 * Y1 + S, ip = 1. / (P0 * P1), is = inversesqrt(S), c = k1 / k2;
        float at = hkAtan((Y1 - Y0) * S * is, S + Y0 * Y1) * is, f = (Y1 * P0 - Y0 * P1) * ip;
        float I_val = (1. + t2 * c * c) * (f + at) * k2 * is * is + t2 * ((at - f) / k2 + 2. * c * (P0 - P1) * ip);
        float h = 1. + l.x * vx + l.z * vz, G = l.z / mix(2. * l.z * vz, l.z + vz, sqrt(al2));
        float q = al2 * h * h * G * I_val * l2 * inversesqrt(l2) * iq; sum += uSegC[i] * (q > 0. ? min(q, 1.5708 / max(r, 1e-3)) : 0.);
    }
    return sum / HK_PI;
}
vec3 boltAirRange(vec3 eye, vec3 dir, float tmax, int i0, int i1) {
    vec3 sum = vec3(0.); const float c = 1. - HIKARI_AHEAD, c2 = c * c; float W = ((1. - c2) * log(1. / c) + HK_PI * c) / ((1. + c2) * (1. + c2)) - 1. / (1. + c2);
    vec3 X = normalize(abs(dir.z) < .9 ? vec3(dir.y, -dir.x, 0.) : vec3(0., dir.z, -dir.y)); mat3 M = mat3(X, cross(dir, X), dir);
    for (int i = max(i0, 0); i < min(i1, uSegN); i++) {
        vec3 a = (uSegA[i].xyz - eye) * M, d = (uSegB[i].xyz - uSegA[i].xyz) * M; vec2 b = a.xy + d.xy; float r2 = uSegA[i].w * uSegA[i].w, l2 = max(dot(d.xy, d.xy), 1e-8);
        float R = sqrt(dot(a.xy, a.xy) + r2) + sqrt(dot(b, b) + r2), l = clamp(sqrt(l2), 1e-3 * R, .99999 * R), e2 = (R + l) / (R - l), lg = log(e2), J = length(d) / l * lg;
        float e1 = exp(.2113249 * lg), sh = 1. / (e2 - 1. / e2), sa = (e2 / e1 - e1 / e2) * sh, sb = (e1 - 1. / e1) * sh, x0 = dot(a.xy, d.xy) / l2, x1 = x0 + 1.;
        vec2 s = clamp(vec2(x0 * sa + x1 * sb, x0 * sb + x1 * sa) - x0, 0., 1.), c0 = a.z + d.z * s, c1 = c0 - tmax, qx = a.x + d.x * s, qy = a.y + d.y * s;
        vec2 h2 = qx * qx + qy * qy + r2, h = sqrt(h2), n0 = h + c * (sqrt(h2 + c0 * c0) + c0), n1 = h + c * (sqrt(h2 + c1 * c1) + c1), p = h * (n0 - n1) / (n0 * n1);
        sum += uSegC[i] * (.5 * J * (p.x + p.y));
    }
    return sum * (HIKARI_MIST / (4. * HK_PI * W * c));
}
vec3 boltDiffuse(vec3 P, vec3 N, float wrap) { return boltDiffuseRange(P, N, wrap, 0, uSegN); }
vec3 boltSpec(vec3 P, vec3 N, vec3 V, float rough) { return boltSpecRange(P, N, V, rough, 0, uSegN); }
vec3 boltAir(vec3 eye, vec3 dir, float tmax) { return boltAirRange(eye, dir, tmax, 0, uSegN); }
"""


def glsl_source() -> str:
    return HIKARI_GLSL.strip() + "\n"


def _pieces(lines: Sequence[Line], weight: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.array([len(line.P) - 1 for line in lines], dtype=int)
    off = np.concatenate([[0], np.cumsum(counts)])
    pa = np.concatenate([line.P[:-1] for line in lines])
    vec = np.concatenate([line.P[1:] for line in lines]) - pa
    mid = pa + vec * 0.5
    flux = np.linalg.norm(vec, axis=1) * np.repeat(
        [line.a * weight[min(line.level, len(weight) - 1)] for line in lines], counts
    )
    moments = np.empty((len(flux) + 1, 14), dtype=float)
    moments[0] = 0.0
    moments[1:, 0] = flux
    moments[1:, 1:4] = flux[:, None] * mid
    moments[1:, 4:10] = flux[:, None] * (mid[:, _II] * mid[:, _JJ] + vec[:, _II] * vec[:, _JJ] / 12.0)
    moments[1:, 10:13] = flux[:, None] * np.repeat(
        np.array([line.c for line in lines], dtype=float), counts, axis=0
    )
    moments[1:, 13] = flux * np.repeat([line.w * 0.5 for line in lines], counts)
    np.cumsum(moments, axis=0, out=moments)
    return off, moments, mid


def _cov(moments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mat = np.atleast_2d(moments)
    cen = mat[:, 1:4] / mat[:, :1]
    cov = np.empty((len(mat), 3, 3), dtype=float)
    quad = mat[:, 4:10] / mat[:, :1] - cen[:, _II] * cen[:, _JJ]
    cov[:, _II, _JJ] = quad
    cov[:, _JJ, _II] = quad
    return cen, cov


def _side(moment: np.ndarray) -> tuple[float, float]:
    f, x, y, z, xx, yy, zz, xy, xz, yz = moment[:10].tolist()
    x /= f
    y /= f
    z /= f
    xx = xx / f - x * x
    yy = yy / f - y * y
    zz = zz / f - z * z
    xy = xy / f - x * y
    xz = xz / f - x * z
    yz = yz / f - y * z
    tr = xx + yy + zz
    q = tr / 3.0
    p = math.sqrt(
        max((xx - q) ** 2 + (yy - q) ** 2 + (zz - q) ** 2 + 2.0 * (xy * xy + xz * xz + yz * yz), 0.0) / 6.0
    )
    if p < 1e-12:
        return max(2.0 * q, 0.0), z
    a, b, c = (xx - q) / p, (yy - q) / p, (zz - q) / p
    d, e, g = xy / p, xz / p, yz / p
    det_half = (a * (b * c - g * g) - d * (d * c - g * e) + e * (d * g - b * e)) * 0.5
    return max(tr - q - 2.0 * p * math.cos(math.acos(min(max(det_half, -1.0), 1.0)) / 3.0), 0.0), z


class _Limb:
    __slots__ = ("at", "i0", "i1", "M", "near", "subs")

    def __init__(self, i0: int, i1: int, at: int, subs: list[_Limb], maker: _Maker) -> None:
        self.i0 = i0
        self.i1 = i1
        self.at = at
        self.subs = subs
        self.M: np.ndarray = maker.S[i1] - maker.S[i0]
        self.near: float = float(maker.D[i0:i1].min())
        for sub in subs:
            self.M = self.M + sub.M
            self.near = min(self.near, sub.near)


class _Bush:
    __slots__ = ("M", "near", "subs")

    def __init__(self, subs: list[_Limb]) -> None:
        self.subs = subs
        self.M: np.ndarray = sum((sub.M for sub in subs[1:]), start=subs[0].M.copy())
        self.near: float = min(sub.near for sub in subs)


class _Maker:
    def __init__(
        self,
        lines: Sequence[Line],
        weight: Sequence[float],
        focus: np.ndarray,
        size: float,
        floor: float,
        ground: float,
    ) -> None:
        self.off, self.S, self.m = _pieces(lines, weight)
        self.D = ((self.m - focus) ** 2).sum(axis=1)
        self.size2 = size * size
        self.floor = floor
        self.ground = ground

    def roots(self, lines: Sequence[Line], idx: list[int]) -> list[_Limb]:
        levels = sorted({lines[i].level for i in idx})
        limb: dict[int, _Limb] = {}
        kids: dict[int, list[int]] = {i: [] for i in idx}
        at: dict[int, int] = {i: 0 for i in idx}
        top = [i for i in idx if lines[i].level == levels[0]]
        for lev in levels[1:]:
            up = [i for i in idx if lines[i].level < lev]
            best = max(lines[i].level for i in up)
            up = [i for i in up if lines[i].level == best]
            pts_q = np.concatenate([lines[i].P[:-1] for i in up])
            own = np.repeat(up, [len(lines[i].P) - 1 for i in up])
            loc = np.concatenate([np.arange(len(lines[i].P) - 1) for i in up])
            for i in idx:
                if lines[i].level == lev:
                    nearest = int(((pts_q - lines[i].P[0]) ** 2).sum(axis=1).argmin())
                    parent_idx = int(own[nearest])
                    kids[parent_idx].append(i)
                    at[i] = int(self.off[parent_idx]) + int(loc[nearest])
        for i in sorted(idx, key=lambda item: -lines[item].level):
            limb[i] = _Limb(int(self.off[i]), int(self.off[i + 1]), at[i], [limb[k] for k in kids[i]], self)
        return [limb[i] for i in top]

    def err(self, node: _Limb | _Bush, scale: float = 1.0) -> float:
        flux = float(node.M[0])
        if flux <= 0.0:
            return 0.0
        var, z = _side(node.M)
        z -= self.floor
        dist = node.near + self.size2
        return float(scale * flux * var / dist * (1.0 / dist + self.ground / (z * z + var + 0.0025)))

    def bunch(self, subs: list[_Limb]) -> _Limb | _Bush:
        return subs[0] if len(subs) == 1 else _Bush(subs)

    def split(self, node: _Limb | _Bush) -> list[_Limb | _Bush] | None:
        if isinstance(node, _Bush):
            cen = np.array([b.M[1:4] / b.M[0] for b in node.subs])
            weights = np.array([b.M[0] for b in node.subs])
            centered = cen - (weights @ cen) / weights.sum()
            _, eigvecs = np.linalg.eigh((centered * weights[:, None]).T @ centered)
            mask = (centered @ eigvecs[:, 2]) > 0.0
            if mask.all() or not mask.any():
                mask = np.arange(len(mask)) * 2 >= len(mask)
            left = [b for b, flag in zip(node.subs, mask, strict=True) if flag]
            right = [b for b, flag in zip(node.subs, mask, strict=True) if not flag]
            return [self.bunch(left), self.bunch(right)]
        opts: list[list[_Limb | _Bush]] = []
        if node.i1 - node.i0 > 1:
            half = (node.i0 + node.i1) // 2
            opts.append(
                [
                    _Limb(node.i0, half, node.at, [b for b in node.subs if b.at < half], self),
                    _Limb(half, node.i1, node.at, [b for b in node.subs if b.at >= half], self),
                ]
            )
        if node.subs:
            opts.append([_Limb(node.i0, node.i1, node.at, [], self), self.bunch(node.subs)])
        return min(opts, key=lambda pair: sum(self.err(item) for item in pair)) if opts else None


def pack(
    lines: Sequence[Line],
    limit: int = LIMIT,
    focus: Sequence[float] = (0.0, 0.0, 1.0),
    gain: float = 1.0,
    weight: Sequence[float] = WEIGHT,
    size: float = 0.8,
    floor: float = 0.0,
    ground: float = 0.3,
    steady: float = 0.25,
) -> dict[str, Any]:
    """Pack arbitrary `Line` bundles into at most `limit` moment-preserving glowing rods."""
    size_n = max(int(limit), LIMIT)
    arr_a = np.zeros((size_n, 4), dtype="f4")
    arr_b = np.zeros((size_n, 4), dtype="f4")
    arr_c = np.zeros((size_n, 3), dtype="f4")
    out: dict[str, Any] = {"n": 0, "A": arr_a, "B": arr_b, "C": arr_c, "groups": []}
    valid = [
        line
        for line in lines
        if len(line.P) > 1 and line.a > 0.0 and weight[min(line.level, len(weight) - 1)] > 0.0
    ]
    if not valid:
        return out
    foc = np.asarray(focus, dtype=float)
    maker = _Maker(valid, weight, foc, size, floor, ground)
    by_id: dict[str, list[int]] = {}
    for idx, line in enumerate(valid):
        by_id.setdefault(line.id, []).append(idx)
    heap: list[tuple[float, int, str, _Limb | _Bush]] = []
    seq = 0
    done: list[tuple[str, _Limb | _Bush]] = []
    calm = {cid: max(valid[i].a for i in idxs) ** (steady - 1.0) for cid, idxs in by_id.items()}
    for cid, idxs in by_id.items():
        for root_node in maker.roots(valid, idxs):
            if root_node.M[0] > 0.0:
                heapq.heappush(heap, (-maker.err(root_node, calm[cid]), seq, cid, root_node))
                seq += 1
    while heap and len(heap) + len(done) < limit:
        neg_err, _, cid, node = heapq.heappop(heap)
        two = maker.split(node) if neg_err < 0.0 else None
        if two is None:
            done.append((cid, node))
            continue
        for child in two:
            heapq.heappush(heap, (-maker.err(child, calm[cid]), seq, cid, child))
            seq += 1
    done.extend((cid, node) for _, _, cid, node in heap)
    mat = np.array([node.M for _, node in done])
    cen, cov = _cov(mat)
    eigvals, eigvecs = np.linalg.eigh(cov)
    side = np.maximum(eigvals[:, 0] + eigvals[:, 1], 0.0) * 0.5
    rod_len = np.maximum(np.sqrt(12.0 * np.maximum(eigvals[:, 2] - side, 0.0)), 0.02)
    axis = eigvecs[:, :, 2]
    half_vec = axis * rod_len[:, None] * 0.5
    rad = np.sqrt((mat[:, 13] / mat[:, 0]) ** 2 + 2.45 * side)
    intensity = mat[:, 10:13] / rod_len[:, None] * gain

    lie = 1.0 - axis[:, 2] ** 2
    horiz = np.stack([-axis[:, 1], axis[:, 0], 0.0 * lie], axis=1) / np.sqrt(np.maximum(lie, 1e-9))[:, None]
    sigma2 = np.maximum(np.einsum("ni,nij,nj->n", horiz, cov, horiz), 0.0)
    z_rel = np.maximum(cen[:, 2] - floor, 0.0)
    up_lift = (
        lie
        * np.clip(2.0 - z_rel / np.sqrt(np.maximum(sigma2, 1e-12)), 0.0, 1.0)
        * np.maximum(0.5346 * z_rel + np.sqrt(0.2166 * z_rel * z_rel + 1.386 * sigma2) - z_rel, 0.0)
    )

    see: dict[str, tuple[float, float, np.ndarray]] = {}
    for cid, idxs in by_id.items():
        seg_ix = np.concatenate([np.arange(maker.off[i], maker.off[i + 1]) for i in idxs])
        seg_f = maker.S[seg_ix + 1, 0] - maker.S[seg_ix, 0]
        seg_w = seg_f / (maker.D[seg_ix] + maker.size2)
        shadow_power = float(
            (seg_w * np.maximum(maker.m[seg_ix, 2] - floor, 0.0) / np.sqrt(maker.D[seg_ix] + maker.size2)).sum()
        )
        center_pt = (seg_w @ maker.m[seg_ix]) / max(float(seg_w.sum()), 1e-12)
        see[cid] = (float(seg_f.sum() * gain), shadow_power, center_pt)

    order = sorted(see, key=lambda cid: -see[cid][1])
    owners = [cid for cid, _ in done]
    cursor = 0
    for cid in order:
        picked = [i for i, owner in enumerate(owners) if owner == cid]
        picked.sort(key=lambda i: -float(cen[i, 2]))
        end_cursor = cursor + len(picked)
        arr_a[cursor:end_cursor, :3] = cen[picked] + half_vec[picked]
        arr_a[cursor:end_cursor, 3] = rad[picked]
        arr_b[cursor:end_cursor, :3] = cen[picked] - half_vec[picked]
        arr_b[cursor:end_cursor, 3] = up_lift[picked]
        arr_c[cursor:end_cursor] = intensity[picked]
        out["groups"].append((cid, cursor, end_cursor, see[cid][0], see[cid][2]))
        cursor = end_cursor
    out["n"] = cursor
    return out


def brightest(
    lines: Sequence[Line],
    focus: Sequence[float] = (0.0, 0.0, 1.0),
    weight: Sequence[float] = WEIGHT,
    gain: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    groups = pack(lines, 1, focus, gain, weight)["groups"]
    if not groups:
        return None
    _, _, _, flux, origin = groups[0]
    delta = np.asarray(focus, dtype=float) - origin
    return origin, delta / max(float(np.linalg.norm(delta)), 1e-9), float(flux)


def _hk_arc(c: float) -> float:
    x = abs(c)
    poly = 1.0 + (1.0 - x) * (0.5707732 + x * (-0.4273732 + x * (0.3336299 + x * (-0.2100594 + 0.0673249 * x))))
    return poly if c >= 0.0 else math.pi / math.sqrt(max(1.0 - c * c, 1e-9)) - poly


def _hk_field(u0: float, u1: float, h_sq: float, na: float, nb: float) -> tuple[float, float, float]:
    seg_l = u1 - u0
    ra = 1.0 / math.sqrt(u0 * u0 + h_sq)
    rb = 1.0 / math.sqrt(u1 * u1 + h_sq)
    rr = ra * rb
    cos_c = (u0 * u1 + h_sq) * rr
    k_val = seg_l * rr
    denom = (k_val * k_val * h_sq / (1.0 - cos_c)) if cos_c < 0.0 else (1.0 + cos_c)
    return k_val * (na * ra + nb * rb) / max(denom, 1e-12), cos_c, k_val


def eval_bolt_diffuse(
    packed: Mapping[str, Any],
    point: Sequence[float] | np.ndarray,
    normal: Sequence[float] | np.ndarray,
    wrap: float = 0.0,
) -> np.ndarray:
    """CPU reference evaluator matching `boltDiffuse` in `HIKARI_GLSL`."""
    pt = np.asarray(point, dtype=float)
    nrm = np.asarray(normal, dtype=float)
    nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-12)
    w = min(max(float(wrap), 0.0), 1.0)
    total = np.zeros(3, dtype=float)
    seg_n = int(packed["n"])
    arr_a, arr_b, arr_c = packed["A"], packed["B"], packed["C"]
    for idx in range(seg_n):
        pa = arr_a[idx, :3].astype(float) - pt
        vec = arr_b[idx, :3].astype(float) - arr_a[idx, :3].astype(float)
        up = float(arr_b[idx, 3])
        rad = max(float(arr_a[idx, 3]) - up, 0.5 * float(arr_a[idx, 3]))
        pa[2] += up
        l2 = max(float(np.dot(vec, vec)), 1e-8)
        il = 1.0 / math.sqrt(l2)
        seg_len = l2 * il
        cross_v = np.cross(pa, vec) * il
        h2 = float(np.dot(cross_v, cross_v))
        h_eff = math.sqrt(h2 * h2 + (rad * rad) ** 2)
        u0 = float(np.dot(pa, vec)) * il
        u1 = u0 + seg_len
        na = float(np.dot(nrm, pa))
        nb = na + float(np.dot(nrm, vec))
        energy = 0.0
        if w > 0.0:
            field_v, cos_c, k_val = _hk_field(u0, u1, h_eff, na, nb)
            energy = w * 0.5 * (field_v + k_val * _hk_arc(min(max(cos_c, -1.0), 1.0)))
        if w < 1.0 and max(na, nb) > 0.0:
            m_cut = u0 + seg_len * min(max(na / (na - nb) if abs(na - nb) > 1e-12 else 0.0, 0.0), 1.0)
            u0_c, u1_c, na_c, nb_c = u0, u1, na, nb
            if na_c < 0.0:
                u0_c, na_c = m_cut, 0.0
            elif nb_c < 0.0:
                u1_c, nb_c = m_cut, 0.0
            field_v, _, _ = _hk_field(u0_c, u1_c, h_eff, na_c, nb_c)
            energy += (1.0 - w) * field_v
        if 0.0 < energy < 1e6:
            total += arr_c[idx].astype(float) * energy
    return total / math.pi


def set_uniforms(program: Any, packed: Mapping[str, Any]) -> None:
    """Bind packed 64-rod uniforms onto a ModernGL program if present."""
    for name, val, dtype in (
        ("uSegN", packed["n"], None),
        ("uSegA", packed["A"], "f4"),
        ("uSegB", packed["B"], "f4"),
        ("uSegC", packed["C"], "f4"),
    ):
        uniform = program.get(name, None)
        if uniform is None:
            continue
        if dtype is None:
            uniform.value = int(val)
        else:
            uniform.write(np.ascontiguousarray(val[: uniform.array_length], dtype).tobytes())
