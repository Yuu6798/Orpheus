"""Procedural 3D hybrid stage builder (`stage/0.1`) and Stage V2 normal-mapped dome/canopy/stone texture synthesis.

Generates shrine masonry, ring stones, stone lanterns, torii gates, twisted ropes, shide paper, steps, walls,
curved roofs, halls, cedars, crimson autumn maples, 3-layer curved organic canopies, mountains, rocks, leaves,
and procedural 2.5D normal-mapped storm sky / canopy / wet-stone textures purely from numeric specifications.
"""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from ..waiting import publish
from ._jit import njit, try_moderngl

STONE, RED, WOOD, TILE, PAPER, ROPE, CEDAR, ROCK, MAPLE, SHIDE, METAL, CANOPY = range(12)
TAU = 2.0 * math.pi
GREY = (0.225, 0.225, 0.245)
VERMILION = (0.47, 0.055, 0.022)
BLACK = (0.020, 0.019, 0.022)
BARE = (0.19, 0.125, 0.078)
WARM = (1.0, 0.60, 0.235)
STRAW = (0.50, 0.39, 0.20)
GOLD = (0.86, 0.58, 0.20)
WHITE = (0.86, 0.86, 0.88)


@njit(cache=True)
def _h(i: int, j: int, k: int, s: int) -> float:
    h = (i * 0x8DA6B343 ^ j * 0xD8163841 ^ k * 0xCB1AB31F ^ s * 0x27D4EB2F) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 0x2C1B3C6D) & 0xFFFFFFFF
    h = ((h ^ (h >> 12)) * 0x297A2D39) & 0xFFFFFFFF
    return ((h ^ (h >> 15)) & 0xFFFFFF) / 16777216.0


@njit(cache=True)
def _fbm_kernel(pts: np.ndarray, freq: float, octaves: int, seed: int, gain: float) -> np.ndarray:
    out = np.zeros(len(pts))
    for q in range(len(pts)):
        amp, tot, g, val = 1.0, 0.0, freq, 0.0
        for o in range(octaves):
            x = pts[q, 0] * g + 13.7 * o
            y = pts[q, 1] * g + 7.1 * o
            z = pts[q, 2] * g + 3.3 * o
            i, j, k = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
            fx, fy, fz = x - i, y - j, z - k
            fx = fx * fx * (3.0 - 2.0 * fx)
            fy = fy * fy * (3.0 - 2.0 * fy)
            fz = fz * fz * (3.0 - 2.0 * fz)
            sd = seed + 101 * o
            c00 = _h(i, j, k, sd) * (1.0 - fx) + _h(i + 1, j, k, sd) * fx
            c10 = _h(i, j + 1, k, sd) * (1.0 - fx) + _h(i + 1, j + 1, k, sd) * fx
            c01 = _h(i, j, k + 1, sd) * (1.0 - fx) + _h(i + 1, j, k + 1, sd) * fx
            c11 = _h(i, j + 1, k + 1, sd) * (1.0 - fx) + _h(i + 1, j + 1, k + 1, sd) * fx
            val += amp * (
                2.0 * ((c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz) - 1.0
            )
            tot += amp
            amp *= gain
            g *= 2.03
        out[q] = val / tot
    return out


def fbm(pts: Any, f: float = 1.0, n: int = 4, seed: int = 0, gain: float = 0.5) -> np.ndarray:
    arr = np.asarray(pts, dtype=float)
    arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[1] == 2:
        arr = np.c_[arr, np.full(len(arr), 0.37)]
    return _fbm_kernel(np.ascontiguousarray(arr), float(f), int(n), int(seed), float(gain))


@njit(cache=True)
def _split(pts: np.ndarray, faces: np.ndarray, cosc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nv, nf = len(pts), len(faces)
    nrm = np.zeros((nf, 3))
    cnt = np.zeros(nv + 1, np.int64)
    for f_idx in range(nf):
        pa, pb, pc = pts[faces[f_idx, 0]], pts[faces[f_idx, 1]], pts[faces[f_idx, 2]]
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nrm[f_idx, 0] = uy * vz - uz * vy
        nrm[f_idx, 1] = uz * vx - ux * vz
        nrm[f_idx, 2] = ux * vy - uy * vx
        for c_i in range(3):
            cnt[faces[f_idx, c_i] + 1] += 1
    area = np.sqrt((nrm * nrm).sum(1))
    for v_i in range(nv):
        cnt[v_i + 1] += cnt[v_i]
    fill = cnt[:-1].copy()
    adj = np.empty(3 * nf, np.int64)
    for f_idx in range(nf):
        for c_i in range(3):
            adj[fill[faces[f_idx, c_i]]] = 3 * f_idx + c_i
            fill[faces[f_idx, c_i]] += 1
    idx = np.empty(3 * nf, np.int64)
    out_n = np.empty((3 * nf, 3))
    out_f = np.empty((nf, 3), np.int64)
    cursor = 0
    for v_i in range(nv):
        k0 = cursor
        for i in range(cnt[v_i], cnt[v_i + 1]):
            corner = adj[i]
            f_idx = corner // 3
            nx = ny = nz = 0.0
            for j in range(cnt[v_i], cnt[v_i + 1]):
                g_idx = adj[j] // 3
                dot_fg = (
                    nrm[f_idx, 0] * nrm[g_idx, 0] + nrm[f_idx, 1] * nrm[g_idx, 1] + nrm[f_idx, 2] * nrm[g_idx, 2]
                )
                if dot_fg >= cosc * area[f_idx] * area[g_idx]:
                    nx += nrm[g_idx, 0]
                    ny += nrm[g_idx, 1]
                    nz += nrm[g_idx, 2]
            norm_l = math.sqrt(nx * nx + ny * ny + nz * nz)
            if norm_l < 1e-20:
                nx, ny, nz = 0.0, 0.0, 1.0
            else:
                nx, ny, nz = nx / norm_l, ny / norm_l, nz / norm_l
            hit = -1
            for q in range(k0, cursor):
                if out_n[q, 0] * nx + out_n[q, 1] * ny + out_n[q, 2] * nz > 0.9996:
                    hit = q
                    break
            if hit < 0:
                hit = cursor
                idx[cursor] = v_i
                out_n[cursor, 0], out_n[cursor, 1], out_n[cursor, 2] = nx, ny, nz
                cursor += 1
            out_f[f_idx, corner % 3] = hit
    return idx[:cursor].copy(), out_n[:cursor].copy(), out_f


@njit(cache=True)
def _raster(height_map: np.ndarray, pts: np.ndarray, faces: np.ndarray, x0: float, y0: float, res: float) -> None:
    nx, ny = height_map.shape
    for f_idx in range(len(faces)):
        pa, pb, pc = pts[faces[f_idx, 0]], pts[faces[f_idx, 1]], pts[faces[f_idx, 2]]
        det = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if det < 1e-9:
            continue
        i0 = max(0, int((min(pa[0], pb[0], pc[0]) - x0) / res))
        i1 = min(nx - 1, int((max(pa[0], pb[0], pc[0]) - x0) / res) + 1)
        j0 = max(0, int((min(pa[1], pb[1], pc[1]) - y0) / res))
        j1 = min(ny - 1, int((max(pa[1], pb[1], pc[1]) - y0) / res) + 1)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                x = x0 + (i + 0.5) * res
                y = y0 + (j + 0.5) * res
                u = ((x - pa[0]) * (pc[1] - pa[1]) - (y - pa[1]) * (pc[0] - pa[0])) / det
                v = ((pb[0] - pa[0]) * (y - pa[1]) - (pb[1] - pa[1]) * (x - pa[0])) / det
                if u >= -1e-6 and v >= -1e-6 and u + v <= 1.000001:
                    z = pa[2] + u * (pb[2] - pa[2]) + v * (pc[2] - pa[2])
                    if z > height_map[i, j]:
                        height_map[i, j] = z


class Part:
    """Single procedural mesh part with material ID, vertex color, and 4-channel procedural UV/AO attributes."""

    def __init__(
        self,
        pts: Any,
        faces: Any,
        mat: int = STONE,
        col: Any = GREY,
        wear: Any = 0.0,
        rnd: Any = 0.5,
        w: Any = None,
        crease: float = 38.0,
        double: bool = False,
        cast: bool = True,
        N: Any = None,
    ) -> None:
        self.P = np.asarray(pts, dtype=float).reshape(-1, 3)
        n = len(self.P)
        self.F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        self.mat = int(mat)
        self.C = np.broadcast_to(np.asarray(col, dtype=float), (n, 3)).copy()
        self.U = np.zeros((n, 4), dtype=float)
        self.U[:, 0] = np.reshape(wear, -1) if np.ndim(wear) else float(wear)
        self.U[:, 1] = rnd
        self.U[:, 2] = 1.0
        w_val = (0.25 if mat == STONE else 0.0) if w is None else w
        self.U[:, 3] = np.reshape(w_val, -1) if np.ndim(w_val) else float(w_val)
        self.crease = float(crease)
        self.double = bool(double)
        self.cast = bool(cast)
        self.N = None if N is None else np.asarray(N, dtype=float).reshape(-1, 3)

    def copy(self) -> Part:
        cloned = object.__new__(Part)
        cloned.__dict__.update(self.__dict__)
        cloned.C = self.C.copy()
        cloned.U = self.U.copy()
        return cloned

    def flip(self) -> Part:
        pa, pb, pc = self.P[self.F[:, 0]], self.P[self.F[:, 1]], self.P[self.F[:, 2]]
        cen = self.P.mean(0)
        if float(np.einsum("ij,ij->", pa - cen, np.cross(pb - cen, pc - cen))) < 0.0:
            self.F = self.F[:, ::-1].copy()
        return self


def turn(yaw: float = 0.0, tilt: Sequence[float] | np.ndarray = (0.0, 0.0)) -> np.ndarray:
    a, b, c = math.radians(float(tilt[0])), math.radians(float(tilt[1])), math.radians(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0.0], [math.sin(c), math.cos(c), 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def place(
    parts: Sequence[Part],
    at: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    yaw: float = 0.0,
    tilt: Sequence[float] | np.ndarray = (0.0, 0.0),
    scale: float = 1.0,
) -> list[Part]:
    rot = turn(yaw, tilt)
    out: list[Part] = []
    at_v = np.asarray(at, dtype=float)
    for part in parts:
        cloned = part.copy()
        cloned.P = part.P * scale @ rot.T + at_v
        if part.N is not None:
            cloned.N = part.N @ rot.T
        out.append(cloned)
    return out


def loft(
    loops: Any,
    wear: Any = 0.0,
    cap: tuple[bool, bool] = (True, True),
    flip: bool = True,
    **kw: Any,
) -> Part:
    arr = np.asarray(loops, dtype=float)
    n, k, _ = arr.shape
    wear_arr = np.broadcast_to(
        np.asarray(wear, dtype=float).reshape(-1, 1) if np.ndim(wear) == 1 else wear,
        (n, k),
    )
    row = np.arange(n - 1)[:, None] * k
    i = row + np.arange(k)
    j = row + (np.arange(k) + 1) % k
    faces = [np.stack([i, j, j + k], -1).reshape(-1, 3), np.stack([i, j + k, i + k], -1).reshape(-1, 3)]
    pts = [arr.reshape(-1, 3)]
    w_list = [wear_arr.reshape(-1)]
    m = n * k
    r_ix = np.arange(k)
    s_ix = (r_ix + 1) % k
    if cap[0]:
        pts.append(arr[0].mean(0)[None])
        w_list.append(np.array([0.0]))
        faces.append(np.stack([s_ix, r_ix, np.full(k, m)], -1))
        m += 1
    if cap[1]:
        pts.append(arr[-1].mean(0)[None])
        w_list.append(np.array([0.0]))
        faces.append(np.stack([r_ix + (n - 1) * k, s_ix + (n - 1) * k, np.full(k, m)], -1))
        m += 1
    built = Part(np.concatenate(pts), np.concatenate(faces), wear=np.concatenate(w_list), **kw)
    return built.flip() if flip and cap[0] and cap[1] else built


def sheet(pts: Any, wear: Any = 0.0, w: Any = None, **kw: Any) -> Part:
    arr = np.asarray(pts, dtype=float)
    n, m, _ = arr.shape
    i = np.arange(n - 1)[:, None] * m + np.arange(m - 1)
    faces = np.concatenate(
        [np.stack([i, i + m, i + m + 1], -1).reshape(-1, 3), np.stack([i, i + m + 1, i + 1], -1).reshape(-1, 3)]
    )
    return Part(arr.reshape(-1, 3), faces, wear=wear, w=w, **kw)


def chamfer(poly: Any, c: float = 0.012, s: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(poly, dtype=float)
    diff = np.roll(arr, -1, 0) - arr
    lengths = np.linalg.norm(diff, axis=1, keepdims=True)
    diff = diff / np.maximum(lengths, 1e-12)
    prev_d = np.roll(diff, 1, 0)
    prev_l = np.roll(lengths, 1, 0)
    sup = np.minimum(s, 0.42 * lengths)
    sup_p = np.minimum(s, 0.42 * prev_l)
    cc = np.minimum(c, 0.3 * np.minimum(lengths, prev_l))
    pts = np.stack([arr - prev_d * sup_p, arr - prev_d * cc, arr + diff * cc, arr + diff * sup], 1).reshape(
        -1, arr.shape[1]
    )
    return pts, np.tile([0.0, 1.0, 1.0, 0.0], len(arr))


def rect(w: float, h: float) -> np.ndarray:
    return np.array([[w / 2.0, -h / 2.0], [w / 2.0, h / 2.0], [-w / 2.0, h / 2.0], [-w / 2.0, -h / 2.0]])


def bar(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    wide: float,
    high: float,
    c: float = 0.01,
    s: float = 0.05,
    up: Sequence[float] = (0.0, 0.0, 1.0),
    grow: tuple[float, float] = (1.0, 1.0),
    **kw: Any,
) -> Part:
    pa = np.asarray(a, dtype=float)
    pb = np.asarray(b, dtype=float)
    axis = pb - pa
    span = float(np.linalg.norm(axis))
    axis /= max(span, 1e-12)
    u_vec = np.cross(axis, up)
    if float(np.linalg.norm(u_vec)) < 1e-6:
        u_vec = np.cross(axis, (0.0, 1.0, 0.0))
    u_vec /= max(float(np.linalg.norm(u_vec)), 1e-12)
    v_vec = np.cross(u_vec, axis)
    sec, wear_s = chamfer(rect(wide, high), c, s)
    inner, _ = chamfer(rect(wide - 2.0 * c, high - 2.0 * c), c * 0.6, s)
    end_s = min(s, span * 0.3)
    mids = [
        (span * float(t), sec, 0.0)
        for t in np.linspace(0.0, 1.0, max(2, int(span / 0.6) + 1))[1:-1]
        if end_s < span * float(t) < span - end_s
    ]
    rows = [
        (0.0, inner, 0.8),
        (c, sec, 1.0),
        (end_s, sec, 0.0),
        *mids,
        (span - end_s, sec, 0.0),
        (span - c, sec, 1.0),
        (span, inner, 0.8),
    ]
    loops = [
        pa
        + axis * t
        + (q[:, :1] * u_vec + q[:, 1:] * v_vec) * (grow[0] + (grow[1] - grow[0]) * t / max(span, 1e-9))
        for t, q, _ in rows
    ]
    wear = np.array([np.maximum(wear_s, k_val) for _, _, k_val in rows])
    default_w = (
        None
        if kw.get("mat", STONE) == STONE
        else (0.0 if abs(axis[2]) > 0.7 else (0.5 if abs(axis[0]) >= abs(axis[1]) else 1.0))
    )
    kw.setdefault("w", default_w)
    return loft(loops, wear, **kw)


def ngon(
    k: int,
    r: float,
    z: float,
    c: float = 0.06,
    lift: float = 0.0,
    p: float = 3.0,
    phase: float = 0.5,
    round_: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    if k == 0:
        ang = TAU * np.arange(round_) / round_
        return np.c_[r * np.cos(ang), r * np.sin(ang), np.full(round_, z)], np.zeros(round_)
    ang = TAU * (np.arange(k) + phase) / k
    pa = np.c_[np.cos(ang), np.sin(ang)] * r
    pb = np.roll(pa, -1, 0)
    t = np.array([c, 0.2, 0.5, 0.8, 1.0 - c])
    pts_2d = (pa[:, None] * (1.0 - t)[None, :, None] + pb[:, None] * t[None, :, None]).reshape(-1, 2)
    return np.c_[pts_2d, z + lift * np.tile(np.abs(2.0 * t - 1.0) ** p, k)], np.tile([1.0, 0.0, 0.0, 0.0, 1.0], k)


def turned(k: int, prof: Sequence[Sequence[float]], scale: float = 1.0, **kw: Any) -> Part:
    c = float(kw.pop("c", 0.06))
    p = float(kw.pop("p", 3.0))
    ph = float(kw.pop("phase", 0.5))
    rn = int(kw.pop("round_", 28))
    loops, wear = [], []
    for row in prof:
        r, z, w, lift = (tuple(row) + (0.0, 0.0))[:4]
        pts_l, wear_l = ngon(k, float(r) * scale, float(z) * scale, c, float(lift) * scale, p, ph, rn)
        loops.append(pts_l)
        wear.append(np.maximum(wear_l, float(w)))
    return loft(loops, np.array(wear), **kw)


def _smooth_loop(pts: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.05:
        return pts
    n = len(pts)
    freq = np.fft.fftfreq(n)
    return np.fft.ifft(np.fft.fft(pts, axis=0) * np.exp(-2.0 * (math.pi * freq * sigma) ** 2)[:, None], axis=0).real


def _wob(rng: np.random.Generator, n: int, k0: int, k1: int, roll: float = 1.0) -> np.ndarray:
    ks = np.arange(k0, max(k1, k0) + 1)
    amps = rng.normal(size=(2, len(ks))) * (ks / k0) ** -roll
    t = TAU * np.arange(n) / n
    vals = amps[0] @ np.cos(ks[:, None] * t) + amps[1] @ np.sin(ks[:, None] * t)
    return vals / (float(np.abs(vals).max()) + 1e-9)


def stone(
    poly: Any,
    top: float,
    bottom: float,
    rng: np.random.Generator,
    ds: float = 0.08,
    bevel: float = 0.018,
    corner: float = 0.05,
    jag: float = 0.006,
    chips: int = 0,
    side: int = 2,
    inner: Sequence[float] = (0.72, 0.4),
    tilt: Sequence[float] | np.ndarray = (0.0, 0.0),
    relief: float = 0.004,
    clip: float | None = None,
    col: Any = GREY,
    mat: int = STONE,
    rnd: float | None = None,
    tint: float = 0.16,
) -> Part | None:
    arr = np.asarray(poly, dtype=float)
    edges = np.roll(arr, -1, 0) - arr
    edge_l = np.hypot(*edges.T)
    per = float(edge_l.sum())
    n = max(14, int(round(per / ds)))
    u = (np.arange(n) + 0.5) / n * per
    cum = np.r_[0.0, np.cumsum(edge_l)]
    idx = np.clip(np.searchsorted(cum, u, "right") - 1, 0, len(arr) - 1)
    pts_q = arr[idx] + edges[idx] * ((u - cum[idx]) / edge_l[idx])[:, None]
    step_h = per / n
    if clip:
        rad = np.hypot(*pts_q.T)
        pts_q = pts_q * np.maximum(1.0, clip / np.maximum(rad, 1e-6))[:, None]
    pts_q = _smooth_loop(pts_q, corner / step_h * 0.55)
    tang = np.roll(pts_q, -1, 0) - np.roll(pts_q, 1, 0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    out_n = np.c_[tang[:, 1], -tang[:, 0]]
    hi = max(3, min(n // 3, int(per / 0.05)))
    jag_v = _wob(rng, n, 3, hi, 0.55) * jag + _wob(rng, n, max(2, hi // 2), hi, 0.0) * jag * 0.45
    pts_q = pts_q - out_n * (jag + jag_v)[:, None]
    bev = bevel * (1.0 + 0.45 * _wob(rng, n, 2, max(3, hi // 2), 0.5))
    cut = np.zeros(n)
    arc_s = np.arange(n) * step_h
    for _ in range(int(chips)):
        c0 = float(rng.uniform(0.0, per))
        wd = float(rng.uniform(0.035, 0.15)) * min(1.0, per / 4.0)
        dp = wd * float(rng.uniform(0.18, 0.42))
        x = np.abs((arc_s - c0 + per / 2.0) % per - per / 2.0) / wd
        cut = np.maximum(
            cut,
            dp
            * np.maximum(0.0, 1.0 - x ** float(rng.choice([1.0, 2.0, 4.0]))) ** 0.6
            * (1.0 + 0.35 * rng.uniform(-1.0, 1.0, n)),
        )
    cen = pts_q.mean(0)
    loops: list[np.ndarray] = []
    wear: list[float] = []
    dist = ((pts_q - cen) * out_n).sum(1)
    if float(dist.mean()) < 0.055:
        return None
    shrink = (
        out_n
        if float(dist.min()) < 0.030
        else (pts_q - cen) / np.maximum(_smooth_loop(dist[:, None], 1.0)[:, 0], 0.35 * float(dist.mean()))[:, None]
    )

    def _add_ring(inset: Any, z_val: Any, w_val: float) -> None:
        loops.append(np.c_[pts_q - shrink * np.reshape(inset, (-1, 1)), np.broadcast_to(z_val, n)])
        wear.append(w_val)

    low = top - bev * 1.05 - cut * 0.85
    _add_ring(0.012, bottom, 0.0)
    for k in range(1, side):
        z_k = bottom + (low - bottom) * (k / side) ** 0.6
        _add_ring(0.004 + 0.006 * _wob(rng, n, 3, hi, 0.4), z_k, 0.0)
    _add_ring(0.0, low - 0.012, 0.25)
    _add_ring(bev * 0.12 + cut * 0.12, low, 0.75)
    _add_ring(bev * 0.42 + cut * 0.62, top - bev * 0.36 - cut * 0.40, 1.0)
    _add_ring(bev * 1.0 + cut * 1.15, top - bev * 0.05, 0.85)
    _add_ring(bev * 1.0 + cut * 1.15 + 0.022, top, 0.12)
    base = loops[-1][:, :2]
    for f_in in inner:
        loops.append(np.c_[cen + (base - cen) * f_in, np.full(n, top)])
        wear.append(0.0)
    arr_l = np.array(loops)
    mask_g = np.ones(len(arr_l))
    mask_g[0] = 0.0
    arr_l[:, :, 2] += (
        (arr_l[:, :, 0] - cen[0]) * math.tan(math.radians(tilt[1]))
        + (arr_l[:, :, 1] - cen[1]) * math.tan(math.radians(tilt[0]))
    ) * mask_g[:, None]
    rnd_val = float(rng.random()) if rnd is None else float(rnd)
    up_sl = slice(-len(inner) - 2, None)
    top_q = arr_l[up_sl]
    top_q[:, :, 2] += relief * fbm(
        np.c_[top_q.reshape(-1, 3)[:, :2], np.full(top_q.shape[0] * n, rnd_val * 91.0)], 2.6, 3, 5
    ).reshape(top_q.shape[:2])
    arr_l[up_sl] = top_q
    c_rgb = (
        np.asarray(col, dtype=float)
        * (1.0 + tint * float(rng.uniform(-1.5, 1.0)))
        * (1.0 + 0.055 * float(rng.uniform(-1.0, 1.0)) * np.array([1.0, 0.1, -1.0]))
        * (1.0 + 0.02 * rng.uniform(-1.0, 1.0, 3))
    )
    rad_mean = float(np.linalg.norm(base - cen, axis=1).mean()) * 0.85
    far = np.r_[np.zeros(len(arr_l) - len(inner) - 1), 0.022, [(1.0 - f_in) * rad_mean for f_in in inner]]
    return loft(
        arr_l,
        np.array(wear),
        (False, True),
        False,
        mat=mat,
        col=c_rgb,
        rnd=rnd_val,
        crease=34.0,
        w=np.r_[np.repeat(far, n), rad_mean],
    )


def _cutup(
    rng: np.random.Generator,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    lo: float,
    hi: float,
    out: list[tuple[float, float, float, float]],
) -> None:
    w, h = x1 - x0, y1 - y0
    if max(w, h) <= hi or max(w, h) < 2.0 * lo:
        out.append((x0, y0, x1, y1))
        return
    if w > h * float(rng.uniform(0.8, 1.25)):
        c = x0 + float(np.clip(w * rng.uniform(0.3, 0.7), lo, w - lo))
        _cutup(rng, x0, y0, c, y1, lo, hi, out)
        _cutup(rng, c, y0, x1, y1, lo, hi, out)
    else:
        c = y0 + float(np.clip(h * rng.uniform(0.3, 0.7), lo, h - lo))
        _cutup(rng, x0, y0, x1, c, lo, hi, out)
        _cutup(rng, x0, c, x1, y1, lo, hi, out)


def slabs(
    rng: np.random.Generator,
    radius: float = 14.0,
    size: Sequence[float] = (1.0, 1.9),
    gap: Sequence[float] = (0.035, 0.11),
    top: Sequence[float] = (-0.03, 0.06),
    sunk: float = 0.2,
    missing: float = 0.05,
    broken: float = 0.16,
    hole: float = 0.0,
    keep_out: Sequence[Sequence[float]] = (),
    fine: Sequence[float] | None = None,
    near: float = 7.0,
    bottom: float = -0.36,
    skew: float = 0.06,
    heave: float = 0.06,
    rubble: float = 0.7,
    fill: int = 0,
    col: Any = GREY,
) -> list[Part]:
    cells: list[tuple[float, float, float, float]] = []
    _cutup(rng, -radius, -radius, radius, radius, float(size[0]), float(size[1]), cells)
    out: list[Part | None] = []
    polys: list[np.ndarray] = []

    def _add_chip(cx: float, cy: float, cr: float, cz: float) -> None:
        ang = np.sort(rng.uniform(0.0, TAU, 6)) + np.linspace(0.0, 0.6, 6)
        q_poly = np.c_[
            cx + cr * rng.uniform(0.72, 1.1, 6) * np.cos(ang), cy + cr * rng.uniform(0.6, 0.95, 6) * np.sin(ang)
        ]
        out.append(
            stone(
                q_poly,
                cz,
                bottom,
                rng,
                ds=0.07,
                bevel=0.016,
                corner=0.02,
                jag=0.006,
                chips=2,
                side=1,
                inner=(0.55,),
                tilt=rng.normal(size=2) * 4.5,
                col=col,
            )
        )

    for x0, y0, x1, y1 in cells:
        k = rng.random(8)
        cen = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        rad = float(np.hypot(*cen))
        if (
            rad > radius - 0.35
            or rad < hole + 0.22
            or any(a < cen[0] < c and b < cen[1] < d for a, b, c, d in keep_out)
        ):
            continue
        infine = fine is not None and fine[0] < x1 and x0 < fine[2] and fine[1] < y1 and y0 < fine[3]
        if k[0] < missing * (0.25 if infine else 1.0) * (1.8 if rad > radius * 0.75 else 1.0):
            if rng.random() < rubble:
                for _ in range(int(rng.integers(2, 6))):
                    _add_chip(
                        float(rng.uniform(x0 + 0.2, x1 - 0.2)),
                        float(rng.uniform(y0 + 0.2, y1 - 0.2)),
                        float(rng.uniform(0.13, 0.32)),
                        float(rng.uniform(-0.07, 0.05)),
                    )
            continue
        g = rng.uniform(gap[0], gap[1], 4) / 2.0
        poly_a = (
            np.array(
                [[x1 - g[0], y0 + g[1]], [x1 - g[0], y1 - g[2]], [x0 + g[3], y1 - g[2]], [x0 + g[3], y0 + g[1]]]
            )
            + rng.uniform(-skew, skew, (4, 2)) * 0.8
        )
        ang = math.radians(float(rng.normal()) * 1.7)
        rot2 = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        poly_a = cen + (poly_a - cen) @ rot2.T
        z_top = (
            float(rng.uniform(top[0], min(max(-0.004, top[0]), top[1])))
            if k[1] < sunk * (0.45 if infine else 1.0)
            else float(rng.uniform(min(max(0.016, top[0]), top[1]), top[1]))
        )
        tl = rng.normal(size=2) * (0.42 if k[4] > heave or infine else 2.6)
        ds, sd, inn, ch = (
            (0.030, 3, (0.9, 0.76, 0.58, 0.34), 11)
            if infine
            else ((0.080, 2, (0.8, 0.5), 5) if rad < near else (0.20, 1, (0.6,), 1))
        )
        kw: dict[str, Any] = dict(
            ds=ds,
            side=sd,
            inner=inn,
            bevel=float(rng.uniform(0.012, 0.026)),
            corner=float(rng.uniform(0.03, 0.11)),
            jag=float(rng.uniform(0.007, 0.016) if infine else rng.uniform(0.006, 0.013)),
            clip=hole if rad < hole + 2.2 else None,
            col=col,
            relief=0.006,
        )
        pieces = [poly_a]
        if k[2] < broken:
            f_cut, h_cut = rng.uniform(0.28, 0.72, 2)
            if k[3] < 0.55:
                p_pt = poly_a[0] + (poly_a[1] - poly_a[0]) * f_cut
                q_pt = poly_a[3] + (poly_a[2] - poly_a[3]) * h_cut
                d_vec = (poly_a[0] - poly_a[3]) / np.linalg.norm(poly_a[0] - poly_a[3])
                d_perp = np.array([-d_vec[1], d_vec[0]]) * float(rng.uniform(0.008, 0.022))
                pieces = [
                    np.array([poly_a[0], p_pt - d_perp, q_pt - d_perp, poly_a[3]]),
                    np.array([p_pt + d_perp, poly_a[1], poly_a[2], q_pt + d_perp]),
                ]
                if (
                    np.cross(np.r_[pieces[0][1] - pieces[0][0], 0.0], np.r_[pieces[0][2] - pieces[0][1], 0.0])[2]
                    < 0.0
                ):
                    pieces = [pc[::-1] for pc in pieces]
            else:
                p_pt = poly_a[0] + (poly_a[1] - poly_a[0]) * 0.5 * f_cut
                q_pt = poly_a[0] + (poly_a[3] - poly_a[0]) * 0.5 * h_cut
                m_vec = (poly_a[0] - cen) / max(float(np.linalg.norm(poly_a[0] - cen)), 1e-9)
                pieces = [
                    np.array([p_pt, poly_a[1], poly_a[2], poly_a[3], q_pt]),
                    np.array([poly_a[0], p_pt, q_pt]) + m_vec * float(rng.uniform(0.03, 0.07)),
                ]
        for idx_p, piece in enumerate(pieces):
            per_p = float(np.linalg.norm(np.roll(piece, -1, 0) - piece, axis=1).sum())
            z_p = z_top - (float(rng.uniform(0.004, 0.03)) if idx_p else 0.0)
            out.append(
                stone(
                    piece,
                    z_p,
                    bottom,
                    rng,
                    chips=int(rng.integers(ch // 2, ch + 1)) if per_p > 1.5 else 1,
                    tilt=tl if not idx_p else tl + rng.normal(size=2) * 1.1,
                    **kw,
                )
            )
        polys.append(poly_a)
    n_fill = tries = 0
    while n_fill < fill and tries < fill * 60:
        tries += 1
        ang = float(rng.uniform(0.0, TAU))
        rad = hole + float(rng.uniform(0.10, 1.1))
        q_rad = float(rng.uniform(0.10, 0.26))
        cx, cy = rad * math.cos(ang), rad * math.sin(ang)
        if rad - q_rad < hole - 0.04:
            continue
        _add_chip(cx, cy, q_rad, float(rng.uniform(-0.06, 0.045)))
        n_fill += 1
    return [item for item in out if item is not None]


def ring_stones(
    rng: np.random.Generator,
    r0: float = 2.7,
    r1: float = 3.55,
    count: int = 27,
    top: Sequence[float] = (0.08, 0.11),
    gap: float = 0.02,
    split: float = 0.2,
    bottom: float = -0.36,
    loose: Sequence[Sequence[float]] = (),
    ds: float = 0.045,
    col: Any = GREY,
) -> list[Part]:
    if r0 <= 0.0:
        ang = TAU * np.arange(24) / 24
        st = stone(
            np.c_[r1 * np.cos(ang), r1 * np.sin(ang)],
            float(rng.uniform(float(top[0]), float(top[1]))),
            bottom,
            rng,
            ds=ds,
            bevel=0.016,
            corner=0.03,
            jag=0.008,
            chips=4,
            side=1,
            inner=(0.7, 0.4),
            col=col,
        )
        return [st] if st is not None else []
    weights = rng.uniform(0.80, 1.22, count)
    ang = np.r_[0.0, np.cumsum(weights)] / weights.sum() * TAU + float(rng.uniform(0.0, 1.0))
    out: list[Part | None] = []
    loose_map = {int(q[0]): q[1:] for q in loose}
    for i in range(count):
        g = gap * float(rng.uniform(0.5, 1.6)) / 2.0
        z = float(rng.uniform(float(top[0]), float(top[1])))
        tilt_v = rng.normal(size=2) * 0.5
        d_loose = loose_map.get(i)
        q0 = r0 + float(rng.uniform(-0.02, 0.025))
        q1 = r1 + float(rng.uniform(-0.06, 0.07))
        if d_loose is not None:
            z -= float(d_loose[0])
            tilt_v = np.array(d_loose[1:], dtype=float)
        cuts = [(q0, q1)]
        if rng.random() < split:
            mid = r0 + (r1 - r0) * float(rng.uniform(0.34, 0.5))
            cuts = [(q0, mid - gap / 2.0), (mid + gap / 2.0, q1)]
        for idx_c, (b0, b1) in enumerate(cuts):
            u = np.linspace(ang[i] + g / b1, ang[i + 1] - g / b1, 7)
            wedge = np.r_[np.c_[b1 * np.cos(u), b1 * np.sin(u)], np.c_[b0 * np.cos(u[::-1]), b0 * np.sin(u[::-1])]]
            out.append(
                stone(
                    wedge,
                    z - 0.012 * idx_c * float(rng.random()),
                    bottom,
                    rng,
                    ds=ds,
                    bevel=float(rng.uniform(0.014, 0.024)),
                    corner=0.022,
                    jag=0.005,
                    chips=int(rng.integers(1, 5)),
                    side=3,
                    inner=(0.8, 0.5),
                    tilt=tilt_v,
                    col=col,
                )
            )
    return [item for item in out if item is not None]


def panel(
    pa: Sequence[float] | np.ndarray,
    pb: Sequence[float] | np.ndarray,
    z0: float,
    z1: float,
    side: float = 0.14,
    low: float = 0.12,
    high: float = 0.12,
    depth: float = 0.035,
    bars: tuple[int, int] = (2, 2),
    bar_w: float = 0.014,
    glow: float = 1.0,
    frame: tuple[int, Any] = (STONE, GREY),
    lattice: tuple[int, Any] = (TILE, BLACK),
    tint: Any = WARM,
    rnd: float = 0.5,
    grid: int = 5,
) -> list[Part]:
    a_pt = np.asarray(pa, dtype=float)
    b_pt = np.asarray(pb, dtype=float)
    edge = b_pt - a_pt
    span = float(np.linalg.norm(edge))
    edge /= max(span, 1e-12)
    nrm = np.array([edge[1], -edge[0]])
    height = z1 - z0

    def _pt(s_v: np.ndarray, z_v: np.ndarray, d_v: float = 0.0) -> np.ndarray:
        return np.stack(
            [
                a_pt[0] + edge[0] * s_v - nrm[0] * d_v,
                a_pt[1] + edge[1] * s_v - nrm[1] * d_v,
                z_v * np.ones_like(s_v),
            ],
            -1,
        )

    s0, s1, t0, t1 = span * side, span * (1.0 - side), z0 + height * low, z1 - height * high
    out: list[Part] = []
    s_grid = np.array([0.0, s0 * 0.5, s0, (s0 + s1) / 2.0, s1, span - s0 * 0.5, span])
    z_grid = np.array([z0, (z0 + t0) / 2.0, t0, (t0 + t1) / 2.0, t1, (t1 + z1) / 2.0, z1])
    sg, zg = np.meshgrid(s_grid, z_grid, indexing="ij")
    wall_p = sheet(_pt(sg, zg), mat=frame[0], col=frame[1], rnd=rnd, crease=30.0)
    cen = wall_p.P[wall_p.F].mean(1)
    u_proj = (cen[:, :2] - a_pt) @ edge
    hole_mask = (u_proj > s0) & (u_proj < s1) & (cen[:, 2] > t0) & (cen[:, 2] < t1)
    wall_p.F = wall_p.F[~hole_mask]
    wall_p.U[:, 0] = np.where(
        (np.abs(sg - s0) < 1e-6) | (np.abs(sg - s1) < 1e-6) | (np.abs(zg - t0) < 1e-6) | (np.abs(zg - t1) < 1e-6),
        0.8,
        0.0,
    ).reshape(-1)
    out.append(wall_p)
    c0 = np.array([[s0, t0], [s1, t0], [s1, t1], [s0, t1], [s0, t0]])
    out.append(
        sheet(
            np.stack([_pt(c0[:, 0], c0[:, 1], 0.0), _pt(c0[:, 0], c0[:, 1], depth)], 0),
            mat=frame[0],
            col=np.asarray(frame[1]) * 0.8,
            rnd=rnd,
            crease=30.0,
        )
    )
    sp, zp = np.meshgrid(np.linspace(s0, s1, grid), np.linspace(t0, t1, grid), indexing="ij")
    na = 2.0 * (sp - s0) / max(s1 - s0, 1e-9) - 1.0
    nb = 2.0 * (zp - t0) / max(t1 - t0, 1e-9) - 1.0
    out.append(
        sheet(
            _pt(sp, zp, depth),
            mat=PAPER,
            col=tint,
            rnd=rnd,
            w=glow * (0.42 + 0.58 * np.exp(-(na * na + (nb + 0.15) ** 2 * 1.3))),
            cast=False,
        )
    )
    for i in range(bars[0]):
        x = s0 + (s1 - s0) * (i + 1) / (bars[0] + 1)
        pts_b = _pt(np.array([x, x]), np.array([t0, t1]), depth * 0.55)
        out.append(
            bar(
                pts_b[0],
                pts_b[1],
                bar_w,
                bar_w,
                bar_w * 0.15,
                mat=lattice[0],
                col=lattice[1],
                rnd=rnd,
                up=(nrm[0], nrm[1], 0.0),
                w=0.0,
            )
        )
    for i in range(bars[1]):
        x = t0 + (t1 - t0) * (i + 1) / (bars[1] + 1)
        pts_b = _pt(np.array([s0, s1]), np.array([x, x]), depth * 0.62)
        out.append(
            bar(pts_b[0], pts_b[1], bar_w, bar_w, bar_w * 0.15, mat=lattice[0], col=lattice[1], rnd=rnd, w=0.5)
        )
    return out


def lantern(
    rng: np.random.Generator,
    height: float = 1.9,
    sides: int = 6,
    glow: float = 1.0,
    bars: tuple[int, int] = (2, 2),
    col: Any = GREY,
    pole: int = 0,
    wide: float = 1.0,
    tint: Any = WARM,
) -> list[Part]:
    h_val, w_val = height, wide
    rnds = [float(x) for x in rng.random(8)]
    out: list[Part] = []

    def _tone(idx: int) -> np.ndarray:
        return np.asarray(col, dtype=float) * (0.9 + 0.2 * rnds[idx])

    def _go(k: int, prof: Sequence[Sequence[float]], idx: int, **kw: Any) -> None:
        out.append(
            turned(
                k,
                [(q[0] * w_val, *q[1:]) for q in prof],
                h_val,
                mat=STONE,
                col=_tone(idx),
                rnd=rnds[idx],
                phase=0.5,
                crease=36.0,
                **kw,
            )
        )

    _go(
        4,
        [(0.335, -0.22), (0.335, 0.012), (0.332, 0.026, 1), (0.322, 0.034, 1), (0.30, 0.035), (0.25, 0.036)],
        0,
        c=0.03,
    )
    _go(
        4,
        [(0.265, 0.03), (0.265, 0.058), (0.262, 0.070, 1), (0.252, 0.077, 1), (0.23, 0.078), (0.19, 0.079)],
        1,
        c=0.035,
    )
    _go(
        sides,
        [
            (0.205, 0.07),
            (0.207, 0.105),
            (0.204, 0.116, 1),
            (0.194, 0.122, 1),
            (0.172, 0.128),
            (0.118, 0.166),
            (0.09, 0.174),
        ],
        2,
    )
    if pole:
        _go(4, [(0.118, 0.165), (0.106, 0.30), (0.108, 0.512)], 3, c=0.05)
    else:
        _go(
            0,
            [
                (0.086, 0.168),
                (0.097, 0.186, 1),
                (0.076, 0.25),
                (0.090, 0.340, 1),
                (0.076, 0.455),
                (0.095, 0.492, 1),
                (0.07, 0.508),
            ],
            3,
            round_=30,
        )
    _go(
        sides,
        [(0.085, 0.500), (0.158, 0.536), (0.212, 0.566, 1), (0.212, 0.586), (0.198, 0.601, 1), (0.12, 0.603)],
        4,
    )
    ang = TAU * (np.arange(sides) + 0.5) / sides
    ring_q = np.c_[np.cos(ang), np.sin(ang)] * 0.160 * w_val * h_val * (1.0 if sides == 6 else 1.08)
    for i in range(sides):
        out += panel(
            ring_q[i],
            ring_q[(i + 1) % sides],
            0.600 * h_val,
            0.792 * h_val,
            side=0.15,
            low=0.11,
            high=0.10,
            depth=0.020 * h_val,
            bars=bars,
            bar_w=0.0075 * h_val,
            glow=glow,
            frame=(STONE, _tone(5)),
            tint=tint,
            rnd=rnds[5],
            lattice=(TILE, (0.03, 0.022, 0.018)),
        )
    _go(
        sides,
        [
            (0.12, 0.790),
            (0.272, 0.796, 0.6, 0.020),
            (0.295, 0.811, 1, 0.034),
            (0.212, 0.846, 0, 0.013),
            (0.088, 0.905),
            (0.055, 0.917),
        ],
        6,
        c=0.045,
        p=4.0,
    )
    _go(0, [(0.045, 0.912), (0.070, 0.936, 1), (0.040, 0.945)], 7, round_=24)
    _go(0, [(0.030, 0.942), (0.052, 0.963), (0.034, 0.992), (0.001, 1.017)], 7, round_=24)
    return out


def lantern_light(height: float) -> float:
    return 0.70 * height


def arch(
    length: float,
    sec: Any,
    rise: float = 0.1,
    slant: float = 0.0,
    p: float = 2.4,
    n: int = 25,
    wear: Any = None,
    **kw: Any,
) -> Part:
    u = np.unique(np.r_[np.linspace(-1.0, 1.0, n), -1.0 + 0.06 / length, 1.0 - 0.06 / length])
    sec_pts, wear_s = chamfer(sec, 0.012, 0.06) if wear is None else (np.asarray(sec, dtype=float), wear)
    loops, w_rows = [], []
    for i, t in enumerate(u):
        q_pts = sec_pts.copy()
        is_end = i in (0, len(u) - 1)
        if is_end:
            q_pts = q_pts.mean(0) + (q_pts - q_pts.mean(0)) * 0.96
        loops.append(
            np.c_[
                t * length / 2.0 + np.sign(t) * slant * np.abs(t) ** 8 * (q_pts[:, 1] - sec_pts[:, 1].min()),
                q_pts[:, 0],
                q_pts[:, 1] + rise * abs(float(t)) ** p,
            ]
        )
        w_rows.append(np.maximum(wear_s, 1.0 if is_end or i in (1, len(u) - 2) else 0.0))
    kw.setdefault("w", 0.5)
    return loft(loops, np.array(w_rows), **kw)


def rope(
    path_pts: Any,
    radius: Any,
    lobes: int = 3,
    pitch: float = 0.42,
    around: int = 24,
    rnd: float = 0.5,
    side: Sequence[float] = (0.0, 1.0, 0.0),
    col: Any = STRAW,
) -> Part:
    pts = np.asarray(path_pts, dtype=float)
    n = len(pts)
    rad = np.broadcast_to(radius, n)
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    side_v = np.asarray(side, dtype=float)
    ax_a = side_v - tang * (tang @ side_v)[:, None]
    ax_a /= np.linalg.norm(ax_a, axis=1, keepdims=True) + 1e-12
    ax_b = np.cross(tang, ax_a)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    ang = TAU * np.arange(around) / around
    lobe_f = np.abs(np.cos(lobes / 2.0 * (ang[None] - TAU * arc[:, None] / pitch))) ** 0.55
    r_eff = rad[:, None] * (0.66 + 0.36 * lobe_f)
    loops = (
        pts[:, None]
        + (ax_a[:, None] * np.cos(ang)[None, :, None] + ax_b[:, None] * np.sin(ang)[None, :, None])
        * r_eff[..., None]
    )
    return loft(
        loops,
        np.clip(lobe_f * 1.2 - 0.2, 0.0, 1.0),
        mat=ROPE,
        col=col,
        rnd=rnd,
        w=np.r_[np.repeat(arc, around), 0.0, arc[-1]],
        crease=70.0,
    )


def shide(length: float = 0.44, width: float = 0.15, folds: int = 4, col: Any = WHITE) -> list[Part]:
    h = length / folds
    lean = math.atan2(0.40 * width * (folds - 1), length) * 0.8
    ca, sa = math.cos(lean), math.sin(lean)
    out: list[Part] = []
    for i in range(folds):
        x, z, d = 0.40 * width * i, -i * h, 0.014 * ((-1) ** i)
        q = np.array(
            [
                [[x - width / 2.0, 0.0, z + 0.10 * h], [x + width / 2.0, d, z + (0.42 * h if i else 0.1 * h)]],
                [[x - width / 2.0, d, z - h * 1.06], [x + width / 2.0, 0.0, z - h * 0.74]],
            ]
        )
        q = np.stack(
            [
                q[..., 0] * ca + q[..., 2] * sa,
                q[..., 1] - 0.03 * (q[..., 2] / length) ** 2,
                q[..., 2] * ca - q[..., 0] * sa,
            ],
            -1,
        )
        out.append(
            sheet(
                q,
                mat=SHIDE,
                col=np.asarray(col) * (1.0 if i % 2 else 0.90),
                rnd=0.3 + 0.1 * i,
                double=True,
                crease=10.0,
            )
        )
    return out


def torii(
    rng: np.random.Generator,
    height: float = 5.2,
    span: float = 4.2,
    radius: float = 0.2,
    lean: float = 0.028,
    red: Any = VERMILION,
    black: Any = BLACK,
    rope_r: float = 0.125,
    rope_sag: float = 0.36,
    shide_at: Sequence[float] = (-1.55, -0.85, 0.85, 1.55),
    plaque: bool = True,
) -> list[Part]:
    h_val = height
    k = h_val / 5.2
    out: list[Part] = []
    zn, zs = 3.95 * k, 4.50 * k
    for sx in (-1, 1):
        z_arr = np.linspace(-0.05, zs + 0.06, 22)
        ang = TAU * np.arange(30) / 30
        circ = np.c_[np.cos(ang), np.sin(ang)]
        rnd_v = float(rng.random())
        out.append(
            loft(
                [
                    np.c_[
                        sx * (span / 2.0 + lean * (zs - t)) + circ[:, 0] * radius * (1.05 - 0.11 * t / h_val),
                        circ[:, 1] * radius * (1.05 - 0.11 * t / h_val),
                        np.full(30, t),
                    ]
                    for t in z_arr
                ],
                mat=RED,
                col=red,
                rnd=rnd_v,
                w=0.0,
                crease=50.0,
            )
        )
        base_p = turned(
            0,
            [(0.50, -0.36), (0.50, 0.01), (0.485, 0.055, 1), (0.36, 0.115), (0.18, 0.13)],
            k,
            mat=STONE,
            col=GREY,
            rnd=float(rng.random()),
            round_=32,
        )
        out += place([base_p], (sx * (span / 2.0 + lean * zs), 0.0, 0.0))
    n_span = span / 2.0 + 0.78 * k
    out.append(
        bar(
            (-n_span, 0.0, zn),
            (n_span, 0.0, zn),
            0.17 * k,
            0.28 * k,
            0.014,
            mat=RED,
            col=red,
            rnd=float(rng.random()),
        )
    )
    out.append(
        bar(
            (0.0, 0.0, zn + 0.13 * k),
            (0.0, 0.0, zs + 0.03),
            0.20,
            0.24,
            0.012,
            mat=RED,
            col=red,
            rnd=float(rng.random()),
        )
    )
    len_s = span + 2.0 * 1.12 * k
    out.append(
        arch(
            len_s,
            rect(0.27 * k, 0.30 * k) + [0.0, zs + 0.15 * k],
            0.13 * k,
            0.22,
            mat=RED,
            col=red,
            rnd=float(rng.random()),
        )
    )
    d = 0.40 * k
    z_top = zs + 0.30 * k
    sec = np.array(
        [
            [d / 2.0, z_top],
            [d / 2.0 + 0.03, z_top + 0.19 * k],
            [0.0, z_top + 0.25 * k],
            [-d / 2.0 - 0.03, z_top + 0.19 * k],
            [-d / 2.0, z_top],
        ]
    )
    len_k = span + 2.0 * 1.36 * k
    out.append(arch(len_k, sec, 0.20 * k, 0.26, mat=RED, col=red, rnd=float(rng.random())))
    d2 = 0.50 * k
    z_cap = z_top + 0.17 * k
    sec_cap = np.array(
        [
            [d2 / 2.0, z_cap],
            [d2 / 2.0 + 0.03, z_cap + 0.055 * k],
            [0.05, z_cap + 0.155 * k],
            [-0.05, z_cap + 0.155 * k],
            [-d2 / 2.0 - 0.03, z_cap + 0.055 * k],
            [-d2 / 2.0, z_cap],
        ]
    )
    out.append(arch(len_k + 0.16 * k, sec_cap, 0.215 * k, 0.28, mat=TILE, col=black, rnd=float(rng.random())))
    if plaque:
        pl = [
            bar(
                (0.0, 0.0, -0.36),
                (0.0, 0.0, 0.36),
                0.50,
                0.05,
                0.008,
                up=(0.0, 1.0, 0.0),
                mat=TILE,
                col=(0.012, 0.012, 0.02),
                rnd=0.3,
            )
        ]
        out += place(pl, (0.0, -0.27 * k, zs - 0.10 * k), 0.0, (13.0, 0.0), k)
    if rope_r:
        rr, rs = rope_r * k, rope_sag * k
        sh_xs = [q * (span / 4.2) for q in shide_at]
        x = np.linspace(-1.0, 1.0, 140)
        hx = span / 2.0 - 0.02
        y = -(0.085 * k + rr * 0.98)
        r_path = np.c_[x * hx, y - 0.03 * (1.0 - x**2), zn + 0.30 * k - rs * (1.0 - np.abs(x) ** 2.1)]
        out.append(
            rope(r_path, rr * (0.52 + 0.52 * np.cos(x * math.pi / 2.0) ** 0.8), pitch=0.46, rnd=float(rng.random()))
        )
        for x0 in sh_xs:
            u = x0 / hx
            z_s = zn + 0.30 * k - rs * (1.0 - abs(u) ** 2.1)
            ry = rr * (0.52 + 0.52 * math.cos(u * math.pi / 2.0) ** 0.8)
            out += place(
                shide(0.46, 0.17, 4),
                (x0, y - ry * 0.55, z_s - ry * 0.72),
                float(rng.uniform(-16.0, 16.0)),
                (float(rng.uniform(-5.0, 4.0)), float(rng.uniform(-4.0, 4.0))),
                k,
            )
    return out


def block(
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, c: float = 0.018, s: float = 0.07, **kw: Any
) -> Part:
    sec, wear = chamfer([[x1, y0], [x1, y1], [x0, y1], [x0, y0]], c, s)
    mid = sec.mean(0)
    inner = mid + (sec - mid) * (1.0 - 2.0 * c / np.maximum(np.ptp(sec, axis=0), 1e-6))
    core = mid + (sec - mid) * (1.0 - 2.0 * s / np.ptp(sec, axis=0).clip(4.0 * s))
    rows = [
        (sec, z0, wear),
        (sec, z1 - c - min(s, (z1 - z0) * 0.4), wear),
        (sec, z1 - c, np.ones(len(sec))),
        (inner, z1, np.ones(len(sec))),
        (core, z1, np.zeros(len(sec))),
    ]
    return loft(
        [np.c_[q, np.full(len(q), z_v)] for q, z_v, _ in rows],
        np.array([w for *_, w in rows]),
        mat=kw.pop("mat", STONE),
        **kw,
    )


def steps(
    rng: np.random.Generator,
    width: float = 6.0,
    count: int = 9,
    rise: float = 0.19,
    run: float = 0.40,
    bottom: float = -0.36,
    curb: float = 0.42,
    col: Any = GREY,
) -> list[Part]:
    out: list[Part] = []
    for i in range(count):
        x = -width / 2.0
        z1 = (i + 1) * rise
        while x < width / 2.0 - 0.05:
            w = min(float(rng.uniform(0.9, 2.1)), width / 2.0 - x)
            if width / 2.0 - x - w < 0.5:
                w = width / 2.0 - x
            d = rng.normal(size=2) * 0.007
            out.append(
                block(
                    x + 0.006,
                    i * run + float(d[0]),
                    z1 - rise - 0.1 if i else bottom,
                    x + w - 0.006,
                    i * run + run + 0.10,
                    z1 + float(d[1]),
                    0.016,
                    0.06,
                    col=np.asarray(col) * (1.0 + 0.14 * float(rng.uniform(-1.0, 1.0))),
                    rnd=float(rng.random()),
                )
            )
            x += w
    span_l, span_z = count * run, count * rise
    for sx in (-1, 1):
        cx = sx * (width / 2.0 + curb / 2.0 + 0.01)
        out.append(
            bar(
                (cx, -0.12, 0.17),
                (cx, span_l - 0.12, span_z + 0.17),
                curb,
                0.36,
                0.022,
                0.07,
                mat=STONE,
                col=col,
                rnd=float(rng.random()),
            )
        )
    return out


def wall(
    rng: np.random.Generator,
    a: Sequence[float] = (-10.0, 0.0),
    b: Sequence[float] = (0.0, 0.0),
    z: Sequence[float] = (0.0, 1.7),
    size: Sequence[float] = (0.45, 1.0),
    rows: int = 4,
    thick: float = 0.4,
    cap: float = 0.14,
    col: Any = GREY,
) -> list[Part]:
    pa, pb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    span = float(np.linalg.norm(pb - pa))
    yaw = math.degrees(math.atan2(float(pb[0] - pa[0]), float(pb[1] - pa[1])))
    out: list[Part] = []
    heights = np.r_[0.0, np.cumsum(rng.uniform(0.8, 1.2, rows))]
    heights = z[0] + heights / heights[-1] * (z[1] - cap - z[0])
    for i in range(rows):
        x = -float(rng.uniform(0.0, 0.4))
        while x < span:
            w = float(rng.uniform(float(size[0]), float(size[1])))
            x0, x1 = max(x, 0.0), min(x + w, span)
            x += w
            if x1 - x0 < 0.12:
                continue
            d = float(rng.uniform(-0.045, 0.03))
            mid_z = float((heights[i] + heights[i + 1]) / 2.0)
            q = bar(
                (x0 + 0.008, d + thick / 2.0, mid_z),
                (x1 - 0.008, d + thick / 2.0, mid_z),
                thick,
                float(heights[i + 1] - heights[i] - 0.014),
                0.035,
                0.10,
                mat=STONE,
                col=np.asarray(col) * (1.0 + 0.18 * float(rng.uniform(-1.0, 1.0))),
                rnd=float(rng.random()),
            )
            out.append(q)
    out.append(
        block(
            0.006,
            -0.09,
            z[1] - cap,
            span - 0.006,
            thick + 0.05,
            z[1],
            0.022,
            0.07,
            col=col,
            rnd=float(rng.random()),
        )
    )
    return place(out, (float(pa[0]), float(pa[1]), 0.0), yaw)


def fence(
    rng: np.random.Generator,
    a: Sequence[float] = (0.0, 0.0, 0.0),
    b: Sequence[float] = (4.0, 0.0, 0.0),
    height: float = 0.8,
    step: float = 1.5,
    red: Any = VERMILION,
    black: Any = BLACK,
) -> list[Part]:
    pa, pb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = max(1, int(round(float(np.linalg.norm(pb - pa)) / step)))
    out: list[Part] = []
    for i in range(n + 1):
        pt = pa + (pb - pa) * (i / n)
        out.append(bar(pt, pt + [0.0, 0.0, height], 0.11, 0.11, 0.01, mat=RED, col=red, rnd=float(rng.random())))
        cap_p = turned(4, [(0.05, 0.0), (0.105, 0.004, 1), (0.105, 0.03, 1), (0.05, 0.05)], mat=TILE, col=black)
        out += place([cap_p], pt + [0.0, 0.0, height])
    for h_frac, w_bar in ((0.42, 0.07), (0.80, 0.085)):
        out.append(
            bar(
                pa + [0.0, 0.0, height * h_frac],
                pb + [0.0, 0.0, height * h_frac],
                0.06,
                w_bar,
                0.008,
                mat=RED,
                col=red,
                rnd=float(rng.random()),
            )
        )
    return out


def roof(
    ridge_w: float = 3.4,
    eave: float = 6.2,
    depth: float = 4.4,
    z_eave: float = 2.5,
    z_ridge: float = 5.0,
    lift: float = 0.35,
    rib: float = 0.34,
    skirt: float = 0.52,
    col: Any = (0.030, 0.032, 0.042),
    slope: float = 0.55,
) -> list[Part]:
    h_val = z_ridge - z_eave
    v = np.unique(np.r_[np.linspace(0.0, 1.0, 11), skirt])
    w = np.where(
        v <= skirt, ridge_w, ridge_w + (eave - ridge_w) * np.clip((v - skirt) / (1.0 - skirt), 0.0, 1.0) ** 0.9
    )
    yv = depth * v
    zv = z_ridge - h_val * (slope * (1.0 - (1.0 - v) ** 2) + (1.0 - slope) * v)
    m = int(2 * eave / rib) * 2 + 1
    u = np.linspace(-1.0, 1.0, m)
    out: list[Part] = []
    for s_dir in (-1, 1):
        xx = u[None] * w[:, None]
        zz = zv[:, None] + lift * np.abs(xx / eave) ** 4 * v[:, None] ** 3
        q = sheet(
            np.stack([xx, s_dir * np.repeat(yv[:, None], m, 1), zz], -1),
            mat=TILE,
            col=col,
            w=1.0,
            rnd=0.4,
            crease=60.0,
        )
        if s_dir > 0:
            q.F = q.F[:, ::-1].copy()
        out.append(q)
    k = v >= skirt - 1e-9
    for s_dir in (-1, 1):
        mm = int(2 * depth / rib) * 2 + 1
        t = np.linspace(-1.0, 1.0, mm)
        yy = t[None] * yv[k][:, None]
        zz = zv[k][:, None] + lift * np.abs(t[None]) ** 4 * v[k][:, None] ** 3
        q = sheet(
            np.stack([s_dir * np.repeat(w[k][:, None], mm, 1), yy, zz], -1),
            mat=TILE,
            col=col,
            w=0.5,
            rnd=0.5,
            crease=60.0,
        )
        if s_dir < 0:
            q.F = q.F[:, ::-1].copy()
        out.append(q)
    out.append(
        bar(
            (-ridge_w - 0.12, 0.0, z_ridge + 0.12),
            (ridge_w + 0.12, 0.0, z_ridge + 0.12),
            0.34,
            0.42,
            0.03,
            mat=TILE,
            col=col,
        )
    )
    return out


def hall(
    rng: np.random.Generator,
    width: float = 10.0,
    depth: float = 6.0,
    floor: float = 0.5,
    wall_h: float = 2.0,
    roof_h: float = 2.2,
    wing: float = 6.0,
    wing_depth: float = 3.4,
    glow: Sequence[float] = (0.0, 0.06, 0.06, 0.0),
    wing_glow: Any = (0.35, 1.0, 1.0),
    red: Any = VERMILION,
    dormer: bool = True,
) -> list[Part]:
    out: list[Part] = []
    half_w = width / 2.0
    n_bays = 7
    xs = np.linspace(-half_w, half_w, n_bays + 1)
    z0, z1 = floor, floor + wall_h
    out.append(block(-half_w - 1.0, -1.5, -0.4, half_w + 1.0, depth + 0.8, floor - 0.12, 0.03, 0.1, col=GREY))
    for i in range(n_bays):
        g_val = float(glow[min(abs(i - n_bays // 2), len(glow) - 1)])
        out.extend(
            panel(
                (float(xs[i] + 0.1), 0.0),
                (float(xs[i + 1] - 0.1), 0.0),
                z0,
                z1,
                side=0.07,
                low=0.26,
                high=0.16,
                depth=0.06,
                bars=(4, 3),
                bar_w=0.028,
                glow=g_val,
                frame=(WOOD, np.asarray(BARE) * 0.7),
                lattice=(WOOD, np.asarray(BARE) * 0.35),
                rnd=float(rng.random()),
                grid=4,
            )
        )
    out += place(
        roof(half_w * 0.62, half_w + 1.5, depth / 2.0 + 2.0, z1 + 0.30, z1 + 0.30 + roof_h, 0.34),
        (0.0, depth / 2.0, 0.0),
    )
    if dormer:
        zr = z1 + 0.30 + roof_h * 0.70
        out.append(bar((0.0, -1.42, zr + 0.05), (0.0, 1.0, zr + 0.15), 0.20, 0.18, 0.02, mat=TILE, col=BLACK))
    if wing:
        for s_dir in (-1, 1):
            wg = wing_glow[(s_dir + 1) // 2] if np.ndim(wing_glow[0]) else wing_glow
            xa, xb = half_w + 0.35, half_w + 0.35 + wing
            x_wing = np.linspace(xa, xb, len(wg) + 1)
            yw = depth * 0.5 - wing_depth / 2.0
            zt = z1 - 0.25
            for i, g_w in enumerate(wg):
                p0, p1 = sorted((s_dir * float(x_wing[i] + 0.1), s_dir * float(x_wing[i + 1] - 0.1)))
                out.extend(
                    panel((p0, yw), (p1, yw), z0 - 0.1, zt, bars=(4, 2), glow=float(g_w), rnd=float(rng.random()))
                )
            out += place(
                roof(
                    wing / 2.0 + 0.05,
                    wing / 2.0 + 0.7,
                    wing_depth / 2.0 + 0.9,
                    zt + 0.12,
                    zt + 0.12 + 1.15,
                    0.20,
                    skirt=0.60,
                ),
                (s_dir * (xa + xb) / 2.0, yw + wing_depth / 2.0, 0.0),
            )
    return out


def cedar(
    rng: np.random.Generator,
    height: float = 16.0,
    bare: float = 0.16,
    reach: float = 3.2,
    taper: float = 0.8,
    droop: float = 0.5,
    whorls: int = 18,
    arms: int = 7,
    gap: float = 0.10,
    bend: float = 0.3,
    hang: float = 0.5,
    tuft: float = 0.30,
    fine: float = 1.0,
    col: Any = (0.020, 0.042, 0.030),
    bark: Any = (0.075, 0.050, 0.038),
    bites: int = 2,
) -> list[Part]:
    h_val = height
    ns = max(3, int(round(6 * fine)))
    wh = max(6, int(round(whorls * (0.55 + 0.45 * fine))))
    z = np.linspace(-0.6, h_val * 0.985, 10)
    q = np.clip(z / h_val, 0.0, 1.0)
    a0 = float(rng.uniform(0.0, TAU))
    ax = np.c_[math.cos(a0) * bend * q**1.7, math.sin(a0) * bend * q**1.7]
    rad = h_val * 0.0155 * (1.0 - q) ** 0.8 + 0.02 + 0.12 * np.exp(-np.maximum(z, 0.0) * 1.6)
    ang = TAU * np.arange(8) / 8
    trunk = loft(
        [
            np.c_[ax[i, 0] + np.cos(ang) * rad[i], ax[i, 1] + np.sin(ang) * rad[i], np.full(8, z[i])]
            for i in range(len(z))
        ],
        mat=CEDAR,
        col=bark,
        rnd=float(rng.random()),
        w=1.0,
        crease=70.0,
    )
    lv = np.repeat(np.arange(wh), arms)
    n = len(lv)
    f = np.clip((lv + rng.uniform(-0.5, 0.5, n)) / max(wh - 1, 1), 0.0, 1.0)
    phi = np.arange(n) * 2.39996 + rng.uniform(-0.5, 0.5, n)
    keep = rng.random(n) > gap
    for _ in range(bites):
        c_ang, h_b = float(rng.uniform(0.0, TAU)), float(rng.uniform(0.05, 0.75))
        keep &= ~((np.abs((phi - c_ang + math.pi) % TAU - math.pi) < 0.6) & (np.abs(f - h_b) < 0.06))
    f, phi = f[keep], phi[keep]
    n = len(f)
    if n == 0:
        return [trunk]
    br_l = reach * ((1.0 - f) ** taper * rng.uniform(0.65, 1.15, n)) + 0.18
    zh = h_val * (bare + (0.985 - bare) * f)
    dr = droop * rng.uniform(0.7, 1.3, n)
    cen = np.stack([np.interp(zh, z, ax[:, k]) for k in (0, 1)], -1)
    u = np.c_[np.cos(phi), np.sin(phi), np.zeros(n)]
    v = np.c_[-np.sin(phi), np.cos(phi), np.zeros(n)]
    up = np.array([0.0, 0.0, 1.0])
    base = np.c_[cen, zh]
    t = np.broadcast_to((np.arange(ns) + 0.55) / ns, (n, ns))
    wide = tuft * (br_l[:, None] + 0.25) * 0.9
    spine = (
        base[:, None]
        + u[:, None] * (br_l[:, None] * t)[..., None]
        + up * (br_l[:, None] * (0.18 * t - dr[:, None] * t**2))[..., None]
    )
    v_cards = np.stack(
        [
            spine - u[:, None] * 0.12,
            spine + u[:, None] * 0.12,
            spine + v[:, None] * wide[..., None] - up * (wide * (0.3 + 0.4 * hang))[..., None],
            spine - v[:, None] * wide[..., None] - up * (wide * (0.3 + 0.4 * hang))[..., None],
        ],
        2,
    ).reshape(-1, 3)
    idx_base = (np.arange(n * ns) * 4)[:, None]
    faces = np.concatenate([idx_base + [0, 1, 2], idx_base + [0, 3, 1]]).reshape(-1, 3)
    nrm = v_cards - np.repeat(np.c_[cen, zh - 0.25 * br_l], ns * 4, 0)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    foliage = Part(
        v_cards, faces, mat=CEDAR, col=col, rnd=np.repeat(rng.random(n), ns * 4), w=0.0, double=True, N=nrm
    )
    foliage.U[:, 0] = np.tile(np.repeat((np.arange(ns) + 1) / ns, 4), n)
    return [trunk, foliage]


def ridge(
    rng: np.random.Generator,
    radius: float = 70.0,
    height: float = 12.0,
    base: float = -2.0,
    rough: float = 0.5,
    n: int = 240,
    rows: int = 6,
    arc: Sequence[float] = (0.0, 360.0),
    dip: Sequence[float] | None = None,
    col: Any = (0.030, 0.036, 0.060),
) -> list[Part]:
    ang = np.radians(np.linspace(arc[0], arc[1], n))
    pts2 = np.c_[np.sin(ang), np.cos(ang)] * 3.1
    h = 0.5 + 0.5 * fbm(pts2, 1.0, 5, int(rng.integers(1_000_000)), rough)
    h = height * (0.30 + 0.9 * h**1.3)
    if dip:
        d = np.clip(np.abs((np.degrees(ang) - dip[0] + 180.0) % 360.0 - 180.0) / dip[1], 0.0, 1.0)
        h *= dip[2] + (1.0 - dip[2]) * d * d * (3.0 - 2.0 * d)
    v = np.linspace(0.0, 1.0, rows)
    rad = radius * (1.0 + 0.30 * v[:, None])
    zz = base + h[None] * v[:, None] ** 1.1
    return [
        sheet(
            np.stack([np.sin(ang)[None] * rad, np.cos(ang)[None] * rad, zz], -1),
            mat=ROCK,
            col=col,
            rnd=0.5,
            double=True,
            crease=70.0,
            cast=False,
        )
    ]


def land(
    x: Any,
    y: Any,
    shore: Sequence[float] = (13.4, 15.2),
    depth: float = -0.36,
    bank: float = 0.22,
    hill: float = 0.055,
    rough: float = 0.9,
    flat: Sequence[Sequence[float]] = (),
) -> np.ndarray:
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rad = np.hypot(xa, ya)
    pts = np.c_[xa.ravel(), ya.ravel()]
    w = fbm(pts, 0.55, 3, 71).reshape(rad.shape)
    t = np.clip((rad + 0.7 * w - shore[0]) / max(shore[1] - shore[0], 1e-6), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    z = (
        depth
        + (bank - depth) * t
        + t * np.maximum(0.0, rad - shore[1]) * hill
        + t * rough * 0.5 * fbm(pts, 0.13, 4, 72).reshape(rad.shape) * np.clip((rad - shore[1]) / 6.0, 0.0, 1.0)
        + 0.035 * fbm(pts, 1.7, 3, 73).reshape(rad.shape)
    )
    for x0, y0, x1, y1, h_f, b_f in flat:
        d = np.maximum(np.maximum(x0 - xa, xa - x1), np.maximum(y0 - ya, ya - y1))
        k = np.clip(1.0 - d / max(b_f, 1e-6), 0.0, 1.0)
        z = z + (h_f - z) * k * k * (3.0 - 2.0 * k)
    return z


def ground(
    rng: np.random.Generator,
    reach: float = 52.0,
    na: int = 120,
    nr: int = 56,
    col: Any = (0.055, 0.050, 0.048),
    **kw: Any,
) -> list[Part]:
    _ = rng
    rad = np.r_[
        0.0, np.linspace(0.6, 17.0, nr // 2), 17.0 * (reach / 17.0) ** np.linspace(0.0, 1.0, nr - nr // 2)[1:]
    ]
    ang = np.linspace(0.0, TAU, na + 1)
    xx, yy = rad[:, None] * np.cos(ang), rad[:, None] * np.sin(ang)
    zz = land(xx, yy, **kw)
    q = sheet(np.stack([xx, yy, zz], -1), mat=ROCK, crease=80.0, rnd=0.5, cast=False)
    q.C = (
        np.asarray(col, dtype=float)[None] * (1.0 + 0.35 * fbm(np.c_[xx.ravel(), yy.ravel()], 0.6, 3, 77))[:, None]
    )
    n_z = np.cross(q.P[q.F[:, 1]] - q.P[q.F[:, 0]], q.P[q.F[:, 2]] - q.P[q.F[:, 0]])[:, 2]
    if float(n_z.sum()) < 0.0:
        q.F = q.F[:, ::-1].copy()
    return [q]


_ICO_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def ico(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n in _ICO_CACHE:
        return _ICO_CACHE[n]
    if n == 0:
        g = (1.0 + 5.0**0.5) / 2.0
        pts = np.array(
            [
                [-1, g, 0],
                [1, g, 0],
                [-1, -g, 0],
                [1, -g, 0],
                [0, -1, g],
                [0, 1, g],
                [0, -1, -g],
                [0, 1, -g],
                [g, 0, -1],
                [g, 0, 1],
                [-g, 0, -1],
                [-g, 0, 1],
            ],
            dtype=float,
        )
        pts /= np.linalg.norm(pts[0])
        faces = np.array(
            [
                [0, 11, 5],
                [0, 5, 1],
                [0, 1, 7],
                [0, 7, 10],
                [0, 10, 11],
                [1, 5, 9],
                [5, 11, 4],
                [11, 10, 2],
                [10, 7, 6],
                [7, 1, 8],
                [3, 9, 4],
                [3, 4, 2],
                [3, 2, 6],
                [3, 6, 8],
                [3, 8, 9],
                [4, 9, 5],
                [2, 4, 11],
                [6, 2, 10],
                [8, 6, 7],
                [9, 8, 1],
            ]
        )
    else:
        pts0, faces0 = ico(n - 1)
        edges = np.sort(np.concatenate([faces0[:, [0, 1]], faces0[:, [1, 2]], faces0[:, [2, 0]]]), 1)
        uniq_e, inv = np.unique(edges, axis=0, return_inverse=True)
        mid = pts0[uniq_e].sum(1)
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        m_ix = inv.reshape(3, -1).T + len(pts0)
        pts = np.concatenate([pts0, mid])
        faces = np.concatenate(
            [
                np.c_[faces0[:, 0], m_ix[:, 0], m_ix[:, 2]],
                np.c_[faces0[:, 1], m_ix[:, 1], m_ix[:, 0]],
                np.c_[faces0[:, 2], m_ix[:, 2], m_ix[:, 1]],
                m_ix,
            ]
        )
    _ICO_CACHE[n] = (pts, faces)
    return pts, faces


def rock(
    rng: np.random.Generator,
    size: Sequence[float] = (0.5, 0.4, 0.3),
    detail: int = 2,
    cuts: int = 9,
    rough: float = 0.10,
    mat: int = ROCK,
    col: Any = (0.15, 0.15, 0.165),
    crease: float = 28.0,
) -> list[Part]:
    pts0, faces = ico(detail)
    pts = pts0.copy()
    sd = int(rng.integers(1_000_000))
    for _ in range(cuts):
        nrm = rng.normal(size=3)
        nrm /= max(float(np.linalg.norm(nrm)), 1e-12)
        d = float(rng.uniform(0.52, 0.88))
        pts -= np.maximum(pts @ nrm - d, 0.0)[:, None] * nrm
    pts *= (1.0 + rough * fbm(pts + sd % 97, 2.3, 4, sd, 0.55))[:, None]
    q = Part(
        pts * np.asarray(size, dtype=float),
        faces,
        mat=mat,
        col=np.asarray(col) * (1.0 + 0.15 * float(rng.uniform(-1.0, 1.0))),
        rnd=float(rng.random()),
        crease=crease,
    )
    q.U[:, 0] = np.clip((np.linalg.norm(pts, axis=1) - 0.80) * 4.0, 0.0, 1.0)
    return [q]


def leaf(rng: np.random.Generator, size: float = 0.07, col: Any = None, curl: float = 0.22) -> list[Part]:
    if col is None:
        t = float(rng.random())
        col = np.array([0.50, 0.020, 0.012]) * (1.0 - t) + np.array([0.62, 0.105, 0.012]) * t
    an = np.radians([-128, -80, -39, 0, 39, 80, 128]) + rng.normal(size=7) * 0.05
    le = np.array([0.40, 0.70, 0.92, 1.0, 0.92, 0.70, 0.40]) * (1.0 + 0.08 * rng.normal(size=7))
    pts_polar: list[tuple[float, float]] = [(0.0, 0.0)]
    w_list: list[float] = [0.0]
    for i in range(7):
        for da, f_l, v_w in ((-0.20, 0.55, 1.0), (0.0, 1.0, 0.0), (0.20, 0.55, 1.0)):
            pts_polar.append((float(an[i] + da), float(le[i] * f_l)))
            w_list.append(v_w)
        if i < 6:
            pts_polar.append((float((an[i] + an[i + 1]) / 2.0), float(0.37 * min(le[i], le[i + 1]) + 0.03)))
            w_list.append(1.0)
    arr = np.array(pts_polar)
    n = len(arr)
    faces = [[0, i, i + 1] for i in range(1, n - 1)]
    xx, yy = np.sin(arr[:, 0]) * arr[:, 1], np.cos(arr[:, 0]) * arr[:, 1]
    zz = curl * (xx * xx + yy * yy) * 0.6
    pts = np.c_[xx, yy, zz] * (size / 2.0)
    q = Part(pts, faces, mat=MAPLE, col=col, rnd=float(rng.random()), w=np.array(w_list), double=True, crease=75.0)
    q.U[:, 0] = arr[:, 1]
    return [q]


def post(
    rng: np.random.Generator,
    height: float = 1.6,
    wide: float = 0.26,
    broken: float = 0.0,
    col: Any = GREY,
) -> list[Part]:
    sec, wear = chamfer(rect(wide, wide), 0.018, 0.06)
    z = np.r_[-0.35, np.linspace(0.0, height, 7)]
    loops = [np.c_[sec * (1.0 - 0.05 * max(float(v), 0.0) / height), np.full(len(sec), v)] for v in z]
    w_rows = [wear] * len(z)
    if broken > 0.0:
        top_l = loops[-1].copy()
        top_l[:, 2] += (
            broken * fbm(np.c_[top_l[:, :2], np.zeros(len(top_l))], 9.0, 2, int(rng.integers(1_000_000)))
            - broken * 0.4
        )
        loops[-1] = top_l
        w_rows[-1] = np.ones(len(sec))
    else:
        loops.append(np.c_[sec * 0.30, np.full(len(sec), height + wide * 0.34)])
        w_rows.append(np.full(len(sec), 0.5))
    return [loft(loops, np.array(w_rows), mat=STONE, col=col, rnd=float(rng.random()), crease=32.0)]


def grass(
    rng: np.random.Generator,
    height: float = 0.3,
    blades: int = 16,
    spread: float = 0.07,
    col: Any = (0.040, 0.062, 0.026),
) -> list[Part]:
    ang = rng.uniform(0.0, TAU, blades)
    rad = spread * np.sqrt(rng.random(blades))
    base = np.c_[rad * np.cos(ang), rad * np.sin(ang), np.full(blades, -0.04)]
    u = np.c_[np.cos(ang), np.sin(ang), np.zeros(blades)]
    v = np.c_[-u[:, 1], u[:, 0], np.zeros(blades)]
    h = height * rng.uniform(0.5, 1.15, blades)
    pts = np.stack(
        [base - v * 0.004, base + v * 0.004, base + u * (0.3 * h[:, None]) + np.c_[np.zeros((blades, 2)), h]], 1
    ).reshape(-1, 3)
    faces = (np.arange(blades)[:, None] * 3 + [0, 1, 2]).astype(np.int64)
    nrm = np.repeat(u * 0.55 + np.array([0.0, 0.0, 0.83]), 3, 0)
    g = Part(pts, faces, mat=CEDAR, col=col, w=0.0, rnd=np.repeat(rng.random(blades), 3), double=True, N=nrm)
    g.U[:, 0] = np.tile([0.0, 0.0, 1.0], blades)
    return [g]


def path(
    rng: np.random.Generator,
    width: float = 3.0,
    length: float = 12.0,
    row: Sequence[float] = (0.7, 1.2),
    top: float = 0.04,
    col: Any = GREY,
) -> list[Part]:
    y = 0.0
    out: list[Part] = []
    while y < length:
        d = float(rng.uniform(float(row[0]), float(row[1])))
        c = float(rng.uniform(-0.25, 0.25)) * width
        for xa, xb in ((-width / 2.0, c), (c, width / 2.0)):
            out.append(
                block(
                    xa + 0.012,
                    y + 0.012,
                    -0.2,
                    xb - 0.012,
                    y + d - 0.012,
                    top + float(rng.normal()) * 0.012,
                    0.018,
                    0.07,
                    col=col,
                    rnd=float(rng.random()),
                )
            )
        y += d
    return out


def canopy(
    rng: np.random.Generator,
    layers: Sequence[Sequence[float]] = (
        (33.8, 32.0, 9.2, 2.2, 0.95),
        (38.5, 40.0, 11.4, 2.5, 0.75),
        (44.0, 50.0, 13.8, 2.9, 0.55),
    ),
    rows: int = 14,
    cols: int = 32,
) -> list[Part]:
    """Stage V2 3-layer curved organic canopy screens (`mat=CANOPY`, wind-sway weights in `U.w`)."""
    _ = rng
    out: list[Part] = []
    for li, (yd, wx, hz, zb, sw) in enumerate(layers):
        u = np.linspace(0.01, 0.99, cols)
        v = np.linspace(0.99, 0.01, rows)
        uu, vv = np.meshgrid(u, v)
        ang = (uu - 0.5) * 1.26
        px = np.sin(ang) * (wx * 0.56)
        py = yd + (1.0 - np.cos(ang)) * 3.4 + 0.32 * np.sin(uu * 9.0 + li * 1.7)
        pz = zb + (1.0 - vv) * hz
        q = sheet(np.stack([px, py, pz], -1), mat=CANOPY, col=(1.0, 1.0, 1.0), double=True, cast=False, crease=85.0)
        dc = np.array([0.0, yd + 2.2, 2.5])
        nd = q.P - dc
        nd /= np.maximum(np.linalg.norm(nd, axis=1, keepdims=True), 1e-9)
        fn = np.array([0.0, -1.0, 0.15])
        fn /= np.linalg.norm(fn)
        nrm = 0.78 * nd + 0.22 * fn
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        q.N = nrm
        q.U[:, 0] = uu.ravel()
        q.U[:, 1] = vv.ravel()
        q.U[:, 2] = 1.0
        q.U[:, 3] = sw * (0.25 + 0.75 * np.clip((q.P[:, 2] - zb) / max(hz, 0.5), 0.0, 1.0))
        out.append(q)
    return out


def maple_tree(
    rng: np.random.Generator,
    height: float = 5.2,
    reach: float = 2.8,
    trunks: int = 3,
    clusters: int = 36,
    leaf_size: float = 0.16,
    lean: float = 0.35,
) -> list[Part]:
    """Stage V2 overarching crimson autumn maple tree framing the sanctuary courtyard."""
    out: list[Part] = []
    a8 = TAU * np.arange(8) / 8
    tips: list[tuple[float, float, float]] = []
    for k in range(trunks):
        ph = float(rng.uniform(-0.5, 0.5)) + (k - (trunks - 1) / 2.0) * 0.62
        h = height * float(rng.uniform(0.78, 1.08))
        r0 = 0.085 * float(rng.uniform(0.8, 1.15))
        t = np.linspace(0.0, 1.0, 8)
        bend = lean * h * t**1.45
        dx = math.sin(ph) * bend + 0.18 * np.sin(3.5 * t + k)
        dy = -math.cos(ph) * bend * 0.85
        z = -0.25 + (h + 0.25) * (t - 0.10 * t**2.4)
        loops = [
            np.c_[
                dx[i] + np.cos(a8) * r0 * (1.0 - 0.78 * t[i]),
                dy[i] + np.sin(a8) * r0 * (1.0 - 0.78 * t[i]),
                np.full(8, z[i]),
            ]
            for i in range(len(t))
        ]
        out.append(loft(loops, mat=WOOD, col=(0.068, 0.044, 0.034), rnd=float(rng.random()), w=0.0, crease=65.0))
        for _ in range(4):
            u = float(rng.uniform(0.42, 0.96))
            bx, by, bz = float(np.interp(u, t, dx)), float(np.interp(u, t, dy)), float(np.interp(u, t, z))
            ba = ph + float(rng.uniform(-1.05, 1.05))
            bl = reach * float(rng.uniform(0.42, 0.95)) * (1.15 - 0.45 * u)
            ex = bx + math.sin(ba) * bl
            ey = by - math.cos(ba) * bl * 0.85
            ez = bz + bl * float(rng.uniform(-0.12, 0.28))
            out.append(
                bar(
                    (bx, by, bz),
                    (ex, ey, ez),
                    0.048,
                    0.048,
                    0.008,
                    grow=(1.0, 0.35),
                    mat=WOOD,
                    col=(0.062, 0.040, 0.032),
                    rnd=float(rng.random()),
                )
            )
            tips.append((ex, ey, ez))
            tips.append(((bx + ex) * 0.5, (by + ey) * 0.5, (bz + ez) * 0.5 + 0.15))
    for _ in range(clusters):
        base_tip = np.array(tips[int(rng.integers(len(tips)))], dtype=float)
        cx, cy, cz = base_tip + rng.normal(size=3) * np.array([0.42, 0.42, 0.24])
        cz = max(float(cz), 1.15)
        for _ in range(4):
            sz = leaf_size * float(rng.uniform(0.72, 1.35))
            out += place(
                leaf(rng, sz, curl=float(rng.uniform(0.12, 0.34))),
                (float(cx + rng.normal() * 0.16), float(cy + rng.normal() * 0.16), float(cz + rng.normal() * 0.11)),
                float(rng.uniform(0.0, 360.0)),
                rng.normal(size=2) * 32.0,
            )
    return out


KINDS: dict[str, Callable[..., list[Part]]] = dict(
    post=post,
    path=path,
    slabs=slabs,
    ring_stones=ring_stones,
    lantern=lantern,
    torii=torii,
    steps=steps,
    wall=wall,
    fence=fence,
    hall=hall,
    cedar=cedar,
    ridge=ridge,
    ground=ground,
    rock=rock,
    canopy=canopy,
    maple_tree=maple_tree,
)
WALK = ("slabs", "ring_stones", "steps")


def finish(parts: Sequence[Part]) -> dict[str, np.ndarray]:
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in "PNCMUF"}
    offset = 0
    for part in parts:
        if not len(part.F):
            continue
        if part.N is None:
            idx, nrm, faces = _split(part.P, part.F, math.cos(math.radians(part.crease)))
            pts = part.P[idx]
            col = part.C[idx]
            uv = part.U[idx]
        else:
            pts, nrm, faces = part.P, part.N, part.F
            col, uv = part.C, part.U
        buckets["P"].append(pts)
        buckets["N"].append(nrm)
        buckets["C"].append(col)
        buckets["M"].append(np.full(len(pts), part.mat))
        buckets["U"].append(uv)
        buckets["F"].append(faces + offset)
        offset += len(pts)
    if not buckets["P"]:
        return {
            "P": np.zeros((0, 3), dtype="f4"),
            "N": np.zeros((0, 3), dtype="f4"),
            "C": np.zeros((0, 3), dtype="f4"),
            "M": np.zeros((0,), dtype="f4"),
            "U": np.zeros((0, 4), dtype="f4"),
            "F": np.zeros((0, 3), dtype="i4"),
        }
    merged = {k: np.concatenate(v) for k, v in buckets.items()}
    merged["N"] = merged["N"] / np.maximum(np.linalg.norm(merged["N"], axis=1, keepdims=True), 1e-12)
    merged["U"][:, :2] = np.clip(merged["U"][:, :2], 0.0, 1.0)
    return {k: v.astype("i4" if k == "F" else "f4") for k, v in merged.items()}


class Ground:
    """Top-down rasterized heightmap for scatter placement and deterministic CPU sky-openness AO."""

    def __init__(self, half: float = 15.0, res: float = 0.025) -> None:
        self.half = float(half)
        self.res = float(res)
        n = int(2.0 * self.half / self.res)
        self.H = np.full((n, n), -9.0, np.float32)

    def add(self, parts: Sequence[Part]) -> None:
        for part in parts:
            _raster(self.H, part.P, part.F, -self.half, -self.half, self.res)

    def at(self, x: float, y: float) -> float:
        i = int((x + self.half) / self.res)
        j = int((y + self.half) / self.res)
        return float(self.H[i, j]) if 0 <= i < len(self.H) and 0 <= j < len(self.H) else -9.0

    def flat(self, x: float, y: float, r: float) -> tuple[float, float]:
        i = int((x + self.half) / self.res)
        j = int((y + self.half) / self.res)
        k = max(1, int(r / self.res))
        patch = self.H[max(0, i - k) : i + k + 1, max(0, j - k) : j + k + 1]
        return (float(patch.max()), float(np.ptp(patch))) if patch.size else (-9.0, 9.0)


def openness_cpu(pts: np.ndarray, nrms: np.ndarray, ground_map: Ground, reach: float = 1.6) -> np.ndarray:
    """Deterministic pure-CPU hemisphere horizon openness estimator in `[0, 1]`."""
    if not len(pts):
        return np.zeros((0,), dtype="f4")
    n = len(pts)
    grid = ground_map.H
    gn = len(grid)
    acc = np.zeros(n, dtype=float)
    w_sum = np.zeros(n, dtype=float)
    az_angles = np.linspace(0.0, TAU, 12, endpoint=False)
    radii = (0.18, 0.55, 1.4, 3.2)
    for az in az_angles:
        dx, dy = math.cos(float(az)), math.sin(float(az))
        max_slope = np.zeros(n, dtype=float)
        for rad in radii:
            gx = ((pts[:, 0] + dx * rad + ground_map.half) / ground_map.res).astype(int)
            gy = ((pts[:, 1] + dy * rad + ground_map.half) / ground_map.res).astype(int)
            inside = (gx >= 0) & (gx < gn) & (gy >= 0) & (gy < gn)
            hz = np.where(inside, grid[np.clip(gx, 0, gn - 1), np.clip(gy, 0, gn - 1)], -9.0)
            slope = np.maximum(0.0, (hz - pts[:, 2]) / rad)
            max_slope = np.maximum(max_slope, slope)
        vis = 1.0 / np.sqrt(1.0 + max_slope * max_slope)
        dir_w = np.maximum(0.05, 0.45 + 0.55 * (nrms[:, 0] * dx + nrms[:, 1] * dy + np.maximum(nrms[:, 2], 0.0)))
        acc += vis * dir_w
        w_sum += dir_w
    up = acc / np.maximum(w_sum, 1e-6)
    down_k = np.clip(-nrms[:, 2] * 0.5 + 0.5, 0.0, 1.0)
    low = np.clip((pts[:, 2] + 0.1) / reach, 0.0, 1.0) * 0.8
    return np.clip(up * (1.0 - down_k) + down_k * np.minimum(low, 0.35 + 0.65 * up), 0.0, 1.0).astype("f4")


def openness_gpu(
    pts: np.ndarray, nrms: np.ndarray, faces: np.ndarray, size: int = 2048, dirs: int = 64
) -> np.ndarray | None:
    """Optional OpenGL 4.3 compute-shader sky openness when hardware `moderngl` is available."""
    gl = try_moderngl()
    if gl is None or not len(pts):
        return None
    try:
        ctx = gl.create_standalone_context(require=430)
    except Exception:
        return None
    try:
        n = len(pts)
        vbo = ctx.buffer(np.asarray(pts, "f4").tobytes())
        ibo = ctx.buffer(np.asarray(faces, "i4").tobytes())
        pr = ctx.program(
            vertex_shader="#version 430\nin vec3 p; uniform mat4 m; void main(){gl_Position=m*vec4(p,1.);}",
            fragment_shader="#version 430\nvoid main(){}",
        )
        vao = ctx.vertex_array(pr, [(vbo, "3f", "p")], ibo)
        tex = ctx.depth_texture((size, size))
        tex.compare_func = "<="
        tex.filter = (gl.LINEAR, gl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        fb = ctx.framebuffer(depth_attachment=tex)
        buf_a = ctx.buffer(np.c_[pts, np.hypot(pts[:, 0], pts[:, 1])].astype("f4").tobytes())
        buf_b = ctx.buffer(np.c_[nrms, np.zeros(n)].astype("f4").tobytes())
        acc = ctx.buffer(reserve=8 * n)
        acc.clear()
        cs = ctx.compute_shader(
            """#version 430
layout(local_size_x=256) in;
layout(std430,binding=0) buffer A{vec4 p[];};
layout(std430,binding=1) buffer B{vec4 nn[];};
layout(std430,binding=2) buffer C{vec2 acc[];};
uniform mat4 m; uniform vec3 d; uniform float r0, r1, bias; uniform sampler2DShadow s; uniform int n;
void main(){
    uint i=gl_GlobalInvocationID.x; if(i>=uint(n)) return;
    float r=p[i].w; if(r<r0||r>=r1) return;
    vec3 N=nn[i].xyz; float c=dot(N,d); if(c<=0.) return;
    vec4 q=m*vec4(p[i].xyz+N*bias+d*bias*.6,1.); vec3 u=q.xyz*.5+.5; float v=1.;
    if(all(greaterThan(u.xy,vec2(0.)))&&all(lessThan(u.xy,vec2(1.)))) v=textureLod(s,u,0.);
    acc[i]+=vec2(c*v,c);
}"""
        )
        buf_a.bind_to_storage_buffer(0)
        buf_b.bind_to_storage_buffer(1)
        acc.bind_to_storage_buffer(2)
        for r0, r1, rad in ((0.0, 17.0, 17.0), (17.0, 1e9, 56.0)):
            for idx in range(dirs):
                z = 0.02 + 0.98 * (idx + 0.5) / dirs
                rr = math.sqrt(max(0.0, 1.0 - z * z))
                d = np.array([rr * math.cos(idx * 2.39996), rr * math.sin(idx * 2.39996), z])
                u = np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.95 else (0.0, 1.0, 0.0))
                u /= np.linalg.norm(u)
                v = np.cross(d, u)
                rot_v = np.array([u, v, d])
                scale_v = np.array([1.0 / rad, 1.0 / rad, -1.0 / 90.0])
                mat = np.eye(4)
                mat[:3, :3] = rot_v * scale_v[:, None]
                mat[:3, 3] = -scale_v * (rot_v @ np.array([0.0, 0.0, 2.0]))
                m_bytes = mat.T.astype("f4").tobytes()
                fb.use()
                fb.viewport = (0, 0, size, size)
                ctx.enable_only(gl.DEPTH_TEST)
                fb.clear(depth=1.0)
                pr["m"].write(m_bytes)
                vao.render()
                tex.use(0)
                cs["m"].write(m_bytes)
                cs["d"] = tuple(float(x) for x in d)
                cs["r0"] = r0
                cs["r1"] = r1
                cs["bias"] = 0.012 if rad == 17.0 else 0.035
                cs["s"] = 0
                cs["n"] = n
                ctx.memory_barrier()
                cs.run((n + 255) // 256)
                ctx.memory_barrier()
        raw = np.frombuffer(acc.read(), "f4").reshape(-1, 2).astype(float)
        up = np.where(raw[:, 1] > 1e-6, raw[:, 0] / np.maximum(raw[:, 1], 1e-6), 0.0)
        down_k = np.clip(-nrms[:, 2] * 0.5 + 0.5, 0.0, 1.0)
        low = np.clip((pts[:, 2] + 0.1) / 1.6, 0.0, 1.0) * 0.8
        return np.clip(up * (1.0 - down_k) + down_k * np.minimum(low, 0.35 + 0.65 * up), 0.0, 1.0).astype("f4")
    finally:
        ctx.release()


def _scatter(q: Mapping[str, Any], rng: np.random.Generator, top: Ground, flat: Mapping[str, Any]) -> list[Part]:
    kind = q["kind"]
    out: list[Part] = []
    if kind == "forest":
        kinds = q["kinds"]
        for row in q["rows"]:
            a0, a1, r0, r1, cnt = (float(v) for v in row[:5])
            ks = list(row[5:]) or list(range(len(kinds)))
            for i in range(int(cnt)):
                ang = math.radians(a0 + (a1 - a0) * (i + float(rng.uniform(0.15, 0.85))) / max(cnt, 1.0))
                rad = float(rng.uniform(r0, r1))
                x, y = math.sin(ang) * rad, math.cos(ang) * rad
                if any(b[0] < x < b[2] and b[1] < y < b[3] for b in q.get("keep_out", ())):
                    continue
                d_cfg = dict(kinds[ks[int(rng.integers(len(ks)))]])
                d_cfg["fine"] = float(d_cfg.get("fine", 1.0)) * (
                    1.0 if rad < 24.0 else 0.75 if rad < 33.0 else 0.55
                )
                one = place(
                    cedar(rng, **d_cfg),
                    (x, y, float(land(x, y, **flat)) - 0.1),
                    float(rng.uniform(0.0, 360.0)),
                    rng.normal(size=2) * 1.3,
                    float(rng.uniform(0.82, 1.18)),
                )
                if not any(b[0] < x < b[2] and b[1] < y < b[3] for b in q.get("clear", ())):
                    out += one
        return out
    spots: list[tuple[float, float, float | None]] = [
        (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else None) for p in q.get("near", ())
    ]
    r0, r1 = (float(v) for v in q.get("radius", (0.0, 13.0)))
    target_n = int(q["count"]) * (1 if kind != "leaves" else 2)
    while len(spots) < target_n:
        rad = math.sqrt(float(rng.uniform(r0 * r0, r1 * r1)))
        ang = float(rng.uniform(0.0, TAU))
        px, py = rad * math.cos(ang), rad * math.sin(ang)
        if all(not (b[0] < px < b[2] and b[1] < py < b[3]) for b in q.get("keep_out", ())):
            spots.append((px, py, None))
    lo, hi = float(q["size"][0]), float(q["size"][1])
    for x, y, sz_opt in spots:
        sz = sz_opt if sz_opt is not None else lo * (hi / lo) ** float(rng.random())
        z, rough_z = top.flat(x, y, sz * 0.45)
        wet = z < 0.006
        if kind == "grass":
            if top.at(x, y) >= -0.02:
                continue
            out += place(
                grass(rng, sz, int(rng.integers(10, 20)), 0.03 + 0.16 * sz),
                (x, y, max(float(land(x, y, **flat)), -0.08)),
                0.0,
            )
        elif kind == "leaves":
            wet = wet or (rough_z > 0.03 and top.at(x, y) < 0.0)
            if wet != (q.get("on") == "water"):
                continue
            out += place(
                leaf(rng, sz, curl=float(rng.uniform(0.03, 0.12) if wet else rng.uniform(0.14, 0.42))),
                (x, y, 0.004 if wet else z + 0.005),
                float(rng.uniform(0.0, 360.0)),
                rng.normal(size=2) * (1.0 if wet else 8.0),
            )
        elif kind == "pebbles":
            h = max(top.at(x, y), -0.34)
            out += place(
                rock(
                    rng,
                    (sz * 0.5, sz * float(rng.uniform(0.32, 0.5)), sz * float(rng.uniform(0.2, 0.36))),
                    int(q.get("detail", 1)),
                    6,
                    0.05,
                    STONE,
                    q.get("col", (0.20, 0.20, 0.22)),
                ),
                (x, y, h + sz * 0.10),
                float(rng.uniform(0.0, 360.0)),
                rng.normal(size=2) * 9.0,
            )
        else:
            h = max(top.at(x, y), -0.34)
            out += place(
                rock(
                    rng,
                    (sz * 0.5, sz * float(rng.uniform(0.34, 0.5)), sz * float(rng.uniform(0.26, 0.46))),
                    int(q.get("detail", 2)),
                ),
                (x, y, h + sz * 0.07),
                float(rng.uniform(0.0, 360.0)),
                rng.normal(size=2) * 7.0,
            )
    return out


def build_stage_v2(
    stage_json: str | Path | Mapping[str, Any],
    out_npz: str | Path | None = None,
    *,
    use_gpu_openness: bool = False,
) -> dict[str, Any]:
    """Deterministically build a `stage/0.1` procedural stage mesh and lamp table."""
    data = (
        json.loads(Path(stage_json).read_text(encoding="utf-8"))
        if isinstance(stage_json, (str, Path))
        else dict(stage_json)
    )
    if data.get("schema") != "stage/0.1":
        raise ValueError("舞台の表の版が違います（stage/0.1 が必要です）")
    top = Ground()
    flat = dict(data.get("land", {}))
    batches: list[dict[str, np.ndarray]] = []
    groups: list[dict[str, Any]] = []
    lamps: list[dict[str, Any]] = []
    first = nv = 0
    meta_keys = ("kind", "name", "at", "yaw", "tilt", "scale", "places", "seed", "light", "double", "cast", "on")
    for q in data["parts"]:
        if q.get("on") is False:
            continue
        kind = str(q["kind"])
        seed_base = [
            int(data.get("seed", 1)),
            int(q.get("seed", zlib.crc32(str(q.get("name", kind)).encode()) % 100000)),
        ]
        parts: list[Part] = []
        if kind in ("pebbles", "leaves", "rocks", "forest", "grass"):
            parts = _scatter(q, np.random.default_rng(seed_base), top, flat)
        else:
            for j, pl in enumerate(q.get("places", [{}])):
                merged_q = {**q, **pl}
                kwargs = {k: v for k, v in merged_q.items() if k not in meta_keys}
                if kind == "ground":
                    kwargs.update(flat)
                at = [float(v) for v in merged_q.get("at", (0.0, 0.0, 0.0))]
                if len(at) < 3:
                    at.append(max(top.at(at[0], at[1]), -0.05))
                parts += place(
                    KINDS[kind](np.random.default_rng([*seed_base, j]), **kwargs),
                    at,
                    float(merged_q.get("yaw", 0.0)),
                    merged_q.get("tilt", (0.0, 0.0)),
                    float(merged_q.get("scale", 1.0)),
                )
                if kind == "lantern":
                    lh = lantern_light(float(merged_q.get("height", 1.9))) * float(merged_q.get("scale", 1.0))
                    l_pos = np.asarray(at, dtype=float) + turn(
                        float(merged_q.get("yaw", 0.0)), merged_q.get("tilt", (0.0, 0.0))
                    ) @ np.array([0.0, 0.0, lh])
                    l_cfg = {"power": 1.0, "flicker": 0.12, "colour": list(WARM), **merged_q.get("light", {})}
                    lamps.append(
                        {
                            "at": [round(float(v), 4) for v in l_pos],
                            "colour": l_cfg["colour"],
                            "power": l_cfg["power"],
                            "flicker": l_cfg["flicker"],
                        }
                    )
        if kind in WALK or kind in ("lantern", "torii", "hall", "wall"):
            top.add(parts)
        mesh = finish(parts)
        mesh["F"] = mesh["F"] + nv
        nv += len(mesh["P"])
        batches.append(mesh)
        groups.append(
            {
                "name": str(q.get("name", kind)),
                "kind": kind,
                "first": first,
                "count": len(mesh["F"]),
                "cast": bool(q.get("cast", kind not in ("ground", "ridge", "canopy"))),
                "double": any(p.double for p in parts),
            }
        )
        first += len(mesh["F"])
    lamps += list(data.get("lamps", []))
    merged_all = {k: np.concatenate([b[k] for b in batches]) for k in "PNCMUF"} if batches else finish(())
    ao: np.ndarray | None = None
    if use_gpu_openness and len(merged_all["P"]):
        cast_f = (
            np.concatenate([b["F"] for b, g in zip(batches, groups, strict=True) if g["cast"]])
            if any(g["cast"] for g in groups)
            else merged_all["F"]
        )
        ao = openness_gpu(merged_all["P"], merged_all["N"], cast_f)
    if ao is None:
        ao = openness_cpu(merged_all["P"], merged_all["N"], top)
    merged_all["U"][:, 2] = ao
    for g in groups:
        if g["kind"] == "canopy" and g["count"]:
            f_slice = merged_all["F"][g["first"] : g["first"] + g["count"]]
            merged_all["U"][int(f_slice.min()) : int(f_slice.max()) + 1, 2] = 1.0
    if out_npz is not None:
        out_path = Path(out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            P=merged_all["P"],
            N=merged_all["N"],
            C=merged_all["C"],
            M=merged_all["M"],
            U=merged_all["U"],
            F=merged_all["F"],
            groups=json.dumps(groups, ensure_ascii=False),
            lamps=json.dumps(lamps, ensure_ascii=False),
        )
        publish(tmp, out_path, patience=10.0, step=0.2)
    return {"groups": groups, "lamps": lamps, **merged_all}


def _tile_fbm2d(h: int, w: int, seed: int, octaves: int = 5, base_freq: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=float)
    amp, tot = 1.0, 0.0
    yy = np.linspace(0.0, 1.0, h, endpoint=False)[:, None]
    xx = np.linspace(0.0, 1.0, w, endpoint=False)[None, :]
    for o in range(octaves):
        freq = base_freq * (2**o)
        grid = rng.normal(size=(freq, freq))
        ix0 = (xx * freq).astype(int) % freq
        iy0 = (yy * freq).astype(int) % freq
        ix1 = (ix0 + 1) % freq
        iy1 = (iy0 + 1) % freq
        fx = (xx * freq) - np.floor(xx * freq)
        fy = (yy * freq) - np.floor(yy * freq)
        ux = fx * fx * (3.0 - 2.0 * fx)
        uy = fy * fy * (3.0 - 2.0 * fy)
        val = (
            grid[iy0, ix0] * (1.0 - ux) * (1.0 - uy)
            + grid[iy0, ix1] * ux * (1.0 - uy)
            + grid[iy1, ix0] * (1.0 - ux) * uy
            + grid[iy1, ix1] * ux * uy
        )
        acc += amp * val
        tot += amp
        amp *= 0.54
    acc /= max(tot, 1e-9)
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(hi - lo, 1e-9)


def synthesize_sky_dome_v2(
    width: int = 512,
    height: int = 256,
    seed: int = 2027,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize deterministic Stage V2 2.5D multi-color storm sky (`uint8 RGB`) and normal+density (`uint8 RGBA`)."""
    warp_x = _tile_fbm2d(height, width, seed + 11, octaves=4, base_freq=2)
    warp_y = _tile_fbm2d(height, width, seed + 23, octaves=4, base_freq=2)
    base = _tile_fbm2d(height, width, seed + 37, octaves=5, base_freq=3)
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    wy = np.clip((yy + (warp_y - 0.5) * height * 0.16).astype(int), 0, height - 1)
    wx = (xx + (warp_x - 0.5) * width * 0.14).astype(int) % width
    billow = 0.65 * base[wy, wx] + 0.35 * _tile_fbm2d(height, width, seed + 53, octaves=5, base_freq=5)
    v_norm = np.linspace(0.0, 1.0, height)[:, None]
    horizon_band = np.sin(np.pi * np.clip(v_norm * 1.15, 0.0, 1.0)) ** 0.75
    dens = np.clip((billow - 0.26) / 0.62, 0.0, 1.0) * (0.35 + 0.65 * horizon_band)
    smooth_h = ndimage.gaussian_filter(dens, sigma=2.2, mode=("nearest", "wrap"))
    gy, gx = np.gradient(smooth_h)
    nx = -gx * 9.5
    ny = -gy * 9.5
    nz = np.ones_like(nx)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm_rgba = np.stack(
        [
            np.clip((nx / n_len * 0.5 + 0.5) * 255.0, 0.0, 255.0),
            np.clip((ny / n_len * 0.5 + 0.5) * 255.0, 0.0, 255.0),
            np.clip((nz / n_len * 0.5 + 0.5) * 255.0, 0.0, 255.0),
            np.clip(dens * 255.0, 0.0, 255.0),
        ],
        axis=-1,
    ).astype(np.uint8)
    deep_indigo = np.array([0.055, 0.075, 0.185])
    slate_teal = np.array([0.115, 0.165, 0.295])
    violet_rim = np.array([0.245, 0.195, 0.420])
    crevice = np.clip((1.0 - dens) * billow * 1.4, 0.0, 1.0)[..., None]
    rgb = (
        deep_indigo * (1.0 - dens[..., None])
        + slate_teal * dens[..., None] * (0.55 + 0.45 * (nx / n_len * 0.5 + 0.5)[..., None])
        + violet_rim * crevice * 0.55
    )
    dome_rgb = np.clip(np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)
    return dome_rgb, norm_rgba


def synthesize_canopy_v2(width: int = 512, height: int = 256, seed: int = 3031) -> np.ndarray:
    """Synthesize deterministic Stage V2 organic cedar/maple foliage canopy texture (`uint8 RGBA`)."""
    clump = _tile_fbm2d(height, width, seed + 7, octaves=5, base_freq=4)
    fine = _tile_fbm2d(height, width, seed + 19, octaves=4, base_freq=12)
    yy = np.linspace(0.0, 1.0, height)[:, None]
    xx = np.linspace(0.0, 1.0, width)[None, :]
    crown_env = np.clip(1.25 - 1.15 * (1.0 - yy) ** 1.7 - 0.55 * (2.0 * xx - 1.0) ** 4, 0.0, 1.0)
    alpha = np.clip((0.62 * clump + 0.38 * fine - 0.28) * 2.4, 0.0, 1.0) * crown_env
    cedar_col = np.array([0.045, 0.088, 0.068])
    moss_col = np.array([0.075, 0.130, 0.092])
    maple_acc = np.array([0.280, 0.058, 0.042])
    autumn_mask = np.clip((_tile_fbm2d(height, width, seed + 41, octaves=3, base_freq=5) - 0.66) * 3.2, 0.0, 1.0)[
        ..., None
    ]
    rgb = (cedar_col * (1.0 - fine[..., None]) + moss_col * fine[..., None]) * (
        1.0 - autumn_mask * 0.65
    ) + maple_acc * (autumn_mask * 0.65)
    rgba = np.concatenate(
        [
            np.clip(np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0.0, 255.0),
            np.clip(alpha[..., None] * 255.0, 0.0, 255.0),
        ],
        axis=-1,
    )
    return rgba.astype(np.uint8)


def synthesize_wet_stone_v2(size: int = 256, seed: int = 4049) -> np.ndarray:
    """Synthesize deterministic tileable mineral wet-stone albedo modulation texture (`uint8 RGB`)."""
    mineral = _tile_fbm2d(size, size, seed + 3, octaves=5, base_freq=4)
    vein = np.abs(_tile_fbm2d(size, size, seed + 17, octaves=4, base_freq=6) - 0.5) * 2.0
    speck = _tile_fbm2d(size, size, seed + 29, octaves=3, base_freq=16)
    base = 0.22 + 0.14 * mineral + 0.06 * (1.0 - vein) ** 3 + 0.05 * (speck - 0.5)
    rgb = np.stack([base * 0.96, base * 0.98, base * 1.06], axis=-1)
    return np.clip(np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)


def write_stage_v2_textures(out_dir: str | Path, seed: int = 2027, scale: int = 1) -> dict[str, Path]:
    """Write Stage V2 procedural hybrid textures (`sky_dome.png`, `sky_norm.png`, `canopy.png`, `wet_stone.png`)."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    dome, norm = synthesize_sky_dome_v2(512 * scale, 256 * scale, seed=seed)
    can = synthesize_canopy_v2(512 * scale, 256 * scale, seed=seed + 100)
    stn = synthesize_wet_stone_v2(256 * scale, seed=seed + 200)
    paths = {
        "sky_dome": folder / "sky_dome.png",
        "sky_norm": folder / "sky_norm.png",
        "canopy": folder / "canopy.png",
        "wet_stone": folder / "wet_stone.png",
    }
    Image.fromarray(dome, mode="RGB").save(paths["sky_dome"])
    Image.fromarray(norm, mode="RGBA").save(paths["sky_norm"])
    Image.fromarray(can, mode="RGBA").save(paths["canopy"])
    Image.fromarray(stn, mode="RGB").save(paths["wet_stone"])
    return paths
