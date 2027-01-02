"""UV-grid XPBD cloth simulation (`nuno/0.1`) coupled to `cues/0.1` wind gusts and SHA-256 provenance checks.

Solves coarse UV-aligned cloth plates under distance, shear, bending, capsule/surface body collision, free-fall
gravity compensation, and `CueTable`-coupled storm gusts (`landing`, `rise`, `bolt`, `step`), then transfers detail
via Catmull-Rom surface frames and records `cues_sha256` to reject stale cloth caches when cues change.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ._jit import njit, prange
from .character import CharacterRig, skin_lbs
from .cues import CueTable

G_ACCEL = 9.8


def _pulse(u: float, tau: float) -> float:
    return (u / tau) * math.exp(1.0 - u / tau) if u > 0.0 else 0.0


class StormWind:
    """3D storm wind velocity field (`m/s`) driven directly by `CueTable` events."""

    def __init__(self, table: CueTable, cfg: Mapping[str, Any] | None = None) -> None:
        self.T = table
        defaults: dict[str, Any] = {
            "base": [0.5, 0.25, 0.05],
            "gust": 0.28,
            "idle": 0.25,
            "fall": 0.38,
            "fall_max": 4.6,
            "landing": 7.0,
            "landing_up": 0.45,
            "landing_s": 0.075,
            "rise": 2.2,
            "bolt": 2.4,
            "bolt_near": 1.3,
            "bolt_s": 0.07,
            "step": 1.2,
        }
        defaults.update(cfg or {})
        self.q = defaults

    def at(self, pts: np.ndarray, t: float, fall_speed: float = 0.0) -> np.ndarray:
        q = self.q
        n = len(pts)
        base_mod = 1.0 + 0.5 * math.sin(1.7 * t + 0.6) + 0.3 * math.sin(3.1 * t)
        wind = np.tile(np.array(q["base"], dtype=float) * base_mod, (n, 1))
        up_draft = min(max(fall_speed, 0.0) * float(q["fall"]), float(q["fall_max"]))
        wind[:, 2] += up_draft
        for cue in self.T.cues:
            u = t - float(cue["time_s"])
            if u <= 0.0:
                break
            kind = cue["kind"]
            strength = float(cue["strength"])
            if kind == "landing" and u < 1.5:
                origin = self.T.point(cue.get("origin_m", (0.0, 0.0, 0.0)), float(cue["time_s"]))
                delta = pts - origin
                rad = np.hypot(delta[:, 0], delta[:, 1]) + 0.05
                gust = float(q["landing"]) * strength * _pulse(u, float(q["landing_s"])) / (1.0 + (rad / 1.4) ** 2)
                wind[:, 0] += gust * delta[:, 0] / rad
                wind[:, 1] += gust * delta[:, 1] / rad
                wind[:, 2] += gust * float(q["landing_up"])
            elif kind == "rise" and u < float(cue["life_s"]) * 1.25:
                lift = (
                    math.sin(math.pi * min(u / (float(cue["life_s"]) * 1.25), 1.0)) ** 0.8
                    * strength
                    * float(q["rise"])
                )
                wind[:, 2] += lift
                wind[:, 0] += -0.25 * lift * pts[:, 1]
                wind[:, 1] += 0.25 * lift * pts[:, 0]
            elif kind == "bolt" and not cue.get("steady") and u < 0.6 and "to_m" in cue:
                delta = pts - self.T.point(cue["to_m"], float(cue["time_s"]))
                rad = np.hypot(delta[:, 0], delta[:, 1]) + 0.05
                gust = (
                    float(q["bolt"])
                    * strength
                    * _pulse(u, float(q["bolt_s"]))
                    / (1.0 + (rad / float(q["bolt_near"])) ** 2)
                )
                wind[:, 0] += gust * delta[:, 0] / rad
                wind[:, 1] += gust * delta[:, 1] / rad
                wind[:, 2] += 0.8 * gust
            elif kind == "step" and u < 0.5:
                delta = pts - self.T.point(cue.get("origin_m", (0.0, 0.0, 0.0)), float(cue["time_s"]))
                rad = np.hypot(delta[:, 0], delta[:, 1]) + 0.05
                gust = float(q["step"]) * strength * _pulse(u, 0.06) / (1.0 + (rad / 0.6) ** 2)
                wind[:, 0] += gust * delta[:, 0] / rad
                wind[:, 1] += gust * delta[:, 1] / rad
                wind[:, 2] += 0.5 * gust
        mag = np.linalg.norm(wind, axis=1, keepdims=True)
        turb_amp = float(q["idle"]) + float(q["gust"]) * mag
        x, y, z = pts.T
        z_adv = z - 1.5 * up_draft * t
        turb = np.stack(
            [
                np.sin(5.1 * x + 3.3 * z_adv + 7.0 * t) + 0.6 * np.sin(-9.7 * z_adv + 6.1 * y - 11.0 * t + 1.3),
                np.sin(6.7 * y - 4.1 * x + 9.0 * t + 2.1) + 0.6 * np.sin(8.3 * x + 10.1 * z_adv + 13.0 * t),
                0.8 * np.sin(7.3 * z_adv + 5.9 * x - 8.0 * t + 0.7)
                + 0.4 * np.sin(11.3 * y - 6.0 * z_adv + 12.0 * t),
            ],
            axis=1,
        )
        return wind + turb_amp * turb


@njit(cache=True, fastmath=True)
def xpbd_plate_step(
    pos: np.ndarray,
    vel: np.ndarray,
    inv_m: np.ndarray,
    tgt0: np.ndarray,
    tgt1: np.ndarray,
    k_tgt: np.ndarray,
    edges: np.ndarray,
    rest_l: np.ndarray,
    comp_ext: np.ndarray,
    comp_cmp: np.ndarray,
    anchor_i: np.ndarray,
    anchor_l: np.ndarray,
    cap_a0: np.ndarray,
    cap_b0: np.ndarray,
    cap_a1: np.ndarray,
    cap_b1: np.ndarray,
    cap_ra: np.ndarray,
    cap_rb: np.ndarray,
    cap_allow: np.ndarray,
    wind0: np.ndarray,
    wind1: np.ndarray,
    drag: np.ndarray,
    iso: np.ndarray,
    neigh: np.ndarray,
    floor_pad: np.ndarray,
    main_edges: np.ndarray,
    sub: int,
    dt: float,
    damp: np.ndarray,
    fric: float,
    floor_z: float,
    vmax: float,
    grav: float,
    smax: float,
) -> None:
    n = len(pos)
    h = dt / sub
    prev = np.empty_like(pos)
    nc = len(cap_ra)
    push_acc = np.zeros_like(pos)
    for s_idx in range(sub):
        u = (s_idx + 1.0) / sub
        for i in range(n):
            if inv_m[i] == 0.0:
                for k in range(3):
                    prev[i, k] = pos[i, k]
                    pos[i, k] = tgt0[i, k] + (tgt1[i, k] - tgt0[i, k]) * u
                    vel[i, k] = (pos[i, k] - prev[i, k]) / h
        for i in range(n):
            if inv_m[i] == 0.0:
                continue
            nl, nr, nt, nb_i = neigh[i, 0], neigh[i, 1], neigh[i, 2], neigh[i, 3]
            ax, ay, az = pos[nr, 0] - pos[nl, 0], pos[nr, 1] - pos[nl, 1], pos[nr, 2] - pos[nl, 2]
            bx, by, bz = pos[nb_i, 0] - pos[nt, 0], pos[nb_i, 1] - pos[nt, 1], pos[nb_i, 2] - pos[nt, 2]
            nx = ay * bz - az * by
            ny = az * bx - ax * bz
            nz = ax * by - ay * bx
            n_len = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
            nx, ny, nz = nx / n_len, ny / n_len, nz / n_len
            wx = wind0[i, 0] + (wind1[i, 0] - wind0[i, 0]) * u - vel[i, 0]
            wy = wind0[i, 1] + (wind1[i, 1] - wind0[i, 1]) * u - vel[i, 1]
            wz = wind0[i, 2] + (wind1[i, 2] - wind0[i, 2]) * u - vel[i, 2]
            d_force = drag[i] * (wx * nx + wy * ny + wz * nz)
            c_iso = iso[i]
            vel[i, 0] += h * (d_force * nx + c_iso * wx)
            vel[i, 1] += h * (d_force * ny + c_iso * wy)
            vel[i, 2] += h * (d_force * nz + c_iso * wz - grav)
            for k in range(3):
                prev[i, k] = pos[i, k]
                pos[i, k] += h * vel[i, k]
                push_acc[i, k] = 0.0
            if k_tgt[i] > 0.0:
                q_pull = 1.0 - math.exp(-k_tgt[i] * h)
                for k in range(3):
                    pos[i, k] += q_pull * (tgt0[i, k] + (tgt1[i, k] - tgt0[i, k]) * u - pos[i, k])
        for e in range(len(edges)):
            i, j = edges[e, 0], edges[e, 1]
            ws = inv_m[i] + inv_m[j]
            if ws == 0.0:
                continue
            dx, dy, dz = pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1], pos[i, 2] - pos[j, 2]
            cur_l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            err = cur_l - rest_l[e]
            comp = comp_ext[e] if err > 0.0 else comp_cmp[e]
            lam = -err / (ws + comp / (h * h)) / cur_l
            pi, pj = inv_m[i] * lam, inv_m[j] * lam
            pos[i, 0] += pi * dx
            pos[i, 1] += pi * dy
            pos[i, 2] += pi * dz
            pos[j, 0] -= pj * dx
            pos[j, 1] -= pj * dy
            pos[j, 2] -= pj * dz
        for i in range(n):
            anc = anchor_i[i]
            if anc < 0:
                continue
            dx, dy, dz = pos[i, 0] - pos[anc, 0], pos[i, 1] - pos[anc, 1], pos[i, 2] - pos[anc, 2]
            cur_l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            if cur_l > anchor_l[i]:
                ratio = anchor_l[i] / cur_l
                pos[i, 0] = pos[anc, 0] + ratio * dx
                pos[i, 1] = pos[anc, 1] + ratio * dy
                pos[i, 2] = pos[anc, 2] + ratio * dz
        for c_i in range(nc):
            px = cap_a0[c_i, 0] + (cap_a1[c_i, 0] - cap_a0[c_i, 0]) * u
            py = cap_a0[c_i, 1] + (cap_a1[c_i, 1] - cap_a0[c_i, 1]) * u
            pz = cap_a0[c_i, 2] + (cap_a1[c_i, 2] - cap_a0[c_i, 2]) * u
            ex = cap_b0[c_i, 0] + (cap_b1[c_i, 0] - cap_b0[c_i, 0]) * u - px
            ey = cap_b0[c_i, 1] + (cap_b1[c_i, 1] - cap_b0[c_i, 1]) * u - py
            ez = cap_b0[c_i, 2] + (cap_b1[c_i, 2] - cap_b0[c_i, 2]) * u - pz
            ee = ex * ex + ey * ey + ez * ez + 1e-12
            for i in range(n):
                if inv_m[i] == 0.0 or cap_allow[i, c_i] <= 0.0:
                    continue
                dx, dy, dz = pos[i, 0] - px, pos[i, 1] - py, pos[i, 2] - pz
                proj = min(1.0, max(0.0, (dx * ex + dy * ey + dz * ez) / ee))
                dx -= proj * ex
                dy -= proj * ey
                dz -= proj * ez
                dist = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
                rad = min(cap_ra[c_i] + (cap_rb[c_i] - cap_ra[c_i]) * proj, cap_allow[i, c_i])
                if dist < rad:
                    push = (rad - dist) / dist
                    if push_acc[i, 0] * dx + push_acc[i, 1] * dy + push_acc[i, 2] * dz < 0.0:
                        push *= 0.15
                    pos[i, 0] += push * dx
                    pos[i, 1] += push * dy
                    pos[i, 2] += push * dz
                    push_acc[i, 0] += push * dx
                    push_acc[i, 1] += push * dy
                    push_acc[i, 2] += push * dz
                    vx = (cap_a1[c_i, 0] - cap_a0[c_i, 0]) / sub
                    vy = (cap_a1[c_i, 1] - cap_a0[c_i, 1]) / sub
                    vz = (cap_a1[c_i, 2] - cap_a0[c_i, 2]) / sub
                    pos[i, 0] -= fric * (pos[i, 0] - prev[i, 0] - vx)
                    pos[i, 1] -= fric * (pos[i, 1] - prev[i, 1] - vy)
                    pos[i, 2] -= fric * (pos[i, 2] - prev[i, 2] - vz)
        for it in range(4):
            for m_idx in range(len(main_edges)):
                e = main_edges[m_idx] if it % 2 == 0 else main_edges[len(main_edges) - 1 - m_idx]
                i, j = edges[e, 0], edges[e, 1]
                ws = inv_m[i] + inv_m[j]
                if ws == 0.0:
                    continue
                dx, dy, dz = pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1], pos[i, 2] - pos[j, 2]
                cur_l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
                lim = rest_l[e] * (1.0 + smax)
                if cur_l > lim:
                    q_lim = (lim - cur_l) / cur_l / ws
                    pos[i, 0] += inv_m[i] * q_lim * dx
                    pos[i, 1] += inv_m[i] * q_lim * dy
                    pos[i, 2] += inv_m[i] * q_lim * dz
                    pos[j, 0] -= inv_m[j] * q_lim * dx
                    pos[j, 1] -= inv_m[j] * q_lim * dy
                    pos[j, 2] -= inv_m[j] * q_lim * dz
        for i in range(n):
            if inv_m[i] == 0.0:
                continue
            if pos[i, 2] < floor_z + floor_pad[i]:
                pos[i, 2] = floor_z + floor_pad[i]
                pos[i, 0] -= 0.1 * (pos[i, 0] - prev[i, 0])
                pos[i, 1] -= 0.1 * (pos[i, 1] - prev[i, 1])
            speed_sq = 0.0
            for k in range(3):
                vel[i, k] = (pos[i, k] - prev[i, k]) / h * damp[i]
                speed_sq += vel[i, k] ** 2
            speed = math.sqrt(speed_sq)
            if speed > vmax:
                for k in range(3):
                    vel[i, k] *= vmax / speed


@njit(cache=True, fastmath=True, parallel=True)
def lay_fine(
    cage_x: np.ndarray,
    idx16: np.ndarray,
    w_s: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    offsets: np.ndarray,
    out: np.ndarray,
) -> None:
    for i in prange(len(idx16)):
        x = y = z = ax = ay = az = bx = by = bz = 0.0
        for k in range(16):
            j = idx16[i, k]
            px, py, pz = cage_x[j, 0], cage_x[j, 1], cage_x[j, 2]
            s, a, b = w_s[i, k], w_a[i, k], w_b[i, k]
            x += s * px
            y += s * py
            z += s * pz
            ax += a * px
            ay += a * py
            az += a * pz
            bx += b * px
            by += b * py
            bz += b * pz
        m = math.sqrt(ax * ax + ay * ay + az * az) + 1e-12
        ax, ay, az = ax / m, ay / m, az / m
        nx = ay * bz - az * by
        ny = az * bx - ax * bz
        nz = ax * by - ay * bx
        mn = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
        nx, ny, nz = nx / mn, ny / mn, nz / mn
        bx = ny * az - nz * ay
        by = nz * ax - nx * az
        bz = nx * ay - ny * ax
        out[i, 0] = x + offsets[i, 0] * ax + offsets[i, 1] * bx + offsets[i, 2] * nx
        out[i, 1] = y + offsets[i, 0] * ay + offsets[i, 1] * by + offsets[i, 2] * ny
        out[i, 2] = z + offsets[i, 0] * az + offsets[i, 1] * bz + offsets[i, 2] * nz


@njit(cache=True, fastmath=True)
def welded_normals(pts: np.ndarray, faces: np.ndarray, weld: np.ndarray, n_welded: int) -> np.ndarray:
    acc = np.zeros((n_welded, 3))
    for k in range(len(faces)):
        a, b, c = faces[k, 0], faces[k, 1], faces[k, 2]
        x1, y1, z1 = pts[b, 0] - pts[a, 0], pts[b, 1] - pts[a, 1], pts[b, 2] - pts[a, 2]
        x2, y2, z2 = pts[c, 0] - pts[a, 0], pts[c, 1] - pts[a, 1], pts[c, 2] - pts[a, 2]
        nx = y1 * z2 - z1 * y2
        ny = z1 * x2 - x1 * z2
        nz = x1 * y2 - y1 * x2
        for q in (weld[a], weld[b], weld[c]):
            acc[q, 0] += nx
            acc[q, 1] += ny
            acc[q, 2] += nz
    out = np.empty((len(pts), 3), np.float32)
    for i in range(len(pts)):
        q = weld[i]
        norm_l = math.sqrt(acc[q, 0] ** 2 + acc[q, 1] ** 2 + acc[q, 2] ** 2) + 1e-20
        for k in range(3):
            out[i, k] = acc[q, k] / norm_l
    return out


def _catmull_cubic(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tc = np.asarray(t, dtype=float)[:, None]
    w = np.concatenate(
        [
            -0.5 * tc + tc**2 - 0.5 * tc**3,
            1.0 - 2.5 * tc**2 + 1.5 * tc**3,
            0.5 * tc + 2.0 * tc**2 - 1.5 * tc**3,
            -0.5 * tc**2 + 0.5 * tc**3,
        ],
        axis=1,
    )
    d = np.concatenate(
        [-0.5 + 2.0 * tc - 1.5 * tc**2, -5.0 * tc + 4.5 * tc**2, 0.5 + 4.0 * tc - 4.5 * tc**2, -tc + 1.5 * tc**2],
        axis=1,
    )
    return w, d


def axis_rows(x: np.ndarray, n: int, ring: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = n if ring else n - 1
    scaled = np.clip(x, 0.0, 1.0) * m
    idx = np.minimum(np.floor(scaled).astype(int), m - 1)
    w, d = _catmull_cubic(scaled - idx)
    j = idx[:, None] + np.arange(-1, 3)
    if ring:
        return j % n, w, d
    for mat in (w, d):
        lo = j[:, 0] < 0
        mat[lo, 1] += 2.0 * mat[lo, 0]
        mat[lo, 2] -= mat[lo, 0]
        mat[lo, 0] = 0.0
        hi = j[:, 3] > n - 1
        mat[hi, 2] += 2.0 * mat[hi, 3]
        mat[hi, 1] -= mat[hi, 3]
        mat[hi, 3] = 0.0
    return np.clip(j, 0, n - 1), w, d


class ClothPlate:
    """Single UV-grid XPBD cloth plate with Catmull-Rom detail transfer weights."""

    def __init__(self, rig: CharacterRig, spec: Mapping[str, Any], offset: int) -> None:
        self.q = dict(spec)
        self.name = str(spec["name"])
        parts = {str(p["name"]): p for p in rig.meta["parts"]}
        part = parts[str(spec["cage"])]
        a, b = int(part["v0"]), int(part["v0"] + part["nv"])
        uv = rig.static[a:b, :2].astype(float)
        pts0 = rig.P0[a:b].astype(float)
        lo, hi = uv.min(0), uv.max(0)
        uv_norm = (uv - lo) / np.maximum(hi - lo, 1e-9)
        top_edge = str(spec.get("top", "v0"))
        y = uv_norm[:, 1 if top_edge[0] == "v" else 0]
        x = uv_norm[:, 0 if top_edge[0] == "v" else 1]
        if top_edge[1] == "1":
            y = 1.0 - y
        self.nx, self.ny = int(spec["grid"][0]), int(spec["grid"][1])
        self.ring = bool(spec.get("ring", False))
        gx = np.arange(self.nx) / self.nx if self.ring else np.linspace(0.0, 1.0, self.nx)
        xx, yy = np.meshgrid(gx, np.linspace(0.0, 1.0, self.ny))
        interp = LinearNDInterpolator(np.c_[x, y], np.arange(len(x), dtype=float))
        tri = interp.tri
        g_uv = np.c_[xx.ravel(), yy.ravel()].clip(1e-6, 1.0 - 1e-6)
        simp = tri.find_simplex(g_uv, tol=1e-6)
        bad = simp < 0
        if bad.any():
            simp[bad] = np.maximum(tri.find_simplex(g_uv[bad] + (0.5 - g_uv[bad]) * 2e-3, tol=1e-3), 0)
        tfm = tri.transform[simp]
        bary = np.einsum("nij,nj->ni", tfm[:, :2], g_uv - tfm[:, 2])
        self.bi = tri.simplices[simp] + a
        self.bw = np.c_[bary, 1.0 - bary.sum(1)]
        self.X0 = (rig.P0[self.bi] * self.bw[..., None]).sum(1).astype(float)
        self.n = len(self.X0)
        self.o = offset
        grid0 = self.X0.reshape(self.ny, self.nx, 3)

        self.id = np.arange(a, b)
        ix, wx, dx = axis_rows(x, self.nx, self.ring)
        iy, wy, dy = axis_rows(y, self.ny, False)
        self.I = (iy[:, :, None] * self.nx + ix[:, None, :]).reshape(len(x), 16).astype("i4")
        self.S = (wy[:, :, None] * wx[:, None, :]).reshape(-1, 16)
        self.A = (wy[:, :, None] * dx[:, None, :]).reshape(-1, 16)
        self.B = (dy[:, :, None] * wx[:, None, :]).reshape(-1, 16)
        s0 = np.einsum("nk,nkd->nd", self.S, self.X0[self.I])
        e1 = np.einsum("nk,nkd->nd", self.A, self.X0[self.I])
        e2 = np.einsum("nk,nkd->nd", self.B, self.X0[self.I])
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
        e3 = np.cross(e1, e2)
        e3 /= np.linalg.norm(e3, axis=1, keepdims=True) + 1e-12
        e2 = np.cross(e3, e1)
        diff0 = pts0 - s0
        self.O = np.stack([(diff0 * e1).sum(1), (diff0 * e2).sum(1), (diff0 * e3).sum(1)], axis=1)
        inv = np.full(rig.n, -1)
        inv[self.id] = np.arange(len(self.id))
        self.F = inv[rig.F[int(part["first"]) : int(part["first"] + part["count"])]].astype("i4")
        _, we = np.unique(np.round(pts0 / 2e-5).astype(np.int64), axis=0, return_inverse=True)
        self.weld = we.ravel().astype("i4")
        self.nw = int(self.weld.max()) + 1

        dl = np.linalg.norm(np.diff(grid0, axis=0), axis=2)
        self.down = np.r_[np.zeros((1, self.nx)), np.cumsum(dl, axis=0)]
        h0 = float(spec["hold_m"])
        h1 = h0 + float(spec["fade_m"])
        self.pin = (self.down <= h0).ravel()
        zf = np.clip((self.down - h0) / max(h1 - h0, 1e-6), 0.0, 1.0)
        self.free = (zf * zf * (3.0 - 2.0 * zf)).ravel()
        dn = (self.S * self.down.ravel()[self.I]).sum(1)
        zm = np.clip((dn - h0 * 0.9) / max(float(spec.get("mix_m", 0.6 * (h1 - h0))), 1e-6), 0.0, 1.0)
        self.mix = (zm * zm * (3.0 - 2.0 * zm)).astype("f4")
        self._build_edges()

    def _build_edges(self) -> None:
        id_grid = np.arange(self.n).reshape(self.ny, self.nx)
        edges, lengths, comp_e, comp_c = [], [], [], []
        sq = float(self.q.get("squash", 2e-6))
        shear = float(self.q.get("shear", 1e-4))
        bend = float(self.q.get("bend", 1e-3))

        def _add(ia: np.ndarray, ib: np.ndarray, ke: float, kc: float) -> None:
            edges.append(np.c_[ia.ravel(), ib.ravel()])
            lengths.append(np.linalg.norm(self.X0[ia.ravel()] - self.X0[ib.ravel()], axis=1))
            comp_e.append(np.full(ia.size, ke))
            comp_c.append(np.full(ia.size, kc))

        _add(id_grid[:-1], id_grid[1:], 0.0, sq)
        if self.ring:
            r1 = np.roll(id_grid, -1, axis=1)
            r2 = np.roll(id_grid, -2, axis=1)
            _add(id_grid, r1, 0.0, sq)
            _add(id_grid[:-1], r1[1:], shear, shear)
            _add(r1[:-1], id_grid[1:], shear, shear)
            if self.nx > 2:
                _add(id_grid, r2, bend, bend)
        else:
            _add(id_grid[:, :-1], id_grid[:, 1:], 0.0, sq)
            _add(id_grid[:-1, :-1], id_grid[1:, 1:], shear, shear)
            _add(id_grid[:-1, 1:], id_grid[1:, :-1], shear, shear)
            if self.nx > 2:
                _add(id_grid[:, :-2], id_grid[:, 2:], bend, bend)
        if self.ny > 2:
            _add(id_grid[:-2], id_grid[2:], bend, bend)
        self.E = np.concatenate(edges)
        self.L = np.concatenate(lengths)
        self.K = np.concatenate(comp_e)
        self.KC = np.concatenate(comp_c)
        self.nmain = len(edges[0]) + len(edges[1])
        xs = np.arange(self.nx)
        xl = (xs - 1) % self.nx if self.ring else np.maximum(xs - 1, 0)
        xr = (xs + 1) % self.nx if self.ring else np.minimum(xs + 1, self.nx - 1)
        ys = np.arange(self.ny)
        yu, yd = np.maximum(ys - 1, 0), np.minimum(ys + 1, self.ny - 1)
        self.NB = np.stack([id_grid[:, xl], id_grid[:, xr], id_grid[yu], id_grid[yd]], -1).reshape(-1, 4)
        pin_grid = self.pin.reshape(self.ny, self.nx)
        last = pin_grid.sum(0) - 1
        self.AN = np.full(self.n, -1)
        self.AL = np.zeros(self.n)
        for j in range(self.nx):
            if last[j] < 0:
                continue
            rows_k = np.arange(last[j] + 1, self.ny)
            self.AN[rows_k * self.nx + j] = last[j] * self.nx + j
            self.AL[rows_k * self.nx + j] = (self.down[rows_k, j] - self.down[last[j], j]) * 1.015


class NunoSolver:
    """XPBD cloth solver (`nuno/0.1`) coupled to `CharacterRig` motion and `CueTable` storm wind."""

    def __init__(
        self,
        rig: CharacterRig,
        mats: np.ndarray,
        times: Sequence[float] | np.ndarray,
        table: CueTable,
        spec: Mapping[str, Any],
        *,
        capsules: Sequence[tuple[int, np.ndarray, np.ndarray, float, float]] = (),
    ) -> None:
        if spec.get("schema") != "nuno/0.1":
            raise ValueError("布の表の版が違います（nuno/0.1 が必要です）")
        self.H = rig
        self.M = np.asarray(mats, dtype="f4")
        self.t = np.asarray(times, dtype=float)
        self.T = table
        self.q = dict(spec)
        self.wind = StormWind(table, spec.get("wind", {}))
        self.dt = float(np.median(np.diff(self.t))) if len(self.t) > 1 else 1.0 / 60.0
        self.sub = int(spec.get("sub", 12))
        self.plates: list[ClothPlate] = []
        offset = 0
        for p_cfg in spec["pieces"]:
            if p_cfg.get("on", True) is False:
                continue
            merged = {**spec.get("common", {}), **p_cfg}
            plate = ClothPlate(rig, merged, offset)
            self.plates.append(plate)
            offset += plate.n
        self.n_cage = offset
        self.fid = np.concatenate([p.id for p in self.plates])
        self.w = np.concatenate([np.where(p.pin, 0.0, 1.0) for p in self.plates])
        self.E = np.concatenate([p.E + p.o for p in self.plates]).astype(np.int64)
        self.L = np.concatenate([p.L for p in self.plates])
        self.K = np.concatenate([p.K for p in self.plates])
        self.KC = np.concatenate([p.KC for p in self.plates])
        self.NB = np.concatenate([p.NB + p.o for p in self.plates]).astype(np.int64)
        self.AN = np.concatenate([np.where(p.AN < 0, -1, p.AN + p.o) for p in self.plates]).astype(np.int64)
        self.AL = np.concatenate([p.AL for p in self.plates])
        self.X0 = np.concatenate([p.X0 for p in self.plates])
        self.KT = np.concatenate(
            [float(p.q.get("soft", 60.0)) * (1.0 - p.free) ** 2 * (1.0 - p.pin) for p in self.plates]
        )
        self.drag = np.concatenate([np.full(p.n, float(p.q.get("drag", 3.0))) for p in self.plates])
        self.iso = np.concatenate(
            [np.full(p.n, float(p.q.get("drag", 3.0)) * float(p.q.get("iso", 0.12))) for p in self.plates]
        )
        self.damp = np.concatenate(
            [np.full(p.n, math.exp(-float(p.q.get("damp", 1.4)) * self.dt / self.sub)) for p in self.plates]
        )
        self.FL = np.full(self.n_cage, 0.006)
        self.ME = np.nonzero((self.K == 0.0) & (self.w[self.E].sum(1) > 0.0))[0].astype(np.int64)
        margin = float(spec.get("body", {}).get("margin_m", 0.007))
        self.cb = np.array([c[0] for c in capsules], dtype=int) if capsules else np.zeros((0,), dtype=int)
        self.ca = np.array([c[1] for c in capsules], dtype=float) if capsules else np.zeros((0, 3), dtype=float)
        self.cc = np.array([c[2] for c in capsules], dtype=float) if capsules else np.zeros((0, 3), dtype=float)
        self.ra = (
            np.array([c[3] + margin for c in capsules], dtype=float) if capsules else np.zeros((0,), dtype=float)
        )
        self.rb = (
            np.array([c[4] + margin for c in capsules], dtype=float) if capsules else np.zeros((0,), dtype=float)
        )
        if len(capsules):
            dists = np.stack([self._cap_dist(self.X0, i) for i in range(len(capsules))], axis=1)
            self.RE = np.minimum(np.maximum(self.ra, self.rb)[None], np.maximum(dists - 0.001, 1e-4))
        else:
            self.RE = np.zeros((self.n_cage, 0), dtype=float)
        self.X = self.X0.copy()
        self.V = np.zeros((self.n_cage, 3), dtype=float)

    def _cap_dist(self, pts: np.ndarray, idx: int) -> np.ndarray:
        pa, pb = self.ca[idx], self.cc[idx]
        edge = pb - pa
        u = np.clip(((pts - pa) @ edge) / (float(edge @ edge) + 1e-12), 0.0, 1.0)
        return np.linalg.norm(pts - pa - u[:, None] * edge, axis=1)

    def _skin_frame(self, mat_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_f4 = np.ascontiguousarray(mat_f[:, :3], dtype="f4")
        skinned = np.zeros((self.H.nb, 6), dtype="f4")
        skin_lbs(self.H.P0, self.H.N0, self.H.J, self.H.W, m_f4.reshape(len(m_f4), 12), skinned, 0, self.H.nb)
        sk_f = skinned.astype(float)
        tgt = np.concatenate([(sk_f[p.bi, :3] * p.bw[..., None]).sum(1) for p in self.plates])
        if len(self.cb):
            b_cap = m_f4[self.cb].astype(float)
            ca = np.einsum("nij,nj->ni", b_cap[:, :, :3], self.ca) + b_cap[:, :, 3]
            cb = np.einsum("nij,nj->ni", b_cap[:, :, :3], self.cc) + b_cap[:, :, 3]
        else:
            ca = np.zeros((0, 3), dtype=float)
            cb = np.zeros((0, 3), dtype=float)
        return tgt, ca, cb, sk_f[self.fid]

    def _between_rest(self, mat_target: np.ndarray, frac: float) -> np.ndarray:
        head, par = self.H.head, self.H.parent
        n = len(head)
        rot_out = np.zeros((n, 3, 3))
        j_out = np.zeros((n, 3))
        trans = mat_target[:, :3, 3].astype(float)
        rot_m = mat_target[:, :3, :3].astype(float)
        world_j = np.einsum("nij,nj->ni", rot_m, head) + trans
        rel = np.array([rot_m[p].T @ rot_m[i] if p >= 0 else rot_m[i] for i, p in enumerate(par)])
        rel_interp = Rotation.from_rotvec(Rotation.from_matrix(rel).as_rotvec() * frac).as_matrix()
        for i, p in enumerate(par):
            if p < 0:
                rot_out[i] = rel_interp[i]
                j_out[i] = head[i] * (1.0 - frac) + world_j[i] * frac
            else:
                rot_out[i] = rot_out[p] @ rel_interp[i]
                j_out[i] = j_out[p] + rot_out[p] @ (
                    head[i] + (rot_m[p].T @ (world_j[i] - world_j[p]) - (head[i] - head[p])) * frac - head[p]
                )
        return np.concatenate(
            [rot_out, (j_out - np.einsum("nij,nj->ni", rot_out, head))[..., None]], axis=2
        ).astype("f4")

    def run(self) -> tuple[np.ndarray, np.ndarray]:
        n_frames = len(self.t)
        cuts = sorted({int(round((c - self.t[0]) / self.dt)) for c in self.q.get("cuts", ())} | {0})
        cage_hist = np.zeros((n_frames, self.n_cage, 3), dtype=float)
        tgt_hist = np.zeros((n_frames, self.n_cage, 3), dtype=float)
        fric = float(self.q.get("fric", 0.18))
        vmax = float(self.q.get("vmax", 7.0))
        smax = float(self.q.get("stretch", 0.04))
        settle_move, settle_hold = (
            max(1, int(round(float(x) / self.dt))) for x in self.q.get("settle_s", (0.2, 0.2))
        )

        prev_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        for f_idx in range(n_frames):
            if f_idx in cuts or prev_state is None:
                m_f = self.M[f_idx]
                st_a = self._skin_frame(self._between_rest(m_f, 0.0))
                self.X[:] = st_a[0]
                self.V[:] = 0.0
                total_settle = settle_move + settle_hold
                for k_step in range(1, total_settle + 1):
                    u_s = min(k_step / settle_move, 1.0)
                    st_b = self._skin_frame(
                        self._between_rest(m_f, u_s * u_s * (3.0 - 2.0 * u_s)) if u_s < 1.0 else m_f
                    )
                    t_eval = float(self.t[f_idx]) - (total_settle - k_step + 1) * self.dt
                    w0, w1 = self.wind.at(self.X, t_eval), self.wind.at(self.X, t_eval + self.dt)
                    xpbd_plate_step(
                        self.X,
                        self.V,
                        self.w,
                        st_a[0],
                        st_b[0],
                        self.KT,
                        self.E,
                        self.L,
                        self.K,
                        self.KC,
                        self.AN,
                        self.AL,
                        st_a[1],
                        st_a[2],
                        st_b[1],
                        st_b[2],
                        self.ra,
                        self.rb,
                        self.RE,
                        w0,
                        w1,
                        self.drag,
                        self.iso,
                        self.NB,
                        self.FL,
                        self.ME,
                        self.sub,
                        self.dt,
                        self.damp,
                        fric,
                        0.0,
                        vmax,
                        G_ACCEL,
                        smax,
                    )
                    st_a = st_b
                prev_state = st_a
            else:
                st_b = self._skin_frame(self.M[f_idx])
                t_eval = float(self.t[f_idx - 1])
                w0, w1 = self.wind.at(self.X, t_eval), self.wind.at(self.X, t_eval + self.dt)
                xpbd_plate_step(
                    self.X,
                    self.V,
                    self.w,
                    prev_state[0],
                    st_b[0],
                    self.KT,
                    self.E,
                    self.L,
                    self.K,
                    self.KC,
                    self.AN,
                    self.AL,
                    prev_state[1],
                    prev_state[2],
                    st_b[1],
                    st_b[2],
                    self.ra,
                    self.rb,
                    self.RE,
                    w0,
                    w1,
                    self.drag,
                    self.iso,
                    self.NB,
                    self.FL,
                    self.ME,
                    self.sub,
                    self.dt,
                    self.damp,
                    fric,
                    0.0,
                    vmax,
                    G_ACCEL,
                    smax,
                )
                prev_state = st_b
            cage_hist[f_idx] = self.X
            tgt_hist[f_idx] = prev_state[0]

        even = float(self.q.get("even", 1.0))
        if even > 0.0 and n_frames > 2:
            for c_start, c_end in zip(cuts, [*cuts[1:], n_frames], strict=True):
                cage_hist[c_start:c_end] = tgt_hist[c_start:c_end] + gaussian_filter1d(
                    cage_hist[c_start:c_end] - tgt_hist[c_start:c_end], even, axis=0, mode="nearest"
                )

        out_p = np.zeros((n_frames, len(self.fid), 3), dtype="f4")
        out_n = np.zeros((n_frames, len(self.fid), 3), dtype="f4")
        for f_idx in range(n_frames):
            _, _, _, fine_lbs = self._skin_frame(self.M[f_idx])
            p_cur = 0
            for plate in self.plates:
                m_cnt = len(plate.id)
                laid = np.zeros((m_cnt, 3), dtype=float)
                lay_fine(
                    cage_hist[f_idx, plate.o : plate.o + plate.n], plate.I, plate.S, plate.A, plate.B, plate.O, laid
                )
                lbs_seg = fine_lbs[p_cur : p_cur + m_cnt]
                w_mix = plate.mix[:, None]
                blended_p = lbs_seg[:, :3] * (1.0 - w_mix) + laid * w_mix
                blended_p[:, 2] = np.maximum(blended_p[:, 2], 0.002)
                nrm_c = welded_normals(blended_p, plate.F, plate.weld, plate.nw)
                blended_n = lbs_seg[:, 3:] * (1.0 - w_mix) + nrm_c * w_mix
                blended_n /= np.linalg.norm(blended_n, axis=1, keepdims=True) + 1e-12
                out_p[f_idx, p_cur : p_cur + m_cnt] = blended_p.astype("f4")
                out_n[f_idx, p_cur : p_cur + m_cnt] = blended_n.astype("f4")
                p_cur += m_cnt
        return out_p, out_n


def write_cloth_npz(
    path: str | Path,
    index: np.ndarray,
    pts: np.ndarray,
    nrms: np.ndarray,
    times: Sequence[float] | np.ndarray,
    *,
    cues_sha256: str,
) -> Path:
    """Atomically write solved cloth trajectory `.npz` stamped with `cues_sha256` provenance."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez(
        tmp,
        index=np.asarray(index, dtype="i4"),
        P=np.asarray(pts, dtype="f4"),
        N=np.asarray(nrms, dtype="f4"),
        t=np.asarray(times, dtype=float),
        cues_sha256=np.array(str(cues_sha256)),
    )
    tmp.replace(out)
    return out


def verify_cloth_provenance(cloth_npz: str | Path | Mapping[str, Any], table: CueTable) -> dict[str, np.ndarray]:
    """Load cloth `.npz` and enforce that its recorded `cues_sha256` matches `table.sha256`."""
    if isinstance(cloth_npz, (str, Path)):
        with np.load(cloth_npz, allow_pickle=False) as zf:
            data = {k: zf[k] for k in zf.files}
    else:
        data = dict(cloth_npz)
    recorded = str(data["cues_sha256"].item()) if "cues_sha256" in data else ""
    if not recorded or recorded != table.sha256:
        raise ValueError(
            f"布キャッシュの cues_sha256 がきっかけの表と一致しません（記録: {recorded or '無し'} / 現在: {table.sha256}）。"
            "布を計算し直してください"
        )
    return data


def cloth_pose_accessor(
    cloth_npz: str | Path, table: CueTable
) -> Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return a validated per-frame cloth `(index, P[frame], N[frame])` accessor."""
    verified = verify_cloth_provenance(cloth_npz, table)
    idx = verified["index"]
    pts = verified["P"]
    nrms = verified["N"]
    return lambda frame_i: (idx, pts[min(max(frame_i, 0), len(pts) - 1)], nrms[min(max(frame_i, 0), len(nrms) - 1)])
