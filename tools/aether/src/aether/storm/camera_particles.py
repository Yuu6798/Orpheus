"""Multi-shot cue-coupled camera (`camera/0.1`), stateless analytical particles, and common cue-to-look bridges."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

from .cues import CueTable, Line

GRAVITY = np.array([0.0, 0.0, -9.8])


def _keyed(rows: Sequence[Sequence[float]]) -> Callable[[float], np.ndarray]:
    arr = np.array(rows, dtype=float)
    if len(arr) == 1:
        row = arr[0, 1:].copy()
        return lambda _t: row.copy()
    interp = PchipInterpolator(arr[:, 0], arr[:, 1:], axis=0)
    t_min, t_max = float(arr[0, 0]), float(arr[-1, 0])
    return lambda t: np.asarray(interp(min(max(t, t_min), t_max)), dtype=float)


def look_axes(
    eye: Sequence[float] | np.ndarray,
    at: Sequence[float] | np.ndarray,
    roll: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(right, up, forward)` world unit vectors."""
    eye_v = np.asarray(eye, dtype=float)
    fwd = np.asarray(at, dtype=float) - eye_v
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, (0.0, 0.0, 1.0))
    r_norm = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0]) if r_norm < 1e-8 else right / r_norm
    up = np.cross(right, fwd)
    ang = math.radians(roll)
    ca, sa = math.cos(ang), math.sin(ang)
    return right * ca + up * sa, up * ca - right * sa, fwd


class StormCamera:
    """Multi-shot camera (`camera/0.1`) with anchor tracking and `cues/0.1` angular/positional shake."""

    def __init__(
        self,
        src: str | Path | Mapping[str, Any],
        anchors: Mapping[str, Callable[[float], Any]] | None = None,
        table: CueTable | None = None,
    ) -> None:
        data = json.loads(Path(src).read_text(encoding="utf-8")) if isinstance(src, (str, Path)) else dict(src)
        if data.get("schema") != "camera/0.1":
            raise ValueError("カメラの表の版が違います（camera/0.1 が必要です）")
        self.shots = [
            (float(q["t0"]), float(q["t1"]), q.get("follow"), _keyed(q["rows"]), dict(q)) for q in data["shots"]
        ]
        self.anchors = dict(anchors or {})
        self.table = table
        self.hand = float(data.get("hand_m", 0.004))
        self.kick = float(data.get("kick_m", 0.05))
        self.default_bolt_deg = float(data.get("bolt_shake_deg", 0.0))

    def shot(self, t: float) -> tuple[float, float, Any, Callable[[float], np.ndarray], dict[str, Any]]:
        for item in self.shots:
            if item[0] - 1e-9 <= t < item[1] - 1e-9:
                return item
        return self.shots[-1]

    def cuts(self) -> list[float]:
        return [item[0] for item in self.shots[1:]]

    def shake(self, t: float) -> float:
        if self.table is None:
            return 0.0
        amp = strongest = 0.0
        for q in self.table.cues:
            u = t - float(q["time_s"])
            if u < 0.0:
                break
            gain = float(q.get("shake", 1.0))
            span = float(q.get("shake_s", 0.6 if q["kind"] == "landing" else 0.5))
            if gain <= 0.0 or u >= span:
                continue
            if q["kind"] == "landing":
                amp += gain * float(q["strength"]) * 0.75 * (1.0 - u / span) ** 2
            elif (
                q["kind"] == "bolt" and not q.get("steady") and float(q["strength"]) > 1.2 and "shake_deg" not in q
            ):
                strongest = max(strongest, gain * 0.09 * float(q["strength"]) * (1.0 - u / span) ** 2)
        return (amp + strongest) * self.kick

    def turn(self, t: float) -> np.ndarray:
        """Angular camera shake `(right_rad, up_rad)` shaking foreground and background uniformly."""
        ang = np.zeros(2, dtype=float)
        strongest = 0.0
        if self.table is None:
            return ang
        for q in self.table.cues:
            u = t - float(q["time_s"])
            if u < 0.0:
                break
            deg = float(q.get("shake_deg", 0.0))
            if deg == 0.0 and self.default_bolt_deg > 0.0 and q["kind"] == "bolt" and not q.get("steady"):
                if float(q["strength"]) > 1.2 and float(q.get("shake", 1.0)) > 0.0:
                    deg = self.default_bolt_deg * float(q["strength"])
            span = float(q.get("shake_s", 1.0))
            if deg != 0.0 and u < span:
                size = math.radians(deg) * (1.0 - u / span) ** 2
                if abs(size) > strongest:
                    strongest = abs(size)
                    ang = size * np.array([0.55 * math.sin(60.0 * u), -math.sin(47.0 * u)])
        return ang

    def at(self, t: float, ts: float | None = None) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        _, _, follow, fn, q = self.shot(t)
        vals = fn(t)
        eye = vals[:3].copy()
        target = vals[3:6].copy()
        if follow:
            origin = (
                np.asarray(self.anchors[str(follow)](t), dtype=float)
                if str(follow) in self.anchors
                else np.array(q.get("at_m", (0.0, 0.0, 0.0)), dtype=float)
            )
            eye = eye + origin
            target = target + origin
        t_shake = t if ts is None else ts
        sh = self.shake(t_shake) * float(q.get("shake", 1.0))
        wobble = np.array(
            [
                math.sin(61.0 * t_shake) + 0.6 * math.sin(97.0 * t_shake + 1.0),
                math.sin(71.0 * t_shake + 2.0),
                math.sin(83.0 * t_shake + 0.5),
            ]
        ) * sh + np.array(
            [math.sin(1.3 * t_shake), math.sin(1.7 * t_shake + 1.0), math.sin(1.1 * t_shake + 2.0)]
        ) * self.hand * float(q.get("hand", 1.0))
        ang = self.turn(t_shake)
        if ang.any():
            delta = target - eye
            dist = float(np.linalg.norm(delta))
            right_v, up_v, _ = look_axes(eye, target)
            target = target + dist * (right_v * ang[0] + up_v * ang[1])
        return eye + wobble, target + wobble * 0.6, float(vals[6]), float(vals[7]), float(vals[8]), float(vals[9])


look = look_axes


def _fly(
    pos: np.ndarray,
    vel: np.ndarray,
    u: np.ndarray,
    drag: np.ndarray,
    g: np.ndarray = GRAVITY,
    wind: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    k = np.maximum(drag, 1e-3)[:, None]
    exp_k = np.exp(-k * u[:, None])
    v_inf = np.asarray(g, dtype=float) / k + np.asarray(wind, dtype=float)
    return pos + v_inf * u[:, None] + (vel - v_inf) * (1.0 - exp_k) / k, v_inf + (vel - v_inf) * exp_k


class _ParticleGroup:
    def __init__(
        self,
        t0: float,
        pos: Any,
        vel: Any,
        birth: Any,
        life: Any,
        size: Any,
        drag: Any,
        col: Any,
        alpha: Any,
        kind: int,
        *,
        lit: float = 0.0,
        g: Sequence[float] = (0.0, 0.0, -9.8),
        stretch: float = 0.0,
        fade: tuple[float, float] = (0.05, 0.5),
        grow: float = 0.0,
        wind: Sequence[float] = (0.0, 0.0, 0.0),
        spin: float = 0.0,
        bounce: float = 0.0,
        floor: float = 0.0,
        die: bool = False,
        power: Callable[[float], float] | None = None,
        rnd: np.ndarray | None = None,
    ) -> None:
        pos_a = np.asarray(pos, dtype=float)
        n = len(pos_a)

        def _bc(val: Any) -> np.ndarray:
            return np.broadcast_to(np.asarray(val, dtype=float), (n,)).copy()

        self.t0 = float(t0)
        self.p = pos_a
        self.v = np.asarray(vel, dtype=float)
        self.b = _bc(birth)
        self.L = _bc(life)
        self.s = _bc(size)
        self.k = _bc(drag)
        self.a = _bc(alpha)
        self.c = np.broadcast_to(np.asarray(col, dtype=float), (n, 3)).copy()
        self.kind = int(kind)
        self.lit = float(lit)
        self.g = np.asarray(g, dtype=float)
        self.st = float(stretch)
        self.fade = fade
        self.grow = float(grow)
        self.wind = wind
        self.spin = float(spin)
        self.bounce = float(bounce)
        self.floor = float(floor)
        self.die = bool(die)
        self.power = power
        self.r = np.random.default_rng(n * 7 + int(self.t0 * 1000)).random(n) if rnd is None else rnd
        self.end = self.t0 + float((self.b + self.L).max())

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        u = t - self.t0 - self.b
        idx = np.flatnonzero((u >= 0.0) & (u < self.L))
        if not len(idx):
            return None
        u_i = u[idx]
        pos_i, vel_i = _fly(self.p[idx], self.v[idx], u_i, self.k[idx], self.g, self.wind)
        frac = u_i / self.L[idx]
        alpha = (
            self.a[idx]
            * np.clip(frac / max(self.fade[0], 1e-4), 0.0, 1.0)
            * np.clip((1.0 - frac) / max(1.0 - self.fade[1], 1e-4), 0.0, 1.0)
        )
        if self.bounce > 0.0:
            low = pos_i[:, 2] < self.floor
            pos_i[low, 2] = self.floor + (self.floor - pos_i[low, 2]) * self.bounce * np.exp(-3.0 * frac[low])
            vel_i[low, 2] *= -self.bounce
        elif self.die:
            alpha = alpha * (pos_i[:, 2] > self.floor)
        if self.power is not None:
            alpha = alpha * self.power(t)
        sz = self.s[idx] * (1.0 + self.grow * frac)
        keep = alpha > 0.002
        if not keep.any():
            return None
        cnt = int(keep.sum())
        out_p = np.c_[pos_i[keep], sz[keep]]
        out_v = np.c_[vel_i[keep] * self.st, self.r[idx][keep] * 6.28 + self.spin * u_i[keep]]
        out_c = np.c_[self.c[idx][keep], alpha[keep]]
        out_k = np.c_[np.full(cnt, self.kind), np.full(cnt, self.lit), self.r[idx][keep], np.zeros(cnt)]
        return out_p, out_v, out_c, out_k


def _ring_samples(
    rng: np.random.Generator, count: int, radius: float, jitter: float = 0.12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ang = rng.uniform(0.0, 2.0 * math.pi, count)
    rad = radius * (1.0 + jitter * rng.normal(size=count))
    return (
        ang,
        np.c_[np.cos(ang) * rad, np.sin(ang) * rad, np.zeros(count)],
        np.c_[np.cos(ang), np.sin(ang), np.zeros(count)],
    )


class StormParticles:
    """Stateless analytical particle evaluator driven by `CueTable`."""

    def __init__(self, table: CueTable, water: float = 0.0, amount: float = 1.0) -> None:
        self.T = table
        self.z = float(water)
        self.groups: list[_ParticleGroup] = []
        self.live: list[tuple[dict[str, Any], np.ndarray]] = []
        self.leaf: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray] | None = None
        self.peb: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        for q in table.cues:
            handler = getattr(self, f"_on_{q['kind']}", None)
            if handler is not None:
                handler(q, np.random.default_rng(int(q["seed"]) * 613 + 11), amount)
        self.groups.sort(key=lambda grp: grp.t0)

    def _add(self, *args: Any, **kwargs: Any) -> None:
        self.groups.append(_ParticleGroup(*args, **kwargs))

    def _on_landing(self, q: dict[str, Any], rng: np.random.Generator, amount: float) -> None:
        origin = np.array(q.get("origin_m", (0.0, 0.0, 0.0)), dtype=float)
        rad = float(q.get("radius_m", 0.8))
        strength = float(q["strength"]) * float(q.get("splash", 1.0))
        t0 = float(q["time_s"])
        col = (0.82, 0.82, 1.0)
        n1 = max(1, int(3200 * strength * amount))
        ang, pos, dirs = _ring_samples(rng, n1, rad, 0.10)
        lobe = 0.62 + 0.38 * np.cos(ang * 14.0 + 1.8 * np.sin(ang * 3.0))
        up1 = (1.8 + 6.8 * rng.random(n1) ** 1.45) * lobe * (strength**0.5)
        vel1 = (
            dirs * (rng.uniform(0.6, 2.5, n1) * (1.12 - 0.09 * up1))[:, None]
            + np.c_[np.zeros((n1, 2)), up1]
            + rng.normal(size=(n1, 3)) * 0.20
        )
        self._add(
            t0,
            origin + pos,
            vel1,
            rng.uniform(0.0, 0.06, n1),
            rng.uniform(0.75, 1.65, n1),
            rng.uniform(0.0030, 0.0092, n1) * rng.choice([0.7, 1.0, 1.7], n1, p=[0.48, 0.38, 0.14]),
            0.34,
            col,
            0.92,
            1,
            lit=1.05,
            stretch=0.022,
            die=True,
            floor=self.z,
            fade=(0.01, 0.9),
        )
        n_crown = max(1, int(1800 * strength * amount))
        ang2, pos2, dirs2 = _ring_samples(rng, n_crown, rad * 1.12, 0.06)
        crown_lobe = 0.50 + 0.50 * np.maximum(0.0, np.cos(ang2 * 16.0 + 1.4 * np.sin(ang2 * 4.0))) ** 0.7
        up2 = (2.2 + 4.8 * rng.random(n_crown) ** 1.2) * (0.55 + 0.65 * crown_lobe) * (strength**0.45)
        vel2 = (
            dirs2 * rng.uniform(1.1, 2.9, n_crown)[:, None]
            + np.c_[np.zeros((n_crown, 2)), up2]
            + rng.normal(size=(n_crown, 3)) * 0.16
        )
        self._add(
            t0,
            origin + pos2 + [0.0, 0.0, 0.04],
            vel2,
            rng.uniform(0.0, 0.045, n_crown),
            rng.uniform(0.45, 0.95, n_crown),
            rng.uniform(0.0045, 0.0125, n_crown),
            0.55,
            (0.88, 0.86, 1.05),
            0.88,
            1,
            lit=1.1,
            stretch=0.032,
            die=True,
            floor=self.z,
            fade=(0.01, 0.82),
        )

    def _on_step(self, q: dict[str, Any], rng: np.random.Generator, amount: float) -> None:
        origin = np.array(q.get("origin_m", (0.0, 0.0, 0.0)), dtype=float)
        cnt = max(1, int(160 * float(q["strength"]) * amount))
        _, pos, dirs = _ring_samples(rng, cnt, 0.07, 0.5)
        self._add(
            float(q["time_s"]),
            origin + pos,
            dirs * rng.uniform(0.2, 1.1, cnt)[:, None] + np.c_[np.zeros((cnt, 2)), rng.uniform(0.3, 1.5, cnt)],
            rng.uniform(0.0, 0.05, cnt),
            rng.uniform(0.2, 0.5, cnt),
            rng.uniform(0.0012, 0.0040, cnt),
            0.5,
            (0.8, 0.8, 1.0),
            0.8,
            1,
            lit=1.0,
            stretch=0.008,
            die=True,
            floor=self.z,
        )

    def _on_bolt(self, q: dict[str, Any], rng: np.random.Generator, amount: float) -> None:
        if q.get("steady") or ("to_m" not in q and "dir" in q):
            return
        strength = float(q["strength"])
        if strength < 0.12 or "to_m" not in q:
            return
        t0 = float(q["time_s"])
        origin = self.T.point(q["to_m"], t0) + [0.0, 0.0, 0.02]
        col = np.array(q["colour"], dtype=float)
        cnt = max(1, int((34 if strength > 0.4 else 12) * min(strength, 2.0) * amount))
        dirs = rng.normal(size=(cnt, 3))
        dirs[:, 2] = np.abs(dirs[:, 2]) * 1.3
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        scale = min(1.0, strength) ** 0.5
        self._add(
            t0,
            np.tile(origin, (cnt, 1)),
            dirs * (rng.uniform(0.8, 5.6, cnt) * scale)[:, None],
            rng.uniform(0.0, 0.10, cnt),
            rng.uniform(0.18, 0.70, cnt),
            rng.uniform(0.0035, 0.0085, cnt) * (0.5 + 0.5 * scale),
            1.1,
            col * 5.0 + 2.6,
            1.0,
            0,
            stretch=0.030,
            bounce=0.35,
            fade=(0.01, 0.35),
            floor=self.z + 0.01,
        )

    def _on_crawl(self, q: dict[str, Any], rng: np.random.Generator, amount: float) -> None:
        if float(q["strength"]) < 0.2:
            return
        pts = np.array([self.T.point(p, float(q["time_s"])) for p in q["via_m"]], dtype=float)
        cnt = max(1, int(18 * amount))
        frac = rng.random(cnt)
        idx = np.minimum((frac * (len(pts) - 1)).astype(int), len(pts) - 2)
        w = (frac * (len(pts) - 1) - idx)[:, None]
        origin = pts[idx] * (1.0 - w) + pts[idx + 1] * w
        col = np.array(q["colour"], dtype=float)
        up_k = (float(q.get("up", 0.3)) * 2.2) ** 0.5
        self._add(
            float(q["time_s"]),
            origin,
            np.c_[rng.normal(size=(cnt, 2)) * 0.7 * up_k, rng.uniform(0.4, 2.4, cnt) * up_k],
            frac * float(q.get("grow_s", 0.5 * float(q["life_s"]))) + rng.random(cnt) * float(q["life_s"]) * 0.4,
            rng.uniform(0.14, 0.42, cnt),
            rng.uniform(0.0022, 0.0045, cnt) * (0.6 + 0.8 * float(q["strength"])),
            1.0,
            col * 5.0 + 2.0,
            1.0,
            0,
            stretch=0.024,
            bounce=0.3,
            fade=(0.01, 0.35),
            floor=float(pts[:, 2].min()),
        )

    def _on_motes(self, q: dict[str, Any], rng: np.random.Generator, amount: float) -> None:
        cnt = max(1, int(int(q.get("count", 200)) * amount))
        rad = float(q.get("radius_m", 2.5))
        ang = rng.uniform(0.0, 6.283, cnt)
        pos = np.c_[np.cos(ang), np.sin(ang), np.zeros(cnt)] * (rad * np.sqrt(rng.random(cnt)))[:, None]
        col = np.array(q["colour"], dtype=float)
        life = rng.uniform(1.4, 3.0, cnt)
        up_s = float(q.get("up", 1.0))
        self._add(
            float(q["time_s"]),
            np.array(q.get("origin_m", (0.0, 0.0, 0.0)), dtype=float) + pos,
            np.c_[rng.normal(size=(cnt, 2)) * 0.08, rng.uniform(0.08, 0.5, cnt) * up_s],
            rng.uniform(0.0, max(float(q["life_s"]) - 1.4, 0.01), cnt),
            life,
            rng.uniform(0.003, 0.0075, cnt),
            0.25,
            col * 2.4 + 0.8,
            rng.uniform(0.25, 1.0, cnt),
            0,
            g=(0.0, 0.0, 0.12 * up_s),
            fade=(0.2, 0.6),
        )

    def _on_rise(self, q: dict[str, Any], rng: np.random.Generator, amount: float) -> None:
        origin = q.get("origin_m", (0.0, 0.0, 0.0))
        self._on_motes(
            {
                **q,
                "count": 260,
                "radius_m": 1.9,
                "up": 2.4,
                "life_s": 2.6,
                "origin_m": [origin[0], origin[1], 0.03],
            },
            rng,
            amount,
        )

    def _on_gather(self, q: dict[str, Any], rng: np.random.Generator, amount: float) -> None:
        cnt = max(1, int(170 * amount))
        rad = rng.uniform(0.8, 3.4, cnt)
        ang = rng.uniform(0.0, 6.283, cnt)
        pos = np.c_[np.cos(ang) * rad, np.sin(ang) * rad, rng.uniform(0.05, 1.2, cnt)]
        life = rng.uniform(0.5, 0.9, cnt)
        origin = np.array(q.get("origin_m", (0.0, 0.0, 0.0)), dtype=float)
        self._add(
            float(q["time_s"]),
            origin + pos,
            -pos / life[:, None] * 0.9,
            rng.uniform(0.0, max(float(q["life_s"]) - 0.5, 0.01), cnt),
            life,
            rng.uniform(0.003, 0.007, cnt),
            0.02,
            np.array(q["colour"], dtype=float) * 3.0 + 1.0,
            0.8,
            0,
            g=(0.0, 0.0, 0.0),
            stretch=0.03,
            fade=(0.3, 0.8),
        )

    def _on_burst(self, q: dict[str, Any], _rng: np.random.Generator, _amount: float) -> None:
        self.live.append((q, np.array(q["colour"], dtype=float)))

    def _on_leaves(self, q: dict[str, Any], rng: np.random.Generator, _amount: float) -> None:
        cnt = int(q.get("count", 40))
        x0, x1, y0, y1 = (float(v) for v in q["area_m"])
        height = float(q.get("height_m", 5.0))
        pos = np.c_[rng.uniform(x0, x1, cnt), rng.uniform(y0, y1, cnt), rng.uniform(0.0, height, cnt)]
        self.leaf = (q, pos, rng.uniform(0.030, 0.062, cnt), rng.random((cnt, 4)))

    def _on_float(self, q: dict[str, Any], rng: np.random.Generator, _amount: float) -> None:
        cnt = int(q.get("count", 120))
        r0 = float(q.get("inner_m", 1.15))
        r1 = float(q["radius_m"])
        rad = np.sqrt(rng.uniform(min(r0 * r0, r1 * r1), r1 * r1, cnt))
        ang = rng.uniform(0.0, 6.283, cnt)
        xy = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
        heights = rng.uniform(0.06, 0.36, cnt) * (1.15 - 0.35 * rad / max(r1, 1.0))
        self.peb = (q, xy, heights, rng.uniform(0.010, 0.028, cnt), rng.random((cnt, 4)))

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        out = [res for grp in self.groups if grp.t0 <= t < grp.end for res in (grp.at(t),) if res is not None]
        for q, col in self.live:
            amp_v = self.T.amp(q, t) * float(q["strength"])
            if amp_v > 0.0:
                origin = self.T.point(q["origin_m"], t)
                g_rad = float(q.get("glow_m", 1.25))
                radii = [g_rad, g_rad * 0.336, g_rad * 0.12]
                out.append(
                    (
                        np.c_[np.tile(origin, (3, 1)), radii],
                        np.zeros((3, 4)),
                        np.c_[
                            np.array([col * 0.42, col * 1.6 + 0.2, col * 3.0 + 5.0]) * (0.6 + 0.5 * amp_v),
                            [0.8, 0.9, 1.0],
                        ],
                        np.zeros((3, 4)),
                    )
                )
        if self.leaf is not None:
            q, pos, sz, rnd = self.leaf
            u = t - float(q["time_s"])
            if -0.5 <= u < float(q["life_s"]):
                u_pos = max(u, 0.0)
                x0, x1, _y0, _y1 = (float(v) for v in q["area_m"])
                height = float(q.get("height_m", 5.0))
                wind = q.get("wind_m", (0.55, 0.0))
                h = (pos[:, 2] - (0.45 + 0.4 * rnd[:, 0]) * u_pos) % height
                x = x0 + (
                    pos[:, 0] - x0 + float(wind[0]) * u_pos + 0.35 * np.sin(1.3 * u_pos + 6.0 * rnd[:, 1])
                ) % max(x1 - x0, 1e-3)
                y = pos[:, 1] + float(wind[1]) * u_pos + 0.22 * np.sin(1.1 * u_pos + 6.0 * rnd[:, 2])
                cnt = len(pos)
                palette = np.array(
                    [[0.72, 0.045, 0.028], [0.85, 0.11, 0.032], [0.54, 0.024, 0.022], [0.88, 0.19, 0.042]]
                )
                tint = palette[(rnd[:, 3] * 4).astype(int) % 4]
                flat = 0.52 + 0.48 * np.abs(np.sin(2.1 * u_pos + 6.0 * rnd[:, 1]))
                out.append(
                    (
                        np.c_[x, y, h + 0.08, sz * flat],
                        np.c_[np.zeros((cnt, 3)), 6.28 * rnd[:, 0] + 1.7 * u_pos],
                        np.c_[tint, np.ones(cnt)],
                        np.c_[np.full(cnt, 3.0), np.full(cnt, 0.65), rnd[:, 1], np.zeros(cnt)],
                    )
                )
        if self.peb is not None:
            q, xy, heights, sz, rnd = self.peb
            u = t - float(q["time_s"])
            life = float(q["life_s"])
            after = u - life
            if 0.0 <= u < life + 1.0:
                ease_v = np.clip((u - 0.5 * rnd[:, 0]) / 0.9, 0.0, 1.0)
                ease_v = ease_v * ease_v * (3.0 - 2.0 * ease_v)
                z = self.z - 0.05 + ease_v * heights + 0.02 * ease_v * np.sin(2.3 * u + 6.0 * rnd[:, 1])
                xyz = np.c_[xy, z]
                if after > 0.0:
                    blast = np.c_[xy, 0.9 + 0.5 * rnd[:, 2]]
                    blast /= np.maximum(np.linalg.norm(blast, axis=1, keepdims=True), 1e-9)
                    xyz = xyz + blast * 7.5 * after + np.array([0.0, 0.0, -4.9 * after * after])
                cnt = len(xy)
                ok = xyz[:, 2] > self.z - 0.02
                out.append(
                    (
                        np.c_[xyz, sz][ok],
                        np.c_[np.zeros((cnt, 3)), 6.28 * rnd[:, 3] + 0.9 * u][ok],
                        np.c_[np.tile([0.20, 0.19, 0.27], (cnt, 1)) * (0.6 + 0.8 * rnd[:, 1:2]), np.ones(cnt)][ok],
                        np.c_[np.full(cnt, 4.0), np.ones(cnt), rnd[:, 2], np.zeros(cnt)][ok],
                    )
                )
        if not out:
            empty = np.zeros((0, 4), dtype="f4")
            return empty, empty.copy(), empty.copy(), empty.copy()
        return (
            np.concatenate([item[0] for item in out]).astype("f4"),
            np.concatenate([item[1] for item in out]).astype("f4"),
            np.concatenate([item[2] for item in out]).astype("f4"),
            np.concatenate([item[3] for item in out]).astype("f4"),
        )


def waves_from_cues(
    table: CueTable,
    t: float,
    *,
    body_crown_m: float = 0.15,
    strike_crown_m: float = 0.11,
    step_crown_m: float = 0.010,
    max_waves: int = 10,
) -> list[tuple[float, float, float, float, float, float]]:
    """Derive active water ripple and crown wave tuples directly from `cues/0.1`, prioritized by energy."""
    waves: list[tuple[float, float, float, float, float, float]] = []
    for q in table.cues:
        age = t - float(q["time_s"])
        if not (0.0 <= age < 5.5):
            continue
        kind = q["kind"]
        if kind == "landing":
            pt = table.point(q.get("origin_m", (0.0, 0.0, 0.0)), float(q["time_s"]))
            default_crown = (body_crown_m if q.get("body") else strike_crown_m) * float(q["strength"])
            crown_h = float(q.get("wave_m", default_crown))
            waves.append(
                (float(pt[0]), float(pt[1]), age, float(q["strength"]), float(q.get("radius_m", 0.12)), crown_h)
            )
        elif kind == "step":
            pt = table.point(q.get("origin_m", (0.0, 0.0, 0.0)), float(q["time_s"]))
            waves.append(
                (
                    float(pt[0]),
                    float(pt[1]),
                    age,
                    float(q["strength"]),
                    float(q.get("radius_m", 0.12)),
                    float(q.get("wave_m", step_crown_m)),
                )
            )
        elif kind == "ring" and q.get("wave"):
            pt = table.point(q["origin_m"], float(q["time_s"]))
            waves.append((float(pt[0]), float(pt[1]), age, float(q["wave"]), 0.12, 0.0))
        elif kind == "bolt" and q.get("wave_m") and "to_m" in q:
            pt = table.point(q["to_m"], float(q["time_s"]))
            waves.append(
                (float(pt[0]), float(pt[1]), age, min(1.2, float(q["strength"])), 0.18, float(q["wave_m"]))
            )
    if len(waves) > max_waves:
        waves.sort(key=lambda item: -item[3] / (1.0 + item[2]))
        waves = waves[:max_waves]
    return waves


def columns_from_cues(table: CueTable, t: float) -> list[tuple[np.ndarray, float, float, float, float]]:
    """Derive active volumetric light columns directly from `cues/0.1`."""
    cols: list[tuple[np.ndarray, float, float, float, float]] = []
    for q in table.of("column"):
        amp_v = table.amp(q, t) * float(q["strength"])
        if amp_v > 0.004:
            cols.append(
                (
                    table.point(q["origin_m"], t),
                    float(q.get("height_m", 12.0)),
                    float(q["radius_m"]),
                    amp_v * 1.6,
                    float(q["time_s"]),
                )
            )
    return cols


def column_lights_from_cues(
    table: CueTable,
    t: float,
    colour: tuple[float, float, float] = (0.62, 0.46, 1.0),
) -> list[Line]:
    """Emit invisible line-light rods for active volumetric columns so stage and character receive column bounce."""
    return [
        Line(
            np.array([[float(ox), float(oy), 0.1], [float(ox), float(oy), 3.0], [float(ox), float(oy), 9.0]]),
            2.0 * rad,
            2.2 * amp_v,
            colour,
            0,
            "column",
        )
        for (ox, oy, _oz), _h, rad, amp_v, _ts in columns_from_cues(table, t)
    ]


def eval_look_curves(t: float, curves: Mapping[str, Sequence[Sequence[float]]]) -> dict[str, float]:
    """Evaluate declarative `[[time_s, value], ...]` look/exposure curves at time `t`."""
    evaluated: dict[str, float] = {}
    for key_name, pairs in curves.items():
        arr = np.asarray(pairs, dtype=float)
        evaluated[key_name] = float(np.interp(t, arr[:, 0], arr[:, 1]))
    return evaluated
