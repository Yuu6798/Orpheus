"""Procedural 7-layer physical sound synthesizer (`thunder`, `arc`, `charge`, `impact`, `water`, `cloth`, `ambience`).

Synthesizes 48 kHz stereo audio solely from `CueTable` geometry/timing and `StormCamera` listener trajectories
using Ribner-Roy tortuous N-wave acoustics, ISO 9613-1 atmospheric absorption, Minnaert bubble acoustics,
ITU-R BS.1770 `-16 LUFS` loudness mastering, and `cues_sha256` provenance tracking.
"""

from __future__ import annotations

import copy
import json
import math
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, signal
from scipy.io import wavfile

from ._jit import njit
from .camera_particles import StormCamera, look_axes
from .cues import CueTable, amp_of, crooked

SR = 48000
SPEED_OF_SOUND = 340.0
HEAD_RADIUS_M = 0.0875
GRAVITY_MPS2 = 9.81
FAR_EDGES = (60.0, 150.0, 320.0, 650.0, 1100.0, 1800.0)
MODES_BESSEL = (1.841, 3.054, 3.832, 4.201, 5.331)
BAR_MODES = (1.0, 2.756, 5.404, 8.933)
LAYER_LEVELS: dict[str, float] = {
    "thunder": 1.0,
    "arc": 1.0,
    "charge": 1.0,
    "impact": 1.0,
    "water": 1.0,
    "cloth": 1.5,
    "ambience": 0.5,
}


def rng_of(q: Mapping[str, Any], *tag: Any) -> np.random.Generator:
    key_str = "/".join([str(q["id"]), *(str(x) for x in tag)])
    return np.random.default_rng([int(q.get("seed", 1)) & 0x7FFFFFFF, zlib.crc32(key_str.encode())])


def ease(x: Any) -> np.ndarray:
    xc = np.clip(x, 0.0, 1.0)
    return xc * xc * (3.0 - 2.0 * xc)


def norm_v(v: np.ndarray) -> np.ndarray:
    return np.sqrt((v * v).sum(-1))


def smooth_walk(t: Any, rng: np.random.Generator, lo: float = 0.07, hi: float = 0.8, n: int = 9) -> np.ndarray:
    freqs = np.exp(rng.uniform(math.log(lo), math.log(hi), n))
    phases = rng.uniform(0.0, 2.0 * math.pi, n)
    amps = freqs**-0.4
    amps /= math.sqrt(float((amps * amps).sum()) / 2.0)
    return (
        amps[:, None] * np.sin(2.0 * math.pi * freqs[:, None] * np.asarray(t, dtype=float)[None] + phases[:, None])
    ).sum(0)


@njit(cache=True, fastmath=True)
def _bump(y: np.ndarray, sr: float, n0: int, c: float, half_t: float, k: float) -> None:
    i0 = int(math.ceil((c - half_t) * sr)) - n0
    i1 = int(math.floor((c + half_t) * sr)) - n0
    if i0 < 0:
        i0 = 0
    if i1 > y.shape[0] - 1:
        i1 = y.shape[0] - 1
    h = 1.0 / sr
    x0 = (i0 + n0) * h - c
    t2 = half_t * half_t
    for j in range(i1 - i0 + 1):
        x = x0 + j * h
        y[i0 + j] += k * (t2 - x * x)


@njit(cache=True, fastmath=True)
def _nwaves(
    out_y: np.ndarray,
    n0: int,
    sr: float,
    bus: np.ndarray,
    t: np.ndarray,
    width_w: np.ndarray,
    half_t: np.ndarray,
    amp: np.ndarray,
    tau: np.ndarray,
    rise: np.ndarray,
) -> None:
    for i in range(t.shape[0]):
        for ear_i in range(2):
            g = amp[ear_i, i]
            if g == 0.0:
                continue
            w = max(width_w[i], rise[ear_i, i])
            c = t[i] + tau[ear_i, i]
            k = g / (2.0 * half_t[i] * w)
            target = out_y[bus[i], ear_i]
            _bump(target, sr, n0, c - w / 2.0, half_t[i], k)
            _bump(target, sr, n0, c + w / 2.0, half_t[i], -k)


@njit(cache=True, fastmath=True)
def _rings(
    y: np.ndarray,
    n0: int,
    sr: float,
    t: np.ndarray,
    f: np.ndarray,
    d: np.ndarray,
    a: np.ndarray,
    sig: np.ndarray,
    kap: np.ndarray,
    tau: np.ndarray,
    att: np.ndarray,
    ph: np.ndarray,
) -> None:
    n = y.shape[0]
    tp = 2.0 * math.pi
    for i in range(t.shape[0]):
        if a[i] == 0.0:
            continue
        i0 = int(math.ceil(t[i] * sr))
        m = int(6.9 / d[i] * sr) + 1
        j0 = max(0, n0 - i0)
        j1 = min(m, n0 + n - i0)
        for j in range(j0, j1):
            u = (i0 + j) / sr - t[i]
            phase = tp * f[i] * (u + 0.5 * sig[i] * u * u + kap[i] * tau[i] * (1.0 - math.exp(-u / tau[i]))) + ph[i]
            y[i0 + j - n0] += a[i] * math.sin(phase) * math.exp(-d[i] * u) * (1.0 - math.exp(-u / att[i]))


def pan(side: np.ndarray, wide: float = 0.88) -> tuple[np.ndarray, np.ndarray]:
    s = np.clip(side, -1.0, 1.0)
    ang = (s * wide + 1.0) * math.pi / 4.0
    delay = HEAD_RADIUS_M / SPEED_OF_SOUND * (np.arcsin(s) + s) / 2.0
    return np.stack([np.cos(ang), np.sin(ang)]), np.stack([delay, -delay])


def air_db(freq: np.ndarray, deg: float = 15.0, rh: float = 85.0, kpa: float = 101.325) -> np.ndarray:
    f = np.asarray(freq, dtype=float)
    temp = deg + 273.15
    t0 = 293.15
    pr = 101.325
    hum = rh * pr * 10.0 ** (-6.8346 * (273.16 / temp) ** 1.261 + 4.6151) / kpa
    fo = kpa / pr * (24.0 + 4.04e4 * hum * (0.02 + hum) / (0.391 + hum))
    fn = (
        kpa
        / pr
        * (temp / t0) ** -0.5
        * (9.0 + 280.0 * hum * math.exp(-4.170 * ((temp / t0) ** (-1.0 / 3.0) - 1.0)))
    )
    return (
        8.686
        * f**2
        * (
            1.84e-11 * pr / kpa * (temp / t0) ** 0.5
            + (temp / t0) ** -2.5
            * (
                0.01275 * math.exp(-2239.1 / temp) / (fo + f**2 / fo)
                + 0.1068 * math.exp(-3352.0 / temp) / (fn + f**2 / fn)
            )
        )
    )


def through_air(y: np.ndarray, sr: int, metres: float, extra: float = 0.0) -> np.ndarray:
    n = y.shape[-1]
    m = 2 ** int(math.ceil(math.log2(n + 4096)))
    f = np.fft.rfftfreq(m, 1.0 / sr)
    att = 10.0 ** (-(air_db(f) + extra * f / 1e6) * metres / 20.0)
    return np.fft.irfft(np.fft.rfft(y, m, axis=-1) * att, m, axis=-1)[..., :n]


def band(f: np.ndarray, mid: Any, low: float = 1.0, high: float = 1.0) -> np.ndarray:
    x = np.log2(f / mid)
    return np.exp(-0.5 * (x / np.where(x < 0.0, low, high)) ** 2)


class ShotEar:
    """Shake-free camera listener trajectory over a single shot."""

    def __init__(self, cam: StormCamera, idx: int, seconds: float, sr: int, fade: float) -> None:
        shot_q = cam.shots[idx]
        clean = copy.copy(cam)
        clean.shots = [shot_q]
        clean.table = None
        clean.hand = 0.0
        half_f = fade / 2.0
        n = int(round(seconds * sr))
        first = idx == 0
        last = idx == len(cam.shots) - 1
        self.t0 = 0.0 if first else min(shot_q[0], seconds)
        self.t1 = seconds if last else min(shot_q[1], seconds)
        self.T = np.arange(self.t0 - 0.3, self.t1 + 0.3, 1.0 / 120.0)
        samples = [clean.at(float(t)) for t in self.T]
        self.E = np.array([k[0] for k in samples], dtype=float)
        self.R = np.array([look_axes(k[0], k[1], k[3])[0] for k in samples], dtype=float)
        self.L = np.array([k[2:] for k in samples], dtype=float)
        self.n0 = max(0, int(round((self.t0 - half_f) * sr)))
        self.n1 = max(self.n0, min(n, int(round((self.t1 + half_f) * sr))))
        t_arr = np.arange(self.n0, self.n1) / sr
        self.w = np.ones(len(t_arr), dtype=float)
        if not first:
            self.w *= 0.5 - 0.5 * np.cos(np.pi * np.clip((t_arr - self.t0 + half_f) / fade, 0.0, 1.0))
        if not last:
            self.w *= 0.5 + 0.5 * np.cos(np.pi * np.clip((t_arr - self.t1 + half_f) / fade, 0.0, 1.0))

    def _at(self, arr: np.ndarray, t: Any) -> np.ndarray:
        return np.stack([np.interp(t, self.T, arr[:, k]) for k in range(arr.shape[1])], -1)

    def eye(self, t: Any) -> np.ndarray:
        return self._at(self.E, t)

    def right(self, t: Any) -> np.ndarray:
        return self._at(self.R, t)

    def sharp(self, t: Any, r: np.ndarray) -> np.ndarray:
        fov, _, foc, f_num = self._at(self.L, t).T
        fl = 12.0 / np.tan(np.radians(fov) / 2.0)
        foc_c = np.maximum(foc, 0.2)
        return 1.0 / (
            1.0
            + fl
            * fl
            / np.maximum(f_num, 0.5)
            * np.abs(r - foc_c)
            / (np.maximum(r, 0.2) * (foc_c - fl / 1000.0))
            / 200.0
        )


class Ear:
    """Stereo listener receiving speed-of-sound delayed N-waves, damped rings, and spectral noise."""

    def __init__(self, camera: StormCamera, seconds: float, sr: int = SR, fade: float = 0.02) -> None:
        self.sr = sr
        self.seconds = float(seconds)
        self.n = int(round(self.seconds * sr))
        self.shots = [
            ShotEar(camera, i, self.seconds, sr, fade)
            for i in range(len(camera.shots))
            if camera.shots[i][0] < self.seconds
        ]

    def blank(self, *extra_dims: int) -> np.ndarray:
        return np.zeros((*extra_dims, 2, self.n), dtype=float)

    def pose(self, t: Any) -> tuple[np.ndarray, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        eye = np.zeros((len(t_arr), 3), dtype=float)
        right = np.zeros((len(t_arr), 3), dtype=float)
        idx = np.clip(np.searchsorted([q.t0 for q in self.shots], t_arr, "right") - 1, 0, len(self.shots) - 1)
        for i, sh in enumerate(self.shots):
            mask = idx == i
            if mask.any():
                eye[mask] = sh.eye(t_arr[mask])
                right[mask] = sh.right(t_arr[mask])
        return eye, right

    def centre(self) -> np.ndarray:
        return np.mean([q.E.mean(0) for q in self.shots], axis=0)

    @staticmethod
    def place(sh: ShotEar, pts: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = te
        r = np.zeros_like(te)
        for _ in range(3):
            r = norm_v(pts - sh.eye(t))
            t = te + r / SPEED_OF_SOUND
        vec = pts - sh.eye(t)
        return t, r, (vec * sh.right(t)).sum(-1) / np.maximum(r, 1e-6)

    def waves(
        self,
        out_y: np.ndarray,
        pa: np.ndarray,
        pb: np.ndarray,
        te: np.ndarray,
        half_t: np.ndarray,
        gain: np.ndarray,
        *,
        ref: float = 5.0,
        fall: float = 1.0,
        grow: float = 0.25,
        mirror: float = 0.8,
        focus: float = 1.0,
        edges: Sequence[float] = (),
        rise: float = 3.2e-5,
        least: float = 0.7,
        chunk: int = 150000,
    ) -> np.ndarray:
        edges_arr = np.asarray(edges, dtype=float)
        sr = self.sr
        far = norm_v((pa + pb) / 2.0) + 40.0
        for sh in self.shots:
            if sh.n1 <= sh.n0:
                continue
            a0, a1 = sh.n0 / sr, sh.n1 / sr
            pick = np.nonzero((te < a1 + 0.05) & (te + far / SPEED_OF_SOUND > a0 - 0.1))[0]
            tmp: np.ndarray | None = None
            for i in range(0, len(pick), chunk):
                j = pick[i : i + chunk]
                aj, bj = pa[j], pb[j]
                seg_l = norm_v(bj - aj)
                for gm, flip in ((1.0, 1.0), (mirror, -1.0)):
                    if gm == 0.0:
                        continue
                    z_scale = np.array([1.0, 1.0, flip])
                    a_pt, b_pt = aj * z_scale, bj * z_scale
                    t, r, side = self.place(sh, (a_pt + b_pt) / 2.0, te[j])
                    tt = half_t[j] * (np.maximum(r, 1.0) / ref) ** grow
                    eye_t = sh.eye(t)
                    width_w = np.abs(norm_v(b_pt - eye_t) - norm_v(a_pt - eye_t)) / SPEED_OF_SOUND
                    keep = (t + tt + width_w + 0.002 > a0) & (t - tt - width_w - 0.002 < a1) & (gain[j] != 0.0)
                    if not keep.any():
                        continue
                    k = gain[j] * seg_l * gm * (ref / np.maximum(r, least)) ** fall
                    if focus:
                        k = k * sh.sharp(t, r) ** (
                            focus * np.interp(np.log(np.maximum(r, 1.0)), (3.2, 5.0), (1.0, 0.5))
                        )
                    pg, pd = pan(side)
                    hide = np.stack([np.maximum(side, 0.0), np.maximum(-side, 0.0)]) * 1.1e-4 + rise + r * 1.2e-7
                    if tmp is None:
                        tmp = np.zeros((len(edges_arr) + 1, 2, sh.n1 - sh.n0), dtype=float)
                    _nwaves(
                        tmp,
                        sh.n0,
                        float(sr),
                        np.searchsorted(edges_arr, r[keep]),
                        t[keep],
                        width_w[keep],
                        tt[keep],
                        (pg * k)[:, keep],
                        pd[:, keep],
                        hide[:, keep],
                    )
            if tmp is not None:
                out_y[:, :, sh.n0 : sh.n1] += tmp * sh.w
        return out_y

    def rings(
        self,
        y: np.ndarray,
        pts: Any,
        te: np.ndarray,
        freq: Any,
        decay: Any,
        amp: Any,
        *,
        sig: Any = 0.0,
        kap: Any = 0.0,
        tau: Any = 0.03,
        att: Any = 2e-4,
        ref: float = 3.0,
        fall: float = 0.8,
        mirror: float = 0.0,
        focus: float = 0.0,
        ph: Any = 0.0,
    ) -> np.ndarray:
        n = len(te)
        f_a, d_a, a_a, sig_a, kap_a, tau_a, att_a, ph_a = (
            np.broadcast_to(np.asarray(x, dtype=float), (n,)).copy()
            for x in (freq, decay, amp, sig, kap, tau, att, ph)
        )
        pts_a = np.broadcast_to(np.asarray(pts, dtype=float), (n, 3))
        for sh in self.shots:
            a0, a1 = sh.n0 / self.sr, sh.n1 / self.sr
            j = np.nonzero((te < a1) & (te + 6.9 / d_a + 0.4 > a0))[0]
            if not len(j) or sh.n1 <= sh.n0:
                continue
            tmp = np.zeros((2, sh.n1 - sh.n0), dtype=float)
            for gm, flip in ((1.0, 1.0), (mirror, -1.0)):
                if gm == 0.0:
                    continue
                t, r, side = self.place(sh, pts_a[j] * np.array([1.0, 1.0, flip]), te[j])
                pg, pd = pan(side)
                k = a_a[j] * gm * (ref / np.maximum(r, 0.4)) ** fall
                if focus:
                    k = k * sh.sharp(t, r) ** focus
                for ear_i in range(2):
                    hide = np.maximum(side if ear_i == 0 else -side, 0.0)
                    q = k * pg[ear_i] / np.sqrt(1.0 + (f_a[j] / 2200.0 * hide) ** 2)
                    _rings(
                        tmp[ear_i],
                        sh.n0,
                        float(self.sr),
                        t + pd[ear_i],
                        f_a[j],
                        d_a[j],
                        q,
                        sig_a[j],
                        kap_a[j],
                        tau_a[j],
                        att_a[j],
                        ph_a[j],
                    )
            y[:, sh.n0 : sh.n1] += tmp * sh.w
        return y

    def haze(
        self,
        y: np.ndarray,
        t0: float,
        dur: float,
        gain_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        rng: np.random.Generator,
        *,
        pos: Callable[[np.ndarray], Any] | None = None,
        env: Callable[[np.ndarray], np.ndarray] | None = None,
        n_fft: int = 1024,
        ref: float = 3.0,
        fall: float = 0.8,
        alike: float = 0.25,
    ) -> np.ndarray:
        if dur <= 0.0:
            return y
        sr = self.sr
        hop = n_fft // 2
        frames_k = int(math.ceil(dur * sr / hop)) + 1
        freq = np.maximum(np.fft.rfftfreq(n_fft, 1.0 / sr), 1.0)[:, None]
        u = np.arange(frames_k) * hop / sr
        nf = len(freq)
        noise_x = rng.normal(size=(nf, frames_k)) + 1j * rng.normal(size=(nf, frames_k))
        amp = np.broadcast_to(gain_fn(freq, u[None]), (nf, frames_k))
        late = 0.0
        if pos is None:
            noise_z = rng.normal(size=(nf, frames_k)) + 1j * rng.normal(size=(nf, frames_k))
            spec = [noise_x * amp, (alike * noise_x + math.sqrt(1.0 - alike**2) * noise_z) * amp]
        else:
            pts = np.broadcast_to(np.asarray(pos(u), dtype=float), (frames_k, 3))
            eye, right = self.pose(t0 + u)
            vec = pts - eye
            r = np.maximum(norm_v(vec), 0.4)
            side = (vec * right).sum(-1) / r
            pg, pd = pan(side)
            k = (ref / r) ** fall
            late = float(r[0]) / SPEED_OF_SOUND
            spec = [
                noise_x
                * amp
                * (pg[e] * k)
                / np.sqrt(1.0 + (freq / 2200.0 * np.maximum(side if e == 0 else -side, 0.0)) ** 2)
                * np.exp(-2j * np.pi * freq * pd[e])
                for e in range(2)
            ]
        win = np.sin(np.pi * (np.arange(n_fft) + 0.5) / n_fft)[:, None] * math.sqrt(n_fft / 2.0)
        i0 = int(round((t0 + late) * sr)) - hop
        for e in range(2):
            fr = np.fft.irfft(spec[e], n_fft, axis=0) * win
            buf = np.zeros((frames_k + 1) * hop + n_fft, dtype=float)
            even_a = fr[:, ::2].T.reshape(-1)
            odd_b = fr[:, 1::2].T.reshape(-1)
            buf[: len(even_a)] += even_a
            buf[hop : hop + len(odd_b)] += odd_b
            if env is not None:
                uu = (np.arange(len(buf)) - hop) / sr
                buf *= np.where(uu < 0.0, 0.0, env(np.maximum(uu, 0.0)))
            j0, j1 = max(0, -i0), min(len(buf), self.n - i0)
            if j1 > j0:
                y[e, i0 + j0 : i0 + j1] += buf[j0:j1]
        return y


class FixedEar(Ear):
    """World-fixed reference listener at mean camera center for terrain echo impulse drive."""

    def __init__(self, ear: Ear) -> None:
        self.sr = ear.sr
        self.seconds = ear.seconds
        self.n = ear.n
        sh = object.__new__(ShotEar)
        sh.t0, sh.t1 = 0.0, ear.seconds
        sh.T = np.array([0.0, max(ear.seconds, 1e-3)])
        sh.E = np.repeat(ear.centre()[None], 2, axis=0)
        sh.R = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        sh.L = np.array([[50.0, 0.0, 8.0, 8.0], [50.0, 0.0, 8.0, 8.0]])
        sh.n0, sh.n1 = 0, self.n
        sh.w = np.ones(self.n, dtype=float)
        self.shots = [sh]


def field_ir(
    sr: int,
    seed: int,
    sec: float,
    near: tuple[float, float, int, float] = (20.0, 260.0, 2500, 1.5),
    slopes: int = 3,
    slope_m: tuple[float, float] = (330.0, 1150.0),
    slope_gain: float = 0.5,
    extra: float = 6.0,
) -> np.ndarray:
    rng = np.random.default_rng([seed, 4021])
    d0, d1, cnt, pw = near
    d = d0 * (d1 / d0) ** rng.random(cnt)
    az = rng.uniform(0.0, 2.0 * math.pi, cnt)
    amp = rng.normal(size=cnt) * (d / d0) ** -pw * np.sqrt(d / d1)
    dists, azs, amps = [d], [az], [amp]
    for _ in range(slopes):
        m = math.exp(float(rng.uniform(math.log(slope_m[0]), math.log(slope_m[1]))))
        z_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        k = 500
        x = rng.gamma(2.2, 0.07, k)
        dists.append(m * (1.0 + x))
        azs.append(z_ang + rng.normal(0.0, 0.45, k))
        amps.append(rng.normal(size=k) * slope_gain * (m / d0) ** -0.75 * np.exp(-x * 3.0))
    d_all, az_all, a_all = np.concatenate(dists), np.concatenate(azs), np.concatenate(amps)
    t_arr = 2.0 * d_all / SPEED_OF_SOUND
    n = int(sec * sr)
    ir = np.zeros((3, n), dtype=float)
    edges = (0.0, 60.0, 130.0, 260.0, 500.0, 850.0, 1400.0, 1e9)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (d_all >= lo) & (d_all < hi) & (t_arr < sec - 0.01)
        if not mask.any():
            continue
        b = np.zeros((3, n), dtype=float)
        idx = (t_arr[mask] * sr).astype(int)
        for ch, g in enumerate((np.ones(int(mask.sum())), np.cos(az_all[mask]), np.sin(az_all[mask]))):
            np.add.at(b[ch], idx, a_all[mask] * g)
        ir += through_air(b, sr, 2.0 * float(d_all[mask].mean()), extra)
    ir *= ease((sec - np.arange(n) / sr) / (0.25 * sec))
    return ir / max(math.sqrt(float((ir[0] ** 2).sum())), 1e-12)


def echo(ear: Ear, drive: np.ndarray, ir: np.ndarray, gain: float = 1.0, wide: float = 0.85) -> np.ndarray:
    n = ear.n
    m = 2 ** int(math.ceil(math.log2(n + ir.shape[1])))
    d_spec = np.fft.rfft(drive, m)
    w_ch, x_ch, y_ch = np.fft.irfft(d_spec[None] * np.fft.rfft(ir, m, axis=-1), m, axis=-1)[:, :n]
    k = np.arange(0, n + 480, 480)
    _, right = ear.pose(k / ear.sr)
    j = np.arange(n)
    side = x_ch * np.interp(j, k, right[:, 0]) + y_ch * np.interp(j, k, right[:, 1])
    return np.stack([w_ch - wide * side, w_ch + wide * side]) * gain * 0.7071


class Segs:
    """Accumulator of tortuous acoustic N-wave segments."""

    def __init__(self) -> None:
        self.rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def poly(self, pts: np.ndarray, te: Any, half_t: Any, gain: Any) -> None:
        k = len(pts) - 1
        if k > 0:
            self.rows.append(
                (
                    pts[:-1],
                    pts[1:],
                    np.broadcast_to(np.asarray(te, dtype=float), (k,)),
                    np.broadcast_to(np.asarray(half_t, dtype=float), (k,)),
                    np.broadcast_to(np.asarray(gain, dtype=float), (k,)),
                )
            )

    def to(self, ear: Ear, out_y: np.ndarray, **kw: Any) -> np.ndarray:
        if not self.rows:
            return out_y
        packed = tuple(np.concatenate([r[i] for r in self.rows]) for i in range(5))
        return ear.waves(out_y, *packed, **kw)


def _finer(pts: np.ndarray, rng: np.random.Generator, rough: float, steps: int) -> np.ndarray:
    cur = pts
    for _ in range(steps):
        d = cur[1:] - cur[:-1]
        mid = (cur[1:] + cur[:-1]) / 2.0 + rng.normal(size=d.shape) * norm_v(d)[:, None] * rough
        nxt = np.empty((len(cur) + len(mid), 3), dtype=float)
        nxt[0::2] = cur
        nxt[1::2] = mid
        cur = nxt
    return cur


def _rips(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uneven tearing strength along a channel: power-law amplitudes on about 45 % of the segments."""
    return np.minimum((1.0 - rng.random(n)) ** (-1.0 / 1.6), 7.0) * (rng.random(n) < 0.45)


def _lumps(n: int, rng: np.random.Generator, knots: int, amount: float) -> np.ndarray:
    return np.exp(
        amount * np.interp(np.linspace(0.0, knots, n), np.arange(knots + 1), rng.normal(size=knots + 1))
        - 0.5 * amount**2
    )


def _spark_like(table: CueTable, q: Mapping[str, Any]) -> bool:
    pts = table.main(q)
    return float(np.linalg.norm(pts[-1] - pts[0])) < 4.0


def from_cloud(table: CueTable) -> list[dict[str, Any]]:
    return [q for q in table.of("bolt") if not q.get("steady") and not _spark_like(table, q)]


def _sky_path(
    q: Mapping[str, Any],
    main: np.ndarray,
    rng: np.random.Generator,
    metres: tuple[float, float],
) -> list[tuple[np.ndarray, float]]:
    strength = float(q["strength"])
    top = main[0]
    up = (top - main[-1]) / max(float(np.linalg.norm(top - main[-1])), 1e-9)
    h = float(rng.uniform(*metres)) * (0.6 + 0.4 * min(strength / 1.5, 1.5))
    dr = rng.normal(size=2) * 0.24 * h
    end = top + np.array([up[0] * h * 0.5 + dr[0], up[1] * h * 0.5 + dr[1], h])
    trunk = crooked(top, end, rng, 0.15, 8)
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    reach = h * float(rng.uniform(0.6, 1.1))
    deck = crooked(
        end, end + reach * np.array([math.cos(az), math.sin(az), float(rng.uniform(-0.1, 0.15))]), rng, 0.15, 7
    )
    out: list[tuple[np.ndarray, float]] = [(trunk, 1.0), (deck, 0.9)]
    for lo, hi, cnt, amp in ((0.02, 0.12, 3, 0.9), (0.15, 0.9, 2, 0.6)):
        for _ in range(cnt):
            idx = int(rng.uniform(lo, hi) * (len(trunk) - 1))
            z_a = float(rng.uniform(0.0, 2.0 * math.pi))
            br = crooked(
                trunk[idx],
                trunk[idx]
                + h
                * float(rng.uniform(0.10, 0.30))
                * np.array([math.cos(z_a), math.sin(z_a), float(rng.uniform(-0.1, 0.6))]),
                rng,
                0.16,
                6,
            )
            out.append((br, amp))
    return out


def _strikes_center(table: CueTable, q: Mapping[str, Any]) -> bool:
    foot = table.main(q)[-1]
    return any(
        abs(float(q["time_s"]) - float(d["time_s"])) < 0.12
        and float(norm_v(foot - table.point(d.get("origin_m", (0.0, 0.0, 0.0)), float(d["time_s"])))) < 2.0
        for d in table.of("landing")
    )


def thunder(
    table: CueTable,
    ear: Ear,
    sky_m: tuple[float, float] = (900.0, 1700.0),
    sky: float = 1.0,
    hills: float = 0.11,
    tear: float = 1.0,
) -> np.ndarray:
    near_s, fine_s, low_s = Segs(), Segs(), Segs()
    high_s = Segs()
    away: dict[int, Segs] = {}
    here = ear.centre()
    for q in from_cloud(table):
        voice = float(q.get("voice", 1.0))
        roll = float(q.get("rumble", voice))
        if voice <= 0.0 and roll <= 0.0:
            continue
        rng = rng_of(q, "thunder")
        strength = float(q["strength"])
        w = min(0.11, float(q.get("width_m", 0.05)))
        main = table.main(q)
        late = (
            0.0
            if "voice_at" not in q
            else float(q["voice_at"])
            - float(norm_v(main[-1] - ear.pose([float(q["voice_at"])])[0][0])) / SPEED_OF_SOUND
            - float(q["time_s"])
        )
        t0 = float(q["time_s"]) + late
        hz = float(q.get("hz", 18.0))
        t_base = 0.00105 * math.sqrt(strength * w / 0.05)
        crowd = "area_m" in q
        hit = _strikes_center(table, q)
        g0 = 0.25 * strength * (0.45 if crowd else 1.0) * (1.5 if hit else 0.68)
        dist = float(norm_v(main[-1] - here))
        ts_sky = 0.00115 * min(1.5, max(0.8, t_base / 0.00105))
        tgt_near, tgt_fine, tgt_low = near_s, fine_s, low_s
        if dist > 30.0:
            tgt_near = tgt_fine = tgt_low = away.setdefault(round(dist), Segs())
            g0 *= (30.0 / dist) ** 0.6
        gh = g0 * roll
        gv = g0 * voice
        up_paths = _sky_path(q, main, rng_of(q, "sky"), sky_m)
        lead = float(q.get("leader_s", 0.055))
        fine_main = _finer(main, rng, 0.10, 2)
        m_segs = len(fine_main) - 1
        if lead > 0.0 and voice > 0.0 and m_segs > 8:
            k_steps = int(16 + 14 * strength)
            fracs = ((np.arange(k_steps) + rng.random(k_steps)) / k_steps) ** 0.8
            amps = (0.25 + 0.75 * fracs**2) * np.exp(rng.normal(0.0, 0.5, k_steps))
            for fx, amp_l in zip(fracs, amps, strict=True):
                idx = int(fx * (m_segs - 8))
                tgt_fine.poly(
                    fine_main[idx : idx + 8],
                    t0 - lead * (1.0 - fx),
                    float(rng.uniform(6e-5, 2e-4)),
                    tear * gv * 8.0 * amp_l,
                )
        for k_st, (ts, amp_s) in enumerate(table.strokes(q)[: int(q.get("cracks", 99))]):
            te = t0 + ts
            a_st = (
                1.0
                if k_st == 0
                else 0.50 * amp_s**1.4
                + (0.80 * amp_s - 0.50 * amp_s**1.4)
                * (float(np.interp(strength, (0.9, 1.5), (0.0, 1.0))) if hit else 0.0)
            )
            t_cur = t_base * (1.0 if k_st == 0 else 0.55 + 0.35 * amp_s)
            shapes = table._shape(q, te - late, int(ts * hz + 1e-6)) if voice > 0.0 else ()
            for pts, _wide, lev, _ in shapes:
                if lev == 0:
                    pf = _finer(pts, rng, 0.10, 2)
                    n_seg = len(pf) - 1
                    rip = _rips(n_seg, rng)
                    tgt_near.poly(
                        pf,
                        te,
                        t_cur * np.exp(0.18 * rng.normal(size=n_seg)),
                        gv * a_st * _lumps(n_seg, rng, 20, 0.45),
                    )
                    tgt_fine.poly(
                        pf,
                        te + rng.uniform(0.0, 4e-4, n_seg),
                        9e-5 * np.exp(rng.uniform(0.0, 1.35, n_seg)),
                        tear * gv * a_st * 4.6 * rip,
                    )
                elif k_st == 0 or rng.random() < 0.35:
                    pf = _finer(pts, rng, 0.11, 1)
                    n_seg = len(pf) - 1
                    x_amp = a_st * (0.42, 0.24)[lev - 1] * (1.0 if k_st == 0 else 0.5)
                    tgt_near.poly(
                        pf,
                        te + float(rng.uniform(0.0, 0.0015)),
                        t_cur * (0.55, 0.32)[lev - 1],
                        gv * x_amp * _lumps(n_seg, rng, 6, 0.4),
                    )
                    tgt_fine.poly(
                        pf,
                        te + float(rng.uniform(0.0, 0.004)),
                        7e-5 * np.exp(rng.uniform(0.0, 1.2, n_seg)),
                        tear * gv * x_amp * 3.6 * _rips(n_seg, rng),
                    )
            foot = main[-1]
            boom_rows = ((0.003, 0.0034, 4.6), (0.020, 0.0046, 3.8), (0.046, 0.0060, 2.6), (0.085, 0.0072, 1.5))[
                : (0 if voice <= 0.0 else (4 if k_st == 0 else 1))
            ]
            for lag, tl, x_mul in boom_rows:
                tgt_low.poly(
                    np.stack([foot, foot + np.array([0.0, 0.0, 0.5])]),
                    te + lag * float(rng.uniform(0.8, 1.25)),
                    tl * strength**0.3 * float(rng.uniform(0.85, 1.15)),
                    gv * (a_st if k_st == 0 else 0.5 * a_st) * x_mul,
                )
            if k_st < (2 if crowd else 3):
                for pts_u, x_u in up_paths:
                    n_seg = len(pts_u) - 1
                    high_s.poly(
                        pts_u,
                        te,
                        ts_sky * np.exp(0.35 * rng.normal(size=n_seg)),
                        sky * gh * a_st * x_u * 0.46 * _lumps(n_seg, rng, 12, 0.6),
                    )
            if k_st < 2:
                for pts_u, x_u in up_paths[:1] + up_paths[2:6]:
                    low_part = pts_u[norm_v(pts_u - main[-1]) < 170.0]
                    if len(low_part) > 2:
                        pf = _finer(low_part, rng, 0.13, 3)
                        n_seg = len(pf) - 1
                        high_s.poly(
                            pf,
                            te,
                            2.6e-4 * np.exp(rng.uniform(0.0, 1.1, n_seg)),
                            tear * sky * gh * a_st * x_u * 0.60 * _rips(n_seg, rng),
                        )
    bus_y = ear.blank(len(FAR_EDGES) + 1)
    near_s.to(ear, bus_y, edges=FAR_EDGES)
    fine_s.to(ear, bus_y, edges=FAR_EDGES)
    low_s.to(ear, bus_y, edges=FAR_EDGES, fall=0.9)
    high_s.to(ear, bus_y, edges=FAR_EDGES, fall=0.66, grow=0.20, mirror=0.6)
    body = bus_y[0].copy()
    for idx in range(1, len(bus_y)):
        if np.any(bus_y[idx]):
            mid_d = math.sqrt(
                FAR_EDGES[idx - 1] * (FAR_EDGES[idx] if idx < len(FAR_EDGES) else FAR_EDGES[-1] * 1.8)
            )
            body += through_air(bus_y[idx], ear.sr, mid_d, 9.0)
    for d_away, seg_away in away.items():
        raw_a = seg_away.to(ear, ear.blank(1))[0]
        n_a = raw_a.shape[-1]
        m_a = 2 ** int(math.ceil(math.log2(n_a + 4096)))
        f_a = np.fft.rfftfreq(m_a, 1.0 / ear.sr)
        body += np.fft.irfft(
            np.fft.rfft(raw_a, m_a, axis=-1) * 10.0 ** (-0.16 * d_away * (f_a / 1000.0) ** 0.7 / 20.0), m_a, axis=-1
        )[..., :n_a]
    drive_buf = ear.blank(1)
    still = FixedEar(ear)
    near_s.to(still, drive_buf, focus=0.0)
    fine_s.to(still, drive_buf, focus=0.0)
    low_s.to(still, drive_buf, focus=0.0)
    drive = drive_buf[0].sum(0) * 0.7071
    ring = echo(
        ear, drive, field_ir(ear.sr, int(table.raw.get("seed", 7)), 6.0, near=(7.0, 300.0, 3500, 1.25)), hills
    )
    return body + ring


def arc(table: CueTable, ear: Ear, room: float = 0.22) -> np.ndarray:
    seg_z = Segs()
    for q in table.of("crawl", "ring", "web", "bolt"):
        kind = q["kind"]
        burst = bool(q.get("steady"))
        if kind == "bolt" and not burst and not _spark_like(table, q):
            continue
        rng = rng_of(q, "arc")
        t0, life, strength = float(q["time_s"]), float(q["life_s"]), float(q["strength"])
        w = float(q.get("width_m", 0.02))
        hz = float(q.get("hz", 18.0 if kind == "bolt" else 15.0))
        g0 = 0.36 * (strength / 0.5) ** 1.1 * (w / 0.012) ** 0.35 * (1.5 if burst else 1.0)
        rate = float(rng.uniform(48.0, 84.0)) * (1.0 + 0.35 * strength)
        n_grains = int(life * rate * 1.4) + 3
        u_times = np.cumsum(rng.gamma(7.0, 1.0 / 7.0, n_grains) / rate)
        for u in u_times:
            if u >= life:
                break
            amp_u = (
                amp_of(table.strokes(q), float(u), life)
                if (kind == "bolt" and not burst)
                else table.amp(q, t0 + float(u))
            )
            if amp_u < 0.03:
                continue
            shapes = table._shape(q, t0 + float(u), int(u * hz + 1e-6))
            pts = shapes[0][0]
            if len(pts) < 3:
                continue
            m = len(pts) - 1
            c_len = min(m, max(2, int(m * 0.2)))
            start_i = int(rng.random() * max(1, m - c_len))
            sub_p = _finer(pts[start_i : start_i + c_len + 1], rng, 0.14, 1)
            seg_z.poly(sub_p, t0 + float(u), 8e-5 * (w / 0.012) ** 0.3, g0 * amp_u * 1.8)
    bus = ear.blank(1)
    if seg_z.rows:
        seg_z.to(ear, bus, ref=3.0, fall=0.9, mirror=0.75, focus=0.7, rise=5e-5, least=1.5)
    y = bus[0]
    return y + echo(ear, y.sum(0) * 0.7071, field_ir(ear.sr, 11, 1.4, near=(5.0, 120.0, 1600, 1.6), slopes=0), room)


def charge(table: CueTable, ear: Ear) -> np.ndarray:
    y = ear.blank()
    seg_z = Segs()
    for q in table.of("gather"):
        rng = rng_of(q, "gather")
        t0, life, strength = float(q["time_s"]), float(q["life_s"]), float(q["strength"])
        origin = table.point(q["origin_m"], t0)
        ear.haze(
            y,
            t0,
            life,
            lambda f, v, s=strength, lf=life: (
                0.42
                * s
                * band(f, 190.0 * 5.0 ** ((v / max(lf, 1e-3)) ** 1.6), 0.9, 0.7)
                * (v / max(lf, 1e-3)) ** 2.0
            ),
            rng,
            pos=lambda v, o=origin: o + np.array([0.0, 0.0, 0.3]),
            fall=0.35,
        )
    for q in table.of("calm"):
        rng = rng_of(q, "calm")
        origin = table.point(q.get("origin_m", (0.0, 0.0, 0.0)), float(q["time_s"]))
        dur = 0.20
        ear.haze(
            y,
            float(q["time_s"]) - 0.05,
            dur,
            lambda f, v, s=float(q["strength"]), d=dur: (
                0.30
                * s
                * band(f, 1100.0 * 0.10 ** (v / d), 0.7, 0.7)
                * np.sin(np.pi * np.clip(v / d, 0.0, 1.0)) ** 0.8
            ),
            rng,
            pos=lambda _v, o=origin: o + np.array([0.0, 0.0, 0.6]),
        )
    for q in table.of("column"):
        rng = rng_of(q, "column")
        t0, life, strength = float(q["time_s"]), float(q["life_s"]), float(q["strength"])
        origin = table.point(q["origin_m"], t0)
        rad = float(q["radius_m"])
        height = float(q.get("height_m", 10.0))

        def _roar(
            f: np.ndarray, v: np.ndarray, r_col: float = rad, lf: float = life, st: float = strength
        ) -> np.ndarray:
            acc = 0.55 * band(f, 75.0, 1.0, 1.6)
            for j, mode in enumerate(MODES_BESSEL):
                acc = acc + (1.0, 0.7, 0.7, 0.5, 0.4)[j] * 0.8 * band(
                    f, mode * SPEED_OF_SOUND / (2.0 * math.pi * max(r_col, 0.1)), 0.10, 0.10
                )
            return 0.85 * st * acc * ease(v / 0.05) * (1.0 - ease((v - 0.45 * lf) / max(0.55 * lf, 1e-3)))

        ear.haze(
            y,
            t0,
            life,
            _roar,
            rng,
            pos=lambda _v, o=origin, h=height: o + np.array([0.0, 0.0, min(4.0, h / 3.0)]),
            fall=0.5,
        )
        cnt = int(rng.poisson(240 * life))
        if cnt > 0:
            u = np.sort(rng.uniform(0.0, life, cnt))
            ang = rng.uniform(0.0, 6.28, cnt)
            pts = origin + np.stack([rad * np.cos(ang), rad * np.sin(ang), height * rng.random(cnt) ** 2], -1)
            seg_z.rows.append(
                (
                    pts - [0.0, 0.0, 0.1],
                    pts + [0.0, 0.0, 0.1],
                    t0 + u,
                    rng.uniform(3e-5, 1.1e-4, cnt),
                    0.05 * strength * ease(u / 0.05) * (1.0 - u / max(life, 1e-3)),
                )
            )
    bus = ear.blank(1)
    seg_z.to(ear, bus, ref=4.0, fall=0.35, mirror=0.7, focus=0.0)
    return y + bus[0]


def _bubble_f(a: np.ndarray) -> np.ndarray:
    return math.sqrt(3.0 * 1.4 * 101325.0 / 1000.0) / (2.0 * math.pi * a)


def _bubbles(
    ear: Ear,
    y: np.ndarray,
    pts: np.ndarray,
    te: np.ndarray,
    radii: np.ndarray,
    gain: np.ndarray,
    rng: np.random.Generator,
) -> None:
    d = (0.13 / radii + 0.0072 * radii**-1.5) * (1.0 + 1.6 * np.clip((radii - 3e-3) / 6e-3, 0.0, 1.0))
    ear.rings(
        y,
        pts,
        te,
        _bubble_f(radii),
        d,
        gain * (radii / 3e-3) ** 1.5,
        sig=rng.uniform(0.0, 0.16, len(radii)) * d,
        att=np.maximum(1.5e-4, 0.6 / _bubble_f(radii)),
    )


def impact(table: CueTable, ear: Ear, room: float = 0.30) -> np.ndarray:
    y = ear.blank()
    seg_z = Segs()
    for q in table.of("landing"):
        t0, strength = float(q["time_s"]), float(q["strength"])
        origin = table.point(q.get("origin_m", (0.0, 0.0, 0.0)), t0)
        freqs = np.array([43.0, 69.0, 112.0, 171.0]) if q.get("body") else np.array([36.0, 58.0, 91.0, 140.0])
        decays = np.array([7.5, 13.0, 24.0, 40.0]) if q.get("body") else np.array([5.0, 8.0, 15.0, 28.0])
        amps = np.array([1.1, 1.1, 0.85, 0.50]) * strength
        ear.rings(
            y,
            origin,
            np.full(4, t0),
            freqs,
            decays,
            amps,
            kap=np.array([1.3, 0.9, 0.6, 0.4]),
            tau=0.03,
            att=0.0022,
            ref=3.0,
            fall=0.45,
        )
        seg_z.poly(np.stack([origin, origin + [0.0, 0.0, 0.15]]), t0, 0.0015, 5.5 * strength)
    bus = ear.blank(1)
    seg_z.to(ear, bus, ref=3.0, fall=0.75, mirror=0.6, focus=0.0, least=2.0)
    y = y + bus[0]
    return y + echo(
        ear,
        y.sum(0) * 0.7071,
        field_ir(ear.sr, 17, 2.0, near=(7.0, 200.0, 2000, 1.5), slopes=2, slope_gain=0.3),
        room,
    )


def water(table: CueTable, ear: Ear, room: float = 0.16) -> np.ndarray:
    y = ear.blank()
    for q in table.of("landing", "step"):
        rng = rng_of(q, "water")
        t0 = float(q["time_s"])
        life = float(q.get("life_s", 1.2))
        strength = float(q["strength"]) * (0.75 if q["kind"] == "step" else 1.0)
        rad = float(q.get("radius_m", 0.16 if q["kind"] == "step" else 1.0))
        origin = table.point(q.get("origin_m", (0.0, 0.0, 0.0)), t0)
        ear.haze(
            y,
            t0 + 0.003,
            min(life, 1.0),
            lambda f, u, s=strength: (
                0.20
                * s
                * band(f, 3000.0 * (0.30 + 0.70 * np.exp(-u / 0.10)), 1.7, 0.95)
                * (np.exp(-u / 0.055) + 0.30 * np.exp(-u / 0.22))
            ),
            rng,
            pos=lambda _u, o=origin: o + np.array([0.0, 0.0, 0.4]),
            env=lambda u: ease(u / 0.004),
        )
        cnt = max(8, int((350 if q["kind"] == "landing" else 80) * strength))
        t_b = t0 + rng.gamma(1.6, 0.045, cnt)
        az = rng.uniform(0.0, 2.0 * math.pi, cnt)
        rr = rad * (0.4 + 0.8 * rng.random(cnt)) + (t_b - t0) * 2.0
        radii = np.geomspace(4e-4, 4e-3, cnt)[rng.integers(0, cnt, cnt)]
        _bubbles(
            ear,
            y,
            origin + np.stack([np.cos(az) * rr, np.sin(az) * rr, np.zeros(cnt)], -1),
            t_b,
            radii,
            0.14 * strength * np.exp(rng.normal(0.0, 0.4, cnt)),
            rng,
        )
    return y + echo(ear, y.sum(0) * 0.7071, field_ir(ear.sr, 23, 1.1, near=(6.0, 90.0, 1500, 1.7), slopes=0), room)


def cloth(table: CueTable, ear: Ear, room: float = 0.10) -> np.ndarray:
    y = ear.blank()
    for q in table.of("rise", "turn"):
        rng = rng_of(q, q["kind"])
        t0, life, strength = float(q["time_s"]), float(q["life_s"]), float(q["strength"])
        origin = table.point(q.get("origin_m", (0.0, 0.0, 0.0)), t0)
        ear.haze(
            y,
            t0,
            life,
            lambda f, u, s=strength, lf=life: (
                0.035
                * s
                * band(f, 2400.0, 1.15, 0.85)
                * np.sin(np.pi * np.clip(u / max(lf, 1e-3), 0.0, 1.0)) ** 1.4
            ),
            rng,
            pos=lambda _u, o=origin: o + np.array([0.0, -0.08, 0.3]),
            ref=2.0,
            fall=0.8,
        )
        for j in range(6):
            f0 = 2600.0 * (5000.0 / 2600.0) ** (j / 5.0)
            fm = f0 * np.array(BAR_MODES[:3])
            ear.rings(
                y,
                origin + np.array([0.0, 0.0, 0.5]),
                np.full(3, t0 + 0.3 * life + 0.04 * j),
                fm,
                np.array([8.0, 16.0, 32.0]),
                0.02 * strength * np.array([1.0, 0.34, 0.10]),
                att=6e-5,
                ref=1.0,
                fall=1.0,
            )
    return y + echo(ear, y.sum(0) * 0.7071, field_ir(ear.sr, 29, 0.8, near=(5.0, 60.0, 1200, 1.7), slopes=0), room)


def ambience(table: CueTable, ear: Ear) -> np.ndarray:
    y = ear.blank()
    for q in table.of("ambience"):
        rng = rng_of(q, "ambience")
        t0, life, strength = float(q["time_s"]), float(q["life_s"]), float(q["strength"])
        k_grid = np.arange(0.0, life + 0.2, 0.02)
        wind_u = np.clip(2.3 + 0.55 * smooth_walk(k_grid, rng, 0.05, 0.5), 1.0, 3.4)
        ear.haze(
            y,
            t0,
            life,
            lambda f, v, s=strength, kg=k_grid, wu=wind_u: (
                s
                * (
                    0.0085 * band(f, 190.0 * np.interp(v, kg, wu), 1.0, 1.1) * (np.interp(v, kg, wu) / 2.5) ** 2.5
                    + 0.022 * band(f, 52.0, 0.8, 1.5) * (np.interp(v, kg, wu) / 2.5) ** 2
                )
            ),
            rng,
            n_fft=2048,
            alike=0.35,
        )
    return y


LAYER_MAKERS: dict[str, Callable[[CueTable, Ear], np.ndarray]] = {
    "thunder": thunder,
    "arc": arc,
    "charge": charge,
    "impact": impact,
    "water": water,
    "cloth": cloth,
    "ambience": ambience,
}


def _hush(table: CueTable, t: np.ndarray, back: float = 0.10, deep: float = 0.006) -> np.ndarray:
    g = np.ones_like(t)
    for q in table.of("calm"):
        a, b = float(q["time_s"]), float(q["time_s"]) + float(q["life_s"])
        g = g * (1.0 - (1.0 - deep) * ease((t - a + 0.03) / 0.08) * (1.0 - ease((t - b + 0.02) / back)))
    return g


def _breath(table: CueTable, t: np.ndarray, wait: float = 0.28, deep: float = 0.16) -> np.ndarray:
    g = np.ones_like(t)
    bolts = sorted(
        float(q["time_s"]) - float(q.get("leader_s", 0.055))
        for q in from_cloud(table)
        if float(q.get("voice", 1.0)) > 0.0
    )
    for q in table.of("landing"):
        if q.get("body"):
            a = float(q["time_s"]) + wait
            b = next((x for x in bolts if x > a), a + 1.2)
            g = g * (1.0 - (1.0 - deep) * ease((t - a) / 0.22) * (1.0 - ease((t - b) / 0.30)))
    return g


def render_sound(
    table: CueTable,
    camera: StormCamera,
    seconds: float | None = None,
    *,
    sr: int = SR,
    only: Sequence[str] | None = None,
    level: Mapping[str, float] = LAYER_LEVELS,
    calm: float = 0.006,
) -> dict[str, np.ndarray]:
    """Synthesize individual stereo layers `(n_samples, 2)` at `sr` Hz."""
    dur = table.duration if seconds is None else float(seconds)
    ear = Ear(camera, dur, sr)
    t = np.arange(ear.n) / sr
    out: dict[str, np.ndarray] = {}
    for name, maker in LAYER_MAKERS.items():
        if only is not None and name not in only:
            continue
        raw = (
            maker(table, ear)
            * float(level.get(name, 1.0))
            * _hush(table, t, 1.2 if name == "ambience" else 0.10, calm)
        )
        out[name] = (raw * _breath(table, t) if name == "thunder" else raw).T
    return out


def _k_weigh(x: np.ndarray, sr: int = SR) -> np.ndarray:
    if sr != 48000:
        raise ValueError("ITU-R BS.1770 K-weighting filter requires 48 kHz")
    y = signal.lfilter(
        [1.53512485958697, -2.69169618940638, 1.19839281085285],
        [1.0, -1.69065929318241, 0.73248077421585],
        x,
        axis=0,
    )
    return signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], y, axis=0)


def lufs(x: np.ndarray, sr: int = SR) -> float:
    """Integrated loudness in LUFS (ITU-R BS.1770-4; short clips < 0.4s fall back to single-window K-energy)."""
    weighted = _k_weigh(np.asarray(x, dtype=float), sr)
    if len(weighted) < int(0.4 * sr):
        mean_e = float(np.mean((weighted**2).sum(axis=1))) if len(weighted) else 0.0
        return -120.0 if mean_e <= 1e-12 else float(-0.691 + 10.0 * math.log10(mean_e))
    cum = np.concatenate([[0.0], np.cumsum((weighted**2).sum(axis=1))])
    win, hop = int(0.4 * sr), int(0.1 * sr)
    idx = np.arange(0, len(weighted) - win + 1, hop)
    mom = -0.691 + 10.0 * np.log10(np.maximum((cum[idx + win] - cum[idx]) / win, 1e-12))
    mom = mom[mom > -70.0]
    if not len(mom):
        return -120.0
    rel_gate = 10.0 * float(np.log10(np.mean(10.0 ** (mom / 10.0)))) - 10.0
    gated = mom[mom > rel_gate]
    return -120.0 if not len(gated) else float(10.0 * np.log10(np.mean(10.0 ** (gated / 10.0))))


def true_peak(x: np.ndarray) -> float:
    return float(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max()) if len(x) else 0.0


@njit(cache=True)
def _follow_env(x: np.ndarray, up: float, down: float) -> np.ndarray:
    y = np.empty_like(x)
    val = x[0]
    for i in range(len(x)):
        val += (x[i] - val) * (up if x[i] > val else down)
        y[i] = val
    return y


def _press(
    x: np.ndarray,
    sr: int,
    over: float,
    ratio: float,
    attack: float = 0.006,
    release: float = 0.16,
    knee: float = 8.0,
) -> np.ndarray:
    energy = ndimage.uniform_filter1d((x * x).sum(axis=1), max(1, int(0.008 * sr)))
    db_over = 10.0 * np.log10(np.maximum(energy, 1e-10)) - over
    gain_db = (1.0 - 1.0 / ratio) * np.where(
        db_over < -knee / 2.0,
        0.0,
        np.where(db_over > knee / 2.0, db_over, (db_over + knee / 2.0) ** 2 / (2.0 * knee)),
    )
    env = _follow_env(gain_db, 1.0 - math.exp(-1.0 / (attack * sr)), 1.0 - math.exp(-1.0 / (release * sr)))
    look = min(len(env) - 1, int(0.004 * sr))
    if look > 0:
        env = np.concatenate([env[look:], np.full(look, env[-1])])
    return x * (10.0 ** (-env / 20.0))[:, None]


def _limit_peak(
    x: np.ndarray, sr: int, top: float, look: float = 0.004, release: float = 0.09
) -> tuple[np.ndarray, np.ndarray]:
    up4 = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(axis=1).reshape(-1, 4).max(axis=1)
    k = int(look * sr) | 1
    need = ndimage.maximum_filter1d(np.maximum(np.log(np.maximum(up4, 1e-9) / top), 0.0), 2 * k + 1)
    env = _follow_env(need, 1.0, 1.0 - math.exp(-1.0 / (release * sr)))
    win = np.hanning(k + 2)[1:-1]
    win /= win.sum()
    return x * np.exp(-ndimage.convolve1d(env, win, mode="nearest"))[:, None], env


def _ride_envelope(table: CueTable, t: np.ndarray, lift: float) -> np.ndarray:
    v = np.zeros_like(t)
    hold = np.ones_like(t)
    last = -9.0
    for q in sorted(table.of("landing"), key=lambda item: float(item["time_s"])):
        ts = float(q["time_s"])
        u = t - ts
        strength = min(1.0, float(q["strength"]))
        v = np.maximum(v, strength * ease((u + 0.05) / 0.05) * np.exp(-np.maximum(u - 0.30, 0.0) / 0.35))
        if ts - last > 1.2:
            hold *= 1.0 - 0.55 * strength * ease((u + 0.15) / 0.07) * (1.0 - ease((u + 0.012) / 0.012))
        last = ts
    return (1.0 + lift * v) * hold


def mix_sound(
    layers: Mapping[str, np.ndarray],
    table: CueTable,
    *,
    sr: int = SR,
    target_lufs: float = -16.0,
    top_db: float = -1.0,
    lift: float = 0.35,
    tail: float = 0.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Master stereo layers to `target_lufs` LUFS and `<= top_db` dBTP true-peak ceiling."""
    raw = sum(np.asarray(v, dtype=float) for v in layers.values())
    if not isinstance(raw, np.ndarray) or len(raw) == 0:
        raise ValueError("音声の層が空です")
    n = len(raw)
    t = np.arange(n) / sr
    hp = (
        signal.sosfiltfilt(signal.butter(2, 30, "high", fs=sr, output="sos"), raw, axis=0)
        * _ride_envelope(table, t, lift)[:, None]
    )
    tail_eff = min(tail, max(n / sr * 0.25, 1e-3))
    end = (0.5 + 0.5 * np.cos(np.pi * np.clip((t - (n / sr - tail_eff)) / tail_eff, 0.0, 1.0)))[:, None]
    cur_lufs = lufs(hp, sr)
    if cur_lufs <= -110.0:
        return np.zeros((n, 2), dtype=np.float32), {
            "lufs": -120.0,
            "true_peak_db": -120.0,
            "sample_peak_db": -120.0,
            "gain_db": 0.0,
            "cues_sha256": table.sha256,
            "seconds": round(n / sr, 4),
        }
    gain = 10.0 ** ((target_lufs - cur_lufs) / 20.0)
    ceil = 10.0 ** ((top_db - 0.15) / 20.0)
    low = signal.sosfiltfilt(signal.butter(2, 110, "low", fs=sr, output="sos"), hp, axis=0)
    high = hp - low
    y = hp
    g1 = g2 = g_sum = np.zeros(n)
    now = cur_lufs
    for _ in range(8):
        a, g1 = _limit_peak(_press(low * gain, sr, -12.0, 2.2, 0.008, 0.30), sr, 0.70 * ceil, 0.008, 0.30)
        b, g2 = _limit_peak(_press(high * gain, sr, -9.0, 1.35, 0.004, 0.22), sr, 1.10 * ceil, 0.0015, 0.030)
        y, g_sum = _limit_peak(a + b, sr, ceil, 0.004, 0.16)
        y = y * end
        now = lufs(y, sr)
        if abs(now - target_lufs) < 0.05:
            break
        gain *= 10.0 ** (1.7 * (target_lufs - now) / 20.0)
    tp = max(true_peak(y), 1e-12)
    sp = max(float(np.abs(y).max()), 1e-12)
    metrics = {
        "lufs": round(now, 2),
        "true_peak_db": round(20.0 * math.log10(tp), 2),
        "sample_peak_db": round(20.0 * math.log10(sp), 2),
        "gain_db": round(20.0 * math.log10(gain), 2),
        "limited_db": {
            "low": round(float(g1.max() * 8.686), 1),
            "high": round(float(g2.max() * 8.686), 1),
            "sum": round(float(g_sum.max() * 8.686), 1),
        },
        "cues_sha256": table.sha256,
        "seconds": round(n / sr, 4),
    }
    return y.astype(np.float32), metrics


def write_wav(path: str | Path, samples: np.ndarray, sr: int = SR) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out), sr, np.ascontiguousarray(samples, dtype=np.float32))
    return out


def write_sound_bundle(
    out_dir: str | Path,
    table: CueTable,
    camera: StormCamera,
    *,
    seconds: float | None = None,
    target_lufs: float = -16.0,
    top_db: float = -1.0,
    calm: float = 0.006,
    picture_path: str | Path | None = None,
) -> dict[str, Any]:
    """Render all 7 layers + `mix.wav` + `oto.json` stamped with `cues_sha256`."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    layers = render_sound(table, camera, seconds, calm=calm)
    mixed, meta = mix_sound(layers, table, target_lufs=target_lufs, top_db=top_db)
    gain_lin = 10.0 ** (float(meta["gain_db"]) / 20.0)
    peak_layer = max(max(float(np.abs(v).max()), 1e-9) for v in layers.values()) * gain_lin
    k_scale = gain_lin * min(1.0, (10.0 ** (-1.0 / 20.0)) / peak_layer)
    for name, arr in layers.items():
        write_wav(folder / f"{name}.wav", arr * k_scale)
    write_wav(folder / "mix.wav", mixed)
    meta["layers"] = {
        name: {
            "lufs": round(lufs(arr * k_scale), 1),
            "peak_db": round(20.0 * math.log10(max(float(np.abs(arr).max()) * k_scale, 1e-9)), 1),
        }
        for name, arr in layers.items()
    }
    meta["layers_gain_db"] = round(20.0 * math.log10(max(k_scale, 1e-12)), 2)
    (folder / "oto.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if picture_path is not None:
        write_sound_picture(
            {**{n: v * k_scale for n, v in layers.items()}, "mix": mixed}, table, camera, picture_path
        )
    return meta


def verify_sound_provenance(oto_json: str | Path | Mapping[str, Any], table: CueTable) -> dict[str, Any]:
    """Verify that `oto.json` was generated from the exact current `CueTable` (`cues_sha256`)."""
    meta = (
        json.loads(Path(oto_json).read_text(encoding="utf-8"))
        if isinstance(oto_json, (str, Path))
        else dict(oto_json)
    )
    recorded = str(meta.get("cues_sha256", ""))
    if not recorded or recorded != table.sha256:
        raise ValueError(
            f"音声の cues_sha256 がきっかけの表と一致しません（記録: {recorded or '無し'} / 現在: {table.sha256}）。"
            "音を作り直してください"
        )
    return meta


def _load_cross_platform_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        "C:/Windows/Fonts/YuGothB.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for cand in candidates:
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _spectrogram_db(x: np.ndarray, sr: int, width: int, height: int, n_fft: int = 1024) -> np.ndarray:
    mono = x.mean(axis=1) if x.ndim == 2 else x
    n = len(mono)
    centers = ((np.arange(width) + 0.5) * n / width).astype(int)
    pad = np.pad(mono, n_fft)
    win = np.hanning(n_fft)
    out = np.empty((height, width), dtype=float)
    edges = np.geomspace(20000.0, 30.0, height + 1)
    df = sr / n_fft
    a_bin = np.clip(edges[1:] / df, 0.0, n_fft // 2)
    b_bin = np.clip(edges[:-1] / df, 0.0, n_fft // 2)
    f_idx = np.arange(n_fft // 2 + 2)
    for i in range(0, width, 128):
        chunk_c = centers[i : i + 128]
        frames = np.stack([pad[j + n_fft // 2 : j + n_fft // 2 + n_fft] for j in chunk_c]) * win
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2 / max((win.sum() / 2.0) ** 2, 1e-12)
        cum = np.concatenate([np.zeros((len(chunk_c), 1)), np.cumsum(power, axis=1)], axis=1)
        for r_i in range(len(chunk_c)):
            out[:, i + r_i] = (
                np.interp(b_bin + 0.5, f_idx, cum[r_i]) - np.interp(a_bin + 0.5, f_idx, cum[r_i])
            ) / np.maximum(b_bin - a_bin, 1e-9)
    return 10.0 * np.log10(np.maximum(out, 1e-14))


def write_sound_picture(
    layers: Mapping[str, np.ndarray],
    table: CueTable,
    camera: StormCamera,
    path: str | Path,
    *,
    sr: int = SR,
    width: int = 960,
    wave_h: int = 44,
    spec_h: int = 84,
) -> Path:
    """Render waveform + log-frequency spectrogram inspection sheet PNG (cross-platform font safe)."""
    ramp = np.array(
        [[26, 26, 30], [21, 45, 84], [28, 84, 152], [57, 135, 214], [134, 185, 238], [225, 238, 252]], dtype=float
    )
    order = [k for k in ("mix", "thunder", "arc", "charge", "impact", "water", "cloth", "ambience") if k in layers]
    left_pad, top_pad, gap = 148, 56, 14
    row_h = wave_h + 4 + spec_h + gap
    first_arr = next(iter(layers.values()))
    dur = max(len(first_arr) / sr, 1e-3)
    im = Image.new("RGB", (left_pad + width + 20, top_pad + row_h * len(order) + 28), (18, 18, 20))
    draw = ImageDraw.Draw(im)
    font_sm = _load_cross_platform_font(12)
    font_lg = _load_cross_platform_font(16)
    draw.text(
        (16, 12), "Storm Sound Layers: Waveform & Spectrogram (30Hz-20kHz)", font=font_lg, fill=(235, 235, 238)
    )
    for idx, name in enumerate(order):
        y0 = top_pad + idx * row_h
        arr = np.asarray(layers[name], dtype=float)
        pk = max(float(np.abs(arr).max()), 1e-9)
        draw.rectangle([left_pad, y0, left_pad + width - 1, y0 + wave_h - 1], fill=(26, 26, 30))
        bins = np.linspace(0, len(arr), width + 1).astype(int)
        mid_y = y0 + wave_h / 2.0
        for ch, col in ((0, (57, 135, 214)), (1, (134, 185, 238))):
            for c_x in range(width):
                seg = arr[bins[c_x] : max(bins[c_x + 1], bins[c_x] + 1), ch]
                amp_px = float(np.abs(seg).max()) / pk * (wave_h / 2.0 - 2.0)
                draw.line(
                    [
                        left_pad + c_x,
                        mid_y - (amp_px if ch == 0 else 0.0),
                        left_pad + c_x,
                        mid_y + (amp_px if ch == 1 else 0.0),
                    ],
                    fill=col,
                )
        spec = _spectrogram_db(arr, sr, width, spec_h)
        norm_s = np.clip(
            (spec - float(spec.max())) / 80.0 + 1.0 if pk > 1e-6 else np.zeros_like(spec), 0.0, 1.0
        ) * (len(ramp) - 1)
        ri = np.minimum(norm_s.astype(int), len(ramp) - 2)
        rf = (norm_s - ri)[..., None]
        rgb_s = (ramp[ri] * (1.0 - rf) + ramp[ri + 1] * rf).astype(np.uint8)
        im.paste(Image.fromarray(rgb_s, mode="RGB"), (left_pad, y0 + wave_h + 4))
        draw.text((16, y0 + 6), name, font=font_sm, fill=(235, 235, 238))
        draw.text((16, y0 + 24), f"{20.0 * math.log10(pk):.1f} dBFS", font=font_sm, fill=(160, 162, 170))
    for cut_t in camera.cuts():
        if 0.0 < cut_t < dur:
            cx = left_pad + cut_t / dur * width
            draw.line([cx, top_pad, cx, top_pad + row_h * len(order) - gap], fill=(62, 64, 72))
    for land_q in table.of("landing"):
        lt = float(land_q["time_s"])
        if 0.0 <= lt <= dur:
            lx = left_pad + lt / dur * width
            draw.polygon([(lx - 4, top_pad - 8), (lx + 4, top_pad - 8), (lx, top_pad - 1)], fill=(235, 235, 238))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out
