"""Projected follower displacement. Keys are integer frame offsets starting at zero.

Uses a domain-of-dependence isolated 2x2 local controllability Gramian BVP per keyframe
interval [k_m, k_{m+1}] with strict zero-pin landing (e(k_m) = 0, de/dt(k_m) = 0). Driving
velocities come from full-frame projected rig coordinates by default (`rig_full`), so adding
or editing keys outside an interval leaves unchanged intervals 1-bit identical.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


def estimate_rig_velocities(pos_frames: np.ndarray) -> np.ndarray:
    """Deterministic per-frame velocity (px/frame) from full-frame projected coordinates.

    Independent of which frames are chosen as keys, guaranteeing 100% bit-identical spring
    offsets on unchanged intervals when keys are added or removed.
    """
    p = np.asarray(pos_frames, dtype=np.complex128)
    n = len(p)
    if n < 2:
        return np.zeros_like(p)
    vel = np.empty_like(p)
    vel[0] = p[1] - p[0]
    vel[-1] = p[-1] - p[-2]
    if n > 2:
        vel[1:-1] = 0.5 * (p[2:] - p[:-2])
    return vel


def estimate_key_pchip_velocities(keys: list[int] | np.ndarray, pos_frames: np.ndarray) -> np.ndarray:
    """Fallback per-frame velocity (px/frame) when only keyframe coordinates are available."""
    p = np.asarray(pos_frames, dtype=np.complex128)
    k = np.asarray(keys, dtype=np.float64)
    idx = np.asarray(keys, dtype=np.int64)
    vel = np.zeros_like(p)
    vel[idx] = PchipInterpolator(k, p[idx].real).derivative(1)(k) + 1j * PchipInterpolator(
        k, p[idx].imag
    ).derivative(1)(k)
    return vel


class ZeroPinIntervalSpring:
    """Interval-isolated 2x2 Gramian BVP spring solver with e(k_m) = 0, de/dt(k_m) = 0."""

    def __init__(
        self,
        omega: float = 10.5,
        zeta: float = 0.58,
        fps: float = 30.0,
        substeps: int = 10,
    ) -> None:
        if omega <= 0.0 or zeta < 0.0 or fps <= 0.0 or substeps < 1:
            raise ValueError("invalid spring parameters")
        self.omega = float(omega)
        self.zeta = float(zeta)
        self.fps = float(fps)
        self.substeps = int(substeps)
        self.dt = 1.0 / (self.fps * self.substeps)
        self.damping = 1.0 + 2.0 * self.zeta * self.omega * self.dt
        self.w2 = self.omega * self.omega

        a_vx = -self.dt * self.w2 / self.damping
        a_vv = 1.0 / self.damping
        self.A = np.array(
            [[1.0 + self.dt * a_vx, self.dt * a_vv], [a_vx, a_vv]],
            dtype=np.float64,
        )
        self.B = np.array(
            [self.dt * self.dt / self.damping, self.dt / self.damping],
            dtype=np.float64,
        )

    def rollout_continuous(
        self, force_sub: np.ndarray, e0: complex = 0.0j, ve0: complex = 0.0j
    ) -> tuple[np.ndarray, np.ndarray]:
        """Semi-implicit substep integrator."""
        n_steps = len(force_sub)
        es = np.zeros(n_steps, dtype=np.complex128)
        vs = np.zeros(n_steps, dtype=np.complex128)
        x = complex(e0)
        v = complex(ve0)
        es[0] = x
        vs[0] = v
        dt, d, w2 = self.dt, self.damping, self.w2
        for n in range(1, n_steps):
            v = (v + dt * (force_sub[n] - w2 * x)) / d
            x = x + dt * v
            es[n] = x
            vs[n] = v
        return es, vs

    def solve_interval_zero_pin(
        self,
        k0: int,
        k1: int,
        p0: complex,
        dp0_per_frame: complex,
        p1: complex,
        dp1_per_frame: complex,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve [k0, k1] with strict zero-offset boundary conditions e=0 and ve=0 at both ends."""
        if k1 <= k0:
            raise ValueError("k1 must exceed k0")
        length = (k1 - k0) * self.substeps
        t_sub = float(k0) + np.arange(1, length + 1, dtype=np.float64) / self.substeps

        hx = CubicHermiteSpline(
            [float(k0), float(k1)],
            [float(np.real(p0)), float(np.real(p1))],
            [float(np.real(dp0_per_frame)), float(np.real(dp1_per_frame))],
        )
        hy = CubicHermiteSpline(
            [float(k0), float(k1)],
            [float(np.imag(p0)), float(np.imag(p1))],
            [float(np.imag(dp0_per_frame)), float(np.imag(dp1_per_frame))],
        )
        vel = (hx.derivative(1)(t_sub) + 1j * hy.derivative(1)(t_sub)) * self.fps
        acc = (hx.derivative(2)(t_sub) + 1j * hy.derivative(2)(t_sub)) * (self.fps * self.fps)
        push = -(acc + 2.0 * self.zeta * self.omega * vel)

        dt, d, w2 = self.dt, self.damping, self.w2
        x = 0.0j
        v = 0.0j
        for n in range(length):
            v = (v + dt * (push[n] - w2 * x)) / d
            x = x + dt * v
        miss = np.array([-x, -v], dtype=np.complex128)

        H = np.empty((2, length), dtype=np.float64)
        cur = self.B.copy()
        for j in range(length - 1, -1, -1):
            H[:, j] = cur
            cur = self.A @ cur

        if length >= 2:
            G = H @ H.T
            reg = 1e-14 * np.eye(2, dtype=np.float64) * float(np.max(np.abs(G)))
            wind = H.T @ np.linalg.solve(G + reg, miss)
        else:
            h0 = H[0:1, :]
            wind = (h0.T / float(h0 @ h0.T))[:, 0] * miss[0]

        xs = np.empty(length, dtype=np.complex128)
        vs = np.empty(length, dtype=np.complex128)
        x = 0.0j
        v = 0.0j
        for n in range(length):
            v = (v + dt * (push[n] + wind[n] - w2 * x)) / d
            x = x + dt * v
            xs[n] = x
            vs[n] = v
        return xs, vs, wind

    def follow_zero_pin(
        self,
        keys: list[int] | np.ndarray,
        pos_frames: np.ndarray,
        velocity_mode: str = "rig_full",
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Solve all intervals independently, returning (frame_offsets, max_landing_err, wind_sub)."""
        if velocity_mode == "rig_full":
            dpos = estimate_rig_velocities(pos_frames)
        elif velocity_mode == "pchip_keys":
            dpos = estimate_key_pchip_velocities(keys, pos_frames)
        else:
            raise ValueError(f"unsupported velocity_mode: {velocity_mode}")

        k_start = int(keys[0])
        k_end = int(keys[-1])
        n_sub = (k_end - k_start) * self.substeps + 1
        out_e = np.zeros(n_sub, dtype=np.complex128)
        out_w = np.zeros(n_sub, dtype=np.complex128)

        for m in range(len(keys) - 1):
            k0 = int(keys[m])
            k1 = int(keys[m + 1])
            n0 = (k0 - k_start) * self.substeps
            n1 = (k1 - k_start) * self.substeps
            xs, _, w = self.solve_interval_zero_pin(k0, k1, pos_frames[k0], dpos[k0], pos_frames[k1], dpos[k1])
            out_e[n0 + 1 : n1 + 1] = xs
            out_w[n0 + 1 : n1 + 1] = w

        frame_e = out_e[:: self.substeps].copy()
        key_idx = np.asarray(keys, dtype=np.int64) - k_start
        landing_err = float(np.max(np.abs(frame_e[key_idx])))
        if not np.isfinite(frame_e).all() or landing_err >= 1e-4:
            raise ValueError("spring does not land at the supplied drawings")
        frame_e[key_idx] = 0.0j
        return frame_e, landing_err, out_w


def _inertia(position, keys, samples, fps, omega=10.5, damping=0.58, *, velocity_mode="rig_full"):
    pos = np.asarray(position, dtype=np.float64)
    complex_pos = pos[:, 0] + 1j * pos[:, 1]
    solver = ZeroPinIntervalSpring(omega=omega, zeta=damping, fps=float(fps), substeps=int(samples))
    lag, _, _ = solver.follow_zero_pin(keys, complex_pos, velocity_mode=velocity_mode)
    return np.stack([lag.real, lag.imag], axis=1).astype(np.float32)


def response(
    projected,
    keys,
    fps,
    drivers,
    chains,
    control,
    weight,
    levels,
    gain=0.23,
    *,
    velocity_mode="rig_full",
):
    """Return per-frame driver lags and their per-marker envelopes. No timeline mutation."""
    projected = np.asarray(projected)
    keys = list(keys)
    control, weight = np.asarray(control), np.asarray(weight)
    if (
        projected.ndim != 3
        or projected.shape[2] < 2
        or projected.dtype.kind != "f"
        or not np.isfinite(projected).all()
        or not np.isfinite([fps, gain]).all()
        or fps <= 0
        or gain < 0
    ):
        raise ValueError("expected finite projected joints and a positive frame rate")
    if velocity_mode not in ("rig_full", "pchip_keys"):
        raise ValueError(f"unsupported velocity_mode: {velocity_mode}")
    if (
        len(keys) < 2
        or any(type(t) is not int for t in keys)
        or sorted(set(keys)) != keys
        or keys[0] != 0
        or keys[-1] != len(projected) - 1
    ):
        raise ValueError("include the first and last exposure of this shot")
    if (
        not len(drivers)
        or any(type(d) is not int or not 0 <= d < projected.shape[1] for d in drivers)
        or len(set(drivers)) != len(drivers)
    ):
        raise ValueError("expected distinct driver indices")
    if (
        control.ndim != 2
        or control.dtype.kind not in "iu"
        or not control.size
        or control.min() < 0
        or control.max() >= projected.shape[1]
        or weight.shape != control.shape
        or weight.dtype.kind not in "iu"
        or type(levels) is not int
        or not 0 < levels <= 65535
        or weight.min() < 0
        or weight.max() > levels
        or np.any(weight.sum(axis=1) != levels)
    ):
        raise ValueError("invalid marker binding")
    chains = list(chains)
    used = set()
    for d, links in chains:
        if (
            type(d) is not int
            or not 0 <= d < len(drivers)
            or not len(links)
            or any(type(j) is not int or not 0 <= j < projected.shape[1] for j in links)
            or used.intersection(links)
            or len(links) != len(set(links))
        ):
            raise ValueError("expected disjoint chains with valid driver and segment indices")
        used.update(links)
    max_span = max(b - a for a, b in zip(keys[:-1], keys[1:], strict=True))
    if 10 * max_span > 16777216:
        raise ValueError("split long clips into shots before fitting the followers")
    tails = np.zeros((projected.shape[1], len(drivers)))
    for index, segments in chains:
        for order, joint in enumerate(segments):
            tails[joint, index] = gain * ((order + 0.5) / len(segments)) ** 1.15
    mixed = (tails[control] * (weight[:, :, None] / float(levels))).sum(1).astype(np.float32)
    lags = np.stack(
        [
            _inertia(projected[:, driver, :2], np.asarray(keys), 10, fps, velocity_mode=velocity_mode)
            for driver in drivers
        ],
        axis=1,
    )
    return lags, mixed


def offset(markers, lags, mixed, frame):
    """Key poses are exact. Signed depth comes only from the projected motion."""
    moved = markers[frame].copy()
    lagxy = np.zeros((len(moved), 2), np.float32)
    for i, value in enumerate(lags[frame]):
        lagxy += mixed[:, i, None] * value
    moved[:, :2] += lagxy
    return moved
