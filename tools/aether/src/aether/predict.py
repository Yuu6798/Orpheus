"""Place rotating petals by solving a one-second flight backwards and checking it forwards."""

import math
from dataclasses import dataclass

import numpy as np

from .wind import WindField

RATES = (120, 240, 480)
LIMIT_MM = 0.05


@dataclass(frozen=True)
class Flow:
    wind: WindField | None
    coupling: float
    fall: float

    def __call__(self, x, t):
        v = np.zeros_like(x) if self.wind is None or not self.coupling else self.coupling * self.wind.velocity(x, t)
        v[:, 2] -= self.fall
        return v


def _step(flow, x, t, h):
    """Classical RK4. Each particle can have its own start time and final fraction of a tick."""
    dt = np.asarray(h)[..., None]
    a = flow(x, t)
    b = flow(x + dt * 0.5 * a, t + h * 0.5)
    c = flow(x + dt * 0.5 * b, t + h * 0.5)
    d = flow(x + dt * c, t + h)
    return x + dt / 6 * (a + 2 * b + 2 * c + d)


def _reverse(flow, goal, when, hz):
    x = goal
    for tick in range(hz):
        x = _step(flow, x, when - tick / hz, -1 / hz)
    return x


def _check_rate(flow):
    # The co-moving phase may change faster than the nominal wave frequency.
    # Bound |dx/dt| and sample each travelling pulse at least 24 times.
    w = flow.wind
    if w is None or not flow.coupling:
        return 0
    speed = flow.fall + flow.coupling * (
        math.hypot(*w.base) + sum(g.peak for g in w.gusts) + sum(v.amplitude for v in w.waves)
    )
    pulses = [(1 + speed / g.propagation) / g.duration for g in w.gusts if g.peak]
    waves = [v.hz + math.hypot(*v.k) * speed / math.tau for v in w.waves if v.amplitude]
    rate = 24 * max(pulses + waves, default=0)
    if rate > 65536 or not math.isfinite(rate):
        raise ValueError("falling_petals wind changes too fast to verify the one-second flight")
    return max(960, math.ceil(rate)) if rate else 0


def _check(flow, origin, born, hz):
    # Same-grid RK4 errors can cancel in a round trip. Test the proposed
    # spawn independently on a finer grid, or exactly for constant flow.
    if not hz:
        return origin + flow(origin, born)
    x = origin
    for tick in range(hz):
        x = _step(flow, x, born + tick / hz, 1 / hz)
    return x


def advance(flow, origin, born, hz):
    # Two seconds per life. The goal, one second in, is a sample on every grid.
    x = np.empty((2 * hz + 1, len(origin), 3))
    x[0] = origin
    for tick in range(2 * hz):
        x[tick + 1] = _step(flow, x[tick], born + tick / hz, 1 / hz)
    if not np.isfinite(x).all():
        raise ValueError("non-finite petal trajectory")
    return x


@dataclass(frozen=True)
class Paths:
    ids: np.ndarray
    born: np.ndarray
    xyz: np.ndarray

    def sample(self, flow, age, out, selected=None):
        # The canonical grid is independent of output cadence and render range.
        hz = (len(self.xyz) - 1) // 2
        at = np.clip(age, 0.0, 2.0) * hz
        tick = np.floor(at).astype(int)
        frac = (at - tick) / hz
        indices = np.arange(len(tick)) if selected is None else selected
        positions = self.xyz[tick, indices]
        between = frac > 0
        if between.any():
            time = self.born[indices[between]] + tick[between] / hz
            positions[between] = _step(flow, positions[between], time, frac[between])
        out[self.ids[indices]] = positions


def shoot(flow, goals, when):
    """Keep successful forward paths. Refine only the targets still outside tolerance."""
    left = np.arange(len(goals))
    paths, report = [], []
    check_hz = _check_rate(flow) if len(goals) else 0
    for hz in RATES:
        if not len(left):
            break
        target, at = goals[left], when[left]
        origin = _reverse(flow, target, at, hz)
        grid = advance(flow, origin, at - 1, hz)
        error = np.linalg.norm(grid[hz] - target, axis=1) * 1000
        ok = error <= LIMIT_MM
        check_error = np.full(len(left), np.inf)
        if ok.any():
            verified = _check(flow, origin[ok], at[ok] - 1, check_hz)
            check_error[ok] = np.linalg.norm(verified - target[ok], axis=1) * 1000
            ok &= check_error <= LIMIT_MM
        if ok.any():
            paths.append(Paths(left[ok], at[ok] - 1, grid[:, ok]))
            for j in np.flatnonzero(ok):
                report.append(
                    dict(
                        particle=int(left[j]),
                        hz=hz,
                        spawn_s=float(at[j] - 1),
                        spawn_m=origin[j].tolist(),
                        target_m=target[j].tolist(),
                        arrival_m=grid[hz, j].tolist(),
                        error_mm=float(error[j]),
                        check_hz=check_hz,
                        check_error_mm=float(check_error[j]),
                    )
                )
        left = left[~ok]
        if hz == RATES[-1] and len(left):
            i = np.flatnonzero(~ok)[0]
            miss = error[i] if error[i] > LIMIT_MM else check_error[i]
            raise ValueError(
                f"falling_petals target {left[0]} missed by {miss:.8g} mm, limit {LIMIT_MM} mm at {hz} Hz"
            )
    return paths, sorted(report, key=lambda r: r["particle"])
