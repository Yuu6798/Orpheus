"""Local action in one two-second window of a calibrated one-axis chain.

The dual variables are nonnegative. Their pullback through the Green operator
is a *signed acceleration*, never a projection of the displayed positions.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from .shooting import DRAG, DT, LINKS, ROOT, STEP, WINDOW

WALL_LIMIT_MM = 0.5


@dataclass(frozen=True)
class Chain:
    step: np.ndarray
    root: float
    spring: np.ndarray
    damping: np.ndarray
    implicit: bool


@lru_cache
def chain(profile):
    if profile == "whip":
        omega = 2 * np.pi * np.linspace(3.4, 1.8, LINKS)
        return Chain(STEP, ROOT, omega**2, 0.36 * omega, True)
    if profile != "sway":
        raise ValueError("unknown chain profile")
    omega = 2 * np.pi * np.linspace(2.8, 1.15, LINKS)
    spring = omega**2 * np.linspace(0.75, 0.14, LINKS)
    damping = 0.44 * omega
    stiffness = np.diag(-spring) + np.diag(spring[1:], -1)
    stiffness += np.diag(0.35 * spring[1:], 1) - np.diag(np.r_[0.35 * spring[1:], 0.0])
    step = np.hstack([DT * stiffness, np.diag(1 - DT * damping)])
    return Chain(step, DT * spring[0], spring, damping, False)


@lru_cache(maxsize=8)
def impulse(profile, links):
    """Causal position response at rest. Index zero means one tick later."""
    model = chain(profile)
    select = list(links)
    velocity = DT * np.eye(LINKS)[:, select]
    state = np.vstack([DT * velocity, velocity])
    columns = np.empty((WINDOW, len(links), len(links)))
    for row in columns:
        row[:] = state[select]
        state[LINKS:] = model.step @ state
        state[:LINKS] += DT * state[LINKS:]
    return columns


def advance(profile, drive, start, forces):
    """Include the terminal state. Its position is also the next window's tick zero."""
    model = chain(profile)
    path = np.empty((len(drive) + 1, 2 * LINKS))
    path[0] = start
    kick = DT * forces
    kick[:, 0] += model.root * drive
    for before, after, action in zip(path[:-1], path[1:], kick, strict=True):
        half = model.step @ before + action
        if model.implicit:
            after[LINKS:] = half / (1 + DRAG * abs(half))
        else:
            v = before[LINKS:]
            after[LINKS:] = half - (1.8 * DT) * v * abs(v)
        after[:LINKS] = before[:LINKS] + DT * after[LINKS:]
    if not np.isfinite(path).all():
        raise ValueError("non-finite controlled trajectory")
    return path


def _action(response, pins, deficits, length):
    """Minimum-norm control for active linearized inequalities in millimetres."""
    n = response.shape[1]
    g = np.zeros((len(pins), length * n))
    for row, (tick, link) in zip(g, pins, strict=True):
        row[: tick * n] = response[:tick, link][::-1].reshape(-1) * 1000
    # Maintain already active contacts when another correction is added.
    target = np.maximum(0.0, deficits[tuple(np.asarray(pins).T)]) * 1000
    return minimum_action(g, target).reshape(length, n)


def minimum_action(g, target, *, regularizer=1e-7):
    """Dual of min ||a||²/2 subject to G a >= target, with a small diagonal regularizer."""
    gram = g @ g.T + regularizer * np.eye(len(target))

    def objective(dual):
        image = gram @ dual
        return float(dual @ (0.5 * image - target)), image - target

    result = minimize(
        objective,
        np.zeros(len(target)),
        jac=True,
        bounds=[(0.0, None)] * len(target),
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9, "maxls": 50},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"local contact solve failed: {result.message}")
    return g.T @ result.x


def solve_window(task, *, retry=False):
    """Resolve local actions, or just re-integrate a previously fixed action."""
    profile, drive, start, links, lower, margin, fixed = task
    if fixed is not None:
        return advance(profile, drive, start, fixed), fixed
    if not links:
        control = np.zeros((len(drive), LINKS))
        return advance(profile, drive, start, control), control

    def depth(result):
        # The incoming position cannot be changed by a force in this window.
        # It is checked separately on the final stitched path.
        return float(np.max(lower[1:, None] - result[0][1:, links], initial=0.0))

    args = profile, drive, start, links, lower, margin
    first = _active_set(*args, separation=1 if profile == "whip" else 4, rounds=16)
    if not retry or 1000 * depth(first) <= WALL_LIMIT_MM:
        return first
    # During sustained contact all eight new pins can cluster around one
    # peak. Retry with zero control, a 25 ms exclusion radius and a larger
    # budget, then compare *all* nonlinear samples including the endpoint.
    spread = _active_set(*args, separation=6, rounds=24)
    return min(first, spread, key=depth)


def _active_set(profile, drive, start, links, lower, margin, *, separation, rounds):
    control = np.zeros((len(drive), LINKS))
    path = advance(profile, drive, start, control)
    pins = []
    # The observations are pre-tick. First resolve the half-open interval
    # like the physical sampler. If its end would put tick 0 of the next
    # window inside the wall, correct it here while the action is causal.
    include_end = False
    for _ in range(rounds):
        gap = lower[:, None] + margin - path[:, links]
        gap[0] = 0
        tolerance = min(0.0002, margin / 4)
        # Allow a tick to react at the next start. Its first kick has
        # only dt² leverage and cannot correct an incoming position jump.
        gap[-1] -= DT * np.minimum(0, path[-1, LINKS + np.asarray(links)])
        if not include_end and gap[:-1].max() <= tolerance:
            include_end = bool(gap[-1].max() > margin)
        if not include_end:
            gap[-1] = 0
        if gap.max() <= tolerance:
            break
        blocked = np.zeros_like(gap, dtype=bool)
        for tick, link in pins:
            blocked[max(0, tick - separation) : tick + separation + 1, link] = True
        # The last sampled constraint must not mask the terminal knot.
        if include_end:
            blocked[-1] = [(len(drive), j) in pins for j in range(len(links))]
        previous = len(pins)
        for index in np.argsort(gap.ravel())[::-1]:
            tick, link = divmod(int(index), len(links))
            if gap[tick, link] <= 0:
                break
            if not blocked[tick, link]:
                pins.append((tick, link))
                blocked[max(0, tick - separation) : tick + separation + 1, link] = True
                if len(pins) - previous == 8:
                    break
        if not pins or max(gap[k, j] for k, j in pins) <= min(tolerance / 4, 0.00005):
            if not include_end and np.any(path[-1, links] < lower[-1]):
                include_end = True
                continue
            break
        control[:, links] += _action(impulse(profile, links), pins, gap, len(drive))
        path = advance(profile, drive, start, control)
    return path, control
