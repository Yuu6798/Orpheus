"""Multiple shooting with independent local contact programs and fixed-action seam updates."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..workers import pool, worker_count
from .avoidance import WALL_LIMIT_MM, chain, solve_window
from .shooting import DRAG, DT, LINKS, WINDOW, Motion


@dataclass(frozen=True)
class ContactMotion(Motion):
    acceleration: np.ndarray
    penetration_mm: float


def _prior(profile, drive, count):
    """30 Hz estimate used only to initialise the interior boundaries."""
    model = chain(profile)
    dt = 8 * DT
    starts = np.zeros((count, 2 * LINKS))
    x, v = np.zeros(LINKS), np.zeros(LINKS)
    for i in range(1, count):
        for u in drive[(i - 1) * WINDOW : i * WINDOW : 8]:
            diff = -x
            diff[1:] += x[:-1]
            diff[0] += u
            v += dt * (model.spring * diff - model.damping * v)
            v /= 1 + 0.25 * dt * model.damping
            x += dt * v
        starts[i, :LINKS], starts[i, LINKS:] = x, v
    return starts


def _jacobians(profile, paths):
    """Derivative of each end w.r.t. its start, holding action fixed."""
    model = chain(profile)
    size = 2 * LINKS
    out = np.tile(np.eye(size), (len(paths), 1, 1))
    if not paths:
        return out
    # Only the last window can be short.
    speed = np.zeros((max(map(len, paths)), len(paths), LINKS))
    for j, path in enumerate(paths):
        speed[: len(path), j] = path[:, LINKS:]
    for tick in range(len(speed) - 1):
        active = out if tick + 1 < len(paths[-1]) else out[:-1]
        half = model.step @ active
        if model.implicit:
            slope = (1 - DRAG * abs(speed[tick + 1, : len(active)])) ** 2
            half *= slope[:, :, None]
        else:
            half -= (3.6 * DT * abs(speed[tick, : len(active)]))[:, :, None] * active[:, LINKS:]
        active[:, LINKS:] = half
        active[:, :LINKS] += DT * half
    return out


def _correct(profile, starts, paths, residual, periodic):
    if periodic:
        # Delta_P = b + M Delta_0 = Delta_0. Unlike fixed-start
        # substitution, closure needs *both* endpoint derivatives.
        tangents = _jacobians(profile, paths)
        matrix = np.eye(2 * LINKS)
        rhs = np.zeros(2 * LINKS)
        for j, r in zip(tangents, residual, strict=True):
            rhs = r + j @ rhs
            matrix = j @ matrix
        try:
            change = np.linalg.solve(np.eye(2 * LINKS) - matrix, rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError("singular periodic boundary") from exc
        starts[0] += change
        first = 0
    else:
        first = int(np.flatnonzero(np.any(residual, axis=1))[0]) + 1
        change = residual[first - 1]
        starts[first] += change
        tangents = _jacobians(profile, paths[first:-1])
    for i in range(first, len(starts) - 1):
        change = residual[i] + tangents[i - first] @ change
        starts[i + 1] += change


@contextmanager
def windows(jobs, frames):
    """Reuse the same spawned workers throughout an inverse fit."""
    if type(jobs) is not int or not 1 <= jobs <= 8:
        raise ValueError("--jobs must be between 1 and 8")
    count = worker_count(jobs, (frames + WINDOW - 1) // WINDOW, 192 << 20)
    if count == 1:
        yield map, count
    else:
        with pool(count, None) as executor:
            yield executor.map, count


def controlled(drive, *, links, lower, margin, profile="whip", periodic=False, mapper=map):
    """One continuous drive, with either initial rest or an explicit periodic seam.

    lower contains one wall coordinate per tick plus the terminal coordinate.
    A second pass after the last QP verifies the actual nonlinear seams.
    """
    drive = np.asarray(drive, dtype=float)
    lower = np.asarray(lower, dtype=float)
    if drive.ndim != 1 or not drive.size or not np.isfinite(drive).all():
        raise ValueError("expected a nonempty finite drive")
    if lower.shape != (len(drive) + 1,) or not np.isfinite(lower).all():
        raise ValueError("invalid wall track")
    links = tuple(links)
    if any(type(i) is not int or not 0 <= i < LINKS for i in links) or len(links) != len(set(links)):
        raise ValueError("wall links must be distinct integers from 0 to 7")
    if not np.isfinite(margin) or margin < 0 or (links and not margin):
        raise ValueError("wall margin must be positive for active links")
    if periodic and lower[-1] != lower[0]:
        raise ValueError("periodic wall must close")
    bounds = [(i, min(len(drive), i + WINDOW)) for i in range(0, len(drive), WINDOW)]
    starts = _prior(profile, drive, len(bounds))
    passes = 0
    candidates = []
    for retry in (False, True):
        solve = partial(solve_window, retry=retry)
        actions = [None] * len(bounds)
        for iteration in range(1, 13):
            passes += 1
            tasks = (
                (profile, drive[a:b], z, links, lower[a : b + 1], margin, ctrl)
                for (a, b), z, ctrl in zip(bounds, starts, actions, strict=True)
            )
            results = list(mapper(solve, tasks))
            paths = [r[0] for r in results]
            ends = np.array([p[-1] for p in paths])
            residual = ends - np.roll(starts, -1, axis=0) if periodic else ends[:-1] - starts[1:]
            if np.max(abs(residual), initial=0.0) <= 1e-10:
                break
            _correct(profile, starts, paths, residual, periodic)
            # Three boundary updates with fresh actions, then freeze the fourth.
            if iteration >= 4 or not links:
                actions = [r[1] for r in results]
        else:
            raise ValueError("controlled segment boundaries did not converge")

        states = np.vstack([p[:-1] for p in paths])
        pos = np.vstack([states, ends[-1]])[:, links]
        depth = float(np.max(lower[:, None] - pos, initial=0.0))
        motion = ContactMotion(
            states,
            ends[-1],
            float(1000 * np.max(abs(residual[:, :LINKS]), initial=0.0)),
            float(1000 * np.max(abs(residual[:, LINKS:]), initial=0.0)),
            passes,
            np.vstack([r[1] for r in results]),
            1000 * depth,
        )
        # Coarse priors are not physical contact evidence. Only retry an
        # actual breach on the stitched path. A fixed start cannot be moved.
        candidates.append(motion)
        if motion.penetration_mm <= WALL_LIMIT_MM or (not periodic and lower[0] >= depth):
            break
    return min(candidates, key=lambda m: m.penetration_mm)


def forward_controlled(
    drive,
    *,
    links,
    lower,
    margin,
    profile="whip",
    start_seg=0,
    z_start=None,
    prefix=None,
    return_states=False,
):
    """Strictly causal O(P) forward lower-bidiagonal shooting + local collision dual QP.

    Each 2-second segment starts directly from the exact terminal state of the previous segment.
    Any edit to `drive` or `lower` at ticks >= p_cut * WINDOW leaves all states and accelerations
    at ticks < p_cut * WINDOW 100% IEEE-754 bit-identical with zero seam jump.
    """
    drive = np.asarray(drive, dtype=float)
    lower = np.asarray(lower, dtype=float)
    if drive.ndim != 1 or not drive.size or not np.isfinite(drive).all():
        raise ValueError("expected a nonempty finite drive")
    if lower.shape != (len(drive) + 1,) or not np.isfinite(lower).all():
        raise ValueError("invalid wall track")
    links = tuple(links)
    if any(type(i) is not int or not 0 <= i < LINKS for i in links) or len(links) != len(set(links)):
        raise ValueError("wall links must be distinct integers from 0 to 7")
    if not np.isfinite(margin) or margin < 0 or (links and not margin):
        raise ValueError("wall margin must be positive for active links")

    bounds = [(i, min(len(drive), i + WINDOW)) for i in range(0, len(drive), WINDOW)]
    if type(start_seg) is not int or not 0 <= start_seg <= len(bounds):
        raise ValueError("invalid start_seg")
    z_cur = np.zeros(2 * LINKS, dtype=float) if z_start is None else np.asarray(z_start, dtype=float).copy()
    if z_cur.shape != (2 * LINKS,) or not np.isfinite(z_cur).all():
        raise ValueError("invalid z_start")

    if prefix is not None:
        prefix_states, prefix_accel = prefix
        expected_len = start_seg * WINDOW
        if prefix_states.shape != (expected_len, 2 * LINKS) or prefix_accel.shape != (expected_len, LINKS):
            raise ValueError("prefix shape does not match start_seg")
        state_blocks = [prefix_states.copy()]
        accel_blocks = [prefix_accel.copy()]
    elif start_seg != 0:
        raise ValueError("start_seg > 0 requires prefix")
    else:
        state_blocks = []
        accel_blocks = []

    z_states = [z_cur.copy()]
    for seg in range(start_seg, len(bounds)):
        a, b = bounds[seg]
        wall_seg = lower[a : b + 1]
        path, ctrl = solve_window((profile, drive[a:b], z_cur, links, wall_seg, margin, None), retry=False)
        if links:
            seg_depth = float(np.max(wall_seg[1:, None] - path[1:, links], initial=0.0))
            if 1000.0 * seg_depth > WALL_LIMIT_MM:
                path_r, ctrl_r = solve_window(
                    (profile, drive[a:b], z_cur, links, wall_seg, margin, None), retry=True
                )
                depth_r = float(np.max(wall_seg[1:, None] - path_r[1:, links], initial=0.0))
                if depth_r < seg_depth:
                    path, ctrl = path_r, ctrl_r
        state_blocks.append(path[:-1])
        accel_blocks.append(ctrl)
        z_cur = path[-1].copy()
        z_states.append(z_cur.copy())

    states = np.vstack(state_blocks) if state_blocks else np.zeros((0, 2 * LINKS), dtype=float)
    accel = np.vstack(accel_blocks) if accel_blocks else np.zeros((0, LINKS), dtype=float)
    if links:
        pos = np.vstack([states, z_cur])[:, links]
        depth = float(np.max(lower[:, None] - pos, initial=0.0))
    else:
        depth = 0.0
    motion = ContactMotion(states, z_cur, 0.0, 0.0, 1, accel, 1000.0 * depth)
    if return_states:
        return motion, z_states
    return motion
