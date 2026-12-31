"""Local 1-D preview of a known eight-link drive, with free terminal state.

Positions and velocities are sampled *before* each tick. There are no contact
forces here. A joint-space or surface test still needs the posed character.
"""

from dataclasses import dataclass

import numpy as np

RATE = 240
LINKS = 8
WINDOW = 2 * RATE
DT = 1.0 / RATE
DRAG = 0.6 * DT


def _step():
    """Linear half-step taking (positions, velocities) and the root drive to v."""
    omega = 2 * np.pi * np.linspace(3.4, 1.8, LINKS)
    spring = omega**2
    stiffness = np.diag(-spring) + np.diag(spring[1:], -1)
    stiffness += np.diag(0.20 * spring[1:], 1) - np.diag(np.r_[0.20 * spring[1:], 0.0])
    damping = np.diag(1 - DT * 0.36 * omega)
    return np.hstack([DT * stiffness, damping]), DT * spring[0]


STEP, ROOT = _step()


@dataclass(frozen=True)
class Motion:
    state: np.ndarray
    terminal: np.ndarray
    position_jump_mm: float
    velocity_jump_mm_s: float
    passes: int


def _segments(drive, starts):
    """Advance all complete windows together. The only short window is last."""
    count = len(starts)
    width = min(len(drive), WINDOW)
    tail = len(drive) - (count - 1) * width
    state = starts.copy()
    path = np.empty((count, width, 2 * LINKS))
    # z0 is fixed and the terminal state is free. Only interior segments can
    # propagate a boundary update. Save drag terms until we know if one is needed.
    divisors = np.empty((width, max(0, count - 2), LINKS))
    for tick in range(width):
        active = count if tick < tail else count - 1
        now = state[:active]
        path[:active, tick] = now
        half = now @ STEP.T
        half[:, 0] += ROOT * drive[tick::width]
        divisor = 1.0 + DRAG * abs(half)
        if count > 2:
            divisors[tick] = divisor[1 : count - 1]
        now[:, LINKS:] = half / divisor
        now[:, :LINKS] += DT * now[:, LINKS:]
    return path.reshape(-1, 2 * LINKS)[: len(drive)], state, divisors


def _stitch(starts, residual, divisors):
    """Solve the unit lower-bidiagonal seam system. No weights or normal equations."""
    # Exactly closed leading seams carry zero change. Never round small gaps to zero.
    first = int(np.argmax(np.any(residual != 0, axis=1)))
    change = residual[first]
    starts[first + 1] += change
    remaining = len(residual) - first - 1
    if not remaining:
        return
    tangent = np.tile(np.eye(2 * LINKS), (remaining, 1, 1))
    for divisor in divisors[:, first:]:
        # d(v / (1 + c |v|))/dv = 1 / (1 + c |v|)^2, also at zero.
        tangent[:, LINKS:] = (STEP @ tangent) / divisor[:, :, None] ** 2
        tangent[:, :LINKS] += DT * tangent[:, LINKS:]
    for i, gap in enumerate(residual[first + 1 :]):
        change = gap + tangent[i] @ change
        starts[first + i + 2] += change


def shoot(drive):
    """Newton multiple shooting. The initial state is fixed, so forward block
    substitution solves the square seam system in O(number of segments).
    """
    drive = np.asarray(drive, dtype=float)
    if drive.ndim != 1 or not drive.size or not np.isfinite(drive).all():
        raise ValueError("expected a nonempty 1-D finite drive in metres")
    count = (len(drive) + WINDOW - 1) // WINDOW
    starts = np.zeros((count, 2 * LINKS))
    for iteration in range(1, 9):
        path, ends, divisors = _segments(drive, starts)
        residual = ends[:-1] - starts[1:]
        if not np.isfinite(ends).all():
            raise ValueError("non-finite swing state")
        if np.max(abs(residual), initial=0.0) <= 1.0e-10:
            return Motion(
                path,
                ends[-1],
                float(1e3 * np.max(abs(residual[:, :LINKS]), initial=0.0)),
                float(1e3 * np.max(abs(residual[:, LINKS:]), initial=0.0)),
                iteration,
            )
        _stitch(starts, residual, divisors)
    raise ValueError("swing segment boundaries did not converge")


def response(basis, ticks, links, motion=None):
    """Sensitivities at the given motion (initially rest). Link -1 is the drive.

    Only materialise the requested rows, never a time-by-time convolution matrix.
    """
    rows = np.empty((len(ticks), basis.shape[1]))
    root = links == -1
    rows[root] = basis[ticks[root]]
    selected = np.flatnonzero(~root)
    if not len(selected):
        return rows
    selected = selected[np.argsort(ticks[selected], kind="stable")]
    # With v = half / (1 + c |half|), the drag derivative equals
    # (1 - c |v|)^2. The updated velocity is in the next pre-tick state.
    slopes = None if motion is None else (1 - DRAG * abs(motion.state[1:, LINKS:])) ** 2
    z = np.zeros((2 * LINKS, basis.shape[1]))
    at = 0
    for tick in range(int(ticks[selected[-1]]) + 1):
        while at < len(selected) and ticks[selected[at]] == tick:
            r = selected[at]
            rows[r] = z[links[r]]
            at += 1
        if at == len(selected):
            break
        z[LINKS:] = STEP @ z
        z[LINKS] += ROOT * basis[tick]
        if slopes is not None:
            z[LINKS:] *= slopes[tick, :, None]
        z[:LINKS] += DT * z[LINKS:]
    return rows


def sample(drive, motion, ticks, links):
    return np.where(links == -1, drive[ticks], motion.state[ticks, links])
