"""Cubic landmarks and a damped follower pinned at exposure times."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.signal import cont2discrete, lfilter


def spline(frames, points):
    """Do not coast past turning points or stop at every drawing."""
    tangents = PchipInterpolator(frames, points, axis=0)(frames, 1)
    return CubicHermiteSpline(frames, points, tangents, axis=0)


def follower(frames, driver, fps, omega=8.0, damping=0.6):
    """Relative displacement, in screen pixels. One constant control per substep.

    Solve only in the small space of drawing times. The forward and constrained
    runs share the identical zero-order-hold integrator. No integration backwards.
    """
    if not (1 <= fps <= 240 and 0 < omega <= 120 and 0 < damping <= 4):
        raise ValueError("invalid spring rate, damping or fps")
    frames = np.asarray(frames, int) - frames[0]
    if np.max(np.diff(frames)) <= 5:
        return np.zeros((frames[-1] + 1, 2))
    steps = int(np.ceil(240 / fps))
    dt = 1 / (steps * fps)
    drag = 2 * damping * omega
    position = spline(frames / fps, driver)
    ticks = frames * steps
    time = (np.arange(ticks[-1]) + 0.5) * dt
    force = -position(time, 2) - drag * position(time, 1)
    a, b, c, _, _ = cont2discrete(
        (
            np.array([[0.0, 1], [-(omega**2), -drag]]),
            np.array([[0.0], [1.0]]),
            np.array([[1.0, 0]]),
            np.zeros((1, 1)),
        ),
        dt,
    )
    # e[n+1] = C B force[n] + C A B force[n-1] + ...
    trace = np.trace(a)
    num = [(c @ b).item(), (c @ (a - trace * np.eye(2)) @ b).item()]
    den = [1.0, -trace, np.linalg.det(a)]
    impulse = np.zeros(len(time))
    impulse[0] = 1
    response = lfilter(num, den, impulse)
    h = np.zeros((len(ticks) - 1, len(time)))
    for row, end in zip(h, ticks[1:], strict=True):
        row[:end] = response[:end][::-1]
    gram = h @ h.T
    weights = np.linalg.solve(gram + np.eye(len(h)) * np.max(gram) * 1e-13, -h @ force)
    deviation = lfilter(num, den, force + h.T @ weights, axis=0)
    if not np.isfinite(deviation).all() or np.max(abs(deviation[ticks[1:] - 1])) > 1e-5:
        raise ValueError("spring failed to reach drawings")
    lag = np.vstack((np.zeros((1, 2)), deviation[steps - 1 :: steps]))
    lag[frames] = 0
    return lag


def follow_chain(points, offset):
    """Apply lag along a hanging chain, keeping its pivot and segment lengths."""
    result = np.array(points, float)
    if len(result) <= 1 or not np.any(offset):
        return result
    shifted = result + np.linspace(0, 1, len(result))[:, None] ** 2 * offset
    for i, edge in enumerate(np.diff(result, axis=0), 1):
        target = shifted[i] - result[i - 1]
        radius = np.linalg.norm(target)
        delta = target * (np.linalg.norm(edge) / radius) if radius > 1e-9 else edge
        result[i] = result[i - 1] + delta
    return result
