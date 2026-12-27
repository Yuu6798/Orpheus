"""Symmetric quadratic exposure, evaluated once per world-space sample before projection."""

from dataclasses import dataclass

import numpy as np


def fraction(shots, i, angle):
    """Fractions of a frame. A cut or a missing neighbour closes the shutter."""
    if not angle or not 0 < i < len(shots) - 1:
        return 0.0
    a, b, c = shots[i - 1 : i + 2]
    if a.T + 1 != b.T or b.T + 1 != c.T:
        return 0.0
    return angle / 360.0 if a.shot_id == b.shot_id == c.shot_id else 0.0


@dataclass(frozen=True)
class QuadraticExposure:
    previous: np.ndarray
    following: np.ndarray
    fraction: float
    start: int = 0


def moments(center, covariance, previous, following, fraction):
    """Mean and covariance of p + v*t + a*t²/2, uniform |t| <= fraction/2."""
    v = (following - previous) * 0.5
    a = (following - center) + (previous - center)
    t2 = fraction**2
    mean = center + (t2 / 24) * a
    expanded = covariance + (t2 / 12) * (v[:, :, None] * v[:, None, :])
    expanded += (t2**2 / 720) * (a[:, :, None] * a[:, None, :])
    return mean, expanded


def expose(start, mu, cov, exposures):
    """Intersect the projection batch with moving groups. Keep the original for flux compensation."""
    mean, expanded = mu, cov
    for e in exposures:
        left = max(start, e.start)
        right = min(start + len(mu), e.start + len(e.previous))
        if right <= left:
            continue
        part = slice(left - start, right - start)
        path = slice(left - e.start, right - e.start)
        previous, following = e.previous[path], e.following[path]
        if np.array_equal(mu[part], previous) and np.array_equal(mu[part], following):
            continue
        if expanded is cov:
            mean, expanded = mu.copy(), cov.copy()
        mean[part], expanded[part] = moments(mu[part], cov[part], previous, following, e.fraction)
    return mean, expanded
