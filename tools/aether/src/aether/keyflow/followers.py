"""Projected follower displacement. Keys are integer frame offsets starting at zero."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


def _inertia(position, keys, samples, fps, omega=10.5, damping=0.58):
    dt = 1 / fps / samples
    times = np.arange(keys[-1] * samples + 1) / samples
    ends = keys[1:] * samples
    drag = 2 * damping * omega

    def axis(x):
        rate = PchipInterpolator(keys, x).derivative()(keys)
        rate[-1] = 0
        return CubicHermiteSpline(keys, x, rate)(times)

    def solve(force):
        response = np.zeros(len(times), complex)
        x = v = 0j
        for i in range(1, len(times)):
            v = (v + dt * (force[i] - omega**2 * x)) / (1 + drag * dt)
            x += dt * v
            response[i] = x
        return response

    driver = axis(position[keys, 0]) + 1j * axis(position[keys, 1])
    speed = np.gradient(driver, dt)
    push = -(np.gradient(speed, dt) + drag * speed)
    tap = np.zeros(len(times), complex)
    tap[1] = 1
    unit = solve(tap).real
    influence = np.zeros((len(ends), len(times)))
    for row, t in zip(influence, ends, strict=True):
        row[1 : t + 1] = unit[t:0:-1]
    gram = influence @ influence.T
    wind = influence.T @ np.linalg.solve(gram + 1e-12 * np.eye(len(ends)) * gram.max(), -solve(push)[ends])
    lag = solve(push + wind)[::samples]
    if not np.isfinite(lag).all() or np.max(np.abs(lag[keys])) >= 1e-4:
        raise ValueError("spring does not land at the supplied drawings")
    lag[keys] = 0
    return np.stack([lag.real, lag.imag], axis=1).astype(np.float32)


def response(projected, keys, fps, drivers, chains, control, weight, levels, gain=0.23):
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
    if 10 * len(projected) * (len(keys) - 1) > 16777216:
        raise ValueError("split long clips into shots before fitting the followers")
    tails = np.zeros((projected.shape[1], len(drivers)))
    for index, segments in chains:
        for order, joint in enumerate(segments):
            tails[joint, index] = gain * ((order + 0.5) / len(segments)) ** 1.15
    mixed = (tails[control] * (weight[:, :, None] / float(levels))).sum(1).astype(np.float32)
    lags = np.stack([_inertia(projected[:, driver, :2], np.asarray(keys), 10, fps) for driver in drivers], axis=1)
    return lags, mixed


def offset(markers, lags, mixed, frame):
    """Key poses are exact. Signed depth comes only from the projected motion."""
    moved = markers[frame].copy()
    lagxy = np.zeros((len(moved), 2), np.float32)
    for i, value in enumerate(lags[frame]):
        lagxy += mixed[:, i, None] * value
    moved[:, :2] += lagxy
    return moved
