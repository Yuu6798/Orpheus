"""Analytic world-space FX. Frame time and point index are the only animation inputs."""

import numpy as np

from .contract import keys, number, vector
from .lighting import unit
from .raster import Gaussians

GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))
# Default radius, height, standard deviation, peak opacity and RGB.
DEFAULTS = {
    "aura_shell": (0.56, 1.9, 0.026, 0.24, [0.39, 0.91, 1.0]),
    "ribbon_trail": (0.65, 0.9, 0.023, 0.6, [1.0, 0.65, 0.22]),
    "mist_volume": (2.0, 1.4, 0.16, 0.09, [0.38, 0.48, 0.71]),
    "bokeh_motes": (2.3, 2.2, 0.018, 0.8, [1.0, 0.85, 0.51]),
}


def halton(n, base):
    index = np.arange(1, n + 1)
    out = np.zeros(n)
    ratio = 1.0
    while index.any():
        index, digit = np.divmod(index, base)
        ratio /= base
        out += ratio * digit
    return out


def _outer(axis):
    return axis[:, :, None] * axis[:, None, :]


def _aura(i, phase, radius, height, sigma):
    # Fibonacci sphere with an ellipsoidal tangent footprint.
    z = 1 - 2 * (i + 0.5) / len(i)
    phi = i * GOLDEN_ANGLE + 0.7 * phase
    r = np.sqrt(1 - z * z)
    normal = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    size = np.array([radius, radius, height / 2])
    points = normal * size * (1 + 0.045 * np.sin(3 * phi + phase))[:, None]
    cov = sigma**2 * (np.eye(3) - 0.75 * _outer(unit(normal / size)))
    return points, cov, 0.55 + 0.45 * np.cos(2 * phase + phi) ** 2


def _trail(i, time, speed, radius, height, sigma, duration, shots, camera):
    u = (i + 0.5) / len(i)
    times = time - u * duration
    phi = 5.0 * times * speed
    points = np.column_stack([radius * np.cos(phi), radius * np.sin(phi), height * 0.5 * np.sin(0.62 * phi)])
    # Sample the dancer's path at the emission time, so a moving character leaves its trail behind.
    history = np.array([c.dancer for c in shots])
    clock = [c.seconds for c in shots]
    points += np.column_stack([np.interp(times, clock, x) for x in history.T]) - camera.dancer
    step = np.gradient(points, axis=0) if len(i) > 1 else np.zeros_like(points)
    cov = (sigma * (1 - 0.6 * u))[:, None, None] ** 2 * np.eye(3) + 0.55 * _outer(step)
    return points, cov, (1 - u) ** 1.5


def _volume(n, phase, radius, height, sigma, mist):
    u, v, w, size = [halton(n, base) for base in (2, 3, 5, 7)]
    angle = 2 * np.pi * u + phase * (0.15 if mist else 0.07)
    r = radius * np.sqrt(v)
    if mist:
        z = w - 0.5 + 0.08 * np.sin(angle * 2 + phase)
        alpha = 0.55 + 0.45 * np.cos(angle + phase) ** 2
        shape = [1.5, 1.0, 0.48]
    else:
        z = (w + 0.13 * phase) % 1 - 0.5
        alpha = np.cos(np.pi * z) ** 2 * (0.45 + 0.55 * np.sin(angle * 3 - phase) ** 2)
        shape = [1.0, 1.0, 1.0]
    points = np.column_stack([r * np.cos(angle), r * np.sin(angle), height * z])
    cov = (sigma * (0.45 + size))[:, None, None] ** 2 * np.diag(np.square(shape))
    return points, cov, alpha


def field(config, camera, shots):
    keys(
        config,
        ("kind", "count", "color", "radius_m", "height_m", "sigma_m", "opacity", "speed", "offset_m", "trail_s"),
        "field",
    )
    kind = config["kind"]
    if kind not in DEFAULTS:
        raise ValueError(f"unknown field: {kind}")
    if "trail_s" in config and kind != "ribbon_trail":
        raise ValueError("trail_s is only valid for ribbon_trail")
    n = config.get("count", 128)
    if type(n) is not int or n < 1:
        raise ValueError("field.count must be a positive integer")
    r, h, s, a, rgb = DEFAULTS[kind]
    radius = number(config.get("radius_m", r), "radius_m", positive=True)
    height = number(config.get("height_m", h), "height_m", positive=True)
    sigma = number(config.get("sigma_m", s), "sigma_m", positive=True)
    opacity = number(config.get("opacity", a), "opacity", lower=0, upper=1)
    speed = number(config.get("speed", 1), "speed")
    color = vector(config.get("color", rgb), 3, "color", lower=0, upper=1)
    center = camera.dancer + vector(config.get("offset_m", [0, 0, 0]), 3, "offset_m")
    time = camera.seconds
    if kind == "aura_shell":
        points, cov, alpha = _aura(np.arange(n), time * speed, radius, height, sigma)
    elif kind == "ribbon_trail":
        duration = number(config.get("trail_s", 1.1), "trail_s", positive=True)
        points, cov, alpha = _trail(np.arange(n), time, speed, radius, height, sigma, duration, shots, camera)
    else:
        points, cov, alpha = _volume(n, time * speed, radius, height, sigma, kind == "mist_volume")
    return Gaussians(points + center, cov, np.broadcast_to(color, (n, 3)), opacity * alpha)
