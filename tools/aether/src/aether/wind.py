"""Analytic wind-field/0.1 in world metres and seconds. Each tool ships its own reader."""

import math
from dataclasses import dataclass

import numpy as np


def _keys(data, allowed):
    if not isinstance(data, dict) or data.keys() - set(allowed):
        raise ValueError("unexpected wind-field keys")


def _value(value, key, minimum=None):
    if type(value) not in (int, float) or not math.isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError(f"invalid wind-field {key}")
    return float(value)


def _vector(row, key):
    v = row.get(key)
    if not isinstance(v, list) or len(v) != 3:
        raise ValueError(f"wind-field {key} needs three components")
    return np.array([_value(x, key) for x in v])


def _direction(row):
    v = _vector(row, "direction")
    length = math.hypot(*v)
    if length == 0 or not math.isfinite(length):
        raise ValueError("invalid wind-field direction")
    return v / length


def _dot(x, v):
    return np.einsum("...i,i->...", x, v)


@dataclass(frozen=True)
class _Gust:
    origin: np.ndarray
    direction: np.ndarray
    start: float
    duration: float
    propagation: float
    peak: float

    @classmethod
    def parse(cls, row):
        _keys(row, ("origin_m", "direction", "start_s", "duration_s", "propagation_mps", "peak_mps"))
        duration = _value(row.get("duration_s"), "duration_s")
        speed = _value(row.get("propagation_mps"), "propagation_mps")
        if duration <= 0 or speed <= 0:
            raise ValueError("wind-field duration_s and propagation_mps must be positive")
        return cls(
            _vector(row, "origin_m"),
            _direction(row),
            _value(row.get("start_s"), "start_s"),
            duration,
            speed,
            _value(row.get("peak_mps"), "peak_mps", 0),
        )

    def phase(self, x, t):
        delay = _dot(x - self.origin, self.direction) / self.propagation
        return np.clip((t - self.start - delay) / self.duration, 0.0, 1.0)


@dataclass(frozen=True)
class _Wave:
    k: np.ndarray
    direction: np.ndarray
    hz: float
    phase: float
    amplitude: float

    @classmethod
    def parse(cls, row):
        _keys(row, ("k_rad_m", "direction", "frequency_hz", "phase_rad", "amplitude_mps"))
        return cls(
            _vector(row, "k_rad_m"),
            _direction(row),
            _value(row.get("frequency_hz"), "frequency_hz", 0),
            _value(row.get("phase_rad", 0), "phase_rad"),
            _value(row.get("amplitude_mps"), "amplitude_mps", 0),
        )


@dataclass(frozen=True)
class WindField:
    base: np.ndarray
    gusts: tuple[_Gust, ...]
    waves: tuple[_Wave, ...]

    @classmethod
    def parse(cls, data):
        _keys(data, ("schema_version", "accepted", "base_mps", "gusts", "waves"))
        if data.get("schema_version") != "wind-field/0.1" or data.get("accepted", False) is not False:
            raise ValueError("expected wind-field/0.1 with no acceptance")
        gusts, waves = data.get("gusts", []), data.get("waves", [])
        if not isinstance(gusts, list) or not isinstance(waves, list) or len(waves) > 3:
            raise ValueError("wind-field needs a list of gusts and up to three waves")
        return cls(
            _vector(data, "base_mps"), tuple(_Gust.parse(g) for g in gusts), tuple(_Wave.parse(w) for w in waves)
        )

    def velocity(self, x, t):
        """Velocity at each world position. A scalar time or one time per position."""
        x = np.asarray(x, float)
        flow = np.broadcast_to(self.base, x.shape).copy()
        for g in self.gusts:
            strength = g.peak * 0.5 * (1 - np.cos(math.tau * g.phase(x, t)))
            flow += strength[..., None] * g.direction
        for w in self.waves:
            strength = w.amplitude * np.sin(_dot(x, w.k) - math.tau * w.hz * t + w.phase)
            flow += strength[..., None] * w.direction
        return flow

    def displacement(self, x, t):
        """Exact integral at fixed sample positions from 0 to t. Not a particle trajectory."""
        x = np.asarray(x, float)
        shift = np.broadcast_to(self.base, x.shape) * t
        for g in self.gusts:
            u0, u1 = g.phase(x, 0.0), g.phase(x, t)
            area = u1 - u0 - (np.sin(math.tau * u1) - np.sin(math.tau * u0)) / math.tau
            shift += (0.5 * g.peak * g.duration * area)[..., None] * g.direction
        for w in self.waves:
            angle = _dot(x, w.k) - math.pi * w.hz * t + w.phase
            area = w.amplitude * t * np.sinc(w.hz * t) * np.sin(angle)
            shift += area[..., None] * w.direction
        return shift
