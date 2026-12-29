"""Follow a projected 3D face and its strands on one frontal illustration."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial import KDTree

from .eyes import curve


def _complex(points):
    return points[..., 0] + 1j * points[..., 1]


def xy(z):
    return np.stack([z.real, z.imag], axis=-1)


def _series(a):
    data = np.asarray(a)
    if data.ndim != 3 or data.shape[-1] != 2 or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError("expected a finite (frames, points, 2) array")
    return data.astype(float)


def _follow(driver, fps, omega, damping):
    if not (1 <= fps <= 240 and 0 < omega <= 120 and 0 < damping <= 4) or omega > fps * 10:
        raise ValueError("invalid speed or damping of the follower")
    steps = 10
    times = np.arange(len(driver))
    ticks = np.arange((len(driver) - 1) * steps + 1) / steps
    dt = 1 / fps / steps
    drag = 2 * damping * omega

    def sample(axis):
        slope = PchipInterpolator(times, axis).derivative()(times)
        slope[-1] = 0
        return CubicHermiteSpline(times, axis, slope)(ticks)

    def solve(force):
        path = np.zeros(len(ticks), complex)
        v = x = 0j
        for j in range(1, len(path)):
            v = (v + dt * (force[j] - omega**2 * x)) / (1 + drag * dt)
            x += dt * v
            path[j] = x
        return path

    position = sample(driver.real) + 1j * sample(driver.imag)
    speed = np.gradient(position, dt)
    force = -(np.gradient(speed, dt) + drag * speed)
    impulse = np.zeros(len(ticks), complex)
    impulse[1] = 1
    impact = np.zeros((1, len(ticks)))
    impact[0, 1:] = solve(impulse).real[1:][::-1]
    energy = impact @ impact.T
    miss = solve(force)[-1:]
    correction = impact.T @ np.linalg.solve(energy + 1.0e-12 * energy, -miss)
    return solve(force + correction)[::steps]


@dataclass(frozen=True)
class Motion:
    """The first row of each projection is the registration pose, followed by film frames."""

    origin: complex
    angle: np.ndarray
    ratio: np.ndarray
    centre: np.ndarray
    lag: np.ndarray
    rest: np.ndarray
    delta: np.ndarray
    distance: float

    def grid(self, size):
        w, h = size
        gh, gw = h // 10, w // 10
        if min(gh, gw) < 1:
            raise ValueError("small source plate")
        j, i = np.mgrid[:gh, :gw]
        z = (i + 0.5) * w / gw - 0.5 + 1j * ((j + 0.5) * h / gh - 0.5)
        d = self.distance
        k = min(10, len(self.rest))
        dist, ids = KDTree(xy(self.rest), leafsize=16).query(xy(z), k=k)
        if k == 1:
            dist = dist[..., None]
            ids = ids[..., None]
        weight = 1.0 / (dist**2 + (0.19 * d) ** 2) ** 1.4
        weight /= weight.sum(2, keepdims=True)
        x = (z.real - self.origin.real) / d
        y = (z.imag - self.origin.imag) / d
        r = np.sqrt((x / 1.025) ** 2 + ((y - 0.15) / 1.04) ** 2)
        mask = curve((r - 0.83) / 0.29)
        mask = np.maximum(mask, curve((-y - 0.20) / 0.17) * curve((0.95 + y) / 0.56) * 0.53)
        mask *= curve((1.07 + y) / 0.70)
        trailing = np.clip((y + 0.5) / 1.9, 0.04, 0.80)
        for delta, lag in zip(self.delta, self.lag, strict=True):
            movement = mask * (np.sum(delta[ids] * weight, axis=-1) * 0.66 + lag * trailing)
            movement *= np.minimum(1.0, 0.11 * d / np.maximum(1.0e-8, abs(movement)))
            yield movement


def register(centres, face, hair, torso, *, fps, omega=13.0, damping=0.64):
    """Use the same two eyes, ordered horizontally. Torso markers are head, then hips."""
    eyes = _series(np.asarray(centres)[None])[0]
    a, b, c = map(_series, (face, hair, torso))
    if (
        eyes.shape != (2, 2)
        or a.shape[1] != 2
        or b.shape[1] == 0
        or len(a) < 3
        or c.shape != a.shape
        or len(b) != len(a)
    ):
        raise ValueError("expected matching head, hair and body markers for one shot")
    projected = _complex(a)
    span = projected[:, 1] - projected[:, 0]
    if np.any(abs(span) < 1.0e-6) or a[0, 0, 0] >= a[0, 1, 0] or eyes[0, 0] >= eyes[1, 0]:
        raise ValueError("coincident or reversed eyes")
    origin = _complex(eyes).mean()
    source = _complex(a[0] - a[0].mean(0))
    target = _complex(eyes - eyes.mean(0))
    fit = target @ np.conj(source) / (np.abs(source) ** 2).sum()
    base = origin - fit * _complex(a[0].mean(0))
    centres = projected[1:].mean(1)
    offsets = centres - projected[0].mean()
    centre = origin + fit * (offsets - np.mean(offsets)) * 0.43
    angle = np.unwrap(np.angle(span[1:] / span[0]))
    zoom = np.abs(span[1:] / span[0])
    ratio = zoom * np.exp(1j * angle)
    rest = _complex(b[0]) * fit + base
    local = (_complex(b[1:]) - centres[:, None]) * fit / ratio[:, None] + origin
    lag = _follow(fit * (_complex(c[1:, 0]) - _complex(c[1:, 1])), fps, omega, damping)
    if not np.isfinite(lag).all():
        raise ValueError("unstable follower")
    return Motion(origin, angle, ratio, centre, lag, rest, local - rest, float(np.linalg.norm(eyes[1] - eyes[0])))
