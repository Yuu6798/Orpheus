"""World rotations of the pelvis, the spine and the head from the rows of the sheet.

Angles in degrees: yaw to the dancer's left, lean to the left, pitch forward (the face: chin down).
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solveh_banded
from scipy.ndimage import convolve1d
from scipy.spatial.transform import Rotation

from ..kinematics import X, Y, Z, blend, blur, norm, turn
from . import strokes

HIP_LEAD = 0.055  # seconds: the hips start a turn or a tilt before the chest ...
CHEST_LEAD = -0.030  # ... and the chest arrives before the arms it carries
BOW_EASE = 0.040  # seconds: bending forward and back is spread over more time than turning (the whole trunk moves)
FOLD_HIPS = 0.75  # share of the pelvis in the bow that belongs to a deep sit
# Degrees: the hip of the loaded side rises, a moment late. Captured dancers' chests gave no steady answer to it.
LOADED = dict(hip=3.4, wide=0.050, late=0.045)
BREATH = dict(rate=0.52, chest=0.9, shoulder=1.3)  # Hz, degrees: a body that has stopped still breathes
HEAD = dict(share=0.34, lean=0.060, pitch=0.075)  # part of the chest's lean and pitch the head takes over, and how late
NECK = 0.45  # share of the way from the chest to the head that the neck shows


def orient(yaw, lean, pitch):
    return turn(Z, yaw) @ turn(Y, lean) @ turn(X, pitch)


def settle(y, t, width):
    """A compact, centred window: posture changes are spread, the strikes of the arms are not touched."""
    half = max(1, round(width * 2.4 / (t[1] - t[0])))
    window = np.hanning(2 * half + 3)[1:-1]
    return convolve1d(y, window / window.sum(), axis=0, mode="nearest")


def sooner(x, t, lead):
    """The same track, ``lead`` seconds earlier."""
    return np.column_stack([np.interp(t + lead, t, v) for v in np.asarray(x, float).T])


def _response(u, duration):
    """The way from one key to the next of something heavy: it starts slowly, runs behind and comes to rest at the key."""
    gamma, omega, zeta = 1.3, 24, 0.9
    steps = max(48, min(512, int(duration * 300)))
    clock = np.arange(steps + 1) / steps

    def eased(x):
        w = np.clip(x, 0, 1) ** gamma
        return w * w * (3 - 2 * w)

    lead = min(0.45, 1.5 * zeta / (omega * duration))
    x = eased(clock / (1 - lead))
    y = np.empty_like(x)
    cur = y[0] = x[0]
    v = np.zeros_like(cur)
    dt = duration / steps
    n = max(4, int(np.ceil(dt * omega * (1 + zeta) * 2.5)))
    h = dt / n
    for i in range(1, len(x)):
        for j in range(n):
            err = x[i - 1] + (j + 1) / n * (x[i] - x[i - 1]) - cur
            v += h * (omega * omega * err - 2 * zeta * omega * v)
            cur = cur + h * v
        y[i] = cur
    smooth = clock**2 * (3 - 2 * clock)
    ref = eased(clock)
    middle = 16 * smooth**2 * (1 - smooth) ** 2
    result = ref + 0.46 * middle * (y - ref)
    spread = np.clip((0.32 - duration) * 3 + 0.18, 0.16, 0.72)
    return np.interp(u, clock, (1 - spread) * result + spread * smooth)


def heavy_line(rows, t, seconds, fields):
    """The track of the pelvis: a flowing line through the keys, with a little of the lag of a heavy body."""
    values = np.array([[r[name] for name in fields] for r in rows], float)
    times = np.asarray(seconds([r["beat"] for r in rows]), float)
    if len(times) == 1:
        return np.broadcast_to(values[0], (len(t), len(fields))).copy()
    j = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 1)
    k = np.minimum(j + 1, len(times) - 1)
    f = np.zeros(len(t))
    for i, dt in enumerate(np.diff(times)):
        m = (j == i) & (t >= times[i])
        if m.any():
            f[m] = _response((t[m] - times[i]) / dt, dt)
    y = values[j] + (values[k] - values[j]) * f[:, None]
    flow = PchipInterpolator(times, values)(np.clip(t, times[0], times[-1]))
    return flow + 0.14 * (y - flow)


def body_line(rows, t, seconds, fields, shift=0.0):
    """Tracks of the chest and the face with the same strokes as the arms. Equal neighbours are a stop."""
    values = np.array([[r[name] for name in fields] for r in rows], float)
    times = np.asarray(seconds([r["beat"] for r in rows]), float) + shift
    if len(rows) == 1:
        return np.broadcast_to(values[0], (len(t), len(fields))).copy()
    same = [False] + [bool(np.allclose(a, b, atol=1e-9)) for a, b in zip(values[:-1], values[1:], strict=True)]
    how = ["hold" if s else r["how"] for s, r in zip(same, rows, strict=True)]
    size = np.r_[0.0, norm(np.diff(values[:, : min(3, len(fields))], axis=0))] / 20
    options = [dict(over=0.36) if h == "pass" else {} for h in how]
    return strokes.scalar(strokes.lay_out(t, times, how, size, options, same).shares(), values)


def _soft(v):
    return np.logaddexp(v, 0)


def _gate(v):
    return 1 / (1 + np.exp(-np.clip(v, -60, 60)))


def possible(z, rate, down=5.4, up=7.4, near=0.012, sharp=0.45):
    """The closest height a body can follow.

    It cannot drop faster than its weight allows, nor be caught harder than the legs can push (m/s2). A quick
    drop becomes a short fall and a firm catch instead of an even slide.
    """
    n = len(z)
    y = np.asarray(z, float).copy()
    k = rate * rate
    for _ in range(60):
        a = np.r_[0.0, (y[2:] - 2 * y[1:-1] + y[:-2]) * k, 0.0]
        over, under = (a - up) / sharp, (-down - a) / sharp
        e = 3 * (_soft(over) - _soft(under))
        w = 9 * (_gate(over) ** 2 + _gate(under) ** 2) / sharp**2
        g = 3 * (_gate(over) + _gate(under)) / sharp
        w[[0, -1]] = g[[0, -1]] = 0
        # Normal equations of the terms for value and acceleration: five diagonals.
        H = np.zeros((3, n))
        H[0] = 1 / near**2 + k * k * (4 * w + np.r_[w[1:], 0] + np.r_[0, w[:-1]])
        H[1, :-1] = -2 * k * k * (w[:-1] + w[1:])
        H[2, :-2] = k * k * w[1:-1]
        r = g * e * k
        grad = (y - z) / near**2 + (-2 * r + np.r_[r[1:], 0] + np.r_[0, r[:-1]])
        d = solveh_banded(H, -grad, lower=True)
        y += d
        if abs(d).max() < 1e-6:
            break
    return y


def underneath(t, weight):
    """What a body does without being told: the hips answer the weight on each foot, and it breathes."""
    rate = 1 / (t[1] - t[0])
    side = 2 * np.interp(t - LOADED["late"], t, blur(np.asarray(weight, float), LOADED["wide"] * rate)) - 1
    breath = -BREATH["chest"] * np.sin(2 * np.pi * BREATH["rate"] * t + 0.6) * np.clip(0.55 + t / 30, 0, 1)
    return LOADED["hip"] * side, breath


def torso(t, score, seconds, weight, bent=None):
    """Rotations of pelvis, spine and chest, the height of the pelvis, and the lift of both shoulders by breathing.

    ``weight``: share of the right foot; ``bent``: degrees of the bow that belongs to a deep sit (``pelvis.hinge``).
    """
    hips = heavy_line(score["hips"], t, seconds, ("height", "facing", "tilt", "pitch", "twist"))
    level = possible(settle(hips[:, 0], t, 0.030), 1 / (t[1] - t[0]))
    waist = hips[:, 1:4].copy()
    waist[:, 1:] = sooner(waist[:, 1:], t, HIP_LEAD)
    waist[:, 0] = hips[:, 1] + sooner(hips[:, 4:5], t, HIP_LEAD)[:, 0]
    tip = body_line(score["chest"], t, seconds, ("yaw", "lean", "pitch", "spine"), CHEST_LEAD)
    tip[:, 2] = settle(tip[:, 2], t, BOW_EASE)
    raised, breath = underneath(t, weight)
    waist[:, 1] += raised
    tip[:, 2] += breath
    if bent is not None:
        # A deep sit folds at the hip joints: the pelvis goes back, the trunk comes forward over the feet.
        waist[:, 2] += FOLD_HIPS * bent
        tip[:, 2] += bent
    tip[:, 0] += hips[:, 1]
    delayed = np.column_stack([np.interp(t - 0.012, t, v) for v in tip[:, :3].T])
    lower = waist + (delayed - waist) * tip[:, 3, None] * 0.82
    chest = lower + (tip[:, :3] - lower) * 0.59
    joints = zip(("Hips", "Spine", "Chest", "UpperChest"), (waist, lower, chest, tip[:, :3].copy()), strict=True)
    R = {name: orient(*settle(x, t, 0.027).T) for name, x in joints}
    shoulders = np.zeros((len(t), 2)) - BREATH["shoulder"] / BREATH["chest"] * breath[:, None]
    return R, level, shoulders


def _carried(chest, t, lean, pitch):
    """The head is not a gimbal: it takes part of the chest's lean and pitch, a moment later."""
    _, side, bow = Rotation.from_matrix(chest).as_euler("ZYX", degrees=True).T

    def late(x, d):
        return np.interp(t - d, t, x)

    return lean + HEAD["share"] * late(side, HEAD["lean"]), pitch + HEAD["share"] * late(bow, HEAD["pitch"])


def riding(t, score, seconds):
    """How much of the head's own swing applies: ``head_ride``, and nothing where the sheet declares the face key by key."""
    w = np.full(len(t), float(score["head_ride"]))
    for a, b in score["face_held"]:
        a, b = float(seconds(a)), float(seconds(b))
        x = np.clip(np.minimum((t - a) / 0.22, (b - t) / 0.22) + 1, 0, 1)
        w *= 1 - x * x * (3 - 2 * x)
    return w


def _within_collar(local, collar):
    """A collar is in the way of a chin: the tilt of the head against the chest (yaw, lean, pitch) ends softly.

    ``collar``: degrees from which the head yields and where it stops, and how much forward and back count.
    """
    a, b, fore, back = collar
    lean, pitch = local[:, 1], local[:, 2]
    m = np.hypot(lean, np.where(pitch > 0, fore, back) * pitch)
    f = np.where(m > a, (a + (b - a) * np.tanh((m - a) / (b - a))) / np.maximum(m, 1e-3), 1.0)
    return np.column_stack([local[:, 0], lean * f, pitch * f])


def gaze(t, score, seconds, R, collar=None, ride=None):
    """Neck and head. ``ride``: what ``headride.ride`` found, and how much of it applies at every time."""
    y, r, p = body_line(score["face"], t, seconds, ("yaw", "roll", "pitch")).T
    y, r, p = settle(np.stack([y, r, p], 1), t, 0.026).T
    chest = R["UpperChest"]
    own = _carried(chest, t, r, p)
    if ride is not None:
        heading, side, nod, much = ride
        d = heading - np.deg2rad(y)
        swung = r + side * np.cos(d) + nod * np.sin(d), p - side * np.sin(d) + nod * np.cos(d)
        own = tuple(a + much * (b - a) for a, b in zip(own, swung, strict=True))
    local = Rotation.from_matrix(chest.swapaxes(-1, -2) @ orient(y, *own)).as_euler("ZYX", degrees=True)
    if collar is not None:
        local = _within_collar(local, collar)
    clipped = np.clip(local, [-75, -28, -40], [75, 28, 45])
    R["Head"] = chest @ orient(*clipped.T)
    R["Neck"] = blend(chest, R["Head"], np.full(len(t), NECK))
