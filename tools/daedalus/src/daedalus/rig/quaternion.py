"""Turns as quaternions (x, y, z, w) on the last axis, any number of axes before it. Light enough for one tick of time."""

import numpy as np

STILL = np.array([0.0, 0.0, 0.0, 1.0])


def multiply(a, b):
    """First b, then a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 1] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 2] = aw * bz + ax * by - ay * bx + az * bw
    out[..., 3] = aw * bw - ax * bx - ay * by - az * bz
    return out


def back(q):
    """The turn back."""
    return np.asarray(q, float) * np.array([-1.0, -1.0, -1.0, 1.0])


def rotate(q, v):
    q, v = np.asarray(q, float), np.asarray(v, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    a, b, c = v[..., 0], v[..., 1], v[..., 2]
    tx, ty, tz = 2.0 * (y * c - z * b), 2.0 * (z * a - x * c), 2.0 * (x * b - y * a)
    out = np.empty((*np.broadcast_shapes(q.shape[:-1], v.shape[:-1]), 3))
    out[..., 0] = a + w * tx + (y * tz - z * ty)
    out[..., 1] = b + w * ty + (z * tx - x * tz)
    out[..., 2] = c + w * tz + (x * ty - y * tx)
    return out


def about(axis, degrees):
    axis = np.asarray(axis, float)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    h = np.radians(np.asarray(degrees, float))[..., None] / 2
    return np.concatenate([axis * np.sin(h), np.cos(h) * np.ones_like(axis[..., :1])], axis=-1)


def arc(a, b):
    """The shortest turn from direction a to direction b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    w = 1.0 + (a * b).sum(-1, keepdims=True)
    q = np.concatenate([np.cross(a, b), np.maximum(w, 1e-9)], axis=-1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def twist(q, axis):
    """The part of a turn that goes around an axis."""
    q, axis = np.asarray(q, float), np.asarray(axis, float)
    d = (q[..., :3] * axis).sum(-1, keepdims=True)
    t = np.concatenate([axis * d, q[..., 3:]], axis=-1)
    n = np.linalg.norm(t, axis=-1, keepdims=True)
    t = np.where(n > 1e-9, t / np.maximum(n, 1e-9), STILL)
    return np.where(t[..., 3:] < 0, -t, t)


def slerp(a, b, k):
    """From a, where k is 0, to b, where it is 1, the near way round."""
    d = (a * b).sum(-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.clip(np.abs(d), -1, 1)
    th = np.arccos(d)
    s = np.sin(th)
    k = np.asarray(k)[..., None]
    small = s < 1e-5
    wa = np.where(small, 1 - k, np.sin((1 - k) * th) / np.where(small, 1, s))
    wb = np.where(small, k, np.sin(k * th) / np.where(small, 1, s))
    q = a * wa + b * wb
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def matrix(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )
