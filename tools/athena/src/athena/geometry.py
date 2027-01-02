"""Rotations and distances for whole takes at once. Metres, +Z up, the actor faces -Y, its left hand is +X."""

import numpy as np

X, Y, Z = np.eye(3)
FORWARD = -Y


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def norm(v):
    return np.sqrt(dot(v, v))


def cross(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    u, v, w = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([y * w - z * v, z * u - x * w, x * v - y * u], axis=-1)


def unit(v, fallback=Z):
    """Directions. What has no length gets the fallback instead of a division by zero."""
    v = np.asarray(v, float)
    size = norm(v)[..., None]
    return np.where(size > 1e-12, v / np.maximum(size, 1e-300), fallback)


def across(v, axis):
    """The part of v that is perpendicular to a unit axis."""
    return v - dot(v, axis)[..., None] * axis


def mv(matrix, vector):
    return (matrix @ np.asarray(vector)[..., None])[..., 0]


def turn(axis, degrees):
    """Rotation matrices about one of the three axes."""
    a = np.radians(np.asarray(degrees, float))
    c, s, out = np.cos(a), np.sin(a), np.zeros((*a.shape, 3, 3))
    i, j, k = {"x": (0, 1, 2), "y": (1, 2, 0), "z": (2, 0, 1)}[axis]
    out[..., i, i] = 1
    out[..., j, j] = out[..., k, k] = c
    out[..., k, j], out[..., j, k] = s, -s
    return out


def matrix(vector):
    """Rotation matrices from rotation vectors: the axis times the angle in radians."""
    v = np.asarray(vector, float)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    square = dot(v, v)
    a = np.sqrt(square)
    tiny = a < 1e-4
    safe = np.where(tiny, 1.0, a)
    s = np.where(tiny, 1 - square / 6, np.sin(a) / safe)
    c = np.where(tiny, 0.5 - square / 24, (1 - np.cos(a)) / (safe * safe))
    out = np.empty((*v.shape[:-1], 3, 3))
    out[..., 0, 0], out[..., 1, 1], out[..., 2, 2] = (1 - c * (square - w * w) for w in (x, y, z))
    out[..., 0, 1], out[..., 1, 0] = c * x * y - s * z, c * x * y + s * z
    out[..., 0, 2], out[..., 2, 0] = c * x * z + s * y, c * x * z - s * y
    out[..., 1, 2], out[..., 2, 1] = c * y * z - s * x, c * y * z + s * x
    return out


def quaternion(m):
    """[w, x, y, z] with w >= 0. Divides by the largest of the four, so that half a turn is as exact as a small one."""
    a, b, c = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    wx, wy, wz = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    xy, xz, yz = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    rows = np.stack([
        1 + a + b + c, wx, wy, wz, wx, 1 + a - b - c, xy, xz, wy, xy, 1 - a + b - c, yz, wz, xz, yz, 1 - a - b + c,
    ], axis=-1).reshape(*a.shape, 4, 4)  # fmt: skip
    best = np.argmax(np.diagonal(rows, axis1=-2, axis2=-1), axis=-1)
    q = np.take_along_axis(rows, best[..., None, None], axis=-2)[..., 0, :]
    q = q / np.sqrt(dot(q, q))[..., None]
    return np.where(q[..., :1] < 0, -q, q)


def rotvec(m):
    q = quaternion(np.asarray(m, float))
    size = norm(q[..., 1:])
    scale = np.where(size > 1e-9, 2 * np.arctan2(size, q[..., 0]) / np.maximum(size, 1e-300), 2.0)
    return q[..., 1:] * scale[..., None]


def about(axis, degrees):
    """Rotation matrices about arbitrary unit axes."""
    return matrix(np.asarray(axis, float) * np.radians(np.asarray(degrees, float))[..., None])


def angle(a, b):
    """Degrees between two rotations."""
    return np.degrees(norm(rotvec(np.swapaxes(a, -1, -2) @ b)))


def between(a, b):
    """Degrees between two directions."""
    return np.degrees(np.arctan2(norm(cross(a, b)), dot(a, b)))


def arc(a, b):
    """The shortest turns that take the directions a to the directions b."""
    a, b = np.broadcast_arrays(unit(a), unit(b))
    c, v = dot(a, b), cross(a, b)
    square = dot(v, v)
    flat = (c < 0) & (square < 1e-18)  # exactly opposite: any axis across does, take the same one every time
    share = np.where(c < 0, (1 - c) / np.where(flat | (square == 0), 1.0, square), 1 / np.maximum(1 + c, 0.5))
    out = np.einsum("...i,...j->...ij", v, v * share[..., None])
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    for i, j, w in ((2, 1, x), (0, 2, y), (1, 0, z)):
        out[..., i, j] += w
        out[..., j, i] -= w
    for i in range(3):
        out[..., i, i] += c
    if np.any(flat):
        side = unit(cross(a, np.where(np.abs(a[..., :1]) < 0.9, X, Y)))
        half = 2 * np.einsum("...i,...j->...ij", side, side) - np.eye(3)
        out = np.where(flat[..., None, None], half, out)
    return out


def blend(a, b, amount):
    """Go from one rotation to another along the shorter way."""
    return a @ matrix(rotvec(np.swapaxes(a, -1, -2) @ b) * np.asarray(amount)[..., None])


def blend_over(a, b, amount):
    """The same for moments in a row, without a jump when the longer way becomes the shorter one on the way.

    Half way through a hand-over the shorter way counts. Before and after that the turns go on from there.
    """
    amount = np.broadcast_to(np.asarray(amount, float), len(a))
    way = rotvec(np.swapaxes(a, -1, -2) @ b)
    on = (amount > 1e-3) & (amount < 1)  # where nothing of the turn is left, it may go on the other way around
    if (on & (norm(way) > 2.0)).any():
        other = way - 2 * np.pi * unit(way)
        for first, last in np.flatnonzero(np.diff(np.r_[0, on, 0])).reshape(-1, 2):
            middle = first + int(np.argmin(np.abs(amount[first:last] - 0.5)))
            for rows in range(middle + 1, last), range(middle - 1, first - 1, -1):
                before = way[middle]
                for i in rows:
                    if norm(other[i] - before) < norm(way[i] - before):
                        way[i] = other[i]
                    before = way[i]
    return a @ matrix(way * amount[:, None])


def twist(rotation, axis):
    """Degrees of a rotation that go around a fixed axis, the near way round (-180 to 180)."""
    q = quaternion(rotation)
    a = np.degrees(2 * np.arctan2(dot(q[..., 1:], axis), q[..., 0]))
    return (a + 180) % 360 - 180


def frame(z, edge):
    """Columns [x, y, z] of a weapon whose blade runs along z and whose edge (-y) looks as far as it can at `edge`."""
    z = unit(z)
    y = -unit(across(np.broadcast_to(edge, z.shape), z), X)
    return np.stack([cross(y, z), y, z], axis=-1)


def ease(u):
    """From 0 to 1, starting and stopping without a jerk."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


def hump(u):
    """0 at both ends and 1 in the middle, flat at all three."""
    u = np.clip(u, 0.0, 1.0)
    return 64 * (u * (1 - u)) ** 3


def arch(u):
    """0 at both ends and 1 in the middle. Off the ground at once, as a foot that is lifted."""
    u = np.clip(u, 0.0, 1.0)
    return 8 * (u * (1 - u)) ** 1.5


def two_link(start, target, upper, lower, pole):
    """Middle joint and end of a two-bone limb that bends towards `pole`. The end stops where the limb is straight."""
    way = target - start
    far = norm(way)
    d = np.clip(far, abs(upper - lower) + 1e-6, upper + lower - 1e-9)
    along = unit(way, -Z)
    a = (d * d + upper * upper - lower * lower) / (2 * d)
    h = np.sqrt(np.maximum(0.0, upper * upper - a * a))
    side = unit(across(pole, along), X)
    return start + a[..., None] * along + h[..., None] * side, start + d[..., None] * along


def segment_gap(p, q, a, b):
    """Shortest distances between the segments p-q and a-b, and where they are on both (0 to 1)."""
    p, q, a, b = np.broadcast_arrays(*(np.asarray(v, float) for v in (p, q, a, b)))
    u, v, w = q - p, b - a, p - a
    uu, vv, uv, uw, vw = dot(u, u), dot(v, v), dot(u, v), dot(u, w), dot(v, w)
    den = uu * vv - uv * uv
    safe = den > 1e-12 * np.maximum(uu * vv, 1e-300)
    s = np.clip(np.where(safe, (uv * vw - vv * uw) / np.where(safe, den, 1), 0.0), 0, 1)
    t = np.clip(np.where(vv > 1e-18, (uv * s + vw) / np.maximum(vv, 1e-300), 0.0), 0, 1)
    s = np.clip(np.where(uu > 1e-18, (uv * t - uw) / np.maximum(uu, 1e-300), 0.0), 0, 1)
    return norm(w + s[..., None] * u - t[..., None] * v), s, t
