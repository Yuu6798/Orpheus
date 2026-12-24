"""How a body goes from one written pose to the next.

If every joint leaves a key and stops at the next one at the same instant, a dance looks like a row of
photographs. Here each key is reached by one stroke per joint, and the strokes overlap:

* a stroke speeds up first and brakes longer (fastest at 42 to 55 % of its time);
* a pose that is only passed is passed: the next stroke starts before the last one has ended, so the hand
  never stands still there, and it turns round in a loop instead of a corner;
* a hit is reached on the beat and settles during the next 60 to 80 ms. A real stop needs a written ``hold``;
* when the arm opens, elbow and hand come later than the shoulder; when it folds, the elbow goes first;
* the two arms do not start in the same frame, except where the hands have to meet.

The numbers are the middle of what was measured on captured dancers. No pose or path of theirs is stored.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
from scipy.special import betainc, betaincinv

from ..kinematics import Y, Z, swing, unit

# One word says how a pose is reached.
#   time     seconds of a hit over one arm length;  over   how far two strokes overlap at a pose that is passed
#   rise     where in its time a stroke is fastest;  part   how far the joints of the arm come apart
#   apart    seconds between the two arms;           bow    width of the loop as a share of the path
MANNER = {
    "hit": dict(hit=True, time=0.300, rise=0.44, part=0.65, apart=0.032, bow=0.12),
    "strong": dict(hit=True, time=0.235, rise=0.43, part=0.50, apart=0.020, bow=0.08),
    "stop": dict(hit=True, time=0.380, rise=0.42, part=0.90, apart=0.040, bow=0.13),
    "beat": dict(hit=False, over=0.20, rise=0.45, part=1.25, apart=0.036, bow=0.26),
    "pass": dict(hit=False, over=0.34, rise=0.50, part=1.90, apart=0.056, bow=0.27),
    "soft": dict(hit=False, over=0.42, rise=0.50, part=2.20, apart=0.070, bow=0.29),
    "load": dict(hit=False, over=0.32, rise=0.55, part=1.20, apart=0.040, bow=0.24),
    "let": dict(hit=False, over=0.32, rise=0.42, part=1.50, apart=0.060, bow=0.24),
    "hold": dict(hit=False, over=0.0, rise=0.50, part=0.0, apart=0.0, bow=0.0),
}
REACHED = 0.93  # share of the path that is covered on the beat of a hit
WIDEST = 0.36  # radians: the most an arm swings to the side of a stroke
SHARP = 4.0


def bell(u, rise, sharp=SHARP):
    """Share of the path covered at the share ``u`` of the time: from rest to rest, fastest at ``rise``.

    A regularized incomplete beta function; ``rise`` = 0.5 is the minimum-jerk stroke.
    """
    p = rise * sharp
    return betainc(p + 1, sharp - p + 1, np.clip(u, 0, 1))


def bell_time(share, rise, sharp=SHARP):
    p = rise * sharp
    return betaincinv(p + 1, sharp - p + 1, share)


def jitter(seed, n, width):
    """A small, fixed unevenness: people never repeat a delay exactly."""
    return np.clip(np.random.default_rng(seed).normal(0, width, n), -1.7 * width, 1.7 * width)


def behind(chest, t, delay, soft=0.018):
    """The turn (rotation vectors, chest frame) from the chest now back to the chest ``delay`` seconds ago."""
    now = Rotation.from_matrix(chest)
    past = Slerp(t, now)(np.clip(t - delay, t[0], t[-1]))
    back = (now.inv() * past).as_rotvec()  # ty: ignore[missing-union-attribute] - a product of rotations is a rotation
    return gaussian_filter1d(back, soft / (t[1] - t[0]), axis=0, mode="nearest")


def _ramp(x):
    return np.where(x < 1, x * x * (3 - 2 * x), 1.0)


class Strokes:
    """One stroke per key from the second on. Their effects add up in the order of the keys."""

    def __init__(self, t, begin, end, rise, creep, early, loop):
        self.t = np.asarray(t, float)
        self.begin, self.end, self.rise = begin, end, rise
        self.creep, self.early, self.loop = creep, early, loop

    def shares(self, start=0.0, stop=None, back=None):
        """Progress of every stroke (strokes, frames).

        ``start`` and ``stop`` move its two ends (seconds), ``back`` looks a little into the past.
        """
        stop = start if stop is None else stop
        t = self.t if back is None else self.t - back
        a, b, c = self.begin + start, self.end + stop, self.early + start
        out = np.empty((len(a), len(t)))
        for n in range(len(a)):
            out[n] = bell((t - a[n]) / (b[n] - a[n]), self.rise[n])
            if self.creep[n] > 0:
                out[n] = (1 - self.creep[n]) * out[n] + self.creep[n] * bell((t - c[n]) / (b[n] - c[n]), 0.5)
        return out

    def sides(self, start=0.0, stop=None, back=None):
        """How far each stroke is out to its side (0 at both keys).

        It runs evenly from key to key, so at a key that is only passed the hand is still moving sideways: it
        turns round in a loop. At a key where it stops the way out fades.
        """
        stop = start if stop is None else stop
        t = self.t if back is None else self.t - back
        a, b, pass0, pass1 = self.loop
        a, b = a + start, np.maximum(b + stop, a + start + 0.05)
        out = np.empty((len(a), len(t)))
        for n in range(len(a)):
            u = np.clip((t - a[n]) / (b[n] - a[n]), 0, 1)
            out[n] = np.sin(np.pi * u) * (1 if pass0[n] else _ramp(u / 0.5)) * (1 if pass1[n] else _ramp((1 - u) / 0.5))
        return out


def lay_out(t, times, manners, size, options=None, same=None):
    """One stroke for every key. ``size``: how long each is (1 = one arm length); ``same``: keys that keep the pose."""
    n = len(times)
    options = options or [{}] * n
    same = [False] * n if same is None else same
    M = [{**MANNER[m], **o} for m, o in zip(manners, options, strict=True)]
    gap = np.diff(times)
    begin, end, rise, creep, early = (np.zeros(max(n - 1, 0)) for _ in range(5))

    def over(k):
        """Half of the overlap around a key that is only passed, in seconds."""
        kept = same[k] or (k + 1 < n and same[k + 1])
        if k == 0 or k == n - 1 or kept or M[k]["hit"]:
            return 0.0
        return M[k]["over"] * min(gap[k - 1], gap[k])

    for k in range(1, n):
        i, m = k - 1, M[k]
        rise[i] = m["rise"]
        leave = times[k - 1] - over(k - 1) if over(k - 1) else times[k - 1] + (-0.02 if same[k - 1] or k == 1 else 0.015)
        leave += m.get("wait", 0.0)
        early[i] = leave
        if same[k]:
            begin[i], end[i] = times[k - 1], times[k]
        elif m["hit"] or not over(k):
            # On the beat most of the way is done; the rest is the settle.
            u = bell_time(m.get("reached", REACHED), m["rise"])
            span = m["time"] * float(np.clip(size[k], 0.25, 1.8)) ** 0.35 if m["hit"] else (times[k] - leave) / u
            span = min(span, (times[k] - leave) / u)
            end[i] = times[k] + (1 - u) * span
            begin[i] = end[i] - span
            idle = begin[i] - leave
            if idle > 0.04:  # a body that waits for its accent does not freeze: it creeps ahead a little
                creep[i] = m.get("creep", min(0.24, 0.42 * idle / (idle + span)))
        else:
            begin[i], end[i] = leave, times[k] + over(k)
    end = np.maximum(end, begin + 0.05)
    passed = np.array([over(k) > 0 for k in range(n)])
    loop = (np.where(passed[:-1], times[:-1], begin), np.where(passed[1:], times[1:], end), passed[:-1], passed[1:])
    return Strokes(t, begin, end, rise, creep, np.minimum(early, begin), loop)


def scalar(S, values):
    """Numbers carried by the strokes: angles, shares, curls."""
    v = np.asarray(values, float)
    out = np.broadcast_to(v[0], (S.shape[1], *v.shape[1:])).copy()
    for s, d in zip(S, np.diff(v, axis=0), strict=True):
        if np.any(d):
            out += s.reshape((-1,) + (1,) * d.ndim) * d
    return out


def direction(S, values):
    """Directions carried by the strokes, each on the shortest way."""
    v = unit(np.asarray(values, float))
    out = np.broadcast_to(v[0], (S.shape[1], 3)).copy()
    for n, s in enumerate(S):
        on = s > 0
        d = Rotation.from_matrix(swing(v[n : n + 1], v[n + 1 : n + 2])[0]).as_rotvec()
        if on.any() and np.any(d):
            out[on] = Rotation.from_rotvec(s[on, None] * d).apply(out[on])
    return unit(out)


def rotation(S, values):
    v = np.asarray(values, float)
    out = np.broadcast_to(v[0], (S.shape[1], 3, 3)).copy()
    for n, s in enumerate(S):
        on = s > 0
        d = Rotation.from_matrix(v[n + 1] @ v[n].T).as_rotvec()
        if on.any() and np.any(d):
            out[on] = Rotation.from_rotvec(s[on, None] * d).as_matrix() @ out[on]
    return out


def loops(sides, tips, bow, sign, soft):
    """The whole arm swings a little to the side of each stroke's path.

    The way back runs on the other side of the way there, so a hand that turns round draws a loop instead of
    stopping for an instant. ``bow`` is the width as a share of the path, ``soft`` the evening out in frames.
    """
    out = np.zeros((sides.shape[1], 3))
    for n, s in enumerate(sides):
        d, r = tips[n + 1] - tips[n], (tips[n + 1] + tips[n]) / 2
        path, reach = float(np.linalg.norm(d)), float(np.linalg.norm(r))
        if path < 1e-3 or not bow[n]:
            continue
        side = np.cross(d, r)
        if np.linalg.norm(side) < 0.2 * path * reach:  # straight out from the shoulder, or straight in
            level = np.cross(d, Z)
            side = np.cross(np.cross(r, level), r) if np.linalg.norm(level) > 0.2 * path else np.cross(d, Y)
        side = sign * side / np.linalg.norm(side)
        axis = np.cross(r, side)
        out += s[:, None] * min(bow[n] * path / reach, WIDEST) * axis / np.linalg.norm(axis)
    return Rotation.from_rotvec(gaussian_filter1d(out, soft, axis=0, mode="nearest"))
