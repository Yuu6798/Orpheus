"""How the feet press so that a declared stop is a real stop.

A body on two feet is an upright pendulum: it only stands still while the pressure is under it, and to
leave a stop quickly the feet must first press on the side away from where the body wants to go. If the
share of the weight is just written down key by key, the body starts to drift long before the next step,
right through the stop. Here the share is chosen for the stretch around every stop:

* the centre of mass does not move during the stop;
* the feet never push more than they can (each keeps between 0 and 1 of the weight);
* the share changes no faster than legs can push, and stays near the written one where that is free.

What comes out is what a dancer does without thinking: a brake into the stop, stillness, a short push, and off.
"""

import numpy as np
from scipy.optimize import lsq_linear

HEIGHT = 0.90  # metres, centre of mass above the floor
QUIET = 0.006  # metres per second that still count as standing still
QUICK = 11.0  # per second, how fast the weight may change feet
NEAR = 0.45  # how far the share may lie from the written one
EDGE = 0.02  # a loaded foot keeps at least this share

_solved = {}


def share(beat, seconds, right, press, stance, stops, reach=2.6):
    """The share of the right foot for every frame.

    ``press``: where each sole presses, ``stance``: which feet are on the floor, ``stops``: pairs of beats,
    ``reach``: how many beats before and after a stop may help to brake and to leave.
    """
    stops = [(float(a), float(b)) for a, b in stops]
    if not stops:
        return right
    arrays = beat, seconds, right, press[0], press[1], stance
    key = (*(np.asarray(v).tobytes() for v in arrays), tuple(stops), reach)
    if key not in _solved:
        if len(_solved) > 16:
            _solved.clear()
        _solved[key] = _solve(beat, seconds, right, press, stance, stops, reach)
    return _solved[key]


def _around(beat, both, stops, reach):
    """Frames of the stops, and the stretch with both feet on the floor around each of them."""
    n = len(beat)
    free, quiet = np.zeros(n, bool), np.zeros(n, bool)
    for a, b in stops:
        inside = np.flatnonzero((beat >= a) & (beat <= b))
        if not len(inside):
            raise ValueError(f"the stop from {a:g} to {b:g} holds no frame of the dance")
        lo, hi = inside[0], inside[-1]
        while lo > 0 and both[lo - 1] and beat[lo - 1] > a - reach:
            lo -= 1
        while hi + 1 < n and both[hi + 1] and beat[hi + 1] < b + reach:
            hi += 1
        free[lo : hi + 1] = True
        quiet[inside] = True
    return free & both, quiet


def _solve(beat, seconds, right, press, stance, stops, reach):
    n = len(beat)
    rate = 1 / (seconds[1] - seconds[0])
    free, quiet = _around(beat, stance.all(1), stops, reach)
    if not free.any():  # a ``load`` that is ``firm`` all through the stops leaves nothing to choose
        return right.copy()
    # Pendulum: pressure = position - height / g * acceleration, solved for the position.
    k = HEIGHT / 9.81 * rate**2
    A = np.diag(np.full(n, 1 + 2 * k)) - np.diag(np.full(n - 1, k), 1) - np.diag(np.full(n - 1, k), -1)
    A[0, 0] -= k
    A[-1, -1] -= k
    F = np.flatnonzero(free)
    d = press[0] - press[1]
    fixed = press[1] + (right * ~free)[:, None] * d
    inverse = np.linalg.solve(A, np.eye(n)[:, F])  # how the body answers to a push in one frame
    home = np.linalg.solve(A, fixed)
    q = np.flatnonzero(quiet[1:] & quiet[:-1])
    rows, goal = [], []
    for axis in range(2):
        c = inverse * d[F, axis]
        rows.append((c[q + 1] - c[q]) * rate / QUIET)
        goal.append(-(home[q + 1, axis] - home[q, axis]) * rate / QUIET)
    # The share changes smoothly, also where it meets the steps before and after.
    S = np.zeros((n - 1, len(F)))
    at = {f: j for j, f in enumerate(F)}
    base = np.diff(right * ~free)
    use = []
    for i in range(n - 1):
        if free[i] or free[i + 1]:
            use.append(i)
            if free[i]:
                S[i, at[i]] -= 1
            if free[i + 1]:
                S[i, at[i + 1]] += 1
    rows.append(S[use] * rate / QUICK)
    goal.append(-base[use] * rate / QUICK)
    rows.append(np.eye(len(F)) / NEAR)
    goal.append(right[F] / NEAR)
    found = lsq_linear(np.vstack(rows), np.concatenate(goal), bounds=(EDGE, 1 - EDGE), method="trf", tol=1e-8, max_iter=200)
    out = right.copy()
    out[F] = found.x
    return out
