"""Temporal regularization on constrained sleeve states. No image observations."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from ...rig import quaternion as Q
from .garment import place, update
from .partition import unit


def ring_local(p, d, idx):
    return Q.rotate(Q.back(p.aim[:, idx]), d[:, idx])


def local_error(a, b, ref):
    # Distance to the temporal midpoint at the actual cuff, plus a weaker
    # angular prior on internal folds.
    dt = (a - b).reshape(-1, 4, 3)
    vel = np.cumsum(dt, axis=1) * 1.0e3
    return np.sum(vel * vel) + np.sum((a - ref) ** 2) * 6.0e4


def release(p, d, garment, body, allids, rows, iterations=3):
    """Approach and release an active fold without switching in one frame.
    The red/black order prevents undamped alternation. All accepted changes
    are checked again against both the bars and the skin witnesses.
    """
    rows = {int(r["f0"]): r for r in rows}
    # Use a temporal neighbourhood of 1/5 second around a deep contact.
    live = maximum_filter1d(np.array([rows[t]["raw_start_mm"] > 2.5 for t in range(p.n)]), size=13)
    links = [p.links[tag] for tag in ("B", "C")]
    ids = np.concatenate(links)
    start = ring_local(p, d, ids)
    now = start.copy()
    e = p.e
    states = []
    for it in range(iterations):
        for parity in (1, 0):
            for t in range(1 + parity, p.n - 1, 2):
                if not live[t]:
                    continue
                mid = (now[t - 1] + now[t + 1]) * 0.5
                midroll = (p.roll[t - 1] + p.roll[t + 1]) * 0.5
                # Trigger only on appreciable relative jerk of a cuff in a
                # frame transported by the arm. Never tilt the animated arm.
                jump = np.linalg.norm((now[t] - mid).reshape(16, 4, 3).cumsum(1), axis=-1)
                if jump.max() < 0.008:
                    continue
                table = p.ops.hash_triangles(p.ops.lbs(body, p.body[t]), body[-1], 200.0)
                saved = d[t].copy()
                orig = p.roll[t].copy()
                m = p.body[t].copy()
                d0 = now[t].copy()
                baseerr = local_error(d0, mid, start[t])
                score0 = baseerr
                delta = np.zeros_like(orig)
                for strength in (0.90, 0.56, 0.29):
                    p.roll[t] = orig.copy()
                    x = saved.copy()
                    armstrength = (
                        np.repeat(np.clip((jump.reshape(2, -1).max(1) - 0.004) / 0.009, 0, 1), 32) * strength
                    )
                    x[ids] = (
                        unit(Q.rotate(p.aim[t, ids], d0 + armstrength[:, None] * (mid - d0))) * e.long[ids, None]
                    )
                    p.roll[t, ids] += armstrength * (midroll[ids] - orig[ids])
                    bar = 0.0
                    for k in np.unique(p.index[ids]):
                        a, b = p.lim[k : k + 2]
                        pen, _ = p.ops.project_chain(x, p.root[t], e.long, a, b, t, p.field, 28, 0.00012)
                        bar = max(bar, pen)
                    place(p, x, t, m)
                    for sweep in range(5):
                        hit, witness = p.ops.witnesses(p.ops.lbs(garment, m), garment[-1], allids, table)
                        peak = witness[:, 6].max(initial=0.0) * 1.0e3
                        if bar <= 0.00018 and peak < 1.95:
                            q = Q.rotate(Q.back(p.aim[t, ids]), x[ids])
                            score = (
                                local_error(q, mid, start[t])
                                + np.square(np.maximum(0.0, witness[:, 6] * 1000 - 0.4)).sum() * 24.0
                            )
                            if score < baseerr:
                                baseerr = score
                                d[t] = x
                                now[t] = q
                                delta = p.roll[t] - orig
                                rows[t]["raw_end_mm"] = peak
                                rows[t]["n1"] = int((witness[:, 6] > 0.0005).sum())
                        if peak < 0.50 or sweep == 4 or peak > 8.0:
                            break
                        bar = update(p, x, t, m, garment, hit, witness, 0.84)
                    if baseerr < score0 * 0.55:
                        break
                p.roll[t] = orig + delta
                if baseerr < score0:
                    states.append((t, it, score0, baseerr))
    p.records["temporal_sleeve"] = dict(
        iterations=iterations,
        half_window_frames=6,
        changed_frames=sorted(set(q[0] for q in states)),
        energy=states,
    )
    return d
