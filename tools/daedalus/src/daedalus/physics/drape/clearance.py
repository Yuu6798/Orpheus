"""Alternate angular branch when an upper arm traps the hanging locks against the chest."""

import numpy as np


def unlock(p, d):
    from .partition import unit

    errors, _ = p.project(d)
    chest = p.body[:, p.names.index(p.rig.chest), :3, :3]
    timeline = np.arange(len(d))
    record = {}
    orig = d.copy()
    for side, curtain, sg in [("L", p.rig.left, 1.0), ("R", p.rig.right, -1.0)]:
        targets = [j for j, n in enumerate(p.chains) if n in curtain.strands]

        # A guide that enters by more than one third of the first
        # link can be trapped on the opposite side even if its centreline
        # later clears the bars. Switch branch before the cloth crosses.
        forecast = np.asarray(p.records["forecast_unconstrained_mm"])[:, targets] * 0.001
        limit = np.min(p.e.long[p.lim[targets]]) / 3.0
        trigger = np.flatnonzero((errors[:, targets].max(1) > p.trigger) | (forecast.max(1) > limit))
        if not len(trigger):
            continue
        # A common, rounded fan over the two curtains of this lock. Preserve
        # the residual velocities at the distal links. Roll in and out over
        # at most a third of the one-second lookahead.
        distance = np.min(abs(timeline[:, None] - trigger[None, :]), axis=1)
        w = np.clip(1.0 - np.maximum(0, distance - 1) / max(3, p.lead / 4.0), 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        active = np.flatnonzero(w > 0.0)
        cases = []
        for j in targets:
            a, b = p.lim[j : j + 2]
            branch = curtain.strands.index(p.chains[j])
            aim = unit(
                np.array(
                    [
                        [sg * (0.17 + 0.115 * branch), -0.78, -0.63],
                        [sg * (0.10 + 0.10 * branch), -0.91, -0.39],
                        [sg * 0.06, -0.67, -0.76],
                    ]
                )
            )
            for t in active:
                desired = aim @ chest[t].T
                u = w[t]
                q = orig[t, a : a + 3]
                r = unit(unit(q) * (1.0 - u) + desired * u) * p.e.long[a : a + 3, None]
                d[t, a : a + 3] = r
                gap, _ = p.ops.project_chain(d[t], p.root[t], p.e.long, a, b, t, p.field, 65, 0.0006)
                if gap > 0.0002:
                    # Select the closest feasible direction; no RGB is present.
                    best = (gap, d[t, a:b].copy())
                    for v in [
                        [0.0, -0.86, -0.44],
                        [0.2 * sg, -0.92, -0.2],
                        [0.4 * sg, -1.0, 0.0],
                        [-0.23 * sg, -0.8, -0.52],
                    ]:
                        d[t, a:b] = orig[t, a:b]
                        d[t, a : a + 3] = (unit(np.asarray(v)) @ chest[t].T) * p.e.long[a : a + 3, None]
                        err, _ = p.ops.project_chain(d[t], p.root[t], p.e.long, a, b, t, p.field, 65, 0.0006)
                        score = err + np.linalg.norm(d[t, a : a + 3] - r) * 1e-4
                        if score < best[0]:
                            best = (score, d[t, a:b].copy())
                    d[t, a:b] = best[1]
                cases.append([j, int(t), u, float(gap) * 1000])
        record[side] = dict(trigger=trigger, active=active, steps=cases)
    p.records["lock_clearance"] = record
    return d
