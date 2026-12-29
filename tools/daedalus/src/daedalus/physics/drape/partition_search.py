"""One-second look-ahead trials restricted to flagged Sway chains."""

import numpy as np

# Three responses to angular acceleration, three offsets in the declared
# outward direction. For the second pass evaluate two more damping ratios.
GRID = np.array(
    [
        (rate, damping, bias)
        for damping in (1.0, 1.27, 0.84)
        for rate in (1.0, 1.28, 0.84)
        for bias in (0.0, 0.48, 1.0)
    ]
)


def search(p, free, h, trial):
    """Choose only for chains whose nominal forecast breaches the threshold.
    Every decision sees one second of *future skeletal motion*. Replay from
    a three-second prefix. No other chain is reintegrated during the trial.
    """

    choices = []
    e = p.e
    plan = np.full(h.shape, -1, dtype=np.int16)
    target = free.copy()
    work = np.empty_like(free)
    original = free.copy()
    stride = p.lead
    affected = np.zeros_like(h, dtype=bool)
    for c, n in enumerate(p.chains):
        a, b = p.lim[c : c + 2]
        for start in range(0, p.n, stride):
            end = min(p.n, start + p.lead)
            bad = np.flatnonzero(h[start:end, c] > p.trigger)
            if not len(bad):
                continue
            pre = max(0, start - p.warm)
            rec = start
            lead = end
            warm = max(0, p.warm - start) * p.ticks
            best = 1.0e300
            bestid = -1
            peak = 1.0e300
            cand = []
            for k, (rate, grip, bias) in enumerate(GRID):
                if k == 9 and peak <= p.trigger * 1.0e3:
                    break
                if k == 0:
                    work[start:end, a:b] = original[start:end, a:b]
                else:
                    p.trial_ticks += trial(p.ticks, a, b, pre, lead, rec, warm, *p.args, rate, grip, bias, work)
                raw = work[start:end, a:b].copy()
                residual, v = p.ops.cost(work, original, a, b, start, end, e.long, p.field, p.root)
                # Penalise parameter changes as well as displacement.
                v += 0.5 * (rate - 1) ** 2 + 0.1 * bias * bias + 0.3 * (grip - 1.0) ** 2
                cand.append((residual, v))
                if v < best:
                    target[start:end, a:b] = raw
                    best = v
                    bestid = k
                    peak = residual
            plan[start:end, c] = bestid
            affected[start:end, c] = True
            choices.append(
                dict(
                    chain=n,
                    first0=start,
                    stop_exclusive=end,
                    restart0=pre,
                    forecast_mm=1000 * h[start:end, c].max(),
                    exceed_frames=bad + start,
                    n=len(cand),
                    best=bestid,
                    max_after_five_mm=peak,
                    cost=best,
                    ranking=cand,
                )
            )
    # Blend the trial controls, not the actor's motion. Keep zero changes in
    # inactive windows. Space is normalized again before the hard projection.
    delta = target - original
    for k in range(stride, p.n, stride):
        for c in range(len(p.chains)):
            a, b = p.lim[c : c + 2]
            if plan[k, c] == plan[k - 1, c]:
                continue
            u = plan[k - 1, c] >= 0
            v = plan[k, c] >= 0
            if u and v:
                # Ramp across the boundary in the co-rotating frame.
                left = delta[k - 1, a:b].copy()
                right = delta[k, a:b].copy()
                for z in range(-3, 3):
                    if not 0 <= k + z < p.n:
                        continue
                    f = (z + 3.5) / 6.0
                    if z < 0:
                        delta[k + z, a:b] += f * (right - left)
                    else:
                        delta[k + z, a:b] += (1.0 - f) * (left - right)
            else:
                for z in range(4):
                    i = k + z if v else k - 1 - z
                    if 0 <= i < p.n:
                        delta[i, a:b] *= (z + 0.5) / 4.0
    p.records["sweep"] = dict(
        rate_damping_bias=GRID,
        windows=choices,
        active=len(choices),
        possible=len(p.chains) * int(np.ceil(p.n / stride)),
        nine=sum(s["n"] == 9 for s in choices),
        twenty_seven=sum(s["n"] == 27 for s in choices),
        selected_nonzero=sum(s["best"] != 0 for s in choices),
        reintegrated_links_per_frame=affected[:, p.index].sum(1),
    )
    return free + delta, affected
