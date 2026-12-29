"""Subpixel iris-ray constraints for a separate, damped bang fan."""

import hashlib

import numpy as np

from .garment import angles
from .partition import unit


def observed(visible, blocked):
    """Keep counts, including explicit samples for each anatomical eye."""
    eyes = ("iris_left", "iris_right")

    def count(mapping, suffix=""):
        v = [int(mapping[key + suffix]) for key in eyes]
        return [sum(v), *v]

    seen = count(visible)
    if min(seen) <= 0:
        raise ValueError("both irises must be visible in the marked frames")
    over = count(blocked)
    bangs = count(blocked, "_fringe")
    return dict(
        coverage=[n * 100.0 / d for n, d in zip(over, seen, strict=True)], visible=seen, obscured=over, front=bangs
    )


def gaze(p, d):
    cam = p.camera
    group = p.links["A"]
    before = p.matrices(d)
    m = np.ones(len(p.names), dtype=bool)
    m[group + (len(p.names) - p.nlink)] = False
    trial_log = []

    # First choose the smallest lateral fan. If the geometry requires it,
    # combine with a small outward lift. The middle lock stays at the midline.
    def propose(direction, f, dx, away, mode):
        # Component in the head frame. Scale the added displacement by the
        # length of the lock and allow it to grow over its two links.
        a = p.e
        r = direction[f, group].copy()
        h = p.body[f, p.names.index(p.rig.head), :3, :3]
        x = a.head0[a.first[group], 0]
        sign = np.where(np.abs(x) > 0.012, np.sign(x), 0.0)
        if mode == "left":
            sign = (x > 0.012).astype(float)
        if mode == "right":
            sign = -(x < -0.012).astype(float)
        if mode == "center":
            sign = (np.abs(x) <= 0.012).astype(float)
        if mode == "slide":
            sign = np.ones_like(x)
        rate = (0.47 + 0.06 * a.level[group])[:, None]
        offs = np.stack((sign * dx, np.full(len(group), -away), np.zeros(len(group))), axis=1)
        r = unit(r + 0.001 * rate * (offs @ h.T)) * a.long[group, None]
        # Halfspace at the forehead is enforced before the depth test too.
        w = p.field[-1][f, group]
        b = r.copy()
        v = b / a.long[group, None]
        old = (v * w[:, :3]).sum(1)
        limit = w[:, 3] / a.long[group]
        q = np.maximum(0.0, limit - old)
        hit = q > 0
        b0 = b.copy()
        b0[hit] = a.long[group[hit], None] * (
            w[hit, :3] * limit[hit, None]
            + unit(v[hit] - old[hit, None] * w[hit, :3]) * np.sqrt(np.maximum(0.0, 1 - limit[hit, None] ** 2))
        )
        return b0

    def signature(x):
        return hashlib.sha256(np.ascontiguousarray(x[:, m]).tobytes()).hexdigest()

    for f in p.beats:
        initial = observed(*cam.at(before[f]))
        log: dict = dict(f0=f, initial=initial, candidates=[], chosen=[0.0, 0.0, "fan"])
        trial_log.append(log)
        if initial["front"][0] == 0:
            continue
        measure = cam.variants(before[f], group + len(p.names) - p.nlink)
        select = "left" if initial["front"][1] > 0 else "right"
        modes = [select, "center", "slide", "fan", "right" if select == "left" else "left"]
        candidates = [
            (s * x, h, mode)
            for h in (0.0, 4.0)
            for x in (2.0, 4.0, 7.0, 10.0, 13.0, 17.0, 21.0)
            for mode in modes
            for s in (-1.0, 1.0)
        ]
        best = (sum(initial["coverage"]), 0.0)
        for dx, lift, mode in candidates:
            temp = propose(d, f, dx, lift, mode)
            guide = p.aim[f, group]
            e = p.e
            head = p.root[f, group].copy()
            child = e.above[group] >= 0

            head[child] = p.root[f, e.above[group[child]]] + temp[np.searchsorted(group, e.above[group[child]])]
            # Surface contact may have twisted a lock around its own axis.
            R = angles(e, guide, temp, p.roll[f, group], links=group)
            test = before[f].copy()
            test[(len(p.names) - p.nlink) + group, :3, :3] = R
            test[(len(p.names) - p.nlink) + group, :3, 3] = head - np.einsum("nij,nj->ni", R, e.head0[group])
            obs = observed(*measure(test))
            metric = (sum(obs["coverage"]), dx * dx + lift * lift)
            log["candidates"].append(dict(fan_mm=dx, lift_mm=lift, mode=mode, **obs))
            if metric < best:
                best = metric
                log["chosen"] = [dx, lift, mode]
            if best[0] == 0.0:
                break
        cx, cy, mode = log["chosen"]
        # Critically damped release. Taper at the window edge and do not
        # affect another beat. No other group is re-simulated or re-weighted.
        for j in range(max(0, f - p.lead), min(p.n, f + p.lead + 1)):
            if j != f and j in p.beats:
                continue
            dt = abs(j - f) / p.fps
            k = 17.0 if j <= f else 11.0
            env = (1 + k * dt) * np.exp(-k * dt) * (0.5 + 0.5 * np.cos(np.pi * (j - f) / p.lead))
            d[j, group] = propose(d, j, cx * env, cy * env, mode)
    after = p.matrices(d)
    for row in trial_log:
        row["final"] = observed(*cam.at(after[row["f0"]]))
    h0 = signature(before)
    h1 = signature(after)
    if h0 != h1:
        raise ArithmeticError("gaze changed unrelated links")
    p.records["iris"] = dict(
        samples_axis=cam.samples if cam is not None else None,
        indices=group + (len(p.names) - p.nlink),
        observations=trial_log,
        other_bones_pre=h0,
        other_bones_post=h1,
        other_bones_equal=h0 == h1,
    )
    p.no_gaze = before
    return d
