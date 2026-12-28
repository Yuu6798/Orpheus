"""Correct the cloth between chains. Phase and carrier gain operate in the rest frame of each chain.

Reuse each dynamics tape for all of its controls. Only the angular response
of the offending sheet changes. Forward kinematics then rebuilds its links.
"""

from itertools import product

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from ..rig import quaternion as q

CONTROLS = tuple(product((0.0, -0.4, 0.4), (0.15, 0.4, 0.65), (4, 3, 5)))
TOL_MM = 1e-8


def fades(mask, span):
    """A plateau with a raised cosine on either side. Intersect with the cut."""
    index = np.arange(len(mask))
    hits = index[mask]
    if not len(hits):
        return np.zeros(len(mask))
    right = np.searchsorted(hits, index)
    distance = np.minimum(
        abs(index - hits[np.maximum(0, right - 1)]), abs(index - hits[np.minimum(right, len(hits) - 1)])
    )
    return 0.5 * (1 + np.cos(np.pi * np.minimum(distance / span, 1)))


def quat(rot):
    return Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(*rot.shape[:-2], 4)


class Response:
    """Shift local phase by at most half an exposure. Keep roots and lengths exact."""

    def __init__(self, sk, sway, tape, ids):
        self.source = tape
        self.ids = ids
        self.parents = sk.parent[ids]
        self.rest = sk.rest[ids]
        self.carry = np.array([sk.index(sway.bones[i - len(sk.names)]["at"]) for i in ids])
        self.levels = []
        ranks = np.array([sway.bones[i - len(sk.names)]["level"] for i in ids])
        for level in np.unique(ranks):
            self.levels.append(np.flatnonzero(ranks == level))
        self.base = tape[:, self.carry, :3, :3]
        self.local = quat(self.base.swapaxes(-1, -2) @ tape[:, ids, :3, :3])
        self.neutral = np.broadcast_to([0.0, 0.0, 0.0, 1.0], self.local.shape)

    def poses(self, control, mask):
        phase, gain, span = control
        weights = fades(mask, span)[:, None]
        other = self.local[np.clip(np.arange(len(weights)) + int(np.sign(phase)), 0, len(weights) - 1)]
        shifted = q.slerp(self.local, other, abs(phase) * weights)
        orientation = self.base @ q.matrix(q.slerp(shifted, self.neutral, gain * weights))
        return self.rebuild(orientation, np.flatnonzero(weights[:, 0] > 0))

    def rebuild(self, orientation, rows):
        """Reattach each link to the corrected parent, root first."""
        result = self.source.copy()
        for group in self.levels:
            joints = np.ix_(rows, self.ids[group])
            parent = result[np.ix_(rows, self.parents[group])]
            rest = self.rest[group]
            turns = orientation[np.ix_(rows, group)]
            result[joints[0], joints[1], :3, :3] = turns
            result[joints[0], joints[1], :3, 3] = parent[:, :, :3, 3] + np.einsum(
                "...ij,...j->...i", parent[:, :, :3, :3] - turns, rest
            )
        return result


def penetration(check, poses, group, index):
    return np.asarray([check.depths(poses[i], group) for i in index]).reshape(-1)


def choose(coarse, fine, check, group, mask):
    """27 analytic responses on the 120 Hz tape, top three on the full-rate tape."""
    hits = np.flatnonzero(mask)
    window = np.flatnonzero(fades(mask, 5) > 0)

    def score(response, frames, control):
        poses = response.poses(control, mask)
        residual = penetration(check, poses, group, frames)
        phase, gain, span = control
        return float(residual.max()), float(np.sum(residual)), gain + abs(phase) * 0.05 + abs(span - 4) * 0.002

    best = sorted(CONTROLS, key=lambda c: score(coarse, hits, c))[:3]
    return min(best, key=lambda c: score(fine, window, c)), window


def refine(fine, check, group, mask, control, window):
    """Bounded finite-difference correction of initial response phase and carrier gain."""
    phase, gain, span = control

    def test(p, g):
        return penetration(check, fine.poses((p, g, span), mask), group, window)

    error = test(phase, gain)
    steps = 0
    for _ in range(3):
        if error.max() <= TOL_MM:
            break
        h = 0.025
        dp = h if phase <= 0 else -h
        dg = h if gain < 0.95 else -h
        jac = np.column_stack(((test(phase + dp, gain) - error) / dp, (test(phase, gain + dg) - error) / dg))
        # Tikhonov regularisation also defines the result for a zero sensitivity column.
        system = np.vstack((jac, 0.001 * np.eye(2)))
        target = np.r_[-error * 1.05, 0.0, 0.0]
        step = lsq_linear(system, target, bounds=([-0.5 - phase, -gain], [0.5 - phase, 1 - gain]), method="bvls").x
        steps += 1
        trial = np.clip([phase, gain] + step, [-0.5, 0], [0.5, 1])
        e = test(*trial)
        if e.max() >= error.max():
            break
        phase, gain = map(float, trial)
        error = e
    return (phase, gain, span), steps, float(error.max())


def hold(fine, check, group, mask):
    """The fade toward a safe pose can cross a bar even when both poses clear it.

    Extend only to newly hit frames and retest the complete cosine shoulders.
    Each retry adds at least one frame of the current shot. A collision even
    at full follow on the plateau is left for the adaptive solver and gate.
    """
    active = mask.copy()
    while True:
        window = np.flatnonzero(fades(active, 5) > 0)
        for gain in (0.8, 0.9, 1.0):
            control = (0.0, gain, 5)
            depths = penetration(check, fine.poses(control, active), group, window)
            depth = float(depths.max())
            if depth <= TOL_MM:
                return control, active, depth
        hits = window[depths.reshape(len(window), -1).max(axis=1) > TOL_MM]
        if not len(hits) or active[hits].any():
            return control, active, depth
        active[hits] = True


def correct(sk, sway, check, source, coarse, initial):
    result = source.copy()
    records = []
    for group in check.groups:
        mask = (initial[:, group] > TOL_MM).any(axis=1)
        if not mask.any():
            continue
        ids = check.links(group, sk, sway)
        fine = Response(sk, sway, result, ids)
        choice, window = choose(Response(sk, sway, coarse, ids), fine, check, group, mask)
        tuned, steps, depth = refine(fine, check, group, mask, choice, window)
        original = mask
        if depth > TOL_MM:
            tuned, mask, depth = hold(fine, check, group, mask)
        result = fine.poses(tuned, mask)
        records.append(
            dict(
                bar=check.rows[group[0]][2]["name"],
                coarse_candidates=len(CONTROLS),
                fine_candidates=3,
                frames=np.flatnonzero(original).tolist(),
                expanded_frames=np.flatnonzero(mask & ~original).tolist(),
                phase_frames=tuned[0],
                follow=tuned[1],
                fade_frames=tuned[2],
                lsq_steps=steps,
                after_mm=float(depth),
            )
        )
    return result, records
