"""A local change of a surface: soft bumps whose heights are solved, so that it passes through measured places.

A profile and an outline fix a face along two lines only. What lies between them (the corners of the mouth, the
cheekbones, the wings of the nose) shows in the drawings as single places whose depth can be measured. Bumps of a
guessed height miss them, because neighbouring bumps add up; here the heights come out of a system of equations.
"""

import numpy as np


class Relief:
    """How far a surface moves at any place of a plane in front of it.

    at: (n, 2) places on that plane, for instance (across, row). move: how far the surface has to move at each.
    size: how far a bump reaches, as one number, (across, down), or such a pair for every place: a third of it is left
    at this distance and nothing to speak of at twice that. hold: places that must stay where they are.
    mirror: every bump also stands on the other side of across = 0.
    """

    def __init__(self, at, move, size, *, hold=(), mirror=False):
        at, hold = (np.asarray(p, float).reshape(-1, 2) for p in (at, hold))
        self.at = np.concatenate([at, hold])
        self.size = np.ones((len(self.at), 2))
        size = np.broadcast_to(np.asarray(size, float), (len(at), 2))
        if not len(at) or not np.isfinite(self.at).all() or not (size > 0).all():
            raise ValueError("a relief needs places and bumps of a size above 0")
        self.size[: len(at)] = size
        self.size[len(at) :] = size.mean(0)
        self.mirror = bool(mirror)
        want = np.r_[np.broadcast_to(np.asarray(move, float), len(at)), np.zeros(len(hold))]
        a = self._bumps(self.at)
        if np.linalg.cond(a) > 1e4:
            raise ValueError("the places lie too close together for bumps of this size")
        self.high = np.linalg.solve(a, want)

    def _bumps(self, p):
        """(places, bumps): what a bump of height 1 gives at each place."""
        d = (p[:, None] - self.at) / self.size
        g = np.exp(-np.sum(d**2, axis=-1))
        if self.mirror:
            d = (p[:, None] * [-1, 1] - self.at) / self.size
            g = g + np.exp(-np.sum(d**2, axis=-1))
        return g

    def __call__(self, across, down):
        x, y = np.broadcast_arrays(np.asarray(across, float), np.asarray(down, float))
        return (self._bumps(np.column_stack([x.ravel(), y.ravel()])) @ self.high).reshape(x.shape)
