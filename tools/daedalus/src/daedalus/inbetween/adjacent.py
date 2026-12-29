"""Bound what the two neighbouring drawings can actually cover.

The graph has one vertex per possible camera time in a bounded block. An
edge requires both visibility support and the full projected trajectory.
No drawing elsewhere in the shot may stand in for either endpoint.
"""

import math
from functools import lru_cache

import numpy as np


def shortest(anchors, view, face, bones, limits):
    """Return the interior indices of a minimum-cardinality path in one block."""
    n = len(anchors)
    if n <= 2:
        return []
    xy = anchors[:, :, :2]
    joints = xy[:, : len(face)]
    cosine = 1 + 2 * math.cos(math.radians(limits.view_deg))
    tolerance = np.where(face[bones], min(4.0, limits.bend_px), limits.bend_px)

    @lru_cache(maxsize=121)
    def support(i):
        diff = joints - joints[i]
        distance = np.einsum("tni,tni->tn", diff, diff)
        dot = np.einsum("tnij,nij->tn", view, view[i])
        return (distance <= limits.reach_px**2) & (dot >= cosine - 1e-5)

    def error(i, j):
        if j == i + 1:
            return 0.0
        inside = slice(i + 1, j)
        visible = support(i)[inside] | support(j)[inside]
        if not visible[:, face].all() or (100 * visible.sum(1) < 97 * len(face)).any():
            return math.inf
        t = np.arange(1, j - i)[:, None, None] / (j - i)
        offset = xy[inside] - (xy[i] + t * (xy[j] - xy[i]))
        return float((np.einsum("tni,tni->tn", offset, offset) / tolerance**2).max())

    if error(0, n - 1) <= 1:
        return []
    # Ties prefer less total squared deviation and then the earlier
    # predecessor. Even a one-frame jump always has a legal edge.
    costs = [(0, 0.0, 0)]
    for j in range(1, n):
        best = (n, math.inf, 0)
        for i, (count, penalty, _) in enumerate(costs):
            if count + 1 > best[0]:
                continue
            score = error(i, j)
            if score <= 1:
                best = min(best, (count + 1, penalty + score, i))
        costs.append(best)
    path = []
    current = costs[-1][2]
    while current:
        path.append(current)
        current = costs[current][2]
    return path[::-1]


def fill(keys, anchors, view, face, bones, limits):
    """Existing keys, including cut boundaries, partition independent blocks."""
    fixed = sorted(keys)
    for start, stop in zip(fixed[:-1], fixed[1:], strict=True):
        for first in range(start, stop, limits.max_gap):
            last = min(stop, first + limits.max_gap)
            block = slice(first, last + 1)
            keys.add(last)
            keys.update(first + i for i in shortest(anchors[block], view[block], face, bones, limits))
