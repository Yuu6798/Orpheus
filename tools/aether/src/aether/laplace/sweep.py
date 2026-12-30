"""Additional light measurements for the passage of named bone capsules.

A box only decides where to query the original mesh shader. It never paints a
shadow. Both the receiver and the light can move between the sampled frames.
"""

import numpy as np
from numba import njit

from ..contract import keys, number
from . import light


def bounds(ends, radii):
    """One light-space box per capsule. ends has shape (times, capsules, 2, 3)."""
    return ends.min(axis=(0, 2)) - radii[:, None], ends.max(axis=(0, 2)) + radii[:, None]


@njit(cache=True)
def mark(points, groups, group, axes, low, high, ends, radii, reach, depth, mask):
    """Reject whole sweeps cheaply, then check the projected segment at this instant."""
    for i in range(len(points)):
        if mask[i] or (group != light.GROUPS and groups[i] != group):
            continue
        x, y, z = points[i]
        u = axes[0, 0] * x + axes[0, 1] * y + axes[0, 2] * z
        v = axes[1, 0] * x + axes[1, 1] * y + axes[1, 2] * z
        w = axes[2, 0] * x + axes[2, 1] * y + axes[2, 2] * z
        for c in range(len(low)):
            if (
                low[c, 0] - reach <= u <= high[c, 0] + reach
                and low[c, 1] - reach <= v <= high[c, 1] + reach
                and w >= low[c, 2] - depth
            ):
                a, b = ends[c, 0], ends[c, 1]
                if w < min(a[2], b[2]) - radii[c] - depth:
                    continue
                du, dv = b[0] - a[0], b[1] - a[1]
                x0, y0 = u - a[0], v - a[1]
                size = du * du + dv * dv
                t = min(1.0, max(0.0, (x0 * du + y0 * dv) / size)) if size else 0.0
                if (x0 - du * t) ** 2 + (y0 - dv * t) ** 2 <= (radii[c] + reach) ** 2:
                    mask[i] = 1
                    break


class Sweeps:
    def __init__(self, figure, capsules, step):
        if type(step) is not int or not 1 <= step <= 4:
            raise ValueError("sweep_step must be a whole number from 1 to 4")
        self.step = step
        ids, radii = [], []
        for row in capsules:
            keys(row, ("start", "end", "radius_m"), "predict.capsules")
            pair = row.get("start"), row.get("end")
            if any(not isinstance(k, str) or figure.bone_names.count(k) != 1 for k in pair):
                raise ValueError("each capsule needs unambiguous start and end bone names")
            ids.append([figure.bone_names.index(k) for k in pair])
            radii.append(number(row.get("radius_m"), "capsule radius_m", positive=True))
        self.ids, self.radii = np.array(ids), np.array(radii)

    def _cover(self, sitter, stand, first, last, axes, masks):
        f = sitter.f
        bones = f.bones[first : last + 1, self.ids].astype(float)
        joints = np.einsum("tcqij,cqj->tcqi", bones[..., :3], f.pivots[self.ids]) + bones[..., 3]
        # Use the same axes as the actual light maps at every discrete time.
        # Re-evaluate receiver positions including morphs and cloth at those times.
        projected = np.einsum("tgij,tcqj->gtcqi", axes, joints)
        boxes = [bounds(ends, self.radii) for ends in projected]
        for k in range(first, last + 1):
            if k != first:
                stand(k)
            lamps = sitter.fine
            for g, (lo, hi) in enumerate(boxes):
                if not lamps.used[g]:
                    continue
                L = lamps.lights[g]
                # Offsets and filter support in light._stopped and light.measure.
                texel = 1 / (L[9] * lamps.sides[g])
                bias = 3 * L[12] + L[13]
                reach = bias + max(0.011, lamps.rear) * f.body + 2 * texel
                depth = bias + 0.011 * f.body / 0.22
                j = k - first
                mark(
                    sitter.middle,
                    f.group,
                    g,
                    axes[j, g],
                    lo,
                    hi,
                    projected[g, j],
                    self.radii,
                    reach,
                    depth,
                    masks[j],
                )

    def guards(self, sitter, stand, moment, a, b):
        guards = np.zeros((b - a + 1, len(sitter.f.rest)), np.uint8)
        axes = np.array([[light.axes_of(v) for v in moment(k).ways] for k in range(a, b + 1)])
        stand(a)
        for first in range(a, b, self.step):
            last = min(b, first + self.step)
            span = slice(first - a, last - a + 1)
            self._cover(sitter, stand, first, last, axes[span], guards[span])
        # Measure just before arrival and just after departure too. Otherwise two
        # dark ends can leave a ghost over a completely lit interior.
        guards[1:-1] |= guards[:-2] | guards[2:]
        return guards
