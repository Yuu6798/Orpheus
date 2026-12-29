"""Keep short temple locks outside a head-relative cheek plane."""

import numpy as np

from ...rig import quaternion as Q
from .partition import unit


def temple_clear(e, head, d, subset, margin):
    """Increase outward travel where the lock would be swept against the cheek.
    The plane follows head rotation, not torso yaw or the camera.
    """
    v = e.tail0[subset] - e.head0[subset]
    s = np.sign(e.head0[subset, 0])
    normal = np.zeros_like(v)
    normal[:, 0] = s
    n = Q.rotate(head[:, None], normal)
    q = d[:, subset]
    required = v[:, 0] * s + margin
    along = (q * n).sum(2)
    target = np.minimum(e.long[subset], np.maximum(along, required))
    tangent = unit(q - along[:, :, None] * n)
    out = (
        tangent * np.sqrt(np.maximum(0.0, e.long[subset] ** 2 - target * target))[:, :, None]
        + n * target[:, :, None]
    )
    d[:, subset] = np.where((along < target)[:, :, None], out, q)
    return (along < target).sum(1)
