"""Collision witnesses from the actual skinned surfaces. No render, no view-space input.

An oriented two-sided bracket test discards open boundaries. The triangle hash
stores full triangles (not depth samples). Birth positions remain in the GLB.
Candidate impulses operate on rig joints, never on an audit mask.
"""

import numpy as np


def submesh(z, names):
    group = np.isin(z["part_names"], names)[z["part"]]
    ids = np.flatnonzero(group)
    lut = np.full(len(group), -1, dtype=np.int32)
    lut[ids] = np.arange(len(ids))
    f = z["faces"]
    f = lut[f[group[f[:, 0]]]]
    if not len(f) or f.min() < 0 or not len(ids):
        raise ValueError("expected a nonempty set of complete faces")
    return (
        np.ascontiguousarray(z["vertices"][ids], np.float64),
        np.ascontiguousarray(z["joints"][ids], np.int32),
        np.ascontiguousarray(z["weights"][ids] / 4095.0, np.float64),
        np.ascontiguousarray(f, np.int32),
    )
