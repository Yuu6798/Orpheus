"""Pin the exposure list and its numerical inputs before opening any drawing."""

import hashlib
from pathlib import Path

import numpy as np

from ..contract import canonical
from ..reuse import _arrays
from .exposures import exposures


def reserve(path, keys, sensors, *, width, focal, fps, last_turn=None, overlap=None, targets=None, expected=None):
    """Create a new plan or check a previous one against the same projections.

    An existing file is never overwritten. Pass its recorded SHA-256 as
    expected for a replay on another machine. Only pass shot-local tracks.
    """
    path = Path(path)
    base = list(keys)
    selected, rules = exposures(
        base, sensors, width=width, focal=focal, fps=fps, last_turn=last_turn, overlap=overlap, targets=targets
    )

    def fingerprint(track):
        return _arrays({"xyz": np.ascontiguousarray(track, dtype=np.float64)})

    inputs = dict(
        sensors={k: fingerprint(v) for k, v in sensors.items()},
        overlap={k: fingerprint(v) for k, v in (overlap or {}).items()},
        targets={k: [fingerprint(track), float(rx), float(ry)] for k, (track, rx, ry) in (targets or {}).items()},
        width=width,
        fps=float(fps),
        focal=float(focal),
        last_turn=last_turn,
    )
    body = dict(
        schema_version="aether-exposures/0.1", accepted=False, base=base, keys=selected, inputs=inputs, rules=rules
    )
    content = (canonical(body) + "\n").encode()
    stamp = hashlib.sha256(content).hexdigest()
    if expected is not None and expected != stamp:
        raise ValueError("motion or exposure decisions changed")
    if path.exists() or expected is not None:
        if path.read_bytes() != content:
            raise ValueError("exposure record does not match this motion")
    else:
        with path.open("xb") as stream:
            stream.write(content)
    return tuple(selected), stamp
