"""The part of a Laplace job that decides a picture, and its portable OCS1 payload."""

import hashlib
import io
import json
import math

import numpy as np
from PIL import Image

from ..contract import canonical
from .field import Cards, Field, Petals, Sparks


def _feed(h, value):
    """Keep array dtype, dimensions and bytes. No paths, object identities or worker state."""
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        h.update(canonical(["ndarray", arr.dtype.str, arr.shape]).encode() + b"\0")
        if arr.size:
            h.update(memoryview(arr).cast("B"))
    elif isinstance(value, (list, tuple)):
        h.update(f"seq:{len(value)}\0".encode())
        for item in value:
            _feed(h, item)
    elif isinstance(value, dict):
        h.update(f"map:{len(value)}\0".encode())
        for key in sorted(value):
            _feed(h, key)
            _feed(h, value[key])
    elif isinstance(value, (Cards, Field, Petals, Sparks)):
        _feed(h, vars(value))
    else:
        scalar = value.item() if isinstance(value, np.generic) else value
        h.update(canonical(scalar).encode() + b"\0")


def _common(job, show, seal):
    # A camera or pose anywhere in the film can move the entire flower bed. Bind the
    # actual placement after Clearing, not just its seed or the local shot inputs.
    p, cloth = show.place, show.figure.cloth
    h = hashlib.sha256()
    _feed(
        h,
        dict(
            code=seal["code"],
            environment=seal["environment"],
            static={name: seal["inputs"][name] for name in job.static_keys},
            values=job.values,
            size=show.size,
            fps=show.fps,
            predict=show.predict,
            cloth_ids=None if cloth is None else cloth.ids,
            moves=None if show.weights is None else show.weights[0],
            round=show.round,
            now=show.now,
            sky=p.sky.args,
            water=p.water,
            gusts=p.gusts,
            flowers=p.flowers,
            petals=p.petals,
            sparks=p.sparks,
        ),
    )
    return h


def _span(show, track, a, b):
    """All measurements from a to b, with the neighbours sampled by the open shutter."""
    f, first = show.figure, track.first
    pose = slice(max(0, a - 2), min(len(f.bones), b + 3))
    camera = slice(max(0, a - first - 1), b - first + 2)
    touches = show.place.touches
    # The water uses 3.3 s of history at each shutter sample. Allow for very low fps too.
    start = a / show.fps - max(3.5, 3.3 + 0.5 / show.fps)
    near = (touches[:, 0] > start) & (touches[:, 0] <= (b + 1) / show.fps)
    # field.drops draws random numbers even for expired splashes, in time order.
    previous = np.count_nonzero((touches[:, 0] <= start) & (touches[:, 3] > 0.05))
    return dict(
        shot=[first, len(track.eye)],
        span=[a, b],
        bones=f.bones[pose],
        cloth=None if f.cloth is None else f.cloth.offsets[pose],
        acting=None if show.weights is None else show.weights[1][a : b + 1],
        eye=track.eye[camera],
        right=track.right[camera],
        ahead=track.ahead[camera],
        rest=track.rest[camera],
        yaw=track.yaw[a - first : b - first + 1],
        touches=touches[near],
        previous_splashes=previous,
    )


def frame_keys(job, show, seal, wanted):
    """Match Between.frames: the last endpoint belongs to the last interval only."""
    common = _common(job, show, seal)
    every = max(1, int(show.predict["every"]))
    wanted = set(wanted)
    out = {}
    for track in show.runs:
        first = track.first
        last = first + len(track.eye) - 1
        for a in range(first, max(first + 1, last), every):
            b = min(a + every, last)
            selected = [T for T in range(a + 1, b + 1 + (b == last)) if T in wanted]
            if selected:
                h = common.copy()
                _feed(h, _span(show, track, a, b))
                for T in selected:
                    out[T] = hashlib.sha256(h.digest() + str(T).encode()).hexdigest()
    return out


def pack(png, light):
    meta = canonical(light).encode()
    return len(meta).to_bytes(4, "big") + meta + png


def unpack(blob, size):
    """OCS1 verifies the envelope. An incompatible payload is a cache miss as well."""
    if not blob:
        return None
    stop = 4 + int.from_bytes(blob[:4], "big")
    if not 4 < stop < len(blob):
        return None
    try:
        light = json.loads(blob[4:stop].decode())
        if not isinstance(light, dict) or "asked" not in light or "T" in light:
            return None
        if not all(type(v) in (float, int) and math.isfinite(v) for v in light.values()):
            return None
        if not 0 <= light["asked"] <= 1 or canonical(light).encode() != blob[4:stop]:
            return None
        png = blob[stop:]
        with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
            if image.size != tuple(size) or image.mode != "RGB":
                return None
            image.verify()
    except (OSError, ValueError, SyntaxError, OverflowError, Image.DecompressionBombError):
        return None
    return png, light
