"""Sparse orthographic drawings with automatically registered articulation."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..contract import destination, digest, hashes, read, validate_views, write
from ..coords import Coords
from .bridge import drawing, project_pins, sealed, soft_offsets, trajectory
from .gaps import PLAN, adaptive
from .motion import spline
from .projection import PLAN as PROJECTED
from .projection import projected
from .warp import mix, resolve


def key_schedule(plan):
    if plan["schema_version"] != "daedalus-inbetween/0.1":
        raise ValueError("unsupported drawing plan")
    allowed = {
        "schema_version",
        "keys",
        "size",
        "view",
        "origin",
        "scale",
        "px_to_m",
        "floor_row",
        "omega",
        "damping",
        "turn_deg",
    }
    if set(plan) - allowed:
        raise ValueError("unknown drawing option")
    keys = plan["keys"]
    if (
        not isinstance(keys, list)
        or not 2 <= len(keys) <= 128
        or any(type(v) is not int or v < 0 for v in keys)
        or keys != sorted(set(keys))
        or keys[-1] - keys[0] > 900
    ):
        raise ValueError("expected 2..128 strictly increasing keys within 900 frames")
    if abs(plan.get("turn_deg", 0)) > 15:
        raise ValueError("turn exceeds 15 degrees, use 3D")
    validate_views({plan["view"]: plan})
    return keys


def interpolate(keys, draw, mesh, shift):
    """Rolling four-key support. No intermediate transforms or texture projections."""
    cache = {}
    for i, (start, end) in enumerate(zip(keys[:-1], keys[1:], strict=True)):
        support = keys[max(0, i - 1) : i + 3]
        cache = {k: cache[k] if k in cache else draw(k) for k in support}
        left, right = cache[start], cache[end]
        path = spline(support, [cache[k].screen for k in support])
        yield start, left.pixels, left.parts
        for frame in range(start + 1, end):
            screen = path(frame) + soft_offsets(mesh, shift[frame - keys[0]])
            blend = mix(left.warp(screen), right.warp(screen), (frame - start) / (end - start))
            yield frame, resolve(blend), None
    yield keys[-1], cache[keys[-1]].pixels, cache[keys[-1]].parts


def inbetween(take, plan, target, drawings=None):
    """Version 0.1 bends the drawings that the plan names. Version 0.2 decides which ones it needs."""
    take = Path(take)
    request = read(plan)
    if request["schema_version"] == PROJECTED:
        if drawings is not None:
            raise ValueError("projection must not use artwork")
        return projected(take, plan, request, target)
    if request["schema_version"] == PLAN:
        return adaptive(take, request, target, drawings)
    if drawings is not None:
        raise ValueError(f"drawings need {PLAN}")
    keys = key_schedule(request)
    mesh, skeleton, paint = sealed(take)
    coords = Coords(request["px_to_m"], request["floor_row"])
    view, size, origin, scale = request["view"], request["size"], request["origin"], request.get("scale", 1)
    with np.load(take / "poses.npz", allow_pickle=False) as poses:
        matrices = poses["matrices"][keys]
        fps = poses["fps"].tolist()
    if len(fps) != 2 or any(type(n) is not int or n <= 0 for n in fps):
        raise ValueError("invalid take fps")
    points, edges, chains = project_pins(skeleton, matrices, lambda x: coords.project(x, view, origin, scale))
    pins, shift = trajectory(
        keys, points, skeleton, chains, fps[0] / fps[1], request.get("omega", 8), request.get("damping", 0.6)
    )
    rows = dict(zip(keys, matrices, strict=True))

    def draw(frame):
        return drawing(mesh, paint, rows[frame], coords, view, size, origin, scale)

    summary = dict(
        frames=len(pins),
        drawings=len(keys),
        generated=len(pins) - len(keys),
        pins=len(skeleton["names"]),
        edges=len(edges),
        sway=sum(map(len, chains)),
        accepted=False,
    )
    with destination(target) as folder:
        (folder / "frames").mkdir()
        (folder / "masks").mkdir()
        np.savez(
            folder / "pins.npz",
            frames=keys,
            names=skeleton["names"],
            keys=points,
            pins=pins,
            edges=edges,
            shift=shift,
            chain_indices=np.asarray([i for c in chains for i in c], np.int32),
            chain_offsets=np.cumsum([0] + list(map(len, chains))),
        )
        for frame, rgba, parts in interpolate(keys, draw, mesh, shift):
            Image.fromarray(rgba).save(folder / f"frames/{frame:06}.png")
            if parts is not None:
                np.save(folder / f"masks/{frame:06}.npy", parts, allow_pickle=False)
        write(
            folder / "inbetween.json",
            dict(
                summary,
                schema_version="daedalus-inbetween-result/0.1",
                plan=request,
                fps=fps,
                source_sha256=digest(take / "manifest.json"),
                files=hashes(folder),
            ),
        )
    return summary
