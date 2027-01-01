"""One offline solve for a two-sleeve rig. No drawing and no recipe file access."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ...recast.probes import IrisPair
from ..lookahead import Options
from .cloth import solve as contact
from .ops import Kernels, build
from .partition import Partition
from .partition_gaze import observed
from .profile import Profile


@dataclass(frozen=True)
class Plan:
    """Character binding, optional view for the fringe and zero-based target frames."""

    rig: Profile
    camera: IrisPair | None = None
    beats: tuple[int, ...] = ()


@dataclass(frozen=True)
class Take:
    """Skeletal motion and the sparse post-skin translations in world metres."""

    matrices: np.ndarray
    ids: np.ndarray
    offsets: np.ndarray
    audit: dict[str, Any]


def _record(value):
    # The runtime of individual stages varies across replays. Only numerical
    # decisions and measurements enter the sealed record.
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_record(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _record(v) for k, v in value.items()}
    return value


def _check(sk, sw, model, fps, track, plan):
    if not isinstance(plan, Plan) or not isinstance(plan.rig, Profile):
        raise ValueError("expected a drape plan with a fitted profile")
    if (
        len(fps) != 2
        or any(type(x) is not int or x <= 0 for x in fps)
        or sw.rate != 240
        or (240 * fps[1]) % fps[0]
        or sw.laps != 1
    ):
        raise ValueError("expected a non-looping clip at an integer number of 240 Hz ticks per frame")
    if sw.lookahead is not None and sw.lookahead.shooting:
        raise ValueError("partitioned drape has its own boundary solver")
    if sw.layers:
        raise ValueError("partitioned drape does not apply sway_layers")
    if (
        sw.wind_field is not None
        or np.any(np.asarray(sw.wind) != 0)
        or (sw.lookahead is not None and sw.lookahead.hair_wave is not None)
    ):
        raise ValueError("the partitioned solver requires still air and its own hair response")
    if (
        track.ndim != 4
        or track.shape[1:] != (len(sk.names), 4, 4)
        or track.dtype.kind != "f"
        or len(track) < 2
        or not np.isfinite(track).all()
        or (track[..., 3, :] != (0, 0, 0, 1)).any()
    ):
        raise ValueError("expected two or more finite frames of skinning matrices")
    if not sw.bones or len(set(sk.names)) != len(sk.names):
        raise ValueError("expected a skeleton with distinct names and sway links")
    rotation = track[:, : -len(sw.bones), :3, :3]
    if not np.allclose(rotation.swapaxes(-1, -2) @ rotation, np.eye(3), rtol=0, atol=1e-5) or np.any(
        np.linalg.det(rotation) < 0
    ):
        raise ValueError("the body must use rigid transforms")
    if (
        not isinstance(plan.beats, tuple)
        or any(type(t) is not int or not 0 <= t < len(track) for t in plan.beats)
        or plan.beats != tuple(sorted(set(plan.beats)))
    ):
        raise ValueError("expected increasing distinct frame indices")
    cam = plan.camera
    if plan.beats:
        if not isinstance(cam, IrisPair) or "fringe" not in cam.obstacles:
            raise ValueError("marked frames need an iris probe with a fringe obstacle")
        if any(
            part.vertex_count != len(model["vertices"])
            for part in (cam.face, *cam.eyes.values(), *cam.obstacles.values())
        ):
            raise ValueError("bind all iris probes to the fitted mesh")
    elif cam is not None:
        raise ValueError("supply target frames with an iris probe")


def drape(sk, sw, model, fps, body, plan, *, kernels=None):
    """Keep the rigid prefix of the motion, replace the sway suffix, then fit cloth.

    Use the body of a single shot. Each call begins from its own warm-up.
    Optional kernels come from build with a caller-supplied specializer.
    The reported eye counts are measured again *after* contact correction.
    """
    track = np.asarray(body)
    _check(sk, sw, model, fps, track, plan)
    ops = build() if kernels is None else kernels
    if not isinstance(ops, Kernels):
        raise ValueError("use build() to bind the numerical kernels")
    options = sw.lookahead or Options()
    p = Partition(sk, sw, track, fps, options, plan.rig, model, plan.camera, plan.beats, ops)
    posed, audit = p.solve()
    return finish(sw, model, track, plan, ops, posed, audit)


def finish(sw, model, track, plan, ops, posed, audit):
    if not np.isfinite(posed).all() or not np.array_equal(track[:, : -len(sw.bones)], posed[:, : -len(sw.bones)]):
        raise ArithmeticError("non-finite motion or an altered body")
    ids, offsets, cloth = contact(model, posed, plan.rig, ops)
    if not np.isfinite(offsets).all() or len(ids) != len(np.unique(ids)):
        raise ArithmeticError("invalid contact field")
    for step in audit["iris"]["observations"]:
        f = step["f0"]
        step["with_cloth"] = observed(*plan.camera.at(posed[f], offsets=(ids, offsets[f])))
    return Take(
        posed, ids, offsets, _record(dict(schema_version="sway-drape/0.1", accepted=False, cloth=cloth, **audit))
    )
