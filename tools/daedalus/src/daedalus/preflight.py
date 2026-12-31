"""One static pass over a numerical take. No pictures, simulation or key edits."""

import math
from pathlib import Path

from .contract import write
from .preflight_body import collision_bars, grounding_and_motion
from .preflight_data import Inputs, number
from .preflight_risk import interpolation_risk
from .preflight_view import Camera, iris_occlusion

SCHEMA = "daedalus-preflight/0.1"


def _frame(value, count):
    if type(value) is not int or not 0 <= value < count:
        raise ValueError(f"expected a frame in 0..{count - 1}")
    return value


def _list(values):
    if not isinstance(values, list):
        raise ValueError("expected a list of frames or beats")
    return values


def _beats(data, track):
    """Frames are zero based. Second-valued beats are relative to pose zero."""
    if data is None:
        return [], []
    if isinstance(data, list):
        data = {"frames": data}
    if not isinstance(data, dict):
        raise ValueError("expected a beats object")

    def at(time):
        return _frame(math.floor(number(time, "beat seconds") * track.fps + 0.5), track.frames)

    hits, accents = [], set()
    for value in _list(data.get("frames", [])):
        hits.append((_frame(value, track.frames), None))
    for beat in _list(data.get("beats", data.get("beats_s", []))):
        if isinstance(beat, dict):
            i = _frame(beat["frame"], track.frames) if "frame" in beat else at(beat["time_s"])
            foot = beat.get("foot")
            if foot not in (None, "L", "R") or type(beat.get("accent", False)) is not bool:
                raise ValueError("expected beat.foot L or R and boolean accent")
            if beat.get("accent"):
                accents.add(i)
            hits.append((i, foot))
        else:
            hits.append((at(beat), None))
    accents.update(_frame(i, track.frames) for i in _list(data.get("accent_frames", [])))
    accents.update(at(v) for v in _list(data.get("downbeats", [])))
    if "frames" in data and not accents and "accent_frames" not in data:
        accents.update(data["frames"])
    return sorted(set(hits), key=lambda h: (h[0], h[1] or "")), sorted(accents)


def _keys(data, count):
    if isinstance(data, dict):
        data = data.get("keys", data.get("direct_frames"))
    return sorted({_frame(k, count) for k in _list(data)})


def _write(inputs, out, report):
    path = Path(out)
    if path.is_dir() or (not path.exists() and not path.suffix):
        path /= "preflight.json"
    if path.resolve().is_relative_to(inputs.folder) or path.resolve() in inputs.paths:
        raise ValueError("write the report outside the take and input files")
    if path.exists() and (not path.is_file() or any(path.samefile(p) for p in inputs.paths)):
        raise ValueError("output conflicts with an input")
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, report)


def preflight(
    take,
    out,
    *,
    poses=None,
    camera=None,
    surface_plan=None,
    surface_backend="numpy",
    cloth=None,
    sample_mm=0,
    max_deg_s=2160,
    max_energy=50,
    beats=None,
    keys=None,
    fps=None,
    bar_limit_mm=0.5,
    bar_fail_mm=2.0,
    ground_limit_mm=4.0,
    scrub_limit_mm=100.0,
    strict_keys=False,
    drawing_poses=None,
):
    limit = number(bar_limit_mm, "bar_limit_mm")
    fail = number(bar_fail_mm, "bar_fail_mm", limit)
    ground = number(ground_limit_mm, "ground_limit_mm")
    scrub = number(scrub_limit_mm, "scrub_limit_mm")
    inputs = Inputs(take)
    track = inputs.track(poses, fps)
    if cloth is not None:
        track.apply_cloth(inputs.record("cloth", cloth))
    if surface_plan is None and (
        surface_backend != "numpy" or sample_mm != 0 or max_deg_s != 2160 or max_energy != 50
    ):
        raise ValueError("surface limits require --surface-plan")
    view = inputs.optional("camera", camera)
    if isinstance(view, dict) and view.get("schema_version") == "model3d-cameras/0.1":
        from .inbetween.projection import Cameras

        lens = Cameras(view, track)
        if lens.start != 1 or len(lens.focal) != track.frames:
            raise ValueError("preflight needs one camera for every pose, starting at T=1")
    else:
        lens = Camera(view, track.coords) if camera is not None else None
    hits, accents = _beats(inputs.optional("beats", beats), track)
    scheduled = inputs.optional("keys", keys)
    sealed = isinstance(scheduled, dict) and scheduled.get("schema_version") == "aether-key-plan/0.1"
    if drawing_poses is not None:
        if not sealed:
            raise ValueError("--drawing-poses requires a sealed key plan")
        inputs.record("drawing_poses", drawing_poses)
    if sealed:
        from .inbetween.projection import sealed_frames

        direct = sealed_frames(inputs, keys, scheduled, lens)
    else:
        direct = _keys(scheduled, track.frames) if keys is not None else None
    risk, plan = interpolation_risk(track, lens, direct, strict_keys)
    if surface_plan is None:
        checks = [collision_bars(track, limit, fail)]
    else:
        from .preflight_surface import motion_limits, surface_contacts

        config = inputs.optional("surface_plan", surface_plan)
        checks = [
            surface_contacts(track, config, sample_mm, surface_backend),
            motion_limits(track, max_deg_s, max_energy),
        ]
    checks.extend(
        [
            iris_occlusion(track, lens, accents),
            grounding_and_motion(track, hits, ground, scrub, continuous=surface_plan is not None),
            risk,
        ]
    )
    states = {check["status"] for check in checks}
    status = "pass_with_warnings" if "warn" in states else "pass"
    if states & {"not_run", "partial", "not_recorded", "skip"}:
        status = "incomplete"
    if "fail" in states:
        status = "fail"
    report = dict(
        schema_version=SCHEMA,
        accepted=False,
        technical_pass=status in ("pass", "pass_with_warnings"),
        status=status,
        inputs=inputs.records,
        images_opened=0,
        frames=track.frames,
        fps=track.fps,
        motion="poses" if inputs.records["poses"] else "rest",
        checks=checks,
        key_plan=plan,
    )
    if surface_plan is not None:
        report["profile"] = "surface"
    _write(inputs, out, report)
    return report
