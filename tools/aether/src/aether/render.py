"""Pattern 3. Every visible sample participates in a single per-frame depth ordering."""

import math

from .bake import sample
from .contract import load_npz, write
from .deform import deform, illuminate, motion
from .fields import field
from .lighting import probe
from .raster import Gaussians, cameras, options, rasterize
from .reuse import FrameInputs
from .stage import save_frame
from .stage_io import StageSource
from .viewer.builder import build_viewer


def _scene(data, static, track, camera, shots, stage, *, backend="numpy"):
    """Keep the deformed surface and its derivatives out of the rasterizer's working set."""
    light = probe(stage, camera, data.get("light_probe_radius_m", 3))
    surface = deform(static, *track.at(camera.T), backend=backend)
    char = illuminate(static, surface, camera, light, data.get("character_light"))
    effects = [
        field(config, camera, shots, static=static, positions=surface.mu) for config in data.get("fields", [])
    ]
    return Gaussians.join(char, *effects, stage.cloud(camera)), surface.collapsed


def render(design, folder, *, previous=None, backend="numpy"):
    data = design.data
    static = load_npz(design.files[data["splats_static"]]) if "splats_static" in data else sample(design)
    track = motion(design, static)
    shots = cameras(design.files[data["cameras"]], fallback_fps=track.fps)
    first = shots[0]
    if not math.isclose(first.fps, track.fps, rel_tol=1e-5):
        raise ValueError("cameras and poses must have the same frame rate")
    if shots[-1].T - first.T + 1 != len(shots):
        raise ValueError("render needs contiguous camera frames for dance finish")
    track.at(shots[-1].T)
    source = StageSource(design)
    inputs = FrameInputs(data, static, shots, backend)
    rows, beauty = [], []
    for camera in shots:
        stage = source.at(camera.T)
        key = inputs.at(camera, track, stage)
        if previous is not None and (hit := previous.copy(camera.T, key, folder)) is not None:
            rows.append(hit)
            beauty.append({k: hit[k] for k in ("T", "f", "file", "sha256", "bytes")})
            del stage
            continue
        scene, collapsed = _scene(data, static, track, camera, shots, stage, backend=backend)
        del stage
        rgb, depth = rasterize(scene, camera, backend=backend, **options(data))
        row = save_frame(folder, "frames_beauty", camera, rgb)
        beauty.append(row)
        z = save_frame(folder, "frames_depth", camera, depth)
        rows.append(dict(row, depth=z["file"], count=len(scene.mu), input_sha256=key))
        if collapsed:
            rows[-1]["collapsed_tangents"] = collapsed
        del scene
    write(
        folder / "frames.json",
        dict(
            schema_version="model3d-frames/0.1",
            accepted=False,
            directory=".",
            resolution=first.size,
            fps=first.fps,
            frames=beauty,
            missing=[],
        ),
    )
    write(folder / "finish.json", dict(schema_version="dance-finish/0.1", frames="frames.json"))
    summary = dict(
        frames=len(shots),
        resolution=first.size,
        fps=first.fps,
        character_splats=len(static["mu"]),
        backend=backend,
        morph_source=track.source,
        fields=[cfg["kind"] for cfg in data.get("fields", [])],
    )
    if "preview" in static:
        summary["preview"] = True
    report = dict(
        schema_version="aether-render/0.1",
        accepted=False,
        **summary,
        depth_range_m=data.get("depth_range_m", [0.1, 100]),
        tau_occ=data.get("tau_occ", 0.5),
        samples=rows,
    )
    write(folder / "render.json", report)
    build_viewer(folder, report)
    if previous is not None:
        summary["reused"] = previous.copied
    return summary
