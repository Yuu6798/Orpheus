"""Pattern 3. Every visible sample participates in a single per-frame depth ordering."""

import math
from dataclasses import dataclass, replace

from .bake import sample
from .contract import load_npz, write
from .deform import deform, illuminate, motion
from .fields import field
from .lighting import probe
from .materials import base_rgb
from .raster import Gaussians, cameras, options, rasterize
from .reuse import FrameInputs
from .shutter import CharacterShutter, exposure, stage_cloud
from .stage import save_frame
from .stage_io import StageSource
from .viewer.builder import build_viewer


@dataclass(frozen=True)
class Layers:
    scene: Gaussians | None = None
    materials: Gaussians | None = None
    film: Gaussians | None = None
    collapsed: int = 0
    rim: float | None = None


def _scene(
    data, static, track, camera, shots, stage, shutter=None, *, layers=("film",), backend="numpy", motion_blur=None
):
    """Compute each requested layer once. Drop the surface derivatives before rasterization."""
    room = stage_cloud(stage, camera, shutter) if "scene" in layers or "film" in layers else None
    if not ("film" in layers or "materials" in layers):
        return Layers(scene=room)
    surface = deform(static, *track.at(camera.T), backend=backend)
    materials = None
    if "materials" in layers:
        materials = Gaussians(surface.mu, surface.cov, base_rgb(static, surface.normal, camera), static["opacity"])
    if "film" not in layers:
        return Layers(scene=room, materials=materials, collapsed=surface.collapsed)
    light = probe(stage, camera, data.get("light_probe_radius_m", 3))
    char = illuminate(static, surface, camera, light, data.get("character_light"), look=data.get("look"))
    if shutter is not None:
        char = shutter.character(char, static, track)
    elif motion_blur is not None and (curve := motion_blur.at(camera.T)) is not None:
        char = replace(char, exposures=(curve,))
    effects = []
    for config in data.get("fields", []):
        fx = field(config, camera, shots, static=static, positions=surface.mu)
        effects.append(shutter.effect(fx, config, shots) if shutter is not None else fx)
    film = Gaussians.join(char, *effects, room)
    return Layers(
        room if "scene" in layers else None, materials, film, surface.collapsed, light["rim_light"]["strength"]
    )


def inputs(design, *, scene_only=False):
    data = design.data
    if scene_only:
        return None, None, cameras(design.files[data["cameras"]])
    static = load_npz(design.files[data["splats_static"]]) if "splats_static" in data else sample(design)
    track = motion(design, static)
    shots = cameras(design.files[data["cameras"]], fallback_fps=track.fps)
    if not math.isclose(shots[0].fps, track.fps, rel_tol=1e-5):
        raise ValueError("cameras and poses must have the same frame rate")
    track.at(shots[-1].T)
    return static, track, shots


def render(design, folder, *, previous=None, backend="numpy"):
    data = design.data
    static, track, shots = inputs(design)
    first = shots[0]
    if shots[-1].T - first.T + 1 != len(shots):
        raise ValueError("render needs contiguous camera frames for dance finish")
    source = StageSource(design)
    motion_blur = CharacterShutter(data, static, track, shots)
    frame_inputs = FrameInputs(data, static, shots, backend)
    rows, beauty = [], []
    for index, camera in enumerate(shots):
        stage = source.at(camera.T)
        shutter = exposure(data, shots, index, source, stage)
        key = frame_inputs.at(camera, track, stage, shutter, curve_open=camera.T in motion_blur.frames)
        if previous is not None and (hit := previous.copy(camera.T, key, folder)) is not None:
            rows.append(hit)
            beauty.append({k: hit[k] for k in ("T", "f", "file", "sha256", "bytes")})
            del stage, shutter
            continue
        scene = _scene(data, static, track, camera, shots, stage, shutter, backend=backend, motion_blur=motion_blur)
        del stage, shutter
        rgb, depth = rasterize(scene.film, camera, backend=backend, **options(data))
        row = save_frame(folder, "frames_beauty", camera, rgb)
        beauty.append(row)
        z = save_frame(folder, "frames_depth", camera, depth)
        rows.append(dict(row, depth=z["file"], count=len(scene.film.mu), input_sha256=key))
        if scene.collapsed:
            rows[-1]["collapsed_tangents"] = scene.collapsed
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
    if motion_blur.angle:
        summary["motion_blur"] = dict(shutter_angle_deg=motion_blur.angle)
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
