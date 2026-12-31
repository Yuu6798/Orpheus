"""Pattern 3. Every visible sample participates in a single per-frame depth ordering."""

import math
from dataclasses import dataclass, replace
from tempfile import TemporaryDirectory

from . import keypasses, workers
from .bake import sample
from .cloth import Cloth
from .contract import digest, load_npz, read, write
from .deform import Motion, deform, illuminate, motion
from .fields import Petals, field
from .lighting import probe
from .materials import base_rgb
from .raster import Gaussians, cameras, rasterize
from .recast import film_options, rim
from .reuse import FrameInputs
from .shutter import CharacterShutter, exposure, stage_cloud
from .stage import save_frame
from .stage_io import StageSource
from .viewer.builder import build_viewer
from .wind import WindField


class SceneMotion:
    """Inputs shared by the film layer of a render and by sparse previews."""

    def __init__(self, design, static, track, shots):
        data = design.data
        self.curves = CharacterShutter(data, static, track, shots)
        self.wind_data = read(design.files[data["wind"]]) if "wind" in data else None
        self.wind = WindField.parse(self.wind_data) if "wind" in data else None
        # Resolve and check all targets before drawing or copying any frames.
        self.petals = {
            i: Petals(config, self.wind, shots[0].fps)
            for i, config in enumerate(data.get("fields", []))
            if isinstance(config, dict) and config.get("kind") == "falling_petals"
        }

    def targets(self):
        return [dict(field=i, **row) for i, plan in self.petals.items() for row in plan.report]


@dataclass(frozen=True)
class Layers:
    scene: Gaussians | None = None
    materials: Gaussians | None = None
    film: Gaussians | None = None
    collapsed: int = 0
    rim: float | None = None


def _scene(
    data, static, track, camera, shots, stage, shutter=None, *, scene_motion, layers=("film",), backend="numpy"
):
    """Compute each requested layer once. Drop the surface derivatives before rasterization."""
    room = stage_cloud(stage, camera, shutter) if "scene" in layers or "film" in layers else None
    if not ("film" in layers or "materials" in layers):
        return Layers(scene=room)
    patch = (track.cloth, camera.T) if getattr(track, "cloth", None) is not None else None
    surface = deform(static, *track.at(camera.T), backend=backend, cloth=patch)
    materials = None
    if "materials" in layers:
        materials = Gaussians(surface.mu, surface.cov, base_rgb(static, surface.normal, camera), static["opacity"])
    if "film" not in layers:
        return Layers(scene=room, materials=materials, collapsed=surface.collapsed)
    light = probe(stage, camera, data.get("light_probe_radius_m", 3))
    char = illuminate(static, surface, camera, light, data.get("character_light"), look=data.get("look"))
    if "recast" in data:
        char = rim(data["recast"], static, char, surface.normal, camera, track.at(camera.T)[1])
    if shutter is not None:
        char = shutter.character(char, static, track)
    elif (curve := scene_motion.curves.at(camera.T)) is not None:
        char = replace(char, exposures=(curve,))
    effects = []
    for i, config in enumerate(data.get("fields", [])):
        wind, petals = scene_motion.wind, scene_motion.petals.get(i)
        fx = field(config, camera, shots, static=static, positions=surface.mu, wind=wind, petals=petals)
        effects.append(shutter.effect(fx, config, shots, wind=wind, petals=petals) if shutter is not None else fx)
    if "closeup25d" in data and effects and "recast" not in data:
        from .closeup25d import eye_guards

        group = Gaussians.join(*effects)
        guards = eye_guards(data["closeup25d"], static, char, camera, data.get("lens", {}), len(group.mu))
        effects = [replace(group, guards=group.guards + guards)]
    film = Gaussians.join(char, *effects, room)
    return Layers(
        room if "scene" in layers else None, materials, film, surface.collapsed, light["rim_light"]["strength"]
    )


def inputs(design, *, scene_only=False, shared=None):
    data = design.data
    if scene_only:
        return None, None, cameras(design.files[data["cameras"]])
    if "closeup25d" in data:
        from .closeup25d import portrait

        shots = cameras(design.files[data["cameras"]])
        static, track = portrait(design, shots)
        return static, track, shots
    if "splats_static" in data:
        static = load_npz(design.files[data["splats_static"]])
    else:
        static = sample(design, mesh=None if shared is None else shared.model)
    track = motion(design, static, shared=shared)
    shots = cameras(design.files[data["cameras"]], fallback_fps=track.fps)
    if not math.isclose(shots[0].fps, track.fps, rel_tol=1e-5):
        raise ValueError("cameras and poses must have the same frame rate")
    track.at(shots[-1].T)
    return static, track, shots


BATCH = 4


class _Session:
    def __init__(self, design, folder, static, track, shots, backend):
        self.data = design.data
        self.folder = folder
        self.static = static
        self.track = track
        self.shots = shots
        self.backend = backend
        self.layers = keypasses.membership(self.data["key_layers"], static) if "key_layers" in self.data else None
        self.source = StageSource(design)
        self.scene_motion = SceneMotion(design, static, track, shots)

    def environment(self, index):
        stage = self.source.at(self.shots[index].T)
        return stage, exposure(self.data, self.shots, index, self.source, stage)

    def fingerprints(self):
        return FrameInputs(
            self.data,
            self.static,
            self.shots,
            self.backend,
            wind=self.scene_motion.wind_data,
            cloth=self.track.cloth,
        )

    def frame_inputs(self, index, fingerprints):
        camera = self.shots[index]
        stage, shutter = self.environment(index)
        key = fingerprints.at(
            camera, self.track, stage, shutter, curve_open=camera.T in self.scene_motion.curves.frames
        )
        return key, stage, shutter

    def pixels(self, index, stage, shutter):
        """A direct RGB/Z exposure. A surface preview consumes it before any file encoding."""
        camera = self.shots[index]
        scene = _scene(
            self.data,
            self.static,
            self.track,
            camera,
            self.shots,
            stage,
            shutter,
            backend=self.backend,
            scene_motion=self.scene_motion,
        )
        opts = film_options(self.data, self.static, camera)
        extra = {}
        if self.layers is not None:
            (rgb, depth), extra = keypasses.draw_layers(
                self.folder, scene.film, camera, self.backend, opts, self.layers
            )
        else:
            rgb, depth = rasterize(scene.film, camera, backend=self.backend, **opts)
        extra["count"] = len(scene.film.mu)
        if "iris" in opts:
            extra["recast"] = opts["iris"].report()
        if scene.collapsed:
            extra["collapsed_tangents"] = scene.collapsed
        return rgb, depth, extra

    def draw(self, index, key, stage, shutter):
        camera = self.shots[index]
        rgb, depth, extra = self.pixels(index, stage, shutter)
        row = save_frame(self.folder, "frames_beauty", camera, rgb)
        z = save_frame(self.folder, "frames_depth", camera, depth)
        row.update(depth=z["file"], depth_sha256=z["sha256"], input_sha256=key, **extra)
        return row


_WORKER: _Session | None = None


def _open_session(design, folder, paths, fps, origin, shots, backend):
    global _WORKER
    arrays = workers.reopen(paths)
    cloth = {k[6:]: v for k, v in arrays.items() if k.startswith("cloth:")}
    static = {k[7:]: v for k, v in arrays.items() if k.startswith("static:")}
    track = Motion(arrays["poses"], arrays["weights"], fps, origin, Cloth(**cloth) if cloth else None)
    _WORKER = _Session(design, folder, static, track, shots, backend)


def _batch(tasks):
    session = _WORKER
    if session is None:
        raise RuntimeError("renderer not initialized")
    return [session.draw(i, key, *session.environment(i)) for i, key in tasks]


def _render_frames(design, session, previous, jobs, selected=None):
    track, static, shots = session.track, session.static, session.shots
    fingerprints = session.fingerprints()
    # Static arrays are shared. Budget additional space for the interpreter, deformation,
    # sorting, lighting, rasterization and in-flight buffers, including large closeups.
    w, h = shots[0].size
    reserve = 384 * 1024**2 + 1280 * len(static["mu"]) + 144 * w * h
    if session.layers is not None:
        reserve += 192 * len(static["mu"]) + 16 * w * h
    count = workers.worker_count(jobs, (len(shots) + BATCH - 1) // BATCH, reserve)
    rows = []
    batches = {}
    for index, camera in enumerate(shots):
        if selected is not None and camera.T not in selected:
            continue
        key, stage, shutter = session.frame_inputs(index, fingerprints)
        if previous is not None and (hit := previous.copy(camera.T, key, session.folder)) is not None:
            rows.append(hit)
        elif count == 1:
            rows.append(session.draw(index, key, stage, shutter))
        else:
            # Batches remain aligned even if the reuse hits change.
            batches.setdefault(index // BATCH, []).append((index, key))
        del stage, shutter
    count = min(count, len(batches)) if batches else 1
    if count > 1:
        arrays = {"static:" + k: v for k, v in static.items()}
        arrays.update(poses=track.poses, weights=track.weights)
        if track.cloth is not None:
            arrays.update({"cloth:" + k: v for k, v in vars(track.cloth).items()})
        with TemporaryDirectory() as tmp:
            paths = workers.mapped(tmp, arrays)
            with workers.pool(
                count, _open_session, design, session.folder, paths, track.fps, track.source, shots, session.backend
            ) as executor:
                for batch in executor.map(_batch, batches.values()):
                    rows.extend(batch)
    elif batches:
        for batch in batches.values():
            rows.extend(session.draw(i, key, *session.environment(i)) for i, key in batch)
    rows.sort(key=lambda row: row["T"])
    if [row["T"] for row in rows] != [c.T for c in shots if selected is None or c.T in selected]:
        raise RuntimeError("missing or repeated camera frame")
    return rows, count


def open_render(design, folder, backend):
    """Use identical camera validation, motion and frame selection for disk and in-memory output."""
    if folder is None and "key_layers" in design.data:
        raise ValueError("stream_render_frames supports direct film exposure without key_layers")
    static, track, shots = inputs(design)
    if shots[-1].T - shots[0].T + 1 != len(shots):
        raise ValueError("render needs contiguous camera frames for dance finish")
    return _Session(design, folder, static, track, shots, backend), keypasses.selection(design, shots)


def render(design, folder, *, previous=None, backend="numpy", jobs=1):
    data = design.data
    session, selected = open_render(design, folder, backend)
    static, track, shots = session.static, session.track, session.shots
    if "closeup25d" in data:
        import numpy as np

        np.savez(folder / "splats_closeup_25d.npz", **static)
    first = shots[0]
    scene_motion = session.scene_motion
    rows, count = _render_frames(design, session, previous, jobs, selected)
    beauty = [{k: row[k] for k in ("T", "f", "file", "sha256", "bytes")} for row in rows]
    write(
        folder / "frames.json",
        dict(
            schema_version="model3d-frames/0.1",
            accepted=False,
            directory=".",
            resolution=first.size,
            fps=first.fps,
            frames=beauty,
            missing=[] if selected is None else [c.T for c in shots if c.T not in selected],
        ),
    )
    if len(rows) == len(shots):
        write(folder / "finish.json", dict(schema_version="dance-finish/0.1", frames="frames.json"))
    summary = dict(
        frames=len(rows),
        resolution=first.size,
        fps=first.fps,
        character_splats=len(static["mu"]),
        backend=backend,
        morph_source=track.source,
        fields=[cfg["kind"] for cfg in data.get("fields", [])],
    )
    if scene_motion.curves.angle:
        summary["motion_blur"] = dict(shutter_angle_deg=scene_motion.curves.angle)
    if "closeup25d" in data:
        summary["closeup25d"] = dict(
            density_cm2=float(static["density_cm2"]),
            feather_splats=int(static["feather"].sum()),
            parts=static["part_names"].tolist(),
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
    if session.layers is not None:
        report["key_layers"] = keypasses.groups(session.layers, static)
        report["background_rgb"] = [round(v * 255) for v in data.get("background_rgb", [0, 0, 0])]
    if selected is not None:
        report["key_plan_sha256"] = digest(design.files[data["key_plan"]])
        report["timeline_frames"] = len(shots)
    if scene_motion.petals:
        report["petal_targets"] = scene_motion.targets()
    write(folder / "render.json", report)
    build_viewer(folder, report)
    if previous is not None:
        summary["reused"] = previous.copied
    return dict(summary, workers=count)
