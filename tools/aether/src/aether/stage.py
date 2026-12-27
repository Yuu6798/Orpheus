"""Pattern 2. Write relocatable model3d layers, a shared linear Z range and light keys."""

from PIL import Image

from .contract import digest, write
from .lighting import light_track, probe
from .raster import cameras, options, rasterize
from .shutter import exposure, stage_cloud
from .stage_io import StageSource


def save_frame(folder, layer, camera, pixels):
    name = f"{layer}/{camera.T:04d}.png"
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path, format="PNG")
    f = camera.source_frame if camera.source_frame is not None else camera.T
    return dict(T=camera.T, f=f, file=name, sha256=digest(path), bytes=path.stat().st_size)


def png_pass(frames, *, alpha=False):
    return dict(format="png", alpha=alpha, frames=frames, missing=[])


def stage(design, folder):
    data = design.data
    source = StageSource(design)
    shots = cameras(design.files[data["cameras"]])
    radius = data.get("light_probe_radius_m", 3)
    lights, rooms, depths = [], [], []
    for index, camera in enumerate(shots):
        frame = source.at(camera.T)
        shutter = exposure(data, shots, index, source, frame)
        lights.append(probe(frame, camera, radius))
        rgb, depth = rasterize(stage_cloud(frame, camera, shutter), camera, **options(data))
        rooms.append(save_frame(folder, "room", camera, rgb))
        depths.append(save_frame(folder, "room_depth", camera, depth))
    write(folder / "stage_light.json", light_track(lights, radius))
    write(
        folder / "stage_passes.json",
        dict(
            schema_version="model3d-passes/0.1",
            accepted=False,
            directory=".",
            resolution=shots[0].size,
            fps=shots[0].fps,
            depth_range_m=data.get("depth_range_m", [0.1, 100]),
            tau_occ=data.get("tau_occ", 0.5),
            passes=dict(room=png_pass(rooms), room_depth=png_pass(depths)),
        ),
    )
    return dict(frames=len(shots), resolution=shots[0].size)
