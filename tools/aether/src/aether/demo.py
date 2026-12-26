"""Generate a portable, synthetic take, animated set and both file-based handoffs."""

import shutil

import numpy as np

from .contract import SPEC, Design, build, destination, load_npz, read, replay, verify, write
from .deform import deform, motion
from .demo_model import character
from .fields import halton
from .lighting import C0, unit
from .materials import base_rgb
from .raster import Gaussians, cameras, options, rasterize
from .stage import png_pass, save_frame


def _stage(folder, phases):
    positions, scales, colors, alpha = [], [], [], []

    def point(xyz, sigma, rgb, opacity):
        positions.append(xyz)
        scales.append(np.broadcast_to(sigma, (3,)))
        colors.append(rgb)
        alpha.append(opacity)

    for s in (-1, 1):
        point([s * 1.4, 2.4, 1.2], [1.75, 0.4, 1.45], [0.018, 0.08, 0.2], 0.95)
        point([s * 1.6, 1.9, 0.5], [0.27, 0.3, 1.3], [0.04, 0.45, 0.56], 0.64)
        point([s * 0.81, 0.95, 1.43], [0.31, 0.2, 0.4], [0.1, 0.49, 0.53], 0.7)
        point([s * 0.86, -1.15, 0.2], [0.27, 0.08, 0.19], [0.015, 0.07, 0.15], 0.83)
    point([0, 0, -0.02], [1.5, 0.91, 0.04], [0.045, 0.3, 0.39], 0.83)
    point([0, 0, 0], [0.46, 0.19, 0.03], [0.03, 0.045, 0.08], 0.94)
    for i in range(144):
        angle = 2 * np.pi * i / 144
        x, y = np.cos(angle), np.sin(angle)
        point([x * 0.77, y * 0.77, 0], [0.028, 0.028, 0.006], [0.95, 0.67, 0.29], 0.86)
        point([x * 1.05, 0.91, 0.92 + y * 1.05], 0.024 if i % 6 else 0.039, [0.96, 0.63, 0.28], 0.83)
        if i % 6 == 0:
            point([x * 1.12, 0.91, 0.92 + y * 1.12], 0.018, [0.29, 0.9, 0.95], 0.86)
    for i, (u, v, w) in enumerate(zip(halton(112, 2), halton(112, 3), halton(112, 5), strict=True)):
        point(
            [4 * (u - 0.5), 0.4 + 1.8 * w, 2.4 * v],
            0.009 + 0.012 * w,
            [0.44, 0.85, 0.85] if i % 3 else [1, 0.64, 0.22],
            0.74,
        )
    # A satellite passes in front of the dancer and then behind, at exactly the same T in both pipelines.
    fixed = len(positions)
    point([0, 0, 0.81], 0.065, [1, 0.64, 0.16], 0.98)
    point([0, -0.028, 0.835], 0.036, [1, 0.97, 0.76], 1)
    point([0, 0, 0.81], 0.13, [1, 0.43, 0.16], 0.26)
    offsets = np.zeros((len(phases), len(positions), 3))
    path = np.column_stack([0.72 * np.sin(phases), -0.6 * np.cos(phases), 0.16 * np.sin(2 * phases)])
    offsets[:, fixed:] = path[:, None, :]
    sh = np.zeros((len(colors), 4, 3))
    sh[:, 0] = (np.array(colors) - 0.5) / C0
    sh[:8, 2, 2] = 0.14
    np.savez(
        folder / "stage.npz",
        schema_version="aether-stage/0.1",
        positions=positions,
        offsets=offsets,
        scales=scales,
        sh=sh,
        opacity=alpha,
    )


def _cameras(folder, phases, fps):
    frames = []
    for t, p in enumerate(phases, 1):
        dancer = np.array([0.08 * np.sin(p), 0, 0.89])
        eye = np.array([0.37 * np.sin(p), -3.5, 1.14])
        forward = unit(np.array([0, 0, 0.89]) - eye)
        right = unit(np.cross(forward, [0, 0, 1]))
        matrix = np.eye(4)
        matrix[:3, :3] = np.column_stack([right, np.cross(right, forward), -forward])
        matrix[:3, 3] = eye
        frames.append(
            dict(
                T=t,
                matrix=matrix.tolist(),
                focal_px=456,
                principal_px=[192, 144],
                lens_mm=44,
                distance_m=float(np.linalg.norm(eye - dancer)),
                dancer=dancer.tolist(),
            )
        )
    write(
        folder / "cameras.json",
        dict(
            schema_version="model3d-cameras/0.1",
            unit="m",
            fps=fps,
            resolution=[384, 288],
            frames=frames,
            accepted=False,
        ),
    )


def _inputs(folder):
    phases = np.arange(16) * (2 * np.pi / 16)
    fps = 12
    character(folder, phases, fps)
    _stage(folder, phases)
    _cameras(folder, phases, fps)
    write(
        folder / "spec.json",
        dict(
            schema_version=SPEC,
            stage="stage.npz",
            take="take",
            cameras="cameras.json",
            splats_static="bake/splats_static.npz",
            depth_range_m=[0.5, 8],
            tau_occ=0.5,
            light_probe_radius_m=2.1,
            background_rgb=[0.016, 0.032, 0.09],
            lens=dict(aperture_f=2.2),
            bake=dict(density_per_cm2=0.61, feather_steps=2),
            fields=[
                dict(kind="aura_shell", count=120, radius_m=0.67, height_m=1.7, sigma_m=0.013, opacity=0.28),
                dict(
                    kind="ribbon_trail",
                    count=110,
                    radius_m=0.72,
                    height_m=0.6,
                    sigma_m=0.019,
                    opacity=0.48,
                    speed=0.93,
                    offset_m=[0, 0, -0.21],
                ),
                dict(kind="mist_volume", count=75, height_m=0.35, opacity=0.08, offset_m=[0, 0, -0.73]),
                dict(kind="bokeh_motes", count=82, radius_m=1.6, sigma_m=0.016),
            ],
        ),
    )


def _passes(folder, spec):
    """Use the same camera and lens for transparent demo character plates as for the room."""
    design = Design.load(spec, "render")
    static = load_npz(design.files[design.data["splats_static"]])
    track = motion(design, static)
    record = read(folder / "stage/stage_passes.json")
    passes = record["passes"]
    for layer in passes.values():
        for row in layer["frames"]:
            row["file"] = "stage/" + row["file"]
    passes.update(char=png_pass([], alpha=True), char_depth=png_pass([]))
    for camera in cameras(design.files[design.data["cameras"]]):
        surface = deform(static, *track.at(camera.T))
        char = Gaussians(surface.mu, surface.cov, base_rgb(static, surface.normal, camera), static["opacity"])
        # Retain depths for even the partially covered pixels of the character silhouette.
        opts = options(design.data) | {"tau_occ": 0.5 / 255}
        rgba, depth = rasterize(char, camera, transparent=True, **opts)
        for kind, pixels in (("char", rgba), ("char_depth", depth)):
            passes[kind]["frames"].append(save_frame(folder, kind, camera, pixels))
    write(folder / "passes.json", record)
    rim = read(folder / "stage/stage_light.json")["rim_light"]
    write(
        folder / "dance.json",
        dict(
            schema_version="dance-passes/0.1",
            passes="passes.json",
            depth_occlusion=dict(depth_range_m=record["depth_range_m"], feather_m=0.015),
            rim=rim,
        ),
    )


def demo(target, produce):
    with destination(target) as folder:
        _inputs(folder)
        spec = folder / "spec.json"
        checks = {}
        for command in ("stage", "bake", "render"):
            ref = folder / command
            result = build(command, spec, ref, produce)
            check = verify(ref, spec)
            again = folder / "replayed"
            report = replay(spec, ref, again, produce)
            if not report["identical"]:
                raise ValueError(f"{command} demo replay mismatch: {report['changed']}")
            shutil.rmtree(again)
            checks[command] = dict(result, files=check["files"], identical=True)
        _passes(folder, spec)
        summary = dict(
            schema_version="aether-demo/0.1",
            technical_pass=True,
            accepted=False,
            checks=checks,
            viewer="render/aether_viewer.html",
            passes="dance.json",
            finish="render/finish.json",
        )
        write(folder / "demo.json", summary)
    return summary
