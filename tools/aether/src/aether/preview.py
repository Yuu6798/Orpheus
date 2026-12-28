"""Sealed, sparse previews of the actual camera track. No temporary spec edits."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import contract
from .raster import options, rasterize
from .render import SceneMotion, _scene, inputs
from .shutter import exposure
from .stage import save_frame
from .stage_io import StageSource

LAYERS = ("scene", "materials", "film")


def preview(spec, target, produce, *, frames=None, select_t=None, overlays=None, layers=None, scale=1):
    paths = overlays or []
    settings = dict(
        overlays=[Path(p).name for p in paths],
        frames=frames,
        select_t=select_t,
        layers=list(LAYERS) if layers is None else layers,
        scale=scale,
    )
    _validate(settings)
    return contract.build("preview", spec, target, produce, preview=settings, overlays=paths)


def _validate(settings):
    frames, explicit, layers = settings["frames"], settings["select_t"], settings["layers"]
    contract.number(settings["scale"], "scale", positive=True, upper=1)
    if frames is not None and (type(frames) is not int or frames <= 0 or explicit is not None):
        raise ValueError("expected a positive frame count or explicit T values")
    if explicit is not None and (
        not isinstance(explicit, list)
        or not explicit
        or any(type(t) is not int or t < 1 for t in explicit)
        or len(set(explicit)) != len(explicit)
    ):
        raise ValueError("expected distinct positive frame numbers")
    if (
        not isinstance(layers, list)
        or not layers
        or any(k not in LAYERS for k in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("choose distinct preview layers")


def _indices(shots, settings):
    explicit = settings["select_t"]
    if explicit is not None:
        by_t = {cam.T: i for i, cam in enumerate(shots)}
        if missing := sorted(set(explicit) - by_t.keys()):
            raise ValueError(f"camera track missing T={missing}")
        return [by_t[t] for t in explicit]
    count = min(len(shots), settings["frames"] or 4)
    return [round(i * (len(shots) - 1) / max(1, count - 1)) for i in range(count)]


def _scaled(camera, scale):
    if scale == 1:
        return camera
    size = tuple(max(1, round(n * scale)) for n in camera.size)
    ratio = np.asarray(size) / camera.size
    return replace(camera, size=size, focal=camera.focal * ratio[0], principal=camera.principal * ratio)


def _bounds(rgba):
    y, x = np.nonzero(rgba[..., 3] > 8)
    if not len(y):
        return None
    h, w = rgba.shape[:2]
    return [round(float(v), 4) for v in (x.min() / w, y.min() / h, (x.max() + 1) / w, (y.max() + 1) / h)]


def _diagnose(record, camera, rgb, depth, layer):
    warnings = record["warnings"]
    if layer == "materials":
        bounds = _bounds(rgb)
        record["character_bbox_norm"] = bounds
        if bounds is None:
            warnings.append(f"T={camera.T}: no character coverage")
        else:
            if bounds[1] <= 0.01:
                warnings.append(f"T={camera.T}: character touches top edge")
            if bounds[3] >= 0.99:
                warnings.append(f"T={camera.T}: character touches bottom edge (feet/hem may be cropped)")
        return
    clipped = round(float(np.mean(np.any(rgb >= 254, axis=-1))) * 100, 3)
    saturated = round(float(np.mean(depth >= 65500)) * 100, 3)
    if layer == "film":
        record.update(highlight_clip_pct=clipped, depth_near_saturation_pct=saturated)
    else:
        record.update(scene_highlight_clip_pct=clipped, scene_depth_near_saturation_pct=saturated)
    if saturated > 25:
        warnings.append(f"T={camera.T} {layer}: high near-depth saturation ({saturated}%)")
    if clipped > 5:
        warnings.append(f"T={camera.T} {layer}: highlight clipping ({clipped}%)")


def _draw_layer(folder, record, pixels, camera, layer, stats, opts):
    transparent = layer == "materials"
    rgb, depth = rasterize(pixels, camera, transparent=transparent, stats=stats, **opts)
    row = save_frame(folder, layer, camera, rgb)
    record["files"][layer] = row["file"]
    if layer == "film":
        record["file"] = row["file"]
    if not transparent:
        key = f"{layer}_depth"
        record["files"][key] = save_frame(folder, key, camera, depth)["file"]
    _diagnose(record, camera, rgb, depth, layer)


def _sheet(folder, rows, layers, size):
    # Re-open only the thumbnail currently being drawn. Keep full-size RGBA layers off the contact sheet.
    width, height = size
    scale = min(1, 480 / width, 480 / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    pad, label, cell = 12, 24, max(w, 154)
    result = Image.new("RGB", (pad + (cell + pad) * len(layers), pad + (h + pad + label) * len(rows)), (18, 20, 26))
    draw = ImageDraw.Draw(result)
    for i, row in enumerate(rows):
        y = pad + i * (h + pad + label)
        for j, layer in enumerate(layers):
            x = pad + (cell + pad) * j
            draw.text((x, y + 4), f"{layer.title()}   T={row['T']:04d}", fill=(235, 240, 250))
            with Image.open(folder / row["files"][layer]) as full:
                im = full.resize((w, h), Image.Resampling.BILINEAR)
            if layer == "materials":
                base = Image.new("RGB", (w, h), (34, 38, 46))
                base.paste(im, mask=im.getchannel("A"))
                im = base
            result.paste(im, (x, y + label))
    result.save(folder / "preview_sheet.png")


def _frame(folder, data, static, track, shots, source, index, layers, scene_motion):
    camera = shots[index]
    stage = source.at(camera.T) if source is not None else None
    shutter = exposure(data, shots, index, source, stage) if stage is not None else None
    images = _scene(data, static, track, camera, shots, stage, shutter, layers=layers, scene_motion=scene_motion)
    culling = {}
    record = dict(T=camera.T, files={}, warnings=[], layer_culling=culling)
    if "materials" in layers or "film" in layers:
        record["collapsed_tangents"] = images.collapsed
    if images.rim is not None:
        record["rim_strength"] = round(float(images.rim), 4)
    for layer in layers:
        stats = {}
        from .recast import film_options

        opts = film_options(data, static, camera) if layer == "film" else options(data)
        _draw_layer(folder, record, getattr(images, layer), camera, layer, stats, opts)
        if "iris" in opts:
            record["recast"] = opts["iris"].report()
        culling[layer] = stats
    record["culling"] = culling.get("film", culling[layers[0]])
    return record


def produce_preview(design, folder):
    data, settings = design.data, design.preview
    _validate(settings)
    layers = settings["layers"]
    static, track, shots = inputs(design, scene_only=layers == ["scene"])
    indices = _indices(shots, settings)
    shots = [_scaled(c, settings["scale"]) for c in shots]
    source = None if layers == ["materials"] else StageSource(design)
    scene_motion = SceneMotion(design, static, track, shots) if "film" in layers else None
    rows = [_frame(folder, data, static, track, shots, source, i, layers, scene_motion) for i in indices]
    _sheet(folder, rows, layers, shots[0].size)
    warnings = [warning for row in rows for warning in row["warnings"]]
    summary = dict(resolution=shots[0].size, layers=layers, sheet="preview_sheet.png")
    report = dict(
        schema_version="aether-preview/0.1",
        accepted=False,
        **summary,
        fps=shots[0].fps,
        total_frames=len(shots),
        sampled_frames=[r["T"] for r in rows],
        scale=settings["scale"],
        overlays=settings["overlays"],
        look=data.get("look", {}),
        lens=data.get("lens", {}),
        warnings=warnings,
        samples=rows,
    )
    if scene_motion is not None and scene_motion.petals:
        report["petal_targets"] = scene_motion.targets()
    contract.write(folder / "preview.json", report)
    return dict(**summary, frames=len(rows), warnings=len(warnings))
