"""GLB → .blend → EEVEE, in two fresh, explicitly chosen Blender processes."""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..contract import destination, digest, read, write
from ..coords import VIEWS, Coords, head_displacement
from ..look.paint import Atlas
from ..render import render
from ..rig.skinning import LEVELS, blend
from ..viewer.builder import compare_viewer
from .model3d import execute, run

WORKER = Path(__file__).with_name("_blender_worker.py")


def look_executable(model3d, look):
    """Prefer an explicit adapter, then this checkout's sibling installation."""
    if look == "gltf":
        if model3d:
            raise ValueError("--look gltf cannot be combined with --model3d")
        return None
    if model3d:
        return Path(model3d).resolve(strict=True)
    package = WORKER.resolve().parents[3]
    if package.name == "daedalus" and package.parent.name == "tools":
        candidate = package.parents[1] / ".venv" / ("Scripts/model3d.exe" if os.name == "nt" else "bin/model3d")
        if candidate.is_file():
            return candidate
    raise ValueError(
        "NPR requires --model3d PATH or an Orpheus checkout with the model3d extra. Use --look gltf for raw GLB."
    )


def compare_images(first, second, out, suffix=""):
    """Same-pixel comparison. Silhouette uses alpha, colours use only their intersection."""
    with Image.open(first) as a, Image.open(second) as b:
        if a.size != b.size:
            raise ValueError("use the viewer's original front PNG at native resolution")
        pair = [im.convert("RGBA") for im in (a, b)]
    arrays = [np.asarray(im, dtype=np.int16) for im in pair]
    x, y = [p[:, :, 3] >= 128 for p in arrays]
    overlap = x & y
    if not overlap.any():
        raise ValueError("empty image or disjoint review silhouettes")
    delta = abs(arrays[0][:, :, :3] - arrays[1][:, :, :3])
    diff = delta.astype(np.uint8)
    diff[~overlap] = 0
    diff[x & ~y] = [20, 165, 255]
    diff[y & ~x] = [255, 90, 53]
    w, h = pair[0].size
    board = Image.new("RGB", (3 * w, h), "#faf8f3")
    for i, im in enumerate(pair):
        board.paste(im, (i * w, 0), im.getchannel("A"))
    board.paste(Image.fromarray(diff), (2 * w, 0))
    board.save(out / f"comparison{suffix}.png")
    return dict(
        silhouette_iou=float(overlap.sum() / (x | y).sum()),
        rgb_mae=float(np.mean(delta[overlap])),
        max_rgb=int(np.max(delta[overlap])),
        size=[w, h],
        reference_sha256=digest(first),
        eevee_sha256=digest(second),
    )


def camera(coords, view, key):
    width, height = key["size"]
    scale = key.get("scale", 1)
    shift, row = (np.array([width, height]) / 2 - key["origin"]) / scale
    c, s = VIEWS[view]
    distance = coords.floor_row * 3
    position = coords.to_xyz(shift * c + distance * s, distance * c - shift * s, row)
    return dict(
        position=position.tolist(),
        yaw=float(np.arctan2(s, c)),
        size=[width, height],
        span_m=max(width, height) * coords.px_to_m / scale,
    )


def posed_cameras(coords, design, sk, transforms):
    head = sk["names"].index("Head")
    delta = head_displacement(sk["rest"][head], transforms[head])
    return coords.cameras(design, head_delta=delta)


def review_settings(take, work, look, views="front", frame=None):
    design = read(take / "source/spec.json")
    coords = Coords(**design["coords"])
    frames = coords.cameras(design)
    if "front" not in frames:
        raise ValueError("Blender comparison needs a front view")
    selected = set(frames) if views == "all" else set(views.split(",")) | {"front"}
    if unknown := selected - set(frames):
        raise ValueError(f"missing views: {sorted(unknown)}")
    sk = read(take / "skeleton.json")
    with np.load(take / "model.npz", allow_pickle=False) as mesh:
        parts = mesh["part_names"].tolist()
        styles = mesh["materials"].tolist()
    materials = read(take / "materials.json")
    playback = read(take / "playback.json")
    if frame is not None and (type(frame) is not int or not 0 <= frame < playback["frames"]):
        raise ValueError(f"frame must be in 0..{playback['frames'] - 1}")
    if frame is not None:
        with np.load(take / "poses.npz", allow_pickle=False) as data:
            frames = posed_cameras(coords, design, sk, data["matrices"][frame])
    cameras = {view: camera(coords, view, frames[view]) for view in VIEWS if view in selected}
    tiles = {}
    if look:
        with Image.open(take / "paint.png") as atlas:
            for name, info in materials.items():
                if info["kind"] == "matcap" and "image" not in info:
                    path = work / f"matcap_{len(tiles)}.png"
                    atlas.crop(info["rect"]).save(path)
                    tiles[name] = str(path)
    return dict(
        parts=parts,
        rest=sk["rest"],
        bones=sk["names"],
        levels=LEVELS,
        fps=playback["fps"],
        frame=frame,
        take=str(take),
        **cameras["front"],
        cameras=cameras,
        look=look,
        matcaps=tiles,
        cutouts={
            name: materials[style]["alpha_cutoff"]
            for name, style in zip(parts, styles, strict=True)
            if "alpha_cutoff" in materials[style]
        },
        animated="motion" in design,
    )


def apply_look(model3d, executable, take, work, output):
    look = read(take / "look.json")
    inputs = {"scene": {"path": str(work / "import.blend")}}
    steps = []
    source = "$inputs.scene"
    for name in ("toon", "lit"):
        if name == "toon" and not look[name]["outline"]["meshes"]:
            continue
        steps.append(
            dict(
                id=name,
                operation="look." + name,
                inputs=dict(blend=source),
                parameters=look[name],
                outputs=dict(blend=name + ".blend", report=name + ".json"),
            )
        )
        source = "$steps." + name + ".blend"
    artifacts = run(model3d, work, "look", inputs, steps, blender=executable)
    for name, files in artifacts.items():
        shutil.copyfile(files["report"], output / (name + ".json"))
    return Path(artifacts["lit"]["blend"])


def posed_reference(take, folder, views, frame):
    """A reference raster from the very same quantized weights and sampled swing transforms."""
    spec = read(take / "source/spec.json")
    coords = Coords(**spec["coords"])
    with np.load(take / "poses.npz", allow_pickle=False) as data:
        transforms = data["matrices"][frame]
    frames = posed_cameras(coords, spec, read(take / "skeleton.json"), transforms)
    with np.load(take / "model.npz", allow_pickle=False) as data:
        mesh = {k: data[k] for k in ("faces", "materials", "part", "uv", "ao")}
        mesh["vertices"] = blend(data["vertices"], data["joints"], data["weights"] / LEVELS, transforms)
    mats = read(take / "materials.json")
    maps = {}
    for name in ["paint.png", *sorted({m["image"] for m in mats.values() if "image" in m})]:
        with Image.open(take / name) as image:
            maps[name] = np.array(image)
    paint = Atlas(maps.pop("paint.png"), mats, maps)
    for view in views:
        key = frames[view]
        image = render(mesh, paint, coords, view, key["size"], key["origin"], key.get("scale", 1))
        image.save(folder / f"{view}.png")


def blender(take, target, executable, viewer_image=None, model3d=None, look="npr", views="front", frame=None):
    from ..verify import verify

    take = Path(take).resolve(strict=True)
    expected = verify(take)
    executable = Path(executable).resolve(strict=True)
    model3d = look_executable(model3d, look)
    with destination(target) as output, tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        config = work / "settings.json"
        settings = review_settings(take, work, model3d is not None, views, frame)
        write(config, settings)
        cmd = [
            str(executable),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            "4",
            "--python-exit-code",
            "17",
            "--python",
            str(WORKER),
            "--",
        ]
        execute([*cmd, "import", str(take), str(config), str(work / "import.blend")], work)
        source = apply_look(model3d, executable, take, work, output) if model3d else work / "import.blend"
        execute([*cmd, "render", str(source), str(config), str(output)], work)
        structure = read(output / "structure.json")
        passed = all(structure[k] == expected[k] for k in ("parts", "triangles", "vertices"))
        passed &= structure["bones"] == len(settings["bones"])
        passed &= structure["line_attributes"] == structure["skinned"] == expected["parts"]
        passed &= structure["max_pose_mm"] < 0.02 and structure["max_pose_rotation_error"] < 1e-5
        if model3d:
            passed &= structure["cutout_parts"] == len(settings["cutouts"])
        passed &= (
            max(structure["max_rest_mm"], structure["max_vertex_mm"]) < 0.01
            and structure["max_weight_error"] < 1e-6
        )
        reference_dir = take
        if frame is not None:
            reference_dir = work / "posed"
            reference_dir.mkdir()
            posed_reference(take, reference_dir, settings["cameras"], frame)
        reference = viewer_image if viewer_image else reference_dir / "front.png"
        diff = compare_images(reference, output / "eevee.png", output)
        comparisons = {"front": diff}
        for view in settings["cameras"]:
            if view != "front":
                comparisons[view] = compare_images(
                    reference_dir / f"{view}.png", output / f"eevee_{view}.png", output, "_" + view
                )
        compare_viewer(take, output, frame)
        report = dict(
            webgl_comparison="comparison.html",
            technical_pass=passed,
            accepted=False,
            structure=structure,
            look="model3d" if model3d else "glTF",
            reference="viewer" if viewer_image else "cpu",
            comparison=diff,
            views=comparisons,
            view="front",
            pose="rest" if frame is None else "playback",
            frame=frame,
            source_sha256=digest(take / "model.glb"),
        )
        write(output / "blender.json", report)
    return report
