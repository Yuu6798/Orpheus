"""Build per-cut Aether inputs from the confirmed numeric cast. Paths never name executable code."""

import shutil

import numpy as np

from ..io import atomic_json, read_json, safe_path
from ..validate import require


def build_static(take, temp, plan, run):
    """Bake the new costume once, regardless of the number of moving shots."""
    skin = temp / "skin"
    skin.mkdir()
    for name in ("materials.json", "model.npz"):
        shutil.copyfile(take / name, skin / name)
    materials = read_json(skin / "materials.json")
    for entry in materials.values():
        name = entry.get("image", "paint.png")
        target = safe_path(skin, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(safe_path(take, name), target)
    spec = dict(schema_version="aether-spec/0.1", accepted=False, take="skin", bake=plan.get("bake", {}))
    atomic_json(temp / "bake.json", spec)
    run("bake", temp / "bake.json", temp / "baked")


def scaled(cameras, section, size):
    scale = size[0] / cameras["resolution"][0]
    require(np.isclose(scale, size[1] / cameras["resolution"][1]), "画面の縦横比は台帳と合わせてください")
    rows = []
    for i, row in enumerate(cameras["frames"][section], 1):
        rows.append(
            dict(
                row,
                T=i,
                f=row["T"],
                focal_px=row["focal_px"] * scale,
                principal_px=[p * scale for p in row["principal_px"]],
            )
        )
    return dict(cameras, frames=rows, resolution=size)


def stage(recipe, camera, path):
    if recipe["kind"] != "volumetric_bokeh":
        # Graphic backgrounds are infinite plates behind the far plane.
        np.savez(
            path, positions=np.zeros((1, 3)), scales=np.ones((1, 3)), opacity=np.zeros(1), colors=np.zeros((1, 3))
        )
        return
    count = recipe["light_count"]
    require(type(count) is int and 1 <= count <= 512, "背景の光の数が範囲外です")
    depth = float(recipe["depth_m"])
    require(0 < depth <= 100, "背景の光の奥行きが範囲外です")
    sample = camera["frames"][len(camera["frames"]) // 2]
    basis = np.array(sample["matrix"], float)
    i = np.arange(count)
    phi = i * 2.3999632297
    span = np.asarray(camera["resolution"]) * depth / sample["focal_px"]
    uv = 0.8 * np.sqrt((i + 0.5) / count)[:, None] * np.column_stack((np.cos(phi), np.sin(phi))) * span
    points = basis[:3, 3] - depth * basis[:3, 2] + uv @ basis[:3, :2].T
    palette = np.array([list(bytes.fromhex(c[1:])) for c in recipe["palette_hex"]]) / 255
    ink = palette[i % len(palette)] * [1.1, 0.75, 0.67]
    radii = (0.012 + 0.042 * (0.5 + 0.5 * np.cos(phi * 1.61))) * span[1]
    np.savez(
        path, positions=points, scales=np.tile(radii[:, None], (1, 3)), opacity=0.6 + 0.2 * np.cos(phi), colors=ink
    )


def artwork(folder, draw, report):
    portrait = read_json(draw / "portrait" / "portrait.json")
    if not (folder / "portrait").exists():
        shutil.copytree(draw / "portrait", folder / "portrait")
    shutil.copyfile(safe_path(draw, report["acting"]), folder / "acting.npz")
    irises = [row["part"] for row in portrait["layers"] if row["kind"] == "iris"]
    occluders = [row["part"] for row in portrait["layers"] if row["kind"] in ("hair", "strand", "fringe", "collar")]
    return dict(closeup25d=dict(portrait, **report["angles"])), irises, occluders


def eye_anchor(draw, portrait):
    """Area centroids measured on registered colour layers and depth relief, in metres."""
    from PIL import Image

    centers = []
    with np.load(safe_path(draw, portrait["relief"]), allow_pickle=False) as archive:
        z = archive["z_relief_m"]
    h, w = z.shape[1:]
    pitch = portrait["width_m"] / w
    for i, layer in enumerate(portrait["layers"]):
        if layer["kind"] != "iris":
            continue
        with Image.open(safe_path(draw, layer["rgba"])) as rgba:
            y, x = np.nonzero(np.asarray(rgba)[:, :, 3])
        require(len(x) > 0, "瞳の色レイヤーが空です")
        depth = float(z[i, y, x].mean()) + layer.get("offset_m", i * 0.0005)
        centers.append([(x.mean() + 0.5 - w / 2) * pitch, -depth, (h / 2 - y.mean() - 0.5) * pitch])
    require(centers, "接写には瞳のレイヤーが必要です")
    return np.mean(centers, axis=0)


def focus(draw, portrait, camera, line):
    """Aim at the new eyes without changing focal length, camera axes or horizontal composition."""
    require(type(line) in (float, int) and 0 < line < 1, "瞳の画面高さは 0〜1 の間にしてください")
    x, y, z = eye_anchor(draw, portrait)
    for i, row in enumerate(camera["frames"]):
        u, v = np.deg2rad([portrait["yaw_deg"][i], portrait["pitch_deg"][i]])
        tilt = y * np.cos(v) - z * np.sin(v)
        point = np.asarray(portrait["center_m"]) + [
            x * np.cos(u) - tilt * np.sin(u),
            x * np.sin(u) + tilt * np.cos(u),
            y * np.sin(v) + z * np.cos(v),
        ]
        m = np.asarray(row["matrix"], float)
        delta = point - m[:3, 3]
        distance = float(-m[:3, 2] @ delta)
        require(distance > 0, "カメラの後ろに瞳があります")
        target = row["principal_px"][1] - line * camera["resolution"][1]
        m[:3, 3] += m[:3, 1] * (delta @ m[:3, 1] - target * distance / row["focal_px"])
        row.update(distance_m=distance, matrix=m.tolist())


def shot_inputs(folder, draw, plan, shot, report, cameras, poses, fps):
    first, last = shot["frame_range"]
    section = slice(first, last + 1)
    size = plan.get("resolution", cameras["resolution"])
    require(
        isinstance(size, list)
        and len(size) == 2
        and all(type(n) is int and 2 <= n <= 8192 and n % 2 == 0 for n in size),
        "幅と高さは 2〜8192 の偶数にしてください",
    )
    camera = scaled(cameras, section, size)
    recipe = shot["stage_recipe"].copy()
    if recipe.get("halftone_pitch_px"):
        recipe["halftone_pitch_px"] *= size[0] / cameras["resolution"][0]
    if shot["render_mode"] == "closeup_25d":
        actor, irises, occluders = artwork(folder, draw, report)
        if "eye_line" in plan["portrait"]:
            focus(draw, actor["closeup25d"], camera, plan["portrait"]["eye_line"])
    else:
        np.savez(folder / "skin" / "poses.npz", matrices=poses[section], fps=fps)
        actor = dict(take="skin", splats_static="baked/splats_static.npz")
        irises, occluders = plan["irises"], plan["occluders"]
    atomic_json(folder / "camera.json", camera)
    stage(recipe, camera, folder / "stage.npz")
    settings = {
        k: plan[k] for k in ("lens", "motion_blur", "depth_range_m", "character_light", "look") if k in plan
    }
    if "wind_field" in plan:
        atomic_json(folder / "wind.json", plan["wind_field"])
        settings["wind"] = "wind.json"
    fields = plan.get("fields", {}).get(str(shot["shot_id"]), [])
    for effect in fields:
        for goal in effect.get("targets", []):
            require(
                type(goal["T"]) is int and 1 <= goal["T"] <= len(camera["frames"]), "花弁の目標がショット外です"
            )
    spec = dict(
        schema_version="aether-spec/0.1",
        accepted=False,
        stage="stage.npz",
        cameras="camera.json",
        recast=dict(
            irises=irises,
            occluders=occluders,
            stage_recipe=recipe,
            face=plan["face"] if "take" in actor else plan["portrait"]["face"],
        ),
        fields=fields,
        **actor,
        **settings,
    )
    atomic_json(folder / "scene.json", spec)
    return size
