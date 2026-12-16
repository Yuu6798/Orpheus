"""合成のまぶた、動く肩と細い布、掌の断面を作る。外部モデルやテクスチャは使わない。"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def grid(name, xyz, color):
    rows, cols, _ = xyz.shape
    mesh = bpy.data.meshes.new(name)
    ids = np.arange(rows * cols).reshape(rows, cols)
    a = ids[:-1, :-1].ravel()
    faces = np.stack((a, a + 1, a + cols + 1, a + cols), axis=1)
    mesh.from_pydata(xyz.reshape(-1, 3).tolist(), [], faces.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    if material.node_tree is None:
        material.use_nodes = True
    bsdf = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.62
    mesh.materials.append(material)
    return obj, ids


def shape(obj, name, coords):
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name=name, from_mix=False)
    key.data.foreach_set("co", np.asarray(coords, dtype="f").ravel())
    for f, value in [(1, 0.0), (5 if name == "Blink" else 3, 1.0)]:
        key.value = value
        key.keyframe_insert(data_path="value", frame=f)


def lids():
    u = np.linspace(-1, 1, 49)
    arch = 1 - u**2
    top, bottom, shut = (a * arch + 0.08 * u for a in (0.43, -0.19, -0.09))
    skin, ink = (0.82, 0.41, 0.27), (0.035, 0.009, 0.025)

    def strip(y, a, b):
        z = np.array([a, b])
        return np.stack((np.broadcast_to(-2.3 + 0.88 * u, z.shape), np.full_like(z, y), z), axis=2)

    grid("White", strip(0, u * 0 - 0.55, u * 0 + 0.55), (1, 0.9, 0.78))
    for radius, y, x, z, color in [(0.29, -0.02, 0, 0.11, ink), (0.26, -0.03, 0, 0.11, (0.03, 0.25, 0.24)),
                                   (0.16, -0.04, 0, 0.11, ink), (0.055, -0.05, -0.1, 0.2, (1, 1, 1))]:
        angle = np.pi * u
        grid("Iris", np.array([np.stack((-2.3 + x + r * np.cos(angle), 0 * u + y, z + r * np.sin(angle)), axis=1)
                               for r in (radius, 0.001)]), color)
    lift = np.stack((u * 0, u * 0, 0.065 * arch), axis=1)
    for name, edge, cap in [("Upper", top, u * 0 + 0.66), ("Lower", bottom, u * 0 - 0.66)]:
        opened = strip(-0.09, edge, cap)
        obj, _ = grid(name, opened, skin)
        shape(obj, "Blink", strip(-0.09, shut, cap))
        shape(obj, "Cheek", opened + lift)
    width = 0.012 + 0.105 * arch * (1 + u / 2)
    band = strip(-0.12, top - width / 2, top + width / 2)
    obj, ids = grid("Line", band, ink)
    shape(obj, "Blink", strip(-0.12, shut, shut))
    shape(obj, "Cheek", band + lift)
    return dict(kind="eyeliner", object_name=obj.name, sections=ids.T.tolist(), blink="Blink", minimum=0.85)


def shoulder():
    bpy.ops.object.armature_add()
    arm = bpy.context.object
    bpy.ops.object.mode_set(mode="EDIT")
    root = arm.data.edit_bones[0]
    root.name = "Chest"
    bone = arm.data.edit_bones.new("Collar")
    bone.head, bone.tail, bone.parent = (0, 0, 0), (1, 0, 0), root
    bpy.ops.object.mode_set(mode="POSE")
    pose = arm.pose.bones["Collar"]
    for frame, height in [(1, 0), (5, 0.29)]:
        pose.location.z = height
        pose.keyframe_insert(data_path="location", frame=frame)
    bpy.ops.object.mode_set(mode="OBJECT")
    u, a = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1.4, 1.4, 41))

    def surface(radius):
        return np.stack((0.85 * u, radius * np.sin(a), radius * np.cos(a) - 0.68 - 0.12 * u**2), axis=2)

    cut = slice(17, 26)
    body, base = grid("Shoulder", surface(1.04), (0.82, 0.41, 0.27))
    strap, band = grid("Strap", surface(1.085)[:, cut], (0.40, 0.025, 0.07))
    for obj, field in [(body, (0.5 + 0.42 * u) * np.cos(a)**2), (strap, np.zeros_like(band))]:
        chest = obj.vertex_groups.new(name="Chest")
        collar = obj.vertex_groups.new(name="Collar")
        for i, value in enumerate(field.ravel()):
            chest.add([i], 1 - float(value), "REPLACE")
            collar.add([i], float(value), "REPLACE")
        obj.modifiers.new("Skin", "ARMATURE").object = arm
    return dict(kind="strap", object_name=strap.name, guide=body.name, groups=["Chest", "Collar"],
                pairs=np.stack([base[:, cut].ravel(), band.ravel()], axis=1).tolist())


def palm():
    u, z = np.meshgrid(np.linspace(-1, 1, 81), np.linspace(-1, 1, 113))
    pads = 0.09 * np.cos(np.pi * u) + 0.11 * u**2
    echo = 0.06 * np.cos(4 * np.pi * u) * (1 - u**4) * np.exp(-((z - 0.36) / 0.23)**2)
    xyz = np.stack([2.3 + 0.8 * u * (1 - 0.18 * z**2), pads + echo, 0.66 * z], axis=2)
    obj, ids = grid("Palm", xyz, (0.84, 0.42, 0.29))
    volume = dict(kind="palm", object_name=obj.name, sections=ids[31:].tolist(),
                  axis=[0, -1, 0], amount=1, passes=96, feather=16)

    # 細い線を肌の陰影とは別の属性に置く。肌全体を明るくせず、ここだけ薄くできる。
    crease = np.exp(-((z + 0.05 + 0.14 * u + 0.23 * u**2) / 0.022)**2 - (u / 0.62)**6)
    crease += np.exp(-((u + 0.16 + 1.9 * (z + 0.24)**2) / 0.023)**2 - ((z + 0.45) / 0.28)**6)
    mask = obj.data.attributes.new("PalmInk", "FLOAT", "POINT")
    mask.data.foreach_set("value", np.minimum(crease, 1).astype("f").ravel())
    tree = obj.active_material.node_tree
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = mask.name
    mix = tree.nodes.new("ShaderNodeMixRGB")
    color = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"]
    mix.inputs[1].default_value = color.default_value
    mix.inputs[2].default_value = (0.29, 0.048, 0.02, 1)
    tree.links.new(attr.outputs["Fac"], mix.inputs[0])
    tree.links.new(mix.outputs[0], color)
    lines = dict(kind="palm_lines", object_name=obj.name, mask=mask.name, vertices=ids[crease > 1e-6].tolist(), gain=0.22)
    return volume, lines


def main(out, profile):
    if not bpy.app.background or bpy.data.filepath or Path(out).exists() or Path(profile).exists():
        raise ValueError("新しい出力先と空のバックグラウンド起動が必要です")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = [lids(), shoulder(), *palm()]
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 5
    sc.frame_set(5)
    bpy.ops.object.camera_add(location=(0, -8, 1.2))
    cam = sc.camera = bpy.context.object
    cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.type, cam.data.ortho_scale = "ORTHO", 6.9
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = 12, True
    sc.cycles.max_bounces = 2
    sc.render.threads_mode, sc.render.threads = "FIXED", 3
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1152, 352, 100
    sc.world = bpy.data.worlds.new("Studio")
    if sc.world.node_tree is None:
        sc.world.use_nodes = True
    sc.world.node_tree.nodes.get("Background").inputs[0].default_value = (0.022, 0.01, 0.028, 1)
    bpy.ops.object.light_add(type="AREA", location=(-3.5, -4, 4))
    light = bpy.context.object
    light.data.energy, light.data.size = 650, 4
    light.rotation_euler = (-light.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.light_add(type="AREA", location=(3, -5, 0.5))
    fill = bpy.context.object
    fill.data.energy, fill.data.size = 195, 5
    fill.rotation_euler = (-fill.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(out).resolve()), check_existing=False)
    Path(profile).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
