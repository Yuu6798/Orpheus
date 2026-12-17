"""Run only inside Blender 5.2 in a new, empty background session."""

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix


def add_curve(bag, path, index, values):
    curve = bag.fcurves.new(path, index=index)
    curve.keyframe_points.add(len(values))
    coordinates = np.column_stack((np.arange(1, len(values) + 1), values)).astype("f")
    curve.keyframe_points.foreach_set("co", coordinates.ravel())
    for point in curve.keyframe_points:
        point.interpolation = "LINEAR"
    curve.update()


def build(data, digest):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    numerator, denominator = map(int, data["fps"])
    scene.frame_start = 1
    scene.frame_end = len(data["points"])
    scene.render.fps = round(numerator / denominator)
    scene.render.fps_base = scene.render.fps * denominator / numerator
    scene["terpsichore_fps"] = f"{numerator}/{denominator}"
    scene["motion_sha256"] = digest
    scene.sync_mode = "FRAME_DROP"

    names = data["names"].tolist()
    rest = data["rest"]
    parents = data["parent"]
    bones = bpy.data.armatures.new("Terpsichore")
    actor = bpy.data.objects.new("Dancer", bones)
    scene.collection.objects.link(actor)
    bpy.context.view_layer.objects.active = actor
    actor.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for i, name in enumerate(names):
        bone = bones.edit_bones.new(name)
        bone.head = rest[i]
        bone.tail = rest[i] + data["tips"][i]
        if parents[i] >= 0:
            bone.parent = bones.edit_bones[names[parents[i]]]
    bpy.ops.object.mode_set(mode="OBJECT")
    groups = {k: bones.collections.new(k) for k in ("Torso", "Left", "Right", "Fingers")}
    action = bpy.data.actions.new("Terpsichore")
    slot = action.slots.new("OBJECT", actor.name)
    animation = actor.animation_data_create()
    animation.action = action
    animation.action_slot = slot
    layer = action.layers.new("Motion")
    bag = layer.strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    rotation = data["rotations"]
    for i, name in enumerate(names):
        bone = bones.bones[name]
        group = "Left" if name.endswith(".L") else "Right" if name.endswith(".R") else "Torso"
        if name.startswith(("Thumb", "Index", "Middle", "Ring", "Little")):
            group = "Fingers"
        groups[group].assign(bone)
        bone.color.palette = "THEME04" if name.endswith(".L") else "THEME01" if name.endswith(".R") else "THEME09"
        basis = np.array(bone.matrix_local.to_3x3())
        pose = actor.pose.bones[name]
        pose.rotation_mode = "QUATERNION"
        local = rotation[:, i]
        if parents[i] < 0:
            translation = (data["points"][:, i] - rest[i]) @ basis
            for j in range(3):
                add_curve(bag, pose.path_from_id("location"), j, translation[:, j])
        else:
            local = rotation[:, parents[i]].transpose(0, 2, 1) @ local
        quats = np.array([list(Matrix(r.tolist()).to_quaternion()) for r in basis.T @ local @ basis])
        # Choose continuous signs for the editable quaternion curves.
        antipodes = np.sum(quats[:-1] * quats[1:], axis=1) < 0
        quats[1:] *= np.cumprod(np.where(antipodes, -1.0, 1.0))[:, None]
        for j in range(4):
            add_curve(bag, pose.path_from_id("rotation_quaternion"), j, quats[:, j])
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active.region_3d
            view.view_distance = 3.2
            view.view_location = (0.0, 0.0, 0.9)
            view.view_rotation = Euler((1.48, 0, 0.08)).to_quaternion()
            view.view_perspective = "ORTHO"
    scene.frame_set(1)


def evaluate(out, names, digest):
    bpy.ops.wm.open_mainfile(filepath=str(out / "actor.blend"), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    actor = scene.objects["Dancer"]
    if scene["motion_sha256"] != digest or scene.frame_start != 1:
        raise ValueError("the saved scene differs from the requested take")
    shape = (scene.frame_end, len(names), 3)
    heads, tails = np.empty(shape), np.empty(shape)
    poses = np.empty((*shape, 3))
    inverse = np.stack([np.array(actor.data.bones[b].matrix_local.to_3x3().inverted()) for b in names])
    for frame in range(scene.frame_end):
        scene.frame_set(frame + 1)
        obj = actor.evaluated_get(bpy.context.evaluated_depsgraph_get())
        world = obj.matrix_world
        for i, name in enumerate(names):
            bone = obj.pose.bones[name]
            heads[frame, i] = world @ bone.head
            tails[frame, i] = world @ bone.tail
            poses[frame, i] = np.array((world @ bone.matrix).to_3x3()) @ inverse[i]
    np.savez_compressed(out / "evaluated.npz", points=heads, tips_world=tails, rotations=poses)
    stats = {
        "blender": bpy.app.version_string,
        "frames": scene.frame_end,
        "fps": scene.render.fps / scene.render.fps_base,
    }
    (out / "scene.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


def main():
    path, directory, digest = sys.argv[sys.argv.index("--") + 1 :]
    out = Path(directory)
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("input hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    build(data, digest)
    saved = out / "actor.blend"
    if saved.exists():
        raise FileExistsError(saved)
    bpy.ops.wm.save_as_mainfile(filepath=str(saved), compress=True)
    evaluate(out, data["names"].tolist(), digest)


if __name__ == "__main__":
    main()
