"""Executed only by the explicitly selected Blender background process."""

import json
import math
import sys
from pathlib import Path

import bpy  # ty: ignore[import-not-found]  # provided by Blender
import numpy as np
from mathutils import Matrix, Vector  # ty: ignore[import-not-found]  # provided by Blender


def set_review_pose(scene, settings):
    """Pose a static avatar for inspection without adding test motion to its GLB."""
    rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
    index = settings["frame"]
    scene.frame_start = 0
    scene.frame_set(index)
    if settings["animated"]:
        return
    with np.load(Path(settings["take"]) / "poses.npz", allow_pickle=False) as source:
        frame = source["matrices"][index]
    skin = {name: Matrix(m) for name, m in zip(settings["bones"], frame, strict=True)}
    for name, transform in skin.items():
        pose = rig.pose.bones[name]
        parent = skin[pose.parent.name] if pose.parent else Matrix.Identity(4)
        rest = rig.matrix_world @ pose.bone.matrix_local
        pose.matrix_basis = rest.inverted() @ parent.inverted() @ transform @ rest
    bpy.context.view_layer.update()


def scene_from_glb(take, settings, output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    numerator, denominator = settings["fps"]
    scene.render.fps = round(numerator / denominator)
    scene.render.fps_base = scene.render.fps * denominator / numerator
    if "FINISHED" not in bpy.ops.import_scene.gltf(
        filepath=str(take / "model.glb"), merge_vertices=False, bone_heuristic="BLENDER", import_pack_images=True
    ):
        raise RuntimeError("GLB import failed")
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = settings["size"]
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 16
    camera = bpy.data.cameras.new("Review")
    ob = bpy.data.objects.new("Review", camera)
    scene.collection.objects.link(ob)
    camera.type = "ORTHO"
    camera.ortho_scale = settings["span_m"]
    ob.location = settings["position"]
    ob.rotation_euler = (math.pi / 2, 0, 0)
    scene.camera = ob
    # glTF multiplies the atlas with COLOR_0. Mark its base texture explicitly for
    # look.lit's image selection, including Blender versions that rename the nodes.
    for material in bpy.data.materials:
        if not material.node_tree:
            continue
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE":
                node.name = "DaedalusBaseColor"
                if material.name in settings["matcaps"]:
                    node.image = bpy.data.images.load(settings["matcaps"][material.name])
                    node.extension = "EXTEND"
    # Preserve the vertex attribute expected by model3d look.toon.
    for name in settings["parts"]:
        obj = bpy.data.objects[name]
        attrs = obj.data.attributes
        line = attrs.get("_LINE_WIDTH") or attrs.get("_line_width")
        if line is None:
            raise RuntimeError(f"missing line attribute {name}: {list(attrs.keys())}")
        line.name = "line"
    if not settings["look"]:
        sun = bpy.data.lights.new("Review sunlight", "SUN")
        sun.energy = 2.4
        light = bpy.data.objects.new(sun.name, sun)
        scene.collection.objects.link(light)
        light.rotation_euler = Vector([0.35, 0.78, -0.56]).to_track_quat("-Z", "Y").to_euler()
        world = bpy.data.worlds.new("Review world")
        world.color = (0.28, 0.28, 0.28)
        scene.world = world
    for img in bpy.data.images:
        if img.type == "IMAGE" and img.has_data and not img.packed_file:
            img.pack()
    if settings["animated"]:
        with np.load(take / "poses.npz", allow_pickle=False) as track:
            scene.frame_start = 0
            scene.frame_end = len(track["matrices"]) - 1
            snap_samples(scene.frame_end + 1)
    scene.frame_set(scene.frame_start)
    bpy.ops.wm.save_as_mainfile(filepath=str(output), check_existing=False)


def snap_samples(count):
    """Each exported channel is dense. Restore its exact integer sample clock.

    Some glTF importers multiply by fps_base when converting seconds to frames.
    Rounding the resulting frame numbers would accumulate errors on longer takes.
    """
    if not bpy.data.actions:
        raise ValueError("missing GLB animation")
    for action in bpy.data.actions:
        if hasattr(action, "layers"):
            curves = (
                c
                for layer in action.layers
                for strip in layer.strips
                for bag in strip.channelbags
                for c in bag.fcurves
            )
        else:
            curves = iter(action.fcurves)
        for curve in curves:
            keys = curve.keyframe_points
            if len(keys) != count:
                raise ValueError(f"expected {count} dense animation samples, got {len(keys)}")
            co = np.empty(2 * count, dtype=np.float32)
            keys.foreach_get("co", co)
            co[::2] = np.arange(count)
            keys.foreach_set("co", co)
            curve.update()
    for obj in bpy.context.scene.objects:
        if obj.animation_data:
            for track in obj.animation_data.nla_tracks:
                for strip in track.strips:
                    strip.frame_start = 0
                    strip.action_frame_start = 0
                    strip.action_frame_end = max(1, count - 1)
                    strip.frame_end = max(1, count - 1)


def mask_material(material, image, cutoff):
    """Preserve glTF MASK through a model3d material replacement, including outline copies."""
    if material.get("daedalus_mask") is not None:
        return
    tree = material.node_tree
    out = next(node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output)
    surface = out.inputs["Surface"]
    shader = surface.links[0].from_socket
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.extension = "EXTEND"
    tex.name = "Daedalus cutout"
    gate = tree.nodes.new("ShaderNodeMath")
    gate.operation = "LESS_THAN"
    gate.inputs[1].default_value = cutoff
    tree.links.new(tex.outputs["Alpha"], gate.inputs[0])
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(gate.outputs[0], mix.inputs[0])
    tree.links.new(shader, mix.inputs[1])
    tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], surface)
    material["daedalus_mask"] = cutoff


def restore_masks(directory, cutouts):
    if not cutouts:
        return
    lit = json.loads((directory / "lit.json").read_text("utf8"))
    copies = {entry["mesh"]: entry["copy"] for entry in lit.get("over", [])}
    hulls = {obj.get("model3d_outline"): obj for obj in bpy.context.scene.objects if obj.get("model3d_outline")}
    for name, cutoff in cutouts.items():
        obj = bpy.data.objects[name]
        tex = next(n for n in obj.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
        image = tex.image
        for mesh in (obj, hulls.get(name), bpy.data.objects.get(copies.get(name, ""))):
            if mesh:
                mask_material(mesh.active_material, image, cutoff)


def animation_error(scene, rig, settings):
    """Read actual evaluated world transforms after the final .blend has been reopened."""
    frame = settings["frame"]
    if not settings["animated"] and frame is None:
        return [], 0.0, 0.0
    with np.load(Path(settings["take"]) / "poses.npz", allow_pickle=False) as source:
        track = source["matrices"]
    samples = {0, len(track) // 3, len(track) // 2, len(track) - 1} if settings["animated"] else set()
    if frame is not None:
        samples.add(frame)
    position, angular = 0.0, 0.0
    rest = np.asarray(settings["rest"])
    rig.data.pose_position = "POSE"
    for i in sorted(samples):
        scene.frame_set(i)
        world = rig.matrix_world
        observed = np.array(
            [
                world @ rig.pose.bones[n].matrix @ rig.data.bones[n].matrix_local.inverted() @ world.inverted()
                for n in settings["bones"]
            ]
        )
        diff = observed - track[i]
        delta = np.einsum("ijk,ik->ij", diff[:, :3, :3], rest) + diff[:, :3, 3]
        position = max(position, float(np.linalg.norm(delta, axis=1).max()) * 1000)
        angular = max(angular, float(np.abs(diff[:, :3, :3]).max()))
    return sorted(samples), position, angular


def inspect_render(blend, settings, directory):
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    if settings["look"]:
        restore_masks(directory, settings["cutouts"])
    if settings["frame"] is not None:
        set_review_pose(bpy.context.scene, settings)
    final = directory / "model.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(final), check_existing=False)
    bpy.ops.wm.open_mainfile(filepath=str(final), load_ui=False)
    scene = bpy.context.scene
    rigs = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    if len(rigs) != 1:
        raise ValueError(f"expected one armature, got {len(rigs)}")
    rig = rigs[0]
    samples, pose_error, rotation_error = animation_error(scene, rig, settings)
    if settings["frame"] is None:
        rig.data.pose_position = "REST"
    else:
        scene.frame_set(settings["frame"])
    bone_names = [bone.name for bone in rig.data.bones]
    missing = set(settings["bones"]) - set(bone_names)
    if missing:
        raise ValueError(f"missing bones {sorted(missing)}")
    heads = np.array([tuple(rig.matrix_world @ rig.data.bones[name].head_local) for name in settings["bones"]])
    error = float(np.linalg.norm(heads - np.array(settings["rest"]), axis=1).max() * 1000)
    meshes = [bpy.data.objects[name] for name in settings["parts"]]
    index = {name: i for i, name in enumerate(settings["bones"])}
    weights = []
    vertices = []
    for mesh in meshes:
        joints = [index.get(group.name) for group in mesh.vertex_groups]
        for vertex in mesh.data.vertices:
            vertices.append(tuple(mesh.matrix_world @ vertex.co))
            dense = np.zeros(len(index))
            for group in vertex.groups:
                if joints[group.group] is not None:
                    dense[joints[group.group]] = group.weight
            weights.append(dense)
    with np.load(Path(settings["take"]) / "model.npz", allow_pickle=False) as original:
        expected = np.zeros_like(weights)
        np.add.at(
            expected,
            (np.arange(len(expected))[:, None], original["joints"]),
            original["weights"] / settings["levels"],
        )
        weight_error = float(np.max(np.abs(expected - np.asarray(weights))))
        vertex_error = float(np.linalg.norm(original["vertices"] - vertices, axis=1).max() * 1000)
    report = dict(
        blender=bpy.app.version_string,
        parts=len(meshes),
        bones=len(bone_names),
        max_rest_mm=error,
        max_vertex_mm=vertex_error,
        max_weight_error=weight_error,
        sampled_frames=samples,
        max_pose_mm=pose_error,
        max_pose_rotation_error=rotation_error,
        cutout_parts=sum(mesh.active_material.get("daedalus_mask") is not None for mesh in meshes),
        triangles=sum(len(m.data.polygons) for m in meshes),
        vertices=sum(len(m.data.vertices) for m in meshes),
        skinned=sum(1 for m in meshes if m.find_armature() == rig),
        line_attributes=sum("line" in m.data.attributes for m in meshes),
    )
    print(report, flush=True)
    (directory / "structure.json").write_text(json.dumps(report), encoding="utf-8")
    review = bpy.data.objects["Review"]
    scene.camera = review
    for view, params in settings["cameras"].items():
        scene.render.resolution_x, scene.render.resolution_y = params["size"]
        review.location = params["position"]
        review.rotation_euler = (math.pi / 2, 0, params["yaw"])
        review.data.ortho_scale = params["span_m"]
        name = "eevee.png" if view == "front" else f"eevee_{view}.png"
        scene.render.filepath = str(directory / name)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    mode, source, settings_path, dest = sys.argv[sys.argv.index("--") + 1 :]
    config = json.loads(Path(settings_path).read_text("utf-8"))
    if mode == "import":
        scene_from_glb(Path(source), config, Path(dest))
    elif mode == "render":
        inspect_render(Path(source), config, Path(dest))
    else:
        raise ValueError(mode)
