"""Run only inside Blender. Read or key an existing armature without saving over its file."""

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def matrix(value):
    return np.array([list(row) for row in value])


def pick(name):
    found = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if name is not None:
        found = [o for o in found if o.name == name]
    if len(found) != 1:
        names = sorted(o.name for o in bpy.data.objects if o.type == "ARMATURE")
        raise ValueError(f"name one armature with --armature, the file has {names}")
    rig = found[0]
    scale = rig.matrix_world.to_scale()
    if min(scale) <= 0 or max(scale) - min(scale) > 1e-4 * max(scale):
        raise ValueError(f"the armature object has a non-uniform scale {tuple(scale)}")
    return rig


def check_unit(scene):
    """Positions leave this worker as metres."""
    unit = scene.unit_settings.scale_length
    if abs(unit - 1) > 1e-6:
        raise ValueError(f"one unit of this scene is {unit:g} m, set Unit Scale to 1 and scale the character to metres")


def rest_matrices(rig):
    """World rest of each bone with a pure rotation, so that a scaled object still gives metres."""
    result = []
    for bone in rig.data.bones:
        world = matrix(rig.matrix_world @ bone.matrix_local)
        world[:3, :3] = matrix((rig.matrix_world.to_3x3() @ bone.matrix_local.to_3x3()).normalized())
        result.append(world)
    return np.array(result)


def low_skin(rig, limit=0.25):
    """Vertices in the lowest quarter of the character with their four strongest deform weights."""
    index = {bone.name: i for i, bone in enumerate(rig.data.bones)}
    points, bones, weights = [], [], []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not any(m.type == "ARMATURE" and m.object == rig for m in obj.modifiers):
            continue
        groups = {g.index: index[g.name] for g in obj.vertex_groups if g.name in index}
        for v in obj.data.vertices:
            row = sorted(((g.weight, groups[g.group]) for g in v.groups if g.group in groups), reverse=True)[:4]
            total = sum(w for w, _ in row)
            if total > 0:
                points.append(tuple(obj.matrix_world @ v.co))
                row += [(0.0, -1)] * (4 - len(row))
                weights.append([w / total for w, _ in row])
                bones.append([b for _, b in row])
    points = np.array(points, float).reshape(-1, 3)
    bones, weights = np.array(bones, int).reshape(-1, 4), np.array(weights, float).reshape(-1, 4)
    if len(points):
        low = points[:, 2] < points[:, 2].min() + limit * np.ptp(points[:, 2])
        points, bones, weights = points[low], bones[low], weights[low]
    return dict(skin_points=points, skin_bones=bones, skin_weights=weights)


def probe(rig, out):
    bones = rig.data.bones
    index = {bone.name: i for i, bone in enumerate(bones)}
    np.savez(
        out / "rig.npz",
        names=np.array([b.name for b in bones]),
        parent=np.array([index[b.parent.name] if b.parent else -1 for b in bones]),
        rest=rest_matrices(rig),
        **low_skin(rig),
    )
    return {}


def add_curve(bag, path, index, values):
    curve = bag.fcurves.new(path, index=index)
    curve.keyframe_points.add(len(values))
    coordinates = np.column_stack((np.arange(1, len(values) + 1), values)).astype("f")
    curve.keyframe_points.foreach_set("co", coordinates.ravel())
    for point in curve.keyframe_points:
        point.interpolation = "LINEAR"
    curve.update()


def key(rig, request, out):
    with np.load(request["keys"], allow_pickle=False) as archive:
        data = dict(archive)
    names = data["bones"].tolist()
    count = len(data["quaternions"])
    scene = bpy.context.scene
    limited = sorted(n for n in names if any(not c.mute for c in rig.pose.bones[n].constraints))
    if limited and not request["mute"]:
        raise ValueError(f"mapped bones have constraints: {limited}. Remove them or pass --mute-constraints")
    for name in limited:
        for constraint in rig.pose.bones[name].constraints:
            constraint.mute = True
    # Leave earlier actions in the file, but do not let them add to the new keys.
    animation = rig.animation_data or rig.animation_data_create()
    previous = animation.action.name if animation.action else None
    muted = [t.name for t in animation.nla_tracks if not t.mute]
    for track in animation.nla_tracks:
        track.mute = True
    animation.action = None
    for bone in rig.pose.bones:
        bone.location, bone.scale = (0, 0, 0), (1, 1, 1)
        bone.rotation_quaternion, bone.rotation_euler = (1, 0, 0, 0), (0, 0, 0)
        bone.rotation_axis_angle = (0, 0, 1, 0)
    action = bpy.data.actions.new("Terpsichore")
    slot = action.slots.new("OBJECT", rig.name)
    animation.action, animation.action_slot = action, slot
    bag = action.layers.new("Motion").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    for i, name in enumerate(names):
        bone = rig.pose.bones[name]
        bone.rotation_mode = "QUATERNION"
        quats = data["quaternions"][:, i]
        flips = np.sum(quats[:-1] * quats[1:], axis=1) < 0
        quats = quats * np.r_[1.0, np.cumprod(np.where(flips, -1.0, 1.0))][:, None]
        for j in range(4):
            add_curve(bag, bone.path_from_id("rotation_quaternion"), j, quats[:, j])
    hips = rig.pose.bones[request["hips"]]
    if hips.bone.use_connect:
        raise ValueError("the hips bone is connected to its parent and cannot move")
    axes = matrix(rig.matrix_world.to_3x3() @ hips.bone.matrix_local.to_3x3())
    offset = data["hips"] @ np.linalg.inv(axes).T
    for j in range(3):
        add_curve(bag, hips.path_from_id("location"), j, offset[:, j])
    numerator, denominator = map(int, data["fps"])
    scene.frame_start, scene.frame_end = 1, count
    scene.render.fps = round(numerator / denominator)
    scene.render.fps_base = scene.render.fps * denominator / numerator
    scene.frame_set(1)
    saved = out / "actor.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(saved), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(saved), load_ui=False, use_scripts=False)
    rig = pick(request["armature"])
    scene = bpy.context.scene
    values = np.empty((count, len(names), 4, 4))
    for frame in range(count):
        scene.frame_set(frame + 1)
        view = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        for i, name in enumerate(names):
            world = view.matrix_world @ view.pose.bones[name].matrix
            values[frame, i] = matrix(world)
            values[frame, i, :3, :3] = matrix(world.to_3x3().normalized())
    np.savez_compressed(out / "evaluated.npz", matrices=values)
    return {"previous_action": previous, "muted_tracks": muted, "muted_constraints": limited}


def part_vertices(obj, part):
    """Vertices whose weight on the named bones reaches the limit. None selects the whole object."""
    if "bones" not in part:
        return None
    groups = {g.index for g in obj.vertex_groups if g.name in part["bones"]}
    if len(groups) != len(part["bones"]):
        raise ValueError(f"{obj.name} lacks a vertex group of {part['bones']}")
    limit = part.get("min_weight", 0.5)
    return {
        v.index for v in obj.data.vertices if sum(g.weight for g in v.groups if g.group in groups) >= limit
    }


# Settings that Blender keeps once for the viewport and once for the render.
DETAIL = {
    "SUBSURF": ("levels", "render_levels"),
    "MULTIRES": ("levels", "render_levels"),
    "SCREW": ("steps", "render_steps"),
    "OCEAN": ("viewport_resolution", "resolution"),
}


def render_settings(modifier):
    """The viewport settings of a modifier with the values the render uses."""
    wanted = {"show_viewport": modifier.show_render}
    if modifier.type in DETAIL:
        shown, drawn = DETAIL[modifier.type]
        wanted[shown] = getattr(modifier, drawn)
        if modifier.type == "MULTIRES":
            wanted[shown] = min(wanted[shown], modifier.total_levels)
    return wanted


def match_render(scene):
    """Evaluate what the render draws. The clothes may follow other objects, so every object is matched."""
    render, changed = scene.render, []
    if render.use_simplify and render.simplify_subdivision != render.simplify_subdivision_render:
        render.simplify_subdivision = render.simplify_subdivision_render
        changed.append("simplify")
    for obj in scene.objects:
        for modifier in obj.modifiers:
            wrong = {k: v for k, v in render_settings(modifier).items() if getattr(modifier, k) != v}
            for key, value in wrong.items():
                setattr(modifier, key, value)
            if wrong:
                changed.append(f"{obj.name}/{modifier.name}")
    return changed


def asks_viewport(tree, seen):
    """Whether geometry nodes choose their result by Is Viewport."""
    if tree is None or tree.name in seen:
        return False
    seen.add(tree.name)
    return any(n.bl_idname == "GeometryNodeIsViewport" or asks_viewport(getattr(n, "node_tree", None), seen) for n in tree.nodes)


def check_drawn(name, obj, view, present, frame):
    if obj.name not in present:
        raise ValueError(f"{name}: {obj.name} is hidden in the viewport at frame {frame}, show it so that Blender deforms it")
    for modifier in view.modifiers:
        if any(getattr(modifier, k) != v for k, v in render_settings(modifier).items()):
            raise ValueError(f"{name}: {obj.name}/{modifier.name} differs between viewport and render at frame {frame}")
        if modifier.type == "NODES" and modifier.show_render and asks_viewport(modifier.node_group, set()):
            raise ValueError(f"{name}: {obj.name}/{modifier.name} uses Is Viewport, its rendered shape cannot be read")


def surfaces(request, out):
    """Evaluated world-space vertices of the named parts at every frame, with one fixed set of triangles."""
    scene = bpy.context.scene
    parts = request["parts"]
    objects = {}
    for name, part in parts.items():
        obj = scene.objects.get(part["object"])
        if obj is None or obj.type != "MESH":
            raise ValueError(f"{name}: no mesh object {part['object']}")
        objects[name] = obj
    matched = match_render(scene)
    topology, chosen, corners, split, start = {}, {}, {}, {}, 0
    values = None
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        present = {i.object.original.name for i in graph.object_instances if not i.is_instance}
        rows = []
        for name, obj in objects.items():
            view = obj.evaluated_get(graph)
            check_drawn(name, obj, view, present, frame)
            mesh = view.to_mesh()
            points = np.empty(len(mesh.vertices) * 3)
            mesh.vertices.foreach_get("co", points)
            points = points.reshape(-1, 3)
            corner, sizes = np.empty(len(mesh.loops), int), np.empty(len(mesh.polygons), int)
            mesh.loops.foreach_get("vertex_index", corner)
            mesh.polygons.foreach_get("loop_total", sizes)
            mesh.calc_loop_triangles()
            faces = np.empty(len(mesh.loop_triangles) * 3, int)
            mesh.loop_triangles.foreach_get("vertices", faces)
            faces = faces.reshape(-1, 3)
            if name not in chosen:
                used = np.ones(len(faces), bool)
                keep = part_vertices(obj, parts[name])
                if keep is not None:
                    if len(points) != len(obj.data.vertices):
                        raise ValueError(f"{name}: a modifier changes the vertices, select a whole object instead")
                    used = np.isin(faces, sorted(keep)).all(axis=1)
                if not used.any():
                    raise ValueError(f"{name}: no triangles selected")
                chosen[name], local = np.unique(faces[used], return_inverse=True)
                topology[name] = local.reshape(-1, 3) + start
                corners[name] = len(points), corner, sizes
                split[name] = used, faces[used]
                start += len(chosen[name])
            if len(points) != corners[name][0]:
                raise ValueError(f"{name}: the number of vertices changes at frame {frame}")
            if not all(map(np.array_equal, corners[name][1:], (corner, sizes))):
                raise ValueError(f"{name}: the faces change at frame {frame}, one fixed set of triangles is needed")
            used, first = split[name]
            if not np.array_equal(faces[used], first):
                raise ValueError(
                    f"{name}: Blender splits a bent face another way at frame {frame}, "
                    "triangulate the mesh before rendering (Triangulate modifier, Fixed)"
                )
            world = matrix(view.matrix_world)
            rows.append(points[chosen[name]] @ world[:3, :3].T + world[:3, 3])
            view.to_mesh_clear()
        row = np.concatenate(rows).astype("f")
        if values is None:
            shape = (scene.frame_end - scene.frame_start + 1, *row.shape)
            values = np.lib.format.open_memmap(out / "vertices.npy", mode="w+", dtype="f", shape=shape)
        values[frame - scene.frame_start] = row
    if values is None:
        raise ValueError("the scene has no frames")
    values.flush()
    np.savez(out / "parts.npz", **topology)
    triangles = {name: len(faces) for name, faces in topology.items()}
    return {"triangles": triangles, "vertices": start, "matched_to_render": matched}


def main():
    request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text("utf8"))
    out = Path(sys.argv[-1])
    blend = Path(request["blend"])
    with blend.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != request["sha256"]:
            raise ValueError("input hash mismatch")
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    check_unit(bpy.context.scene)
    result = {"blender": bpy.app.version_string}
    if request["mode"] == "surfaces":
        result.update(surfaces(request, out))
    else:
        rig = pick(request["armature"])
        result["armature"] = rig.name
        result.update(probe(rig, out) if request["mode"] == "probe" else key(rig, request, out))
    (out / "scene.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
