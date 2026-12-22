"""Blender の中で動かす: Blender の標準の機能で、メッシュの uv を作る・面を作り直す・骨に自動のウェイトを付ける
（mesh.unwrap・mesh.remesh・model.auto_rig）。

    blender --background --factory-startup --python mesh_tools.py -- --mesh in.npz --settings settings.json --out out.npz [--out-blend rig.blend]

in.npz: co (N,3)、loops・starts（面の角の頂点の番号と、面ごとの始まり）。settings の task:
- unwrap: Smart UV Project。out は uv（面の角ごと）。
- remesh: voxel（ボクセルで包み直す）・decimate（間引く）・quads（QuadriFlow）。out は co・loops・starts。
- weights: 骨 bones [{name, parent, head, tail}] を作り、自動のウェイト（熱の広がり）を付ける。out は weights (N, 骨の数)。
- blend: 骨と、決めたウェイト（settings の weights の npz。uv があれば uv も）と、面の部品 parts（材質の区分）を持つ .blend を --out-blend に書く。長さは scale で m に直す。
**検証**: Blender 4.5.15 と 5.2.4 で合成のメッシュを通した（docs/model3d/mesh.md・character.md）。
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="mesh_tools.py")
    for name in ("--mesh", "--settings", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--out-blend")
    return ap.parse_args(argv)


def faces_of(loops, starts):
    """角の並びと始まり → 面ごとの頂点の番号の並び。"""
    ends = [*starts[1:].tolist(), len(loops)]
    return [loops[a:b].tolist() for a, b in zip(starts.tolist(), ends, strict=True)]


def build_armature(bpy, bones, scale=1.0):
    """骨の並びからアーマチュアの物を作る（オブジェクトモードで終わる）。"""
    armature = bpy.data.objects.new("Armature", bpy.data.armatures.new("Armature"))
    bpy.context.scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for row in bones:
        bone = armature.data.edit_bones.new(row["name"])
        bone.head, bone.tail = [v * scale for v in row["head"]], [v * scale for v in row["tail"]]
        if row["parent"]:
            bone.parent = armature.data.edit_bones[row["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    return armature


def write_rig(bpy, obj, settings):
    """決めたウェイト・uv・部品の材質を物に付け、アーマチュアで動くようにする。"""
    mesh, scale = obj.data, settings["scale"]
    with np.load(settings["weights"], allow_pickle=False) as data:
        weights, uv = data["weights"], data["uv"] if "uv" in data.files else None
    mesh.transform(((scale, 0, 0, 0), (0, scale, 0, 0), (0, 0, scale, 0), (0, 0, 0, 1)))
    if uv is not None:
        corner = np.zeros(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", corner)
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[corner].ravel())
    for name, faces in settings["parts"].items():
        mesh.materials.append(bpy.data.materials.new(name))
        for face in faces:
            mesh.polygons[face].material_index = len(mesh.materials) - 1
    armature = build_armature(bpy, settings["bones"], scale)
    for k, row in enumerate(settings["bones"]):
        group = obj.vertex_groups.new(name=row["name"])
        for vertex in np.flatnonzero(weights[:, k] > 0).tolist():
            group.add([vertex], float(weights[vertex, k]), "REPLACE")
    obj.modifiers.new("Armature", "ARMATURE").object = armature
    obj.parent = armature


def main(argv=None):
    import bpy  # Blender の中でだけ使える

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    with open(a.settings, encoding="utf-8") as stream:
        settings = json.load(stream)
    with np.load(a.mesh, allow_pickle=False) as data:
        points, faces = data["co"], faces_of(data["loops"], data["starts"])
    for obj in list(bpy.data.objects):                    # read_factory_settings は Add-on を外すので、物を消して空にする
        bpy.data.objects.remove(obj, do_unlink=True)
    mesh = bpy.data.meshes.new(settings.get("name", "mesh"))
    mesh.from_pydata(points.tolist(), [], faces)
    mesh.update()
    if len(mesh.vertices) != len(points) or len(mesh.polygons) != len(faces):
        raise SystemExit("メッシュを Blender に渡せませんでした（重なった面など）")
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    task, out = settings["task"], {}
    if task == "unwrap":
        mesh.uv_layers.new(name="UVMap")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(settings["angle_deg"]), island_margin=settings["margin"], area_weight=settings["area_weight"],
                                 correct_aspect=False, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        uv = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers.active.data.foreach_get("uv", uv)
        out["uv"] = uv.reshape(-1, 2)
    elif task == "remesh":
        if settings["method"] == "quads":
            result = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=settings["target_faces"], seed=0, use_mesh_symmetry=False)
            if result != {"FINISHED"}:
                raise SystemExit(f"QuadriFlow が終わりませんでした: {result}（閉じて向きのそろったメッシュが要ります。先に voxel で包み直してください）")
        else:
            modifier = obj.modifiers.new("remesh", "REMESH" if settings["method"] == "voxel" else "DECIMATE")
            if settings["method"] == "voxel":
                modifier.mode, modifier.voxel_size, modifier.adaptivity = "VOXEL", settings["voxel"], 0.0
            else:
                modifier.ratio = settings["ratio"]
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        mesh = obj.data
        if not len(mesh.polygons):
            raise SystemExit("作り直した面がありません（voxel が大きすぎるか、メッシュが薄すぎます）")
        co, loops, starts = np.zeros(len(mesh.vertices) * 3), np.zeros(len(mesh.loops), np.int32), np.zeros(len(mesh.polygons), np.int32)
        mesh.vertices.foreach_get("co", co)
        mesh.loops.foreach_get("vertex_index", loops)
        mesh.polygons.foreach_get("loop_start", starts)
        out.update(co=co.reshape(-1, 3), loops=loops, starts=starts)
    elif task == "blend":
        write_rig(bpy, obj, settings)
    else:
        armature = build_armature(bpy, settings["bones"])
        obj.select_set(True)
        armature.select_set(True)
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        names = [row["name"] for row in settings["bones"]]
        weights = np.zeros((len(points), len(names)))
        column = {group.index: names.index(group.name) for group in obj.vertex_groups if group.name in names}
        for vertex in mesh.vertices:
            for item in vertex.groups:
                if item.group in column:
                    weights[vertex.index, column[item.group]] = item.weight
        out["weights"] = weights
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as stream:
        np.savez(stream, **out)
    if a.out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out_blend), check_existing=False)
    print(json.dumps({"task": task, "blender": bpy.app.version_string}))


if __name__ == "__main__":
    main()
