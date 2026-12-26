"""Blender の中で動かす: .blend のキャラや物を、骨・動き・表情の形ごと GLB（glTF 2.0）に書き出し、読み直して元の形と比べる（model.export_glb）。

    blender --background --factory-startup --python glb_export.py -- --blend in.blend --settings settings.json --out-glb out.glb --report report.json

- settings: armatures（書き出すアーマチュアの名前。省くと全部）、objects（物の名前。省くと、選んだアーマチュアで動くメッシュと、アーマチュアを省いたときは
  レンダーに出る全メッシュ）、animation、frames、morphs、apply_modifiers、samples（読み直して比べるコマの数。0 で比べない）、jpeg_quality。
- 書き出しは Blender に入っている glTF の書き出し。動きは、シーンの fps の 1 コマごとの値にして 1 つにまとめる（骨の拘束やドライバーの結果も入る）。
- 読み直しは、空のファイルに GLB を読み込み、選んだコマで、元のメッシュの頂点ごとに、同じ名前のメッシュのいちばん近い頂点までの距離を測る。
**検証**: 合成の人型（骨・動き・形状キー）で、Blender 4.5.15 と 5.2.4 の往復の差を確かめた（docs/model3d/setup.md）。
"""
import argparse
import json
import os
import sys

import numpy as np

if __package__:
    from .rig_names import moved_by
else:  # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rig_names import moved_by

POINTS = 4000                                             # 読み直しで比べる、メッシュごとの頂点の上限


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="glb_export.py")
    for name in ("--blend", "--settings", "--out-glb", "--report"):
        ap.add_argument(name, required=True)
    return ap.parse_args(argv)


def sample_frames(first, last, count):
    """最初と最後を含む、ほぼ等間隔の count 個のコマ（重なりなし）。"""
    return sorted({int(round(v)) for v in np.linspace(first, last, max(count, 1))})


def picked_points(count, limit=POINTS):
    """比べる頂点の番号（多ければ等間隔に間引く）。"""
    return np.arange(count) if count <= limit else np.unique(np.linspace(0, count - 1, limit).astype(int))


def principled(material):
    """glTF に移る塗り（出力の Surface に Principled BSDF が直接つながっているか、ノードを使わない塗り）か。"""
    tree = getattr(material, "node_tree", None)
    if tree is None or not tree.nodes:
        return True
    outputs = [node for node in tree.nodes if node.type == "OUTPUT_MATERIAL"]
    output = next((node for node in outputs if node.is_active_output), outputs[0] if outputs else None)
    links = output.inputs["Surface"].links if output is not None else ()
    return bool(links) and links[0].from_node.type == "BSDF_PRINCIPLED"


def twin_of(name, data, objects):
    """読み直した物のうち、元の物に当たるメッシュ: 同じ名前の物、無ければ、同じメッシュの名前の物（読み込みは、動く物を空の物の子に分けて
    「名前.001」と付け直すことがある）。1 つに決まらなければ None。"""
    same = [o for o in objects if o.name == name] or [o for o in objects if o.data.name == data and (o.parent is None or o.parent.name == name)]
    same = same or [o for o in objects if o.data.name == data]
    return same[0] if len(same) == 1 else None


def _select_export_objects(bpy, scene, layer, settings):
    if abs(scene.unit_settings.scale_length - 1.0) > 1e-9:
        raise SystemExit(f"1 Blender 単位 = 1 m のシーンだけを扱います（scale_length {scene.unit_settings.scale_length}）")
    every = [o for o in scene.objects if o.type == "ARMATURE"]
    names = settings.get("armatures")
    missing = sorted(set(names or []) - {o.name for o in every}) + sorted(n for n in settings.get("objects") or [] if n not in scene.objects)
    if missing:
        raise SystemExit(f"シーンに無い物です: {missing}")
    armatures = every if names is None else [o for o in every if o.name in names]
    if settings.get("objects") is not None:
        objects = [scene.objects[name] for name in settings["objects"]]
    else:
        objects = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and (names is None or any(moved_by(o, arm) for arm in armatures))]
    meshes = [o for o in objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("書き出すメッシュがありません")
    chosen = list(dict.fromkeys(armatures + objects))
    for obj in list(chosen):                              # 置き場所の空の物など、親も一緒に（向きと位置を保つ）
        while obj.parent is not None:
            obj = obj.parent
            if obj not in chosen:
                chosen.append(obj)
    unreachable = sorted(o.name for o in chosen if o.name not in layer.objects)
    if unreachable:
        raise SystemExit(f"今のビューレイヤーに無い物は書き出せません: {unreachable}")
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in layer.objects:
        obj.select_set(False)
    for obj in chosen:
        obj.hide_set(False)
        obj.hide_viewport = obj.hide_select = False
        obj.select_set(True)
        if not obj.select_get():
            raise SystemExit(f"{obj.name} を選べません（隠したコレクションの中など）。見えるコレクションに入れてください")
    return armatures, meshes


def _eval_mesh_world(bpy, obj, picks=None):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    points = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", points)
    evaluated.to_mesh_clear()
    world = np.array(evaluated.matrix_world)
    points = points.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    return points if picks is None else points[picks]


def _count_over_four_bones(meshes, armatures):
    bones = {bone.name for arm in armatures for bone in arm.data.bones}
    heavy = {}
    for obj in meshes:
        groups = {g.index for g in obj.vertex_groups if g.name in bones}
        count = sum(1 for v in obj.data.vertices if sum(1 for g in v.groups if g.group in groups and g.weight > 1e-4) > 4)
        if count:
            heavy[obj.name] = count
    return heavy


def _measure_round_trip(bpy, filepath, fps, first, frames, picks, data_name, before, KDTree):
    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = max(int(round(fps)), 1), max(int(round(fps)), 1) / fps
    old = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=filepath)
    back = [o for o in bpy.data.objects if o not in old and o.type == "MESH"]
    starts = [action.frame_range[0] for action in bpy.data.actions]
    shift = (min(starts) if starts else first) - first
    rows = []
    for name in picks:
        twin = twin_of(name, data_name[name], back)
        if twin is None:
            rows.append({"mesh": name, "missing": True})
            continue
        worst = []
        for frame in frames:
            scene.frame_set(int(np.floor(frame + shift)), subframe=float((frame + shift) % 1))
            points = _eval_mesh_world(bpy, twin)
            tree = KDTree(len(points))
            for index, point in enumerate(points):
                tree.insert(point, index)
            tree.balance()
            worst.append(max(tree.find(point)[2] for point in before[name, frame]) * 1000)
        rows.append({"mesh": name, "points": len(picks[name]), "max_mm": [round(float(v), 4) for v in worst]})
    return {"frames": frames, "meshes": rows}


def main(argv=None):
    import bpy  # Blender の中でだけ使える
    from mathutils.kdtree import KDTree

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    with open(a.settings, encoding="utf-8") as stream:
        settings = json.load(stream)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    scene, layer = bpy.context.scene, bpy.context.view_layer
    armatures, meshes = _select_export_objects(bpy, scene, layer, settings)
    first, last = settings.get("frames") or (scene.frame_start, scene.frame_end)
    scene.frame_start, scene.frame_end = first, last
    fps = scene.render.fps / scene.render.fps_base
    skins = {o.name: [m.name for m in o.modifiers if m.type != "ARMATURE" and m.show_viewport] for o in meshes}
    apply = bool(settings.get("apply_modifiers"))
    keyed = sorted(o.name for o in meshes if o.data.shape_keys is not None)
    if apply and keyed and settings.get("morphs", True):
        raise SystemExit(f"apply_modifiers と形状キー（{keyed}）は一緒に書き出せません。morphs を false にするか、モディファイアを先に当ててください")
    frames = sample_frames(first, last, settings.get("samples", 3)) if settings.get("samples", 3) else []
    if not settings.get("animation", True):
        frames = frames[:1]
    scene.frame_set(first)
    picks = {o.name: picked_points(len(_eval_mesh_world(bpy, o))) for o in meshes}
    data_name = {o.name: o.data.name for o in meshes}     # 読み直しで、物の名前が付け直されたメッシュを探すため
    before = {}
    for frame in frames:
        scene.frame_set(frame)
        for obj in meshes:
            before[obj.name, frame] = _eval_mesh_world(bpy, obj, picks[obj.name])
    scene.frame_set(first)
    wanted = {"filepath": os.path.abspath(a.out_glb), "export_format": "GLB", "use_selection": True, "export_yup": True, "export_apply": apply,
              "export_animations": settings.get("animation", True), "export_animation_mode": "SCENE", "export_anim_scene_split_object": False,
              "export_force_sampling": True, "export_frame_range": True, "export_anim_slide_to_zero": True, "export_negative_frame": "SLIDE",
              "export_morph": settings.get("morphs", True), "export_morph_animation": settings.get("morphs", True), "export_skins": True,
              "export_def_bones": False, "export_all_influences": False, "export_influence_nb": 4, "export_extras": True,
              "export_cameras": False, "export_lights": False, "export_optimize_animation_size": False}
    if settings.get("jpeg_quality"):
        wanted.update({"export_image_format": "JPEG", "export_jpeg_quality": settings["jpeg_quality"]})
    known = {p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
    os.makedirs(os.path.dirname(wanted["filepath"]), exist_ok=True)
    if bpy.ops.export_scene.gltf(**{k: v for k, v in wanted.items() if k in known}) != {"FINISHED"} or not os.path.exists(wanted["filepath"]):
        raise SystemExit("GLB の書き出しに失敗しました")
    heavy = _count_over_four_bones(meshes, armatures)
    flat = sorted({slot.material.name for obj in meshes for slot in obj.material_slots if slot.material and not principled(slot.material)})
    report = {"schema_version": "model3d-glb-export/0.1", "blender": bpy.app.version_string, "armatures": [o.name for o in armatures],
              "meshes": [o.name for o in meshes], "frames": [first, last], "fps": fps, "animation": settings.get("animation", True),
              "ignored_options": sorted(set(wanted) - known), "over_four_bones": heavy, "materials_not_carried": flat,
              "modifiers_not_applied": {} if apply else {k: v for k, v in skins.items() if v}, "round_trip": None}
    if frames:
        report["round_trip"] = _measure_round_trip(bpy, wanted["filepath"], fps, first, frames, picks, data_name, before, KDTree)
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"glb": wanted["filepath"], "bytes": os.path.getsize(wanted["filepath"])}))


if __name__ == "__main__":
    main()
