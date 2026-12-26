"""Blender の中で動かす: 口形の重み（mv lipsync の weights.json）を、形状キーの動きにする（motion.lipsync）。

    blender --background --factory-startup [--python-expr <VRM Add-on を有効にする前置き>] \
        --python lipsync_keys.py -- --blend in.blend --settings settings.json --out-blend out.blend --report report.json

settings: values（{口形 A/I/U/E/O/M: コマごとの重み}。始まりはシーンの start_frame。合計が 1 を超えないよう直したもの）、start_frame、armature、
shapes（{口形: {形状キー: 重み}}。省くと VRM の表情 aa・ih・ou・ee・oh の割り当てを読む）、objects、replace。
**検証**: 合成の VRM で、Blender 5.2.4 の全部のコマの形状キーの値を計算と比べた（docs/model3d/expression.md）。
"""
import argparse
import json
import os
import sys

import numpy as np

if __package__:
    from .rig_names import moved_by, pick_armature
else:  # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rig_names import moved_by, pick_armature

VISEMES = {"A": "aa", "I": "ih", "U": "ou", "E": "ee", "O": "oh"}


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="lipsync_keys.py")
    for name in ("--blend", "--settings", "--out-blend", "--report"):
        ap.add_argument(name, required=True)
    return ap.parse_args(argv)


def tracks(values, binds):
    """物体と形状キーごとの、コマごとの値 {(物体, キー): 配列}。binds は {口形: [(物体, キー, 重み)]}。口形の重みとの積の和（VRM の表情と同じ足し方）。"""
    out = {}
    for mouth, rows in binds.items():
        for obj, key, weight in rows:
            out[obj, key] = out.get((obj, key), 0.0) + np.asarray(values[mouth], dtype=float) * weight
    return {name: np.clip(value, 0.0, 1.0) for name, value in out.items()}


def curves_of(data):
    """この動き（animation_data）が使う F カーブの入れ物の並び（層つきのアクションは channelbag、古い形式はアクションそのもの）。

    層つきのアクションは、ほかの物の動きも別の枠（slot）に持てる。割り当ててある枠の分だけを返す。"""
    action = data.action
    if action is None:
        return []
    if getattr(action, "layers", None):
        slot = data.action_slot
        return [bag for layer in action.layers for strip in layer.strips for bag in getattr(strip, "channelbags", [])
                if slot is not None and bag.slot_handle == slot.handle]
    return [action] if hasattr(action, "fcurves") else []


def _resolve_lipsync_binds(scene, armature, shapes, settings):
    binds, unbound = {}, []
    if shapes is None:
        extension = getattr(armature.data, "vrm_addon_extension", None)
        if extension is None:
            raise SystemExit("VRM Add-on の設定がありません（Add-on を有効にして起動するか、shapes で形状キーを名指ししてください）")
        preset = extension.vrm1.expressions.preset
        for mouth, name in VISEMES.items():
            rows = [(bind.node.mesh_object_name, bind.index, float(bind.weight)) for bind in getattr(preset, name).morph_target_binds]
            binds[mouth] = [row for row in rows if row[0] and row[1]]
            if not binds[mouth]:
                unbound.append(name)
    else:
        meshes = [o for o in scene.objects if o.type == "MESH" and o.data.shape_keys is not None and
                  (o.name in settings["objects"] if settings.get("objects") else armature is None or moved_by(o, armature))]
        for mouth, keys in shapes.items():
            binds[mouth] = [(o.name, key, weight) for key, weight in keys.items() for o in meshes if key in o.data.shape_keys.key_blocks]
            missing = sorted(set(keys) - {row[1] for row in binds[mouth]})
            if missing:
                raise SystemExit(f"{mouth} の形状キーがどのメッシュにもありません: {missing}")
    if not any(binds.values()):
        raise SystemExit("口の形の割り当てがありません（vrm.expressions で aa・ih・ou・ee・oh に割り当てるか、shapes を渡してください）")
    return binds, unbound


def _check_and_clear_curves(bpy, values, replace):
    taken = {}
    for name, key in values:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH" or obj.data.shape_keys is None or key not in obj.data.shape_keys.key_blocks:
            raise SystemExit(f"割り当ての形状キーがありません: {name} の {key}")
        block = obj.data.shape_keys.key_blocks[key]
        if block.mute:
            raise SystemExit(f"{name} の形状キー {key} は止めて（mute）あります")
        data = obj.data.shape_keys.animation_data
        path = block.path_from_id("value")
        if data is not None and any(curve.data_path == path for curve in data.drivers):
            raise SystemExit(f"{name} の形状キー {key} はドライバーが動かしています。ドライバーを外してから使ってください")
        found = [(bag, curve) for bag in curves_of(data) for curve in bag.fcurves if curve.data_path == path] if data is not None else []
        if found:
            taken[name, key] = found
        if data is not None and len(data.nla_tracks):
            raise SystemExit(f"{name} の形状キーの動きが NLA の層にあります。1 つのアクションに焼いてから使ってください")
    if taken and not replace:
        raise SystemExit(f"もう動きのある形状キーです（replace を true にすると置き換えます）: {sorted(f'{o}:{k}' for o, k in taken)}")
    cleared = set()
    for (name, key), rows in taken.items():
        slot = (bpy.data.objects[name].data.shape_keys.name, key)         # 同じメッシュを使う物は、動きも 1 つ。2 度は消せない
        if slot in cleared:
            continue
        cleared.add(slot)
        for bag, curve in rows:
            bag.fcurves.remove(curve)
    return taken


def main(argv=None):
    import bpy  # Blender の中でだけ使える

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    with open(a.settings, encoding="utf-8") as stream:
        settings = json.load(stream)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    scene, shapes = bpy.context.scene, settings.get("shapes")
    actual_fps = scene.render.fps / scene.render.fps_base
    if abs(actual_fps - settings["fps"]) > 1e-3:
        raise SystemExit(f"fps が .blend と違います: 設定 {settings['fps']:g}、.blend {actual_fps:g}")
    armature = None
    if shapes is None or settings.get("armature"):
        if not settings.get("armature") and sum(o.type == "ARMATURE" for o in bpy.data.objects) != 1:
            raise SystemExit("アーマチュアが 1 つに決まりません（armature で名前を渡してください）")
        armature = pick_armature(bpy.data.objects, settings.get("armature"))
    binds, unbound = _resolve_lipsync_binds(scene, armature, shapes, settings)
    values, start = tracks(settings["values"], binds), settings["start_frame"]
    taken = _check_and_clear_curves(bpy, values, settings.get("replace"))
    shared = {}
    for (name, key), series in values.items():
        shapes_data = bpy.data.objects[name].data.shape_keys
        if (shapes_data.name, key) in shared:                              # 同じメッシュを使う物は、動きも 1 つ
            continue
        shared[shapes_data.name, key] = name
        block = shapes_data.key_blocks[key]
        block.slider_max = max(block.slider_max, 1.0)
        for offset, value in enumerate(series):
            block.value = float(value)
            block.keyframe_insert("value", frame=start + offset)
        for bag in curves_of(shapes_data.animation_data):
            for curve in bag.fcurves:
                if curve.data_path == block.path_from_id("value"):
                    for point in curve.keyframe_points:
                        point.interpolation = "LINEAR"
    worst, count = 0.0, len(next(iter(values.values())))
    for offset in range(count):
        scene.frame_set(start + offset)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for (name, key), series in values.items():
            actual = bpy.data.objects[name].evaluated_get(depsgraph).data.shape_keys.key_blocks[key].value
            worst = max(worst, abs(actual - float(series[offset])))
    scene.frame_set(scene.frame_start)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_blend)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out_blend), copy=True)
    report = {"schema_version": "model3d-lipsync/0.1", "blender": bpy.app.version_string, "armature": armature.name if armature else None,
              "frames": [start, start + count - 1], "scene_frames": [scene.frame_start, scene.frame_end], "unbound_expressions": unbound,
              "keys": [{"object": o, "key": k, "peak": round(float(v.max()), 4), "open_frames": int((v > .05).sum()), "replaced": (o, k) in taken}
                       for (o, k), v in sorted(values.items())], "max_error": float(worst)}
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"saved": a.out_blend, "keys": len(values), "frames": count}))


if __name__ == "__main__":
    main()
