"""Blender の中で動かす: キャラごとの .blend を、1 つの場面の .blend に集める（scene.gather）。

    blender --background --factory-startup --python scene_gather.py -- --settings settings.json --out scene.blend --report report.json

- stage を渡せばその .blend を土台に、渡さなければ最初のキャラの .blend を土台にして（光・背景・カメラもそのまま）、残りを取り込む。
- キャラごとに、アーマチュアと、それで動くメッシュ・子の物（揺れものの当たりなど）を取り込み、名前の頭に「キャラの名前:」を付けて
  重なりを避ける。アーマチュアの名前はキャラの名前にする（後の工程の armature で選べる）。
- 置き場所は、いちばん上の物の親にした空の物（<名前>:place）で決める。骨やアーマチュアの物体に付いた動きのキーは変えない。
  元のファイルで付いていた親は、その人だけの物なら一緒に取り込み、ほかの物も付いている親なら、その位置・向きを保って付け替える
  （動く親・骨に付けた親は付け替えられないので止める）。
- 保存する前に、アーマチュアの世界の位置・向き・大きさを取り込む前と比べ、動いた量が指定と違えば止める。報告には測った量を書く。
- 置き場所の指定と報告は m。土台のシーンの scale_length（1 Blender 単位が何 m か）で直して置く。
- 時間の刻み（fps）か長さの単位が違うキャラは混ぜない（止まる）。コマの範囲は、全員の範囲を合わせた範囲。
"""
import argparse
import json
import math
import os
import sys

try:   # パッケージとして読むとき（テスト）
    from . import rig_names
except ImportError:   # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rig_names


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="scene_gather.py")
    ap.add_argument("--settings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    return ap.parse_args(argv)


def family(objects, armature):
    """アーマチュアと一緒に動く物（子・孫と、アーマチュアのモディファイアの付いたメッシュ。そのメッシュの子も）と、その人だけが付いた親。"""
    chosen = {armature}
    chosen.update(o for o in objects if o.type == "MESH" and rig_names.moved_by(o, armature))
    grew = True
    while grew:
        more = {o for o in objects if o not in chosen and o.parent in chosen}
        more |= {p for p in {o.parent for o in chosen} - chosen - {None} if p in objects and all(o in chosen for o in objects if o.parent == p)}
        grew = bool(more)
        chosen |= more
    return [o for o in objects if o in chosen]


def moving(obj):
    """物が動く（キー・ドライバー・コンストレイント）か、その親が動くか。"""
    while obj is not None:
        data = obj.animation_data
        if len(obj.constraints) or (data is not None and (data.action is not None or len(data.drivers) or len(data.nla_tracks))):
            return True
        if obj.parent is not None and obj.parent_type != "OBJECT":
            return True
        obj = obj.parent
    return False


def moved(before, after):
    """世界の行列 before → after の移り: (移動, 縦の軸まわりの向き（度）, 大きさ, 縦の軸まわり以外の回りや、ゆがみの大きさ)。"""
    change = after @ before.inverted()
    size = max(abs(change.determinant()), 1e-30) ** (1 / 3)
    turn = math.degrees(math.atan2(change[1][0], change[0][0]))
    plain = [[size * math.cos(math.radians(turn)), -size * math.sin(math.radians(turn)), 0.0],
             [size * math.sin(math.radians(turn)), size * math.cos(math.radians(turn)), 0.0], [0.0, 0.0, size]]
    rest = max(abs(change[i][j] - plain[i][j]) for i in range(3) for j in range(3))
    return [change[i][3] for i in range(3)], turn, size, rest


def misplaced(character, before, after, unit=1.0):
    """指定した置き場所と、測った移りの違い。戻り: (測った移り, 違い（合っていれば空）)。許す差は 0.1 mm と 0.01 度、大きさ 0.01 %。

    unit は 1 Blender 単位の長さ（m）。指定と報告は m、before / after は Blender 単位。"""
    place, turn, size, rest = moved(before, after)
    place = [v * unit for v in place]
    scale = character.get("scale", 1.0)
    wrong = []
    if max(abs(a - b) for a, b in zip(place, character.get("location", (0, 0, 0)), strict=True)) > 1e-4 * max(1.0, *map(abs, place)):
        wrong.append("location")
    if abs((turn - character.get("turn_deg", 0.0) + 180) % 360 - 180) > 0.01:
        wrong.append("turn_deg")
    if abs(size - scale) > 1e-4 * scale or rest > 2e-4 * scale:
        wrong.append("scale")
    return {"location": [round(v, 5) for v in place], "turn_deg": round(turn, 4), "scale": round(size, 5)}, wrong


def merged_range(ranges):
    return min(r[0] for r in ranges), max(r[1] for r in ranges)


def scene_of(bpy, armature):
    return next((scene for scene in bpy.data.scenes if armature.name in scene.objects), None)


def main(argv=None):
    import bpy  # Blender の中でだけ使える
    from mathutils import Matrix

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    with open(a.settings, encoding="utf-8") as stream:
        settings = json.load(stream)
    characters = settings["characters"]
    stage = settings.get("stage")

    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(stage or characters[0]["blend"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0               # 2 回保存するので、控え（.blend1）を作らない（この起動の間だけ）
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out))     # 開いているファイルからは取り込めない（同じキャラを 2 人置くとき）
    scene, ranges, rates, report, watched = bpy.context.scene, [], {}, [], []
    unit, units = float(scene.unit_settings.scale_length), {}        # 1 Blender 単位が何 m か（置き場所の指定は m）

    def worlds(armature, frames):
        """今のシーンでの、アーマチュアの世界の行列（コマごと）。"""
        out = []
        for frame in frames:
            bpy.context.scene.frame_set(frame)
            out.append(armature.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy())
        return out
    if stage:
        rates["stage"] = scene.render.fps / scene.render.fps_base

    def adopt(character, objects, source):
        """取り込んだ（または土台にある）物から 1 人分を選び、名前と置き場所を付ける。"""
        name = character["name"]
        armature = rig_names.pick_armature(objects, character.get("armature", ""))
        chosen = family(objects, armature)
        own = scene_of(bpy, armature)
        bpy.context.window.scene = own                   # 取り込む前の位置を、その人のシーンで測る
        frames = sorted({own.frame_start, own.frame_end})
        before = worlds(armature, frames)
        held = {}
        for obj in chosen:
            if obj.parent is not None and obj.parent not in chosen:
                if obj.parent_type != "OBJECT" or moving(obj.parent):
                    raise SystemExit(f"{name}: {obj.name} の親 {obj.parent.name} は、動く物か骨で、ほかの物も付いています。親子を外してから集めてください")
                held[obj] = obj.parent.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world @ obj.matrix_parent_inverse
        bpy.context.window.scene = scene
        collection = bpy.data.collections.new(name)
        scene.collection.children.link(collection)
        place = bpy.data.objects.new(f"{name}:place", None)
        collection.objects.link(place)
        renamed = {}
        for obj in chosen:
            for other in list(obj.users_collection):
                other.objects.unlink(obj)
            collection.objects.link(obj)
            old = obj.name
            obj.name = name if obj == armature else f"{name}:{old}"
            renamed[old] = obj.name
        for obj in chosen:
            if obj.parent is None or obj in held:
                obj.parent = place                       # 親の置き場所は動かす前（原点）なので、見た目は変わらない
                obj.matrix_parent_inverse = held.get(obj, Matrix.Identity(4))
        place.matrix_world = (Matrix.Translation([v / unit for v in character.get("location", (0, 0, 0))])
                              @ Matrix.Rotation(math.radians(character.get("turn_deg", 0.0)), 4, "Z")
                              @ Matrix.Scale(character.get("scale", 1.0), 4))
        data = armature.animation_data
        action = data.action if data else None
        if action is not None:
            action.name = f"{name}:{action.name}"
        report.append({"name": name, "source": source, "armature": armature.name, "bones": len(armature.data.bones),
                       "objects": renamed, "action": action.name if action else None,
                       "requested": {"location": character.get("location", [0, 0, 0]), "turn_deg": character.get("turn_deg", 0.0),
                                     "scale": character.get("scale", 1.0)}})
        watched.append((character, armature, frames, before))
        return set(chosen)

    rest = characters
    if not stage:                                        # 土台の .blend のキャラ
        rates[characters[0]["name"]] = scene.render.fps / scene.render.fps_base
        ranges.append((scene.frame_start, scene.frame_end))
        adopt(characters[0], list(scene.objects), "base")
        rest = characters[1:]
    for character in rest:
        scenes_before = set(bpy.data.scenes)
        with bpy.data.libraries.load(os.path.abspath(character["blend"]), link=False) as (source, target):
            target.scenes = list(source.scenes)          # シーンごと取り込む（物・骨・動き・アドオンの設定が一緒に来る）
        loaded = [s for s in bpy.data.scenes if s not in scenes_before]
        objects = list(dict.fromkeys(o for s in loaded for o in s.objects))      # 同じ物が、いくつものシーンに入っていることがある
        armature = rig_names.pick_armature(objects, character.get("armature", ""))
        own = scene_of(bpy, armature)
        rates[character["name"]] = own.render.fps / own.render.fps_base
        units[character["name"]] = float(own.unit_settings.scale_length)
        ranges.append((own.frame_start, own.frame_end))
        chosen = adopt(character, objects, "appended")
        for obj in objects:                              # 光・カメラ・床など、キャラでない物は持ち込まない
            if obj not in chosen:
                bpy.data.objects.remove(obj, do_unlink=True)
        for extra in loaded:
            bpy.data.scenes.remove(extra)
    if max(rates.values()) - min(rates.values()) > 1e-3:
        raise SystemExit(f"時間の刻み（fps）が違います: {rates}。motion.retime_blend などでそろえてから集めてください")
    if any(abs(v - unit) > 1e-6 * unit for v in units.values()):
        raise SystemExit(f"長さの単位（1 Blender 単位が何 m か）が土台の {unit:g} と違います: {units}。大きさが変わってしまうので、単位をそろえてから集めてください")
    if not ranges:
        ranges.append((scene.frame_start, scene.frame_end))
    scene.frame_start, scene.frame_end = merged_range(ranges)
    for row, (character, armature, frames, before) in zip(report, watched, strict=True):
        after = worlds(armature, frames)
        for frame, old, new in zip(frames, before, after, strict=True):
            measured, wrong = misplaced(character, old, new, unit)
            if wrong:
                raise SystemExit(f"{row['name']}: コマ {frame} の置き場所が指定と違います（{', '.join(wrong)}）: 指定 {row['requested']}、実測 {measured}")
        row.update(misplaced(character, before[0], after[0], unit)[0])
        row["armature_at"] = [round(v * unit, 5) for v in after[0].translation]
    scene.frame_set(scene.frame_start)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), compress=True)
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump({"schema_version": "model3d-scene-gather/0.1", "blender": bpy.app.version_string, "scene": scene.name,
                   "fps": next(iter(rates.values())), "scale_length": unit, "frames": [scene.frame_start, scene.frame_end],
                   "ranges": [list(r) for r in ranges], "characters": report}, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"characters": [row["name"] for row in report]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
