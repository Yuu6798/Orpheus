"""Blender の中で動かす: 動きのある .blend の、指定した 2 つの側（キャラどうし・体と袖・手と道具など）の面が突き抜けるコマを探す（check.contacts）。

    blender --background --factory-startup --python contact_sample.py -- --blend scene.blend --settings settings.json --report rows.json

settings.json（check.contacts が書く）: scene、frames [最初, 最後]、step、tolerance_m、pairs（name・a・b・near_m・baseline_frame）。
側（a・b）は armature（そのアーマチュアで動く、または子のメッシュ全部）か objects（名前の型の並び）で、bones・exclude_bones
（骨の名前の型）は、面の頂点のいちばん重い骨で面を選ぶ。変形（モディファイア）をかけた後の形を、世界の座標で比べる。
評価は描く形に合わせる: ビューポートで隠した物・コレクションは表示にし、モディファイアの効き方（show_render）と細分化の段数は
描画の設定にそろえる（保存しない）。隠したままの物は Blender が変形を計算しないので、表示にできなければ止める。
baseline_frame を付けると、そのコマですでに突き抜けている面と相手の中にある面を、両側ともその後のコマでも見ない（重ね着の中の面など）。
"""
import argparse
import fnmatch
import json
import os
import sys
from typing import Any

import numpy as np

try:   # パッケージとして読むとき（テスト）
    from . import surface_pairs
    from .face_occlusion import sync_occluders_for_render
except ImportError:   # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import surface_pairs
    from face_occlusion import sync_occluders_for_render


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="contact_sample.py")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--settings", required=True)
    ap.add_argument("--report", required=True)
    return ap.parse_args(argv)


def matches(name, patterns):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def belongs(obj, armature):
    """メッシュ obj が、アーマチュアで動く（モディファイアか親子）か。"""
    if any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers):
        return True
    parent = obj.parent
    while parent is not None:
        if parent == armature:
            return True
        parent = parent.parent
    return False


def side_objects(objects, side):
    """側の指定に合うメッシュ（名前の順）。描画で隠した物は、名指ししたときだけ入れる。"""
    meshes = sorted((o for o in objects if o.type == "MESH"), key=lambda o: o.name)
    if side.get("objects"):
        found = [o for o in meshes if matches(o.name, side["objects"])]
    else:
        armature = next((o for o in objects if o.type == "ARMATURE" and o.name == side["armature"]), None)
        if armature is None:
            raise SystemExit(f"アーマチュア {side['armature']} がありません（ある物: {sorted(o.name for o in objects if o.type == 'ARMATURE')}）")
        found = [o for o in meshes if not o.hide_render and belongs(o, armature)]
    if not found:
        raise SystemExit(f"側の指定に合うメッシュがありません: {json.dumps(side, ensure_ascii=False)}（ある物: {[o.name for o in meshes]}）")
    return found


def face_mask(faces, dominant, side):
    """bones・exclude_bones で選んだ面 (T,)。面の 3 頂点のうち 2 つ以上がその骨の面にする。dominant は頂点ごとの骨の名前。"""
    keep = np.ones(len(faces), dtype=bool)
    for key, wanted in (("bones", True), ("exclude_bones", False)):
        if side.get(key):
            chosen = np.array([matches(name, side[key]) for name in dominant], dtype=bool)
            keep &= (chosen[faces].sum(axis=1) >= 2) == wanted
    return keep


def same_outline(before, after, count):
    """三角形の並び 2 つが、同じ多角形の割り方違いか（向き付きの辺を打ち消し合わせた残りが同じ）。count は頂点の数。"""
    triangles = np.concatenate((before, after))
    a = triangles.ravel()
    b = np.roll(triangles, -1, axis=1).ravel()
    sign = np.where(a < b, 1, -1) * np.repeat([1, -1], [before.size, after.size])
    _, edge = np.unique(np.minimum(a, b) * count + np.maximum(a, b), return_inverse=True)
    return not np.bincount(edge, sign).any()


def inherited(before, dropped, after):
    """割り方だけが変わった面 after のうち、外してある面を継ぐもの (T,)。同じ三角形か、消えた三角形のうち外してあったものの頂点だけでできた面。"""
    def keys(triangles):
        return [tuple(row) for row in np.sort(triangles, axis=1).tolist()]
    old, new = keys(before), keys(after)
    there, out = set(new), {key for key, off in zip(old, dropped, strict=True) if off}
    gone = {vertex for key in out - there for vertex in key}
    kept = set(old)
    return np.array([key in out or (key not in kept and gone.issuperset(key)) for key in new], dtype=bool)


class Side:
    """1 つの側の面。place(コマの形) で位置を入れ替える。面のつなぎが変わったコマは作り直す。

    baseline の除外は、多角形の三角形への割り方が変わっただけなら継ぐ。つなぎそのものが変わると付け直せないので無効にし、baseline_lost に残す。"""

    def __init__(self, objects, side, shared=()):
        """shared は、もう一方の側にも入っている物の名前。その物は、選んだ面だけを持つ（1 つの殻を自分の中と外に使わない）。"""
        self.objects, self.side, self.surface, self.shape = objects, side, None, None
        self.faces = self.connected = np.empty((0, 3), dtype=np.int64)
        self.dropped, self.baseline_lost = None, False
        self.shared = {index for index, obj in enumerate(objects) if obj.name in shared}

    def place(self, read):
        """read(obj) → (位置 (V,3), 三角形 (T,3), 頂点ごとの骨の名前)。"""
        points, faces, owner, bones, start, shape = [], [], [], [], 0, []
        for index, obj in enumerate(self.objects):
            co, tri, dominant = read(obj, self.shape is None)
            points.append(co)
            shape.append((len(co), len(tri)))
            faces.append(tri + start)
            owner += [index] * len(tri)
            bones += dominant or []
            start += len(co)
        points, faces = np.concatenate(points), np.concatenate(faces)
        if self.shape != shape or not np.array_equal(self.connected, faces):
            if self.shape is not None:                   # 面のつなぎが変わった: 骨の名前を取り直す
                bones = [name for obj in self.objects for name in read(obj, True)[2]]
            split = self.shape == shape and same_outline(self.connected, faces, len(points))
            self.shape, self.bones, self.connected, owner = shape, bones, faces, np.array(owner)
            keep = face_mask(faces, bones, self.side)
            if not keep.any():
                raise SystemExit(f"骨の指定に合う面がありません: {json.dumps(self.side, ensure_ascii=False)}（骨: {sorted(set(bones))}）")
            held = keep | ~np.isin(owner, list(self.shared))     # 選ばなかった面も、殻が閉じているかを決めるために持っておく
            before, self.faces, self.owner, keep = self.faces, faces[held], owner[held], keep[held]
            if self.dropped is not None:
                self.dropped = inherited(before, self.dropped, self.faces) if split else None
                self.baseline_lost |= not split
            self.surface = surface_pairs.Surface(self.faces, points, keep)
            if self.dropped is not None:
                self._drop(self.dropped, points)
        else:
            assert self.surface is not None
            self.surface.place(points)
        return self.surface

    def label(self, face):
        names = [self.bones[i] for i in self.faces[face]]
        return {"object": self.objects[self.owner[face]].name, "bone": max(sorted(set(names)), key=names.count)}

    def without(self, dropped, points):
        """面 dropped を、調べる面から外す（baseline_frame）。"""
        off = np.zeros(len(self.faces), dtype=bool)
        off[dropped] = True
        self.dropped = off
        self._drop(off, points)

    def _drop(self, off, points):
        assert self.surface is not None
        keep = self.surface.active & ~off
        if not keep.any():
            raise SystemExit("baseline_frame で突き抜けている面を除くと、見る面が残りません")
        self.surface = surface_pairs.Surface(self.faces, points, keep)


def measure(a, b, near, tolerance):
    """1 組・1 コマの結果 {"found": […], "doubt": […]}（面の番号を、物と骨の名前に直す）。"""
    result = surface_pairs.contact(a.surface, b.surface, near, tolerance)
    for row in result["found"] + result["doubt"]:
        left, right = row.pop("worst")
        row["a"], row["b"] = a.label(left), b.label(right)
    return result


def run(pairs, frames, set_frame, read, tolerance):
    """全コマを調べる。pairs は {name, a: Side, b: Side, near_m, baseline_frame}。戻り: 組ごとの {name, rows: {コマ: 結果}, baseline}。"""
    out: list[dict[str, Any]] = []
    for pair in pairs:
        a, b, baseline = pair["a"], pair["b"], None
        if pair.get("baseline_frame") is not None:
            set_frame(pair["baseline_frame"])
            one, two = a.place(read), b.place(read)
            left, right, _ = surface_pairs.crossings(one, two, tolerance)
            held = [surface_pairs.enclosures(one, two, tolerance)[0], surface_pairs.enclosures(two, one, tolerance)[0]]
            left, right = (np.unique(np.concatenate([faces] + [row["all_faces"] for row in rows]))
                           for faces, rows in zip((left, right), held, strict=True))
            baseline = {"frame": pair["baseline_frame"], "faces_a": len(left), "faces_b": len(right),
                        "contained": sum(row["whole"] for rows in held for row in rows)}
            if len(left):
                a.without(left, one.points)
            if len(right):
                b.without(right, two.points)
        out.append({"name": pair["name"], "objects": {"a": [o.name for o in a.objects], "b": [o.name for o in b.objects]},
                    "baseline": baseline, "rows": {}, "not_checked": {}})
    for frame in frames:
        set_frame(frame)
        for pair, result in zip(pairs, out, strict=True):
            pair["a"].place(read)
            pair["b"].place(read)
            row = measure(pair["a"], pair["b"], pair.get("near_m", 0.0), tolerance)
            if row["found"]:
                result["rows"][str(frame)] = row["found"]
            if row["doubt"]:
                result["not_checked"][str(frame)] = row["doubt"]
            result["triangles"] = {key: int(pair[key].surface.active.sum()) for key in ("a", "b")}
            if result["baseline"] and (pair["a"].baseline_lost or pair["b"].baseline_lost):
                result["baseline"].setdefault("lost_frame", frame)
    return out


def show(bpy, scene, objects):
    """objects を、描くときと同じ形で評価されるようにする（保存しない）。戻り: 変えた物の記録。"""
    layer, changed = bpy.context.view_layer, {"shown": [], "modifiers": []}

    def open_layers(tree, obj):
        """obj までの、表示を止めているコレクションを表示にする。"""
        inside = obj.name in tree.collection.objects
        for child in tree.children:
            inside |= open_layers(child, obj)
        if inside and (tree.exclude or tree.hide_viewport or tree.collection.hide_viewport):
            tree.exclude = tree.hide_viewport = False
            tree.collection.hide_viewport = False
            changed["shown"].append(tree.collection.name)
        return inside
    for obj in objects:
        open_layers(layer.layer_collection, obj)
    layer.update()
    for obj in objects:
        if obj.hide_viewport or obj.hide_get():
            obj.hide_viewport = False
            obj.hide_set(False)
            changed["shown"].append(obj.name)
    changed["modifiers"] = sorted(sync_occluders_for_render(scene, objects))
    return changed


def unevaluated(bpy, objects):
    """今のコマで、変形が計算されていない（または描画と違う効き方の）物の名前。"""
    graph = bpy.context.evaluated_depsgraph_get()
    present = {i.object.original.name for i in graph.object_instances if not i.is_instance}
    bad = [o.name for o in objects if o.name not in present]
    return bad + [f"{o.name}/{m.name}" for o in objects for m in o.evaluated_get(graph).modifiers if m.show_viewport != m.show_render]


def reader(bpy, unit=1.0):
    """評価した後のメッシュを世界の座標（m。unit は場面の 1 単位の長さ）で読む read(obj, 骨の名前も要るか)。同じコマで同じ物は 1 回だけ読む。"""
    cache = {}

    def read(obj, names):
        key = obj.name
        if key not in cache or (names and cache[key][2] is None):
            graph = bpy.context.evaluated_depsgraph_get()
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            mesh.calc_loop_triangles()
            co = np.empty(len(mesh.vertices) * 3)
            mesh.vertices.foreach_get("co", co)
            world = np.array(evaluated.matrix_world)
            co = (co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]) * unit
            tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
            mesh.loop_triangles.foreach_get("vertices", tri)
            dominant = None
            if names:
                groups = [g.name for g in obj.vertex_groups]
                dominant = []
                for vertex in mesh.vertices:
                    best = max(vertex.groups, key=lambda g: g.weight, default=None)
                    dominant.append(groups[best.group] if best is not None and best.weight > 0 else "")
            cache[key] = (co, tri.reshape(-1, 3), dominant)
            evaluated.to_mesh_clear()
        return cache[key]
    return read, cache


def main(argv=None):
    import bpy  # Blender の中でだけ使える

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    with open(a.settings, encoding="utf-8") as stream:
        settings = json.load(stream)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    scene = bpy.context.scene
    if settings.get("scene"):
        scene = bpy.data.scenes.get(settings["scene"])
        if scene is None:
            raise SystemExit(f"シーン {settings['scene']} がありません（ある物: {[s.name for s in bpy.data.scenes]}）")
        bpy.context.window.scene = scene
    first, last = settings.get("frames") or (scene.frame_start, scene.frame_end)
    frames = list(range(first, last + 1, settings.get("step", 1)))
    read, cache = reader(bpy, float(scene.unit_settings.scale_length))

    def set_frame(frame):
        cache.clear()
        scene.frame_set(frame)
        bad = unevaluated(bpy, chosen)
        if bad:
            raise SystemExit(f"コマ {frame} で、描く形の変形を計算できない物があります（表示がドライバーやキーで切られているなど）: {bad}")
    pairs = []
    for pair in settings["pairs"]:
        objects = {key: side_objects(list(scene.objects), pair[key]) for key in ("a", "b")}
        shared = {o.name for o in objects["a"]} & {o.name for o in objects["b"]}
        if shared and not (pair["a"].get("bones") or pair["b"].get("bones")):
            raise SystemExit(f"pairs の {pair['name']} の両側に同じメッシュがあります（{sorted(shared)}）。bones で面を分けてください")
        pairs.append({**pair, **{key: Side(objects[key], pair[key], shared) for key in ("a", "b")}})
    chosen = list({o.name: o for pair in pairs for key in ("a", "b") for o in pair[key].objects}.values())
    changed = show(bpy, scene, chosen)
    rows = run(pairs, frames, set_frame, read, settings["tolerance_m"])
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump({"blender": bpy.app.version_string, "scene": scene.name, "fps": scene.render.fps / scene.render.fps_base,
                   "frames": [frames[0], frames[-1]], "step": settings.get("step", 1), "changed_for_evaluation": changed,
                   "pairs": rows}, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"frames": len(frames), "pairs": [[row["name"], len(row["rows"])] for row in rows]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
