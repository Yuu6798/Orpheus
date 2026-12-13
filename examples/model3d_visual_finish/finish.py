"""閉眼の線、肩の縫い目、掌の起伏と線を指定範囲だけ直す blender.run_script 用の例。"""
import json
import math
import sys
from pathlib import Path

import numpy as np


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _ratio(value):
    _check(type(value) in (int, float) and 0 <= value <= 1, "比率は 0 以上 1 以下の数にしてください")
    return value


def keep_width(opened, closed, minimum):
    """線を横切る頂点の列。開いたときの幅方向にだけ、閉じたときの不足分を戻す。"""
    base = opened[-1] - opened[0]
    length2 = float(base @ base)
    _check(length2 > 0, "基準の線に幅がありません")
    ratio = float((closed[-1] - closed[0]) @ base) / length2
    # 中心と奥行きの変化を保ち、中間の頂点も元の幅方向の割合で動かす。
    offset = ((opened - (opened[0] + opened[-1]) / 2) @ base) / length2
    return closed + np.outer(offset, base) * max(0.0, _ratio(minimum) - ratio)


def seam_weights(source, target):
    """指定した骨の重みの合計は移し先のまま、比率だけをガイドに合わせる。"""
    _check(source.sum() > 0 and target.sum() > 0, "縫い目の両側に対象の重みが必要です")
    values = source * (target.sum() / source.sum())
    _check(np.max(values) <= 1 + 1e-6, "重みが 1 を超えます。縫い目の重みを正規化してください")
    return np.minimum(values, 1.0)


def soften(points, axis, amount, passes):
    """掌を横切る断面の起伏だけをならす。端を固定し、不等間隔の頂点でも傾いた平面を保つ。"""
    _check(type(passes) is int and 1 <= passes <= 100, "passes は 1〜100 の整数にしてください")
    _check(isinstance(axis, list) and len(axis) == 3 and all(type(x) in (float, int) for x in axis),
           "axis は 3 成分の向きにしてください")
    length = math.hypot(*axis)
    _check(0 < length < math.inf, "axis は長さのある有限の向きにしてください")
    direction = np.asarray(axis, dtype=float) / length
    height = points @ direction
    steps = np.diff(points, axis=0)
    widths = np.linalg.norm(np.cross(steps, direction), axis=1)
    _check(np.all(widths > 1e-8 * np.linalg.norm(steps, axis=1)), "断面の投影で隣り合う点が重なっています")
    strength = 0.5 * _ratio(amount)
    fraction = widths[:-1] / (widths[:-1] + widths[1:])
    h = height.copy()
    for _ in range(passes):
        line = h[:-2] + fraction * (h[2:] - h[:-2])
        h[1:-1] += strength * (line - h[1:-1])
    return points + np.outer(h - height, direction)


def _mesh(name):
    import bpy

    obj = bpy.context.scene.objects.get(name)
    _check(obj and obj.type == "MESH", f"メッシュがありません: {name}")
    _check(obj.mode == "OBJECT" and not obj.library and not obj.data.library and obj.data.users == 1,
           f"ローカルで共有していないオブジェクトモードのメッシュが必要です: {name}")
    return obj


def _indices(obj, indices, size):
    n = len(obj.data.vertices)
    _check(isinstance(indices, list) and len(indices) >= size and
           all(type(i) is int and 0 <= i < n for i in indices) and len(set(indices)) == len(indices),
           f"{obj.name} の頂点番号を確認してください（0 始まり、重複なし、{size} 点以上）")


def _set_points(vertices, indices, values):
    _check(np.isfinite(values).all(), "有限の座標が必要です")
    for i, point in zip(indices, values, strict=True):
        vertices[i].co = point


def _coords(vertices, indices):
    values = np.array([tuple(vertices[i].co) for i in indices], dtype=float)
    _check(np.isfinite(values).all(), "有限の座標が必要です")
    return values


def _eyeliner(object_name, blink, sections, minimum):
    obj = _mesh(object_name)
    keys = obj.data.shape_keys
    _check(keys and keys.use_relative and blink in keys.key_blocks, f"{object_name} に相対キー {blink} がありません")
    key = keys.key_blocks[blink]
    _check(not key.lock_shape, "閉眼キーがロックされています")
    _check(key != keys.reference_key and key.relative_key == keys.reference_key and not key.vertex_group,
           "基準形状から直接動く、マスクのない閉眼キーを指定してください")
    _check(not any(k.relative_key == key for k in keys.key_blocks), "別のキーの基準になっている閉眼キーは変更できません")
    for ids in sections:
        _indices(obj, ids, 2)
        opened = _coords(keys.reference_key.data, ids)
        closed = _coords(key.data, ids)
        _set_points(key.data, ids, keep_width(opened, closed, minimum))
    obj.data.update()


def _strap(object_name, guide, groups, pairs):
    obj, source = _mesh(object_name), _mesh(guide)
    _check(isinstance(groups, list) and len(groups) >= 2 and all(_name(g) for g in groups)
           and len(set(groups)) == len(groups),
           "異なる変形骨の名前を 2 本以上指定してください")
    _check(all(g in obj.vertex_groups and g in source.vertex_groups for g in groups), "両側に同じ名前の頂点グループが必要です")
    targets = [obj.vertex_groups[g] for g in groups]
    _check(not any(g.lock_weight for g in targets), "転写先の重みがロックされています")

    def weights(mesh, i):
        _indices(mesh, [i], 1)
        by_index = {g.group: g.weight for g in mesh.data.vertices[i].groups}
        return np.array([by_index.get(mesh.vertex_groups[g].index, 0.0) for g in groups])

    # 同じ物体にある別の縁を参照しても、転写の順に依存しないよう先に全対を読む。
    updates = [(b, seam_weights(weights(source, a), weights(obj, b))) for a, b in pairs]
    for i, values in updates:
        assigned = {g.group for g in obj.data.vertices[i].groups}
        for group, weight in zip(targets, values, strict=True):
            if weight or group.index in assigned:
                group.add([i], float(weight), "REPLACE")
    obj.data.update()


def falloff(row, count, feather):
    """最初と最後の断面で隣の未選択部分と滑らかにつなぐ。"""
    _check(type(feather) is int and 0 <= 2 * feather < count, "feather は断面数の半分未満の非負整数です")
    if not feather:
        return 1.0
    t = min(row, count - row - 1, feather) / feather
    return t * t * (3 - 2 * t)


def _palm(object_name, sections, axis, amount, passes, feather=0):
    obj = _mesh(object_name)
    mesh = obj.data
    _check(not mesh.has_custom_normals, "掌の例は変形後の面から法線を作るメッシュが対象です")
    _check(not mesh.shape_keys, "掌の例では形状キーのないメッシュを指定してください")
    for row, ids in enumerate(sections):
        _indices(obj, ids, 3)
        points = _coords(mesh.vertices, ids)
        delta = soften(points, axis, amount, passes) - points
        _set_points(mesh.vertices, ids, points + falloff(row, len(sections), feather) * delta)
    mesh.update()


def _palm_lines(object_name, mask, vertices, gain):
    """肌の色は触らず、材質が細い線の濃さに使う専用の頂点属性だけを弱める。"""
    obj = _mesh(object_name)
    _indices(obj, vertices, 1)
    attr = obj.data.attributes.get(mask)
    _check(attr and attr.domain == "POINT" and attr.data_type == "FLOAT" and not attr.is_internal,
           f"掌の線を表す頂点ごとの浮動小数属性が必要です: {mask}")
    factor = _ratio(gain)
    for i in vertices:
        sample = attr.data[i]
        sample.value = _ratio(sample.value) * factor
    obj.data.update()


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def selections(document):
    """保存前に指定の重複や書き間違いを調べる。左右で別の閉眼キーは同じ番号を使える。"""
    fields = {"eyeliner": {"blink", "minimum", "sections"}, "strap": {"guide", "groups", "pairs"},
              "palm": {"sections", "axis", "amount", "passes"}, "palm_lines": {"mask", "vertices", "gain"}}
    _check(isinstance(document, list) and document, "補正の一覧が必要です")
    report, used = [], set()
    for n, spec in enumerate(document, 1):
        _check(isinstance(spec, dict) and _name(spec.get("object_name")), f"{n} 件目の object_name が必要です")
        kind, name = spec.get("kind"), spec["object_name"]
        _check(_name(kind) and kind in fields, f"知らない補正です: {kind}")
        expected = fields[kind] | {"kind", "object_name"}
        if kind == "palm" and "feather" in spec:
            expected.add("feather")
        _check(set(spec) == expected, f"{n} 件目の項目の不足か余分な指定: {sorted(set(spec) ^ expected)}")
        _check(all(_name(spec[k]) for k in ("blink", "guide", "mask") if k in spec), "キー、ガイド、属性の名前が必要です")
        rows = [spec["vertices"]] if kind == "palm_lines" else spec.get("pairs", spec.get("sections"))
        _check(isinstance(rows, list) and rows, "変更する頂点の対か断面を指定してください")
        size = {"palm_lines": 1, "eyeliner": 2, "palm": 3, "strap": 2}[kind]
        for row in rows:
            _check(isinstance(row, list) and all(type(i) is int and i >= 0 for i in row)
                   and (len(row) == size if kind == "strap" else len(row) >= size),
                   f"{n} 件目の頂点の対か断面を確認してください")
        ids = [row[1] for row in rows] if kind == "strap" else [i for row in rows for i in row]
        keys = {(kind, name, spec.get("blink", spec.get("mask")), i) for i in ids}
        _check(len(keys) == len(ids) and used.isdisjoint(keys), f"{name} の同じ頂点に補正が重複しています")
        used.update(keys)
        report.append({"kind": kind, "object": name, "selected": len(ids)})
    return report


def apply(document):
    report = selections(document)
    actions = {"eyeliner": _eyeliner, "strap": _strap, "palm": _palm, "palm_lines": _palm_lines}
    for spec in document:
        actions[spec["kind"]](**{k: v for k, v in spec.items() if k != "kind"})
    return report


def main(profile, destination, report):
    import bpy

    _check(bpy.app.background and bpy.data.filepath, "Blender のバックグラウンドで入力ファイルを開いてください")
    output, log = Path(destination).resolve(), Path(report).resolve()
    _check(output != log and not output.exists() and not log.exists(), "出力には新しいファイルを指定してください")
    _check(output.suffix.lower() == ".blend", "保存先は .blend にしてください")
    changes = apply(json.loads(Path(profile).read_text(encoding="utf-8-sig")))
    bpy.context.view_layer.update()
    result = bpy.ops.wm.save_as_mainfile(filepath=str(output), copy=True, relative_remap=True, check_existing=False)
    _check("FINISHED" in result, "補正後のファイルを保存できませんでした")
    log.write_text(json.dumps(changes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
