"""Blender の中で動かす: vrm.bake_springs の overrides（揺れものの設定・足した当たり）を、複製の .blend の VRM の設定へ書き残す。

    blender --background --factory-startup --python-expr <VRM Add-on を有効にする前置き> \
        --python vrm_write_springs.py -- --blend character.blend --overrides overrides.json --out-blend out.blend \
        --report report.json [--release-walls base|released] [--plane-fallback sphere] [--out-vrm out.vrm --work DIR] \
        [--compare --work DIR [--settle 2] [--rate 60] [--cuts 120,240]] [--armature NAME]

- 元の .blend は変えない。書いた複製を開き直し、書く前の指定と設定・当たりの位置を比べる（違えば止める）。
- VRM の仕様に無いもの: 姿勢で大きさが変わる当たり（_release_walls。当たりの形は決まった値で、位置だけが骨について動く）。
  黙って置き換えず、--release-walls が無ければ止める。base は壁をふだんの大きさのままにし、released はいつも小さくして見張りの当たりを
  立てたままにする。どちらも近似で、壁の半径の差と、--compare なら揺れた骨の位置の差を報告に書く。
- 関節の設定で VRM に入るのは hit_radius・stiffness・gravity_power・gravity_dir・drag_force。範囲の外（値が詰められる）なら止める。
- 平面と inside は拡張 VRMC_springBone_extended_collider 1.0。拡張を知らないアプリには、離れた所の小さな当たりだけが見える（効かない）。
  --plane-fallback sphere は、平面の代わりに半径 1000 m の球（仕様の書き出しの助言にある形）を見せる。平面とのずれを報告に書く。
- --compare: 元の .blend と overrides から焼いたものと、書いた複製を overrides なしで焼いたものの、全コマの関節の位置を比べる。

CI には Blender が無い。決め方と数字の比べは、Blender の無いテストで確かめる。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

try:                                                    # 工程（Blender の外）からも、Blender の中（台本として）でも読めるように
    from . import spring_overrides, vrm_bake_springs
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import spring_overrides
    import vrm_bake_springs

JOINT_VALUES = spring_overrides.JOINT_VALUES
SCHEMA = "model3d-vrm-write-springs/0.1"
WRITTEN_TOLERANCE = 1e-5                                 # 開き直した複製との比べ（m か、設定の値。float32 と行列の掛け算の誤差まで）
FALLBACK_RADIUS = 1000.0


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="vrm_write_springs.py")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--overrides", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--release-walls", choices=("refuse", "base", "released"), default="refuse")
    ap.add_argument("--plane-fallback", choices=("none", "sphere"), default="none")
    ap.add_argument("--out-vrm", default="")
    ap.add_argument("--work", default="", help="途中の .blend の置き場所（--out-vrm・--compare のとき）")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--rate", type=float, default=60.0)
    ap.add_argument("--cuts", default="")
    ap.add_argument("--armature", default="")
    return ap.parse_args(argv)


def check_writable(overrides, release_walls="refuse"):
    """overrides のうち VRM に書けないものがあれば ValueError（Blender を起動する前に、工程からも呼ぶ）。"""
    spring_overrides.check_overrides(overrides)
    for key, values in overrides.items():
        unknown = [] if key.startswith("_") else sorted(set(values) - set(JOINT_VALUES))
        if unknown:
            raise ValueError(f"揺れもの {key!r} の {unknown} は VRM の関節の設定にありません（書けるのは {', '.join(JOINT_VALUES)}）")
    if overrides.get("_release_walls") and release_walls == "refuse":
        raise ValueError("_release_walls（姿勢で大きさが変わる当たり）は VRM で表せません。近似して書くなら release_walls を base"
                         "（壁はふだんの大きさのまま）か released（いつも小さく、見張りの当たりを立てたまま）にしてください")
    return overrides


def stored_value(name, value):
    """設定 name に value を入れたとき、VRM Add-on が持つはずの値。重力の向きは長さ 1 にそろう。"""
    if name != "gravity_dir":
        return [float(value)]
    length = math.hypot(*value)
    return [v / length for v in value] if length > 1e-6 else [float("nan")] * 3


def check_stored(spring, overrides):
    """上書きした関節の設定が、詰められずに入ったか。入らなければ SystemExit。同じ設定を重ねて指定したときは、後の指定が残る。"""
    for item in spring.springs:
        wanted = {}
        for key, values in overrides.items():
            if not key.startswith("_") and key in item.vrm_name:
                wanted.update(values)
        for joint in item.joints:
            for name, value in wanted.items():
                got = getattr(joint, name)
                got = list(got) if name == "gravity_dir" else [got]
                want = stored_value(name, value)
                if not np.allclose(got, want, rtol=1e-6, atol=1e-4 if name == "gravity_dir" else 1e-7):
                    raise SystemExit(f"揺れもの {item.vrm_name} の {name} = {value} は VRM の範囲の外です（{got} に詰められます）")


def difference(expected, found):
    """2 つの設定（spring_overrides.snapshot の形）の、作りの違いの並びと、位置・半径・関節の設定の最大の差。"""
    problems, largest = [], {"position_m": 0.0, "radius_m": 0.0, "normal": 0.0, "joint_value": 0.0}

    def note(key, a, b):
        largest[key] = max(largest[key], float(np.max(np.abs(np.subtract(a, b)))))

    if len(expected["colliders"]) != len(found["colliders"]):
        problems.append(f"当たりの数が違います: {len(expected['colliders'])} と {len(found['colliders'])}")
    for number, (a, b) in enumerate(zip(expected["colliders"], found["colliders"], strict=False)):
        if any(a[key] != b[key] for key in ("node", "shape", "inside", "extended")):
            problems.append(f"当たり {number} の骨か形が違います: {a} と {b}")
            continue
        note("position_m", a["points"], b["points"])
        note("radius_m", a["radius"], b["radius"])
        if a["shape"] == "plane":
            note("normal", a["normal"], b["normal"])
    if expected["groups"] != found["groups"]:
        problems.append(f"当たりの組が違います: {expected['groups']} と {found['groups']}")

    def chains(table):
        return {(item["name"], joint["node"]): (sorted(item["groups"]), joint) for item in table["springs"] for joint in item["joints"]}
    a, b = chains(expected), chains(found)
    if a.keys() != b.keys():
        problems.append(f"揺れものの関節が違います: {sorted(map(str, a.keys() ^ b.keys()))[:6]}")
    for key in sorted(a.keys() & b.keys()):
        if a[key][0] != b[key][0]:
            problems.append(f"揺れもの {key[0]} の当たりの組が違います: {a[key][0]} と {b[key][0]}")
        for name in JOINT_VALUES:
            note("joint_value", a[key][1][name], b[key][1][name])
    return problems, largest


def show_sphere_for_planes(spring):
    """拡張を知らないアプリに見せる形を、平面では半径 1000 m の球にする。→ 変えた当たりの数と、面から離れた所での平面とのずれ"""
    count = 0
    for collider in spring.colliders:
        kind, _, _, shape = spring_overrides.shape_of(collider)
        if kind != "plane":
            continue
        normal, offset = np.array(shape.normal), np.array(shape.offset)
        collider.extensions.vrmc_spring_bone_extended_collider.automatic_fallback_generation = False
        collider.shape.sphere.fallback_offset = list(offset - normal / np.linalg.norm(normal) * FALLBACK_RADIUS)
        collider.shape.sphere.fallback_radius = FALLBACK_RADIUS
        count += 1
    return {"spheres": count, "radius_m": FALLBACK_RADIUS, "gap_m_at_1m": round(FALLBACK_RADIUS - math.sqrt(FALLBACK_RADIUS ** 2 - 1), 6)}


def approximate_walls(bpy, armature, spring, specs, mode, overridden):
    """姿勢で変わる壁を、決まった大きさにする。→ 指定ごとの、書いた半径と本来の範囲"""
    rows = []
    if mode == "released":
        releases = spring_overrides.apply_releases(bpy, bpy.context.scene, armature, spring, specs, overridden)
        for release in releases:
            spring_overrides.set_release(spring, release, 1.0)
        bpy.context.view_layer.update()
        walls = [release["walls"] for release in releases]
        guards = [len(release["guards"]) for release in releases]
    else:
        walls = [spring_overrides.find_walls(spring, spec, set()) for spec in specs]
        guards = [0] * len(specs)
    for spec, found, count in zip(specs, walls, guards, strict=True):
        if not found:
            raise SystemExit(f"_release_walls の {spec['springs']}・{spec['group']!r} に当たる球の当たりがありません")
        rows.append({"springs": spec["springs"], "group": spec["group"], "mode": mode, "walls": len(found), "guards": count,
                     "radius_normal_m": [round(radius, 6) for _, radius in found], "radius_released_m": spec["radius_to"],
                     "largest_radius_gap_m": round(max(abs(radius - spec["radius_to"]) for _, radius in found), 6)})
    return rows


def compare_places(names, left, right, frames, springs):
    """コマ × 関節 × 2（頭と先）× 3 の位置 2 組の差（m）。揺れものごとの最大も出す。"""
    gap = np.linalg.norm(np.asarray(left) - np.asarray(right), axis=-1).max(axis=2)
    frame, joint = np.unravel_index(int(np.argmax(gap)), gap.shape)
    return {"frames": [frames[0], frames[-1]], "joints": len(names), "largest_m": round(float(gap.max()), 8),
            "mean_m": round(float(gap.mean()), 8), "at_frame": frames[frame], "at_bone": names[joint],
            "by_spring_m": {name: round(float(gap[:, [names.index(bone) for bone in bones]].max()), 8) for name, bones in springs.items()}}


def baked_places(bpy, a, blend, overrides, name):
    """blend を焼き、全コマの関節の頭と先の世界の位置を読む。→ (関節の名前, コマ, 位置, 揺れものごとの関節)"""
    out = os.path.join(a.work, f"compare_{name}.blend")
    argv = ["--blend", blend, "--out-blend", out, "--report", out + ".json", "--settle", repr(a.settle), "--rate", repr(a.rate),
            "--addon-module", spring_module(bpy), "--armature", a.armature]
    argv += (["--overrides", overrides] if overrides else []) + (["--cuts", a.cuts] if a.cuts else [])
    vrm_bake_springs.main(argv)
    armature = vrm_bake_springs.spring_armature(bpy, a.armature)
    scene, spring = bpy.context.scene, armature.data.vrm_addon_extension.spring_bone1
    springs = {item.vrm_name: [j.node.bone_name for j in item.joints if j.node.bone_name in armature.pose.bones] for item in spring.springs}
    names = list(dict.fromkeys(bone for bones in springs.values() for bone in bones))
    places, frames = [], list(range(scene.frame_start, scene.frame_end + 1))
    for frame in frames:
        scene.frame_set(frame)
        places.append([[list(armature.matrix_world @ bone.head), list(armature.matrix_world @ bone.tail)]
                       for bone in (armature.pose.bones[name] for name in names)])
    os.remove(out)
    return names, frames, places, {key: bones for key, bones in springs.items() if bones}


def spring_module(bpy):
    """有効にしてある VRM Add-on のモジュール名。"""
    return next((name for name in bpy.context.preferences.addons.keys() if name.rsplit(".", 1)[-1] == "vrm"), "bl_ext.user_default.vrm")


def main(argv=None):
    import bpy  # Blender の中でだけ使える

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    if (a.compare or a.out_vrm) and not a.work:
        raise SystemExit("--compare・--out-vrm には --work が要ります")
    with open(a.overrides, encoding="utf-8") as stream:
        try:
            overrides = check_writable(json.load(stream), a.release_walls)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    armature = vrm_bake_springs.spring_armature(bpy, a.armature)
    vrm_bake_springs.use_scene_of(bpy, armature)
    if any(abs(scale - 1.0) > 1e-6 for scale in armature.matrix_world.to_scale()):
        raise SystemExit(f"アーマチュア {armature.name} に拡大・縮小が掛かっています（当たりの半径が変わるので、先に適用してください）")
    if a.compare and not (armature.animation_data and armature.animation_data.action):
        raise SystemExit("動き（アクション）が無いので、揺れの計算を比べられません（動きを付けた .blend を渡すか、compare を false に）")
    spring = armature.data.vrm_addon_extension.spring_bone1
    counts = [len(spring.colliders), len(spring.collider_groups)]
    overridden = spring_overrides.apply_overrides(bpy, armature, spring, overrides)
    check_stored(spring, overrides)
    walls = []
    if overrides.get("_release_walls"):
        walls = approximate_walls(bpy, armature, spring, overrides["_release_walls"], a.release_walls, overridden)
    fallback = show_sphere_for_planes(spring) if a.plane_fallback == "sphere" else None
    written = spring_overrides.snapshot(armature, spring)

    out = os.path.abspath(a.out_blend)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out, copy=True, compress=True)
    bpy.ops.wm.open_mainfile(filepath=out)
    armature = vrm_bake_springs.spring_armature(bpy, a.armature)
    spring = armature.data.vrm_addon_extension.spring_bone1
    problems, largest = difference(written, spring_overrides.snapshot(armature, spring))
    if problems or max(largest.values()) > WRITTEN_TOLERANCE:
        raise SystemExit(f"書いた複製を読み戻すと、設定が違います: {'; '.join(problems) or largest}")
    report = {"schema_version": SCHEMA, "blender": bpy.app.version_string, "armature": armature.name, "overridden": overridden,
              "colliders": [counts[0], len(spring.colliders)], "collider_groups": [counts[1], len(spring.collider_groups)],
              "extended_colliders": sum(row["extended"] for row in written["colliders"]), "plane_fallback": fallback,
              "approximated_walls": walls, "read_back": largest}
    if a.out_vrm:
        try:
            from . import vrm_export
        except ImportError:
            import vrm_export
        scratch = os.path.join(a.work, "vrm_export.blend")
        vrm_export.main(["--blend", out, "--out-blend", scratch, "--out-vrm", a.out_vrm, "--report", scratch + ".json",
                         "--armature", armature.name])
        armature = vrm_bake_springs.spring_armature(bpy, a.armature)
        report["object_at_origin"] = bool(np.allclose(np.array(armature.matrix_world), np.eye(4), atol=1e-6))
        report["expected"] = spring_overrides.snapshot(armature, armature.data.vrm_addon_extension.spring_bone1)     # 工程が、書き出した VRM と比べる
    if a.compare:
        names, frames, left, springs = baked_places(bpy, a, a.blend, a.overrides, "source")
        _, _, right, _ = baked_places(bpy, a, out, "", "written")
        report["simulation"] = compare_places(names, left, right, frames, springs)
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"out_blend": out, "colliders": report["colliders"]}))


if __name__ == "__main__":
    main()
