"""揺れものの設定の上書き（vrm.bake_springs の overrides）を確かめて、.blend の VRM の設定（VRM Add-on の spring_bone1）に当てる。

焼く間だけ使う台本（vrm_bake_springs.py）と、複製へ書き残す台本（vrm_write_springs.py）が同じ関数を使う。書き方は
vrm_bake_springs.py の頭書き。Blender の中でも外でも読める（bpy は渡されたものを使う）。

当たりの形（_colliders の shape。省くとカプセル）は、VRM の仕様で表せるものだけ:
- 球・カプセル（VRMC_springBone 1.0）: offset・tail は骨から見た座標、radius は端まで同じ太さ。
- 平面と、inside（中に閉じ込める球・カプセル）は VRMC_springBone_extended_collider 1.0。平面は限りがなく、normal の向く側に出す。
"""
import math

RELEASE_KEYS = {"springs", "group", "bones", "frames", "reference", "on_deg", "off_deg", "radius_to", "ease_in_s", "ease_out_s",
                "guard_bone", "guard_radius_from", "guard_radius_scale"}
# 壁をゆるめるときの既定（3 作目の VRM のダンスで使った値。小さくする・戻す秒と、見張りの当たりのふだんの半径と倍率）
RELEASE_DEFAULTS = {"ease_in_s": 0.2, "ease_out_s": 0.3, "guard_radius_from": 0.01, "guard_radius_scale": 1.0}

JOINT_VALUES = ("hit_radius", "stiffness", "gravity_power", "gravity_dir", "drag_force")


def humanoid_bone(armature, role):
    """VRM Add-on の人型の骨の割り当て（VRM 1.0）で、役割 role（hips など）に割り当てた骨の名前。無ければ ""。"""
    extension = getattr(armature.data, "vrm_addon_extension", None)
    human_bones = getattr(getattr(getattr(extension, "vrm1", None), "humanoid", None), "human_bones", None)
    node = getattr(getattr(human_bones, role, None), "node", None)
    return getattr(node, "bone_name", "") or ""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _vector(value):
    return isinstance(value, list) and len(value) == 3 and all(_number(v) for v in value)


def _finite(value):
    return _number(value) and math.isfinite(value)


def _names(value):
    return isinstance(value, list) and bool(value) and all(isinstance(name, str) and name for name in value)


def check_release(spec, position):
    """_release_walls の 1 つ（壁をゆるめる指定）を確かめる。おかしければ ValueError。"""
    label = f"_release_walls[{position}]"
    if not isinstance(spec, dict):
        raise ValueError(f"{label} は辞書にしてください: {spec!r}")
    unknown = sorted(set(spec) - RELEASE_KEYS)
    if unknown:
        raise ValueError(f"{label} の知らない鍵: {unknown}（使えるのは {sorted(RELEASE_KEYS)}）")
    if not _names(spec.get("springs")):
        raise ValueError(f"{label} の springs は、ゆるめる揺れものの名前に含まれる文字（空でない）の並びにしてください: {spec.get('springs')!r}")
    if not isinstance(spec.get("group"), str) or not spec["group"]:
        raise ValueError(f"{label} の group は、当たりの組の名前に含まれる文字（空でない）にしてください: {spec.get('group')!r}")
    if ("bones" in spec) == ("frames" in spec):
        raise ValueError(f"{label} には bones（見張る骨）か frames（コマの区間）のどちらか 1 つを書いてください")
    if "bones" in spec:
        if not _names(spec["bones"]):
            raise ValueError(f"{label} の bones は、見張る骨の名前（空でない）の並びにしてください: {spec['bones']!r}")
        on, off = spec.get("on_deg"), spec.get("off_deg")
        if not (_finite(on) and _finite(off) and 0 <= off <= on <= 180):
            raise ValueError(f"{label} の on_deg と off_deg は 0 ≤ off_deg ≤ on_deg ≤ 180 の角度にしてください: {on!r}, {off!r}")
        if "reference" in spec and not (isinstance(spec["reference"], str) and spec["reference"]):
            raise ValueError(f"{label} の reference は基準の骨の名前にしてください: {spec['reference']!r}")
    else:
        frames = spec["frames"]
        if not (isinstance(frames, list) and len(frames) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in frames)
                and frames[0] <= frames[1]):
            raise ValueError(f"{label} の frames は [最初, 最後]（Blender のコマ番号。最初 ≤ 最後）にしてください: {frames!r}")
        extra = sorted({"on_deg", "off_deg", "reference"} & set(spec))
        if extra:
            raise ValueError(f"{label} の {extra} は bones（見張る骨）と一緒のときだけ使えます")
    if not (_finite(spec.get("radius_to")) and spec["radius_to"] > 0):
        raise ValueError(f"{label} の radius_to は、小さくした球の半径（m。正の数）にしてください: {spec.get('radius_to')!r}")
    for key in ("ease_in_s", "ease_out_s"):
        if key in spec and not (_finite(spec[key]) and spec[key] >= 0):
            raise ValueError(f"{label} の {key} は秒（0 以上）にしてください: {spec[key]!r}")
    if "guard_bone" in spec and not (isinstance(spec["guard_bone"], str) and spec["guard_bone"]):
        raise ValueError(f"{label} の guard_bone は見張りの当たりを付ける骨の名前にしてください: {spec['guard_bone']!r}")
    for key in ("guard_radius_from", "guard_radius_scale"):
        if key in spec:
            if "guard_bone" not in spec:
                raise ValueError(f"{label} の {key} は guard_bone（見張りの当たり）と一緒に使ってください")
            if not (_finite(spec[key]) and spec[key] > 0):
                raise ValueError(f"{label} の {key} は正の数にしてください: {spec[key]!r}")
    return spec


SHAPES = {"capsule": {"offset", "tail", "radius"}, "sphere": {"offset", "radius"}, "plane": {"offset", "normal"}}


def collider_shape(spec):
    """_colliders の 1 つの、形の名前と、中に閉じ込めるか。"""
    return spec.get("shape", "capsule"), bool(spec.get("inside", False))


def check_collider(spec):
    """_colliders の 1 つを確かめる。VRM の仕様に無い形は、近い形に置き換えずに止める。"""
    shape = spec.get("shape", "capsule") if isinstance(spec, dict) else "capsule"
    if not isinstance(shape, str) or shape not in SHAPES:
        raise ValueError(f"_colliders の shape {shape!r} は VRM の揺れものの当たりで表せません（使えるのは {'・'.join(SHAPES)}。"
                         "箱・楕円体・広さに限りのある面・両端の太さが違うカプセルは仕様にありません）")
    keys = SHAPES[shape] | {"bone", "groups"}
    if not isinstance(spec, dict) or set(spec) - {"shape", "inside"} != keys or not isinstance(spec["bone"], str) \
            or not all(_vector(spec[key]) for key in keys & {"offset", "tail", "normal"}) \
            or ("radius" in keys and (not _number(spec["radius"]) or spec["radius"] <= 0)) or not isinstance(spec["groups"], list) \
            or not spec["groups"] or not all(isinstance(group, str) for group in spec["groups"]):
        values = {"capsule": "offset と tail（数 3 つ）・radius（正の数）", "sphere": "offset（数 3 つ）・radius（正の数）",
                  "plane": "offset と normal（数 3 つ）"}[shape]
        raise ValueError(f"_colliders の当たり判定は bone（骨の名前）・{values}・groups（揺れものの当たりの組の名前の並び）にしてください: {spec!r}")
    if not isinstance(spec.get("inside", False), bool) or (shape == "plane" and "inside" in spec):
        raise ValueError(f"_colliders の inside は、球とカプセルの true・false にしてください: {spec!r}")
    if shape == "plane" and not (all(math.isfinite(value) for value in spec["normal"]) and math.hypot(*spec["normal"]) > 1e-6):
        raise ValueError(f"_colliders の平面の normal は 0 でない向きにしてください: {spec!r}")


def check_overrides(overrides):
    """上書きの JSON の形を確かめる。おかしければ ValueError（Blender を起動する前に、工程からも呼ぶ）。"""
    if not isinstance(overrides, dict):
        raise ValueError("上書きは JSON のオブジェクトにしてください")
    for key, values in overrides.items():
        if key == "_capsule_radius":
            if not isinstance(values, dict) or not all(_number(v) and v > 0 for v in values.values()):
                raise ValueError("_capsule_radius は {骨の名前に含まれる文字: 半径（正の数）} にしてください")
        elif key == "_colliders":
            if not isinstance(values, list):
                raise ValueError("_colliders は当たり判定の並びにしてください")
            for spec in values:
                check_collider(spec)
        elif key == "_release_walls":
            if not isinstance(values, list) or not values:
                raise ValueError("_release_walls は、壁をゆるめる指定（1 つ以上）の並びにしてください")
            for position, spec in enumerate(values):
                check_release(spec, position)
        elif key.startswith("_"):
            continue                                            # 書き手のメモなど
        elif not isinstance(values, dict) or not all(isinstance(name, str) and (_number(value) or _vector(value))
                                                     for name, value in values.items()):
            raise ValueError(f"揺れもの {key!r} の上書きは {{関節の設定の名前: 数（向きは数 3 つ）}} にしてください")
    return overrides


def apply_joint_values(spring, overrides, overridden):
    """揺れものの名前で選んだ関節の設定を上書きする。"""
    names = [item.vrm_name for item in spring.springs]
    for key, values in overrides.items():
        if key.startswith("_"):
            continue
        matched = [item for item in spring.springs if key in item.vrm_name]
        if not matched:
            raise SystemExit(f"上書きの {key!r} を名前に含む揺れものがありません（あるもの: {names}）")
        for item in matched:
            for joint in item.joints:
                for name, value in values.items():
                    if not hasattr(joint, name):
                        raise SystemExit(f"揺れものの関節に {name!r} という設定はありません（{item.vrm_name}）")
                    setattr(joint, name, value)
            overridden[item.vrm_name] = {**overridden.get(item.vrm_name, {}), **values}


def apply_capsule_radius(bpy, spring, radii, overridden):
    """今あるカプセルの当たり判定の太さを変える。"""
    for key, radius in radii.items():
        hit = []
        for collider in spring.colliders:
            if key in collider.node.bone_name and collider.shape_type == "Capsule":
                collider.shape.capsule.radius = radius
                hit.append(f"{collider.node.bone_name}={radius}")
        if not hit:
            raise SystemExit(f"_capsule_radius の {key!r} を骨の名前に含むカプセルの当たり判定がありません")
        overridden.setdefault("_capsule_radius", []).extend(hit)
        bpy.context.view_layer.update()


def add_collider(bpy, armature, spring, spec):
    """_colliders の 1 つの当たりを足して返す。平面と inside は拡張（extended collider）を使う。"""
    shape, inside = collider_shape(spec)
    collider = spring.add_collider(bpy.context, armature)
    collider.node.bone_name = spec["bone"]
    collider.shape_type = "Capsule" if shape == "capsule" else "Sphere"
    target = getattr(collider.shape, shape, None)
    if inside or shape == "plane":
        extended = collider.extensions.vrmc_spring_bone_extended_collider
        extended.shape_type = f"extended{shape.capitalize()}"
        extended.enabled = True
        target = getattr(extended.shape, shape)
        if inside:
            target.inside = True
    bpy.context.view_layer.update()
    assert target is not None
    target.offset = spec["offset"]
    if shape == "capsule":
        target.tail = spec["tail"]
    if shape == "plane":
        length = math.hypot(*spec["normal"])                   # 仕様は長さ 1（向きは変わらない）
        target.normal = [value / length for value in spec["normal"]]
    else:
        target.radius = spec["radius"]
    bpy.context.view_layer.update()
    return collider


def apply_colliders(bpy, armature, spring, specs, overridden):
    """当たり判定を足して、挙げた組に入れる。"""
    for spec in specs:
        if spec["bone"] not in armature.data.bones:
            raise SystemExit(f"_colliders の骨がありません: {spec['bone']}")
        groups = []
        for group_name in spec["groups"]:
            group = next((candidate for candidate in spring.collider_groups if candidate.vrm_name == group_name), None)
            if group is None:
                raise SystemExit(f"_colliders の当たりの組がありません: {group_name}")
            groups.append(group)
        collider = add_collider(bpy, armature, spring, spec)
        for group in groups:
            group.add_collider().collider_uuid = collider.uuid
        overridden.setdefault("_colliders", []).append(f'{spec["bone"]} → {", ".join(spec["groups"])}')


def is_sphere(collider):
    """球の当たりか（拡張の平面は、もとの形が球のままなので除く）。"""
    extended = getattr(getattr(collider, "extensions", None), "vrmc_spring_bone_extended_collider", None)
    plane = extended is not None and extended.enabled and extended.shape_type == "extendedPlane"
    return collider.shape_type == "Sphere" and not plane


def find_walls(spring, spec, guard_groups):
    """springs の揺れものが使う、名前に group を含む当たりの組の球を、(一覧の中の番号, 元の半径) の並びにする。"""
    group_names = {group.uuid: group.vrm_name for group in spring.collider_groups}
    index_by_uuid = {collider.uuid: index for index, collider in enumerate(spring.colliders)}
    group_by_uuid = {group.uuid: group for group in spring.collider_groups}
    walls = []
    for item in spring.springs:
        if not any(key in item.vrm_name for key in spec["springs"]):
            continue
        for reference in item.collider_groups:
            if reference.collider_group_uuid in guard_groups:   # 前の指定で足した見張りの当たりは、壁に数えない
                continue
            if spec["group"] not in group_names.get(reference.collider_group_uuid, ""):
                continue
            for member in group_by_uuid[reference.collider_group_uuid].colliders:
                index = index_by_uuid.get(member.collider_uuid)
                if index is not None and is_sphere(spring.colliders[index]) and all(index != w[0] for w in walls):
                    walls.append((index, spring.colliders[index].shape.sphere.radius))
    return walls


def watched_bones(armature, spec, label):
    """見張る骨と、基準の骨から見た静止の姿勢の向き。→ (並び, 基準の骨)"""
    watched, reference_bone = [], ""
    if "bones" in spec:
        reference_bone = spec.get("reference") or humanoid_bone(armature, "hips")
        if not reference_bone:
            raise SystemExit(f"{label}: 基準の骨が決まりません（VRM の人型の hips の割り当てがありません。reference で選んでください）")
        missing = [name for name in [reference_bone, *spec["bones"]] if name not in armature.data.bones]
        if missing:
            raise SystemExit(f"{label}: 骨がありません: {missing}")
        reference_rest = armature.data.bones[reference_bone].matrix_local.to_3x3().inverted()
        for name in spec["bones"]:
            bone = armature.data.bones[name]
            watched.append((name, reference_rest @ (bone.tail_local - bone.head_local).normalized()))
    return watched, reference_bone


def add_guards(bpy, armature, spring, spec, position, walls, settings, guard_groups):
    """見張りの当たり: ゆるめる球と同じ球を、静止の姿勢の位置のまま guard_bone に付けたもの。ゆるめている間だけ大きくする。
    → (当たりの (番号, 大きくしたときの半径) の並び, 作った組の識別子)"""
    from mathutils import Vector

    guards, guard_group = [], ""
    if not spec.get("guard_bone"):
        return guards, guard_group
    guard_bone = spec["guard_bone"]
    if guard_bone not in armature.data.bones:
        raise SystemExit(f"_release_walls[{position}]: 見張りの当たりを付ける骨がありません: {guard_bone}")
    places = []
    for index, base in walls:
        collider = spring.colliders[index]
        rest_place = armature.data.bones[collider.node.bone_name].matrix_local @ Vector(collider.shape.sphere.offset)
        places.append((tuple(armature.data.bones[guard_bone].matrix_local.inverted() @ rest_place), base))
    bpy.ops.vrm.add_spring_bone1_collider_group(armature_object_name=armature.name)
    group_index = len(spring.collider_groups) - 1
    spring.collider_groups[group_index].vrm_name = f"model3d_release_guard_{position}"
    guard_group = spring.collider_groups[group_index].uuid         # 外すときは名前でなく、作った組の識別子で探す
    guard_groups.add(guard_group)
    for place, base in places:
        bpy.ops.vrm.add_spring_bone1_collider(armature_object_name=armature.name)
        index = len(spring.colliders) - 1
        spring.colliders[index].node.bone_name = guard_bone
        spring.colliders[index].shape_type = "Sphere"
        bpy.context.view_layer.update()
        spring.colliders[index].shape.sphere.offset = place
        spring.colliders[index].shape.sphere.radius = settings["guard_radius_from"]
        bpy.ops.vrm.add_spring_bone1_collider_group_collider(armature_object_name=armature.name, collider_group_index=group_index)
        spring.collider_groups[group_index].colliders[-1].collider_uuid = spring.colliders[index].uuid
        guards.append((index, base * settings["guard_radius_scale"]))
    for spring_index, item in enumerate(spring.springs):
        if any(key in item.vrm_name for key in spec["springs"]):
            bpy.ops.vrm.add_spring_bone1_spring_collider_group(armature_object_name=armature.name, spring_index=spring_index)
            item.collider_groups[-1].collider_group_uuid = spring.collider_groups[group_index].uuid
    bpy.context.view_layer.update()
    return guards, guard_group


def apply_releases(bpy, scene, armature, spring, specs, overridden):
    """壁をゆるめる指定を確かめ、見張りの当たりを足して、コマごとの状態の入れ物にする（大きさはまだ変えない）。"""
    names = [item.vrm_name for item in spring.springs]
    # 壁をゆるめる（_release_walls）: 当たりの形は一覧の中の番号で持つ（見張りの当たりを足すと、前に取った参照が使えなくなるため）
    releases, taken, guard_groups = [], set(), set()
    for position, spec in enumerate(specs):
        label = f"_release_walls[{position}]"
        if not any(any(key in item.vrm_name for key in spec["springs"]) for item in spring.springs):
            raise SystemExit(f"{label}: {spec['springs']} を名前に含む揺れものがありません（あるもの: {names}）")
        walls = find_walls(spring, spec, guard_groups)
        if not walls:
            raise SystemExit(f"{label}: {spec['springs']} の揺れものが使う、名前に {spec['group']!r} を含む当たりの組に、球の当たりがありません")
        shared = sorted(index for index, _ in walls if index in taken)
        if shared:
            raise SystemExit(f"{label}: ほかの指定と同じ球の当たり（番号 {shared}）をゆるめようとしています")
        taken.update(index for index, _ in walls)
        if "frames" in spec and not scene.frame_start <= spec["frames"][0] <= spec["frames"][1] <= scene.frame_end:
            raise SystemExit(f"{label}: frames {spec['frames']} が、シーンのコマの範囲（{scene.frame_start}〜{scene.frame_end}）の中にありません")
        watched, reference_bone = watched_bones(armature, spec, label)
        settings = {**RELEASE_DEFAULTS, **{key: spec[key] for key in RELEASE_DEFAULTS if key in spec}}
        guards, guard_group = add_guards(bpy, armature, spring, spec, position, walls, settings, guard_groups)
        releases.append({"spec": spec, "settings": settings, "walls": walls, "guards": guards, "guard_group": guard_group,
                         "watched": watched, "reference": reference_bone, "on": False, "amount": 0.0, "frames": [], "largest": 0.0})
        overridden.setdefault("_release_walls", []).append(
            f"{spec['springs']}: 球 {len(walls)} 個（半径 {sorted({round(w[1], 3) for w in walls})} → {spec['radius_to']}）、見張りの当たり {len(guards)} 個")
    return releases


def set_release(spring, release, smooth):
    """壁の球と見張りの当たりを、ゆるめ具合 smooth（0〜1）の大きさにする。"""
    spec, small = release["spec"], release["settings"]["guard_radius_from"]
    for index, base in release["walls"]:
        spring.colliders[index].shape.sphere.radius = base + (spec["radius_to"] - base) * smooth
    for index, full in release["guards"]:
        spring.colliders[index].shape.sphere.radius = small + (full - small) * smooth


def apply_overrides(bpy, armature, spring, overrides):
    """関節の設定・カプセルの太さ・足す当たりを当てる。→ 報告に書く、上書きしたもの"""
    overridden = {}
    apply_joint_values(spring, overrides, overridden)
    apply_capsule_radius(bpy, spring, overrides.get("_capsule_radius", {}), overridden)
    apply_colliders(bpy, armature, spring, overrides.get("_colliders", []), overridden)
    return overridden


def shape_of(collider):
    """当たりの (形, inside, 拡張か, 形の設定)。"""
    extended = collider.extensions.vrmc_spring_bone_extended_collider
    if extended.enabled:
        kind = extended.shape_type.removeprefix("extended").lower()
        shape = getattr(extended.shape, kind)
        return kind, bool(getattr(shape, "inside", False)), True, shape
    kind = collider.shape_type.lower()
    return kind, False, False, getattr(collider.shape, kind)


def snapshot(armature, spring):
    """VRM の揺れものの設定を、静止の姿勢の世界の座標（Blender。Z が上、m）の数字にする。VRM に書き出されない、骨の無い当たりと
    空の組は入れない。"""
    from mathutils import Vector

    bones, colliders, index = armature.data.bones, [], {}
    for collider in spring.colliders:
        if collider.node.bone_name not in bones:
            continue
        kind, inside, extended, shape = shape_of(collider)
        rest = armature.matrix_world @ bones[collider.node.bone_name].matrix_local
        row = {"node": collider.node.bone_name, "shape": kind, "inside": inside, "extended": extended,
               "points": [list(rest @ Vector(shape.offset))], "radius": 0.0 if kind == "plane" else float(shape.radius)}
        if kind == "capsule":
            row["points"].append(list(rest @ Vector(shape.tail)))
        if kind == "plane":
            row["normal"] = list(rest.to_quaternion() @ Vector(shape.normal))
        index[collider.uuid] = len(colliders)
        colliders.append(row)
    groups = {group.uuid: {"name": group.vrm_name, "colliders": [index[ref.collider_uuid] for ref in group.colliders
                                                                  if ref.collider_uuid in index]} for group in spring.collider_groups}
    groups = {key: group for key, group in groups.items() if group["colliders"]}
    springs = [{"name": item.vrm_name, "groups": [groups[ref.collider_group_uuid]["name"] for ref in item.collider_groups
                                                  if ref.collider_group_uuid in groups],
                "joints": [{"node": joint.node.bone_name,
                            **{name: (list(joint.gravity_dir) if name == "gravity_dir" else float(getattr(joint, name)))
                               for name in JOINT_VALUES}} for joint in item.joints if joint.node.bone_name in bones]}
               for item in spring.springs]
    return {"colliders": colliders, "groups": list(groups.values()), "springs": [item for item in springs if item["joints"]]}
