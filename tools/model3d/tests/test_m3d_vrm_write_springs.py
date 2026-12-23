"""揺れものの設定を VRM へ書き残す工程（vrm.write_springs）: 書けない形を断る決め方、書いた設定と VRM の中身の比べ、合成の VRM での往復。"""
import copy
import json
import os
import struct
from types import SimpleNamespace as NS

import numpy as np
import pytest
from m3d_parameters import validator
from model3d import executor, vrm_springs
from model3d.blender_adapter import launcher, spring_overrides, vrm_write_springs
from model3d.io import ToolError, atomic_json, read_json
from model3d.ops import get, vrm_spring_ops

PLANE = {"shape": "plane", "bone": "head", "offset": [0, 0, 0], "normal": [0, 0, 2], "groups": ["head"]}
SPHERE = {"shape": "sphere", "bone": "head", "offset": [0, 0, 0], "radius": 0.1, "groups": ["head"]}


@pytest.mark.parametrize(("change", "match"), [
    ({"shape": "box"}, "表せません"), ({"shape": "ellipsoid"}, "表せません"), ({"shape": ["sphere"]}, "表せません"),
    ({"tail_radius": 0.2}, "当たり判定は"), ({"scale": [1, 2, 1]}, "当たり判定は"), ({"radius": 0}, "当たり判定は"), ({"inside": 1}, "inside"),
])
def test_shapes_the_specification_cannot_express_are_refused(change, match):
    spring_overrides.check_collider(SPHERE)
    with pytest.raises(ValueError, match=match):
        spring_overrides.check_overrides({"_colliders": [{**SPHERE, **change}]})


def test_a_plane_has_no_radius_no_inside_and_a_real_normal():
    spring_overrides.check_collider(PLANE)
    for change in ({"radius": 1}, {"inside": True}, {"normal": [0, 0, 0]}, {"size": [1, 1]}):
        with pytest.raises(ValueError):
            spring_overrides.check_collider({**PLANE, **change})


def test_pose_dependent_walls_are_refused_unless_an_approximation_is_chosen():
    overrides = {"_release_walls": [{"springs": ["skirt"], "group": "leg", "frames": [1, 5], "radius_to": 0.02}]}
    with pytest.raises(ValueError, match="表せません"):
        vrm_write_springs.check_writable(overrides)
    for mode in ("base", "released"):
        assert vrm_write_springs.check_writable(overrides, mode) is overrides
    with pytest.raises(ValueError, match="show_expanded"):
        vrm_write_springs.check_writable({"hair": {"show_expanded": 1}})


def test_overlapping_selectors_leave_the_later_value():
    """名前の選び方が重なるときは、後の指定が残る。詰められた値は、重ねていても断る。"""
    def spring(name):
        return NS(vrm_name=name, joints=[NS(stiffness=1.0, drag_force=0.5)])
    overrides = {"sleeve": {"stiffness": .2, "drag_force": .3}, "sleeve_L": {"stiffness": .4}}
    springs, overridden = NS(springs=[spring("sleeve_L"), spring("sleeve_R")]), {}
    spring_overrides.apply_joint_values(springs, overrides, overridden)
    vrm_write_springs.check_stored(springs, overrides)
    assert [item.joints[0].stiffness for item in springs.springs] == [.4, .2]
    assert overridden == {"sleeve_L": {"stiffness": .4, "drag_force": .3}, "sleeve_R": {"stiffness": .2, "drag_force": .3}}
    springs.springs[0].joints[0].stiffness = .35
    with pytest.raises(SystemExit, match="範囲の外"):
        vrm_write_springs.check_stored(springs, overrides)


def table():
    joint = {"node": "hair", "hit_radius": 0.01, "stiffness": 1.0, "gravity_power": 0.5, "gravity_dir": [0.0, 0.0, -1.0], "drag_force": 0.4}
    return {"colliders": [
        {"node": "head", "shape": "capsule", "inside": False, "extended": False, "points": [[0.0, -3.0, 2.5], [0.0, -3.0, 3.0]], "radius": 0.1},
        {"node": "head", "shape": "plane", "inside": False, "extended": True, "points": [[0.0, -3.0, 2.0]], "radius": 0.0, "normal": [0.0, -1.0, 0.0]},
        {"node": "head", "shape": "sphere", "inside": True, "extended": True, "points": [[0.5, -3.0, 2.0]], "radius": 0.3}],
        "groups": [{"name": "g", "colliders": [0, 1, 2]}], "springs": [{"name": "hair", "groups": ["g"], "joints": [joint]}]}


def document():
    """table() と同じ設定の VRM。頭の node は Y 軸のまわりに 180 度回してあり、骨から見た数字は世界の向きと違う。"""
    hidden = {"sphere": {"offset": [0, -10000, 0], "radius": 1e-5}}

    def extended(shape):
        return {"node": 1, "shape": hidden, "extensions": {vrm_springs.EXTENDED: {"specVersion": "1.0", "shape": shape}}}
    return {"asset": {"version": "2.0"}, "nodes": [{"name": "root", "translation": [0, 2, 3], "children": [1, 2]},
                                                   {"name": "head", "rotation": [0, 1, 0, 0]}, {"name": "hair"}],
            "extensions": {"VRMC_springBone": {"colliders": [
                {"node": 1, "shape": {"capsule": {"offset": [0, .5, 0], "tail": [0, 1, 0], "radius": .1}}},
                extended({"plane": {"offset": [0, 0, 0], "normal": [0, 0, -1]}}), extended({"sphere": {"offset": [-.5, 0, 0], "radius": .3, "inside": True}})],
                "colliderGroups": [{"name": "g", "colliders": [0, 1, 2]}],
                "springs": [{"name": "hair", "colliderGroups": [0], "joints": [{"node": 2, "hitRadius": .01, "gravityPower": .5, "dragForce": .4}]}]}}}


def write_vrm(path, content):
    body = json.dumps(content).encode()
    body += b" " * (-len(body) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body)
    return path


def test_the_exported_file_is_compared_in_world_space(tmp_path):
    problems, largest = vrm_write_springs.difference(table(), vrm_springs.read(write_vrm(tmp_path / "a.vrm", document())))
    assert problems == [] and max(largest.values()) < 1e-12


@pytest.mark.parametrize("change", [
    lambda d, s: s["colliders"][0]["shape"]["capsule"].update(radius=.11), lambda d, s: s["colliders"][0]["shape"]["capsule"].update(tail=[0, 1.01, 0]),
    lambda d, s: s["colliders"][1]["extensions"][vrm_springs.EXTENDED]["shape"]["plane"].update(normal=[0, 0, 1]),
    lambda d, s: s["colliders"][2]["extensions"][vrm_springs.EXTENDED]["shape"]["sphere"].update(inside=False),
    lambda d, s: s["colliders"][1].pop("extensions"), lambda d, s: s["colliders"].pop(), lambda d, s: s["springs"][0].pop("colliderGroups"),
    lambda d, s: s["springs"][0]["joints"][0].update(stiffness=.9), lambda d, s: s["springs"][0]["joints"][0].update(gravityDir=[0, 0, 1]),
    lambda d, s: d["nodes"][1].update(rotation=[0, 0, 0, 1])])
def test_every_kind_of_difference_in_the_file_is_noticed(tmp_path, change):
    content = document()
    change(content, content["extensions"]["VRMC_springBone"])
    problems, largest = vrm_write_springs.difference(table(), vrm_springs.read(write_vrm(tmp_path / "a.vrm", content)))
    assert problems or max(largest.values()) > vrm_spring_ops.VRM_TOLERANCE


def test_places_are_compared_over_every_frame():
    left = np.zeros((3, 2, 2, 3))
    right = left.copy()
    right[2, 1, 1, 0] = .02
    result = vrm_write_springs.compare_places(["a", "b"], left, right, [5, 6, 7], {"x": ["a"], "y": ["b"]})
    assert (result["largest_m"], result["at_frame"], result["at_bone"]) == (.02, 7, "b") and result["by_spring_m"] == {"x": 0, "y": .02}


def run_step(tmp_path, monkeypatch, report, overrides=None, parameters=None, outputs=("blend", "report")):
    def fake(blender, script, blend, args, **options):
        (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return {"blender_version": "5.2.4", "seconds": 1.0}
    monkeypatch.setattr(launcher, "run_blender", fake)
    monkeypatch.setattr(vrm_spring_ops, "_blender", lambda *_: "blender")
    atomic_json(tmp_path / "overrides.json", overrides or {})
    context = type("Context", (), {"tools": {}, "step_dir": tmp_path, "recipe_dir": tmp_path})
    return get("vrm.write_springs").function({"blend": tmp_path / "a.blend", "overrides": tmp_path / "overrides.json"}, parameters or {},
                                             {name: tmp_path / f"{name}.json" for name in outputs}, context)


SIMULATION = {"largest_m": 0.0, "mean_m": 0.0, "at_frame": 1, "at_bone": "hair"}
WALLS = {"_release_walls": [{"springs": ["hair"], "group": "head", "frames": [1, 5], "radius_to": 0.02}]}


def test_an_exact_copy_that_sways_differently_fails(tmp_path, monkeypatch):
    done = run_step(tmp_path, monkeypatch, {"approximated_walls": [], "simulation": SIMULATION})
    assert not done.review and done.unresolved == []
    with pytest.raises(ToolError, match="違います"):
        run_step(tmp_path, monkeypatch, {"approximated_walls": [], "simulation": {**SIMULATION, "largest_m": 0.001}})


def test_an_approximation_always_asks_for_review_with_its_error(tmp_path, monkeypatch):
    walls = [{"springs": ["hair"], "mode": "base", "largest_radius_gap_m": 0.07}]
    done = run_step(tmp_path, monkeypatch, {"approximated_walls": walls, "simulation": {**SIMULATION, "largest_m": 0.03}}, WALLS, {"release_walls": "base"})
    assert done.review and "0.07" in done.unresolved[0] and "0.03" in done.unresolved[1]
    done = run_step(tmp_path, monkeypatch, {"approximated_walls": walls}, WALLS, {"release_walls": "base", "compare": False})
    assert done.review and "測っていません" in done.unresolved[1]
    with pytest.raises(ToolError, match="表せません"):
        run_step(tmp_path, monkeypatch, {}, WALLS)


def test_an_export_of_a_turned_character_asks_for_review(tmp_path, monkeypatch):
    monkeypatch.setattr(vrm_spring_ops, "_check_vrm", lambda *_: ({}, []))
    report = {"approximated_walls": [], "expected": {}, "object_at_origin": False}
    done = run_step(tmp_path, monkeypatch, report, outputs=("blend", "report", "vrm"))
    assert done.review and "物体" in done.unresolved[0]
    assert not run_step(tmp_path, monkeypatch, {**report, "object_at_origin": True}, outputs=("blend", "report", "vrm")).review


def test_parameters_are_checked(tmp_path, monkeypatch):
    validator("vrm.write_springs").validate({"release_walls": "released", "plane_fallback": "sphere", "compare": False, "cuts": [5]})
    for bad in ({"release_walls": "auto"}, {"plane_fallback": 1}, {"compare": 1}, {"cuts": [0]}, {"unknown": 1}):
        with pytest.raises(ToolError):
            run_step(tmp_path, monkeypatch, {}, parameters=bad)


def test_snapshots_differ_when_a_value_changes():
    changed = copy.deepcopy(table())
    changed["springs"][0]["joints"][0]["drag_force"] = 0.5
    assert vrm_write_springs.difference(table(), table())[0] == [] and vrm_write_springs.difference(table(), changed)[1]["joint_value"] == pytest.approx(.1)


BUILD = r"""
import sys
import bpy
from mathutils import Quaternion, Vector

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
bpy.ops.icyp.make_basic_armature()
rig = bpy.context.object
extension = rig.data.vrm_addon_extension
extension.spec_version = "1.0"
human = extension.vrm1.humanoid.human_bones
if not human.head.node.bone_name:
    bpy.ops.vrm.assign_vrm1_humanoid_human_bones_automatically(armature_object_name=rig.name)
head = human.head.node.bone_name
bpy.ops.object.mode_set(mode="EDIT")
bones, parent = rig.data.edit_bones, rig.data.edit_bones[head]
top = parent.tail.copy()
for index in range(4):
    bone = bones.new(f"hair{index}")
    bone.head = top + Vector((0.02, 0.1, -0.08 * index))
    bone.tail = bone.head + Vector((0, 0, -0.08))
    bone.parent, bone.use_connect = parent, index > 0
    parent = bone
bpy.ops.object.mode_set(mode="OBJECT")
mesh = bpy.data.meshes.new("body")
mesh.from_pydata([(0, 0, 1), (0.1, 0, 1), (0, 0, 1.1)], [], [(0, 1, 2)])
body = bpy.data.objects.new("body", mesh)
bpy.context.scene.collection.objects.link(body)
body.parent = rig
body.vertex_groups.new(name=head).add([0, 1, 2], 1, "REPLACE")
body.modifiers.new("rig", "ARMATURE").object = rig
springs = extension.spring_bone1
bpy.ops.vrm.add_spring_bone1_collider(armature_object_name=rig.name)
springs.colliders[0].node.bone_name = head
springs.colliders[0].shape.sphere.radius = 0.09
bpy.ops.vrm.add_spring_bone1_collider_group(armature_object_name=rig.name)
springs.collider_groups[0].vrm_name = "head"
bpy.ops.vrm.add_spring_bone1_collider_group_collider(armature_object_name=rig.name, collider_group_index=0)
springs.collider_groups[0].colliders[0].collider_uuid = springs.colliders[0].uuid
bpy.ops.vrm.add_spring_bone1_spring(armature_object_name=rig.name)
springs.springs[0].vrm_name = "hair"
for index in range(4):
    bpy.ops.vrm.add_spring_bone1_spring_joint(armature_object_name=rig.name, spring_index=0)
    joint = springs.springs[0].joints[index]
    joint.node.bone_name, joint.stiffness, joint.gravity_power, joint.drag_force, joint.hit_radius = f"hair{index}", 0.5, 0.3, 0.3, 0.01
bpy.ops.vrm.add_spring_bone1_spring_collider_group(armature_object_name=rig.name, spring_index=0)
springs.springs[0].collider_groups[0].collider_group_uuid = springs.collider_groups[0].uuid
extension.vrm1.meta.vrm_name = "synthetic"
extension.vrm1.meta.authors.add().value = "synthetic"
scene = bpy.context.scene
scene.frame_start, scene.frame_end, scene.render.fps = 1, 24, 24
for bone in rig.pose.bones:
    bone.rotation_mode = "QUATERNION"
rig.rotation_mode = "XYZ"
for frame, turn in ((1, 0.0), (8, 0.9), (16, -0.9), (24, 0.3)):       # 物体ごと回す（VRM を読み直しても同じ動きを付けられる）
    rig.rotation_euler = (turn, 0.6 * turn, 0)
    rig.keyframe_insert("rotation_euler", frame=frame)
scene.frame_set(1)
print("HEAD", head)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
# 書いた .blend と、書き出した VRM を読み直したものに同じ動きを付けて焼き、関節の位置を比べる
REIMPORT = r"""
import json, sys
import bpy
adapter, written, vrm, work = sys.argv[-4:]
sys.path.insert(0, adapter)
import vrm_write_springs as w

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
assert bpy.ops.import_scene.vrm(filepath=vrm) == {"FINISHED"}
rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
rig.rotation_mode = "XYZ"
for frame, turn in ((1, 0.0), (8, 0.9), (16, -0.9), (24, 0.3)):
    rig.rotation_euler = (turn, 0.6 * turn, 0)
    rig.keyframe_insert("rotation_euler", frame=frame)
scene = bpy.context.scene
scene.frame_start, scene.frame_end, scene.render.fps = 1, 24, 24
bpy.ops.wm.save_as_mainfile(filepath=work + "/reimported.blend")
a = w.parse_args(["--blend", "-", "--overrides", "-", "--out-blend", "-", "--report", "-", "--work", work])
names, frames, left, springs = w.baked_places(bpy, a, written, "", "left")
_, _, right, _ = w.baked_places(bpy, a, work + "/reimported.blend", "", "right")
# 読み直すと、いちばん先の骨の長さは VRM に残らない（子の無い骨）。骨の頭だけを比べる
left = [[[head, head] for head, _ in frame] for frame in left]
right = [[[head, head] for head, _ in frame] for frame in right]
json.dump(w.compare_places(names, left, right, frames, springs), open(work + "/reimported.json", "w"))
"""


@pytest.mark.blender
@pytest.mark.skipif(not (os.getenv("MODEL3D_BLENDER") and os.getenv("BLENDER_USER_EXTENSIONS")),
                    reason="MODEL3D_BLENDER と BLENDER_USER_EXTENSIONS を指定すると実行します")
def test_a_written_copy_sways_like_the_overrides_in_blender_and_after_reimport(tmp_path):
    blender, extensions = os.environ["MODEL3D_BLENDER"], os.environ["BLENDER_USER_EXTENSIONS"]
    addons = ("bl_ext.user_default.vrm",)
    script, source = tmp_path / "build.py", tmp_path / "source.blend"
    script.write_text(BUILD, encoding="utf-8")
    launcher.run_blender(blender, script, None, [source], log=tmp_path / "build.log", addons=addons, extensions=extensions)
    head = next(line.split(" ", 1)[1].strip() for line in (tmp_path / "build.log").read_text(encoding="utf-8", errors="replace").splitlines()
                if line.startswith("HEAD "))
    before = source.read_bytes()
    place = {"bone": head, "groups": ["head"]}
    exact = {"hair": {"stiffness": 0.2, "gravity_power": 0.8, "gravity_dir": [0.2, 0, -1]}, "_colliders": [
        {**place, "offset": [-0.03, 0.0, -0.09], "tail": [0.05, 0.0, -0.09], "radius": 0.03},
        {**place, "shape": "plane", "offset": [0, 0, -0.09], "normal": [0, 0, -1]},
        {**place, "shape": "sphere", "inside": True, "offset": [0, 0, 0], "radius": 0.24}]}
    walls = {"_release_walls": [{"springs": ["hair"], "group": "head", "frames": [6, 14], "radius_to": 0.16, "ease_in_s": 0}]}

    def run(name, overrides, parameters, outputs=("blend", "report")):
        atomic_json(tmp_path / f"{name}.json", overrides)
        recipe = {"schema_version": "model3d-recipe/0.1", "name": name,
                  "inputs": {"blend": {"path": source.name}, "overrides": {"path": f"{name}.json"}}, "steps": [
                      {"id": "write", "operation": "vrm.write_springs", "inputs": {"blend": "$inputs.blend", "overrides": "$inputs.overrides"},
                       "parameters": {**parameters, "blender": blender, "blender_extensions": extensions}, "outputs": {key: f"out.{'json' if key == 'report' else key}" for key in outputs}}]}
        atomic_json(tmp_path / f"{name}_recipe.json", recipe)
        done = executor.run_recipe(tmp_path / f"{name}_recipe.json", tmp_path / f"{name}_runs")["steps"]["write"]
        assert done["status"] != "failed", done.get("error")
        return done

    done = run("exact", exact, {"plane_fallback": "sphere"}, ("blend", "report", "vrm"))
    report, artifacts = read_json(done["artifacts"]["report"]), done["artifacts"]
    assert done["status"] == "succeeded"
    assert report["simulation"]["largest_m"] == 0 and report["extended_colliders"] == 2 and report["plane_fallback"]["gap_m_at_1m"] == 5e-4
    assert max(report["vrm_read_back"].values()) < 1e-5 and source.read_bytes() == before
    for name, overrides, parameters, least in (("base", walls, {"release_walls": "base"}, .005), ("none", {}, {}, 0)):
        done = run(name, overrides, parameters)
        assert done["status"] == ("needs_review" if least else "succeeded")
        assert read_json(done["artifacts"]["report"])["simulation"]["largest_m"] >= least
    script.write_text(REIMPORT, encoding="utf-8")
    adapter = os.path.dirname(vrm_write_springs.__file__)
    launcher.run_blender(blender, script, None, [adapter, artifacts["blend"], artifacts["vrm"], tmp_path], log=tmp_path / "again.log",
                         addons=addons, extensions=extensions)
    again = read_json(tmp_path / "reimported.json")
    assert again["joints"] == 4 and again["largest_m"] < 1e-3
