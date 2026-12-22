"""Select the rig that Blender actually evaluates for secondary motion."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace as Item

import pytest
from model3d import executor
from model3d.blender_adapter import secondary_rig
from model3d.io import ToolError, atomic_json
from model3d.ops import motion_ops


def rig(name, action=None, slot=None):
    return Item(type="ARMATURE", name=name, animation_data=Item(action=action, action_slot=slot))


def test_select_in_layer_and_refuse_ambiguous_or_unavailable_targets():
    select = secondary_rig.select_armature
    first, second = rig("One"), rig("Two")
    layer = Item(objects=[Item(type="MESH", name="Body"), first])
    assert select(layer, None) is first
    for name in ("Two", "Body"):
        with pytest.raises(SystemExit, match="ビューレイヤー"):
            select(layer, name)
    layer.objects.append(second)
    assert select(layer, "Two") is second
    with pytest.raises(SystemExit, match="armature"):
        select(layer, None)
    with pytest.raises(SystemExit, match="0 個"):
        select(Item(objects=[]), None)


def test_secondary_motion_does_not_edit_a_shared_action_or_fit_another_body():
    a, b = rig("One", "move", 1), rig("Two", "move", 1)
    with pytest.raises(SystemExit, match="共有"):
        secondary_rig.check_action(a, [a, b])
    secondary_rig.check_action(a, [a, rig("Two", "move", 2)])
    secondary_rig.check_action(a, [a, rig("Two", "other", 1)])
    mesh = Item(parent=None, modifiers=[Item(type="ARMATURE", object=a)])
    assert not secondary_rig.other_rig(mesh, a)
    assert secondary_rig.other_rig(mesh, b)
    assert secondary_rig.other_rig(Item(parent=b, modifiers=[]), a)


def test_nla_meta_strips_are_checked_by_action_and_slot():
    a, b = rig("One", "move", 1), rig("Two")
    clip = Item(action="move", action_slot=2)
    b.animation_data.nla_tracks = [Item(strips=[Item(strips=[clip])])]
    secondary_rig.check_action(a, [a, b])
    clip.action_slot = 1
    with pytest.raises(SystemExit, match="共有"):
        secondary_rig.check_action(a, [a, b])


def test_reject_mismatched_bake_report():
    for report in ({}, {"armature": "Another"}):
        with pytest.raises(ToolError, match="一致"):
            motion_ops._check_armature(report, {"armature": "Dancer"})


def blender_script(blender, script, body):
    script.write_text(body, encoding="utf-8")
    result = subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def rig_files(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("secondary")
    blender = os.environ.get("MODEL3D_TEST_BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("実 Blender がありません（MODEL3D_TEST_BLENDER）")
    source, pair, shared, nla = (tmp_path / f"{name}.blend" for name in ("input", "pair", "shared", "nla"))
    blender_script(blender, tmp_path / "make.py", f"""
import bpy

scene = bpy.context.scene
data = bpy.data.armatures.new("Bones")
rig = bpy.data.objects.new("Z-active", data)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for name, a, b in [("Head", 1, 1.5), ("Strand", 1.5, 1.2), ("Follow", 1.5, 1.3)]:
    bone = data.edit_bones.new(name)
    bone.head, bone.tail = (0, 0, a), (0, 0, b)
    if name != "Head":
        bone.parent = data.edit_bones["Head"]
bpy.ops.object.mode_set(mode="OBJECT")
other = bpy.data.scenes.new("Elsewhere")
other.collection.objects.link(bpy.data.objects.new("A-offstage", data.copy()))
excluded = bpy.data.collections.new("Excluded")
scene.collection.children.link(excluded)
excluded.objects.link(bpy.data.objects.new("B-excluded", data.copy()))
bpy.context.view_layer.layer_collection.children[excluded.name].exclude = True
scene.frame_start, scene.frame_end = 1, 10
head = rig.pose.bones["Head"]
for f, x in ((1, 0), (4, 0.08), (10, 0)):
    head.location.x = x
    head.keyframe_insert("location", frame=f)
    wrist = rig.pose.bones["Follow"]
    wrist.rotation_quaternion = (1, x * 3, 0, 0)
    wrist.keyframe_insert("rotation_quaternion", frame=f)
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath={str(source)!r})
second = bpy.data.objects.new("C-second", data.copy())
scene.collection.objects.link(second)
bpy.ops.wm.save_as_mainfile(filepath={str(pair)!r})
second.animation_data_create()
second.animation_data.action = rig.animation_data.action
if hasattr(rig.animation_data, "action_slot"):
    second.animation_data.action_slot = rig.animation_data.action_slot
bpy.ops.wm.save_as_mainfile(filepath={str(shared)!r})
second.animation_data.action = None
track = second.animation_data.nla_tracks.new()
strip = track.strips.new("Reuse", 1, rig.animation_data.action)
if hasattr(strip, "action_slot"):
    strip.action_slot = rig.animation_data.action_slot
bpy.ops.wm.save_as_mainfile(filepath={str(nla)!r})
""")
    return blender, {"single": source, "pair": pair, "shared": shared, "nla": nla}


def bake(folder, rigs, name, operation, parameters):
    blender, inputs = rigs
    recipe = folder / "recipe.json"
    atomic_json(recipe, {"schema_version": "model3d-recipe/0.1", "name": "secondary",
                         "inputs": {"rig": {"path": str(inputs[name])}},
                         "steps": [{"id": "wiggle", "operation": operation, "inputs": {"blend": "$inputs.rig"},
                                    "parameters": {"blender": str(blender), **parameters},
                                    "outputs": {"blend": "out.blend", "report": "out.json"}}]})
    return executor.run_recipe(recipe, folder / "runs")


@pytest.mark.blender
@pytest.mark.parametrize(("source", "operation", "settings"), [
    ("single", "motion.spring_bones", {"chains": ["Strand"]}),
    ("pair", "motion.spring_bones", {"chains": ["Strand"]}),
    ("pair", "motion.ribbon_bones", {"chains": ["Strand"], "hips": "Head"}),
    ("pair", "motion.sleeve_bones", {"sleeves": [{"bone": "Strand", "follow": "Follow"}]}),
])
def test_actual_bake_only_uses_the_chosen_active_rig(tmp_path, rig_files, source, operation, settings):
    if source == "pair":
        settings = {**settings, "armature": "Z-active"}
    run = bake(tmp_path, rig_files, source, operation, settings)
    assert run["status"] == "succeeded", run
    result = run["steps"]["wiggle"]["artifacts"]
    details = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert details["armature"] == "Z-active"
    blender_script(rig_files[0], tmp_path / "verify.py", f"""
import bpy

bpy.ops.wm.open_mainfile(filepath={str(result['blend'])!r})
for other in bpy.data.objects:
    if other.type == "ARMATURE" and other.name != "Z-active":
        assert not other.animation_data or not other.animation_data.action
strand = bpy.data.objects["Z-active"].pose.bones["Strand"]
angles = []
for f in range(1, 11):
    bpy.context.scene.frame_set(f)
    angles.append(strand.rotation_quaternion.angle)
assert max(angles) > 0.001
""")


@pytest.mark.blender
@pytest.mark.parametrize(("source", "params"), [
    ("pair", {}),
    ("pair", {"armature": "B-excluded"}),
    ("shared", {"armature": "Z-active"}),
    ("nla", {"armature": "Z-active"}),
])
def test_actual_bake_stops_before_writing_an_ambiguous_or_shared_rig(tmp_path, rig_files, source, params):
    run = bake(tmp_path, rig_files, source, "motion.spring_bones", {"chains": ["Strand"], **params})
    assert run["status"] == "failed", run
    folder = Path(run["run_dir"]) / "wiggle"
    assert (folder / "blender.log").is_file()
    assert not (folder / "out.blend").exists()
    assert not (folder / "out.json").exists()
