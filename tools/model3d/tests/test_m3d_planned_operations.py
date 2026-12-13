"""Run representative inputs through both planning and execution."""

import os

import pytest
from model3d import executor, planning
from model3d.blender_adapter import launcher
from model3d.io import atomic_json, read_json


def _run(root, inputs, steps):
    path = root / "recipe.json"
    atomic_json(path, {
        "schema_version": "model3d-recipe/0.1", "name": "roundtrip",
        "inputs": {name: {"path": file} for name, file in inputs.items()},
        "steps": steps,
    })
    plan = planning.plan_recipe(path)
    assert not plan["executed"] and not plan["parameters_unchecked"]
    assert not plan["parameter_issues"], plan["steps"]
    result = executor.run_recipe(path, root / "runs")
    assert result["status"] == "succeeded", [s.get("error") for s in result["steps"].values()]
    return {name: step["artifacts"] for name, step in result["steps"].items()}


def test_shape_and_motion_recipes(tmp_path):
    (tmp_path / "triangle.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    points = [[0.01 * i, 0.0, 1.0] for i in range(12)]
    atomic_json(tmp_path / "track.json", {"frames": [[i / 10, [point]] for i, point in enumerate(points)]})
    atomic_json(tmp_path / "bone.json", {
        "schema_version": "model3d-bone-path/0.1", "unit": "m", "fps": 10,
        "frames": list(range(1, 13)), "bones": {}, "points": {"hips": points},
    })
    out = _run(tmp_path, {"obj": "triangle.obj", "track": "track.json", "bone": "bone.json"}, [
        {"id": "triangle", "operation": "mesh.import", "inputs": {"file": "$inputs.obj"},
         "parameters": {"units": "m"}, "outputs": {"mesh": "triangle.json"}},
        {"id": "moved", "operation": "mesh.transform", "inputs": {"mesh": "$steps.triangle.mesh"},
         "parameters": {"translate": [2, 0, 0]}, "outputs": {"mesh": "new.json"}},
        {"id": "check", "operation": "check.continuity", "inputs": {"track": "$inputs.track"},
         "parameters": {"max_jump": .015}, "outputs": {"report": "report.json"}},
        {"id": "beats", "operation": "plan.motion_marks", "inputs": {"path": "$inputs.bone"},
         "parameters": {"dance": {"fps": 10}, "hits": [0.5]}, "outputs": {"marks": "marks.json"}},
    ])
    assert read_json(out["triangle"]["mesh"])["vertices"][0] == [0, 0, 0]
    assert read_json(out["moved"]["mesh"])["vertices"][0] == [2, 0, 0]
    assert read_json(out["check"]["report"])["pass"] is True
    assert read_json(out["beats"]["marks"])["hits"][0]["frame"] == 6


_FIXTURE = """
import sys
from pathlib import Path

import bpy

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
root = Path(sys.argv[-1])
# A connected sheet with two square holes and two unconnected eye patches.
vertices = []
faces = []
indices = {}


def point(x, z):
    if (x, z) not in indices:
        indices[x, z] = len(vertices)
        vertices.append((x * .01, -.06, z * .01))
    return indices[x, z]


for x in range(-6, 6):
    for z in range(-3, 3):
        if x in (-4, -3, 2, 3) and z in (-1, 0):
            continue
        faces.append([point(x, z), point(x + 1, z), point(x + 1, z + 1), point(x, z + 1)])
for x in (-.03, .03):
    faces.append(list(range(len(vertices), len(vertices) + 4)))
    vertices.extend((x + dx, -.05, z) for dx, z in ((-.009, -.009), (.009, -.009), (.009, .009), (-.009, .009)))
mesh = bpy.data.meshes.new("Head")
mesh.from_pydata(vertices, [], faces)
head = bpy.data.objects.new("Head", mesh)
bpy.context.scene.collection.objects.link(head)
bpy.ops.wm.save_as_mainfile(filepath=str(root / "head.blend"))

rig = bpy.data.armatures.new("Rig")
arm = bpy.data.objects.new("Rig", rig)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
for side, sign in (("left", 1), ("right", -1)):
    shoulder = rig.edit_bones.new(side + "_shoulder")
    shoulder.head = (.05 * sign, 0, 1.5)
    shoulder.tail = (.25 * sign, 0, 1.5)
    upper = rig.edit_bones.new(side + "_upper_arm")
    upper.head = shoulder.tail
    upper.tail = (.55 * sign, 0, 1.5)
    upper.parent = shoulder
for i in range(2):
    joint = rig.edit_bones.new("strand" + str(i))
    joint.head = (0, .1, 1.8 - i * .1)
    joint.tail = (0, .1, 1.7 - i * .1)
    if i:
        joint.parent = rig.edit_bones["strand0"]
bpy.ops.object.mode_set(mode="OBJECT")
ext = rig.vrm_addon_extension
ext.spec_version = "1.0"
spring = ext.spring_bone1.add_spring()
spring.vrm_name = "Hair_side"
for i in range(2):
    spring.add_joint().node.bone_name = "strand" + str(i)
bpy.ops.wm.save_as_mainfile(filepath=str(root / "spring.blend"))
"""


_CHECK = """
import sys

import bpy

blink, hair = sys.argv[-2:]
bpy.ops.wm.open_mainfile(filepath=blink, use_scripts=False)
keys = bpy.data.objects["Head"].data.shape_keys.key_blocks
assert keys["eyes_closed"].value == 0
assert sum((a.co - b.co).length > .001 for a, b in zip(keys["Basis"].data, keys["eyes_closed"].data)) == 8
bpy.ops.wm.open_mainfile(filepath=hair, use_scripts=False)
springs = bpy.data.objects["Rig"].data.vrm_addon_extension.spring_bone1
group, = springs.collider_groups
spring, = springs.springs
reference, = spring.collider_groups
assert reference.collider_group_uuid == group.uuid
assert len(group.colliders) == len(springs.colliders) and len(group.colliders) >= 4
assert {c.collider_uuid for c in group.colliders} == {c.uuid for c in springs.colliders}
"""


@pytest.mark.blender
@pytest.mark.skipif(not (os.getenv("MODEL3D_BLENDER") and os.getenv("BLENDER_USER_EXTENSIONS")),
                    reason="requires Blender and the VRM Add-on")
def test_blink_and_hair_survive_blender_roundtrip(tmp_path):
    blender = os.environ["MODEL3D_BLENDER"]
    extensions = os.environ["BLENDER_USER_EXTENSIONS"]
    script = tmp_path / "fixture.py"
    script.write_text(_FIXTURE, encoding="utf-8")
    launcher.run_blender(blender, script, args=[tmp_path], addons=["bl_ext.user_default.vrm"], extensions=extensions)
    names = ["left_shoulder", "right_shoulder", "left_upper_arm", "right_upper_arm"]
    inputs = {"head": "head.blend", "spring": "spring.blend"}
    settings = {"blender": blender, "blender_extensions": extensions, "back_shield": "off",
                "bones": {key: key for key in names}}
    originals = {name: (tmp_path / file).read_bytes() for name, file in inputs.items()}
    out = _run(tmp_path, inputs, [
        {"id": "blink", "operation": "model.closed_eye_key", "inputs": {"blend": "$inputs.head"},
         "parameters": {"blender": blender, "head": "Head", "eye_x": [.015, .045], "eye_z": [-.015, .015],
                        "front_y": -.001, "eyeball": {"min_verts": 4, "min_height": .006}, "rim_min_verts": 6},
         "outputs": {"blend": "blink.blend", "report": "eyes.json"}},
        {"id": "hair", "operation": "vrm.hair_colliders", "inputs": {"blend": "$inputs.spring"},
         "parameters": settings,
         "outputs": {"blend": "hair.blend", "report": "hair.json"}},
        {"id": "again", "operation": "vrm.hair_colliders", "inputs": {"blend": "$steps.hair.blend"},
         "parameters": settings, "outputs": {"blend": "again.blend", "report": "again.json"}},
    ])
    eyes = read_json(out["blink"]["report"])
    assert eyes["key"] == "eyes_closed"
    for side in ("L", "R"):
        assert eyes["sides"][side]["rim_verts"] == 8
        assert eyes["sides"][side]["parts"][0]["moved_mm_max"] > 0
    hair = read_json(out["hair"]["report"])
    group = hair["groups"]["HairShoulders"]
    assert group["attached"] == ["Hair_side"] and group["created"]
    assert {item["bone"] for item in group["capsules"]} == set(names)
    again = read_json(out["again"]["report"])["groups"]["HairShoulders"]
    assert not again["created"] and not again["attached"] and again["uuid"] == group["uuid"]
    script.write_text(_CHECK, encoding="utf-8")
    launcher.run_blender(blender, script, args=[out["blink"]["blend"], out["again"]["blend"]],
                         addons=["bl_ext.user_default.vrm"], extensions=extensions)
    assert originals == {name: (tmp_path / file).read_bytes() for name, file in inputs.items()}
