"""口形の重みを 3D のキャラの口の動きにする（motion.lipsync）。Blender は代役。"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from m3d_helpers import stand_in_executable
from m3d_parameters import validator
from model3d.blender_adapter import launcher, lipsync_keys
from model3d.io import ToolError
from model3d.ops import get
from model3d.ops.mouth_ops import MOUTHS, mouth_samples, resampled


def frame(**weights):
    return {mouth: weights.get(mouth, 0.0) for mouth in MOUTHS}


def test_the_weights_follow_the_scene_clock():
    data = {"fps": 24, "frames": [frame(A=i / 24) for i in range(25)]}
    fps, samples = mouth_samples(data)
    values = resampled(samples, fps, 30)
    assert len(values) == 31 and np.allclose(values[:, 0], np.arange(31) / 30)
    late = resampled(samples, fps, 30, offset=.5, gain=.5)
    assert len(late) == 46 and not late[:15].any() and np.allclose(late[15:, 0], np.arange(31) / 60)
    early = resampled(samples, fps, 30, offset=-.5)
    assert len(early) == 16 and early[0, 0] == pytest.approx(.5)
    with pytest.raises(ToolError, match="より前に終わり"):
        resampled(samples, fps, 30, offset=-2)


def test_overlapping_sounds_are_normalised_and_gain_spares_the_lips():
    _, samples = mouth_samples({"fps": 30, "frames": [frame(A=.9, I=.6), frame(M=.8), frame(A=.4)]})
    values = resampled(samples, 30, 30, gain=.5)
    assert values[1, MOUTHS.index("M")] == .8 and values[2, 0] == .2
    assert resampled(samples, 30, 30)[0].sum() == pytest.approx(1)


def test_real_output_of_the_mouth_command_is_accepted():
    from mv_pipeline.lipsync import LipSync
    voice = LipSync([["pa", 0.10, 0.30], ["n", 0.30, 0.50], ["i", .5, .8]])
    fps, samples = mouth_samples({"fps": 24.0, "frames": [voice.weights(i / 24) for i in range(24)]})
    values = resampled(samples, fps, 60)
    assert values.max() <= 1 and (values.sum(1) <= 1 + 1e-12).all() and values[:, 0].max() > .5 and values[:, MOUTHS.index("M")].max() > .5


@pytest.mark.parametrize("data", [{}, {"fps": 24, "frames": []}, {"fps": 0, "frames": [frame()]}, {"fps": 24, "frames": [{"A": 1}]},
                                  {"fps": 24, "frames": [frame(A=-1)]}, {"fps": 24, "frames": [frame(A=True)]}])
def test_other_files_are_refused(data):
    with pytest.raises(ToolError):
        mouth_samples(data)


def test_shape_values_add_up_like_the_expressions():
    values = {"A": [0, .5], "I": [1, .5], "U": [0, 0]}
    out = lipsync_keys.tracks(values, {"A": [("face", "open", 1.0), ("teeth", "down", .5)], "I": [("face", "open", .8), ("face", "wide", 1.0)], "U": []})
    assert np.allclose(out["face", "open"], [.8, .9]) and np.allclose(out["teeth", "down"], [0, .25]) and set(out) == {("face", "open"), ("teeth", "down"), ("face", "wide")}


STAND_IN = '''
import json, sys
args = sys.argv[1:]
if "--version" in args:
    print("Blender 5.2.4 LTS")
    raise SystemExit
def value(flag):
    return args[args.index(flag) + 1]
settings = json.load(open(value("--settings"), encoding="utf-8"))
open(value("--out-blend"), "wb").write(b"b")
count = len(settings["values"]["A"])
report = {"frames": [settings["start_frame"], settings["start_frame"] + count - 1], "scene_frames": [1, 20], "unbound_expressions": UNBOUND,
          "keys": [{}], "max_error": ERROR, "x_settings": settings, "x_args": args}
json.dump(report, open(value("--report"), "w", encoding="utf-8"))
'''


def run(tmp_path, parameters, unbound=(), error=0.0):
    blender = stand_in_executable(tmp_path, "blender", STAND_IN.replace("UNBOUND", repr(list(unbound))).replace("ERROR", repr(error)))
    (tmp_path / "in.blend").write_bytes(b"x")
    (tmp_path / "w.json").write_text(json.dumps({"fps": 24, "frames": [frame(A=.5)] * 24}), encoding="utf-8")

    class Context:
        tools, step_dir, recipe_dir = {}, tmp_path, tmp_path
    result = get("motion.lipsync").function({"blend": tmp_path / "in.blend", "weights": tmp_path / "w.json"}, {"blender": str(blender), **parameters},
                                            {"blend": tmp_path / "o.blend", "report": tmp_path / "r.json"}, Context())
    return result, json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))


def test_the_operation_asks_for_ears_and_reports_gaps(tmp_path):
    result, report = run(tmp_path, {"fps": 30, "start_frame": 5, "armature": "A"}, unbound=["oh"])
    assert result.review and len(result.unresolved) == 4 and report["frames"] == [5, 33]
    assert any("シーンはコマ 1 から" in line and "0.133 秒遅れ" in line for line in result.unresolved)
    assert report["x_settings"]["armature"] == "A" and any("vrm" in arg for arg in report["x_args"])      # VRM の割り当てを読むので Add-on を有効に
    result, report = run(tmp_path, {"fps": 10, "shapes": {"A": {"open": 1}}, "objects": ["face"], "replace": True})
    assert len(result.unresolved) == 1 and report["x_settings"]["shapes"] == {"A": {"open": 1}} and not any("vrm" in arg for arg in report["x_args"])
    with pytest.raises(ToolError, match="計算と違います"):
        run(tmp_path, {"fps": 30}, error=.01)


@pytest.mark.parametrize("parameters, message", [
    ({}, "fps"), ({"fps": 30, "wobble": 1}, "知らないパラメーター"), ({"fps": 0}, "fps"), ({"fps": 30, "gain": 1.5}, "gain"),
    ({"fps": 30, "shapes": {"X": {"a": 1}}}, "shapes"), ({"fps": 30, "shapes": {"A": {"a": 2}}}, "0〜1"), ({"fps": 30, "objects": ["face"]}, "objects"),
    ({"fps": 30, "replace": 1}, "replace")])
def test_bad_settings_stop_before_blender(tmp_path, parameters, message):
    with pytest.raises(ToolError, match=message):
        run(tmp_path, parameters)
    assert not (tmp_path / "o.blend").exists()


def test_the_schema_accepts_an_example():
    validator("motion.lipsync").validate({"fps": 30, "offset_seconds": -.1, "gain": .8, "shapes": {"A": {"mouth_a": 1}, "M": {"mouth_m": .5}}, "objects": ["face"]})


BLENDER = os.getenv("MODEL3D_BLENDER", "")
SHARED = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.frame_start, scene.frame_end = 24, 1, 24
mesh = bpy.data.meshes.new("M")
mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
for name in ("face", "twin"):
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))
face = bpy.data.objects["face"]
face.shape_key_add(name="Basis")
block = face.shape_key_add(name="open")
for frame in (1, 24):
    block.value = 1
    block.keyframe_insert("value", frame=frame)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


@pytest.mark.blender
@pytest.mark.skipif(not BLENDER, reason="set MODEL3D_BLENDER to the Blender executable")
def test_a_shared_mesh_is_replaced_once(tmp_path):
    """同じメッシュを使う 2 つの物。前の動きを 2 度消そうとして止まらず、置き換わる。"""
    (tmp_path / "make.py").write_text(SHARED, encoding="utf-8")
    launcher.run_blender(BLENDER, tmp_path / "make.py", None, [str(tmp_path / "in.blend")])
    (tmp_path / "w.json").write_text(json.dumps({"fps": 24, "frames": [frame(A=.5)] * 24}), encoding="utf-8")
    context = SimpleNamespace(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    get("motion.lipsync").function({"blend": tmp_path / "in.blend", "weights": tmp_path / "w.json"},
                                   {"fps": 24, "shapes": {"A": {"open": 1}}, "objects": ["face", "twin"], "replace": True},
                                   {"blend": tmp_path / "o.blend", "report": tmp_path / "r.json"}, context)
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert [(row["object"], row["peak"], row["replaced"]) for row in report["keys"]] == [("face", .5, True), ("twin", .5, True)] and report["max_error"] < 1e-6


SLOTS = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.frame_start, scene.frame_end = 24, 1, 24
action = bpy.data.actions.new("both")
for name, animated in (("face", sys.argv[-2] == "both"), ("other", True)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.shape_key_add(name="Basis")
    block = obj.shape_key_add(name="open")
    data = mesh.shape_keys.animation_data_create()
    data.action = action
    data.action_slot = action.slots.new("KEY", name)
    for frame in (1, 24) if animated else ():
        block.value = .25
        block.keyframe_insert("value", frame=frame)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
READ = """
import bpy, json, sys
bpy.ops.wm.open_mainfile(filepath=sys.argv[-2])
bpy.context.scene.frame_set(12)
found = {}
for name in ("face", "other"):
    shapes = bpy.data.objects[name].data.shape_keys
    data = shapes.animation_data
    bags = [bag for layer in data.action.layers for strip in layer.strips for bag in strip.channelbags if bag.slot_handle == data.action_slot.handle]
    found[name] = [shapes.key_blocks["open"].value, [len(curve.keyframe_points) for bag in bags for curve in bag.fcurves]]
json.dump(found, open(sys.argv[-1], "w"))
"""


@pytest.mark.blender
@pytest.mark.skipif(not BLENDER, reason="set MODEL3D_BLENDER to the Blender executable")
@pytest.mark.parametrize("animated", ["both", "other"])
def test_another_slot_of_the_same_action_is_left_alone(tmp_path, animated):
    """1 つのアクションの別々の枠に、同じ名前の形状キーの動きがある。選んだ物の枠だけを見て、置き換える。"""
    (tmp_path / "make.py").write_text(SLOTS, encoding="utf-8")
    (tmp_path / "read.py").write_text(READ, encoding="utf-8")
    launcher.run_blender(BLENDER, tmp_path / "make.py", None, [animated, str(tmp_path / "in.blend")])
    (tmp_path / "w.json").write_text(json.dumps({"fps": 24, "frames": [frame(A=.5)] * 24}), encoding="utf-8")
    context = SimpleNamespace(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    get("motion.lipsync").function({"blend": tmp_path / "in.blend", "weights": tmp_path / "w.json"},
                                   {"fps": 24, "shapes": {"A": {"open": 1}}, "objects": ["face"], **({"replace": True} if animated == "both" else {})},
                                   {"blend": tmp_path / "o.blend", "report": tmp_path / "r.json"}, context)
    launcher.run_blender(BLENDER, tmp_path / "read.py", None, [str(tmp_path / "o.blend"), str(tmp_path / "found.json")])
    found = json.loads((tmp_path / "found.json").read_text(encoding="utf-8"))
    assert found == {"face": [pytest.approx(.5), [24]], "other": [pytest.approx(.25), [2]]}
    assert [row["replaced"] for row in json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["keys"]] == [animated == "both"]
