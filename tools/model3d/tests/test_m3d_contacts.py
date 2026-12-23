"""面どうしの突き抜けを全コマ調べる（check.contacts）・何人も同じ場面に置く（scene.gather）・アーマチュアと骨の名前の指定
（blender_adapter/rig_names.py）。Blender の外で動く計算と受け渡し（代役の Blender・代役の物）。本物の Blender での確認は docs/model3d の各節。"""
import json
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest
from m3d_helpers import box, stand_in_executable
from m3d_parameters import validator
from model3d.blender_adapter import contact_sample, launcher, rig_names, scene_gather
from model3d.io import ToolError
from model3d.ops import contact_ops, get, rig_options

BLENDER = os.getenv("MODEL3D_BLENDER", "")


def blender_only(function):
    return pytest.mark.blender(pytest.mark.skipif(not BLENDER, reason="set MODEL3D_BLENDER to the Blender executable")(function))


def thing(name, kind="MESH", parent=None, rig=None, hide=False):
    return NS(name=name, type=kind, parent=parent, parent_type="OBJECT", constraints=[], animation_data=None, modifiers=[NS(type="ARMATURE", object=rig)] if rig else [], hide_render=hide)


class Shape(NS):
    __hash__ = object.__hash__


def cast():
    a, b = Shape(**vars(thing("A", "ARMATURE"))), Shape(**vars(thing("B", "ARMATURE")))
    body = Shape(**vars(thing("A:Body", rig=a)))
    return a, b, [a, b, body, Shape(**vars(thing("B:Body", rig=b))), Shape(**vars(thing("B:Hat", parent=b, hide=True))),
                  Shape(**vars(thing("A:Pin", kind="EMPTY", parent=body))), Shape(**vars(thing("Floor")))]


def test_sides_are_chosen_by_armature_or_by_name():
    _, _, objects = cast()
    assert [o.name for o in contact_sample.side_objects(objects, {"armature": "B"})] == ["B:Body"]          # 描かない物は入れない
    assert [o.name for o in contact_sample.side_objects(objects, {"objects": ["B:*"]})] == ["B:Body", "B:Hat"]
    with pytest.raises(SystemExit, match="C"):
        contact_sample.side_objects(objects, {"armature": "C"})
    with pytest.raises(SystemExit, match="ありません"):
        contact_sample.side_objects(objects, {"objects": ["C:*"]})


def test_faces_are_chosen_by_the_heaviest_bone():
    faces, dominant = np.array([[0, 1, 2], [2, 3, 4]]), ["hand", "hand", "arm", "arm", "arm"]
    assert contact_sample.face_mask(faces, dominant, {"bones": ["ha*"]}).tolist() == [True, False]
    assert contact_sample.face_mask(faces, dominant, {"exclude_bones": ["hand"]}).tolist() == [False, True]


def _run(positions, *, baseline=None, near=0.0):
    """一辺 1 の箱 a（止まっている）と b（コマごとに x へ動く）。"""
    cube, now = box(1.0), {"frame": 0}
    tri = cube.triangles()[0]
    a, b = NS(name="a"), NS(name="b")

    def read(obj, names):
        shift = positions[now["frame"]] if obj is b else 0.0
        return cube.vertices + [shift, 0.05 if obj is b else 0, 0.03 if obj is b else 0], tri, ["bone"] * 8
    pair = {"name": "組", "a": contact_sample.Side([a], {"objects": ["a"]}), "b": contact_sample.Side([b], {"objects": ["b"]}), "near_m": near,
            "baseline_frame": baseline}
    return contact_sample.run([pair], sorted(positions), lambda f: now.update(frame=f), read, 1e-6)


def test_known_crossings_are_found_on_their_frames_only():
    """正解の決まった動き: 箱が離れる・ぴったり触れる・5 mm 入る・深く入る。"""
    positions = {1: 1.2, 2: 1.005, 3: .995, 4: .7, 5: 1.0, 6: 1.5}
    found = _run(positions, near=.01)[0]
    assert {k: [row["state"] for row in rows] for k, rows in found["rows"].items()} == {"2": ["touch"], "3": ["cross"], "4": ["cross"], "5": ["touch"]}
    assert found["rows"]["3"][0]["depth"] == pytest.approx(.005, abs=1e-6) and found["rows"]["2"][0]["gap"] == pytest.approx(.005)
    measured = {"step": 1, "fps": 30, "frames": [1, 6], "pairs": [found]}
    events, summary = contact_ops.summarize([{"name": "組"}], measured, 2)
    assert len(events) == 1 and events[0]["frames"] == [3, 4] and events[0]["peak_frame"] == 4 and summary[0]["touch_frames"] == 2
    shallow = [{"name": "組", "intended": [{"name": "軽く当てる", "max_depth_m": .01}]}]
    events, summary = contact_ops.summarize(shallow, measured, 2)
    assert events[0]["frames"] == [4, 4] and summary[0]["intended"][0]["frames_found"] == 3 and summary[0]["touch_frames"] == 0
    all_of_it = [{"name": "組", "intended": [{"name": "通り抜ける演出", "frames": [2, 5]}]}]
    assert contact_ops.summarize(all_of_it, measured, 2)[0] == []


PLACE = {"at": [0, 0, 1], "a": {"object": "a", "bone": "x"}, "b": {"object": "b", "bone": "y"}}


def test_containment_is_a_separate_event_and_needs_its_own_declaration():
    rows: list[dict] = [{"state": "cross", "pairs": 2, "depth": .01, "depth_known": True, **PLACE}, {"state": "contained", "inner": "a", "depth": .2, **PLACE}]
    measured = {"step": 1, "fps": 30, "frames": [1, 1], "pairs": [{"objects": {}, "triangles": {}, "baseline": None, "rows": {"1": rows}}]}

    def left(*rules):
        return [e["state"] for e in contact_ops.summarize([{"name": "x", "intended": [{"name": "y", **rule} for rule in rules]}], measured, 0)[0]]
    assert left() == ["contained", "cross"] and left({}) == ["contained"] and left({"kinds": ["contained"]}) == ["cross"]
    assert left({"kinds": ["cross", "contained"]}) == [] and left({"kinds": ["cross", "contained"], "max_depth_m": .1}) == ["contained"]
    rows[1]["depth"] = None                                           # ぴったり重なった物: 深さの上限を確かめられない宣言では受けない
    assert left({"kinds": ["cross", "contained"], "max_depth_m": 1}) == ["contained"]


def test_faces_crossing_on_the_baseline_frame_are_left_out():
    found = _run({0: .9, 1: .9, 2: 1.2}, baseline=0)[0]
    assert found["baseline"]["faces_a"] > 0 and "1" not in found["rows"]


def _changing(flat, turned, places, baseline=None):
    """a は面のつなぎがコマ 2 で flat から turned に変わる（頂点と三角形の数は同じ）。b は小さい刃 2 枚で、
    コマごとに places の 1 か所目へ動く（2 枚目は 2 か所目。無ければ離れた所）。"""
    now = {"frame": 1}
    a, b = NS(name="a"), NS(name="b")
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, .4], [0, 1, 0], [5, 0, 0], [5, 1, 0], [9, 0, 0]], float)
    blade = np.array([[-.06, -.02, -.02], [.06, .02, -.02], [0, 0, .02]])

    def read(obj, _names):
        if obj is b:
            first, second = (places[now["frame"]] + [[0, 0, 9]])[:2]
            return np.concatenate((blade + first, blade + second)), np.array([[0, 1, 2], [3, 4, 5]]), ["tool"] * 6
        return points, np.array(turned if now["frame"] >= 2 else flat), ["skin"] * 7
    pair = {"name": "x", "a": contact_sample.Side([a], {"objects": ["a"]}), "b": contact_sample.Side([b], {"objects": ["b"]}), "baseline_frame": baseline}
    return contact_sample.run([pair], sorted(places), lambda f: now.update(frame=f), read, 1e-6)[0]


FAR = [4, 5, 6]                                                       # どのコマにもある、離れた面
SPLIT, FLIPPED, REWIRED = [[0, 1, 2], [0, 2, 3], FAR], [[0, 1, 3], [1, 2, 3], FAR], [[0, 1, 3], [1, 4, 5], FAR]      # 対角線の違いと、別のつなぎ


def test_a_frame_with_other_triangles_is_checked_on_its_own_triangles():
    # 四角形は反っている: 真ん中は、対角線 0-2 なら高さ 0.2、1-3 なら 0
    found = _changing(SPLIT, FLIPPED, {1: [[.5, .5, 0]], 2: [[.5, .5, 0]], 3: [[.5, .5, .2]]})
    assert list(found["rows"]) == ["2"]
    found = _changing(SPLIT, REWIRED, {1: [[3.7, .3, 0]], 2: [[3.7, .3, 0]]})             # コマ 2 からだけ、そこに面がある
    assert list(found["rows"]) == ["2"]


def test_the_baseline_survives_another_split_but_not_other_faces():
    found = _changing(SPLIT, FLIPPED, {1: [[.5, .5, .2]], 2: [[9, 9, 9], [.6, .6, .08]]}, baseline=1)   # 両方の三角形を外した四角形
    assert found["baseline"]["faces_a"] == 2 and found["rows"] == {} and "lost_frame" not in found["baseline"]
    found = _changing(SPLIT, FLIPPED, {1: [[.7, .2, .08]], 2: [[9, 9, 9], [.6, .6, .08]]}, baseline=1)    # 片方だけ外した: もう片方にかかる新しい面は調べる
    assert found["baseline"]["faces_a"] == 1 and list(found["rows"]) == ["2"]
    found = _changing(SPLIT, REWIRED, {1: [[.5, .5, .2]], 2: [[9, 9, 9], [.3, .3, 0]]}, baseline=1)
    assert found["baseline"]["lost_frame"] == 2 and list(found["rows"]) == ["2"]
    _, summary = contact_ops.summarize([{"name": "x"}], {"step": 1, "fps": 30, "frames": [1, 2], "pairs": [found]}, 0)
    assert any("コマ 2 で面のつなぎが変わった" in note for note in contact_ops._unsure(summary))


def _hand_in_body(side_a, side_b, baseline=None, dive=True):
    """手（骨 hand）と腕（骨 arm）のつながった棒が、2 コマ目で箱の体へ入る。戻り: 2 コマ目の結果。"""
    rod, body, now = box(1.0), box(1.0), {"frame": 1}
    tri, points = rod.triangles()[0], rod.vertices * [1, .1, .1]                # x −0.5〜0.5
    names = ["hand" if x < 0 else "arm" for x in points[:, 0]]
    rod_object, body_object = NS(name="rod"), NS(name="body")

    def read(obj, _names):
        if obj is body_object:
            return body.vertices, tri, ["chest" if z > 0 else "hips" for z in body.vertices[:, 2]]
        return points + [(0.0 if now["frame"] == 2 and dive else 2.0), 0, 0], tri, names
    pair = {"name": "x", "a": contact_sample.Side([rod_object], side_a), "b": contact_sample.Side([body_object], side_b), "baseline_frame": baseline}
    return contact_sample.run([pair], [1, 2], lambda f: now.update(frame=f), read, 1e-4)[0]


def test_choosing_faces_by_bone_does_not_open_the_shell():
    whole = _hand_in_body({"objects": ["rod"]}, {"objects": ["body"], "bones": ["chest"]})          # 体は胸の面だけを見る
    assert [row["state"] for row in whole["rows"]["2"]] == ["contained"] and whole["not_checked"] == {} and "1" not in whole["rows"]
    hand = _hand_in_body({"objects": ["rod"], "bones": ["hand"]}, {"objects": ["body"], "exclude_bones": ["hips"]})
    assert [row["state"] for row in hand["rows"]["2"]] == ["contained"]
    kept = _hand_in_body({"objects": ["rod"]}, {"objects": ["body"]}, baseline=2)                  # 見始めにもう中にある物は、数だけ残す
    assert kept["baseline"]["contained"] == 1


STAND_IN = """
import json, sys
argv = sys.argv[sys.argv.index("--") + 1:]
value = lambda flag: argv[argv.index(flag) + 1]
settings = json.load(open(value("--settings"), encoding="utf-8"))
row = {"state": "cross", "pairs": 3, "depth": 0.02, "depth_known": True, "at": [0, 0, 1], "a": {"object": "a", "bone": "x"}, "b": {"object": "b", "bone": "y"}}
json.dump({"blender": "0", "scene": "Scene", "fps": 30, "frames": settings["frames"] or [1, 9], "step": settings["step"],
           "pairs": [{"name": p["name"], "objects": {}, "triangles": {}, "baseline": None, "rows": {"4": [row]},
                      "not_checked": {"5": [{"inner": "a"}]} if p["name"] == "open" else {}} for p in settings["pairs"]]},
          open(value("--report"), "w", encoding="utf-8"))
"""
PAIR = {"name": "A-B", "a": {"armature": "A"}, "b": {"armature": "B"}, "near_m": .01}


def _check(tmp_path, parameters):
    blender = str(stand_in_executable(tmp_path, "blender", STAND_IN))
    (tmp_path / "scene.blend").write_bytes(b"BLENDER")
    context = NS(tools={"blender": blender}, step_dir=tmp_path, recipe_dir=tmp_path)
    return get("check.contacts").function({"blend": tmp_path / "scene.blend"}, parameters, {"report": tmp_path / "out.json"}, context)


def test_the_operation_reports_events_for_review(tmp_path):
    parameters = {"pairs": [PAIR], "frames": [2, 8]}
    validator("check.contacts").validate(parameters)
    result = _check(tmp_path, parameters)
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert result.review and report["events"][0]["peak_depth_m"] == .02 and report["frames"] == [2, 8]
    assert not _check(tmp_path, {**parameters, "report_only": True}).review
    declared = {**PAIR, "intended": [{"name": "手をつなぐ", "max_depth_m": .03}]}
    assert not _check(tmp_path, {"pairs": [declared]}).review
    unsure = _check(tmp_path, {"pairs": [{**declared, "name": "open"}]})                 # 中かどうかを調べられないコマがあれば、出来事が無くても合格にしない
    assert unsure.review and "調べられません" in unsure.unresolved[0] and unsure.observations[0]["pairs"][0]["containment"] == "not_checked"


@pytest.mark.parametrize("parameters, message", [
    ({}, "pairs"), ({"pairs": [{"name": "x", "a": {"armature": "A"}}]}, "b"), ({"pairs": [PAIR, PAIR]}, "重なって"),
    ({"pairs": [{**PAIR, "a": {"armature": "A", "objects": ["x"]}}]}, "どちらか"), ({"pairs": [PAIR], "frames": [5, 2]}, "frames"),
    ({"pairs": [PAIR], "speed": 1}, "知らない"), ({"pairs": [{**PAIR, "intended": [{"frames": [1, 2]}]}]}, "intended")])
def test_the_operation_refuses_bad_parameters(tmp_path, parameters, message):
    with pytest.raises(ToolError, match=message):
        _check(tmp_path, parameters)


HIDDEN = """
import bpy, sys
path, how = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 3
data = bpy.data.armatures.new("A")
rig = bpy.data.objects.new("A", data)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
data.edit_bones.new("hips").tail = (0, 0, 1)
bpy.ops.object.mode_set(mode="OBJECT")
group = bpy.data.collections.new("Clothes")
scene.collection.children.link(group)
def cube(name, x, y):
    corners = [(x + a * .2, y + b * .2, 1 + c * .2) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    obj = bpy.data.objects.new(name, mesh)
    group.objects.link(obj)
    return obj
body, wall = cube("Body", 0, 0), cube("Wall", 2, .1)
body.vertex_groups.new(name="hips").add(range(8), 1, "REPLACE")
modifier = body.modifiers.new("rig", "ARMATURE")
modifier.object = rig
for frame, x in ((1, 0), (3, 2)):
    rig.pose.bones["hips"].location = (x, 0, 0)
    rig.pose.bones["hips"].keyframe_insert("location", frame=frame)
if how == "object":
    body.hide_viewport = True
elif how == "eye":
    body.hide_set(True)
elif how == "collection":
    group.hide_viewport = True
elif how == "excluded":
    bpy.context.view_layer.layer_collection.children["Clothes"].exclude = True
elif how == "modifier":
    modifier.show_viewport = False
elif how == "levels":
    split = body.modifiers.new("split", "SUBSURF")
    split.subdivision_type, split.levels, split.render_levels = "SIMPLE", 0, 1
elif how == "driver":
    body.driver_add("hide_viewport").driver.expression = "1"
bpy.ops.wm.save_as_mainfile(filepath=path)
"""


@blender_only
@pytest.mark.parametrize("how", ["object", "eye", "collection", "excluded", "modifier", "levels", "driver"])
def test_meshes_hidden_in_the_viewport_are_checked_in_their_moving_shape(tmp_path, how):
    """骨で 3 コマ目に壁へ重なる体。隠し方によらず見つけること。表示にできないときは止めること。"""
    make = tmp_path / "make.py"
    make.write_text(HIDDEN, encoding="utf-8")
    launcher.run_blender(BLENDER, make, None, [str(tmp_path / "scene.blend"), how])
    context = NS(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    call = lambda: get("check.contacts").function({"blend": tmp_path / "scene.blend"}, {"pairs": [     # noqa: E731
        {"name": "体と壁", "a": {"objects": ["Body"]}, "b": {"objects": ["Wall"]}}]}, {"report": tmp_path / "out.json"}, context)
    if how == "driver":
        with pytest.raises(ToolError, match="Body"):
            call()
        return
    call()
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["events"][0]["frames"][-1] == 3 and report["events"][0]["peak_depth_m"] == pytest.approx(.1, abs=1e-3)
    assert report["changed_for_evaluation"]["modifiers" if how in ("modifier", "levels") else "shown"]


RESPLIT = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 4
def put(name, points, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    item = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(item)
    return item
sheet = put("Sheet", [(0, 0, 0), (1, 0, 0), (1, 1, .4), (0, 1, 0)], [(0, 1, 2, 3)])
split = sheet.modifiers.new("split", "TRIANGULATE")
for frame, method in ((1, "FIXED"), (3, "FIXED_ALTERNATE")):
    split.quad_method = method
    split.keyframe_insert("quad_method", frame=frame)
put("Blade", [(.44, .48, -.02), (.56, .52, -.02), (.5, .5, .02)], [(0, 1, 2)])
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


@blender_only
def test_blender_frames_with_another_split_are_checked_as_drawn(tmp_path):
    """反った四角形の割り方が途中のコマで変わる。刃は、片方の割り方のときだけ面を貫く（真ん中の高さが 0 か 0.2）。"""
    make = tmp_path / "make.py"
    make.write_text(RESPLIT, encoding="utf-8")
    launcher.run_blender(BLENDER, make, None, [str(tmp_path / "scene.blend")])
    context = NS(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    get("check.contacts").function({"blend": tmp_path / "scene.blend"}, {"pairs": [
        {"name": "布と刃", "a": {"objects": ["Sheet"]}, "b": {"objects": ["Blade"]}}]}, {"report": tmp_path / "out.json"}, context)
    events = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["events"]
    assert [e["frames"] for e in events] in ([[1, 2]], [[3, 4]])


# ---------------------------------------------------------------- 何人も同じ場面に置く
UNITS = """
import bpy, sys
unit = float(sys.argv[-2])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.scale_length, scene.frame_start, scene.frame_end = unit, 1, 1
def box(name, low, high):
    x, y, z = zip(low, high)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(a / unit, b / unit, c / unit) for c in z for b in y for a in x], [],
                     [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))
box("Body", (0, 0, 0), (1, 1, 1))
box("Near", (.2, .2, 1.005), (.8, .8, 1.2))
box("Deep", (.3, -.2, .3), (.7, .03, .7))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


@blender_only
def test_contacts_are_metres_in_a_centimetre_scene(tmp_path):
    """同じ大きさの物を、1 単位 1 m と 1 cm の場面に置く。隙間（5 mm）もめり込み（3 cm）も同じ長さで出る。"""
    make, found = tmp_path / "make.py", {}
    make.write_text(UNITS, encoding="utf-8")
    context = NS(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    for unit in ("1", "0.01"):
        launcher.run_blender(BLENDER, make, None, [unit, str(tmp_path / "scene.blend")])
        get("check.contacts").function({"blend": tmp_path / "scene.blend"}, {"pairs": [
            {"name": name, "a": {"objects": ["Body"]}, "b": {"objects": [name]}, "near_m": .01} for name in ("Near", "Deep")]},
            {"report": tmp_path / "out.json"}, context)
        report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
        event, = report["events"]
        assert event["pair"] == "Deep" and event["peak_depth_m"] == pytest.approx(.03, abs=1e-4)
        found[unit] = [event["location"], [pair["touch_frames"] for pair in report["pairs"]]]
    assert found["1"][1] == found["0.01"][1] == [1, 0]
    assert found["0.01"][0] == pytest.approx(found["1"][0], abs=1e-3)


def test_a_family_is_the_armature_with_its_meshes_and_children():
    a, b, objects = cast()
    assert [o.name for o in scene_gather.family(objects, a)] == ["A", "A:Body", "A:Pin"]
    assert [o.name for o in scene_gather.family(objects, b)] == ["B", "B:Body", "B:Hat"]
    assert scene_gather.merged_range([(1, 90), (10, 120)]) == (1, 120)
    root = Shape(**vars(thing("Root", kind="EMPTY")))
    a.parent = root                                                   # その人だけの親は一緒に、ほかの物も付いた親は残す
    assert [o.name for o in scene_gather.family([*objects, root], a)] == ["A", "A:Body", "A:Pin", "Root"]
    b.parent = root
    assert "Root" not in [o.name for o in scene_gather.family([*objects, root], a)]
    assert not scene_gather.moving(root)
    root.animation_data = NS(action="歩く", drivers=[], nla_tracks=[])
    assert scene_gather.moving(a)


@blender_only
@pytest.mark.parametrize("kind", ["own", "shared", "moving"])
def test_a_parented_character_goes_where_it_was_told(tmp_path, kind):
    """元のファイルで親（高さ 0.5 m・0.3 ラジアン）の付いたアーマチュア。指定した所へ動き、高さが残ること。動く親は止めること。"""
    make = tmp_path / "make.py"
    make.write_text(PARENTED, encoding="utf-8")
    for name in ("free", kind):
        launcher.run_blender(BLENDER, make, None, [name, str(tmp_path / f"{name}.blend")])
    characters = [{"input": "free"}, {"input": kind, "location": [1, 2, .25], "turn_deg": 90, "scale": 2.0}]
    outputs = {"blend": tmp_path / "scene.blend", "report": tmp_path / "gather.json"}
    context = NS(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    inputs = {name: tmp_path / f"{name}.blend" for name in ("free", kind)}
    if kind == "moving":
        with pytest.raises(ToolError, match="Root"):
            get("scene.gather").function(inputs, {"characters": characters}, outputs, context)
        return
    get("scene.gather").function(inputs, {"characters": characters}, outputs, context)
    row = json.loads((tmp_path / "gather.json").read_text(encoding="utf-8"))["characters"][1]
    assert row["location"] == pytest.approx([1, 2, .25], abs=1e-4) and row["turn_deg"] == pytest.approx(90, abs=1e-2) and row["scale"] == pytest.approx(2)
    assert row["armature_at"] == pytest.approx([1, 2, 1.25], abs=1e-4)          # 0.25 + 高さ 0.5 × 2


@blender_only
def test_places_are_metres_in_a_centimetre_scene(tmp_path):
    """1 Blender 単位 = 1 cm の場面でも、置き場所は m。単位の違う .blend は混ぜない。"""
    make = tmp_path / "make.py"
    make.write_text(PARENTED, encoding="utf-8")
    for name, kind, unit in (("a", "free", "0.01"), ("b", "own", "0.01"), ("metre", "free", "1")):
        launcher.run_blender(BLENDER, make, None, [kind, str(tmp_path / f"{name}.blend"), unit])
    outputs = {"blend": tmp_path / "scene.blend", "report": tmp_path / "gather.json"}
    context = NS(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    gather = get("scene.gather").function
    gather({name: tmp_path / f"{name}.blend" for name in ("a", "b")},
           {"characters": [{"input": "a"}, {"input": "b", "location": [1, 2, .25]}]}, outputs, context)
    report = json.loads((tmp_path / "gather.json").read_text(encoding="utf-8"))
    row = report["characters"][1]
    assert report["scale_length"] == pytest.approx(.01) and row["location"] == pytest.approx([1, 2, .25], abs=1e-4)
    assert row["armature_at"] == pytest.approx([1, 2, .255], abs=1e-4)          # 0.25 m + 高さ 0.5 cm
    look = tmp_path / "look.py"
    look.write_text("import bpy, json, sys\nsource, out = sys.argv[sys.argv.index('--') + 1:]\nbpy.ops.wm.open_mainfile(filepath=source)\n"
                    "json.dump(list(bpy.data.objects['b:place'].location), open(out, 'w'))\n", encoding="utf-8")
    launcher.run_blender(BLENDER, look, None, [str(outputs["blend"]), str(tmp_path / "place.json")])
    assert json.loads((tmp_path / "place.json").read_text(encoding="utf-8")) == pytest.approx([100, 200, 25], abs=1e-3)
    with pytest.raises(ToolError, match="単位"):
        gather({name: tmp_path / f"{name}.blend" for name in ("a", "metre")}, {"characters": [{"input": "a"}, {"input": "metre"}]}, outputs, context)


TWO_SCENES = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 3
data = bpy.data.armatures.new("A")
rig = bpy.data.objects.new("A", data)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
data.edit_bones.new("hips").tail = (0, 0, 1)
bpy.ops.object.mode_set(mode="OBJECT")
for name in ("Body", "Floor"):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))
bpy.data.objects["Body"].parent = rig
second = bpy.data.scenes.new("Second")
second.frame_start, second.frame_end = 1, 3
for obj in list(scene.objects):
    second.collection.objects.link(obj)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


@blender_only
def test_objects_shared_by_two_scenes_are_gathered_once(tmp_path):
    """同じ物が 2 つのシーンに入っている .blend。名前を 2 度付けたり、床を 2 度消そうとして止まったりしない。"""
    make = tmp_path / "make.py"
    make.write_text(TWO_SCENES, encoding="utf-8")
    launcher.run_blender(BLENDER, make, None, [str(tmp_path / "a.blend")])
    context = NS(tools={"blender": BLENDER}, step_dir=tmp_path, recipe_dir=tmp_path)
    get("scene.gather").function({"a": tmp_path / "a.blend"}, {"characters": [{"input": "a"}, {"input": "a", "name": "b", "location": [1, 0, 0]}]},
                                 {"blend": tmp_path / "scene.blend", "report": tmp_path / "gather.json"}, context)
    row = json.loads((tmp_path / "gather.json").read_text(encoding="utf-8"))["characters"][1]
    assert sorted(row["objects"].values()) == ["b", "b:Body"] and row["armature_at"] == pytest.approx([1, 0, 0], abs=1e-4)


PARENTED = """
import bpy, sys
kind, path, *unit = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 3
scene.unit_settings.scale_length = float(unit[0]) if unit else 1
data = bpy.data.armatures.new("A")
rig = bpy.data.objects.new("A", data)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
bone = data.edit_bones.new("hips")
bone.tail = (0, 0, 1)
bpy.ops.object.mode_set(mode="OBJECT")
if kind != "free":
    root = bpy.data.objects.new("Root", None)
    scene.collection.objects.link(root)
    rig.parent, root.location, root.rotation_euler = root, (0, 0, .5), (0, 0, .3)
    if kind != "own":
        other = bpy.data.objects.new("Stand", None)
        scene.collection.objects.link(other)
        other.parent = root
    if kind == "moving":
        root.keyframe_insert("location", frame=1)
bpy.ops.wm.save_as_mainfile(filepath=path)
"""


GATHER = """
import json, sys
argv = sys.argv[sys.argv.index("--") + 1:]
value = lambda flag: argv[argv.index(flag) + 1]
settings = json.load(open(value("--settings"), encoding="utf-8"))
open(value("--out"), "wb").write(b"BLENDER")
json.dump({"frames": [1, 2], "fps": 30, "characters": [{"name": c["name"], "armature": c["name"], "bones": 1, "source": "base", **c}
                                                       for c in settings["characters"]]}, open(value("--report"), "w", encoding="utf-8"))
"""


def _gather(tmp_path, parameters, names=("a", "b")):
    blender = str(stand_in_executable(tmp_path, "blender", GATHER))
    for name in names:
        (tmp_path / f"{name}.blend").write_bytes(b"BLENDER")
    outputs = {"blend": tmp_path / "scene.blend", "report": tmp_path / "gather.json"}
    context = NS(tools={"blender": blender}, step_dir=tmp_path, recipe_dir=tmp_path)
    return get("scene.gather").function({name: tmp_path / f"{name}.blend" for name in names}, parameters, outputs, context)


def test_gather_hands_every_character_and_place_to_blender(tmp_path):
    parameters = {"characters": [{"input": "a"}, {"input": "b", "name": "相手", "location": [1, 0, 0], "turn_deg": 180}]}
    validator("scene.gather").validate(parameters)
    _gather(tmp_path, parameters)
    settings = json.loads((tmp_path / "gather_settings.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in settings["characters"]] == ["a", "相手"] and settings["characters"][1]["turn_deg"] == 180 and settings["stage"] is None


@pytest.mark.parametrize("characters, message", [
    ([], "characters"), ([{"input": "a"}], "使われていません"), ([{"input": "a"}, {"input": "b", "name": "a"}], "重なって"),
    ([{"input": "z"}], "input"), ([{"input": "a"}, {"input": "b", "location": [1, 2]}], "location"),
    ([{"input": "a", "name": "x:y"}, {"input": "b"}], "name")])
def test_gather_refuses_bad_characters(tmp_path, characters, message):
    with pytest.raises(ToolError, match=message):
        _gather(tmp_path, {"characters": characters})


# ---------------------------------------------------------------- アーマチュアと骨の名前
def test_bone_names_fall_back_to_the_prefix():
    names = rig_names.BoneNames("mixamorig:", {"Hips": "腰"})
    assert names + "Hips" == "腰" and names + "Head" == "mixamorig:Head"
    assert names.mixamo("腰") == "Hips" and names.mixamo("mixamorig:Head") == "Head"
    plain = rig_names.BoneNames("mixamorig:")
    assert plain + "Hips" == "mixamorig:Hips" and plain.mixamo("mixamorig:LeftHand") == "LeftHand"
    with pytest.raises(SystemExit, match="同じ骨"):
        rig_names.BoneNames("", {"Hips": "a", "Spine": "a"})


def test_the_armature_is_the_first_one_unless_named():
    a, b, objects = cast()
    assert rig_names.pick_armature(objects, "") is a and rig_names.pick_armature(objects, "B") is b
    assert len(rig_names.meshes_of(objects, a, "")) == 4                                    # 名指ししなければ全部のメッシュ（前と同じ）
    assert [o.name for o in rig_names.meshes_of(objects, a, "A")] == ["A:Body"]
    with pytest.raises(SystemExit, match="C"):
        rig_names.pick_armature(objects, "C")


def test_rig_options_become_arguments_only_when_given(tmp_path):
    context = NS(step_dir=tmp_path)
    assert rig_options.arguments({}, context, "x") == []
    args = rig_options.arguments({"armature": "B", "bone_map": {"Hips": "腰"}}, context, "x")
    assert args[:2] == ["--armature", "B"] and json.loads((tmp_path / "bone_map.json").read_text(encoding="utf-8")) == {"Hips": "腰"}
    for bad in ({"armature": ""}, {"bone_map": {}}, {"bone_map": {"Hips": "a", "Spine": "a"}}):
        with pytest.raises(ToolError):
            rig_options.arguments(bad, context, "x")
    for operation in ("motion.retarget", "motion.twist_split", "motion.ground_feet", "motion.push_hands"):
        validator(operation).validate({"armature": "B", "bone_map": {"Hips": "腰"}})
