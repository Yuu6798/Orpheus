"""look.lit の over: 前髪に隠れた眉や目尻を、髪の上へ薄く透かして見せる写し。
設定の確かめは工程の側で、写しをカメラの方へ寄せる計算は、代役（lit_nodes_stand_in）で作ったノードを数で解いて調べる。描いた絵は、
本物の Blender がある所だけ（MODEL3D_BLENDER。合成の場面）。"""
import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as M

import numpy as np
import pytest
from lit_nodes_stand_in import fake_bpy, feeding, solve
from model3d.blender_adapter import lit_look, over_look
from model3d.io import ToolError, atomic_json
from model3d.ops.look_ops import _lit_settings
from PIL import Image


def test_the_operation_keeps_only_the_written_settings():
    full = {"alpha": 0.5, "distance_m": 0.02, "attribute": "tail", "bone": "head", "turn_deg": [30, 50]}
    assert _lit_settings({"over": {"brow": {"alpha": 1}, "lash": full}}) == {
        "meshes": None, "over": {"brow": {"alpha": 1.0}, "lash": {**full, "turn_deg": [30.0, 50.0]}}}
    assert "over" not in _lit_settings({})


@pytest.mark.parametrize(("over", "message"), [
    ({}, "1 つ以上"),
    ({"brow": {}}, "alpha"),
    ({"brow": {"alpha": 1.2}}, "0〜1"),
    ({"brow": {"alpha": 0.5, "distance_m": 0}}, "distance_m"),
    ({"brow": {"alpha": 0.5, "attribute": ""}}, "属性"),
    ({"brow": {"alpha": 0.5, "bone": 3}}, "骨"),
    ({"brow": {"alpha": 0.5, "turn_deg": [60, 37]}}, "下を上より"),
    ({"brow": {"alpha": 0.5, "turn_deg": [-5, 60]}}, "0〜180"),
    ({"brow": {"alpha": 0.5, "shadow": True}}, "知らない鍵"),
])
def test_the_operation_rejects_bad_settings(over, message):
    with pytest.raises(ToolError, match=message):
        _lit_settings({"over": over})


def placed(degrees, place=(0, 0, 0), linear=None):
    """上向きの軸で回し、place に置く 4 × 4 の行列。linear は、先に掛ける 3 × 3 の行列（省くと、Z 軸を -Y へ向ける回転）。"""
    c, s, out = math.cos(math.radians(degrees)), math.sin(math.radians(degrees)), np.eye(4)
    out[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ (np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) if linear is None else linear)
    out[:3, 3] = place
    return out


UNEVEN = placed(25, (0.3, -0.1, 0.2), np.diag([0.5, 2.0, 0.25]) @ placed(40)[:3, :3])      # 軸ごとに倍率が違い、向きも傾いた物体


def pushed(camera, orthographic, head=0.0, attribute=None, drawn=1.0, point=(0.1, 0.0, 1.4), own=None):
    """世界の点 point にある写しの頂点を寄せる量（世界の座標）と、濃さ。camera は (位置, 上向きの軸の角度)、head は頭の角度、own は写しの行列。"""
    own = np.eye(4) if own is None else own
    tree = over_look.push_group(fake_bpy(), "over", {"turn_deg": [37, 60], "attribute": attribute}, M(name="mark"), 0.03)
    place, azimuth = camera
    known = {"GeometryNodeInputActiveCamera": placed(azimuth, place), "GeometryNodeSelfObject": own, None: placed(head)}      # つながっていなければ目印

    def matrix(node):
        links = node.inputs["Object"].links
        return known[links[0].from_node.bl_idname if links else None]
    given = {("GeometryNodeObjectInfo", "Transform"): matrix, ("GeometryNodeObjectInfo", "Location"): lambda node: matrix(node)[:3, 3],
             ("GeometryNodeInputPosition", "Position"): (np.linalg.inv(own) @ np.append(point, 1))[:3],
             ("GeometryNodeCameraInfo", "Is Orthographic"): orthographic, ("GeometryNodeInputNamedAttribute", "Attribute"): drawn}
    move = next(n for n in tree.nodes if n.bl_idname == "GeometryNodeSetPosition")
    store, _ = feeding(tree, move, "Geometry")
    assert store.inputs["Name"].default_value == over_look.OVER_MARK
    return own[:3, :3] @ solve(feeding(tree, move, "Offset")[1], given), solve(feeding(tree, store, "Value")[1], given)


@pytest.mark.parametrize("own", [None, UNEVEN], ids=["plain", "uneven"])
def test_the_copy_slides_along_the_line_of_sight(own):
    """倍率が軸ごとに違う物体でも、世界の長さで 3 cm、見ている線の上を動く。"""
    eye, point = np.array([0.4, -2.0, 1.5]), np.array([0.1, 0.0, 1.4])
    offset, _ = pushed((eye, 0), orthographic=False, own=own)
    assert offset == pytest.approx(0.03 * (eye - point) / np.linalg.norm(eye - point))   # 透視: 頂点とカメラを結ぶ線の上
    offset, _ = pushed((eye, 30), orthographic=True, own=own)
    assert offset == pytest.approx([0.03 * math.sin(math.radians(30)), -0.03 * math.cos(math.radians(30)), 0])


@pytest.mark.parametrize("own", [None, UNEVEN], ids=["plain", "uneven"])
def test_the_copy_fades_when_seen_from_the_side_of_the_head(own):
    far = [0, -5, 1.4]
    def strength(azimuth, head=0.0, **more):
        return pushed((far, azimuth), orthographic=True, head=head, own=own, **more)[1]
    assert [strength(a) for a in (0, 37, -37, 60, 90, 180)] == pytest.approx([1, 1, 1, 0, 0, 0])
    assert 0 < strength(55) < strength(45) < 1
    assert strength(70, head=70) == pytest.approx(1) and strength(0, head=70) == pytest.approx(0)       # 頭と一緒に回る
    assert strength(0, attribute="tail", drawn=0.25) == pytest.approx(0.25)
    assert strength(0, attribute="tail", drawn=3.0) == 1                                 # 1 より濃くはしない


def test_the_material_of_the_copy_mixes_by_strength_and_facing():
    bpy = fake_bpy()
    made = over_look.material(bpy, ("color", (0.5, 0.1, 0.05, 1)), 0.4, "brow.over", lit_look.source_color)
    tree = made.node_tree
    out = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    mix, _ = feeding(tree, out, "Surface")
    assert [feeding(tree, mix, key)[0].bl_idname for key in ("Shader", "Shader_001")] == ["ShaderNodeBsdfTransparent", "ShaderNodeEmission"]
    factor = feeding(tree, mix, "Fac")[1]
    assert tree.nodes["alpha"] is factor.node

    def shown(facing, strength):
        return solve(factor, {("ShaderNodeNewGeometry", "Normal"): np.array([0, 0, 1]), ("ShaderNodeNewGeometry", "Incoming"): np.array([0, 0, facing]),
                              ("ShaderNodeAttribute", "Factor"): strength})
    assert [shown(1, 1), shown(1, 0.5), shown(0.3, 1), shown(-1, 1)] == pytest.approx([0.4, 0.2, 0, 0])
    assert (made.surface_render_method, made.show_transparent_back) == ("BLENDED", False)
    assert next(n for n in tree.nodes if n.bl_idname == "ShaderNodeAttribute").attribute_name == over_look.OVER_MARK


def test_a_boned_mesh_needs_the_head_bone_and_the_attribute_must_exist():
    rig = M(name="Rig", type="ARMATURE", data=M(bones={"head": None, "hips": None}))
    brow = M(name="brow", modifiers=[M(type="SUBSURF"), M(type="ARMATURE", object=rig)], parent=None, data=M(attributes={}))
    for bone in (None, "neck"):
        with pytest.raises(SystemExit, match="頭の骨"):
            over_look.front_mark(None, brow, bone, {})
    still = M(name="brow", modifiers=[], parent=None, data=M(attributes=[M(name="other")]))
    with pytest.raises(SystemExit, match="アーマチュアで動くメッシュではありません"):
        over_look.front_mark(None, still, "head", {})
    assert over_look.rig_of(brow) is over_look.rig_of(M(modifiers=[], parent=rig)) is rig
    assert over_look.front_mark(None, brow, "head", {("Rig", "head"): "mark"}) == "mark"                # 同じ骨の目印は 1 つ
    bpy = M(context=M(scene=M(unit_settings=M(scale_length=1.0)), view_layer=M(update=lambda: None)), data=M(objects={"brow": still}))
    with pytest.raises(SystemExit, match="tail"):
        over_look.copies(bpy, {"brow": {"alpha": 1, "attribute": "tail"}}, {}, None)


# 合成の場面（1 画素 = 1 cm）: 眉の板と、その手前 1 cm の髪の板（眉の下半分を隠す）、手前 6 cm の髪の板（右の端を隠す）。
# どれも頭の骨で動く。アーマチュアは、横に 90 度回して、横と奥を半分・縦を 5 倍にした物。眉の濃さは、左半分が 0、右半分が 1
SCENE = r'''
import math, sys
import bpy
from mathutils import Matrix
out = sys.argv[sys.argv.index("--") + 1]
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
rig = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
bpy.context.scene.collection.objects.link(rig)
rig.matrix_world = Matrix.Translation((0.3, 0.2, 0)) @ Matrix.Rotation(math.radians(90), 4, "Z") @ Matrix.Diagonal((0.5, 0.5, 5.0, 1.0))
bpy.context.view_layer.objects.active = rig
bpy.context.view_layer.update()
to_rig = rig.matrix_world.inverted()
bpy.ops.object.mode_set(mode="EDIT")
bone = rig.data.edit_bones.new("head")
bone.head, bone.tail, bone.roll = to_rig @ __import__("mathutils").Vector((0, 0, 0)), to_rig @ __import__("mathutils").Vector((0, 0.3, 0.5)), 0.7
bpy.ops.object.mode_set(mode="OBJECT")

def plate(name, colour, y, xs, z0, z1):
    data = bpy.data.meshes.new(name)
    points = [to_rig @ __import__("mathutils").Vector((x, y, z)) for z in (z0, z1) for x in xs]
    data.from_pydata(points, [], [(i, i + 1, i + 1 + len(xs), i + len(xs)) for i in range(len(xs) - 1)])
    m = bpy.data.materials.new(name)
    next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (*colour, 1)
    data.materials.append(m)
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = rig
    ob.modifiers.new("rig", "ARMATURE").object = rig
    ob.vertex_groups.new(name="head").add(list(range(len(points))), 1, "REPLACE")
    return ob

brow = plate("brow", (0.5, 0.1, 0.05), 0.0, (-0.4, -0.02, 0.02, 0.4), 0.1, 0.3)
brow.data.attributes.new("tail", "FLOAT", "POINT").data.foreach_set("value", [0, 0, 1, 1] * 2)
plate("hair", (0.1, 0.2, 0.6), -0.01, (-0.9, 0.9), 0.0, 0.2)
plate("near", (0.1, 0.6, 0.2), -0.06, (0.3, 0.9), 0.0, 0.2)
bpy.ops.wm.save_as_mainfile(filepath=out)
'''
SHOT = r'''
import json, math, sys
import bpy
from mathutils import Matrix
source, folder, shots = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=source)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples, scene.render.filter_size = 4, 0.01
scene.render.resolution_x = scene.render.resolution_y = 200
scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGB"
scene.view_settings.view_transform, scene.world, scene.render.dither_intensity = "Standard", None, 0
head = bpy.data.objects["Rig"].pose.bones["head"]
rest = head.matrix.copy()
if "over_brow" in bpy.data.objects:                      # 写しは、メッシュの中身を分け合い、影を落とさない
    copy = bpy.data.objects["over_brow"]
    assert copy.data == bpy.data.objects["brow"].data and not copy.visible_shadow
for frame, (name, kind, azimuth, turn) in enumerate(json.loads(shots), 1):
    camera = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    camera.data.type = kind
    camera.data.ortho_scale, camera.data.angle = 2.0, 2 * math.atan(1 / 3)               # 透視でも、原点の所で 1 画素 = 1 cm
    camera.matrix_world = Matrix.Rotation(math.radians(azimuth), 4, "Z") @ Matrix.Translation((0, -3, 0)) @ Matrix.Rotation(math.radians(90), 4, "X")
    scene.collection.objects.link(camera)
    scene.timeline_markers.new(name, frame=frame).camera = camera                        # カットごとに、カメラを切り替える
    to_world = bpy.data.objects["Rig"].matrix_world
    head.matrix = to_world.inverted() @ Matrix.Rotation(math.radians(turn), 4, "Z") @ to_world @ rest
    for path in ("location", "rotation_quaternion", "scale"):
        head.keyframe_insert(path, frame=frame)
scene.frame_start, scene.frame_end = 1, len(json.loads(shots))
scene.render.filepath = folder + "/"
bpy.ops.render.render(animation=True)
'''


def srgb(linear):
    return [round(255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)) for v in linear]


@pytest.mark.blender
@pytest.mark.skipif(not os.getenv("MODEL3D_BLENDER"), reason="set MODEL3D_BLENDER to the Blender executable")
def test_blender_shows_the_brow_through_the_hair_from_the_front(tmp_path):
    from model3d import executor
    blender = os.environ["MODEL3D_BLENDER"]

    def script(name, text, *args):
        (tmp_path / name).write_text(text, encoding="utf-8")
        subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python",
                        str(tmp_path / name), "--", *map(str, args)], check=True, capture_output=True, timeout=180)

    script("scene.py", SCENE, tmp_path / "scene.blend")
    looks = {}
    for name, over in (("with", {"over": {"brow": {"alpha": 0.5, "attribute": "tail", "bone": "head"}}}), ("without", {})):
        atomic_json(tmp_path / f"{name}.json", {"schema_version": "model3d-recipe/0.1", "name": name, "inputs": {"scene": {"path": "scene.blend"}},
                    "steps": [{"id": "look", "operation": "look.lit", "inputs": {"blend": "$inputs.scene"},
                               "parameters": {"blender": blender, "unlit": {"brow": 1, "hair": 1, "near": 1}, **over},
                               "outputs": {"blend": "look.blend", "report": "look.json"}}]})
        step = executor.run_recipe(tmp_path / f"{name}.json", tmp_path / "runs")["steps"]["look"]
        assert step["status"] == "succeeded", step
        looks[name] = json.loads(Path(step["artifacts"]["report"]).read_text(encoding="utf-8"))
        shots = [["front", "ORTHO", 0, 0], ["part", "ORTHO", 48, 0], ["side", "ORTHO", 70, 0], ["turned", "ORTHO", 0, 48], ["near", "PERSP", 0, 0]]
        (tmp_path / name).mkdir()
        script("shot.py", SHOT, step["artifacts"]["blend"], tmp_path / name, json.dumps(shots))
    assert looks["with"]["over"] == [{"mesh": "brow", "copy": "over_brow", "alpha": 0.5, "bone": "head"}] and "over" not in looks["without"]
    assert looks["with"]["slots"] == looks["without"]["slots"] and looks["with"]["object_slots"] == []
    images = {(name, k): np.asarray(Image.open(tmp_path / name / f"{k:04d}.png").convert("RGB")).astype(int) for name in looks for k in range(1, 6)}

    brow, hair, near = (0.5, 0.1, 0.05), (0.1, 0.2, 0.6), (0.1, 0.6, 0.2)

    def seen(strength):
        return pytest.approx(srgb(h + (b - h) * 0.5 * strength for b, h in zip(brow, hair, strict=True)), abs=1)

    def at(shot, x, z, azimuth=0.0):                     # 髪の板の上の点 (x, z) が写る画素
        across = x * math.cos(math.radians(azimuth)) - 0.01 * math.sin(math.radians(azimuth))
        return images["with", shot][int(100 - 100 * z), int(100 + 100 * across)].tolist()

    t = (math.cos(math.radians(48)) - 0.5) / (math.cos(math.radians(37)) - 0.5)
    half = t * t * (3 - 2 * t)                           # 37 度で 1、60 度で 0
    assert at(1, 0.2, 0.15) == seen(1) and at(1, -0.2, 0.15) == seen(0)                  # 濃さの属性が 1 の側だけ
    assert at(1, 0.2, 0.25) == at(1, -0.2, 0.25) == pytest.approx(srgb(brow), abs=1)     # 隠れていない所の色は変わらない
    assert at(1, 0.35, 0.15) == pytest.approx(srgb(near), abs=1)                         # 寄せる 3 cm より手前の髪は、透けない
    assert at(2, 0.2, 0.15, 48) == seen(half) and at(3, 0.1, 0.15, 70) == seen(0)        # 横から見るほど消える
    assert at(4, 0.2, 0.15, -48) == seen(half)                                           # 頭を回しても同じ
    for shot in range(1, 6):                             # 変わるのは、髪に隠れた眉の所だけ（透視でも、はみ出さない）
        changed = np.argwhere(np.abs(images["with", shot] - images["without", shot]).max(axis=2) > 1)
        if shot == 3:
            assert not len(changed)
            continue
        (top, left), (bottom, right) = changed.min(axis=0), changed.max(axis=0)
        assert 78 <= top <= 81 and 88 <= bottom <= 91 and right - left > 15, (shot, top, bottom, left, right)
