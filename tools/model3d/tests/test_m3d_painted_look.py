"""look.lit の、塗った絵をそのまま見せる塗り（painted・matcap・skin）と、その影のための光（shadow_lights）。
ノードの作りは代役（lit_nodes_stand_in）で、肌の式はノードを数で解いて、設定の確かめは工程の側で調べる。描いた絵の色は、
本物の Blender がある所だけ（MODEL3D_BLENDER。合成の場面）。"""
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as M

import numpy as np
import pytest
from lit_nodes_stand_in import describe, fake_bpy, feeding, solve
from model3d.blender_adapter import lit_look, painted_look
from model3d.io import ToolError, atomic_json
from model3d.ops.look_ops import _lit_settings
from PIL import Image

SOURCE = M(name="cloth", use_backface_culling=False)
PICTURE = ("image", M(image=M(name="cloth.png"), interpolation="Linear", extension="EXTEND"))
SHADE = [0.4, 0.3, 0.5]
SKY = [0.6, 0.7, 0.8]
LIGHT = {"from": [30, 40], "receivers": ["Body"]}


def light_in(bpy, name="key", kind="SUN"):
    light = M(name=name, type="LIGHT", data=M(type=kind))
    bpy.data.objects = M(get={name: light}.get)
    return light


def test_the_picture_is_only_darkened_where_the_light_does_not_reach():
    bpy = fake_bpy()
    skin = lit_look.painted_material(bpy, SOURCE, PICTURE, "painted", {"shade": SHADE})
    tree = skin.node_tree
    assert skin[lit_look.MARK] == "cloth" and skin[painted_look.LOOK_MARK] == "painted"
    assert lit_look.AMBIENT not in tree.nodes and lit_look.SCALE_MARK not in skin     # まわりの明るさは入れない
    colour, _ = feeding(tree, next(n for n in tree.nodes if n.type == "EMISSION"), "Color")
    assert colour.operation == "MULTIPLY"
    picture, socket = feeding(tree, colour, "Vector")
    assert (picture.bl_idname, socket.name, picture.extension) == ("ShaderNodeTexImage", "Color", "EXTEND")
    tint, socket = feeding(tree, colour, "Vector_001")
    assert (tint.data_type, socket.identifier) == ("RGBA", "Result_Color")
    values = {s.identifier: s.default_value for s in tint.inputs if s.default_value is not None}
    assert values == {"A_Color": (0.4, 0.3, 0.5, 1.0), "B_Color": (1.0, 1.0, 1.0, 1.0)}      # 影の所は影の色、光の所は絵のまま
    step, _ = feeding(tree, tint, "Factor_Float")
    assert step.interpolation_type == "SMOOTHSTEP"
    assert (step.inputs["From Min"].default_value, step.inputs["From Max"].default_value) == painted_look.PAINTED_BAND
    diffuse = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfDiffuse")
    assert feeding(tree, diffuse, "Normal") is None                                      # 面の向きも見る
    assert not any(n.bl_idname == "ShaderNodeCombineXYZ" for n in tree.nodes)


def test_shadow_only_fixes_the_normal_to_the_direction_of_the_light():
    bpy = fake_bpy()
    light = light_in(bpy)
    skin = lit_look.painted_material(bpy, SOURCE, PICTURE, "painted", {"shade": SHADE, "band": [0.1, 0.2], "shadow_only": "key"})
    tree = skin.node_tree
    diffuse = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfDiffuse")
    direction, _ = feeding(tree, diffuse, "Normal")
    assert direction.bl_idname == "ShaderNodeCombineXYZ"
    for axis, socket in enumerate(direction.inputs):                                     # 光の行列の 3 列目（光の Z 軸）
        assert socket.driver.type == "SUM" and len(socket.driver.variables) == 1         # Python の式は使わない
        target = socket.driver.variables[0].targets[0]
        assert target.id is light and target.data_path == f"matrix_world[2][{axis}]"
    step = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeMapRange")
    assert (step.inputs["From Min"].default_value, step.inputs["From Max"].default_value) == (0.1, 0.2)
    with pytest.raises(SystemExit, match="光がありません"):
        lit_look.painted_material(bpy, SOURCE, PICTURE, "painted", {"shade": SHADE, "shadow_only": "none"})
    light_in(bpy, "lamp", "POINT")
    with pytest.raises(SystemExit, match="太陽"):
        lit_look.painted_material(bpy, SOURCE, PICTURE, "painted", {"shade": SHADE, "shadow_only": "lamp"})


def test_a_matcap_reads_the_picture_by_the_direction_of_the_surface():
    skin = lit_look.painted_material(fake_bpy(), SOURCE, PICTURE, "matcap", None)
    tree = skin.node_tree
    assert skin[painted_look.LOOK_MARK] == "matcap" and len(describe(tree)["nodes"]) == 6
    picture, _ = feeding(tree, next(n for n in tree.nodes if n.type == "EMISSION"), "Color")
    place, _ = feeding(tree, picture, "Vector")
    assert place.operation == "MULTIPLY_ADD"
    assert (place.inputs[1].default_value, place.inputs[2].default_value) == ((0.492, 0.492, 0.0), (0.5, 0.5, 0.0))
    to_camera, _ = feeding(tree, place, "Vector")
    assert (to_camera.vector_type, to_camera.convert_from, to_camera.convert_to) == ("NORMAL", "WORLD", "CAMERA")
    with pytest.raises(SystemExit, match="画像ノード"):
        lit_look.painted_material(fake_bpy(), SOURCE, ("color", (1, 1, 1, 1)), "matcap", None)


def soft_skin(colour, normal, light, eye, through=1.0, depth=1.0, red=1.0, sheen=1.0, edge=1.0):
    """skin の式を、ノードを使わずに書いたもの（ノードのつなぎ方と、Blender の絵の答え合わせに使う）。色は線形の RGB。"""
    def step(low, high, x):
        t = min(max((x - low) / (high - low), 0.0), 1.0)
        return t * t * (3 - 2 * t)

    def unit(v):
        return np.asarray(v, float) / np.linalg.norm(v)
    colour, normal, light, eye, up = (np.asarray(v, float) for v in (colour, normal, light, eye, (0, 0, 1)))
    side_on = 1 - abs(normal @ eye)
    through = 1 - step(-0.04, 0.20, normal @ light) * (1 - min(through, 1))              # 光に背を向けた面では、影を見ない
    facing = unit(normal + (0, 0, 0.30)) @ light                                         # 空からの柔らかい明かりの分、少し上へ起こす
    form = (step(-0.30, 0.62, facing) + step(-0.30, 1.04, facing)) / 2
    dark = depth * (0.55 * max(0.95 - form * (1 - 0.83 * (1 - through)), 0) + 0.07 * step(-0.3, 1.0, -normal[2]) + 0.11 * step(0.45, 1, side_on))
    warm = red * (0.40 * through * (1 - through) + 0.22 * form * (1 - form))
    tone = colour * np.exp(-dark * np.array([0.30, 1.0, 0.97])) * (1 - warm * np.array([0, 1, 0.95]))
    right = unit(np.cross(up, eye))
    behind = 0.7796 * right + 0.4145 * np.cross(up, right) + (0, 0, 0.4695)
    half = max(normal @ unit(light + eye), 0)
    glow = sheen * through * (0.26 * half ** 26 + 0.42 * half ** 200)
    rim = edge * max(0.42 * step(0.70, 0.96, side_on) * step(-0.1, 0.7, normal @ behind),
                     0.50 * step(0.58, 0.82, side_on) * step(0.12, 0.55, normal[2]) * through)
    amount = min(max((glow + rim) * step(0.50, 0.78, colour[1] / max(colour[0], 0.02)), 0), 1)
    return tone + (np.array([1, 0.985, 0.98]) - tone) * amount


def test_the_nodes_of_the_skin_solve_to_the_written_formula():
    group = painted_look.skin_group(fake_bpy())
    out = next(n for n in group.nodes if n.bl_idname == "NodeGroupOutput").inputs[0].links[0].from_socket
    rng = np.random.default_rng(4)
    spread = []
    for _ in range(300):
        normal, light, eye = (v / np.linalg.norm(v) for v in rng.normal(size=(3, 3)))
        colour, through, amounts = rng.uniform(0.05, 1, 3), rng.uniform(0, 1.1), rng.uniform(0, 2, 4)
        given = {("ShaderNodeNewGeometry", "Normal"): normal, ("ShaderNodeNewGeometry", "Incoming"): eye, ("NodeGroupInput", "Color"): colour,
                 ("NodeGroupInput", "Light"): light, ("NodeGroupInput", "Through"): through,
                 **{("NodeGroupInput", name): a for name, a in zip(painted_look.SKIN_AMOUNTS, amounts, strict=True)}}
        want = soft_skin(colour, normal, light, eye, through, *amounts)
        assert solve(out, given) == pytest.approx(want, abs=1e-9)
        spread.append(want / colour)
    assert np.ptp(spread, axis=0).min() > 0.5                                            # 明るい所から暗い所まで試している


def test_the_skins_share_one_group_and_read_the_shadow_of_their_light():
    bpy = fake_bpy()
    light = light_in(bpy)
    skins = [lit_look.painted_material(bpy, M(name=name, use_backface_culling=False), PICTURE, "skin", {"light": "key", **more})
             for name, more in (("face", {}), ("arm", {"depth": 1.5, "sheen": 0}))]
    nodes = [next(n for n in skin.node_tree.nodes if n.type == "GROUP") for skin in skins]
    assert nodes[0].node_tree is nodes[1].node_tree is bpy.data.node_groups.get(painted_look.SKIN_GROUP)
    assert [[n.inputs[name].default_value for name in painted_look.SKIN_AMOUNTS] for n in nodes] == [[1, 1, 1, 1], [1.5, 1, 0, 1]]
    tree = skins[0].node_tree
    direction, _ = feeding(tree, nodes[0], "Light")
    diffuse = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfDiffuse")
    assert feeding(tree, diffuse, "Normal")[0] is direction                              # 影の割合は、面の向きを使わずに読む
    assert direction.inputs[0].driver.variables[0].targets[0].id is light
    assert feeding(tree, nodes[0], "Color")[0].bl_idname == "ShaderNodeTexImage"


def test_the_light_comes_from_the_side_and_height_in_degrees():
    assert painted_look.towards(0, 0) == pytest.approx((0, -1, 0))                       # 正面
    assert painted_look.towards(90, 0) == pytest.approx((1, 0, 0))                       # キャラの左
    assert painted_look.towards(0, 90) == pytest.approx((0, 0, 1))                       # 真上
    assert np.linalg.norm(painted_look.towards(37, 21)) == pytest.approx(1)


def _light(name, receivers=None, **states):
    group = None if receivers is None else M(objects=[M(name=n) for n in receivers],
                                             collection_objects=[M(light_linking=M(link_state=s)) for s in receivers.values()])
    marks = states.pop("marks", {})
    return M(name=name, type="LIGHT", hide_render=states.get("hidden", False), get=marks.get, light_linking=M(receiver_collection=group))


def test_lights_that_also_reach_the_painted_meshes_are_named():
    objects = [_light("own", marks={painted_look.LIGHT_MARK: True}), _light("stage"), _light("off", hidden=True),
               _light("wall", {"Wall": "INCLUDE"}), _light("rim", {"Body": "INCLUDE", "Wall": "EXCLUDE"}),
               _light("spared", {"Body": "EXCLUDE", "Hair": "EXCLUDE"}), _light("half", {"Body": "EXCLUDE"}), M(name="Body", type="MESH")]
    bpy = M(data=M(objects=objects))
    assert painted_look.other_lights(bpy, ["Body", "Hair"]) == ["half", "rim", "stage"]


def test_the_operation_checks_and_passes_the_settings():
    settings = _lit_settings({"painted": {"cloth": {"shade": [0, 0.5, 1]}, "hair": {"shade": SHADE, "band": [0, 1], "shadow_only": "key"}},
                              "matcap": ["gold"], "unlit": {"eye": 1}, "skin": {"arm": {"light": "key", "depth": 2}},
                              "shadow_lights": {"key": {**LIGHT, "blockers": ["Hair"], "angle_deg": 0, "resolution_m": 0.001, "filter_px": 0}}})
    assert settings == {"meshes": None, "unlit": {"eye": 1.0}, "matcap": ["gold"], "skin": {"arm": {"light": "key", "depth": 2.0}},
                        "painted": {"cloth": {"shade": [0.0, 0.5, 1.0]}, "hair": {"shade": SHADE, "band": [0.0, 1.0], "shadow_only": "key"}},
                        "shadow_lights": {"key": {"from": [30.0, 40.0], "receivers": ["Body"], "blockers": ["Hair"], "angle_deg": 0.0,
                                                  "resolution_m": 0.001, "filter_px": 0.0}}}
    assert painted_look.kinds(settings) == {"cloth": "painted", "hair": "painted", "gold": "matcap", "arm": "skin"}
    assert painted_look.kinds({}) == {}


@pytest.mark.parametrize("parameters, message", [
    ({"painted": {}}, "painted"),
    ({"painted": {"cloth": {}}}, "shade"),
    ({"painted": {"cloth": {"shade": [1, 1, 1.2]}}}, "painted.cloth.shade"),
    ({"painted": {"cloth": {"shade": SHADE, "band": [0.4, 0.3]}}}, "painted.cloth.band"),
    ({"painted": {"cloth": {"shade": SHADE, "shadow_only": True}}}, "shadow_only"),
    ({"painted": {"cloth": {"shade": SHADE, "gain": 1}}}, "知らない鍵"),
    ({"matcap": []}, "matcap"),
    ({"matcap": ["cloth"], "painted": {"cloth": {"shade": SHADE}}}, "painted と matcap の両方"),
    ({"painted": {"cloth": {"shade": SHADE}}, "soft": ["cloth"]}, "soft と painted の両方"),
    ({"matcap": ["gold"], "unlit": {"gold": 1}}, "unlit と matcap の両方"),
    ({"skin": {"arm": {"light": "key"}}, "painted": {"arm": {"shade": SHADE}}}, "painted と skin の両方"),
    ({"skin": {"arm": {}}}, "light"),
    ({"skin": {"arm": {"light": "key", "depth": -1}}}, "depth"),
    ({"skin": {"arm": {"light": ""}}}, "skin.arm.light"),
    ({"matcap": ["gold"], "rim": {"left": [1, 0, 0], "right": [0, 0, 1], "edge": [0.4, 0.9], "materials": {"gold": 1}}}, "rim.materials"),
    ({"shadow_lights": {"key": {"from": [0, 40]}}}, "receivers"),
    ({"shadow_lights": {"key": {"from": [0, 100], "receivers": ["Body"]}}}, "-90"),
    ({"shadow_lights": {"key": {**LIGHT, "receivers": []}}}, "receivers"),
    ({"shadow_lights": {"key": {**LIGHT, "blockers": []}}}, "blockers"),
    ({"shadow_lights": {"key": {**LIGHT, "resolution_m": 0}}}, "resolution_m"),
    ({"shadow_lights": {"key": {**LIGHT, "energy": 3}}}, "知らない鍵"),
])
def test_the_operation_rejects_bad_settings(parameters, message):
    with pytest.raises(ToolError, match=message):
        _lit_settings(parameters)


# 合成の場面（1 画素 = 1 cm。カメラは正面の -Y から、正射影）: 壁の手前の棒の影、左右で向きの違う屋根、面の向きで引く球、肌の球
SCENE = r'''
import math, sys
import bpy
out, picture = sys.argv[sys.argv.index("--") + 1:]
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)

def material(name, colour=None):
    m = bpy.data.materials.new(name)
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    if colour is None:
        node = m.node_tree.nodes.new("ShaderNodeTexImage")
        node.image, node.interpolation = bpy.data.images.load(picture), "Closest"
        m.node_tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*colour, 1)
    return m

def mesh(name, points, faces, mat):
    data = bpy.data.meshes.new(name)
    data.from_pydata(points, [], faces)
    data.materials.append(mat)
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    return ob

mesh("Wall", [(-1, 0.5, -1), (1, 0.5, -1), (1, 0.5, 0), (-1, 0.5, 0)], [(0, 1, 2, 3)], material("wall", (0.8, 0.4, 0.2)))
mesh("Bar", [(-0.1, -0.2, -1), (0.1, -0.2, -1), (0.1, -0.2, 0), (-0.1, -0.2, 0)], [(0, 1, 2, 3)], material("bar", (0.2, 0.2, 0.9)))
mesh("Roof", [(-0.5, 0.5, 0.1), (0, 0, 0.1), (0, 0, 0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.1), (0.5, 0.5, 0.5)],
     [(0, 1, 2, 3), (1, 4, 5, 2)], material("roof", (0.5, 0.6, 0.7)))
mesh("Flat", [(-0.5, 0.4, 0.55), (0, -0.1, 0.55), (0, -0.1, 0.65), (-0.5, 0.4, 0.65), (0.5, 0.4, 0.55), (0.5, 0.4, 0.65)],
     [(0, 1, 2, 3), (1, 4, 5, 2)], material("flat", (0.5, 0.6, 0.7)))
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, segments=96, ring_count=48, location=(0.75, 0, 0.8))
ball = bpy.context.object
ball.name = "Ball"
ball.data.materials.append(material("ball"))
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, segments=96, ring_count=48, location=(-0.75, 0, 0.8))
arm = bpy.context.object
arm.name = "Arm"
arm.data.materials.append(material("arm", (0.75, 0.55, 0.5)))
for polygon in [*ball.data.polygons, *arm.data.polygons]:
    polygon.use_smooth = True
lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "SUN"))     # もとからある光。棒だけを照らす
lamp.data.energy = 5
bpy.context.scene.collection.objects.link(lamp)
group = bpy.data.collections.new("lamp only")
group.objects.link(bpy.data.objects["Bar"])
lamp.light_linking.receiver_collection = group
bpy.ops.wm.save_as_mainfile(filepath=out)
'''
SHOT = r'''
import math, sys
import bpy
source, out, turn = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=source)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples, scene.render.filter_size = 16, 0.01
scene.render.resolution_x = scene.render.resolution_y = 200
scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGB"
scene.view_settings.view_transform, scene.world, scene.render.dither_intensity = "Standard", None, 0
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.data.type, camera.data.ortho_scale = "ORTHO", 2.0
camera.location, camera.rotation_euler = (0, -5, 0), (math.radians(90), 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera
if float(turn):                                          # 光の物体を、上向きの軸で回す（塗りの側は触らない）
    key = bpy.data.objects["key"]
    key.rotation_mode = "XYZ"
    key.matrix_world = __import__("mathutils").Matrix.Rotation(math.radians(float(turn)), 4, "Z") @ key.matrix_world
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
'''


def srgb(*linear):
    return [round(255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)) for v in linear]


@pytest.mark.blender
@pytest.mark.skipif(not os.getenv("MODEL3D_BLENDER"), reason="set MODEL3D_BLENDER to the Blender executable")
def test_blender_darkens_only_the_shadows_and_follows_the_light(tmp_path):
    from model3d import executor
    blender = os.environ["MODEL3D_BLENDER"]

    def script(name, text, *args):
        (tmp_path / name).write_text(text, encoding="utf-8")
        subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python",
                        str(tmp_path / name), "--", *map(str, args)], check=True, capture_output=True, timeout=180)

    picture = np.zeros((100, 100, 3), np.uint8)                                          # 左右に赤、上下に緑の目盛り
    picture[..., 0], picture[..., 1] = np.arange(100)[None] * 2, 200 - np.arange(100)[:, None] * 2
    Image.fromarray(picture).save(tmp_path / "ball.png")
    script("scene.py", SCENE, tmp_path / "scene.blend", tmp_path / "ball.png")
    parameters = {"blender": blender, "meshes": ["Wall", "Roof", "Flat", "Ball", "Arm"],
                  "painted": {"wall": {"shade": SHADE, "shadow_only": "key"}, "roof": {"shade": SHADE},
                              "flat": {"shade": SHADE, "shadow_only": "key"}},
                  "matcap": ["ball"], "skin": {"arm": {"light": "key"}},
                  "shadow_lights": {"key": {"from": [45, 0], "receivers": ["Wall", "Roof", "Flat", "Arm"], "blockers": ["Bar"], "angle_deg": 0}}}
    atomic_json(tmp_path / "cameras.json", {
        "schema_version": "model3d-cameras/0.1", "unit": "m", "resolution": [200, 200], "fps": 24, "sensor_height_mm": 36,
        "frames": [{"T": 1, "f": 1, "matrix": [[1, 0, 0, 0], [0, 0, -1, -5], [0, 1, 0, 0], [0, 0, 0, 1]], "focal_px": 500, "principal_px": [100, 100],
                    "lens_mm": 90}]})
    shows = [{"id": name, "operation": "render.show", "inputs": {"blend": "$steps.look.blend", "cameras": "$inputs.cameras"},
              "parameters": {"blender": blender, "resolution": [200, 200], "samples": 16, "world": SKY, **more},
              "outputs": {"frames": "frames.json", "report": "report.json"}} for name, more in (("show", {}), ("lit_by_sky", {"world_light": True}))]
    atomic_json(tmp_path / "recipe.json", {
        "schema_version": "model3d-recipe/0.1", "name": "painted", "inputs": {"scene": {"path": "scene.blend"}, "cameras": {"path": "cameras.json"}},
        "steps": [{"id": "look", "operation": "look.lit", "inputs": {"blend": "$inputs.scene"}, "parameters": parameters,
                   "outputs": {"blend": "look.blend", "report": "look.json"}}, *shows]})
    steps = executor.run_recipe(tmp_path / "recipe.json", tmp_path / "runs")["steps"]
    step = steps["look"]
    assert [s["status"] for s in steps.values()] == ["succeeded"] * 3, steps
    report = json.loads(Path(step["artifacts"]["report"]).read_text(encoding="utf-8"))
    assert {m["source"]: m["look"] for m in report["materials"]} == {"wall": "painted", "roof": "painted", "flat": "painted", "ball": "matcap",
                                                                   "arm": "skin"}
    assert report["shadow_lights"] == {"key": {"from": [45.0, 0.0], "receivers": 4, "blockers": 1}} and report["other_lights"] == []

    def shot(turn):
        script("shot.py", SHOT, step["artifacts"]["blend"], tmp_path / f"{turn}.png", turn)
        image = np.asarray(Image.open(tmp_path / f"{turn}.png").convert("RGB")).astype(int)
        return lambda x, z: image[int(round(100 - 100 * z)), int(round(100 + 100 * x))].tolist()

    def check_skin(at, azimuth):                                                         # 肌の球: 画素の真ん中の面の向きで、式のとおりの色
        for x, z in ((0, 0), (-9, 3), (-5, -8), (6, 7), (10, -2), (12, 6), (3, -12), (-12, 5)):
            across, high = (x + 0.5) / 15, (z - 0.5) / 15
            normal = (across, -(1 - across ** 2 - high ** 2) ** 0.5, high)
            want = srgb(*soft_skin((0.75, 0.55, 0.5), normal, painted_look.towards(azimuth, 0), (0, -1, 0)))
            assert at(-0.75 + x / 100, 0.8 + z / 100) == pytest.approx(want, abs=3), (x, z)

    wall, dark = srgb(0.8, 0.4, 0.2), srgb(0.8 * 0.4, 0.4 * 0.3, 0.2 * 0.5)
    roof, roof_dark = srgb(0.5, 0.6, 0.7), srgb(0.5 * 0.4, 0.6 * 0.3, 0.7 * 0.5)
    at = shot(0)                                                                         # 光は、向かって右 45 度から
    assert at(-0.7, -0.5) == pytest.approx(dark, abs=1)                                  # 棒の影は、壁までの 0.7 m だけ左へ
    assert at(-0.4, -0.5) == at(0.7, -0.5) == pytest.approx(wall, abs=1)
    assert at(-0.25, 0.3) == pytest.approx(roof_dark, abs=1) and at(0.25, 0.3) == pytest.approx(roof, abs=1)   # 面の向きの陰
    assert at(-0.25, 0.6) == at(0.25, 0.6) == pytest.approx(roof, abs=1)                 # shadow_only: 面の向きでは暗くならない
    check_skin(at, 45)
    ball = {(x, z): at(0.75 + 0.15 * x, 0.8 + 0.15 * z) for x, z in ((0, 0), (-0.8, 0), (0.8, 0), (0, -0.8), (0, 0.8))}
    for (x, z), colour in ball.items():                                                  # 面の向きのとおりの、絵の場所の色
        assert colour[:2] == pytest.approx([2 * (50 + 49.2 * x), 200 - 2 * (50 - 49.2 * z)], abs=4), (x, z)
    at = shot(-90)                                                                       # 光を左 45 度へ回すと、影も材質の向きも付いて行く
    assert at(0.7, -0.5) == pytest.approx(dark, abs=1) and at(-0.7, -0.5) == pytest.approx(wall, abs=1)
    assert at(-0.25, 0.3) == pytest.approx(roof, abs=1) and at(0.25, 0.3) == pytest.approx(roof_dark, abs=1)
    assert at(-0.25, 0.6) == at(0.25, 0.6) == pytest.approx(roof, abs=1)
    check_skin(at, -45)

    seen = {}                                                                            # render.show: 明るい空でも、影は消えない
    for name in ("show", "lit_by_sky"):
        shown = json.loads(Path(steps[name]["artifacts"]["report"]).read_text(encoding="utf-8"))
        assert shown["world_light"] is (name == "lit_by_sky")
        image = np.asarray(Image.open(Path(steps[name]["artifacts"]["report"]).parent / "frames/f0001.png").convert("RGB")).astype(int)
        seen[name] = [image[int(round(100 - z * 500 / 5.5)), int(round(100 + x * 500 / 5.5))].tolist() for x, z in ((-0.7, -0.5), (-0.4, -0.5), (0, 0.9))]
    assert seen["show"][0] == pytest.approx(dark, abs=2) and seen["show"][1] == pytest.approx(wall, abs=2)
    for spot in seen["lit_by_sky"][:2]:
        assert spot == pytest.approx(wall, abs=2)                                        # 空に物を照らさせると、影の所が見分けられない
    assert seen["show"][2] == seen["lit_by_sky"][2] == pytest.approx(srgb(*SKY), abs=2)  # 背景の色は同じ
