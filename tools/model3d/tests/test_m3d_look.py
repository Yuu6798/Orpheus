"""look.toon: 設定の重ね方（Blender なしで動く部分）と、台本の引数と工程の受け渡し（代役の Blender）を確かめる。
材質のノードと輪郭線の写しを作る所は本物の Blender が要るので、CI では確かめない（docs/model3d.md の手元の確認）。"""
import json
import os
import subprocess
from pathlib import Path

import pytest
from m3d_helpers import stand_in_executable
from model3d.blender_adapter import toon_look
from model3d.io import ToolError, atomic_json


def test_merged_fills_defaults_and_keeps_each_section_key():
    settings = toon_look.merged({"meshes": ["body"], "toon": {"rim_from": 0.76, "rim_to": 0.86}, "outline": {"enabled": False}})
    assert settings["meshes"] == ["body"] and settings["faces"] == []
    assert settings["toon"]["rim_from"] == 0.76 and settings["toon"]["threshold"] == 0.10 and settings["toon"]["tint"] == 0.22
    assert settings["toon"]["weak_rim"] == [{"attribute": "hand", "scale": 0.75}, {"attribute": "norim", "scale": 0.85}]
    assert settings["outline"]["enabled"] is False and settings["outline"]["dark"] == 0.12 and settings["outline"]["ratio"] == {}
    assert settings["face"] == {"lit": 0.20, "emit": 0.62}
    assert toon_look.DEFAULTS["toon"]["rim_from"] == 0.60                # 既定は書き換えない


def test_metres_per_local_combines_object_scale_and_scene_units():
    import numpy as np
    half = np.diag([0.5, 0.5, 0.5, 1.0])
    assert toon_look.metres_per_local(np.eye(4), 1.0) == 1.0
    assert toon_look.metres_per_local(half, 1.0) == 0.5                 # 0.5 倍の物体では、中の 1 は 0.5 m
    assert toon_look.metres_per_local(half, 0.01) == pytest.approx(0.005)   # 1 Blender 単位 = 1 cm のシーン


def test_bound_modifiers_names_the_ones_an_outline_copy_cannot_keep():
    from types import SimpleNamespace as M
    ob = M(modifiers=[M(name="Armature", type="ARMATURE"), M(name="Mirror", type="MIRROR"), M(name="Subdivision", type="SUBSURF"),
                      M(name="SurfaceDeform", type="SURFACE_DEFORM"), M(name="Cache", type="MESH_SEQUENCE_CACHE"),
                      M(name="Smooth", type="CORRECTIVE_SMOOTH", rest_source="ORCO"),
                      M(name="Smooth.001", type="CORRECTIVE_SMOOTH", rest_source="BIND")])
    assert toon_look.bound_modifiers(ob) == ["SurfaceDeform", "Cache", "Smooth.001"]
    assert toon_look.bound_modifiers(M(modifiers=[])) == []


def test_kept_vertices_allow_binding_but_not_a_second_simulation():
    from types import SimpleNamespace as M

    def cloth(*types, attributes=()):
        return M(modifiers=[M(name=t.title(), type=t) for t in types], data=M(attributes=attributes))
    assert toon_look.kept_problem(cloth("ARMATURE", "SURFACE_DEFORM", "MESH_CACHE"), 1.0, "hand") is None
    assert "Cloth" in toon_look.kept_problem(cloth("SURFACE_DEFORM", "CLOTH"), 1.0, "hand")
    assert "ratio" in toon_look.kept_problem(cloth("MESH_CACHE"), 0.5, "hand")
    assert "hand" in toon_look.kept_problem(cloth("MESH_CACHE", attributes=("hand",)), 1.0, "hand")
    assert toon_look.kept_problem(cloth("MESH_CACHE", attributes=("hand",)), 1.0, None) is None


def _attributes(**values):
    from types import SimpleNamespace as M

    def attribute(numbers, domain="POINT", data_type="FLOAT"):
        def foreach_get(key, out):
            out[:] = numbers
        return M(domain=domain, data_type=data_type, data=M(foreach_get=foreach_get))
    return {name: attribute(*(v if isinstance(v, tuple) else (v,))) for name, v in values.items()}


def test_the_width_of_the_line_follows_the_hand_and_the_width_attribute():
    from types import SimpleNamespace as M
    o = toon_look.merged({"outline": {"width_attribute": "width"}})["outline"]
    mesh = M(vertices=range(4), attributes=_attributes(hand=[0, 1, 0.5, 2], width=[1, 1, 0.5, -1]))
    assert toon_look.line_weights(mesh, o).tolist() == pytest.approx([1, 0.45, 0.725 * 0.5, 0])      # 手の割合 × 頂点の割合。どちらも 0〜1 に収める
    assert toon_look.line_weights(mesh, toon_look.DEFAULTS["outline"]).tolist() == pytest.approx([1, 0.45, 0.725, 0.45])
    assert toon_look.line_weights(mesh, {**o, "hand_attribute": None}).tolist() == [1, 1, 0.5, 0]
    assert toon_look.line_weights(M(vertices=range(4), attributes={}), o) is None                    # 属性が無ければ、どこも同じ太さ


def test_the_width_attribute_must_be_a_number_for_each_vertex():
    from types import SimpleNamespace as M
    plain, drawn = M(name="plain", data=M(attributes={})), M(name="drawn", data=M(attributes=_attributes(width=[1])))
    corner = M(name="corner", data=M(attributes=_attributes(width=([1], "CORNER"))))
    assert toon_look.width_attribute_problem([plain, drawn], "width") is None                        # 持たないメッシュが混ざっていてもよい
    assert "width" in toon_look.width_attribute_problem([plain], "width")
    assert "corner" in toon_look.width_attribute_problem([drawn, corner], "width")


def test_line_sources_take_the_base_color_and_alpha_of_the_principled_bsdf():
    from types import SimpleNamespace as M

    def socket(sources=(), value=None):                                # 入力の口の代役: つながった元の出口と、値
        return M(links=[M(from_socket=s) for s in sources], default_value=value)

    color_out, alpha_out = M(name="Color"), M(name="Alpha")
    normal = M(type="TEX_IMAGE", image="normal_map", outputs={"Color": M(name="normal")})   # Base Color につながらない絵は使わない
    textured = M(type="BSDF_PRINCIPLED", inputs={"Base Color": socket([color_out], (0.8, 0.1, 0.1, 1.0)),
                                                 "Alpha": socket([alpha_out], 1.0)})
    assert toon_look.line_sources(M(nodes=[normal, textured])) == (color_out, (0.8, 0.1, 0.1, 1.0), alpha_out, 1.0)
    plain = M(type="BSDF_PRINCIPLED", inputs={"Base Color": socket((), (0.2, 0.4, 0.6, 1.0)), "Alpha": socket((), 0.5)})
    assert toon_look.line_sources(M(nodes=[normal, plain])) == (None, (0.2, 0.4, 0.6, 1.0), None, 0.5)
    assert toon_look.line_sources(M(nodes=[normal])) == (normal.outputs["Color"], (0.5, 0.5, 0.5, 1.0), None, 1.0)  # 最初の絵
    assert toon_look.line_sources(M(nodes=[])) == (None, (0.5, 0.5, 0.5, 1.0), None, 1.0)


def test_rendered_follows_collection_hiding_and_view_layer_exclusion():
    from types import SimpleNamespace as M

    def layer(names, children=(), hide=False, exclude=False):
        return M(exclude=exclude, collection=M(hide_render=hide, objects=set(names)), children=list(children))

    root = layer([], [layer(["body", "both"]), layer(["alt", "both"], hide=True), layer(["excl"], exclude=True),
                      layer([], [layer(["nested"])], hide=True)])     # 隠したコレクションの子のコレクションも隠れる
    view = M(use=True, layer_collection=root)
    unused = M(use=False, layer_collection=layer(["alt"]))             # 使わないビューレイヤーは見ない
    picked = [n for n in ("body", "both", "alt", "excl", "nested", "loose")
              if toon_look.rendered(M(name=n, hide_render=False), [view, unused])]
    assert picked == ["body", "both"]                                   # 隠した所と見える所の両方にあれば出る
    assert not toon_look.rendered(M(name="body", hide_render=True), [view])


def test_parse_args():
    args = toon_look.parse_args(["--blend", "i.blend", "--out-blend", "o.blend", "--report", "r.json", "--settings", "s.json"])
    assert args.settings == "s.json"


# 代役の Blender: --version に答え、ふだんは -- の後ろの引数を読んで、決まった出力を書き、受け取った引数と設定を報告に残す
STAND_IN = r'''
import json, sys
if "--version" in sys.argv:
    print("Blender 4.5.15")
    sys.exit(0)
script = sys.argv[sys.argv.index("--python") + 1]
args = sys.argv[sys.argv.index("--") + 1:]
def value(flag):
    return args[args.index(flag) + 1]
open(value("--out-blend"), "wb").write(b"looked")
settings = json.load(open(value("--settings"), encoding="utf-8"))
json.dump({"schema_version": "model3d-toon-look/0.1", "meshes": ["body", "arm"], "faces": ["face"],
           "toon_materials": ["skin", "cloth"], "face_materials": ["face"],
           "outline_hulls": [{"mesh": "body", "hull": "hull_body", "triangles": 1200, "ratio": 0.5},
                             {"mesh": "arm", "hull": "hull_arm", "triangles": 300, "ratio": 1.0}],
           "argv": args, "script": script, "settings": settings}, open(value("--report"), "w"))
'''


def test_the_operation_writes_the_settings_and_passes_them_to_blender(tmp_path):
    from model3d import executor
    (tmp_path / "dance.blend").write_bytes(b"sprung")
    params = {"blender": str(stand_in_executable(tmp_path, "blender", STAND_IN)), "meshes": ["body", "arm"], "faces": ["face"],
              "toon": {"rim_from": 0.76, "rim_to": 0.86, "light": [0.8, -5, 4]}, "outline": {"meshes": ["body"], "ratio": {"body": 0.5}}}
    atomic_json(tmp_path / "recipe.json", {"schema_version": "model3d-recipe/0.1", "name": "look",
                                           "inputs": {"dance": {"path": "dance.blend"}},
                                           "steps": [{"id": "look", "operation": "look.toon", "inputs": {"blend": "$inputs.dance"},
                                                      "parameters": params,
                                                      "outputs": {"blend": "looked.blend", "report": "look.json"}}]})
    result = executor.run_recipe(tmp_path / "recipe.json", tmp_path / "runs")
    assert result["status"] == "succeeded"
    step = result["steps"]["look"]
    report = json.loads(Path(step["artifacts"]["report"]).read_text(encoding="utf-8"))
    assert Path(report["script"]).name == "toon_look.py"
    assert report["settings"] == {"meshes": ["body", "arm"], "faces": ["face"],
                                  "toon": {"rim_from": 0.76, "rim_to": 0.86, "light": [0.8, -5.0, 4.0]}, "face": {},
                                  "outline": {"meshes": ["body"], "ratio": {"body": 0.5}}}
    assert Path(step["artifacts"]["blend"]).read_bytes() == b"looked"
    observation = step["observations"][0]
    assert observation["kind"] == "toon_look" and observation["toon_materials"] == 2 and observation["face_materials"] == 1
    assert observation["outline_hulls"] == 2 and observation["outline_triangles"] == 1500
    assert executor.run_recipe(tmp_path / "recipe.json", tmp_path / "runs")["steps"]["look"]["reused_from"] is None


class Context:
    tools = {}

    def __init__(self, step_dir):
        self.step_dir = step_dir


def call(tmp_path, parameters, outputs=None):
    from model3d.ops import get
    (tmp_path / "dance.blend").write_bytes(b"sprung")
    declared = {k: tmp_path / v for k, v in (outputs or {"blend": "o.blend", "report": "r.json"}).items()}
    return get("look.toon").function({"blend": tmp_path / "dance.blend"}, parameters, declared, Context(tmp_path))


@pytest.mark.parametrize("parameters, message", [
    ({"wobble": 1}, "知らないパラメーター"),
    ({"meshes": "body"}, "meshes"),
    ({"meshes": ["body", "body"]}, "meshes"),
    ({"faces": None}, "faces"),
    ({"meshes": ["body"], "faces": ["body"]}, "両方"),
    ({"toon": {"ramp": 3}}, "知らない鍵"),
    ({"toon": {"light": [0, 0, 0]}}, "toon.light"),
    ({"toon": {"light": [1, 2]}}, "toon.light"),
    ({"toon": {"shade": [0.5, 0.5, 1.5]}}, "toon.shade"),
    ({"toon": {"tint": 1.5}}, "toon.tint"),
    ({"toon": {"rim_from": 0.8, "rim_to": 0.7}}, "rim_from"),
    ({"toon": {"rim_colors": [[1, 0, 0]]}}, "rim_colors"),
    ({"toon": {"weak_rim": [{"attribute": "hand"}]}}, "weak_rim"),
    ({"toon": {"weak_rim": [{"attribute": "hand", "scale": 2}]}}, "weak_rim"),
    ({"toon": {"face_attribute": ""}}, "face_attribute"),
    ({"toon": {"soft": -0.1}}, "soft"),
    ({"face": {"glow": 1}}, "知らない鍵"),
    ({"face": {"emit": -1}}, "emit"),
    ({"outline": {"enabled": "yes"}}, "outline.enabled"),
    ({"outline": {"keep_vertices": "skirt"}}, "outline.keep_vertices"),
    ({"outline": {"keep_vertices": None}}, "outline.keep_vertices"),
    ({"outline": {"ratio": {"body": 0}}}, "outline.ratio"),
    ({"outline": {"ratio": {"body": 1.5}}}, "outline.ratio"),
    ({"outline": {"width_mm": 0}}, "width_mm"),
    ({"outline": {"hand_line": 1.5}}, "hand_line"),
    ({"outline": {"widths": {"body": 0}}}, "body"),
    ({"outline": {"widths": 2}}, "outline.widths"),
    ({"outline": {"colors": {"body": [0.1, 0.2]}}}, "outline.colors.body"),
    ({"outline": {"colors": ["body"]}}, "outline.colors"),
    ({"outline": {"width_attribute": ""}}, "outline.width_attribute"),
    ({"outline": "on"}, "outline"),
])
def test_the_operation_rejects_bad_settings(tmp_path, parameters, message):
    with pytest.raises(ToolError, match=message):
        call(tmp_path, {"blender": str(stand_in_executable(tmp_path, "blender", STAND_IN)), **parameters})


def test_the_operation_needs_blender_and_both_outputs(tmp_path):
    with pytest.raises(ToolError, match="Blender"):
        call(tmp_path, {})
    with pytest.raises(ToolError, match="report"):
        call(tmp_path, {"blender": str(stand_in_executable(tmp_path, "blender", STAND_IN))}, {"blend": "o.blend"})


def test_collider_proxies_are_left_out_of_the_default_meshes():
    from model3d.blender_adapter import prepare_push

    class Thing(dict):                                   # Blender の物体の custom property（get）のまね
        pass

    proxy, body = Thing({prepare_push.COLLIDER_MARK: True}), Thing()
    assert toon_look.COLLIDER_MARK == prepare_push.COLLIDER_MARK      # 写しを作る側と選ぶ側で同じ印
    assert toon_look.is_collider(proxy) and not toon_look.is_collider(body)


SHADING = {"bands": [{"at": 0.55, "soft": 0.05, "weight": 0.2}, {"at": 0.10, "soft": 0.04, "weight": 0.6},
                     {"at": -0.40, "soft": 0.05, "weight": 0.2}],
           "face_shadow": 0.35, "skin_meshes": ["body"], "skin_shade": [0.86, 0.6, 0.56],
           "skin_highlight": {"at": 0.75, "soft": 0.08, "amount": 0.12, "color": [1, 0.94, 0.88]},
           "rim_scale": 1.3, "real_light": 0.25, "real_light_gain": 0.8, "real_light_max": 1.4}


def test_the_shading_settings_are_checked_and_passed_on():
    from model3d.ops.look_ops import _look_settings
    s = _look_settings({"meshes": ["body", "arm"], "toon": SHADING})["toon"]
    assert s["bands"] == SHADING["bands"] and s["face_shadow"] == 0.35 and s["skin_meshes"] == ["body"]
    assert s["skin_highlight"] == {"at": 0.75, "soft": 0.08, "amount": 0.12, "color": [1.0, 0.94, 0.88]}
    assert s["rim_scale"] == 1.3 and s["real_light"] == 0.25 and s["real_light_gain"] == 0.8 and s["real_light_max"] == 1.4
    assert _look_settings({"toon": {"bands": None, "skin_highlight": None}})["toon"] == {}     # null は省いたのと同じ
    merged = toon_look.merged({"toon": {}})["toon"]                                         # 省けば今の 2 段の塗りのまま
    assert merged["bands"] is None and merged["face_shadow"] == 0 and merged["skin_meshes"] is None
    assert merged["skin_highlight"] is None and merged["rim_scale"] == 1 and merged["real_light"] == 0


@pytest.mark.parametrize("toon, message", [
    ({"bands": []}, "toon.bands"),
    ({"bands": [{"at": 0.1, "soft": 0.05}]}, "toon.bands"),
    ({"bands": [{"at": 0.1, "soft": 0.05, "weight": 1.0}] * 5}, "toon.bands"),
    ({"bands": [{"at": 1.5, "soft": 0.05, "weight": 1.0}]}, "at"),
    ({"bands": [{"at": 0.1, "soft": 0, "weight": 1.0}]}, "soft"),
    ({"bands": [{"at": 0.1, "soft": 0.05, "weight": 0.5}]}, "weight の和"),
    ({"bands": [{"at": 0.1, "soft": 0.05, "weight": 0.5}, {"at": 0.1, "soft": 0.05, "weight": 0.5}]}, "重なって"),
    ({"face_shadow": 1.5}, "face_shadow"),
    ({"skin_meshes": []}, "skin_meshes"),
    ({"skin_meshes": ["leg"]}, "skin_meshes"),
    ({"skin_highlight": {"at": 0.7, "soft": 0.1, "amount": 0.2}}, "skin_highlight"),
    ({"skin_highlight": {"at": 0.7, "soft": 0.1, "amount": 2, "color": [1, 1, 1]}}, "amount"),
    ({"skin_highlight": {"at": 0.7, "soft": 0.1, "amount": 0.2, "color": [1, 1, 2]}}, "color"),
    ({"rim_scale": -1}, "rim_scale"),
    ({"real_light": 1.2}, "real_light"),
    ({"real_light_gain": 0}, "real_light_gain"),
    ({"real_light_max": -1}, "real_light_max"),
])
def test_bad_shading_settings_are_refused(toon, message):
    from model3d.ops.look_ops import _look_settings
    with pytest.raises(ToolError, match=message):
        _look_settings({"meshes": ["body", "arm"], "toon": toon})


def test_the_face_shadow_scales_the_shadow_and_keeps_the_bands():
    bands = [1.0, 0.75, 0.2, 0.0]                                    # 4 段の当たり方
    on_face = [toon_look.face_lit(b, 1.0, 0.35) for b in bands]
    assert on_face == pytest.approx([1.0, 0.9125, 0.72, 0.65])        # 影の深さ (1 - L) が 0.35 倍。段の違いは残る
    assert [toon_look.face_lit(b, 0.0, 0.35) for b in bands] == bands  # 印の無い所はふつうのまま
    assert toon_look.face_lit(0.2, 0.5, 0.35) == pytest.approx(0.2 + 0.5 * 0.65 * 0.8)   # 印の境は混ぜる


LINE_SCENE = r"""
import sys
import bpy
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for name, x in (("Drawn", -1), ("Plain", 1)):            # 骨は無い
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, segments=32, ring_count=16, location=(x, 0, 0))
    ob = bpy.context.object
    ob.name = name
    material = bpy.data.materials.new(name)
    next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1)
    ob.data.materials.append(material)
ob = bpy.data.objects["Drawn"]
half = ob.data.attributes.new("width", "FLOAT", "POINT")
half.data.foreach_set("value", [min(max(v.co.z / 0.1, 0), 1) for v in ob.data.vertices])       # 上へ行くほど太い。下の半分は太さ 0
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
LINE_READ = r"""
import json, sys
import bpy
source, out = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=source)
graph, result = bpy.context.evaluated_depsgraph_get(), {}
for name in ("Drawn", "Plain"):
    hull = bpy.data.objects["hull_" + name].evaluated_get(graph)
    mesh = hull.to_mesh()
    emission = next(n for n in hull.material_slots[0].material.node_tree.nodes if n.type == "EMISSION")
    result[name] = {"points": [(v.co.length * 1000 - 100, v.co.z / v.co.length) for v in mesh.vertices],
                    "inward": sum(p.normal.dot(p.center) < 0 for p in mesh.polygons) / len(mesh.polygons),
                    "linked": bool(emission.inputs["Color"].links), "color": list(emission.inputs["Color"].default_value)[:3]}
json.dump(result, open(out, "w"))
"""


@pytest.mark.blender
@pytest.mark.skipif(not os.getenv("MODEL3D_BLENDER"), reason="set MODEL3D_BLENDER to the Blender executable")
def test_blender_draws_lines_of_the_given_width_and_color_without_an_armature(tmp_path):
    from model3d import executor
    blender = os.environ["MODEL3D_BLENDER"]

    def script(name, text, *args):
        (tmp_path / name).write_text(text, encoding="utf-8")
        subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python",
                        str(tmp_path / name), "--", *map(str, args)], check=True, capture_output=True, timeout=120)

    script("scene.py", LINE_SCENE, tmp_path / "scene.blend")

    def run(name, **parameters):
        atomic_json(tmp_path / f"{name}.json", {"schema_version": "model3d-recipe/0.1", "name": name, "inputs": {"scene": {"path": "scene.blend"}},
                    "steps": [{"id": "look", "operation": "look.toon", "inputs": {"blend": "$inputs.scene"},
                               "parameters": {"blender": blender, **parameters}, "outputs": {"blend": "look.blend", "report": "look.json"}}]})
        return executor.run_recipe(tmp_path / f"{name}.json", tmp_path / "runs")["steps"]["look"]

    outline = {"meshes": ["Drawn", "Plain"], "width_mm": 1, "widths": {"Drawn": 4}, "colors": {"Drawn": [0.2, 0.1, 0.3]}, "width_attribute": "width"}
    step = run("lines", meshes=[], outline=outline)
    assert step["status"] == "succeeded", step
    script("read.py", LINE_READ, step["artifacts"]["blend"], tmp_path / "read.json")
    drawn, plain = (json.loads((tmp_path / "read.json").read_text(encoding="utf-8"))[name] for name in ("Drawn", "Plain"))
    for grown, up in drawn["points"]:                                    # 4 mm × 頂点の割合だけ外へ
        assert grown == pytest.approx(4 * max(up, 0), abs=0.05)
    assert all(grown == pytest.approx(1, abs=0.01) for grown, _ in plain["points"])
    assert drawn["inward"] == plain["inward"] == 1                       # 面は内を向く（裏返した殻）
    assert drawn["linked"] is False and drawn["color"] == pytest.approx([0.2, 0.1, 0.3])
    assert plain["linked"] is True                                       # 書いていないメッシュは、元の色を暗くした色
    assert run("no_bones", outline=outline)["status"] == "failed"        # 骨の無い .blend で meshes を省くと、選べないので止める
    assert run("no_attribute", meshes=[], outline={**outline, "width_attribute": "wide"})["status"] == "failed"
