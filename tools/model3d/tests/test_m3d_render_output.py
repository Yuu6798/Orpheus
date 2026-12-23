"""描画エンジンの選択と書き出し（16 bit の PNG・多層の EXR）: 版の違い・設定の確かめ・EXR の頭の読み取り。
本物の Blender 4.5.15 と 5.2.4 での描画は docs/model3d/stage.md（CI に Blender は無い）。"""
import json
import struct
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from m3d_helpers import stand_in_executable
from m3d_parameters import validator
from model3d.blender_adapter import render_output, stage_render
from model3d.io import ToolError
from model3d.ops import get, output_settings


def exr_head(path, channels, size=(4, 3), part=None):
    """OpenEXR の頭だけのファイル（画素は無い）。"""
    def attribute(name, kind, data):
        return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data
    listing = b"".join(c.encode() + b"\0" + struct.pack("<iB3xii", 1, 0, 1, 1) for c in channels) + b"\0"
    parts = [(None, listing)] if part is None else [(name, listing) for name in part]
    body = b""
    for name, data in parts:
        body += attribute("channels", "chlist", data) + attribute("dataWindow", "box2i", struct.pack("<4i", 0, 0, size[0] - 1, size[1] - 1))
        body += (attribute("name", "string", name.encode()) if name else b"") + b"\0"
    Path(path).write_bytes(struct.pack("<II", 20000630, 2 | (0x1000 if part else 0)) + body + (b"\0" if part else b""))
    return path


def test_the_exr_header_lists_layers_in_single_and_multi_part_files(tmp_path):
    one = render_output.exr_channels(exr_head(tmp_path / "a.exr", ["R", "V.Combined.R", "V.Combined.G", "V.Depth.Z"]))
    assert one == {"layers": ["V.Combined", "V.Depth"], "channels": 4, "size": [4, 3]}
    many = render_output.exr_channels(exr_head(tmp_path / "b.exr", ["R", "G"], part=["V.Combined", "V.mask"]))
    assert many["layers"] == ["V.Combined", "V.mask"] and many["channels"] == 4
    (tmp_path / "c.exr").write_bytes(b"\0" * 16)
    with pytest.raises(ValueError, match="OpenEXR"):
        render_output.exr_channels(tmp_path / "c.exr")


def test_the_engine_name_follows_the_version():
    assert render_output.eevee_name((4, 5, 15)) == "BLENDER_EEVEE_NEXT" and render_output.eevee_name((5, 2, 4)) == "BLENDER_EEVEE"
    assert stage_render.merged({})["output"] == {"png_depth": 8, "exr": None} and stage_render.merged({})["engine"] == "eevee"


def _material(name, *nodes):
    return NS(name=name, node_tree=NS(nodes=list(nodes)))


def test_cycles_stops_on_shader_to_rgb_even_inside_a_group():
    inner = NS(nodes=[NS(bl_idname=render_output.SHADER_TO_RGB, type="SHADERTORGB")])
    toon = _material("toon", NS(bl_idname="ShaderNodeGroup", type="GROUP", node_tree=inner))
    plain = _material("plain", NS(bl_idname="ShaderNodeBsdfDiffuse", type="BSDF_DIFFUSE"))
    objects = [NS(name_full="a", hide_render=False, material_slots=[NS(material=toon), NS(material=plain)]),
               NS(name_full="b", hide_render=True, material_slots=[])]
    bpy, scene, _ = _drawn(objects)
    with pytest.raises(SystemExit, match="toon"):
        render_output.use_engine(bpy, scene, "cycles")
    assert scene.render.engine == "BLENDER_EEVEE"
    report = render_output.use_engine(bpy, scene, "cycles", {"samples": 8, "shader_to_rgb": "warn"})
    assert scene.render.engine == "CYCLES" and report["samples"] == 8 and report["shader_to_rgb"] == ["toon"]
    assert scene.cycles.device == "CPU" and scene.cycles.use_animated_seed is False
    objects[0].hide_render = True                                     # 描かない物の材質は見ない
    assert render_output.use_engine(bpy, scene, "cycles")["shader_to_rgb"] == []


def _drawn(objects, placed=()):
    """objects を 1 つのコレクションに入れたシーン。placed は、複製して置く物の (置き手, 元)。"""
    group = NS(exclude=False, collection=NS(hide_render=False, objects=objects), children=[])
    root = NS(exclude=False, collection=NS(hide_render=False, objects=[]), children=[group])
    scene = NS(render=NS(engine="BLENDER_EEVEE"), cycles=NS(), view_layers=[NS(use=True, layer_collection=root)])
    graph = NS(object_instances=[NS(is_instance=True, parent=NS(original=a), object=NS(original=b)) for a, b in placed])
    return NS(app=NS(version=(5, 2, 4)), context=NS(evaluated_depsgraph_get=lambda: graph)), scene, group


def test_only_materials_that_this_scene_draws_are_checked():
    """描かないコレクション・ビューレイヤーの物は見ない。複製して置く物の元は、シーンに無くても見る。"""
    toon = _material("toon", NS(bl_idname=render_output.SHADER_TO_RGB, type="SHADERTORGB"))
    body = NS(name_full="body", hide_render=False, material_slots=[NS(material=toon)])
    stand = NS(name_full="stand", hide_render=False, material_slots=[])
    names = lambda bpy, scene: render_output.use_engine(bpy, scene, "cycles", {"shader_to_rgb": "warn"})["shader_to_rgb"]     # noqa: E731
    bpy, scene, group = _drawn([body])
    assert names(bpy, scene) == ["toon"]
    for owner, key in ((group, "exclude"), (group.collection, "hide_render")):
        setattr(owner, key, True)
        assert names(bpy, scene) == []
        setattr(owner, key, False)
    scene.view_layers[0].use = False
    assert names(bpy, scene) == []
    assert names(*_drawn([stand], [(stand, body)])[:2]) == ["toon"]
    assert names(*_drawn([], [(stand, body)])[:2]) == []                      # 置き手を描かない


def test_an_aov_without_a_writing_node_stops():
    layer = NS(use=True, name="V", aovs=[], eevee=NS())
    scene = NS(render=NS(engine="BLENDER_EEVEE"), view_layers=[layer])
    bpy = NS(data=NS(materials=[_material("m", NS(bl_idname="ShaderNodeOutputAOV", aov_name="mask"))]))
    with pytest.raises(SystemExit, match="other"):
        render_output.prepare_exr(bpy, scene, {**render_output.EXR_DEFAULTS, "aovs": [{"name": "other"}]})
    with pytest.raises(SystemExit, match="uv"):
        render_output.prepare_exr(bpy, scene, {**render_output.EXR_DEFAULTS, "passes": ["uv"]})
    report = render_output.prepare_exr(bpy, scene, {**render_output.EXR_DEFAULTS, "passes": ["z", "transparent"], "cryptomatte": ["object"]})
    assert layer.use_pass_z and layer.eevee.use_pass_transparent and layer.use_pass_cryptomatte_object and layer.pass_cryptomatte_depth == 6
    assert report["layers"] == ["V"]


@pytest.mark.parametrize("name", ["render.stage", "render.show"])
def test_the_schema_and_the_reader_agree(name):
    good = [{"engine": "cycles", "cycles": {"samples": 4, "denoise": True, "seed": 0, "shader_to_rgb": "warn"}},
            {"output": {"png_depth": 16}},
            {"output": {"exr": {"depth": 32, "codec": "PIZ", "passes": ["z", "normal"], "aovs": [{"name": "a", "type": "value"}],
                                "cryptomatte": ["object", "asset"], "cryptomatte_levels": 4}}}]
    bad = [{"engine": "workbench"}, {"output": {"png_depth": 12}}, {"output": {"exr": {"passes": ["depth"]}}},
           {"output": {"exr": {"cryptomatte_levels": 3}}}, {"output": {"exr": {"aovs": [{"name": ""}]}}}, {"output": {"tiff": True}},
           {"engine": "cycles", "cycles": {"samples": 0}}]
    check = validator(name)
    for p in good:
        check.validate(p)
        assert output_settings.read(p)
    for p in bad:
        assert not check.is_valid(p), p
        with pytest.raises(ToolError):
            output_settings.read(p)
    with pytest.raises(ToolError, match="engine"):                    # 値どうしの食い違いは、読むときに調べる
        output_settings.read({"cycles": {"samples": 4}})
    assert output_settings.read({}) == {}                             # 省けば何も足さない（設定の控えも前と同じ）


STAND_IN = r'''
import json, os, struct, sys
if "--version" in sys.argv:
    print("Blender 5.2.4")
    sys.exit(0)
args = sys.argv[sys.argv.index("--") + 1:]
value = lambda flag: args[args.index(flag) + 1]
settings = json.load(open(value("--settings"), encoding="utf-8"))
names = ["V.Combined.R"] + (["V.Depth.Z"] if DEPTH else [])
listing = b"".join(c.encode() + b"\0" + struct.pack("<iB3xii", 1, 0, 1, 1) for c in names) + b"\0"
head = struct.pack("<II", 20000630, 2) + b"channels\0chlist\0" + struct.pack("<i", len(listing)) + listing + b"\0"
for T in (1, 2):
    open(os.path.join(value("--frames-dir"), "f%04d.png" % T), "wb").write(b"png")
    if T == 1:
        open(os.path.join(value("--frames-dir"), "f%04d.exr" % T), "wb").write(head)
json.dump({"planned": [{"T": 1, "f": 1}, {"T": 2, "f": 2}], "rendered": [1, 2], "skipped_existing": [], "fps": 24,
           "resolution": [64, 64]}, open(value("--report"), "w"))
'''


def _stage(tmp_path, depth):
    (tmp_path / "a.blend").write_bytes(b"blend")
    blender = str(stand_in_executable(tmp_path, "blender", STAND_IN.replace("DEPTH", str(depth))))
    outputs = {"frames": tmp_path / "frames.json", "report": tmp_path / "report.json"}
    result = get("render.stage").function({"blend": tmp_path / "a.blend"}, {"blender": blender, "output": {"exr": {"passes": ["z"]}}},
                                          outputs, NS(tools={}, step_dir=tmp_path, recipe_dir=tmp_path))
    return result, json.loads(outputs["report"].read_text(encoding="utf-8"))


def test_the_operation_lists_the_exr_files_and_their_layers(tmp_path):
    result, report = _stage(tmp_path, True)
    assert report["exr"]["layers"] == ["V.Combined", "V.Depth"] and report["exr"]["missing"] == [2]
    assert [row["file"] for row in report["exr"]["frames"]] == ["f0001.exr"] and len(report["exr"]["frames"][0]["sha256"]) == 64
    assert result.observations[0]["exr"]["frames"] == 1


def test_a_requested_pass_that_is_not_in_the_exr_stops(tmp_path):
    with pytest.raises(ToolError, match="z"):
        _stage(tmp_path, False)
