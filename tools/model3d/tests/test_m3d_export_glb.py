"""GLB への書き出し（model.export_glb）。Blender は代役。"""
import json
import struct
from types import SimpleNamespace as M

import numpy as np
import pytest
from m3d_helpers import stand_in_executable
from m3d_parameters import validator
from model3d.blender_adapter import glb_export
from model3d.io import ToolError
from model3d.ops import get
from model3d.ops.export_ops import summary_of


def glb_bytes(joint=0):
    """骨 1 本・三角形 1 枚・2 キーの動きの GLB。joint は、最後の頂点が指す骨の番号。"""
    blob, views, accessors = b"", [], []

    def put(values, component, shape):
        nonlocal blob
        data = values.tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(values), "type": shape})
        blob += data + b"\0" * (-len(data) % 4)
        return len(accessors) - 1
    position = put(np.eye(3, dtype="<f4"), 5126, "VEC3")
    joints = put(np.array([[0, 0, 0, 0], [0, 0, 0, 0], [joint, 0, 0, 0]], "u1"), 5121, "VEC4")
    weights = put(np.array([[1, 0, 0, 0]] * 3, "<f4"), 5126, "VEC4")
    times = put(np.array([[0], [1.5]], "<f4"), 5126, "SCALAR")
    turns = put(np.array([[0, 0, 0, 1]] * 2, "<f4"), 5126, "VEC4")
    document = {"asset": {"version": "2.0"}, "nodes": [{"name": "Hips"}, {"name": "Body", "mesh": 0, "skin": 0}], "skins": [{"joints": [0]}],
                "meshes": [{"name": "Body", "primitives": [{"attributes": {"POSITION": position, "JOINTS_0": joints, "WEIGHTS_0": weights}}]}],
                "animations": [{"name": "Scene", "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}], "samplers": [{"input": times, "output": turns}]}],
                "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors}
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob


STAND_IN = '''
import base64, json, os, sys
args = sys.argv[1:]
if "--version" in args:
    print("Blender 5.2.4 LTS")
    raise SystemExit
def value(flag):
    return args[args.index(flag) + 1]
settings = json.load(open(value("--settings"), encoding="utf-8"))
open(value("--out-glb"), "wb").write(base64.b64decode(GLB))
report = {"meshes": ["Body"], "over_four_bones": {}, "materials_not_carried": MATERIALS, "modifiers_not_applied": {}, "x_settings": settings,
          "round_trip": {"frames": [1, 9], "meshes": [ROW]}}
json.dump(report, open(value("--report"), "w", encoding="utf-8"))
'''


def run(tmp_path, parameters=None, joint=0, row=None, materials=()):
    import base64
    row = row or {"mesh": "Body", "max_mm": [0.0, 0.2]}
    text = STAND_IN.replace("GLB)", repr(base64.b64encode(glb_bytes(joint)).decode()) + ")").replace("ROW", repr(row)).replace("MATERIALS", repr(list(materials)))
    blender = stand_in_executable(tmp_path, "blender", text)
    (tmp_path / "in.blend").write_bytes(b"x")

    class Context:
        tools, step_dir, recipe_dir = {}, tmp_path, tmp_path
    return get("model.export_glb").function({"blend": tmp_path / "in.blend"}, {"blender": str(blender), **(parameters or {})},
                                            {"glb": tmp_path / "o.glb", "report": tmp_path / "r.json"}, Context())


def test_the_operation_reads_the_written_file_back(tmp_path):
    result = run(tmp_path, {"armatures": ["A"], "frames": [1, 9], "samples": 2, "morphs": False})
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["x_settings"] == {"samples": 2, "armatures": ["A"], "morphs": False, "frames": [1, 9]}
    assert report["contents"]["skins"] == [1] and report["contents"]["seconds"] == 1.5 and report["contents"]["meshes"] == ["Body"]
    observation = result.observations[0]
    assert not result.review and observation["round_trip_max_mm"] == 0.2 and observation["animations"] == 1


def test_differences_and_losses_ask_for_a_look(tmp_path):
    assert "0.2 mm" in run(tmp_path, {"tolerance_mm": 0.1}).unresolved[0]
    assert "無いメッシュ" in run(tmp_path, row={"mesh": "Body", "missing": True}).unresolved[0]
    assert "Principled" in run(tmp_path, materials=["Toon"]).unresolved[0]


def test_a_broken_file_fails(tmp_path):
    with pytest.raises(ToolError, match="壊れています"):
        run(tmp_path, joint=3)


def test_contents_of_the_written_file():
    from model3d.glb import read_glb
    contents, failures = summary_of(*read_glb(glb_bytes()))
    assert not failures and contents["animations"] == [{"name": "Scene", "channels": 1}] and contents["nodes"] == 2


def test_adapter_helpers():
    assert glb_export.sample_frames(1, 40, 3) == [1, 20, 40] and glb_export.sample_frames(5, 5, 3) == [5]
    assert len(glb_export.picked_points(10)) == 10 and len(glb_export.picked_points(100000)) <= glb_export.POINTS

    def obj(name, data, parent=None):
        return M(name=name, data=M(name=data), parent=parent)
    objects = [obj("Body", "BodyMesh"), obj("Face.001", "FaceMesh", M(name="Face")), obj("Icosphere", "Icosphere")]
    assert glb_export.twin_of("Body", "BodyMesh", objects) is objects[0] and glb_export.twin_of("Face", "FaceMesh", objects) is objects[1]
    assert glb_export.twin_of("Hat", "HatMesh", objects) is None

    def painted(kind):
        shader = M(type=kind)
        output = M(type="OUTPUT_MATERIAL", is_active_output=True, inputs={"Surface": M(links=[M(from_node=shader)])})
        return M(node_tree=M(nodes=[M(type="BSDF_PRINCIPLED"), shader, output]))      # つながっていない Principled は数えない
    assert not glb_export.principled(painted("EMISSION")) and glb_export.principled(painted("BSDF_PRINCIPLED"))
    assert glb_export.principled(M(node_tree=None))


@pytest.mark.parametrize("parameters, message", [
    ({"wobble": 1}, "知らないパラメーター"), ({"frames": [9, 1]}, "frames"), ({"armatures": []}, "armatures"), ({"morphs": "yes"}, "morphs"),
    ({"jpeg_quality": 0}, "jpeg_quality"), ({"jpeg_quality": 101}, "jpeg_quality"), ({"tolerance_mm": -1}, "tolerance_mm")])
def test_bad_settings_stop_before_blender(tmp_path, parameters, message):
    with pytest.raises(ToolError, match=message):
        run(tmp_path, parameters)
    assert not (tmp_path / "o.glb").exists()


def test_the_schema_accepts_an_example():
    validator("model.export_glb").validate({"armatures": ["A"], "frames": [1, 9], "animation": True, "jpeg_quality": 90, "tolerance_mm": 0.5})
