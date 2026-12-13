"""モデルの基本操作と外部コードの引数。素材や実行環境はこのテストでは使わない。"""
from itertools import product

import pytest
from jsonschema import Draft202012Validator

from model3d import ops
from model3d.io import atomic_json


def _schema(name):
    values = ops.get(name).capability["parameters"]
    assert values["status"] == "schema"
    Draft202012Validator.check_schema(values["schema"])
    return Draft202012Validator(values["schema"])


@pytest.mark.parametrize(("name", "good", "bad"), [
    ("mesh.import", {"name": "上着", "units": "cm"}, [{"units": "in"}, {"name": 3}]),
    ("mesh.import_parts", {"part": "背中"}, [{}, {"part": ""}, {"parts": ["背中"]}]),
    ("mesh.list_parts", {}, [{"part": "飾り"}]),
    ("mesh.smooth_normals", {"iterations": 3, "weld": 1e-5}, [{}, {"iterations": True}, {"iterations": 1, "weld": 0}]),
    ("mesh.smooth_part_normals", {"iterations": {"着物": 0, "帯": 2}}, [{"iterations": {"帯": -1}}, {"iterations": []}]),
    ("mesh.fill_holes", {"orient": False, "cap": "fan", "part": "穴", "max_sides": 0},
     [{"cap": "round"}, {"orient": 1}, {"max_sides": -1}]),
    ("mesh.transfer_parts", {"cell": .2, "max_distance": 0}, [{"cell": 0}, {"max_distance": -1}]),
    ("mesh.transform", {"to_units": "mm", "scale": [-1, 1, 1], "translate": [1, 2, 3], "rotate_z_deg": 90},
     [{"scale": 0}, {"scale": [1, 0, 1]}, {"translate": [1, 2]}, {"to_units": "km"}]),
    ("mesh.extract_region", {}, [{"select": {"mesh": "袖"}}]),
    ("external.run", {"config": {"tool": "offline", "version": "1", "argv": ["local", "{mesh}"]}, "review_note": "表示を確認"},
     [{}, {"config": ""}, {"config": {"tool": "offline", "version": "1", "argv": []}},
      {"config": "a.json", "review_note": " "}]),
    ("blender.run_script", {"script": "台本.py", "addons": ["bl_ext.user_default.vrm"], "args": ["{mesh}", 0]},
     [{}, {"script": ""}, {"script": "a.py", "addons": ["bad name"]},
      {"script": "a.py", "addons": ["one", "one"]}, {"script": "a.py", "background": 1}]),
])
def test_known_options_and_common_mistakes(name, good, bad):
    v = _schema(name)
    v.validate(good)
    for wrong in bad:
        assert not v.is_valid(wrong), (name, wrong)
    assert not v.is_valid({**good, "typo": True})


def test_all_mesh_operations_describe_their_parameters():
    assert all(_schema(row["operation"]) for row in ops.describe() if row["operation"].startswith("mesh."))


def test_transform_axes_must_be_perpendicular_even_if_signs_differ():
    validator = _schema("mesh.transform")
    axes = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
    for up, forward in product(axes, repeat=2):
        assert validator.is_valid({"to_axes": {"up": up, "forward": forward}}) == (up[1] != forward[1])
    validator.validate({"to_axes": None, "scale": -1.2})


def test_plan_reports_step_and_rule_without_exposing_adapter_settings(tmp_path):
    path = tmp_path / "recipe.json"
    atomic_json(path, {
        "name": "確認", "schema_version": "model3d-recipe/0.1", "inputs": {},
        "steps": [
            {"id": "move", "operation": "mesh.transform", "parameters": {"scale": [0, 1, 1]}, "outputs": {"mesh": "out.json"}},
            {"id": "invoke", "operation": "external.run", "parameters": {"config": {"argv": ["private-value"]}},
             "outputs": {"mesh": "other.json"}},
        ],
    })
    result = ops.plan_recipe(path)
    assert result["parameter_issues"] == ["move", "invoke"] and not result["parameters_unchecked"]
    assert result["network_review"] == result["external_process_review"] == ["invoke"]
    assert "private-value" not in str(result)
    assert result["steps"][1]["parameters"]["issues"] == [
        {"path": ["config"], "rule": "required", "missing": ["tool", "version"]}]


def test_process_accepts_a_version_number_and_uses_declared_config_without_loading_a_file():
    check = _schema("external.run")
    check.validate({"config": {"tool": "local", "version": 2, "argv": ["executable"]}})
    check.validate({"config": "missing.json"})
    assert not check.is_valid({"config": {"tool": "local", "version": 0, "argv": ["executable"]}})
