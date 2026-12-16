"""Public model3d plan contract. The recipe is data and no referenced file is needed."""
import json
import subprocess

import pytest
from model3d import cli, executor, ops, recipe
from model3d.io import atomic_json


def _step(name, operation, **extra):
    return {"id": name, "operation": operation, "outputs": {"mesh": "mesh.json"}, **extra}


def _write(path, steps):
    atomic_json(path, {"name": "テスト", "schema_version": "model3d-recipe/0.1",
                       "inputs": {"base": {"path": "missing.glb"}}, "preset": "missing.json", "steps": steps})
    return path


def test_plan_shows_enum_choices_without_echoing_the_supplied_value(tmp_path):
    settings = {"frames": [1], "format": "private-value"}
    path = _write(tmp_path / "image.json", [_step("img", "render.part_colors", parameters=settings)])
    report = ops.plan_recipe(path)
    assert "private-value" not in json.dumps(report)
    params = report["steps"][0]["parameters"]
    assert params["issues"] == [{"path": ["format"], "rule": "enum"}]
    assert params["hints"] == ['"png"、"jpeg" から選んでください。']


def test_plan_points_to_the_field_inside_optional_settings(tmp_path, capsys):
    group = {"name": "private-group-name", "offset_mm": -123.45}
    push = {"meshes": ["jacket"], "colliders": ["body"], "groups": [group]}
    path = _write(tmp_path / "push.json", [_step("coat", "render.stage", parameters={"push": [push]})])
    assert cli.main(["plan", str(path)]) == 1
    out, err = capsys.readouterr()
    assert not err and "private-group-name" not in out and "-123.45" not in out
    report = json.loads(out)
    assert not report["executed"] and report["parameter_issues"] == ["coat"]
    params = report["steps"][0]["parameters"]
    assert params["issues"] == [
        {"path": ["push", 0, "groups", 0, "offset_mm"], "rule": "exclusiveMinimum"}
    ]
    assert len(params["hints"]) == 1 and "0 より大きい" in params["hints"][0]


@pytest.mark.parametrize("key, bad, good, location", [
    ("samples", 4.0, 4, ["samples"]),
    ("only", [3.0], [3], ["only", 0]),
])
def test_plan_checks_integer_inputs_like_the_stage_reader(tmp_path, key, bad, good, location):
    from model3d.io import ToolError
    from model3d.ops.render_ops import _render_settings

    with pytest.raises(ToolError):
        _render_settings({key: bad})
    _render_settings({key: good})
    path = _write(tmp_path / "stage.json", [
        _step("bad", "render.stage", parameters={key: bad}),
        _step("ok", "render.stage", parameters={key: good, "fps": 30.0}),
        _step("empty", "render.stage", parameters={"only": None}),
    ])
    report = ops.plan_recipe(path)
    assert report["parameter_issues"] == ["bad"]
    failed, passed, empty = [item["parameters"] for item in report["steps"]]
    assert failed["issues"] == [{"path": location, "rule": "type"}]
    assert "整数" in failed["hints"][0]
    assert "hints" not in passed and "hints" not in empty


def test_plan_reads_neither_inputs_nor_config_and_never_executes_the_recipe(tmp_path, capsys, monkeypatch):
    path = _write(tmp_path / "作業.json", [
        _step("fix", "mesh.weld", inputs={"mesh": "$steps.make.mesh"}, parameters={"distance": 0.01}),
        _step("finish", "external.run", depends_on=["fix"], parameters={"config": "missing.json"}),
        _step("make", "external.run", inputs={"target": "$inputs.base"},
              parameters={"config": {"tool": "local", "version": "1", "argv": ["do-not-start", "private-value"]}}),
    ])

    def unexpected(*args, **kwargs):
        pytest.fail("static planning requested a runtime operation")

    monkeypatch.setattr(recipe, "load", unexpected)
    monkeypatch.setattr(executor, "run_recipe", unexpected)
    monkeypatch.setattr(executor, "execute", unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    assert cli.main(["plan", str(path)]) == 0
    out, err = capsys.readouterr()
    assert not err and "private-value" not in out and "missing." not in out
    result = json.loads(out)
    assert result["executed"] is False and list(tmp_path.iterdir()) == [path]
    assert result["external_process_review"] == result["network_review"] == ["make", "finish"]
    assert result["parameters_unchecked"] == []
    assert result["parameter_issues"] == []
    assert [(s["id"], s["depends_on"]) for s in result["steps"]] == [
        ("make", []), ("fix", ["make"]), ("finish", ["fix"])]


def test_invalid_recipe_does_not_dump_settings_from_a_whole_step(tmp_path, capsys):
    path = _write(tmp_path / "bad.json", [_step("one", "external.run", parameters=["never-print"])])
    assert cli.main(["plan", str(path)]) == 1
    out, err = capsys.readouterr()
    assert not out and "parameters" in err and "never-print" not in err


@pytest.mark.parametrize(("key", "location"), [("inputs", "(root)"), ("outputs", "steps/0")])
def test_missing_required_keys_are_named_without_dumping_values(tmp_path, capsys, key, location):
    path = _write(tmp_path / "bad.json", [_step("one", "external.run", parameters={"config": "never-print"})])
    data = json.loads(path.read_text(encoding="utf-8"))
    item = data if key == "inputs" else data["steps"][0]
    del item[key]
    atomic_json(path, data)
    assert cli.main(["plan", str(path)]) == 1
    out, err = capsys.readouterr()
    assert not out and key in err and location in err and "never-print" not in err


def test_plan_lists_hooks_and_explicit_addons_without_reading_them(tmp_path):
    path = _write(tmp_path / "hook.json", [
        _step("show", "render.show", inputs={"hooks": "$inputs.base"}),
        _step("rig", "model.eye_rig", parameters={"addons": ["my_plugin"]}),
    ])
    plan = ops.plan_recipe(path)
    assert plan["network_review"] == ["show", "rig"]
    assert "hooks" in plan["steps"][0]["network_note"]
    assert "addons" in plan["steps"][1]["network_note"]


def test_plan_flags_schema_issues_without_including_values(tmp_path, capsys):
    path = _write(tmp_path / "recipe.json", [
        _step("edit", "mesh.weld", parameters={"distance": -1, "token": "never-echo"}),
        _step("other", "mesh.weld", parameters={"center": "never-echo"}),
    ])
    assert cli.main(["plan", str(path)]) == 1
    out, err = capsys.readouterr()
    assert not err and "never-echo" not in out
    result = json.loads(out)
    assert result["parameter_issues"] == ["edit", "other"]
    first, second = [s["parameters"] for s in result["steps"]]
    assert {"path": ["distance"], "rule": "exclusiveMinimum"} in first["issues"]
    assert {"path": [], "rule": "additionalProperties", "unknown": ["token"]} in first["issues"]
    assert {"path": [], "rule": "required", "missing": ["distance"]} in second["issues"]


@pytest.mark.parametrize("steps", [
    [_step("one", "absent.operation")],
    [_step("one", "mesh.weld", inputs={"mesh": "$steps.absent.mesh"})],
    [_step("one", "mesh.weld", depends_on=["two"]), _step("two", "mesh.weld", depends_on=["one"])],
    [_step("one", "mesh.weld", select={"mesh": "body"}, inputs={"mesh": "$inputs.base"})],
])
def test_plan_rejects_bad_steps_before_opening_inputs(tmp_path, steps, capsys):
    path = _write(tmp_path / "recipe.json", steps)
    assert cli.main(["plan", str(path)]) == 1
    out, err = capsys.readouterr()
    assert not out and "Error:" in err and "missing.glb" not in err


def test_plan_includes_optional_and_unreported_execution_for_review(tmp_path, monkeypatch):
    ops.load_all()
    monkeypatch.setitem(ops.OPERATIONS, "test.custom", ops.Operation("test.custom", None, (), ""))
    path = _write(tmp_path / "recipe.json", [
        _step("optional", "check.colors"), _step("plugin", "test.custom"), _step("sheet", "render.eye_sheet")])
    plan = ops.plan_recipe(path)
    assert plan["external_process_review"] == ["optional", "plugin", "sheet"]
    assert plan["network_review"] == ["plugin"]
    assert "plugin" in plan["parameters_unchecked"]
    assert plan["steps"][0]["external_process"] == "opt-in"
    assert plan["steps"][1]["external_process"] == "unknown"
    assert plan["steps"][2]["tools"] == ["blender"]


def test_both_demo_plans_cover_the_parameters_and_do_not_create_runs(tmp_path, capsys):
    root = tmp_path / "demo"
    assert cli.main(["demo", str(root)]) == 0
    capsys.readouterr()
    for name, external in [("recipe", []), ("recipe_generate", ["generate"])]:
        result = ops.plan_recipe(root / (name + ".json"))
        assert not result["parameter_issues"] and not result["parameters_unchecked"]
        assert result["external_process_review"] == result["network_review"] == external
    assert not (root / "model3d_runs").exists()
