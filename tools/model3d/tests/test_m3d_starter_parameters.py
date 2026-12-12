"""利用者が手にする 2 種のデモと、カタログに渡す引数の記述を照合する。"""
import json

from jsonschema import Draft202012Validator
import pytest

from model3d import demo, generate, ops


def _parameters(name):
    metadata = ops.get(name).capability
    assert metadata["parameters"]["status"] == "schema"
    schema = metadata["parameters"]["schema"]
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_packaged_demo_steps_have_usable_parameters_and_process_disclosures(tmp_path):
    demo.create(tmp_path)
    seen = set()
    for filename in ("recipe.json", "recipe_generate.json"):
        data = json.loads((tmp_path / filename).read_text(encoding="utf-8"))
        for step in data["steps"]:
            name = step["operation"]
            seen.add(name)
            validator = _parameters(name)
            params = step.get("parameters", {})
            validator.validate(params)
            assert not validator.is_valid({**params, "unknown_option": 1})
            metadata = ops.get(name).capability
            if name == "generate.initial_model":
                assert metadata["external_process_mode"] == "always"
                assert metadata["network_mode"] == "recipe-defined"
                assert metadata["tools"] == ["configured-process"]
                config = json.loads((tmp_path / params["backend"]).read_text(encoding="utf-8"))
                validator.validate({"backend": config})
                assert validator.schema["properties"]["foreground_ratio"]["default"] == generate.DEFAULT_FOREGROUND_RATIO
            else:
                assert metadata["network_mode"] == metadata["external_process_mode"] == "never"
    assert seen == {"mesh.extrude_profile", "mesh.weld", "mesh.export_obj", "check.structure", "check.penetration",
                    "collision.push_out", "generate.prepare_reference", "generate.initial_model", "generate.inspect_initial_model"}


@pytest.mark.parametrize("name, params", [
    ("mesh.extrude_profile", {"height": -2, "profile": [[0, 0], [1, 0], [1, 1]], "twist_rad": 0.3, "steps": 2}),
    ("mesh.weld", {"center": "first", "distance": 0.3, "selection": [0, 1]}),
    ("check.structure", {"required_bone_roles": ["hips"]}),
    ("check.penetration", {"directions": [[0, 0, 1]], "search": "all"}),
    ("collision.push_out", {"clearance": 0, "selection": []}),
    ("generate.prepare_reference", {"foreground_ratio": 1}),
    ("generate.initial_model", {"backend": "local.json", "resolution": 8, "seed": 0}),
])
def test_demo_parameter_boundaries(name, params):
    _parameters(name).validate(params)


@pytest.mark.parametrize("name, params", [
    ("mesh.extrude_profile", {}),
    ("mesh.extrude_profile", {"height": 0}),
    ("mesh.extrude_profile", {"height": 1, "twist_deg": 2, "twist_rad": 1}),
    ("mesh.extrude_profile", {"height": 2, "steps": 0}),
    ("mesh.extrude_profile", {"height": 2, "profile": [[1, 0], [0, 0]]}),
    ("mesh.extrude_profile", {"height": 2, "units": "feet"}),
    ("mesh.weld", {"distance": 0}),
    ("mesh.weld", {"distance": 2, "selection": [-1]}),
    ("check.structure", {"required_bone_roles": "all"}),
    ("check.penetration", {"directions": [[0, 0, 0]]}),
    ("check.penetration", {"search": "auto"}),
    ("collision.push_out", {"clearance": -1}),
    ("collision.push_out", {"clearance": 0, "directions": []}),
    ("generate.prepare_reference", {"foreground_ratio": 0}),
    ("generate.prepare_reference", {"foreground_ratio": 1.1}),
    ("generate.initial_model", {"backend": "local.json", "resolution": 7}),
    ("generate.initial_model", {"backend": {"tool": "demo", "version": "1", "argv": ["run"]}}),
    ("generate.initial_model", {"backend": {"tool": "demo", "version": "1", "argv": [], "outputs": {"obj": "x.obj"}}}),
    ("generate.initial_model", {}),
])
def test_demo_parameters_reject_malformed_values(name, params):
    assert not _parameters(name).is_valid(params)
