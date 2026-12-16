"""Exercise published operation metadata through real plan_recipe without launching tools."""

import copy
import json

from jsonschema import Draft202012Validator
from model3d import ops
from model3d.io import atomic_json
from model3d.planning import _ParameterValidator


def validator(name):
    metadata = ops.get(name).capability["parameters"]
    assert metadata["status"] == "schema", name
    schema = metadata["schema"]
    Draft202012Validator.check_schema(schema)
    return _ParameterValidator(schema)


def check_operations(tmp_path, examples, invalid, keys=None, readers=None):
    """Test one good and one malformed step per operation, then field-specific errors."""
    assert set(examples) == set(invalid)
    steps = []
    for name, example in examples.items():
        op = ops.get(name)
        check = validator(name)
        if name in (keys or {}):
            assert set(check.schema["properties"]) == set(keys[name]), name
        check.validate(example)
        if name in (readers or {}):
            readers[name](copy.deepcopy(example))
        for key in check.schema.get("required", ()):
            assert not check.is_valid({k: v for k, v in example.items() if k != key}), (name, key)
        for patch in invalid[name]:
            assert not check.is_valid({**example, **patch}), (name, patch)
        for tag, params in (("ok", example), ("bad", {**example, "unlisted": "never-echo-this-value"})):
            step_id = f"{tag}_{name.replace('.', '_')}"
            steps.append(
                {
                    "operation": name,
                    "id": step_id,
                    "parameters": params,
                    "outputs": {op.outputs[0]: f"{step_id}.json"} if op.outputs else {},
                }
            )
    path = tmp_path / "check.json"
    atomic_json(
        path, {"schema_version": "model3d-recipe/0.1", "name": "設定だけを確認", "inputs": {}, "steps": steps}
    )
    report = ops.plan_recipe(path)
    assert report["executed"] is False and not report["parameters_unchecked"]
    assert sorted(report["parameter_issues"]) == sorted(s["id"] for s in steps if s["id"].startswith("bad_"))
    assert "never-echo-this-value" not in json.dumps(report)
