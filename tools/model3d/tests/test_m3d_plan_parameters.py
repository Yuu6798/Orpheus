"""段取りの引数を公開メタデータ、事前確認、設定読み取りの各経路で照合する。"""

import json

import pytest
from jsonschema import Draft202012Validator
from model3d import light_keys, ops
from model3d.io import ToolError, atomic_json
from model3d.ops import event_ops, plan_ops

GRID = {"period": 0.5, "k0_time": -1}
SHOT = {"name": "横", "f": 12, "offset": [1, 2, 3], "aim": "hips", "lens": 35}
EXTREME = {"name": "手", "point": "hand", "axis": [1, 0, 0], "kind": "max", "prominence": 0, "gap": 0.1}
LANDING = {"points": ["foot"], "window": 3, "drop": 0.2, "fall": 0.3, "still": 0.02, "gap": 0}
VALID = {
    "stage": {"bone_prefix": ""},
    "light_keys": {"grid": GRID, "release": {"mid": 0.1}, "frames": None, "bands": {"low": [40, 100]}},
    "lights": {},
    "orbit": {},
    "shots": {},
    "retime": {"fps": 30, "motion_fps": 24, "frames": 10},
    "scout": {"beats": [-1, 4], "grid": GRID, "aim_floor": None, "camera": {"resolution": [720, 1280]}},
    "stills": {"shots": [{**SHOT, "focus": "eyes", "fstop": 2.8}], "lights": {"key": [1, 2, 3], "fade": 0.5}},
    "motion_marks": {"hits": [], "extremes": [EXTREME], "landing": LANDING},
}
READERS = {
    "light_keys": light_keys.settings,
    "scout": plan_ops._scout_settings,
    "stills": plan_ops._stills_settings,
    "motion_marks": event_ops.marks_settings,
}
KEYS = {
    "stage": plan_ops.PLAN_PARAMETERS,
    "light_keys": light_keys.PARAMETERS,
    "scout": plan_ops.SCOUT_PARAMETERS,
    "stills": plan_ops.STILLS_PARAMETERS,
    "motion_marks": event_ops.MARKS_PARAMETERS,
    "retime": plan_ops.RETIME_PARAMETERS,
    "lights": set(),
    "orbit": set(),
    "shots": set(),
}


def validator(name):
    meta = ops.get(f"plan.{name}").capability
    assert meta["network_mode"] == meta["external_process_mode"] == "never"
    assert meta["parameters"]["status"] == "schema"
    schema = meta["parameters"]["schema"]
    Draft202012Validator.check_schema(schema)
    assert set(schema["properties"]) == KEYS[name]
    return Draft202012Validator(schema)


def test_all_planning_steps_have_local_preflight(tmp_path):
    assert {name for name in ops.load_all() if name.startswith("plan.")} == {f"plan.{name}" for name in VALID}
    steps = []
    for name, example in VALID.items():
        validator(name).validate(example)
        if name in READERS:
            READERS[name](example)
        for variant, parameters in (("good", example), ("bad", {**example, "unlisted": "private-value"})):
            steps.append(
                {
                    "id": f"{variant}_{name}",
                    "operation": f"plan.{name}",
                    "parameters": parameters,
                    "outputs": {ops.get(f"plan.{name}").outputs[0]: f"{variant}_{name}.json"},
                }
            )
    path = tmp_path / "recipe.json"
    atomic_json(path, {"schema_version": "model3d-recipe/0.1", "name": "段取り", "inputs": {}, "steps": steps})
    report = ops.plan_recipe(path)
    assert report["executed"] is False and not report["parameters_unchecked"]
    assert sorted(report["parameter_issues"]) == sorted(f"bad_{name}" for name in VALID)
    assert "private-value" not in json.dumps(report)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("light_keys", {}),
        ("light_keys", {"grid": GRID, "n_fft": 17}),
        ("light_keys", {"grid": GRID, "release": {"low": -0.1}}),
        ("scout", {"times": [0], "grid": GRID}),
        ("scout", {"beats": [1, 2]}),
        ("scout", {"times": [0], "beats": [1, 2], "grid": GRID}),
        ("scout", {"times": [0], "el": 90}),
        ("stills", {"shots": [{**SHOT, "focus": "hand"}]}),
        ("stills", {"shots": [SHOT], "lights": {"flash": [1, 0, 1]}}),
        ("motion_marks", {"hits": None}),
        ("motion_marks", {"landing": {**LANDING, "points": []}}),
        ("motion_marks", {"extremes": [{**EXTREME, "axis": [0, 0, 0]}]}),
    ],
)
def test_schema_and_settings_reject_same_invalid_values(name, data):
    assert not validator(name).is_valid(data)
    with pytest.raises(ToolError):
        READERS[name](data)


def test_exclusive_time_modes_work_and_empty_settings_are_explicit():
    for name, settings in (("scout", {"times": [0, 2]}), ("motion_marks", {"hits": [], "landing": None})):
        validator(name).validate(settings)
        READERS[name](settings)
    for name in ("orbit", "shots", "lights"):
        assert not validator(name).is_valid({"fps": 30})
    assert not validator("stage").is_valid({"bone_prefix": 0})
    assert not validator("retime").is_valid({"fps": 30, "motion_fps": 0, "frames": 1})
