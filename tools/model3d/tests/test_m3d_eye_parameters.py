"""工程が実際に読む項目と、目の作り直しに表示する引数の照合。"""
import pytest
from jsonschema import Draft202012Validator

from model3d import eye_check, ops
from model3d.ops import eye_ops, vrm_ops


def _schema(operation):
    meta = ops.get(operation).capability
    assert meta["parameters"]["status"] == "schema"
    assert meta["network_mode"] == "never"
    if operation == "check.eyes":
        assert meta["external_process_mode"] == "never"
    else:
        assert meta["tools"] == ["blender"]
        assert meta["external_process_mode"] == "always"
    schema = meta["parameters"]["schema"]
    Draft202012Validator.check_schema(schema)
    return schema


@pytest.mark.parametrize("operation, fields", [
    ("check.eyes", eye_ops.EYE_PARAMETERS),
    ("model.eye_rig", eye_ops.RIG_PARAMETERS),
    ("model.eye_keys", eye_ops.KEYS_PARAMETERS),
    ("vrm.look_at", eye_ops.LOOK_PARAMETERS),
    ("render.eye_sheet", eye_ops.SHEET_PARAMETERS),
])
def test_eye_options_match_the_runtime_allow_lists(operation, fields):
    schema = _schema(operation)
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == fields
    if operation != "check.eyes":
        assert schema["properties"]["addons"]["default"] == ([] if operation == "model.eye_keys" else [vrm_ops.VRM_ADDON])


def test_eye_option_defaults_and_required_settings_match_runtime():
    check = _schema("check.eyes")["properties"]
    for field, value in eye_check.DEFAULTS.items():
        assert check[field]["default"] == value
    keys = _schema("model.eye_keys")
    assert set(keys["required"]) == {*eye_ops.KEY_AMOUNTS, *eye_ops.KEY_PAIRS, *eye_ops.KEY_SHAPES}
    assert keys["properties"]["names"]["default"] == eye_ops.KEY_NAMES
    sheet = _schema("render.eye_sheet")["properties"]
    for field, value in eye_ops.SHEET_DEFAULTS.items():
        assert sheet[field]["default"] == value
    assert sheet["views"]["items"]["properties"]["distance"]["default"] == eye_ops.VIEW_DISTANCE
    assert sheet["aa"]["enum"] == list(eye_ops.AA_LEVELS)


_CHECK = {"front_y": 0.03, "window": {"x": [-0.07, 0.07], "z": [1.27, 1.33], "y": 0.02},
          "eyes": {"find": {"x": [0.01, 0.068], "z": [1.28, 1.32], "front_y": 0.02}}}
_KEYS = {"lid_front": 0.0003, "lid_margin": 0.001, "close_below": 0.0005, "close_reach": 0.8, "close_max_scale": 1.5,
         "wide_up": 0.003, "wide_down": 0.001, "iris_small": 0.5, "iris_lift": 0.0005, "iris_stretch": [1.2, 0.9],
         "iris_squash": [1.15, 0.7], "side_fade": 0.005, "bump_power": 1.0, "upper_fall": [0.001, 0.008],
         "lower_fall": 0.005, "smile": False}
_SLIDE = {"horizontal": 0.005, "vertical": 0.0012}
_VIEW = {"name": "front", "yaw": 0, "pitch": 0, "target": [0, -0.05, 1.3], "span": 0.12}
_SHEET = {"poses": [{"name": "rest"}, {"name": "blink", "keys": {"blink": 1}}], "views": [_VIEW]}


def test_synthetic_eye_parameters_match_the_schema_and_local_settings_readers():
    cases = {"check.eyes": _CHECK, "model.eye_rig": {"bones": {"R": "eye_r", "L": "eye_l"}}, "model.eye_keys": _KEYS,
             "vrm.look_at": {"slide": _SLIDE, "input_max": 180}, "render.eye_sheet": _SHEET}
    for operation, params in cases.items():
        validator = Draft202012Validator(_schema(operation))
        validator.validate(params)
        for field in validator.schema.get("required", []):
            assert not validator.is_valid({k: v for k, v in params.items() if k != field})
    eye_ops.eye_settings(_CHECK)
    eye_ops.key_settings(_KEYS)
    eye_ops.sheet_settings(_SHEET, {"object": "head", "eyes": {
        side: {"sphere": {"radius": 0.1}, "iris_vertices": [i]} for i, side in enumerate(("L", "R"))}})


@pytest.mark.parametrize("operation, params", [
    ("check.eyes", {**_CHECK, "resolution": 0}),
    ("check.eyes", {**_CHECK, "eyes": {"find": {}}}),
    ("check.eyes", {**_CHECK, "sections": {"z": []}}),
    ("model.eye_rig", {"bones": {"R": "one_side_only"}}),
    ("model.eye_rig", {"addons": ["x", "x"]}),
    ("model.eye_rig", {"timeout": 0}),
    ("model.eye_keys", {**_KEYS, "close_reach": 1.01}),
    ("model.eye_keys", {**_KEYS, "close_max_scale": 0.99}),
    ("model.eye_keys", {**_KEYS, "upper_fall": [0.01, 0]}),
    ("model.eye_keys", {**_KEYS, "combined_blink": {"keys": {"both": ["one", "one"]}, "tolerance_m": 0}}),
    ("vrm.look_at", {"slide": _SLIDE, "input_max": 181}),
    ("vrm.look_at", {"slide": {**_SLIDE, "vertical": 0}, "input_max": 30}),
    ("render.eye_sheet", {**_SHEET, "views": [{**_VIEW, "pitch": 90}]}),
    ("render.eye_sheet", {**_SHEET, "poses": [{"name": "oops", "keys": {"blink": 11}}]}),
    ("render.eye_sheet", {**_SHEET, "size": [4097, 720]}),
    ("render.eye_sheet", {**_SHEET, "background": [1.2, 0, 0]}),
    ("render.eye_sheet", {**_SHEET, "quality": 0}),
])
def test_eye_parameters_reject_out_of_range_or_incomplete_settings(operation, params):
    assert not Draft202012Validator(_schema(operation)).is_valid(params)
