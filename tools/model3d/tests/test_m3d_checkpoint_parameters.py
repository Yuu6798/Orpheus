"""補正に使う数値と画像の検査方法を、モデルの読み込み前に確かめる。"""

from m3d_parameters import check_operations, validator
from model3d import checkpoint
from model3d.blender_adapter import mtoon_params
from model3d.ops import checkpoint_ops as c
from model3d.ops import checkpoint_parameters as schema

RULE = {"g-b": [-10, 150]}
ROW = {"kind": "legs", "name": "feet", "at": 0.04}
EYES = [12, 20, 44, 20]
MARK = {"name": "rim", "rule": RULE, "range": [0.4, 0.7], "pick": "top"}
NECK = {
    "body": "B",
    "neck_bone": "Neck",
    "head_bone": "Head",
    "head_weight_top": 0.8,
    "plug_height": 0.02,
    "plug_from_below_top": 0,
    "radius": 0.04,
    "ramp_from_z": 1,
}
MT = {"shade_color_factor": "#ABCDEF", "matcap_factor": [1, 0.2, 0.3], "shading_shift_factor": -0.1}
VALID = {
    "vrm.color_factor": {"materials": ["a", "b"]},
    "vrm.mtoon_params": {"materials": {"a": MT}},
    "model.neck_junction": NECK,
    "check.illustration": {"rows": [ROW], "top_y": 1, "mask": "auto", "background": RULE},
    "check.body_image": {"alpha_min": 254, "report_only": True},
    "check.face_image": {"reference_eyes": EYES, "head_eyes": EYES},
    "check.three_view": {"marks": [MARK], "iris": {"b": [0, 155]}},
    "texture.face_length": {"eye_y": 15, "chin_y": 60, "d": 12, "k": 1.05},
    "check.candidate": {"thigh_at": 0.5, "slices": [0, 0.2, 1]},
    "check.assembly": {"body": ["B"], "head": ["H"], "hair": ["hair"], "place": {"z": 1, "scale": 1}},
}
BAD = {
    "vrm.color_factor": [{"materials": ["a", "a"]}, {"materials": []}],
    "vrm.mtoon_params": [
        {"materials": {"a": entry}}
        for entry in (
            {"optional": True},
            {"matcap_factor": "#eee"},
            {"matcap_texture": "blend"},
            {"parametric_rim_fresnel_power_factor": -1},
            {"shading_toony_factor": 2},
            {"rim": 0.1},
        )
    ],
    "model.neck_junction": [{"plug_segments": 2}, {"head_weight_top": 0}, {"head_weight": "multiply"}],
    "check.illustration": [
        {"rows": []},
        {"tpose": True},
        {"rows": [{**ROW, "at": -1}]},
        {"background": {"g-a": [0, 10]}},
    ],
    "check.body_image": [{"mask": "red"}, {"alpha_min": 255}, {"min_run": 0}],
    "check.face_image": [{"head_eyes": None}, {"kernel": 16}, {"size": 19}],
    "check.three_view": [
        {"marks": [{**MARK, "range": [0, 2]}]},
        {"marks": [{**MARK, "strip": 0}]},
        {"iris": {"r": [-256, 10]}},
    ],
    "texture.face_length": [{"k": 2}, {"above_band": "stretch"}, {"d": 0}],
    "check.candidate": [{"kind": "head"}, {"slices": [-1]}, {"size": [1, 12]}],
    "check.assembly": [
        {"place": {"z": 1}},
        {"anchor": {"heads": 1, "z": 1, "gap": 0}},
        {"pivot": [1, 2]},
        {"sheet_scale": 1.1},
    ],
}
KEYS = {
    name: getattr(c, name.split(".")[1].upper() + "_PARAMETERS") for name in VALID if name != "vrm.mtoon_params"
}
KEYS["vrm.mtoon_params"] = c.MTOON_PARAMS
READERS = {
    "vrm.mtoon_params": lambda p: mtoon_params.compile_settings(p["materials"], {}),
    "vrm.color_factor": lambda p: c._names(p["materials"], "materials"),
    "model.neck_junction": c.neck_junction_settings,
    "check.assembly": c.assembly_settings,
    "check.illustration": lambda p: (c._masking(p), c._illustration_rows(p["rows"])),
    "check.body_image": c._masking,
    "check.face_image": lambda p: c._eyes(p["head_eyes"], "head"),
    "check.three_view": lambda p: c._marks(p["marks"]),
}


def test_checkpoint_parameters(tmp_path):
    check_operations(tmp_path, VALID, BAD, KEYS, READERS)
    assert set(schema.MATERIAL_PROPERTIES) == set(mtoon_params.FIELDS)
    for key, (low, high) in mtoon_params.SCALARS.items():
        assert (schema.MATERIAL_PROPERTIES[key]["minimum"], schema.MATERIAL_PROPERTIES[key]["maximum"]) == (
            low,
            high,
        )
    assert set(schema.RULE["properties"]) == set(checkpoint.CHANNELS)
    assert set(schema.ROW["properties"]["kind"]["enum"]) == set(checkpoint.KINDS)
    assert set(schema.FACE_LENGTH["properties"]["above_band"]["enum"]) == set(checkpoint.ABOVE_BAND)


def test_automatic_detection_and_alternate_placement():
    illustration = validator("check.illustration")
    for tpose in (True, {"waist_range": [0.5, 0.9], "step": 0.02}):
        illustration.validate({"tpose": tpose})
        c._tpose(tpose)
        assert not illustration.is_valid({"tpose": tpose, "chin_y": None})
    assert not illustration.is_valid({"tpose": False})
    assert not illustration.is_valid({})
    validator("check.face_image").validate({"iris": RULE, "reference_eyes": None})
    for patch in ({"reference": {"top_U": 2, "chin_U": 1}}, {"anchor": {"heads": 7, "gap": 0, "z": 1}}):
        params = {k: v for k, v in VALID["check.assembly"].items() if k != "place"}
        params.update(patch)
        validator("check.assembly").validate(params)
        c.assembly_settings(params)
