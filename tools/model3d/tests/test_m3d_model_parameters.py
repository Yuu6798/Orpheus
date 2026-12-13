"""体格、補助骨、テクスチャ、表情の設定を実行前に確かめる。"""

import pytest
from m3d_parameters import check_operations, validator
from model3d import ops
from model3d.io import ToolError
from model3d.ops import model_ops as m

SKIN = {"body": "body", "image": "paint", "skin": {"hue_deg": [15, 60], "saturation": [0, 1], "value_min": 0.3}}
BONE = {
    "bone": "arm",
    "aim": "hand",
    "roll": {"from": "hand", "name": "roll"},
    "segments": [0.3, 0.6],
    "spring_roots": {"names": ["cuff"]},
}
VIEW = {"from": "-Y", "center": [0, 1.2], "span": 1, "size": [128, 128]}
BOX = {"x": [None, 1]}
VALID = {
    "model.body_shape": {
        "body": "body",
        "limbs": [{"bones": ["arm"], "profile": [[0, 0.9], [1, 1]]}],
        "bands": {"bones": ["arm"]},
        "band_shift": {"pairs": [["arm", "hand"]], "shift": 0.02},
    },
    "check.body_size": {"body": "body", "limbs": [{"bone": "arm", "at": [0.8, 0.9]}]},
    "model.twist_bones": {"bones": [BONE]},
    "check.twist": {"bones": ["arm"], "over_deg": [70, 95]},
    "model.remove_parts": {"objects": ["hat"]},
    "model.recolor_part": {"object": "hat", "region": {"box": BOX}, "paint": {"rgb": [0, 0.5, 1]}},
    "model.recolor": {"rules": [{"image": "a", "hue_range_deg": [0, 120], "_note": "test"}]},
    "model.smooth_skin": {**SKIN, "seed_z": [1, 2], "z_range": [1, 2], "x_min": 0, "x_max": 0.3, "facing": [0, 1]},
    "model.clean_skin": {**SKIN, "island_groups": ["a"], "region_groups": ["b"]},
    "model.split_material": {"object": "head", "material": "hair", "region": BOX, "boxes": [BOX]},
    "model.face_shape": {
        "head": "head",
        "view": VIEW,
        "lift": [{"vy": 26, "up": 3}],
        "depth": {"front": -0.1, "back": 0},
    },
    "model.closed_eye_key": {"head": "head", "eye_x": [0.1, 0.3], "eye_z": [1, 2], "front_y": 0},
}
BAD = {
    "model.body_shape": [{"limbs": []}, {"bands": None}, {"limbs": [{"bones": ["arm"], "profile": [[0, 0]]}]}],
    "check.body_size": [{"min_points": 2}, {"limbs": []}, {"limbs": [{"bone": "x", "at": [1.1]}]}],
    "model.twist_bones": [
        {"bones": [{"bone": "arm"}]},
        {"bones": [{**BONE, "segments": 1}]},
        {"bones": [{**BONE, "spring_roots": {"names": ["hat"], "prefixes": ["a"]}}]},
    ],
    "check.twist": [{"frames": [1]}, {"max_twist_deg": -1}, {"over_deg": []}],
    "model.remove_parts": [{"objects": ["a", "a"]}, {"armature": "root"}],
    "model.recolor_part": [
        {"gain": [0, 0, 1]},
        {"paint": {"rgb": [0, 0, 1], "clean": 65}},
        {"paint": {"rgb": [0, 0, 1], "select": {"mode": "grey", "value": 0.3, "softness": 0.2}}},
    ],
    "model.recolor": [{"rules": []}, {"rules": [{"image": "face", "hue_range_deg": [0, 50], "value_gamma": 0}]}],
    "model.smooth_skin": [{"shape": {"inflate": 0.1}}, {"facing": [-1, 0]}],
    "model.clean_skin": [{"tone": {"flat": 1}}, {"smooth_factor": 0}, {"island_groups": []}],
    "model.split_material": [{"boxes": None}, {"image": "paint"}, {"region": {"u": [0, 1]}}],
    "model.face_shape": [{"view": {**VIEW, "from": "+Y"}}, {"lift": []}, {"narrow": 0.51}],
    "model.closed_eye_key": [{"rim_min_verts": 2}, {"eye_x": [0.1, 0.1]}, {"eyeball": {"min_verts": 0}}],
}
READERS = {
    "model.body_shape": m.body_shape_settings,
    "check.body_size": m.body_size_settings,
    "model.twist_bones": m.twist_bones_settings,
    "model.face_shape": m.face_shape_settings,
    "model.split_material": m.split_material_settings,
}


def test_model_preflight(tmp_path):
    check_operations(tmp_path, VALID, BAD, readers=READERS)
    assert set(VALID) == {name for name, op in ops.load_all().items() if op.function.__module__ == m.__name__}
    for name in VALID:
        assert ops.get(name).capability["external_process_mode"] == "always"


def test_variants_match_the_settings_readers():
    for name, params in [
        (
            "model.body_shape",
            {"body": "body", "torso": {"bones": ["spine"], "width": [[1, 0.97]]}, "follow_torso": ["belt"]},
        ),
        ("model.twist_bones", {"constraint_mode": "parented_roll", "bones": [{"bone": "forearm", "segments": 2}]}),
        (
            "model.split_material",
            {"object": "body", "material": "skin", "region": BOX, "color": {"rgb_min": [0.2, 0.4, 0.1]}},
        ),
    ]:
        validator(name).validate(params)
        READERS[name](params)
    for name, reader in READERS.items():
        for patch in BAD[name]:
            with pytest.raises(ToolError):
                reader({**VALID[name], **patch})
    validator("model.recolor_part").validate({"object": "hat", "gain": [0, 0.5, 1]})
