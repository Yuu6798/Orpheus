"""Blender を起動しない VRM 操作の事前点検。"""

import itertools

import pytest
from m3d_parameters import check_operations, validator
from model3d import vrm_roll
from model3d.blender_adapter import vrm_avoid_hair_arm, vrm_drape_sleeves, vrm_expressions, vrm_hair_colliders
from model3d.io import ToolError
from model3d.ops import vrm_ops as v
from model3d.ops import vrm_parameters as schema

SLEEVE = {"chest": "Chest", "head": "Head", "left": [["sleeve", "sleeve_tip"]]}
CHAIN = {"object": "Hair", "bones": ["a", "b", "c"], "direction": -1}
VALID = {
    "vrm.motion_rig": {"bone_prefix": "", "skip_meshes": ["jacket"]},
    "vrm.apply_motion": {"fps": 29.97, "armature": ""},
    "vrm.bake_springs": {"cuts": [10, 22], "carry": [[10, 19]], "carry_bone": "Hips", "carry_skip": ["hair"]},
    "vrm.drape_sleeves": SLEEVE,
    "vrm.expressions": {"object": "Face", "binds": {"aa": {"A": 0.8}, "blinkLeft": {"close": 1}}},
    "vrm.materials_mtoon": {"materials": ["dress"], "base_color_factors": {"dress": [1, 0.4, 0, 1]}},
    "vrm.export": {"jpeg_quality": 100, "strict": False},
    "check.vrm": {"report_only": True},
    "check.vrm_roll": {"twists_deg": [-90, 0, 90], "swings_deg": [0, 120], "tolerance_deg": 0.01},
    "vrm.avoid_hair_arm": {"chains": [CHAIN], "colliders": [{"object": "Shirt"}], "extra_frames": [0, 5]},
    "vrm.hair_colliders": {"radius_scale": 0.1, "bones": {"neck": "Neck"}},
}
BAD = {
    "vrm.motion_rig": [{"skip_meshes": ["a,b"]}, {"skip_meshes": ["a", "a"]}],
    "vrm.apply_motion": [{"fps": 0}, {"armature": None}],
    "vrm.bake_springs": [{"carry": []}, {"cuts": [2, 2]}, {"carry": [[0, 1]]}, {"rate": 0}],
    "vrm.drape_sleeves": [{"left": []}, {"left": [["c", "c"]]}, {"frames": [0]}, {"left_axis": "+Z"}],
    "vrm.expressions": [{"binds": {"unknown": {}}}, {"binds": {"aa": {"x": -1}}}, {"binds": {}}],
    "vrm.materials_mtoon": [{"base_color_factors": {"dress": [1, 0.4, 0]}}, {"alpha_modes": {"dress": "ADD"}}],
    "vrm.export": [{"jpeg_quality": 101}, {"jpeg_quality": 1.1}],
    "check.vrm": [{"strict": 1}, {"report_only": "false"}],
    "check.vrm_roll": [{"twists_deg": [-180]}, {"swings_deg": [180]}, {"tolerance_deg": -1}],
    "vrm.avoid_hair_arm": [
        {"chains": [{**CHAIN, "bones": ["a", "b"]}]},
        {"colliders": []},
        {"min_weight": 1},
        {"sample_step": 121},
    ],
    "vrm.hair_colliders": [{"bones": {"hip": "Hips"}}, {"radius_scale": 0}, {"back_shield": "true"}],
}
KEYS = {
    "vrm.motion_rig": v.MOTION_RIG_PARAMETERS,
    "vrm.apply_motion": v.APPLY_PARAMETERS,
    "vrm.bake_springs": v.BAKE_PARAMETERS,
    "vrm.materials_mtoon": v.MATERIAL_PARAMETERS,
    "vrm.export": v.EXPORT_PARAMETERS,
    "vrm.expressions": v.EXPRESSIONS_PARAMETERS,
    "vrm.avoid_hair_arm": set(schema.RIG) | vrm_avoid_hair_arm.SETTINGS,
    "vrm.drape_sleeves": {*schema.RIG, *vrm_drape_sleeves.DEFAULTS, "head", "chest", "frames", "left", "right"},
}
READERS = {
    "vrm.motion_rig": lambda p: v._names(p, "skip_meshes"),
    "vrm.bake_springs": lambda p: (v._cuts(p, {}), v._carry(p)),
    "vrm.drape_sleeves": lambda p: v.drape_settings(p, ""),
    "vrm.expressions": lambda p: v.expression_binds(p["binds"]),
    "vrm.materials_mtoon": v.mtoon_material_settings,
    "check.vrm_roll": lambda p: (
        vrm_roll._angles(p, "twists_deg", [], True),
        vrm_roll._angles(p, "swings_deg", [], False),
    ),
    "vrm.avoid_hair_arm": vrm_avoid_hair_arm.check_settings,
    "vrm.hair_colliders": vrm_hair_colliders.check_settings,
}


def test_vrm_parameters(tmp_path):
    check_operations(tmp_path, VALID, BAD, KEYS, READERS)
    assert set(schema.PRESETS) == set(vrm_expressions.PRESETS)
    assert set(schema.ROLES) == set(vrm_hair_colliders.ROLES)


def test_all_sleeve_axis_pairs_including_defaults():
    check = validator("vrm.drape_sleeves")
    axes = [None, *vrm_drape_sleeves.AXES]
    for left, back in itertools.product(axes, repeat=2):
        p = {**SLEEVE, **{k: v for k, v in (("left_axis", left), ("back_axis", back)) if v is not None}}
        if (left or "+X")[1] == (back or "-Z")[1]:
            assert not check.is_valid(p)
            with pytest.raises(ToolError):
                v.drape_settings(p, "")
        else:
            check.validate(p)
            v.drape_settings(p, "")


def test_merging_does_not_require_converting_materials():
    check = validator("vrm.materials_mtoon")
    params = {"merge_images": {"a": "b"}}
    check.validate(params)
    v.mtoon_material_settings(params)
    assert not check.is_valid({})
    for patch in (
        {"reference_material": "a"},
        {"shade_from_base": True},
        {"base_color_factors": {"a": [0, 0, 0, 1]}},
    ):
        assert not check.is_valid({**params, **patch})
