"""動き・腕・画面内の点の確認を 3D 処理に入る前に行う。"""

from m3d_parameters import check_operations, validator
from model3d import animation_check
from model3d.blender_adapter import fault_inject
from model3d.ops import animation_ops as animation
from model3d.ops import arm_ops as arm
from model3d.ops import event_ops as event
from model3d.ops import gesture_parameters as schema

FAULT = {
    "name": "turn",
    "frames": [1, 5],
    "kind": "local",
    "axis": [1, 0, 0],
    "degrees": 10,
    "role": "head",
    "expect": {"signals": ["motion.pop"]},
}
RING = {"name": "wrist", "at": "Hand", "axis": "Forearm", "band": 0.03, "radius": 0.06, "groups": ["A"]}
ARMS = [
    {"name": side, "bones": [side + "Forearm"], "forearm": side + "Forearm", "wrist": side + "Hand"}
    for side in ("L", "R")
]
BONES = {
    "sides": ["L", "R"],
    "upper": "{side}Upper",
    "forearm": "{side}Forearm",
    "hand": "{side}Hand",
    "finger": "{side}_{finger}_{part}",
}
OFFSET = {"object": "Cap", "bone": "Head", "pick": "nearest", "near": [0, 0, 1]}
VALID = {
    "check.animation": {"arm_lower": [[0.2, 0.03], [0.67, 0.02], [1, 0.015]], "hair_objects": ["Hair"]},
    "motion.inject_faults": {"faults": [FAULT]},
    "motion.bake_roll": {"bones": ["arm"]},
    "check.arm_pinch": {"body": "Body", "rings": [RING], "poses": [{"name": "base", "rotations": []}]},
    "check.arm_overlap": {"body": "Body", "arms": ARMS, "sleeve_until": 0.8},
    "motion.separate_hands": {"body": "Body", "bones": BONES, **dict.fromkeys(arm.SEPARATE_SIZES, 0.02)},
    "check.on_screen": {
        "points": {"fixed": [0, 0, 1], "moving": {"point": "Head"}},
        "frames": [1, 3],
        "margin": 0.2,
    },
    "motion.bone_offset": {"targets": {"top": OFFSET}},
}
BAD = {
    "check.animation": [
        {"hair": False},
        {"cut_share": 0},
        {"arm_upper": [[0.1, 0.1], [0.5, 0.1], [0.8, 0.1]]},
        {"jitter_window": 1},
    ],
    "motion.inject_faults": [
        {"faults": [{**FAULT, **patch}]}
        for patch in ({"bone": "Head"}, {"axis": [0, 0, 0]}, {"kind": "shift"}, {"expect": {"signals": ["other"]}})
    ],
    "motion.bake_roll": [{"bones": []}, {"bones": ["a", "a"]}],
    "check.arm_pinch": [{"frames": [1, 2]}, {"rings": [{**RING, "band": 0}]}, {"min_ratio": 2}],
    "check.arm_overlap": [{"arms": ARMS[:1]}, {"sleeve_until": 0}, {"max_frames": -1}],
    "motion.separate_hands": [
        {"bones": {**BONES, "finger": "{side}{part}"}},
        {"detour": 1},
        {"passes": 0},
        {"cuts": [2, 2]},
    ],
    "check.on_screen": [
        {"points": {}},
        {"points": {"a": {"offset": [1, 2, 3]}}},
        {"margin": 0.5},
        {"frames": [1.2]},
    ],
    "motion.bone_offset": [
        {"targets": {"top": {**OFFSET, "pick": "vertex"}}},
        {"targets": {"top": {"bone": "Head", "object": "Cap", "pick": "nearest"}}},
    ],
}
KEYS = {
    "check.animation": animation._parameters(),
    "motion.inject_faults": animation.INJECT_PARAMETERS,
    "motion.bake_roll": arm.COMMON | {"bones"},
    "motion.separate_hands": arm.COMMON | {"body", "bones", "cuts", "aliases"} | set(arm.SEPARATE_NUMBERS),
    "check.on_screen": event.SCREEN_PARAMETERS,
    "motion.bone_offset": event.OFFSET_PARAMETERS,
}
READERS = {
    "check.animation": animation_check.settings,
    "motion.inject_faults": lambda p: animation._fault(p["faults"][0], 0),
    "motion.bake_roll": lambda p: arm._names(p["bones"], "bones"),
    "check.arm_pinch": arm.pinch_settings,
    "check.arm_overlap": arm.overlap_settings,
    "motion.separate_hands": lambda p: arm.separate_settings(p, {}),
    "check.on_screen": event.screen_settings,
    "motion.bone_offset": event.offset_settings,
}


def test_gesture_parameters(tmp_path):
    check_operations(tmp_path, VALID, BAD, KEYS, READERS)
    assert set(schema.THRESHOLDS) == set(animation_check.DEFAULTS)
    assert set(schema.SIGNALS) == set(animation_check.LABEL)
    assert set(schema.FAULT["properties"]["shape"]["enum"]) == set(fault_inject.SHAPES)
    assert set(schema.FAULT["properties"]["kind"]["enum"]) == set(fault_inject.KINDS)
    assert set(schema.RING["properties"]) == set(arm.RING_KEYS)
    validator("check.animation").validate(animation_check.DEFAULTS)


def test_position_changes_and_rotation_are_distinct():
    check = validator("motion.inject_faults")
    for fault in (
        {**FAULT, "kind": "world", "axis": "X"},
        {**FAULT, "kind": "shift", "axis": None, "degrees": None, "delta": [0.02, 0, 0]},
    ):
        check.validate({"faults": [fault]})
        animation._fault(fault, 0)
        assert not check.is_valid({"faults": [{**fault, "axis": [0, 1, 0]}]})


def test_detour_needs_dimensions():
    check = validator("motion.separate_hands")
    settings = {**VALID["motion.separate_hands"], "detour": 1, **dict.fromkeys(arm.DETOUR_SIZES, 0.1)}
    check.validate(settings)
    arm.separate_settings(settings, {})
    for size in arm.DETOUR_SIZES:
        assert not check.is_valid({k: v for k, v in settings.items() if k != size})
