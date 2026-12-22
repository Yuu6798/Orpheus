"""動きの検査、手の補正、画面に収める点。入力モデル・カメラ・時刻との整合は実行時に検証。"""

from .parameter_schema import (
    BLENDER,
    COUNT,
    EXTENSIONS,
    FLAG,
    INDEX,
    INTEGER,
    NAME,
    NAMES,
    NONNEGATIVE,
    NUMBER,
    POSITIVE,
    TEXT,
    UNIT,
    VECTOR,
    array,
    fields,
    has,
    items,
    nullable,
    obj,
    when,
)
from .pose_parameters import POSES

COMMON = {**EXTENSIONS, "armature": nullable(NAME)}
FRAMES = array(INTEGER, 2)
REPORT = {"report_only": FLAG, "strict": FLAG}
FRACTION = {**POSITIVE, "maximum": 1}
LIMB_POINT = items({**POSITIVE, "exclusiveMaximum": 1}, POSITIVE)
LIMB = items(
    LIMB_POINT,
    LIMB_POINT,
    items({"const": 1}, POSITIVE),
    description="腕の付け根からの割合と半径（m）の 3 点。割合は昇順。",
)
THRESHOLDS = {
    **{
        key: NONNEGATIVE
        for key in (
            "cloth_depth_min_m",
            "cloth_near_m",
            "contact_min_m",
            "cut_bone_deg",
            "floor_min_m",
            "hair_depth_min_m",
            "hem_tear_delta_min_m",
            "hem_tear_rest_min_m",
            "jitter_min_deg",
            "knee_back_min_m",
            "leg_overlap_min_m",
            "neck_max_deg",
            "penetration_min_m",
            "plant_dz_m",
            "plant_height_m",
            "pop_min_deg",
            "pop_ratio",
            "pos_pop_min_m",
            "slide_max_m_per_frame",
            "slide_min_m_per_frame",
            "spring_pop_min_deg",
            "spring_pop_ratio",
            "swing_m_per_frame",
            "wrist_bend_max_deg",
            "wrist_twist_max_deg",
        )
    },
    "torso_weight_min": UNIT,
    "cut_share": FRACTION,
    "hair_near_m": POSITIVE,
    "hem_tear_ratio": {**NUMBER, "exclusiveMinimum": 1},
    "hair_min_vertices": COUNT,
    "merge_gap_frames": INDEX,
    "jitter_reversals": COUNT,
    "jitter_window": {**INTEGER, "minimum": 2},
    "cloth_min_vertices": INDEX,
    "slide_frames": COUNT,
    "pop_window": COUNT,
    "arm_body_min_m": obj({k: NONNEGATIVE for k in ("upper_arm", "elbow", "forearm", "wrist", "fist")}),
    "arm_upper": LIMB,
    "arm_lower": LIMB,
    "fist": array(POSITIVE, 2),
}
SIGNALS = [
    "penetration.arm_body",
    "penetration.arm_arm",
    "penetration.arm_leg",
    "penetration.leg_leg",
    "penetration.body_cloth",
    "penetration.floor",
    "penetration.hair_shoulder",
    "cloth.hem_tear",
    "joint.wrist_bend",
    "joint.wrist_twist",
    "joint.neck",
    "joint.knee_back",
    "motion.pop",
    "motion.position_pop",
    "motion.jitter",
    "motion.foot_slide",
    "motion.cut",
]
INTENDED = obj(
    {
        "name": NAME,
        "signals": array({"enum": SIGNALS}, minItems=1),
        "part": NAMES,
        "frames": FRAMES,
        "max_value": POSITIVE,
    },
    ("name", "signals"),
)
ANIMATION = obj(
    {
        **COMMON,
        **THRESHOLDS,
        "frames": nullable(FRAMES),
        "foot_lowest": {"enum": ["world", "object"]},
        "skip_bones": array(NAME),
        "report_only": nullable(FLAG),
        "cloth": nullable(FLAG),
        "hem_tear": FLAG,
        "hair": FLAG,
        "hair_objects": NAMES,
        "max_images": COUNT,
        "floor_z_m": NUMBER,
        "arm_arm_hands": FLAG,
        "intended": array(INTENDED, minItems=1),
    },
    **when(has("hair", {"const": False}), {"not": {"required": ["hair_objects"]}}),
)

EXPECT = obj({"signals": array({"enum": SIGNALS}, minItems=1), "part": array(TEXT)}, ("signals",))
AXIS = {"enum": ["X", "Y", "Z"]}
LOCAL_AXIS = {**VECTOR, "not": {"const": [0, 0, 0]}}
FAULT = obj(
    {
        "name": NAME,
        "frames": FRAMES,
        "bone": nullable(NAME),
        "role": nullable(NAME),
        "kind": {"enum": ["local", "world", "shift"]},
        "delta": nullable(VECTOR),
        "degrees": nullable(NUMBER),
        "axis": {"anyOf": [AXIS, LOCAL_AXIS, {"type": "null"}]},
        "ramp": COUNT,
        "shape": {"enum": ["ramp", "constant", "alternate"]},
        "expect": EXPECT,
    },
    ("name", "frames", "kind", "expect"),
    oneOf=[has("bone"), has("role")],
    **when(
        has("kind", {"const": "shift"}),
        {"allOf": [has("delta"), {"not": {"anyOf": [has("axis"), has("degrees")]}}]},
        {
            "allOf": [
                has("degrees"),
                {"not": has("delta")},
                when(has("kind", {"const": "local"}), has("axis", LOCAL_AXIS), has("axis", AXIS)),
            ]
        },
    ),
)
INJECT_FAULTS = obj({**COMMON, "faults": array(FAULT, minItems=1, uniqueItems=True)}, ("faults",))

BAKE_ROLL = obj({**COMMON, "bones": nullable(NAMES)})
RING = obj(
    {
        "name": NAME,
        "at": NAME,
        "axis": NAME,
        "offset": NUMBER,
        "band": POSITIVE,
        "radius": POSITIVE,
        "groups": NAMES,
    },
    ("name", "at", "axis", "band", "radius", "groups"),
)
ARM_PINCH = obj(
    {
        **COMMON,
        **REPORT,
        "body": NAME,
        "rings": array(RING, minItems=1, uniqueItems=True),
        "frames": nullable(FRAMES),
        "poses": POSES,
        "min_weight": UNIT,
        "thin": FRACTION,
        "min_ratio": nullable(FRACTION),
    },
    ("body", "rings"),
    **{"not": {"allOf": [has("poses"), has("frames")]}},
)
ARM = fields({"name": NAME, "bones": NAMES, "forearm": NAME, "wrist": NAME})
ALIASES = {"type": "object", "propertyNames": NAME, "additionalProperties": NAME}
ARM_OVERLAP = obj(
    {
        **COMMON,
        **REPORT,
        "body": NAME,
        "arms": array(ARM, 2, uniqueItems=True),
        "aliases": ALIASES,
        "all_groups": FLAG,
        "frames": nullable(FRAMES),
        "sleeve_until": FRACTION,
        "depth": NONNEGATIVE,
        "near": POSITIVE,
        "vote": FRACTION,
        "min_verts": COUNT,
        "min_depth_mm": NONNEGATIVE,
        "max_frames": nullable(INDEX),
    },
    ("body", "arms", "sleeve_until"),
)

SIDE = {**NAME, "pattern": r"\{side\}"}
BONES = obj(
    {
        "sides": array(NAME, 2, uniqueItems=True),
        "upper": SIDE,
        "forearm": SIDE,
        "hand": SIDE,
        "finger": {**SIDE, "allOf": [{"pattern": r"\{finger\}"}, {"pattern": r"\{part\}"}]},
        "fingers": {**NAMES, "minItems": 2},
        "parts": NAMES,
        "torso": nullable(array(NAME, uniqueItems=True)),
        "head": nullable(NAME),
    },
    ("sides", "upper", "forearm", "hand", "finger"),
)


def separate_hands(numbers, sizes, detour_sizes):
    """数値の範囲と必須寸法は separate_settings と共有する。"""
    settings = {}
    for key, (minimum, exclusive, maximum, integer) in numbers.items():
        bounds = {"exclusiveMinimum" if exclusive else "minimum": minimum}
        if maximum is not None:
            bounds["maximum"] = maximum
        settings[key] = {**(INTEGER if integer else NUMBER), **bounds}
    return obj(
        {
            **COMMON,
            **settings,
            "body": NAME,
            "bones": BONES,
            "aliases": ALIASES,
            "cuts": nullable(array(COUNT, uniqueItems=True)),
        },
        ("body", "bones", *sizes),
        **when(has("detour", COUNT), {"required": list(detour_sizes)}),
    )


def _targets(value):
    return {"type": "object", "minProperties": 1, "propertyNames": NAME, "additionalProperties": value}


SCREEN_POINT = {"anyOf": [VECTOR, obj({"point": NAME, "offset": VECTOR}, ("point",))]}
ON_SCREEN = obj(
    {
        **REPORT,
        "dance": obj({"frame0": NUMBER, "fps": POSITIVE}),
        "points": _targets(SCREEN_POINT),
        "frames": nullable(array(INTEGER, minItems=1)),
        "margin": {**NONNEGATIVE, "exclusiveMaximum": 0.5},
    },
    ("points",),
)
TARGET = obj(
    {
        "bone": NAME,
        "object": NAME,
        "at": NONNEGATIVE,
        "box": array(VECTOR, 2),
        "pick": {"enum": ["highest", "lowest", "nearest", "vertex"]},
        "index": INDEX,
        "near": VECTOR,
    },
    ("bone", "object", "pick"),
    allOf=[
        when(has("pick", {"const": "nearest"}), has("near")),
        when(has("pick", {"const": "vertex"}), has("index")),
    ],
)
BONE_OFFSET = obj(
    {**BLENDER, "bone_prefix": TEXT, "armature": nullable(TEXT), "frame": INTEGER, "targets": _targets(TARGET)},
    ("targets",),
)
