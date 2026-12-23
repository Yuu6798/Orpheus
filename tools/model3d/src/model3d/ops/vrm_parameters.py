"""VRM のセットアップ、揺れ、表情、材質、出力と検査。対象の実在は実行時に検証する。"""

from .parameter_schema import (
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
    array,
    has,
    nullable,
    obj,
    when,
)

NONBLANK = {**NAME, "pattern": r"\S"}
CSV_NAMES = array({**NONBLANK, "not": {"pattern": ","}}, uniqueItems=True)
RIG = {**EXTENSIONS, "armature": TEXT}
MOTION_RIG = obj({**RIG, "bone_prefix": TEXT, "skip_meshes": CSV_NAMES})
APPLY_MOTION = obj({**RIG, "fps": nullable(POSITIVE), "source_armature": nullable(NAME)})
# joined の入力から cuts を受け取ることもできる。
BAKE_SPRINGS = obj(
    {
        **RIG,
        "settle_s": NONNEGATIVE,
        "rate": POSITIVE,
        "no_spring": CSV_NAMES,
        "cuts": nullable(array(COUNT, uniqueItems=True)),
        "cut_settle_s": NONNEGATIVE,
        "carry": array(array(COUNT, 2, description="両端を含むコマ区間。最初のコマは 1。")),
        "carry_bone": TEXT,
        "carry_skip": CSV_NAMES,
        "resume_from": {**INTEGER, "description": "入力 resume の、このコマの状態から先を計算し直す。省くと残した最後のコマから。"},
    },
    **when({"anyOf": [has("carry_bone", NAME), has("carry_skip", {"minItems": 1})]}, has("carry", {"minItems": 1})),
)

WRITE_SPRINGS = obj(
    {
        **RIG,
        "release_walls": {"enum": ["refuse", "base", "released"], "default": "refuse"},
        "plane_fallback": {"enum": ["none", "sphere"], "default": "none"},
        "compare": {**FLAG, "default": True},
        "settle_s": NONNEGATIVE,
        "rate": POSITIVE,
        "cuts": array(COUNT, uniqueItems=True),
    },
)

AXES = {"enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]}
CHAINS = array(NAMES, uniqueItems=True)


def _separate_axes():
    # 省略時は左が +X、背中が -Z。同じ軸の正負を入れ替えても直交しない。
    rules = []
    for axis in "XYZ":
        matches = {"enum": ["+" + axis, "-" + axis]}
        left = has("left_axis", matches)
        back = has("back_axis", matches)
        if axis == "X":
            left = {"properties": left["properties"]}
        if axis == "Z":
            back = {"properties": back["properties"]}
        rules.append({"not": {"allOf": [left, back]}})
    return rules


DRAPE_SLEEVES = obj(
    {
        **RIG,
        "chest": NAME,
        "head": NAME,
        "left": CHAINS,
        "right": CHAINS,
        "frames": nullable(array(INTEGER, 2)),
        "left_axis": {**AXES, "default": "+X"},
        "back_axis": {**AXES, "default": "-Z"},
        "height_m": POSITIVE,
        "distance_m": POSITIVE,
        "strength": UNIT,
        "smooth_s": NONNEGATIVE,
        "lead_s": NONNEGATIVE,
        "max_angle_deg": {**POSITIVE, "maximum": 180},
    },
    ("chest", "head"),
    anyOf=[has(k, {"minItems": 1}) for k in ("left", "right")],
    allOf=_separate_axes(),
)

PRESETS = (
    "happy",
    "angry",
    "sad",
    "relaxed",
    "surprised",
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
    "blink",
    "blinkLeft",
    "blinkRight",
    "lookUp",
    "lookDown",
    "lookLeft",
    "lookRight",
    "neutral",
)
WEIGHTS = {"type": "object", "propertyNames": NAME, "additionalProperties": UNIT}
EXPRESSIONS = obj(
    {**RIG, "object": NAME, "binds": obj({k: WEIGHTS for k in PRESETS}, minProperties=1)}, ("object", "binds")
)


def _mapping(value):
    return {"type": "object", "propertyNames": NONBLANK, "additionalProperties": value}


TARGETS = has("materials", {"minItems": 1})
MATERIALS_MTOON = obj(
    {
        **EXTENSIONS,
        "materials": CSV_NAMES,
        "alpha_modes": _mapping({"enum": ["OPAQUE", "MASK", "BLEND"]}),
        "merge_materials": _mapping(NONBLANK),
        "merge_images": _mapping(NONBLANK),
        "shade_from_base": FLAG,
        "reference_material": nullable(NONBLANK),
        "base_color_factors": _mapping(array(UNIT, 4)),
        "shade_color_factors": _mapping(array(UNIT, 3)),
    },
    anyOf=[TARGETS, *(has(k, {"minProperties": 1}) for k in ("alpha_modes", "merge_materials", "merge_images"))],
    **when(
        {
            "anyOf": [
                has("reference_material"),
                has("shade_from_base", {"const": True}),
                has("base_color_factors", {"minProperties": 1}),
                has("shade_color_factors", {"minProperties": 1}),
            ]
        },
        TARGETS,
    ),
)
EXPORT = obj({**RIG, "strict": FLAG, "jpeg_quality": {**INDEX, "maximum": 100}})

REPORT = {"strict": FLAG, "report_only": FLAG}
VRM = obj(REPORT)
VRM_ROLL = obj(
    {
        **REPORT,
        "twists_deg": array({**NUMBER, "exclusiveMinimum": -180, "exclusiveMaximum": 180}, minItems=1),
        "swings_deg": array({**NONNEGATIVE, "exclusiveMaximum": 180}, minItems=1),
        "tolerance_deg": NONNEGATIVE,
    }
)

GROUPS = array(NONBLANK, minItems=1, uniqueItems=True)
CHAIN = obj(
    {
        "object": NONBLANK,
        "bones": {**GROUPS, "minItems": 3, "maxItems": 3},
        "groups": GROUPS,
        "direction": {"enum": [-1, 1]},
        "outward_ratio": {**NUMBER, "minimum": -1, "maximum": 1},
    },
    ("object", "bones"),
)
COLLIDER = obj({"object": NONBLANK, "groups": GROUPS}, ("object",))
ANGLE = {**NUMBER, "minimum": 1, "maximum": 90}
AVOID_HAIR_ARM = obj(
    {
        **RIG,
        "chains": array(CHAIN, minItems=1, uniqueItems=True),
        "colliders": array(COLLIDER, minItems=1, uniqueItems=True),
        "min_weight": {**NONNEGATIVE, "maximum": 0.99},
        "sample_step": {**COUNT, "maximum": 120},
        "extra_frames": array(INTEGER),
        "angle_step_deg": ANGLE,
        "max_angle_deg": ANGLE,
        "envelope_frames": {**INDEX, "maximum": 120},
        "smooth_sigma_frames": {**NONNEGATIVE, "maximum": 120},
        "outline_modifiers": _mapping(GROUPS),
    },
    ("chains", "colliders"),
)
ROLES = (
    "left_shoulder",
    "right_shoulder",
    "left_upper_arm",
    "right_upper_arm",
    "left_lower_arm",
    "right_lower_arm",
    "upper_chest",
    "neck",
)
HAIR_COLLIDERS = obj(
    {
        **RIG,
        "hair_prefix": NONBLANK,
        "back_prefix": NONBLANK,
        "back_shield": {"enum": ["back", "all", "off"]},
        "radius_scale": {**NUMBER, "minimum": 0.1, "maximum": 4},
        "bones": obj({key: NONBLANK for key in ROLES}),
    }
)
