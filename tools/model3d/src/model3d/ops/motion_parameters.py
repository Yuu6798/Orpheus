"""モーションの下処理、編集、リグへの転写、揺れ、軌道の引数。"""

from .parameter_schema import (
    BLENDER,
    COUNT,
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
    nullable,
    obj,
    when,
)

_TILT = {**NUMBER, "minimum": -45, "maximum": 45}
PREPARE_KEYPOINTS = obj(
    {
        "format": {"const": "sam3d_body"},
        "depth_window": {**INTEGER, "minimum": 5, "not": {"multipleOf": 2}, "default": 11},
        "contact": {"enum": ["absolute", "relative"], "default": "absolute"},
        "spike": {**POSITIVE, "default": 0.03},
        "pitch_deg": nullable(_TILT),
        "torso_back_deg": _TILT,
        "step_split": nullable(POSITIVE),
        "contact_height": {**POSITIVE, "default": 0.05},
        "blend_frames": {**INDEX, "default": 4},
        "min_span_frames": {**COUNT, "default": 4},
    }
)


def edits(kinds, choices):
    """編集ごとに、既存の選択肢・既定値と同じ表を使う。"""
    rules = {
        "angle": {**NUMBER, "minimum": -180, "maximum": 180},
        "positive": POSITIVE,
        "number": NUMBER,
        "count": INDEX,
        "nonnegative": NONNEGATIVE,
        **{name: {"enum": list(options)} for name, options in choices.items()},
    }
    variants = []
    for kind, spec in kinds.items():
        props = {
            "kind": {"const": kind},
            "frames": array(
                INDEX, 2, uniqueItems=True, description="0 始まりの [開始, 終了)。終了コマは含めない。"
            ),
        }
        required = ["kind", "frames"]
        for key, (default, rule) in spec.items():
            props[key] = dict(rules[rule])
            if default is None:
                required.append(key)
            else:
                props[key]["default"] = default
        variants.append(obj(props, required))
    return fields({"edits": array({"oneOf": variants}, minItems=1)})


_RIG = {**BLENDER, "bone_prefix": {**TEXT, "default": "mixamorig:"}}
RETARGET = obj(
    {
        **_RIG,
        "foot_yaw": {"enum": ["toes", "heel"], "default": "toes"},
        "frames": {
            **TEXT,
            "pattern": r"^(?:\s*-?[0-9]+\s*(?:[:,]\s*-?[0-9]+\s*)*)?$",
            "description": "範囲 a:b[:step] または 0,5,9 などのコマ番号。",
        },
        "pitch0_deg": nullable(NUMBER),
        "fps": {**COUNT, "default": 30},
        "resolve": FLAG,
        "smooth_arms": FLAG,
        "check": FLAG,
    }
)
_SEGMENT = fields(
    {"clip": NAME, "out": array(COUNT, 2, description="1 始まりで先頭と末尾のコマを含む。"), "offset_s": NUMBER}
)
JOIN_CLIPS = obj(
    {
        **_RIG,
        "segments": array(
            _SEGMENT,
            minItems=1,
            prefixItems=[{"allOf": [_SEGMENT, {"properties": {"out": {"prefixItems": [{"const": 1}]}}}]}],
        ),
        "fps": nullable(POSITIVE),
        "align": {"enum": ["mean", "none"], "default": "mean"},
        "armature": TEXT,
    },
    ("segments",),
)
TWIST_SPLIT = obj({**_RIG, "frames": {**TEXT, "pattern": r"^(?:\s*-?[0-9]+\s*:\s*-?[0-9]+\s*)?$"}})
GROUND_FEET = obj(
    {
        **_RIG,
        "foot_objects": nullable(array(NAME, minItems=1)),
        "first_points_frame": nullable(INDEX),
        "smooth_sigma_frames": {**POSITIVE, "default": 1.5},
        "allow_sink_mm": {**NONNEGATIVE, "default": 3},
    }
)
PUSH_HANDS = obj(
    {
        **_RIG,
        "body_objects": nullable(array(NAME, minItems=1)),
        "passes": {**COUNT, "default": 2},
        "gap_mm": {**NONNEGATIVE, "default": 6},
        "reach_mm": {**POSITIVE, "default": 40},
        "cap_mm": {**POSITIVE, "default": 40},
    }
)
_CHAIN = {
    **BLENDER,
    "chains": NAMES,
    "colliders": array(fields({"from": NAME, "to": NAME, "radius_mm": POSITIVE})),
    "target": {"enum": ["rest", "animation"], "default": "rest"},
    "follow": array(fields({"bone": NAME, "height_m": NUMBER}), uniqueItems=True),
    "f_root_hz": POSITIVE,
    "f_tip_hz": POSITIVE,
    "damping": NONNEGATIVE,
    "substeps": {**COUNT, "default": 8},
    "settle_s": {**NONNEGATIVE, "default": 1},
}
_ANIMATION = when(has("target", {"const": "animation"}), {"properties": {"follow": {"maxItems": 0}}})
SPRING_BONES = obj(
    {
        **_CHAIN,
        "links": array(array(INDEX, 2, uniqueItems=True)),
        "bend": {**UNIT, "default": 0.12},
        "push": {**POSITIVE, "maximum": 1, "default": 0.3},
    },
    ("chains",),
    **_ANIMATION,
)
_THIGH = fields({"bone": NAME, "weight": UNIT, "from_height_m": NUMBER, "span_m": POSITIVE})
_FIT = obj(
    {
        "bones": array(NAME, minItems=2),
        "slices": array(array(UNIT, minItems=1), minItems=1),
        "objects": nullable(array(NAME, minItems=1)),
        "extend_first": FLAG,
    },
    ("bones", "slices"),
)
RIBBON_BONES = obj(
    {
        **_CHAIN,
        "thigh": nullable(_THIGH),
        "fitted": array(_FIT),
        "hips": {**NAME, "default": "mixamorig:Hips"},
        "fit_margin_mm": NONNEGATIVE,
        "gravity": NONNEGATIVE,
        "lane": UNIT,
        "over": NONNEGATIVE,
        "root_move_mm": NONNEGATIVE,
        "inelastic": UNIT,
        "interp": FLAG,
    },
    ("chains",),
    allOf=[_ANIMATION, when(has("thigh"), has("follow", {"minItems": 1}))],
)
SLEEVE_BONES = obj(
    {
        **BLENDER,
        "sleeves": array(fields({"bone": NAME, "follow": NAME}), minItems=1, uniqueItems=True),
        "ratio": {**UNIT, "default": 0.75},
        "f_hz": {**POSITIVE, "default": 4},
        "damping": {**NONNEGATIVE, "default": 0.45},
        "substeps": {**COUNT, "default": 8},
    },
    ("sleeves",),
)
_TERM = {
    "oneOf": [
        obj({"bone": NAME, "at": NUMBER, "weight": POSITIVE, "offset": VECTOR}, ("bone",)),
        obj({"point": NAME, "weight": POSITIVE}, ("point",)),
    ]
}
BONE_PATH = obj(
    {
        **_RIG,
        "bones": array(NAME, uniqueItems=True, description="points を使わない場合の既定は Hips と Head。"),
        "points": nullable(
            {
                "type": "object",
                "minProperties": 1,
                "propertyNames": NAME,
                "additionalProperties": array(_TERM, minItems=1),
            }
        ),
        "armature": nullable(NAME),
        "frame_range": nullable(array(INTEGER, 2)),
    },
    **when({"not": has("points")}, {"properties": {"bones": {"minItems": 1}}}),
)
