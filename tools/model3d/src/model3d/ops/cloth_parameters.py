"""布のゆれ、重なり、押し出し。寸法を要する箇所では既定の体格を仮定しない。"""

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
    fields,
    has,
    nullable,
    obj,
    when,
)

_COMMON = {**EXTENSIONS, "armature": nullable(NAME)}
_CHECK = {
    **_COMMON,
    "strict": FLAG,
    "report_only": FLAG,
    "frames": nullable(array(INTEGER, 2, description="最初と最後のコマを含む。")),
}
_LIMIT = {**_CHECK, "min_verts": {**COUNT, "default": 3}, "max_frames": nullable(INDEX)}
_FRACTION = {**POSITIVE, "maximum": 1}


def skirt(numbers, flags, floors):
    """skirt_settings と同じ表から数値の下限と型を取る。"""
    props = {
        **_COMMON,
        "body": NAME,
        "skirt": NAME,
        "more_skirts": {**NAMES, "description": "同じ筒に付いて行かせる、ほかの裾のメッシュ（裏地・飾りの段など）。"},
        "hips_bone": NAME,
        "leg_groups": NAMES,
        "end": INDEX,
        "bake": FLAG,
        "floor": {"enum": list(floors)},
        "extra_cuts_deg": array(NUMBER),
        "front_zone_deg": array({**NONNEGATIVE, "maximum": 360}, 2, uniqueItems=True),
        **{name: FLAG for name in flags},
    }
    for key, (minimum, exclusive, integer) in numbers.items():
        rule = dict(INTEGER if integer else NUMBER)
        if minimum is not None:
            rule["exclusiveMinimum" if exclusive else "minimum"] = minimum
        if key in ("inner_percentile", "collider_ratio", "smooth_factor"):
            rule["maximum"] = 100 if key == "inner_percentile" else 1
        props[key] = rule
    return obj(props, ("skirt", "body", "hips_bone", "leg_groups"))


SMOOTH = obj(
    {
        **_COMMON,
        "proxy": {**NAME, "default": "skirt_proxy"},
        "detail": nullable(NAME),
        "bone": {**NAME, "default": "Hips"},
        "bone_prefix": TEXT,
        "sigma": {**POSITIVE, "default": 1.2},
        "detail_sigma": {**NONNEGATIVE, "default": 0.8},
        "median": {
            **COUNT,
            "not": {"multipleOf": 2},
            "default": 3,
            "description": "中央値を取る窓の幅（正の奇数）。",
        },
    },
    **when(has("detail_sigma", {"const": 0}), {"not": has("detail")}, has("detail")),
)
_CLOTHS = array(
    fields(
        {
            "mesh": NAME,
            "offsets": array(
                POSITIVE, minItems=1, maxItems=2, description="押し出す距離（m）。[外] または [内, 外]。"
            ),
        }
    ),
    minItems=1,
)
_PUSH = {**_COMMON, "axis_bone": NAME, "layer_gap": POSITIVE, "patch_group": NAME}
LINING_GAP = obj(
    {
        **_PUSH,
        "lining_gap": {**POSITIVE, "description": "裏地を表から離す距離（m）。"},
        "cloths": {**_CLOTHS, "contains": has("offsets", {"minItems": 2})},
    },
    ("axis_bone", "cloths", "lining_gap"),
)
PUSHOUT = obj(
    {
        **_PUSH,
        "cloths": _CLOTHS,
        "body": NAME,
        "report_bones": nullable(NAMES),
        "pelvis": fields({"bones": NAMES, "centre": NAME, "follow": NAMES}),
        "thighs": array(fields({"name": NAME, "upper": NAME, "lower": NAME, "bones": NAMES}), minItems=1),
        "patch_inset": NONNEGATIVE,
        "attached_depth": NONNEGATIVE,
        "proxy_prefix": NAME,
        "group": NAME,
        "modifier": NAME,
    },
    ("axis_bone", "cloths", "body", "pelvis", "thighs"),
)
FOLLOW = obj(
    {
        **_COMMON,
        "follower": NAME,
        "leader": NAME,
        "axis_bone": NAME,
        "k": {**COUNT, "default": 6},
        "max_influences": {**COUNT, "default": 4},
        "layer_gap": {**POSITIVE, "default": 0.015},
        "include_groups": NAMES,
        "exclude_groups": NAMES,
    },
    ("follower", "leader", "axis_bone"),
)
SMOOTH_WEIGHTS = obj(
    {
        **_COMMON,
        "armature": NAME,
        "mesh": NAME,
        "groups": NAMES,
        "iterations": {**COUNT, "default": 16},
        "alpha": {**_FRACTION, "default": 0.5},
    },
    ("mesh", "groups"),
)
CLOTH_OVER = obj(
    {
        **_LIMIT,
        "over": NAME,
        "under": NAME,
        "axis_bone": NAME,
        "patch_group": nullable(NAME),
        "depth": {**POSITIVE, "default": 0.06},
        "tol": {**NONNEGATIVE, "default": 0.001},
        "max_mean_verts": nullable(NONNEGATIVE),
    },
    ("over", "under", "axis_bone"),
)
PATCH_LINING = obj(
    {
        **_COMMON,
        "object": NAME,
        "axis_bone": NAME,
        "lining_color": fields({"channel": {"enum": ["r", "g", "b"]}, "min": UNIT, "ratio": UNIT}),
        "image": nullable(NAME),
        "group": nullable(NAME),
        "offset": {**POSITIVE, "default": 0.002},
        "min_dark": {**_FRACTION, "default": 0.1},
        "samples": {**COUNT, "default": 30},
        "view_spread": {**NONNEGATIVE, "default": 0.4},
        "keep_outside_visible": FLAG,
        "cover_reach": {**POSITIVE, "default": 0.25},
        "cover_objects": array(NAME, uniqueItems=True),
    },
    ("object", "axis_bone", "lining_color"),
)
CLOTH_LAYERS = obj(
    {
        **_LIMIT,
        "objects": NAMES,
        "axis_bone": NAME,
        "tol": {**NONNEGATIVE, "default": 0.0005},
        "max_gap": {**POSITIVE, "default": 0.015},
        **{key: nullable(NAME) for key in ("without", "pair_from", "pair_to", "patch_group", "body")},
        "only_innermost": FLAG,
        "patches": {"enum": ["ignore", "only"], "default": "ignore"},
        "rest_unlayered": {"enum": ["layer0", "separate"], "default": "layer0"},
    },
    ("objects", "axis_bone"),
)


def cuff(numbers, names, sizes):
    props = {
        **_COMMON,
        "body": NAME,
        "arms": array(fields({"name": NAME, "forearm": NAME, "hand": NAME, "palm_end": NAME}), 2, uniqueItems=True),
        "aliases": {"type": "object", "propertyNames": NAME, "additionalProperties": NAME},
        **{
            k: {**NAME, "pattern": r"\{arm\}", "description": "腕ごとの名前に置き換える {arm} を含める。"}
            for k in names
        },
    }
    for key, (minimum, exclusive, maximum, integer) in numbers.items():
        rule = dict(INTEGER if integer else NUMBER)
        rule["exclusiveMinimum" if exclusive else "minimum"] = minimum
        if maximum is not None:
            rule["maximum"] = maximum
        props[key] = rule
    return obj(props, ("body", "arms", *sizes))


PUSHOUT_MOVES = obj(
    {
        **_CHECK,
        "checks": array(fields({"mesh": NAME, "prefix": NAME, "limit_mm": POSITIVE}), minItems=1, uniqueItems=True),
        "step": {**COUNT, "default": 1},
        "space": {"enum": ["local", "world"], "default": "local"},
    },
    ("checks",),
)
