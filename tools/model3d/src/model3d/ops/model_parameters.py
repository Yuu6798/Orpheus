"""体格、骨、材質、顔の各設定。メッシュ内の名前と値の順序は実行時に確認する。"""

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
    POINT,
    POSITIVE,
    UNIT,
    array,
    fields,
    has,
    items,
    nullable,
    obj,
    view,
    when,
)

_COMMON = {**EXTENSIONS, "armature": nullable(NAME)}
_CHECK = {**_COMMON, "report_only": FLAG, "strict": FLAG}
_FACTOR = {**POSITIVE, "maximum": 1}
_INTERVAL = {**POSITIVE, "exclusiveMaximum": 1}
_NONEMPTY = {"type": "array", "minItems": 1}
_TABLE = array(items(NUMBER, POSITIVE), minItems=1, description="高さと倍率の組。高さが増える順。")
_SECTION = {"band": POSITIVE, "half_width": POSITIVE, "min_points": COUNT}
_LIMB = fields(
    {
        "bones": NAMES,
        "profile": array(items(UNIT, POSITIVE), minItems=1, description="骨に沿った位置（0〜1）と倍率の組。"),
    }
)
_TORSO = obj(
    {
        "bones": NAMES,
        "width": nullable(_TABLE),
        "depth": nullable(_TABLE),
        "levels": items(NUMBER, NUMBER, POSITIVE),
        "step": POSITIVE,
        **_SECTION,
    },
    ("bones",),
)
_BANDS = obj({"bones": NAMES, "factor": POSITIVE, "max_verts": COUNT, "share": UNIT}, ("bones",))
_SHIFT = obj(
    {
        "pairs": array(array(NAME, 2, uniqueItems=True), minItems=1),
        "shift": NUMBER,
        "seam_inside": NONNEGATIVE,
        "seam_gap": NONNEGATIVE,
        "keep_from": UNIT,
        "stretch_from": UNIT,
        "weight_from": UNIT,
        "weight_span": POSITIVE,
    },
    ("pairs", "shift"),
)
_TORSO_CHANGE = has("torso", {"type": "object", "anyOf": [has("width"), has("depth")]})
BODY_SHAPE = obj(
    {
        **_COMMON,
        "body": NAME,
        "limbs": array(_LIMB),
        "torso": nullable(_TORSO),
        "bands": nullable(_BANDS),
        "band_shift": nullable(_SHIFT),
        "follow_torso": array(NAME, uniqueItems=True),
    },
    ("body",),
    anyOf=[has("limbs", _NONEMPTY), _TORSO_CHANGE, has("band_shift")],
    allOf=[
        when(has("bands"), has("limbs", _NONEMPTY)),
        when(has("band_shift"), has("bands")),
        when(has("follow_torso", _NONEMPTY), _TORSO_CHANGE),
    ],
)
BODY_SIZE = obj(
    {
        **_CHECK,
        "body": NAME,
        "limbs": array(obj({"bone": NAME, "at": array(UNIT, minItems=1), "groups": NAMES}, ("bone", "at"))),
        "torso": nullable(
            obj({"groups": NAMES, "heights": array(NUMBER, minItems=1), **_SECTION}, ("groups", "heights"))
        ),
        "window": POSITIVE,
        "min_points": {**INTEGER, "minimum": 3},
    },
    ("body",),
    anyOf=[has("limbs", _NONEMPTY), has("torso")],
)
_ROLL = obj(
    {
        "name": NAME,
        "from": NAME,
        "start": {**_INTERVAL, "default": 0.5},
        "euler_order": {"enum": ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"], "default": "ZYX"},
        "influence": UNIT,
    },
    ("name", "from"),
)
_ROOTS = obj({"names": NAMES, "prefixes": NAMES, "index": INDEX}, oneOf=[has("names"), has("prefixes")])
_BONE = obj(
    {
        "bone": NAME,
        "aim": NAME,
        "name": NAME,
        "roll": nullable(_ROLL),
        "segments": {"oneOf": [{**INTEGER, "minimum": 2}, array(_INTERVAL, minItems=1, uniqueItems=True)]},
        "spring_roots": _ROOTS,
    },
    ("bone",),
)
TWIST_BONES = obj(
    {
        **_COMMON,
        "bones": array(_BONE, minItems=1),
        "meshes": nullable(NAMES),
        "constraint_mode": {"enum": ["aim", "parented_roll"], "default": "aim"},
        "rigid_max_verts": INDEX,
        "rigid_share": UNIT,
        "min_weight": nullable(NONNEGATIVE),
        "max_influences": nullable(COUNT),
    },
    ("bones",),
    **when(
        {"not": has("constraint_mode", {"const": "parented_roll"})},
        {"properties": {"bones": {"items": {"required": ["aim"]}}}},
    ),
)
TWIST = obj(
    {
        **_CHECK,
        "bones": NAMES,
        "frames": nullable(array(INTEGER, 2)),
        "over_deg": array(NONNEGATIVE, minItems=1, default=[60, 90]),
        "top": {**COUNT, "default": 8},
        "max_twist_deg": nullable(NONNEGATIVE),
    },
    ("bones",),
)
REMOVE_PARTS = obj({**EXTENSIONS, "objects": NAMES}, ("objects",))

_BOX = obj(
    {axis: array(nullable(NUMBER), 2) for axis in "xyz"},
    minProperties=1,
    description="軸ごとの区間。端がない側には null。",
)
_REGION = obj(
    {"box": _BOX, "material": NAME, "mirror_x": FLAG, "island_vertices": array(COUNT, 2), "island_box": _BOX},
    minProperties=1,
    dependentRequired={"island_box": ["island_vertices"]},
)
_SELECT = {
    "oneOf": [
        fields({"mode": {"const": "all"}}),
        fields({"mode": {"const": "dark"}, "value": UNIT, "softness": _FACTOR}),
        fields({"mode": {"const": "grey"}, "value": UNIT, "softness": _FACTOR, "max_saturation": UNIT}),
    ]
}
_PADDING = {**INDEX, "maximum": 64}
_PAINT = obj({"rgb": array(UNIT, 3), "keep": UNIT, "pad": _PADDING, "clean": _PADDING, "select": _SELECT}, ("rgb",))
_GAIN = {"gain": array(NONNEGATIVE, 3), "dark_below": nullable(UNIT), "feather": POSITIVE, "margin": NONNEGATIVE}
RECOLOR_PART = obj(
    {**EXTENSIONS, "object": NAME, "image": nullable(NAME), "region": _REGION, "paint": _PAINT, **_GAIN},
    ("object",),
    **when(
        has("paint"),
        {"required": ["region"], "not": {"anyOf": [{"required": [k]} for k in _GAIN]}},
        {"required": ["gain"]},
    ),
)
_RULE = obj(
    {
        "image": NAME,
        "hue_range_deg": POINT,
        "soft": POSITIVE,
        "min_saturation": NONNEGATIVE,
        "hue_shift": NUMBER,
        "sat_scale": NONNEGATIVE,
        "value_gamma": POSITIVE,
        "value_scale": NONNEGATIVE,
    },
    ("image", "hue_range_deg"),
    patternProperties={"^_": {}},
)
RECOLOR = obj({**EXTENSIONS, "rules": array(_RULE, minItems=1)}, ("rules",))
_SKIN = fields(
    {"hue_deg": array({**NONNEGATIVE, "maximum": 360}, 2), "saturation": array(UNIT, 2), "value_min": UNIT}
)
_BASE = {"body": NAME, "image": NAME, "skin": _SKIN, "paint_margin_px": NONNEGATIVE}
SMOOTH_SKIN = obj(
    {
        **EXTENSIONS,
        **_BASE,
        "seed_z": POINT,
        "z_range": POINT,
        "z_soft": POSITIVE,
        "x_min": NONNEGATIVE,
        "x_max": NONNEGATIVE,
        "x_soft": POSITIVE,
        "facing": array(UNIT, 2),
        "color_iterations": INDEX,
        "shape": nullable(
            obj(
                {
                    "iterations": INDEX,
                    "factor": _FACTOR,
                    "inflate": {**NUMBER, "maximum": 0},
                    "z_max": nullable(NUMBER),
                    "z_soft": POSITIVE,
                }
            )
        ),
    },
    ("body", "image", "skin", "seed_z", "z_range", "x_min", "x_max", "facing"),
)
_TONE = obj(
    {
        "flat": _FACTOR,
        "bins": COUNT,
        "min_vertices": COUNT,
        "percentile": {**NONNEGATIVE, "maximum": 100},
        "light_bins": COUNT,
    },
    ("flat", "bins", "min_vertices", "light_bins"),
)
CLEAN_SKIN = obj(
    {
        **_COMMON,
        **_BASE,
        "island_groups": NAMES,
        "island_min": COUNT,
        "region_groups": NAMES,
        "tone": nullable(_TONE),
        "neighbours": nullable(fields({"radius": POSITIVE})),
        "fill_iterations": INDEX,
        "smooth_iterations": INDEX,
        "smooth_factor": _FACTOR,
    },
    ("body", "image", "skin", "island_groups", "region_groups"),
)
SPLIT_MATERIAL = obj(
    {
        **EXTENSIONS,
        "object": NAME,
        "material": NAME,
        "source_slot": INDEX,
        "image": nullable(NAME),
        "region": _BOX,
        "color": nullable(
            obj({"rgb_min": array(UNIT, 3), "red_at_least_blue": FLAG, "red_at_least_green": FLAG}, ("rgb_min",))
        ),
        "boxes": nullable(array(_BOX, minItems=1)),
    },
    ("object", "material", "region"),
    anyOf=[has("color"), has("boxes")],
    **when(has("image"), has("color")),
)
FACE_SHAPE = obj(
    {
        **EXTENSIONS,
        "head": NAME,
        "view": view("-Y"),
        "lift": array(obj({"vy": NUMBER, "up": NUMBER, "name": NAME}, ("vy", "up")), minItems=1),
        "smooth": {**POSITIVE, "default": 10},
        "depth": fields({"front": NUMBER, "back": NUMBER}),
        "narrow": {**NONNEGATIVE, "maximum": 0.5, "default": 0},
    },
    ("head", "view", "lift", "depth"),
)
CLOSED_EYE_KEY = obj(
    {
        **EXTENSIONS,
        "head": NAME,
        "key": {**NAME, "default": "eyes_closed"},
        "eye_x": array(NONNEGATIVE, 2, uniqueItems=True),
        "eye_z": array(NUMBER, 2, uniqueItems=True),
        "front_y": NUMBER,
        "eyeball": nullable(obj({"min_verts": COUNT, "min_height": NONNEGATIVE})),
        "rim_min_verts": {**INTEGER, "minimum": 3},
        "membrane": NONNEGATIVE,
        "tuck": NONNEGATIVE,
    },
    ("head", "eye_x", "eye_z", "front_y"),
)
