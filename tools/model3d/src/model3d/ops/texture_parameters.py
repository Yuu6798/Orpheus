"""テクスチャ工程の設定。範囲の順、画像の大きさ、参照先の有無は実行時にも調べる。"""

from .parameter_schema import (
    BLENDER,
    COUNT,
    EXTENSIONS,
    FLAG,
    IMAGE_SIZE,
    INDEX,
    INTEGER,
    NAME,
    NONNEGATIVE,
    NUMBER,
    POINT,
    POSITIVE,
    RGB,
    TEXT,
    UNIT,
    VECTOR,
    array,
    fields,
    free_view,
    has,
    items,
    nullable,
    obj,
    when,
)

_VIEW = free_view()
CYLINDER_MAP = obj(
    {
        "origin": VECTOR,
        "axis": VECTOR,
        "zero_direction": VECTOR,
        "quarter_direction": VECTOR,
        "interval_m": {**POINT, "description": "軸方向の始点と終点（m）。"},
        "radius_m": POSITIVE,
        "resolution": array({**INTEGER, "minimum": 2, "maximum": 4096}, 2),
        "profile_stride": {**COUNT, "default": 8},
    },
    ("origin", "axis", "zero_direction", "quarter_direction", "interval_m", "radius_m", "resolution"),
)
EXTRACT_GLB = obj(
    {
        "slot": {
            "enum": ["baseColor", "metallicRoughness", "normal", "occlusion", "emissive"],
            "default": "baseColor",
        },
        "material": {"anyOf": [NAME, INDEX, {"type": "null"}], "description": "材質の名前か 0 始まりの番号。"},
        "decode": {**FLAG, "default": False, "description": "画像の形式を変える場合は true。"},
    }
)
APPLY_TO_BLEND = obj(
    {
        **BLENDER,
        "match": {**NAME, "pattern": r"\S", "description": "差し替える画像の名前かファイル名。"},
        "image_name": NAME,
        "min_replacements": {**COUNT, "default": 1},
        "preserve_image_datablocks": {**FLAG, "default": False},
    },
    ("match",),
    **when(has("preserve_image_datablocks", {"const": True}), {"not": {"required": ["image_name"]}}),
)
EYE_EMISSIVE_MASK = obj(
    {
        **EXTENSIONS,
        "material": NAME,
        "iris_box": array(UNIT, 4, description="左上原点で正規化した瞳の枠 [x0,y0,x1,y1]。"),
        "luminance": array(UNIT, 2, default=[0.24, 0.54]),
        "sclera": {**UNIT, "default": 0.08},
        "emissive_factor": array(UNIT, 3, default=[1, 1, 1]),
    },
    ("material", "iris_box"),
)
RENDER_VIEW = obj({"view": _VIEW, "background": {**VECTOR, "default": [245, 245, 245]}}, ("view",))
_SHAPE = obj(
    {
        "value": {**NONNEGATIVE, "maximum": 255, "default": 255},
        "polygon": array(POINT, minItems=3),
        "ellipse": items(NUMBER, NUMBER, POSITIVE, POSITIVE, description="中心 x, y と半径 rx, ry（画素）。"),
        "angle": {**NUMBER, "default": 0, "description": "楕円を時計回りに回す角度（度）。"},
    },
    oneOf=[{"required": ["polygon"]}, {"required": ["ellipse"]}],
)
DRAW_MASK = obj(
    {
        "size": {
            **nullable(IMAGE_SIZE),
            "description": "幅と高さ（画素）。入力 like から大きさを取るときは省略可。",
        },
        "shapes": array(_SHAPE, minItems=1),
        "feather": {**NONNEGATIVE, "default": 0},
    },
    ("shapes",),
)
VIEW_PARTS = obj(
    {
        "view": _VIEW,
        "parts": nullable(array(TEXT, minItems=1)),
        "margin": {**NONNEGATIVE, "default": 2},
        "background": {**NONNEGATIVE, "default": 245},
    },
    ("view",),
)
_ELLIPSE = obj(
    {"center": POINT, "radius": array(POSITIVE, 2), "name": TEXT, "inner": {**NONNEGATIVE, "exclusiveMaximum": 1}},
    ("center", "radius"),
)
_BOXES = array(array(INTEGER, 4), minItems=1)
_ALIGNMENT = obj(
    {
        "kind": {"enum": ["similarity", "affine"], "default": "similarity"},
        "model": array(POINT, minItems=2),
        "reference": array(POINT, minItems=2),
    },
    ("model", "reference"),
    **when(
        has("kind", {"const": "affine"}), {"properties": {key: {"minItems": 3} for key in ("model", "reference")}}
    ),
)
PROJECT_REFERENCE = obj(
    {
        "view": _VIEW,
        "alignment": _ALIGNMENT,
        "min_facing": {**NUMBER, "minimum": -1, "default": 0.2},
        "facing_ramp": {**POSITIVE, "default": 0.3},
        "depth_tolerance": {**NONNEGATIVE, "default": 0.002},
        "expand": {**NONNEGATIVE, "default": 1},
        "max_stretch": {**NUMBER, "minimum": 1, "default": 8},
        "visibility": {**FLAG, "default": True},
        "occlusion_part": nullable(NAME),
        "two_sided_depth": nullable(NUMBER),
        "review_note": nullable({**TEXT, "pattern": r"\S"}),
        "core": nullable(_ELLIPSE),
        "regions": nullable(array(_ELLIPSE, minItems=1)),
        "prefilter": nullable({"anyOf": [NONNEGATIVE, {"const": "auto"}]}),
        "color_match": nullable(fields({"model": _BOXES, "reference": _BOXES})),
    },
    ("view", "alignment"),
    **when(has("visibility", {"const": False}), {"not": has("occlusion_part")}),
)

_STROKE = obj(
    {
        "name": TEXT,
        "points": array(POINT, minItems=2),
        "curve": {**FLAG, "default": False},
        "samples": {**INTEGER, "minimum": 2, "default": 120},
        "span": nullable(array(UNIT, 2)),
        "color": nullable(RGB),
        "widths": {
            "oneOf": [
                fields({"ends": NONNEGATIVE, "middle": NONNEGATIVE}),
                array(items(UNIT, NONNEGATIVE), minItems=1),
            ]
        },
    },
    ("points", "widths"),
    **when(has("curve", {"const": True}), {"properties": {"points": {"minItems": 3, "maxItems": 3}}}),
)
_SKIN = obj(
    {
        "boxes": array(array(NUMBER, 4), minItems=1),
        "exclude_boxes": nullable(array(array(NUMBER, 4), minItems=1)),
        "skin": obj(
            {"rgb_min": RGB, "red_minus_green_below": nullable(NUMBER), "red_at_least_blue": FLAG}, ("rgb_min",)
        ),
        "sigmas": array(POSITIVE, minItems=1),
        "gain": POSITIVE,
        "feather": POSITIVE,
        "soften": POSITIVE,
        "keep_dark_below": nullable(NONNEGATIVE),
        "exclude_all": FLAG,
        "exclude": NONNEGATIVE,
        "grow": NONNEGATIVE,
    },
    ("boxes", "skin", "sigmas", "exclude", "grow"),
)
_ERASE = {"anyOf": [has("erase_rows"), has("erase_columns")]}
CLOSED_EYE_LINE = obj(
    {
        "eyes": nullable(
            array(
                array(NUMBER, 2, uniqueItems=True), minItems=1, description="目ごとの目頭と目尻の x 座標（画素）。"
            )
        ),
        "end_y": nullable(NUMBER),
        "strokes": nullable(array(_STROKE, minItems=1)),
        "skin_fill": nullable(_SKIN),
        "erase_rows": nullable(POINT),
        "erase_columns": nullable(POINT),
        "sag": nullable(NUMBER),
        "outer_bias": {**NUMBER, "exclusiveMinimum": -1, "exclusiveMaximum": 1},
        "supersample": {**COUNT, "maximum": 8},
        "close_px": COUNT,
        "color": RGB,
        **{key: nullable(POSITIVE) for key in ("thickness", "close_blur", "band_blur", "base_width")},
        "wing": obj({"angle_deg": NUMBER, "length": NONNEGATIVE, "width": NONNEGATIVE}),
        "lashes": obj(
            {"at": array(NONNEGATIVE), "length": array(NONNEGATIVE), "lean_deg": NUMBER, "width": NONNEGATIVE}
        ),
    },
    anyOf=[has("eyes"), has("strokes")],
    allOf=[
        when(has("eyes"), has("end_y"), {"not": has("end_y")}),
        when(
            has("skin_fill"),
            {"not": _ERASE},
            when({"anyOf": [has("eyes"), _ERASE]}, {"allOf": [has("erase_rows"), has("erase_columns")]}),
        ),
    ],
)
_OPEN = has("open", POSITIVE)
WARP_MOUTH = obj(
    {
        "window": array(INDEX, 4, description="元の口を探す [x0,y0,x1,y1]（画素）。"),
        "line": obj(
            {"red_minus_green_above": NUMBER, "red_above": nullable(NUMBER), "green_below": nullable(NUMBER)},
            ("red_minus_green_above",),
        ),
        "lips": fields(
            {key: NONNEGATIVE for key in ("above", "below", "upper_keep", "lower_keep")},
            description="口の線から測った唇の高さ（画素）。",
        ),
        "jaw": nullable(
            obj(
                {
                    "green_below": NONNEGATIVE,
                    "start_below_line": NONNEGATIVE,
                    "keep_above": NONNEGATIVE,
                    "mask_above": NONNEGATIVE,
                    "blur": POSITIVE,
                    "mask_fade": POSITIVE,
                    "erode": NONNEGATIVE,
                },
                ("green_below", "start_below_line", "keep_above", "mask_above"),
            )
        ),
        "scale": {**POSITIVE, "default": 1},
        "scale_x": {**POSITIVE, "default": 1},
        "open": {**NONNEGATIVE, "default": 0},
        "level_tilt": {**FLAG, "default": True},
        "tilt_after_stretch": {**FLAG, "default": False},
        "bulge": {**POSITIVE, "default": 2},
        "corner_lift": NUMBER,
        "corner_mark": nullable(NONNEGATIVE),
        "upper_arch": NUMBER,
        "upper_sag": NUMBER,
        "inside_color": nullable(RGB),
        "tongue_color": nullable(RGB),
    },
    ("window", "line", "lips"),
    allOf=[
        when(_OPEN, {"allOf": [has("inside_color"), has("tongue_color")]}),
        when(
            {
                "anyOf": [
                    _OPEN,
                    has("upper_arch", {"not": {"const": 0}}),
                    has("corner_lift", {"exclusiveMaximum": 0}),
                ]
            },
            has("corner_mark"),
        ),
    ],
)
_COLOR = {"anyOf": [NAME, RGB], "description": "採色名、または各 0〜255 の [R,G,B]。"}
_DIM = {**INTEGER, "minimum": 2, "maximum": 2048}


def _layer(kind, extra, required=()):
    return obj(
        {"kind": {"const": kind}, "color": _COLOR, "edge": POINT, "strength": UNIT, "color_scale": UNIT, **extra},
        ("kind", "color", "edge", *required),
    )


_LAYER = {
    "oneOf": [
        _layer("band", {"curvature": NUMBER}),
        _layer("ring", {}),
        _layer("arc", {"radius": NONNEGATIVE, "width": POSITIVE}, ("radius", "width")),
        _layer("ellipse", {"centre": POINT, "radius": array(POSITIVE, 2)}, ("centre", "radius")),
    ]
}
IRIS_ATLAS = obj(
    {
        "sample": fields(
            {
                "centre": POINT,
                "radius": POSITIVE,
                "swatches": {
                    "type": "object",
                    "minProperties": 1,
                    "propertyNames": {"pattern": r"\S"},
                    "additionalProperties": array(POINT, minItems=1),
                },
            }
        ),
        "iris": obj(
            {
                "size": _DIM,
                "radius": {**POSITIVE, "maximum": 0.5},
                "base": _COLOR,
                "layers": array(_LAYER),
                "blur": {**NONNEGATIVE, "maximum": 128},
            },
            ("size", "radius", "base"),
        ),
        "sclera": fields({"size": array(_DIM, 2), "gradient": array(UNIT, 2), "dark": RGB, "light": RGB}),
        "padding": {**COUNT, "maximum": 128, "default": 4},
    },
    ("sample", "iris", "sclera"),
)
