"""顔と口の領域、形状キー、確認用レンダー。実寸の前後関係は各 settings で検証する。"""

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
    VECTOR,
    array,
    fields,
    has,
    items,
    nullable,
    obj,
    when,
)

EXPORT_MESH = obj({**EXTENSIONS, "object": NAME, "image": nullable(NAME)}, ("object",))
SHAPE_KEYS = obj({**EXTENSIONS, "object": NAME, "replace": FLAG}, ("object",))

WINDOW = fields({"half_width": POSITIVE, "z": POINT})
ZONE = fields({"half_width": POSITIVE})
SEAM = fields({key: POSITIVE for key in ("depth", "centre", "band")})
DETECTION = {
    "visible": NONNEGATIVE,
    "bins": {**INTEGER, "minimum": 2},
    "corner_percentile": {**NONNEGATIVE, "maximum": 100},
    "min_points": COUNT,
}
MOUTH_SHAPE = obj(
    {
        "window": WINDOW,
        "zone": ZONE,
        "seam": SEAM,
        "corner": fields({"radius": POSITIVE, "depth": NUMBER}),
        "smile": fields({"out": NUMBER, "up": NUMBER, "back": NUMBER}),
        **DETECTION,
    },
    ("window", "zone", "seam", "corner", "smile"),
)
EYES = obj(
    {
        "find": fields({"x": array(NONNEGATIVE, 2), "z": POINT, "front_y": NUMBER}),
        "window": WINDOW,
        "iris": fields({"front_y": NUMBER, "max_size": POSITIVE, "max_depth": POSITIVE, "back_y": NUMBER}),
        "region": fields({"front_y": NUMBER, "max_part_size": POSITIVE}),
        "upper": fields({"keep": NONNEGATIVE, "fade": POSITIVE}),
        "lower": fields({"fade": POSITIVE}),
        "close_at": UNIT,
        "iris_back": NONNEGATIVE,
        "brow": nullable(fields({"front_y": NUMBER, "z": POINT, "min_size": NONNEGATIVE, "min_z": NUMBER})),
        "smile": nullable(
            obj(
                {"arc": NONNEGATIVE, "power": POSITIVE, "clip": array({**NONNEGATIVE, "exclusiveMaximum": 1}, 2)},
                ("arc",),
            )
        ),
        "min_rows": COUNT,
        "gap_px": COUNT,
        "edge_rows": COUNT,
        "smooth_px": {**COUNT, "not": {"multipleOf": 2}, "description": "平滑化の幅（正の奇数、画素）。"},
        "corner_margin": POSITIVE,
        "iris_margin": POSITIVE,
        "iris_gap": NONNEGATIVE,
        "cover_gap": NONNEGATIVE,
        "cover_above": NONNEGATIVE,
        "lower_depth_gain": POSITIVE,
    },
    ("find", "window", "iris", "region", "upper", "lower", "close_at", "iris_back"),
)
BROWS = fields(
    {
        "forward": NUMBER,
        "shapes": {
            "type": "object",
            "minProperties": 1,
            "propertyNames": {**NAME, "not": {"enum": ["blink", "blink_smile"]}},
            "additionalProperties": fields({"inner": NUMBER, "outer": NUMBER}),
        },
    }
)
FACE_SHAPES = obj(
    {
        "front_y": NUMBER,
        "resolution": POSITIVE,
        "eyes": nullable(EYES),
        "brows": nullable(BROWS),
        "mouth": nullable(MOUTH_SHAPE),
    },
    ("front_y",),
    anyOf=[has("eyes"), has("mouth")],
    **when(has("brows"), has("eyes", {"type": "object", **has("brow")})),
)

FACE_NORMALS = obj(
    {
        **EXTENSIONS,
        "object": NAME,
        "material": NAME,
        "face": fields({"centre": VECTOR, "stretch_z": POSITIVE, "weight": UNIT}),
        "neck": fields({"centre_xy": POINT, "height": POINT}),
    },
    ("object", "material"),
    anyOf=[has("face"), has("neck")],
)
CROWN_NORMALS = obj(
    {
        **EXTENSIONS,
        "objects": {**NAMES, "items": {**NAME, "pattern": r"\S"}},
        "centre": VECTOR,
        "radii": array(POSITIVE, 3),
        "height": POINT,
        "weight": UNIT,
    },
    ("objects", "centre", "radii", "height"),
)

SIZE = {**INTEGER, "minimum": 16, "maximum": 4096}
SAFE_LABEL = {**NAME, "pattern": r"^[A-Za-z0-9_.-]+$"}
VALUES = {
    "type": "object",
    "propertyNames": NAME,
    "additionalProperties": {**NUMBER, "minimum": -10, "maximum": 10},
}
SHEET_VIEW = obj(
    {
        "name": SAFE_LABEL,
        "azimuth": NUMBER,
        "elevation": {**NUMBER, "minimum": -89, "maximum": 89},
        "scale": POSITIVE,
        "centre": nullable(VECTOR),
    },
    ("name", "azimuth", "elevation", "scale"),
)
RENDER = {**EXTENSIONS, "samples": COUNT, "background": array(UNIT, 3)}
FACE_SHEET = obj(
    {
        **RENDER,
        "object": NAME,
        "combos": array(items(SAFE_LABEL, VALUES), minItems=1, uniqueItems=True),
        "views": array(SHEET_VIEW, minItems=1, uniqueItems=True),
        "hide": array(NAME),
        "size": SIZE,
        "cell": {**INTEGER, "minimum": 16},
        "font": nullable(NAME),
        "font_size": {**INTEGER, "minimum": 4},
        "quality": {**COUNT, "maximum": 100},
    },
    ("object", "combos", "views"),
)

DIRECTION = {**VECTOR, "not": {"const": [0, 0, 0]}}
PREVIEW_VIEW = obj(
    {"name": NAME, "centre": VECTOR, "direction": DIRECTION, "scale": POSITIVE, "size": array(SIZE, 2)},
    ("name", "centre", "direction", "scale"),
)
KEYS = {"type": "object", "propertyNames": NAME, "additionalProperties": VALUES}
MTOON_PREVIEW = obj(
    {
        **RENDER,
        "lights": array(fields({"name": NAME, "direction": DIRECTION}), minItems=1, uniqueItems=True),
        "views": array(PREVIEW_VIEW, minItems=1, uniqueItems=True),
        "keys": KEYS,
        "sets": array(obj({"name": NAME, "keys": KEYS}, ("name",)), minItems=1, uniqueItems=True),
        "armature": NAME,
        "pose": array(fields({"bone": NAME, "axis": {"enum": ["X", "Y", "Z"]}, "degrees": NUMBER})),
    },
    ("lights", "views"),
    **{"not": {"required": ["keys", "sets"]}},
    **when(has("pose", {"minItems": 1}), has("armature"), {"not": {"required": ["armature"]}}),
)

REGION = {"front_y": NUMBER, "window": WINDOW, "zone": ZONE}
UV = array(UNIT, 2)
SCALE = {**POSITIVE, "maximum": 1}
MOUTH_BAG = obj(
    {
        **EXTENSIONS,
        **REGION,
        "object": NAME,
        "material": NAME,
        "uv_layer": NAME,
        "uv_inside": UV,
        "uv_tongue": UV,
        "tongue_width": SCALE,
        "depth": POSITIVE,
        "rings": COUNT,
        "half_height": POSITIVE,
        "widen": POSITIVE,
        "drop": NUMBER,
        "last_ring_scale": SCALE,
        "cap_extra": NONNEGATIVE,
        "clearance": fields({"object": NAME, "half_width": POSITIVE, "z": POINT, "gap": NONNEGATIVE}),
    },
    (*REGION, "object", "material", "uv_inside", "depth", "rings", "half_height"),
    dependentRequired={"tongue_width": ["uv_tongue"]},
)

REGION_OPTIONS = {**REGION, "resolution": POSITIVE, "visible": NONNEGATIVE, "uv_margin": NONNEGATIVE}
PARTS = fields({"half_width": POSITIVE, "z": POINT, "front_y": NUMBER, "max_size": POSITIVE, "front_limit": NUMBER})
TONGUE = fields({"back_y": NUMBER, "centre": NONNEGATIVE})
COLOR = array({**INDEX, "maximum": 255}, 3)
MOUTH_INSIDE = obj(
    {
        **REGION_OPTIONS,
        "parts": PARTS,
        "tongue": TONGUE,
        "grow": INDEX,
        "inside_color": COLOR,
        "tongue_color": COLOR,
    },
    (*REGION, "parts", "tongue"),
)
MOUTH = obj(
    {
        **REGION_OPTIONS,
        **DETECTION,
        "seam": SEAM,
        "seeds": array(NONNEGATIVE, 2),
        "section_x": NUMBER,
        "parts": nullable(PARTS),
        "tongue": nullable(TONGUE),
    },
    (*REGION, "seam"),
    **when(has("parts"), has("tongue"), {"not": has("tongue")}),
)
