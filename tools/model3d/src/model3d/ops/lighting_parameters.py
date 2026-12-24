"""トゥーン、照明とショーの描画。材質・画像の実在は描画前の個別検査に任せる。"""

from .output_settings import schemas as output_schemas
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
    POINT,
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


def _mapping(value, minimum=0):
    return {"type": "object", "propertyNames": NAME, "minProperties": minimum, "additionalProperties": value}


COLORS = array(UNIT, 3)
LIGHT_COLOR = array(NONNEGATIVE, 3)
FRACTION = {**POSITIVE, "maximum": 1}
SIGNED = {**NUMBER, "minimum": -1, "maximum": 1}
MESHES = array(NAME, uniqueItems=True)
BAND = fields({"at": SIGNED, "soft": POSITIVE, "weight": POSITIVE})
HIGHLIGHT = fields({"at": SIGNED, "soft": POSITIVE, "amount": UNIT, "color": COLORS})
SHADING = obj(
    {
        "light": {**VECTOR, "not": {"const": [0, 0, 0]}},
        "shade": COLORS,
        "inside_color": COLORS,
        "face_attribute": nullable(NAME),
        "inside_attribute": nullable(NAME),
        "tint": UNIT,
        "skin_shade": nullable(COLORS),
        "rim_colors": array(LIGHT_COLOR, 2),
        "threshold": NUMBER,
        "rim_from": NUMBER,
        "rim_to": NUMBER,
        "soft": NONNEGATIVE,
        "lit": NONNEGATIVE,
        "rim_gain": NONNEGATIVE,
        "weak_rim": array(fields({"attribute": NAME, "scale": UNIT})),
        "bands": nullable(
            array(
                BAND,
                minItems=1,
                maxItems=4,
                uniqueItems=True,
                description="陰影の境界と重み。重みの合計を 1 にする。",
            )
        ),
        "face_shadow": UNIT,
        "skin_meshes": nullable(NAMES),
        "skin_highlight": nullable(HIGHLIGHT),
        "rim_scale": NONNEGATIVE,
        "real_light": UNIT,
        "real_light_gain": POSITIVE,
        "real_light_max": POSITIVE,
    }
)
OUTLINE = obj(
    {
        "enabled": FLAG,
        "meshes": nullable(MESHES),
        "ratio": _mapping(FRACTION),
        "keep_vertices": {**MESHES, "description": "頂点の並びを変えずに線を付けるメッシュ（貼り付け・動きのファイルで動く布）。"},
        "width_mm": POSITIVE,
        "dark": NONNEGATIVE,
        "saturation": NONNEGATIVE,
        "hand_attribute": nullable(NAME),
        "hand_line": UNIT,
        "widths": {**_mapping(POSITIVE), "description": "メッシュごとの線の太さ（mm）。書いていないメッシュは width_mm。"},
        "colors": {**_mapping(LIGHT_COLOR), "description": "メッシュごとの線の色（線形の RGB）。書いていないメッシュは元の色を暗くした色。"},
        "width_attribute": {**nullable(NAME), "description": "頂点ごとの太さの倍率（0〜1）を持つ、頂点の属性の名前。"},
    }
)
TOON = obj(
    {
        **BLENDER,
        "meshes": nullable(MESHES),
        "faces": MESHES,
        "toon": SHADING,
        "face": obj({"emit": NONNEGATIVE, "lit": NONNEGATIVE}),
        "outline": OUTLINE,
    }
)

SHADE = obj({"band": POINT, "gain": NONNEGATIVE, "ambient": NONNEGATIVE})
RIM = obj(
    {
        "left": LIGHT_COLOR,
        "right": LIGHT_COLOR,
        "edge": POINT,
        "gain": NONNEGATIVE,
        "amount": NONNEGATIVE,
        "materials": _mapping(NONNEGATIVE),
        "side": POINT,
        "down": POINT,
        "blend": UNIT,
    },
    ("left", "right", "edge"),
)
PAINTED = obj({"shade": COLORS, "band": POINT, "shadow_only": NAME}, ("shade",))
SKIN = obj({"light": NAME, "depth": NONNEGATIVE, "red": NONNEGATIVE, "sheen": NONNEGATIVE, "edge": NONNEGATIVE}, ("light",))
SHADOW_LIGHT = obj(
    {
        "from": {**POINT, "description": "光の来る向き [横, 高さ]（度）。横は 0 が正面、正でキャラの左。"},
        "receivers": NAMES,
        "blockers": NAMES,
        "angle_deg": NONNEGATIVE,
        "resolution_m": POSITIVE,
        "filter_px": NONNEGATIVE,
    },
    ("from", "receivers"),
)
OVER = obj({"alpha": UNIT, "distance_m": POSITIVE, "attribute": NAME, "bone": NAME, "turn_deg": array({**NONNEGATIVE, "maximum": 180}, 2)}, ("alpha",))
LIT = obj(
    {
        **BLENDER,
        "meshes": nullable(NAMES),
        "soft": MESHES,
        "texture": NAME,
        "lit": SHADE,
        "soft_lit": SHADE,
        "extra": obj({"from": POINT, "to": POINT}),
        "ambient": LIGHT_COLOR,
        "floor": POSITIVE,
        "rim": RIM,
        "color_attribute": _mapping(NAME, 1),
        "unlit": _mapping(NONNEGATIVE, 1),
        "painted": _mapping(PAINTED, 1),
        "matcap": NAMES,
        "skin": _mapping(SKIN, 1),
        "shadow_lights": _mapping(SHADOW_LIGHT, 1),
        "over": _mapping(OVER, 1),
    }
)

EVENTS = obj(
    {
        "mouth": array(items(NONNEGATIVE, TEXT), uniqueItems=True),
        "steps": _mapping(array(NAME, minItems=1)),
        "eyes": array(items(NONNEGATIVE, POSITIVE, NAME)),
        "blinks": array(NONNEGATIVE),
        "blink": array(NAME),
        "join": NAME,
    },
    **when(has("blinks", {"minItems": 1}), has("blink", {"minItems": 1})),
)
EXPRESSIONS = obj(
    {
        "objects": NAMES,
        "values": _mapping(array(POINT, minItems=1), 1),
        "images": _mapping(NAME, 1),
        "materials": NAMES,
        "clock": {"enum": ["T", "frame"]},
        "frame0": INDEX,
        "times": array(items(NUMBER, TEXT), minItems=1),
        "events": EVENTS,
    },
    ("objects",),
    anyOf=[has("values"), has("images")],
    allOf=[
        when(has("frame0"), has("clock", {"const": "frame"})),
        when(
            has("images"),
            {"oneOf": [has("times"), has("events")]},
            {"not": {"anyOf": [has(k) for k in ("times", "events", "materials")]}},
        ),
    ],
)

FRAMES = array(COUNT, uniqueItems=True)
BLUR = obj({"shutter": NONNEGATIVE, "steps": COUNT, "off": FRAMES})
SHADOW = obj(
    {
        "pool_size": {"enum": [16, 32, 64, 128, 256, 512, 1024, 1536, 2048]},
        "resolution_scale": FRACTION,
        "overflow": {"enum": ["fail", "warn"]},
    }
)
VOLUMETRIC = obj(
    {
        "tile_size": {"enum": [1, 2, 4, 8, 16]},
        "samples": {**COUNT, "maximum": 256},
        "shadow_samples": {**COUNT, "maximum": 128},
        "start": POSITIVE,
        "end": POSITIVE,
        "shadows": FLAG,
    }
)
LIGHT = obj({"energy": NAME, "base": NONNEGATIVE, "color": NAME}, anyOf=[has("energy"), has("color")])
BLOOM = obj(
    {
        "quality": {"enum": ["High", "Medium", "Low"]},
        "threshold": NUMBER,
        "smoothness": UNIT,
        "clamp": FLAG,
        "maximum": NONNEGATIVE,
        "strength": NONNEGATIVE,
        "size": UNIT,
    }
)

SELECTION = {"anyOf": [NAMES, {"const": "character"}]}
LINK = obj(
    {"lights": NAMES, "receivers": SELECTION, "exclude": SELECTION, "blockers": SELECTION},
    ("lights",),
    anyOf=[has(k) for k in ("receivers", "exclude", "blockers")],
    **{"not": {"required": ["receivers", "exclude"]}},
)
SHOW = obj(
    {
        **BLENDER,
        "resolution": array(COUNT, 2),
        "samples": COUNT,
        "raytracing": FLAG,
        "shadows": FLAG,
        "view_transform": NAME,
        "camera": obj({"sensor_height": POSITIVE, "clip": array(POSITIVE, 2)}),
        "motion_blur": BLUR,
        "shadow": SHADOW,
        "volumetric": VOLUMETRIC,
        "cuts": array({**INTEGER, "minimum": 2}, uniqueItems=True),
        "lights": _mapping(LIGHT),
        "ambient": nullable(NAME),
        "world": nullable(LIGHT_COLOR),
        "world_light": FLAG,
        "bloom": nullable(BLOOM),
        "exposure": nullable({**NUMBER, "minimum": -32, "maximum": 32}),
        "expressions": nullable(EXPRESSIONS),
        "only": nullable(FRAMES),
        "links": nullable(array(LINK, uniqueItems=True)),
        "frames_dir": nullable(TEXT),
        **output_schemas(),
    }
)
