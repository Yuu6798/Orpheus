"""ステージとパス別描画。セクション間の依存を検出し、ファイル・時系列の整合は操作側で検証する。"""

from .output_settings import schemas as output_schemas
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
from .pose_parameters import POSES


def _mapping(value):
    return {"type": "object", "propertyNames": NAME, "additionalProperties": value}


RESOLUTION = array({**INTEGER, "minimum": 16}, 2)
BASE = {
    "resolution": RESOLUTION,
    "bone_prefix": TEXT,
    "fps": nullable(POSITIVE),
    "only": nullable(array(COUNT, minItems=1, uniqueItems=True, description="描くコマの番号。1 から数える。")),
}
CAMERA = {"lens": POSITIVE, "sensor_height": POSITIVE}
PUSH = obj(
    {
        "meshes": NAMES,
        "colliders": NAMES,
        "groups": array(fields({"name": NAME, "offset_mm": POSITIVE}), minItems=1, uniqueItems=True),
        "smooth": INDEX,
        "outlines": FLAG,
        "recheck": FLAG,
    },
    ("meshes", "colliders", "groups"),
)
BACKGROUND = {"anyOf": [{"const": "transparent"}, fields({"color": array({**INDEX, "maximum": 255}, 3)})]}
STAGE = obj(
    {
        **BLENDER,
        **BASE,
        "samples": COUNT,
        "raytracing": FLAG,
        "bloom": FLAG,
        "armature": {**nullable(NAME), "description": "カメラが追う人のアーマチュア。省くと最初の 1 つ。"},
        "hips_bone": {**nullable(NAME), "description": "腰の骨の名前。省くと bone_prefix + Hips。"},
        "frames_dir": nullable(TEXT),
        "camera": obj(
            {
                **CAMERA,
                "az": NUMBER,
                "dist": POSITIVE,
                "height": NUMBER,
                "aim": NUMBER,
                "follow": UNIT,
                "follow_sigma": POSITIVE,
            }
        ),
        "outline": obj({"line_px": POSITIVE, "reference_height": POSITIVE, "scale": _mapping(POSITIVE)}),
        "stage": obj(
            {"enabled": FLAG, "stripe_floor": NONNEGATIVE, "stripe_soft": {**NONNEGATIVE, "exclusiveMaximum": 0.05}}
        ),
        "background": nullable(BACKGROUND),
        "push": nullable(array(PUSH, minItems=1, uniqueItems=True)),
        **output_schemas(),
    },
    **when(has("background"), has("stage", has("enabled", {"const": False}))),
)

COLLIDER = obj({"from": NAME, "name": NAME, "decimate": {**POSITIVE, "maximum": 1}, "weld_mm": POSITIVE}, ("from",))
GROUP = obj(
    {
        "mesh": NAME,
        "bones": NAMES,
        "top": NUMBER,
        "front": NAME,
        "back": NAME,
        "fade": POSITIVE,
        "weld_mm": POSITIVE,
    },
    ("mesh", "bones", "top", "front", "back"),
)
PREPARE_PUSH = obj(
    {
        **BLENDER,
        "bone_prefix": TEXT,
        "armature": nullable(NAME),
        "colliders": array(COLLIDER, uniqueItems=True),
        "groups": array(GROUP, uniqueItems=True),
    },
    anyOf=[has("groups", {"minItems": 1}), has("colliders", {"minItems": 1})],
)

BOX_ROOM = obj(
    {
        **BLENDER,
        "armature": nullable(NAME),
        "collection": NAME,
        "focal_px": POSITIVE,
        "center_px": POINT,
        "camera_height": POSITIVE,
        "origin_px": POINT,
        "wall_px": NUMBER,
        "scale": POSITIVE,
        "floor": obj({"rows": items(INTEGER, INTEGER, COUNT), "x": array(NUMBER, minItems=2, uniqueItems=True)}),
        "wall": obj({"x": POINT, "top": NUMBER}),
        "shell": nullable(obj({"location": VECTOR, "size": array(POSITIVE, 3), "color": array(NONNEGATIVE, 3)})),
    },
    ("focal_px", "center_px", "camera_height", "origin_px", "wall_px"),
)

LINEAR = array(NONNEGATIVE, 3)
IMAGE = {
    **EXTENSIONS,
    "armature": nullable(NAME),
    "resolution": RESOLUTION,
    "format": {"enum": ["png", "jpeg"]},
    "quality": {**COUNT, "maximum": 100},
    "antialiasing": {"enum": ["OFF", "FXAA", "5", "8", "11", "16", "32"]},
}
PART_COLORS = obj(
    {
        **IMAGE,
        "frames": nullable(array(NUMBER, minItems=1)),
        "poses": POSES,
        "bone_meshes": NAMES,
        "show": NAMES,
        "hide": NAMES,
        "bone_colors": array(items(NAME, LINEAR)),
        "cavity": FLAG,
        "object_colors": _mapping(LINEAR),
        "world": LINEAR,
        "default_color": LINEAR,
        "bone_default": LINEAR,
        "camera": obj({"height": POSITIVE, "lens": POSITIVE, "center": NUMBER, "yaw": NUMBER, "target": POINT}),
    },
    oneOf=[has("frames"), has("poses")],
    **when(has("bone_meshes"), has("bone_colors", {"minItems": 1})),
)

# 絵と表情名を使わず、時刻ごとの形状キーの値だけでも指定できる。
EXPRESSIONS = obj(
    {
        "objects": NAMES,
        "times": array(items(NUMBER, NAME), minItems=1),
        "images": _mapping(NAME),
        "shape_keys": _mapping(NAME),
        "values": _mapping(array(POINT, minItems=1)),
    },
    ("objects",),
    anyOf=[has(key, {"minProperties": 1}) for key in ("images", "shape_keys", "values")],
    **when({"anyOf": [has(key, {"minProperties": 1}) for key in ("images", "shape_keys")]}, has("times")),
)

DURING = nullable(array(POINT, minItems=1, description="描画する秒区間 [開始, 終了] の配列。"))
CLOCK = {"during": DURING, "frame0": NUMBER, "fps": nullable(POSITIVE), "reach": nullable(POSITIVE)}
GHOST = obj({"offset": array(NUMBER, minItems=2, maxItems=3), "delay": NONNEGATIVE}, ("offset",))
PHANTOMS = obj({**CLOCK, "items": array(GHOST), "mirror": FLAG, "point": NAME, "sigma_s": nullable(NONNEGATIVE)})
SEGMENTS = {**INTEGER, "minimum": 3}
POOL = obj(
    {
        "during": DURING,
        "centre": POINT,
        "radii": array(NONNEGATIVE, minItems=2, uniqueItems=True),
        "segments": SEGMENTS,
        "falloff": POSITIVE,
        "floor_falloff": POSITIVE,
        "floor": NONNEGATIVE,
        "height": NUMBER,
    }
)

# fx_shapes の描画単位。null はその形を使わない。{} はその形の既定値。
EMBERS = obj(
    {
        "count": INDEX,
        "centre": POINT,
        "radius": POINT,
        "omega": NUMBER,
        "height": POSITIVE,
        "rise": POINT,
        "size": POINT,
        "color": VECTOR,
    }
)
BURSTS = obj(
    {
        "count": INDEX,
        "origin": NAME,
        "times": array(POINT),
        "speed": POINT,
        "size": POINT,
        "life": POSITIVE,
        "drag": {**NUMBER, "not": {"const": 0}},
        "lift": NUMBER,
        "fade": POSITIVE,
        "color": VECTOR,
        "hold": nullable(NUMBER),
    }
)
SPARKS = obj(
    {
        "count": INDEX,
        "hands": array(NAME),
        "life": POSITIVE,
        "spread": NUMBER,
        "lift": NUMBER,
        "gravity": NUMBER,
        "size": POINT,
        "color": VECTOR,
    }
)
TRAILS = obj(
    {
        "hands": array(NAME),
        "phase": array(NUMBER),
        "samples": COUNT,
        "seconds": POSITIVE,
        "steep_weaken": NUMBER,
        "steep": items(NUMBER, {**NUMBER, "not": {"const": 0}}),
    }
)
RING = obj(
    {
        "count": INDEX,
        "centre": POINT,
        "radius": NUMBER,
        "steps": COUNT,
        "near_fade": items(NUMBER, POSITIVE),
        "glow": NUMBER,
        "glow_segments": COUNT,
        "glow_color": VECTOR,
        "flare_cap": NUMBER,
    }
)
SHAPES = obj(
    {
        "seed": INDEX,
        "near": NUMBER,
        "size_per_m": NUMBER,
        "length_per_m": NUMBER,
        "length_max": NUMBER,
        "streak": NUMBER,
        "tail": NUMBER,
        "embers": nullable(EMBERS),
        "bursts": nullable(BURSTS),
        "sparks": nullable(SPARKS),
        "trails": nullable(TRAILS),
        "ring": nullable(RING),
    }
)


def _keys(value):
    return array(
        {"anyOf": [items(NUMBER, value), items(NUMBER, value, {"enum": ["linear", "smooth", "step"]})]}, minItems=1
    )


AMOUNT = {"anyOf": [NONNEGATIVE, _keys(NONNEGATIVE)]}
FX = obj(
    {
        **CLOCK,
        "clock": nullable(_keys(NUMBER)),
        "rate": AMOUNT,
        "shapes": SHAPES,
        "levels": obj({k: AMOUNT for k in ("embers", "trails", "sparks", "ring", "flare")}),
        "sigmas": {"type": "object", "additionalProperties": NONNEGATIVE},
        "occluders": {"enum": ["mesh", "all"], "default": "mesh", "description": "効果を隠す人物の物体。all はカーブなども、そのコマの形をメッシュに写して隠す。"},
    }
)
KINDS = ["room", "char", "shade", "disc", "head", "fx", "pool"]
REFLECTED = ["char", "shade", "fx"]


def _includes(kind):
    return has("passes", {"contains": {"const": kind}})


PASSES = obj(
    {
        **BASE,
        **IMAGE,
        "passes_dir": nullable(TEXT),
        "passes": array({"enum": KINDS}, minItems=1, uniqueItems=True),
        "camera": obj({**CAMERA, "clip": array(POSITIVE, 2)}),
        "dancer": obj({"bones": NAMES, "sigma": POSITIVE}),
        "disc": obj({"height": NUMBER, "radius": POSITIVE, "vertices": SEGMENTS}),
        "head": NAMES,
        "room": obj({"collection": NAME, "world": LINEAR}),
        "shade": obj({"studio_light": NAME, "rotate_z": NUMBER}),
        "mirror": obj({"height": NUMBER, "passes": array({"enum": REFLECTED}, uniqueItems=True)}),
        "expressions": nullable(EXPRESSIONS),
        "phantoms": PHANTOMS,
        "fx": FX,
        "pool": POOL,
        "settle": {"type": "integer", "minimum": 2, "description": "続けて 2 回同じ絵になるまで描き直す回数の上限。省くと 1 回だけ描く。"},
    },
    allOf=[
        when(_includes("head"), has("head")),
        when(_includes("room"), has("room", has("collection"))),
        when(
            {"anyOf": [_includes("fx"), has("mirror", _includes("fx"))]},
            has("fx", has("shapes", {"minProperties": 1})),
        ),
    ],
)
