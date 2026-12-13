"""画面サイズ、描画パス、背景の依存関係をレシピの事前確認でも検査する。"""

from m3d_parameters import check_operations, validator
from model3d.blender_adapter import fx_shapes, pass_render
from model3d.ops import render_ops as r
from model3d.ops import render_parameters as schema

PUSH = {"meshes": ["coat"], "colliders": ["body"], "groups": [{"name": "sleeve", "offset_mm": 2}]}
EXPRESSIONS = {"objects": ["face"], "values": {"wink": [[0, 0], [0.4, 1]]}}
ROOM = {"focal_px": 1000, "center_px": [500, 400], "camera_height": 1, "origin_px": [600, 900], "wall_px": 500}
POSE = {"name": "first", "rotations": [{"bone": "Head", "axis": "X", "space": "armature", "degrees": 10}]}
VALID = {
    "render.stage": {"background": "transparent", "stage": {"enabled": False}, "only": [1, 4], "push": [PUSH]},
    "render.prepare_push": {"colliders": [{"from": "dress", "decimate": 0.3}]},
    "render.passes": {
        "passes": ["head", "char", "room"],
        "head": ["Face"],
        "room": {"collection": "Room"},
        "mirror": {"passes": ["fx"]},
        "fx": {"shapes": {"embers": {}}, "levels": {"ring": [[0, 0], [0.1, 1, "smooth"]]}},
        "expressions": EXPRESSIONS,
    },
    "render.box_room": ROOM,
    "render.part_colors": {"poses": [POSE], "object_colors": {"Hair": [0.2, 0.5, 0.3]}, "resolution": [128, 256]},
}
BAD = {
    "render.stage": [
        {"stage": {}},
        {"stage": {"enabled": False, "stripe_soft": 0.05}},
        {"background": {"color": [-1, 0, 0]}},
        {"only": [1, 1]},
        {"push": [{**PUSH, "groups": []}]},
    ],
    "render.prepare_push": [
        {"colliders": []},
        {"colliders": [{"from": "x", "decimate": 1.01}]},
        {"groups": [{"mesh": "x"}]},
    ],
    "render.passes": [
        {"room": {}},
        {"head": []},
        {"fx": {}},
        {"fx": {"shapes": {"trails": {"wrong": 2}}}},
        {"fx": {"shapes": {"ring": {}}, "clock": 1}},
        {"passes": ["character"]},
        {"expressions": {"objects": ["face"], "shape_keys": {"rest": "A"}}},
    ],
    "render.box_room": [{"focal_px": 0}, {"floor": {"rows": [0, 5, 0]}}, {"shell": {"size": [0, 1, 1]}}],
    "render.part_colors": [
        {"frames": [0]},
        {"poses": []},
        {"bone_meshes": ["coat"]},
        {"resolution": [15, 16]},
        {"poses": [{"name": "a", "rotations": [{"bone": "b", "axis": "A", "degrees": 0}]}]},
    ],
}
KEYS = {
    "render.stage": r.RENDER_PARAMETERS,
    "render.prepare_push": r.PREPARE_PARAMETERS,
    "render.passes": r.PASS_PARAMETERS,
    "render.box_room": r.BOX_PARAMETERS,
    "render.part_colors": r.PART_PARAMETERS,
}
READERS = {
    "render.stage": r._render_settings,
    "render.prepare_push": r._prepare_settings,
    "render.passes": r._pass_settings,
    "render.box_room": lambda p: r._box_settings(p, (1000, 800)),
    "render.part_colors": r._part_settings,
}


def test_render_parameters(tmp_path):
    check_operations(tmp_path, VALID, BAD, KEYS, READERS)
    for name, params in (
        ("render.stage", {}),
        ("render.passes", {"passes": ["fx"], "fx": {"shapes": fx_shapes.DEFAULTS}}),
        (
            "render.passes",
            {"expressions": {"objects": ["face"], "shape_keys": {"sad": "key"}, "times": [[0, "sad"]]}},
        ),
        ("render.part_colors", {"frames": [0, 1.5], "bone_meshes": ["hat"], "bone_colors": [["Head", [1, 2, 0]]]}),
        (
            "render.prepare_push",
            {"groups": [{"mesh": "dress", "bones": ["Hips"], "top": 1, "front": "f", "back": "b"}]},
        ),
    ):
        validator(name).validate(params)
        READERS[name](params)


def test_adapter_names_and_nested_parameters():
    assert schema.KINDS == list(pass_render.PASSES)
    assert schema.REFLECTED == list(pass_render.MIRRORED)
    assert set(schema.SHAPES["properties"]) == set(fx_shapes.DEFAULTS)
    for key in fx_shapes.SHAPES:
        assert set(schema.SHAPES["properties"][key]["anyOf"][0]["properties"]) == set(fx_shapes.DEFAULTS[key])
    assert set(schema.IMAGE["antialiasing"]["enum"]) == set(r.ANTIALIASING)
    assert set(schema.FX["properties"]["levels"]["properties"]) == set(r.FX_LEVELS)
    for spec, keys in (
        (schema.PUSH, r.PUSH_KEYS),
        (schema.COLLIDER, r.COLLIDER_KEYS),
        (schema.GROUP, r.GROUP_KEYS),
        (schema.FX, r.FX_KEYS),
        (schema.PHANTOMS, r.PHANTOM_KEYS),
        (schema.EXPRESSIONS, r.EXPRESSION_KEYS),
        (schema.POOL, r.POOL_KEYS),
    ):
        assert set(spec["properties"]) == keys
    for spec, sections in (
        (schema.STAGE, {"camera": r.CAMERA_KEYS, "outline": r.OUTLINE_KEYS, "stage": r.STAGE_KEYS}),
        (
            schema.PASSES,
            {
                "camera": r.PASS_CAMERA_KEYS,
                "room": r.ROOM_KEYS,
                "shade": r.SHADE_KEYS,
                "mirror": r.MIRROR_KEYS,
                "dancer": r.DANCER_KEYS,
                "disc": r.DISC_KEYS,
            },
        ),
        (schema.PART_COLORS, {"camera": r.PART_CAMERA_KEYS}),
    ):
        for name, keys in sections.items():
            assert set(spec["properties"][name]["properties"]) == keys
