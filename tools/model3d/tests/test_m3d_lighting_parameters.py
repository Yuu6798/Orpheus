"""トゥーンと実照明、ショーの陰影・表情の読み取りを確認する。"""

from m3d_parameters import check_operations, validator
from model3d import face_pictures
from model3d.blender_adapter import show_render
from model3d.ops import lighting_parameters as schema
from model3d.ops import look_ops as look
from model3d.ops import show_ops as show

BAND = {"at": 0.2, "soft": 0.05, "weight": 1}
RIM = {"left": [0.3, 0.7, 1.2], "right": [1, 0, 1], "edge": [0.3, 0.8]}
LINK = {"lights": ["key"], "receivers": "character", "blockers": ["wall"]}
SUN = {"from": [-14, 40], "receivers": ["body"], "blockers": ["hair"], "angle_deg": 5}
DRAWN = {
    "painted": {"cloth": {"shade": [0.5, 0.4, 0.6], "band": [0.2, 0.4], "shadow_only": "key"}},
    "skin": {"face": {"light": "key", "depth": 0.8}},
    "matcap": ["gold"],
    "shadow_lights": {"key": SUN},
    "over": {"brow": {"alpha": 0.5, "bone": "head", "turn_deg": [37, 60]}},
}
FACE = {"objects": ["head"], "values": {"smile": [[0, 0], [1, 1]]}, "clock": "frame", "frame0": 0}
VALID = {
    "look.toon": {"toon": {"light": [1, 0, 1], "bands": [BAND]}, "outline": {"width_mm": 0.05, "widths": {"hair": 1}, "colors": {"hair": [0, 0, 2]}, "width_attribute": "w"}},
    "look.lit": {"meshes": ["head"], "rim": RIM, "extra": {"to": [1, 0]}, **DRAWN},
    "render.show": {
        "lights": {"key": {"color": "color"}},
        "shadow": {"overflow": "fail", "pool_size": 128},
        "volumetric": {"tile_size": 2},
        "links": [LINK],
        "expressions": FACE,
        "cuts": [3, 5],
        "bloom": {"clamp": False},
    },
}
BAD = {
    "look.toon": [
        {"toon": {"bands": [{**BAND, "weight": 0}]}},
        {"toon": {"light": [0, 0, 0]}},
        {"toon": {"shade": [0, 1, 1.1]}},
        {"outline": {"ratio": {"head": 0}}},
        {"outline": {"widths": {"hair": 0}}},
        {"outline": {"colors": {"hair": [0, -1, 0]}}},
    ],
    "look.lit": [
        {"meshes": []},
        {"rim": {}},
        {"rim": {**RIM, "blend": 2}},
        {"color_attribute": {}},
        {"soft": ["a", "a"]},
        {"painted": {"cloth": {}}},
        {"painted": {"cloth": {"shade": [1, 1, 2]}}},
        {"skin": {"face": {"light": "key", "sheen": -1}}},
        {"matcap": []},
        {"shadow_lights": {"key": {**SUN, "receivers": []}}},
        {"shadow_lights": {"key": {**SUN, "resolution_m": 0}}},
        {"over": {"brow": {"alpha": 2}}},
        {"over": {"brow": {"alpha": 1, "turn_deg": [0, 200]}}},
    ],
    "render.show": [
        {"cuts": [1]},
        {"shadow": {"pool_size": 17}},
        {"volumetric": {"tile_size": 3}},
        {"links": [{**LINK, "exclude": ["arm"]}]},
        {"lights": {"key": {"base": 100}}},
        {"expressions": {**FACE, "clock": "T"}},
        {"expressions": {**FACE, "times": [[0, "A"]]}},
    ],
}
KEYS = {"look.toon": look.LOOK_PARAMETERS, "look.lit": look.LIT_PARAMETERS, "render.show": show.SHOW_PARAMETERS}
READERS = {"look.toon": look._look_settings, "look.lit": look._lit_settings, "render.show": show._show_settings}


def test_lighting_parameters(tmp_path):
    check_operations(tmp_path, VALID, BAD, KEYS, READERS)
    for s, keys in (
        (schema.SHADING, look.TOON_KEYS),
        (schema.HIGHLIGHT, look.HIGHLIGHT_KEYS),
        (schema.OUTLINE, look.OUTLINE_KEYS),
        (schema.SHADE, look.LIT_SHADE_KEYS),
        (schema.RIM, look.RIM_KEYS),
        (schema.PAINTED, look.PAINTED_KEYS),
        (schema.SKIN, look.SKIN_KEYS),
        (schema.SHADOW_LIGHT, look.SHADOW_LIGHT_KEYS),
        (schema.OVER, look.OVER_KEYS),
        (schema.BLUR, show.BLUR_KEYS),
        (schema.LIGHT, show.LIGHT_KEYS),
        (schema.SHADOW, show.SHADOW_KEYS),
        (schema.VOLUMETRIC, show.VOLUMETRIC_KEYS),
        (schema.BLOOM, show.BLOOM_KEYS),
        (schema.EXPRESSIONS, show.EXPRESSION_KEYS),
        (schema.EVENTS, face_pictures.EVENT_KEYS),
        (schema.LINK, show_render.LINK_KEYS),
    ):
        assert set(s["properties"]) == set(keys)
    assert set(schema.SHADOW["properties"]["pool_size"]["enum"]) == set(show_render.SHADOW_POOL_SIZES)
    assert set(schema.VOLUMETRIC["properties"]["tile_size"]["enum"]) == set(show_render.VOLUMETRIC_TILES)
    for name in VALID:
        validator(name).validate({})
        READERS[name]({})


def test_face_swap_uses_events_or_times(tmp_path):
    p = tmp_path / "face.png"
    p.touch()
    base = {"objects": ["Head"], "images": {"A": p.name}}
    events = {"mouth": [[0, "A"]], "eyes": [[1, 2, "closed"]], "blinks": [0.5], "blink": ["blink"]}
    times = [[0, "A"], [1, ""]]
    check = validator("render.show")
    for extra in ({"events": events}, {"times": times}):
        params = {"expressions": {**base, **extra}}
        check.validate(params)
        show._show_settings(params, tmp_path)
    for extra in ({}, {"events": events, "times": times}, {"events": {**events, "blink": []}}):
        assert not check.is_valid({"expressions": {**base, **extra}})
