"""設定の制約をテクスチャ工程の公開情報と読み取り処理の両方で確認する。"""

import pytest
from m3d_parameters import check_operations, validator
from model3d import glb, ops, texture
from model3d.io import ToolError
from model3d.ops import texture_ops as t

VIEW = {"from": "-Y", "center": [0, 1], "span": 1, "size": [320, 180]}
ALIGNMENT = {"model": [[5, 0], [6, 3]], "reference": [[0, 0], [1, 1]]}
MOUTH = {
    "window": [1, 2, 30, 32],
    "line": {"red_minus_green_above": 20},
    "lips": {"above": 1, "below": 2, "upper_keep": 1, "lower_keep": 1},
}
EYES = {"eyes": [[1, 3]], "end_y": 2, "erase_rows": [1, 3], "erase_columns": [1, 4]}
STROKE = {"points": [[0, 0], [3, 2], [4, 4]], "curve": True, "widths": [[0, 1], [1, 2]]}
SAMPLE = {"centre": [3, 4], "radius": 2, "swatches": {"dark": [[1, 2]]}}
IRIS = {
    "size": 128,
    "radius": 0.35,
    "base": "dark",
    "layers": [{"kind": "ellipse", "centre": [1, 2], "radius": [2, 1], "color": [0, 0, 0], "edge": [0, 1]}],
}

VALID = {
    "cylinder_map": {
        "origin": [0, 0, 0],
        "axis": [0, 0, 1],
        "zero_direction": [1, 0, 0],
        "quarter_direction": [0, 1, 0],
        "interval_m": [0, 1],
        "radius_m": 0.4,
        "resolution": [16, 16],
    },
    "extract_glb": {"material": 0, "decode": True},
    "apply_to_blend": {"match": "face.png", "timeout": 0.1},
    "eye_emissive_mask": {"material": "eyes", "iris_box": [0, 0, 0.4, 0.6], "addons": ["bl_ext.user_default.vrm"]},
    "render_view": {"view": VIEW},
    "draw_mask": {"shapes": [{"ellipse": [1, 2, 3, 4]}, {"polygon": [[0, 0], [1, 0], [1, 3]], "value": 0}]},
    "view_parts": {"view": VIEW, "parts": ["head"]},
    "project_reference": {
        "view": VIEW,
        "alignment": ALIGNMENT,
        "prefilter": "auto",
        "regions": [{"center": [0, 0], "radius": [3, 4]}],
    },
    "closed_eye_line": EYES,
    "warp_mouth": MOUTH,
    "iris_atlas": {
        "sample": SAMPLE,
        "iris": IRIS,
        "sclera": {"size": [16, 64], "gradient": [0, 1], "dark": [0, 1, 2], "light": [4, 5, 6]},
    },
}
BAD = {
    "cylinder_map": [{"resolution": [1, 2]}, {"resolution": [128, 4097]}, {"profile_stride": 0}, {"axis": [1, 2]}],
    "extract_glb": [{"slot": "bad"}, {"material": False}, {"decode": "1"}],
    "apply_to_blend": [
        {"min_replacements": 0},
        {"match": "  "},
        {"image_name": "a", "preserve_image_datablocks": True},
    ],
    "eye_emissive_mask": [{"sclera": 1.01}, {"iris_box": [1, 0]}, {"addons": ["a", "a"]}],
    "render_view": [{"view": {**VIEW, "from": "-Z"}}, {"view": {**VIEW, "size": [1, 16385]}}],
    "draw_mask": [
        {"shapes": []},
        {"shapes": [{"ellipse": [1, 1, 0, 2]}]},
        {"shapes": [{"polygon": [[1, 2], [1, 2]]}]},
    ],
    "view_parts": [{"margin": -1}, {"parts": []}],
    "project_reference": [
        {"visibility": False, "occlusion_part": "head"},
        {"alignment": {**ALIGNMENT, "kind": "affine"}},
        {"prefilter": -1},
    ],
    "closed_eye_line": [{"supersample": 9}, {"eyes": None}, {"strokes": [{**STROKE, "points": [[0, 0], [1, 1]]}]}],
    "warp_mouth": [{"open": 1}, {"upper_arch": -1}, {"window": [-1, 0, 3, 4]}, {"scale": 0}],
    "iris_atlas": [{"padding": 0}, {"iris": {**IRIS, "radius": 0.51}}, {"sample": {**SAMPLE, "swatches": {}}}],
}
KEYS = {
    "extract_glb": t.EXTRACT_PARAMETERS,
    "apply_to_blend": t.APPLY_PARAMETERS,
    "view_parts": t.VIEW_PARTS_PARAMETERS,
    "project_reference": t.PROJECTION_PARAMETERS,
    "draw_mask": t.MASK_PARAMETERS,
    "warp_mouth": t.WARP_MOUTH_PARAMETERS,
    "closed_eye_line": t.EYE_LINE_PARAMETERS,
}
READERS = {
    "eye_emissive_mask": t.eye_emissive_settings,
    "project_reference": t.projection_settings,
    "closed_eye_line": t.eye_line_settings,
    "warp_mouth": t.warp_mouth_settings,
    "iris_atlas": t.iris_atlas_settings,
}


def _names(values):
    return {"texture." + key: value for key, value in values.items()}


def test_texture_preflight(tmp_path):
    check_operations(tmp_path, _names(VALID), _names(BAD), _names(KEYS), _names(READERS))
    assert set(validator("texture.extract_glb").schema["properties"]["slot"]["enum"]) == set(glb.SLOTS)
    assert set(validator("texture.render_view").schema["properties"]["view"]["properties"]["from"]["enum"]) == set(
        texture.VIEW_FORWARD
    )
    for name in VALID:
        cap = ops.get("texture." + name).capability
        assert cap["network_mode"] == "never"
        assert (cap["external_process_mode"] == "never") == (name not in {"eye_emissive_mask", "apply_to_blend"})


def test_alternative_drawing_modes():
    for name, params in [
        ("closed_eye_line", {"strokes": [STROKE]}),
        (
            "closed_eye_line",
            {
                "eyes": [[1, 3]],
                "end_y": 3,
                "skin_fill": {
                    "boxes": [[0, 0, 6, 6]],
                    "skin": {"rgb_min": [0, 0, 0]},
                    "sigmas": [1],
                    "exclude": 0,
                    "grow": 1,
                },
            },
        ),
        (
            "warp_mouth",
            {**MOUTH, "open": 2, "corner_mark": 0, "inside_color": [11, 1, 1], "tongue_color": [90, 30, 25]},
        ),
    ]:
        validator("texture." + name).validate(params)
        READERS[name](params)
    for patch in ({"open": 1, "corner_mark": 1}, {"corner_lift": -1}, {"line": {}}):
        assert not validator("texture.warp_mouth").is_valid({**MOUTH, **patch})
        with pytest.raises(ToolError):
            t.warp_mouth_settings({**MOUTH, **patch})
