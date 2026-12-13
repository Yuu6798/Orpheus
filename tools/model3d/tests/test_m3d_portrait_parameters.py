"""眼球・視線と人物レビューの事前チェック。"""

from m3d_parameters import check_operations, validator
from model3d import eye_build
from model3d.ops import eye_ops as e
from model3d.ops import portrait_parameters as schema

EYE = {
    "window": [0, 0.05, 1, 1.03],
    "pupil": [0.025, 1.015],
    "iris": [0.02, 0.02],
    "radius": 0.04,
    "remove": {"component_size": 3},
}
BUILD = {
    "object": "head",
    "head_group": "Head",
    "material": "skin",
    "front_y": 0,
    **dict.fromkeys(schema.DISTANCES, 0.001),
    "eyes": {"R": EYE, "L": {**EYE, "window": [-0.05, 0, 1, 1.03], "pupil": [-0.025, 1.015]}},
    "plate_uv": [0.1, 0.1, 0.5],
    "iris_uv": [0.2, 0.2, 0.8, 0.8],
    "iris_segments": 12,
    "iris_rings": [0.4, 0.7, 1],
}
VALID = {
    "model.eye_build": BUILD,
    "motion.eye_plan": {"start": -1, "fps": "keep", "bones": {"R": "right", "L": "left"}},
    "render.eye_captions": {"frames_dir": "frames", "caption_at": [-10, 80], "name": "view{frame:04d}.PNG"},
    "review.character_views": {},
    "check.character_roundtrip": {"blender": "bin/blender"},
}
BAD = {
    "model.eye_build": [
        {"iris_segments": 2},
        {"iris_rings": [0.3, 0.9]},
        {"skin_vertex": -1},
        {"eyes": {"L": EYE, "R": {**EYE, "remove": {"vertices": [0, 0, 2]}}}},
        {"eyes": {"L": EYE, "R": {**EYE, "remove": {"vertices": [0, 1, 2], "component_size": 3}}}},
    ],
    "motion.eye_plan": [{"fps": 30}, {"start": 0.5}, {"bones": {"L": "left"}}],
    "render.eye_captions": [
        {"name": "../{frame}.png"},
        {"name": "file.jpg"},
        {"bar_alpha": 256},
        {"title_at": [20]},
    ],
    "review.character_views": [{"blender": 1}, {"timeout": 2}],
    "check.character_roundtrip": [{"blender": []}, {"spec": "input.json"}],
}
KEYS = {
    "model.eye_build": eye_build.BUILD_KEYS | set(schema.EXTENSIONS),
    "motion.eye_plan": e.MOTION_PARAMETERS,
    "render.eye_captions": e.CAPTION_PARAMETERS,
    "review.character_views": {"blender"},
    "check.character_roundtrip": {"blender"},
}


def test_portrait_parameters(tmp_path):
    check_operations(tmp_path, VALID, BAD, KEYS, {"model.eye_build": eye_build.validate_settings})
    assert set(schema.DISTANCES) | {"wall_margin"} == eye_build.DISTANCES
    for mode in e.FPS_MODES:
        validator("motion.eye_plan").validate({"fps": mode})
    alt = {
        **BUILD,
        "eyes": {"L": EYE, "R": {**EYE, "remove": {"vertices": [0, 2, 4]}, "fit_iris_vertices": [3, 5, 6]}},
    }
    validator("model.eye_build").validate(alt)
    eye_build.validate_settings(alt)
