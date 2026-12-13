"""画面・動き・色の比較。実ファイルに触れず判別できる誤りを検出する。"""

from m3d_parameters import check_operations, validator
from model3d import checks
from model3d.ops import amount_ops, video_ops
from model3d.ops import check_ops as c

RAY = {"origin": [1, 2, 3], "direction": [1, 0, 0]}
MARK = {"window": [0, 0, 20, 40], "reference_rule": {"red_minus_green_above": 5}}
ZONE = {"boxes": [[1, 1, 4, 4]], "threshold": 0.5}
SECTION = {"from": 0, "until": {"beat": 8}}
GRID = {"period": 0.5, "k0_time": 0}
VALID = {
    "view_point": {"objects": ["hat"], "rays": [RAY], "keys": {"hat": {"tilt": 0.1}}},
    "face_occlusion": {"landmarks": {"chin": {"bone": "Head"}}, "occluders": ["sleeve"]},
    "continuity": {"max_jump": 0.3},
    "jitter": {"objects": ["coat"], "space": "rigid", "jump_mm": 2.5},
    "motion": {"frames": [0, 5], "fps": 24, "max_skate_fraction": 0.1},
    "uv_stretch": {"texture_size": [320, 480], "max_degenerate": 0},
    "frames": {"range": [1, 20], "zone": ZONE, "max_outside_pixels": 4},
    "drawn_mark": MARK,
    "blend_match": {"evaluate": True, "frames": [1, 4], "pose_frames": "all", "tolerance": {"matrix": 0.01}},
    "colors": {"left": ["a.png", {"video": "b.mp4", "at": 0.1}]},
    "motion_amount": {"sections": [SECTION], "grid": GRID, "marks": {"A": 0}},
    "video_frames": {"at": [1, 4], "range": [1, 8], "ratio": None},
}
BAD = {
    "view_point": [
        {"rays": [{**RAY, "direction": [0, 0, 0]}]},
        {"objects": ["hat", "hat"]},
        {"keys": {"hat": {"tilt": 11}}},
    ],
    "face_occlusion": [{"landmarks": {"A": {"offset": [0, 1, 0]}}}, {"margin_m": -1}, {"occluders": []}],
    "continuity": [{"max_jump": 0}],
    "jitter": [{"objects": []}, {"space": "camera"}, {"top": 0}],
    "motion": [{"frames": [0]}, {"contact_height": 0}, {"max_swivel_deg": -1}],
    "uv_stretch": [{"texture_size": 0}, {"texture_size": [64, 0]}],
    "frames": [{"zone": None}, {"range": [0, 1]}, {"zone": {"boxes": []}}],
    "drawn_mark": [{"max_outside_pixels": 0}, {"reference_rule": {}}, {"window": [0, 0, 1]}],
    "blend_match": [
        {"frames": []},
        {"mute_pose_constraints": ["left", "left"]},
        {"evaluate": False, "evaluated_distances": True},
    ],
    "colors": [
        {"left": []},
        {"left": [{"video": "a"}]},
        {"left": [{"path": "a", "at": 3}]},
        {"left": ["a"], "spots": [{"name": "X", "x": 1, "y": 0}]},
    ],
    "motion_amount": [{"grid": None}, {"marks": {"A": "B"}}, {"facing": ["x", "x"]}, {"holds": {"min_beats": 0}}],
    "video_frames": [{"offset": 0}, {"ratio": 0}, {"first": -1}],
}
KEYS = {
    "jitter": c._JITTER_BASE | set(checks.JITTER_THRESHOLDS),
    "motion": c._MOTION_BASE | set(checks.MOTION_THRESHOLDS),
    "uv_stretch": c.UV_STRETCH_PARAMETERS,
    "frames": c._FRAMES_BASE | set(checks.FRAME_THRESHOLDS),
    "drawn_mark": c.DRAWN_MARK_PARAMETERS,
    "blend_match": c.BLEND_MATCH_PARAMETERS,
    "colors": c.COLORS_PARAMETERS,
    "motion_amount": amount_ops.PARAMETERS,
    "video_frames": video_ops.PARAMETERS,
}
READERS = {
    "view_point": c.view_point_settings,
    "face_occlusion": lambda p: c.face_occlusion_settings(p, None),
    "frames": lambda p: c.frame_zone(p["zone"]),
    "drawn_mark": c.drawn_mark_settings,
    "motion_amount": amount_ops.settings_of,
}


def _names(data):
    return {"check." + name: value for name, value in data.items()}


def test_check_preflight(tmp_path):
    check_operations(tmp_path, _names(VALID), _names(BAD), _names(KEYS), _names(READERS))
    validator("check.uv_stretch").validate({"texture_size": 512})
    validator("check.uv_stretch").validate({})
    validator("check.motion_amount").validate({"sections": [{"from": "start", "until": 3}], "marks": {"start": 0}})
    validator("check.colors").validate({"right": [{"path": "frame.png"}]})
