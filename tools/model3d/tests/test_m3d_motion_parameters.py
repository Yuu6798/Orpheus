"""編集の形式とコマ範囲、揺れ、軌道の定義を実行前に確かめる。"""

import pytest
from m3d_parameters import check_operations, validator
from model3d import motion
from model3d.blender_adapter import join_clips
from model3d.io import ToolError
from model3d.ops import motion_ops as m

HEAD = {"kind": "head_turn", "frames": [0, 3], "degrees": -20}
CLIP = {"clip": "first", "out": [1, 30], "offset_s": 0}
CHAIN = {"chains": ["A", "B"], "colliders": [{"from": "a", "to": "b", "radius_mm": 2}]}
THIGH = {"bone": "Leg", "weight": 0.5, "from_height_m": 1, "span_m": 0.1}
POINTS = {"nose": [{"bone": "Head", "at": 1, "offset": [0, 0, 0.1]}], "focus": [{"point": "nose", "weight": 2}]}
VALID = {
    "prepare_keypoints": {"format": "sam3d_body", "contact": "relative", "pitch_deg": -45},
    "edit_keypoints": {
        "edits": [
            HEAD,
            {"kind": "fist", "frames": [0, 3], "side": "right"},
            {"kind": "forearm_roll", "frames": [0, 3], "stack": 1, "direction": -1},
        ]
    },
    "retarget": {"frames": "1:30:2", "bone_prefix": "", "smooth_arms": True},
    "join_clips": {"segments": [CLIP], "align": "none"},
    "twist_split": {"frames": "-1:12"},
    "ground_feet": {"foot_objects": ["shoe"], "first_points_frame": 0},
    "push_hands": {"body_objects": ["body"], "gap_mm": 0},
    "spring_bones": {**CHAIN, "armature": "Dancer", "links": [[0, 1]]},
    "ribbon_bones": {
        **CHAIN,
        "armature": "Dancer",
        "follow": [{"bone": "Hips", "height_m": 0.2}],
        "thigh": THIGH,
        "fitted": [{"bones": ["a", "b"], "slices": [[0, 0.3, 1]]}],
    },
    "sleeve_bones": {"armature": "Dancer", "sleeves": [{"bone": "sleeve", "follow": "hand"}]},
    "bone_path": {"bones": [], "points": POINTS, "frame_range": [2, 6]},
}
BAD = {
    "prepare_keypoints": [{"depth_window": 6}, {"contact": "auto"}, {"pitch_deg": -46}],
    "edit_keypoints": [
        {"edits": []},
        {"edits": [{**HEAD, "degrees": 181}]},
        {"edits": [{"kind": "fist", "frames": [0, 3]}]},
    ],
    "retarget": [{"frames": "1::3"}, {"foot_yaw": "knee"}, {"fps": 0}],
    "join_clips": [
        {"segments": [{"clip": "x", "out": [1, 2]}]},
        {"segments": [{**CLIP, "out": [2, 3]}]},
        {"align": "left"},
    ],
    "twist_split": [{"frames": "1,4"}, {"frames": "0:1:2"}],
    "ground_feet": [{"smooth_sigma_frames": 0}, {"foot_objects": []}],
    "push_hands": [{"passes": 0}, {"cap_mm": 0}],
    "spring_bones": [{"armature": ""}, {"chains": ["A", "A"]}, {"links": [[0, 0]]}, {"push": 0}],
    "ribbon_bones": [{"armature": None}, {"target": "animation"}, {"follow": []}, {"thigh": {**THIGH, "span_m": 0}}],
    "sleeve_bones": [{"armature": 2}, {"sleeves": [{"bone": "hand"}]}, {"ratio": 1.1}],
    "bone_path": [{"points": None}, {"points": {"a": [{"bone": "Head", "point": "nose"}]}}, {"frame_range": [1]}],
}
KEYS = {
    "prepare_keypoints": m.PARAMETERS,
    "edit_keypoints": {"edits"},
    "retarget": m.RETARGET_PARAMETERS,
    "join_clips": m.JOIN_PARAMETERS,
    "twist_split": m.TWIST_PARAMETERS,
    "ground_feet": m.GROUND_PARAMETERS,
    "push_hands": m.PUSH_PARAMETERS,
    "spring_bones": m.SPRING_PARAMETERS,
    "ribbon_bones": m.RIBBON_PARAMETERS,
    "sleeve_bones": m.SLEEVE_PARAMETERS,
    "bone_path": m.BONE_PATH_PARAMETERS,
}
READERS = {
    "join_clips": lambda p: join_clips.check_segments(p["segments"], {"first"}),
    "edit_keypoints": lambda p: [m._edit_settings(edit, 10, i) for i, edit in enumerate(p["edits"])],
    "spring_bones": m._spring_settings,
    "ribbon_bones": m._ribbon_settings,
    "sleeve_bones": m._sleeve_settings,
    "bone_path": lambda p: m._bone_path_settings(p, None),
}


def _names(data):
    return {"motion." + name: value for name, value in data.items()}


def test_motion_preflight(tmp_path):
    check_operations(tmp_path, _names(VALID), _names(BAD), _names(KEYS), _names(READERS))
    assert set(validator("motion.prepare_keypoints").schema["properties"]["contact"]["enum"]) == set(
        motion.CONTACT_MODES
    )
    assert set(validator("motion.join_clips").schema["properties"]["align"]["enum"]) == set(join_clips.ALIGNS)


def test_edits_match_reader_rules():
    check = validator("motion.edit_keypoints")
    for edit in VALID["edit_keypoints"]["edits"]:
        wrong = {**edit, "frames": [0, 0]}
        assert not check.is_valid({"edits": [wrong]})
        with pytest.raises(ToolError):
            m._edit_settings(wrong, 10, 0)
