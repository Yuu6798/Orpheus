"""衣装と接触処理の設定を実行前に検査する。"""

from functools import partial

from m3d_parameters import check_operations, validator
from model3d.ops import cloth_ops as c
from model3d.ops import collision_ops as k

BASE = {"axis_bone": "Hips", "cloths": [{"mesh": "skirt", "offsets": [0.001, 0.01]}]}
ARMS = [{"name": s, "forearm": s + "forearm", "hand": s + "hand", "palm_end": s + "palm"} for s in ("L", "R")]
VALID = {
    "cloth.skirt_proxy": {
        "skirt": "skirt",
        "body": "body",
        "hips_bone": "hips",
        "leg_groups": ["L", "R"],
        "floor": "collide",
        "bake": False,
    },
    "cloth.smooth": {"detail": "skirt"},
    "cloth.pushout": {
        **BASE,
        "body": "body",
        "pelvis": {"bones": ["hips"], "centre": "hips", "follow": ["body"]},
        "thighs": [{"name": "L", "upper": "thigh", "lower": "shin", "bones": ["thigh"]}],
    },
    "cloth.lining_gap": {**BASE, "lining_gap": 0.003},
    "cloth.follow": {"follower": "skirt", "leader": "coat", "axis_bone": "hips"},
    "cloth.smooth_weights": {"mesh": "skirt", "groups": ["Hem"]},
    "check.cloth_over": {"over": "jacket", "under": "skirt", "axis_bone": "hips", "max_frames": 0},
    "cloth.patch_lining": {
        "object": "coat",
        "axis_bone": "hips",
        "lining_color": {"channel": "b", "min": 0.1, "ratio": 0.4},
    },
    "check.cloth_layers": {"objects": ["skirt", "liner"], "axis_bone": "hips", "rest_unlayered": "separate"},
    "collision.cuff_pushout": {
        "body": "body",
        "arms": ARMS,
        "core_radius": 0.01,
        "sleeve_until": 0.8,
        "palm_radius": 0.018,
        "gate_near": 0,
        "gate_far": 0.1,
        "proxy": "proxy_{arm}",
    },
    "check.pushout_moves": {
        "checks": [{"mesh": "skirt", "prefix": "Push", "limit_mm": 5}],
        "step": 2,
        "space": "world",
    },
}
BAD = {
    "cloth.skirt_proxy": [
        {"columns": 7},
        {"collider_ratio": 2},
        {"floor": "slide"},
        {"inner_percentile": 101},
        {"pin_rows": 0},
    ],
    "cloth.smooth": [{"detail": None}, {"detail_sigma": 0}, {"median": 2}],
    "cloth.pushout": [{"thighs": []}, {"lining_gap": 0.01}, {"cloths": [{"mesh": "skirt", "offsets": [0]}]}],
    "cloth.lining_gap": [{"lining_gap": 0}, {"cloths": [{"mesh": "skirt", "offsets": [0.01]}]}],
    "cloth.follow": [{"max_influences": 0}, {"include_groups": []}],
    "cloth.smooth_weights": [{"alpha": 1.1}, {"iterations": 0}, {"groups": ["a", "a"]}],
    "check.cloth_over": [{"depth": 0}, {"max_mean_verts": -1}],
    "cloth.patch_lining": [{"min_dark": 0}, {"lining_color": {"channel": "z", "min": 0, "ratio": 1}}],
    "check.cloth_layers": [{"patches": "use"}, {"rest_unlayered": False}, {"max_frames": -1}],
    "collision.cuff_pushout": [{"proxy": "bare"}, {"arms": ARMS[:1]}, {"sleeve_until": 1.01}, {"segments": 2}],
    "check.pushout_moves": [{"checks": []}, {"step": False}, {"space": "camera"}],
}
KEYS = {
    "cloth.skirt_proxy": c.SKIRT_PARAMETERS
    | set(c.SKIRT_NUMBERS)
    | set(c.SKIRT_FLAGS)
    | {"front_zone_deg", "extra_cuts_deg", "floor"},
    "cloth.smooth": c.SMOOTH_PARAMETERS,
}
READERS = {
    "cloth.skirt_proxy": c.skirt_settings,
    "cloth.pushout": c.pushout_settings,
    "cloth.lining_gap": partial(c.pushout_settings, lining_only=True),
    "collision.cuff_pushout": k.cuff_settings,
}


def test_cloth_preflight(tmp_path):
    check_operations(tmp_path, VALID, BAD, KEYS, READERS)
    validator("cloth.smooth").validate({"detail_sigma": 0})
    validator("cloth.lining_gap").validate(
        {**VALID["cloth.lining_gap"], "cloths": [{"mesh": "trim", "offsets": [0.01]}, *BASE["cloths"]]}
    )
