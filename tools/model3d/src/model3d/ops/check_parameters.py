"""画面、動き、材質、動画の検査。画像や track の有無、フレームの実在は実行時に確かめる。"""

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
    POSITIVE,
    TEXT,
    VECTOR,
    array,
    fields,
    has,
    nullable,
    obj,
    when,
)


def _map(values, minimum=0):
    return {"type": "object", "minProperties": minimum, "propertyNames": NAME, "additionalProperties": values}


def _limits(*keys):
    return {key: nullable(NONNEGATIVE) for key in keys}


_CHECK = {
    "strict": {**FLAG, "description": "不合格や確認できなかった場合に工程を止める。"},
    "report_only": {**FLAG, "description": "合否を記録し、工程の状態は変えない。"},
}
_FRAMES = nullable(array(INTEGER, 2, description="最初と最後のコマを含む。"))
_RAY = fields({"origin": VECTOR, "direction": {**VECTOR, "not": {"const": [0, 0, 0]}}})
VIEW_POINT = obj(
    {
        **EXTENSIONS,
        "objects": NAMES,
        "rays": array(_RAY, minItems=1),
        "modifiers": {**FLAG, "default": True},
        "keys": _map(_map({**NUMBER, "minimum": -10, "maximum": 10})),
    },
    ("objects", "rays"),
)
FACE_OCCLUSION = obj(
    {
        **EXTENSIONS,
        "armature": nullable(NAME),
        "landmarks": _map(obj({"bone": NAME, "offset": VECTOR}, ("bone",)), 1),
        "occluders": NAMES,
        "frames": _FRAMES,
        "camera": NAME,
        "margin_m": {**NONNEGATIVE, "default": 0.001},
        "report_only": FLAG,
    },
    ("landmarks", "occluders"),
)
CONTINUITY = obj({**_CHECK, "max_jump": POSITIVE}, ("max_jump",))
JITTER = obj(
    {
        **EXTENSIONS,
        **_CHECK,
        "objects": NAMES,
        "bone": {**NAME, "default": "Hips"},
        "bone_prefix": TEXT,
        "armature": nullable(NAME),
        "frames": _FRAMES,
        "jump_mm": {**POSITIVE, "default": 4},
        "toggle": FLAG,
        "toggle_types": array(NAME, minItems=1),
        "top": {**COUNT, "default": 8},
        "space": {"enum": ["bone", "rigid"], "default": "bone"},
        **_limits("max_mean_mm", "max_p99_mm", "max_peak_mm", "max_over_percent"),
    },
    ("objects",),
)
MOTION = obj(
    {
        **_CHECK,
        "fps": {**POSITIVE, "default": 30},
        "bend_min_deg": {**NONNEGATIVE, "default": 25},
        "contact_height": {**POSITIVE, "default": 0.03},
        "skate_speed": {**POSITIVE, "default": 0.2},
        "floor_tolerance": {**NONNEGATIVE, "default": 0.005},
        "top": {**COUNT, "default": 8},
        "frames": nullable(array(INTEGER, 2, description="開始と終了のコマ番号。終了コマは含めない。")),
        **_limits("max_swivel_deg", "max_skate_fraction", "max_floor_depth_m", "max_step_m", "max_length_spread"),
    }
)
UV_STRETCH = obj(
    {
        **_CHECK,
        "texture_size": nullable(
            {
                "oneOf": [COUNT, array(COUNT, 2)],
                "description": "正方形の一辺または [幅, 高さ]。入力 texture から大きさを取る場合は省略。",
            }
        ),
        "threshold": {**POSITIVE, "default": 8},
        **_limits("max_over", "max_degenerate"),
    }
)
_ZONE = obj(
    {
        "boxes": array(array(INTEGER, 4), minItems=1),
        "threshold": nullable(NONNEGATIVE),
        "metres_per_pixel": nullable(POSITIVE),
    },
    ("boxes",),
)
FRAMES = obj(
    {
        **_CHECK,
        "left_dir": nullable(NAME),
        "right_dir": nullable(NAME),
        "range": nullable(array(COUNT, 2)),
        "top": {**COUNT, "default": 5},
        "amplify": {**POSITIVE, "default": 8},
        "view_frame": nullable(COUNT),
        "zone": nullable(_ZONE),
        **_limits("max_differing_pixels", "max_channel_diff", "max_mean_abs", "max_outside_pixels"),
    },
    **when(has("max_outside_pixels"), has("zone")),
)
_BOX = array(INDEX, 4)
_RULE = obj(
    {"red_minus_green_above": NUMBER, "red_above": nullable(NUMBER), "green_below": nullable(NUMBER)},
    ("red_minus_green_above",),
)
DRAWN_MARK = obj(
    {
        **_CHECK,
        "window": _BOX,
        "reference_rule": _RULE,
        "mark_rule": nullable(_RULE),
        "close": {**COUNT, "default": 5},
        "close_halo": FLAG,
        "search_margin": _BOX,
        "change_threshold": NONNEGATIVE,
        "allowed_margin": nullable(_BOX),
        "metres_per_pixel": nullable(POSITIVE),
        **_limits("max_centre_shift_px", "max_top_shift_px", "max_outside_pixels"),
    },
    ("window", "reference_rule"),
    **when(has("max_outside_pixels"), has("allowed_margin")),
)
_TOLERANCE = obj({key: NONNEGATIVE for key in ("coordinate", "matrix", "value")}, minProperties=1)
BLEND_MATCH = obj(
    {
        **BLENDER,
        **_CHECK,
        "armature": nullable(NAME),
        "frames": array(INTEGER),
        "pose_frames": nullable({"oneOf": [{"const": "all"}, array(INTEGER)]}),
        "evaluate": FLAG,
        "attributes": {"oneOf": [{"const": "all"}, array(TEXT)]},
        "samples": {**COUNT, "default": 512},
        "objects": nullable(array(TEXT)),
        "tolerance": nullable(_TOLERANCE),
        "mute_pose_constraints": array({"enum": ["left", "right"]}, uniqueItems=True),
        "evaluated_distances": FLAG,
    },
    allOf=[
        when(has("evaluate", {"const": True}), has("frames", {"minItems": 1})),
        when(
            {"anyOf": [has("evaluated_distances", {"const": True}), has("mute_pose_constraints", {"minItems": 1})]},
            has("evaluate", {"const": True}),
        ),
    ],
)
_SPOTS = array(fields({"name": NAME, "x": INDEX, "y": INDEX, "r": INDEX}), uniqueItems=True)
_CROP = {"spots": _SPOTS, "crop": nullable(_BOX)}
_ITEM = obj(
    {
        **_CROP,
        "name": nullable(TEXT),
        "path": NAME,
        "video": NAME,
        "at": {**NONNEGATIVE, "description": "動画の採色時刻（秒）。"},
    },
    oneOf=[has("path"), has("video")],
    **when(has("video"), has("at"), {"not": has("at")}),
)
_LIST = {"type": "array", "minItems": 1}
_MEDIA = {"ffmpeg": nullable(NAME), "timeout": {**POSITIVE, "default": 600}}
_SIDE = nullable(array({"oneOf": [NAME, _ITEM]}))
COLORS = obj({**_MEDIA, **_CROP, "left": _SIDE, "right": _SIDE}, anyOf=[has("left", _LIST), has("right", _LIST)])
VIDEO_FRAMES = obj(
    {
        **_MEDIA,
        **_CHECK,
        "frames_dir": nullable(NAME),
        "range": nullable(array(COUNT, 2)),
        "at": nullable(array(COUNT, minItems=1)),
        "count": {**COUNT, "default": 8},
        "offset": {**COUNT, "default": 5},
        "first": COUNT,
        "ratio": nullable({**POSITIVE, "maximum": 1}),
        "still": nullable(NONNEGATIVE),
        "max_mean_abs": nullable(NONNEGATIVE),
    }
)
_BEAT = fields({"beat": NUMBER})
_TIME = {"oneOf": [NUMBER, NAME, _BEAT], "description": "秒、目印の名前、または beat で指定した拍。"}
_SECTION = obj({"name": NAME, "from": _TIME, "until": _TIME}, ("from", "until"))
_BEAT_USED = {
    "anyOf": [
        has("sections", {"contains": {"anyOf": [has("from", _BEAT), has("until", _BEAT)]}}),
        has("marks", {"type": "object", "not": {"additionalProperties": NUMBER}}),
    ]
}
MOTION_AMOUNT = obj(
    {
        **_CHECK,
        "sections": array(_SECTION, minItems=1),
        "grid": nullable(fields({"period": POSITIVE, "k0_time": NUMBER})),
        "marks": nullable(_map({"oneOf": [NUMBER, _BEAT]})),
        "dance": obj({"frame0": NUMBER, "fps": POSITIVE}),
        "speeds": _map(array(NAME, minItems=1), 1),
        "rise": NAME,
        "facing": array(NAME, 2, uniqueItems=True),
        "holds": obj({"points": nullable(array(NAME, minItems=1)), "speed": POSITIVE, "min_beats": COUNT}),
    },
    ("sections",),
    **when(_BEAT_USED, has("grid")),
)
