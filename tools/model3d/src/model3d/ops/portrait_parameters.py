"""眼球生成、視線の動きと注釈、人物の比較。それぞれの入力ファイルは別に検証する。"""

from .parameter_schema import (
    BLENDER,
    COUNT,
    EXTENSIONS,
    INDEX,
    INTEGER,
    NAME,
    NONNEGATIVE,
    NUMBER,
    POINT,
    POSITIVE,
    TEXT,
    UNIT,
    array,
    fields,
    nullable,
    obj,
)

VERTICES = array(INDEX, uniqueItems=True)
REMOVE = obj(
    {"component_size": {**INTEGER, "minimum": 3}, "vertices": {**VERTICES, "minItems": 1}},
    minProperties=1,
    maxProperties=1,
)
EYE = obj(
    {
        "window": array(NUMBER, 4, description="目の範囲 [左, 右, 下, 上]。"),
        "remove": REMOVE,
        "pupil": POINT,
        "iris": array(POSITIVE, 2),
        "radius": POSITIVE,
        "lid_vertices": VERTICES,
        "fit_iris_vertices": {**VERTICES, "minItems": 3},
        "plate_removed_margin": NONNEGATIVE,
        "pitch_limit": {**NONNEGATIVE, "exclusiveMaximum": 90},
    },
    ("window", "remove", "pupil", "iris", "radius"),
)
DISTANCES = (
    "resolution",
    "grid",
    "clearance",
    "plate_margin",
    "behind_skin",
    "rim_search",
    "shade_depth",
    "iris_lift",
)
NONBLANK = {**NAME, "pattern": r"\S"}
EYE_BUILD = obj(
    {
        **EXTENSIONS,
        "object": NONBLANK,
        "head_group": NONBLANK,
        "material": NONBLANK,
        "front_y": NUMBER,
        **{k: POSITIVE for k in DISTANCES},
        "wall_margin": NONNEGATIVE,
        "eyes": fields({"R": EYE, "L": EYE}),
        "plate_uv": array(UNIT, 3),
        "iris_uv": array(UNIT, 4),
        "iris_segments": {**INTEGER, "minimum": 3, "maximum": 1024},
        "iris_rings": array(
            {**POSITIVE, "maximum": 1},
            minItems=1,
            maxItems=128,
            uniqueItems=True,
            contains={"const": 1},
            description="小さい順に並べ、最後の値を 1 にする。",
        ),
        "layout": {"enum": ["projected", "tangent"]},
        "skin_vertex": nullable(INDEX),
        "rim_outlier": nullable(POSITIVE),
    },
    (
        "object",
        "head_group",
        "material",
        "front_y",
        *DISTANCES,
        "eyes",
        "plate_uv",
        "iris_uv",
        "iris_segments",
        "iris_rings",
    ),
)
EYE_PLAN = obj(
    {
        **EXTENSIONS,
        "armature": nullable(NAME),
        "start": INTEGER,
        "fps": nullable({"enum": ["set", "keep"]}),
        "bones": nullable(fields({"R": NAME, "L": NAME})),
    }
)
EYE_CAPTIONS = obj(
    {
        "frames_dir": NAME,
        "out_dir": nullable(NAME),
        "font": nullable(NAME),
        "title_font": nullable(NAME),
        "name": {**NAME, "pattern": r"^[^/\\]*\{frame[^/\\]*\.[pP][nN][gG]$", "default": "f{frame:04d}.png"},
        "title": nullable(TEXT),
        "reference_width": COUNT,
        "title_stroke": INDEX,
        "bar_height": INDEX,
        "bar_alpha": {**COUNT, "maximum": 255},
        "caption_size": COUNT,
        "title_size": COUNT,
        "caption_at": POINT,
        "title_at": POINT,
    },
    ("frames_dir",),
)

# 人物の比較設定は入力の spec に書く。parameters で渡せるのは Blender の場所だけ。
CHARACTER_VIEWS = obj({"blender": BLENDER["blender"]})
CHARACTER_ROUNDTRIP = CHARACTER_VIEWS
