"""描画したコマの連結と仕上げ。入力マニフェストの有無、画像や音声と時刻の整合は実行時に確認する。"""

from .parameter_schema import (
    COUNT,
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
    has,
    items,
    nullable,
    obj,
    when,
)

SPAN = array(COUNT, 2, description="コマ番号 [最初, 最後]。両端を含む。")
FRAMES = {"frames_dir": nullable(TEXT), "range": nullable(SPAN), "fps": nullable(POSITIVE)}
# range はマニフェストを使わないときの指定。fps はマニフェストがあれば省略できる。
DIRECT = when(has("range"), {"allOf": [has("frames_dir", NAME), has("fps")]})
FADE = fields({"start": NONNEGATIVE, "duration": POSITIVE})
ASSEMBLE = obj(
    {
        **FRAMES,
        "ffmpeg": nullable(TEXT),
        "timeout": nullable(POSITIVE),
        "audio_start": NONNEGATIVE,
        "fade_in": nullable(FADE),
        "fade_out": nullable(FADE),
        "crf": {**INDEX, "maximum": 51},
        "preset": {
            "enum": ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]
        },
        "audio_bitrate": {**NAME, "pattern": r"^[1-9][0-9]*k$", "description": "音声のビットレート（例 192k）。"},
    },
    **DIRECT,
)

COLOR = array({**INDEX, "maximum": 255}, 3)
BLUR = {"blur": POSITIVE, "amount": NONNEGATIVE}
TEXT_FIELDS = {
    "font": nullable(TEXT),
    "variation": nullable(NAME),
    "size": POSITIVE,
    "color": COLOR,
    "stroke": NONNEGATIVE,
    "stroke_color": COLOR,
    "tracking": NUMBER,
}
LAYER = obj(
    {
        "text": {**NAME, "pattern": r"\S"},
        "image": NAME,
        **TEXT_FIELDS,
        "center": POINT,
        "rise": NUMBER,
        "opacity": UNIT,
        "blend": {"enum": ["prototype", "over"]},
        "glow": nullable(fields({**BLUR, "color": COLOR})),
    },
    ("center",),
    oneOf=[has("text"), has("image")],
    **when(has("text"), has("size"), {"not": {"anyOf": [{"required": [key]} for key in TEXT_FIELDS]}}),
)
TITLE = obj(
    {
        **FRAMES,
        "out_dir": nullable(TEXT),
        "start": NONNEGATIVE,
        "fade_in": NONNEGATIVE,
        "reference_width": POSITIVE,
        "shadow": nullable(fields(BLUR)),
        "layers": array(LAYER, minItems=1),
    },
    ("start", "layers"),
    **DIRECT,
)

SEQUENCE = {**FRAMES, "out_dir": nullable(TEXT), "reference_height": POSITIVE}
WIDTH = items(POSITIVE, NONNEGATIVE)
LINE = fields(
    {
        "glow_color": COLOR,
        "glow_width": WIDTH,
        "glow_blur": WIDTH,
        "glow_gain": array(NONNEGATIVE, 2),
        "core_color": COLOR,
        "core_width": WIDTH,
        "settle": COUNT,
    }
)
BAND = obj({"source": {"enum": ["main", "b", "c"]}, "shift": NUMBER}, ("source",))
BORDER = obj(
    {"left": NUMBER, "right": NUMBER, "seed": INTEGER, "steps": COUNT, "jag": NONNEGATIVE, "jag_x": NONNEGATIVE},
    ("left", "right", "seed", "steps", "jag"),
)
PANEL = fields(
    {
        "range": SPAN,
        "bands": array(BAND, minItems=2),
        "borders": array(BORDER, minItems=1, description="仕切りの数は帯の数より 1 つ少なくする。"),
    }
)
PANELS = obj(
    {
        **SEQUENCE,
        "frames_b_dir": nullable(NAME),
        "frames_c_dir": nullable(NAME),
        "panels": array(PANEL, minItems=1, uniqueItems=True),
        "line": nullable(LINE),
    },
    ("panels",),
    **DIRECT,
)
AFTERIMAGE = obj(
    {
        **SEQUENCE,
        "source": COUNT,
        "span": SPAN,
        "amount": POSITIVE,
        "decay_frames": POSITIVE,
        "threshold": {**NONNEGATIVE, "exclusiveMaximum": 1},
        "blur": POSITIVE,
        "color": array(UNIT, 3),
        "min_amount": NONNEGATIVE,
    },
    ("source", "span", "amount", "decay_frames", "threshold", "blur", "color"),
    **DIRECT,
)

EFFECT = {"mode": {"enum": ["over", "add"]}, "opacity": UNIT, "face_protection": UNIT, "feather_px": NONNEGATIVE}
COMPOSITE_FX = obj(
    {"effect_dir": NAME, **EFFECT, "update_ranges": nullable(array(SPAN, minItems=1))},
    dependentRequired={key: ["effect_dir"] for key in EFFECT},
)
