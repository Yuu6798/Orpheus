"""段取りと光のキー。入力ファイルの中に書く指定と、工程の parameters を区別する。"""

from .parameter_schema import (
    COUNT,
    INTEGER,
    NAME,
    NONNEGATIVE,
    NUMBER,
    POSITIVE,
    TEXT,
    UNIT,
    array,
    nullable,
    obj,
)

STAGE = obj(
    {"bone_prefix": {**TEXT, "default": "mixamorig:", "description": "骨名の先頭に付く文字列。空文字も指定可。"}}
)
LIGHTS = obj({}, description="光の指定は inputs.plan の光の段取り表に記入する。")
ORBIT = obj({}, description="カメラの指定は inputs.plan の段取り表に記入する。")
SHOTS = obj({}, description="画面上の位置やレンズは inputs.plan のショット表に記入する。")
RETIME = obj(
    {
        "fps": {**POSITIVE, "description": "出力の 1 秒当たりのコマ数。"},
        "motion_fps": {**POSITIVE, "description": "動きの元の 1 秒当たりのコマ数。"},
        "start": {**NUMBER, "default": 1, "description": "先頭に使う動きのコマ。小数も可。"},
        "frames": {**COUNT, "description": "出力するコマ数。"},
    },
    ("fps", "motion_fps", "frames"),
)

_GRID = obj(
    {
        "period": {**POSITIVE, "description": "1 拍の長さ（秒）。"},
        "k0_time": {**NUMBER, "description": "拍 0 の位置（秒）。"},
    },
    ("period", "k0_time"),
)
LIGHT_KEYS = obj(
    {
        "grid": _GRID,
        "fps": {**POSITIVE, "default": 30},
        "frames": {**nullable(COUNT), "description": "解析するコマ数。省略時は音源の末尾まで。"},
        "start": {**NONNEGATIVE, "default": 0, "description": "入力の読み始め（秒）。"},
        "song_start": {**NUMBER, "description": "曲の中での開始時刻（秒）。省略時は start と同じ。"},
        "n_fft": {**INTEGER, "minimum": 16, "maximum": 65536, "multipleOf": 2, "default": 2048},
        "bands": obj(
            {
                key: array(NONNEGATIVE, 2, default=pair)
                for key, pair in (("low", [30, 130]), ("mid", [300, 3000]), ("high", [5000, 16000]))
            },
            description="帯域ごとの下限と上限（Hz）。下限を上限より小さくする。",
        ),
        "release": obj(
            {key: {**UNIT, "default": value} for key, value in (("low", 0.78), ("mid", 0.86), ("high", 0.72))}
        ),
        "percentiles": array(
            {**NONNEGATIVE, "maximum": 100},
            2,
            default=[20, 99],
            description="正規化に使う下側と上側の百分位。小さい順に異なる値を 2 つ。",
        ),
        "kick_gain": {**NONNEGATIVE, "default": 3},
        "low_floor": {**UNIT, "default": 0.55},
    },
    ("grid",),
)

_DANCE = obj({"frame0": {**NUMBER, "default": 1}, "fps": {**POSITIVE, "default": 30}})
_CAMERA = obj(
    {
        "resolution": array(COUNT, 2, default=[1080, 1920], description="幅と高さ（画素）。"),
        "sensor_height": {**POSITIVE, "default": 36, "description": "センサーの高さ（mm）。"},
    }
)
SCOUT = obj(
    {
        "beats": array(INTEGER, 2, description="最初と最後の拍。最初を最後以下にする。grid も指定する。"),
        "grid": _GRID,
        "times": array(NUMBER, minItems=1, description="下見する時刻（秒）。beats や grid とは併用しない。"),
        "angles": array(NUMBER, minItems=1, default=[-90, -55, -25, 0, 25, 55, 90], description="方位角（度）。"),
        "el": {
            **NUMBER,
            "exclusiveMinimum": -90,
            "exclusiveMaximum": 90,
            "default": -4,
            "description": "仰角（度）。",
        },
        "dist": {**POSITIVE, "default": 3.1, "description": "距離（m）。"},
        "lens": {**POSITIVE, "default": 35, "description": "焦点距離（mm）。"},
        "aim": {**NAME, "default": "hips"},
        "aim_floor": {**nullable(NUMBER), "default": 0.75},
        "dz": {**NUMBER, "default": 0.22},
        "dance": _DANCE,
        "camera": _CAMERA,
    },
    oneOf=[
        {"required": ["beats", "grid"], "not": {"required": ["times"]}},
        {"required": ["times"], "not": {"anyOf": [{"required": ["beats"]}, {"required": ["grid"]}]}},
    ],
)

_VECTOR = array(NUMBER, 3)
_LIGHTS = obj(
    {"flash": NONNEGATIVE, "fade": NONNEGATIVE, "flash_color": _VECTOR},
    propertyNames=NAME,
    additionalProperties={"anyOf": [NUMBER, _VECTOR]},
)
_SHOT = obj(
    {
        "name": {**NAME, "description": "見本ごとに異なる名前。"},
        "f": {**INTEGER, "description": "踊りのコマ。見本どうしで重複不可。"},
        "offset": {**_VECTOR, "description": "基準点からの XYZ のずれ（m）。"},
        "aim": NAME,
        "focus": NAME,
        "lens": {**POSITIVE, "description": "焦点距離（mm）。"},
        "dz": {**NUMBER, "default": 0},
        "fstop": POSITIVE,
        "lights": _LIGHTS,
    },
    ("name", "f", "offset", "aim", "lens"),
    dependentRequired={"focus": ["fstop"]},
)
STILLS = obj(
    {
        "shots": array(_SHOT, minItems=1),
        "camera": _CAMERA,
        "base": {**NAME, "default": "hips"},
        "fps": {**POSITIVE, "default": 30},
        "lights": _LIGHTS,
        "clip_m": nullable(array(POSITIVE, 2, description="手前と奥の距離（m）。手前を奥より小さくする。")),
    },
    ("shots",),
)

_LANDING = obj(
    {
        "points": array(NAME, minItems=1),
        "window": COUNT,
        "drop": NONNEGATIVE,
        "fall": NONNEGATIVE,
        "still": NONNEGATIVE,
        "gap": NONNEGATIVE,
    },
    ("points", "window", "drop", "fall", "still", "gap"),
)
_EXTREME = obj(
    {
        "name": {**NAME, "description": "重複しない名前。"},
        "point": NAME,
        "axis": {**_VECTOR, "not": {"const": [0, 0, 0]}},
        "kind": {"enum": ["max", "min"]},
        "prominence": NONNEGATIVE,
        "gap": POSITIVE,
    },
    ("name", "point", "axis", "kind", "prominence", "gap"),
)
MOTION_MARKS = obj(
    {
        "dance": _DANCE,
        "landing": nullable(_LANDING),
        "extremes": nullable(array(_EXTREME, minItems=1)),
        "hits": nullable(array(NUMBER, description="打点の時刻（秒）。")),
    },
    anyOf=[
        {"required": [key], "properties": {key: {"not": {"type": "null"}}}}
        for key in ("landing", "extremes", "hits")
    ],
    description="着地・極値・打点のうち少なくとも 1 つを指定する。",
)
