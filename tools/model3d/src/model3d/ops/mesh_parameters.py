"""レシピで直接指定する形状処理の引数。素材の中身やファイル間の関係は実行時に確かめる。"""

from .starter_parameters import _local


_NAME = {"type": "string", "minLength": 1}
_ITERATIONS = {"type": "integer", "minimum": 0}
_WELD = {"type": "number", "exclusiveMinimum": 0}
_NONZERO = {"type": "number", "not": {"const": 0}}
_AXIS = {"enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]}
_AXES = {
    "type": "object", "additionalProperties": False, "required": ["up", "forward"],
    "properties": {"up": _AXIS, "forward": _AXIS},
    "description": "up と forward は直交する向き。例は +Z と -Y。",
    "allOf": [
        {"not": {"properties": {key: {"enum": ["+" + axis, "-" + axis]} for key in ("up", "forward")}}}
        for axis in "XYZ"
    ],
}


IMPORT = _local({
    "name": _NAME,
    "units": {"enum": ["m", "cm", "mm"], "description": "読み込んだ単位を上書きする。座標は換算しない。"},
})
IMPORT_PARTS = _local({"part": {**_NAME, "description": "部品一覧にある名前。"}}, required=("part",))
SMOOTH = _local({
    "iterations": _ITERATIONS,
    "weld": {**_WELD, "description": "重なる頂点をまとめる距離。省略時は 0.00001 m を入力の単位に換算する。"},
}, required=("iterations",))
SMOOTH_PARTS = _local({
    "iterations": {
        "oneOf": [_ITERATIONS, {"type": "object", "additionalProperties": _ITERATIONS}],
        "description": "全部品で同じ回数、または各部品名と回数の辞書。部品の過不足は実行時に確かめる。",
    },
    "weld": {**_WELD, "default": 0.00001},
}, required=("iterations",))
FILL = _local({
    "max_sides": {"type": "integer", "minimum": 0, "default": 0, "description": "辺の数の上限。0 は上限なし。"},
    "cap": {"enum": ["polygon", "fan"], "default": "polygon"},
    "orient": {"type": "boolean", "default": True},
    "part": {"type": ["string", "null"], "minLength": 1, "description": "追加する面の部品名。"},
})
TRANSFER = _local({
    "max_distance": {"type": ["number", "null"], "minimum": 0},
    "cell": {"type": ["number", "null"], "exclusiveMinimum": 0},
}, description="出力には labels または mesh が必要。移し先が npz のときは labels を使う。")
TRANSFORM = _local({
    "to_units": {"enum": ["m", "cm", "mm", None]},
    "to_axes": {"oneOf": [_AXES, {"type": "null"}]},
    "scale": {"oneOf": [_NONZERO, {"type": "array", "items": _NONZERO, "minItems": 3, "maxItems": 3}, {"type": "null"}]},
    "rotate_z_deg": {"type": "number", "default": 0},
    "translate": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
}, description="単位換算、軸の変換、拡大縮小、Z 軸まわりの回転、平行移動の順。移動量は換算後の単位で指定する。")
EXTRACT = _local({}, description="工程に select.mesh とレシピに semantic_map が必要。parameters には書かない。")
