"""目の作り直しに使う工程の parameters。入力モデルとの照合は各操作で行う。"""


def _obj(fields, required=(), **extra):
    schema = {"type": "object", "properties": fields, "additionalProperties": False, **extra}
    if required:
        schema["required"] = list(required)
    return schema


def _pair(item, **extra):
    return {"type": "array", "items": item, "minItems": 2, "maxItems": 2, **extra}


def _list(item):
    return {"type": "array", "minItems": 1, "items": item}


_NUMBER = {"type": "number"}
_POSITIVE = {**_NUMBER, "exclusiveMinimum": 0}
_TEXT = {"type": "string", "minLength": 1}
_RANGE = _pair(_NUMBER, description="小さい値、大きい値の順。単位は m。")
_POINT = {"type": "array", "items": _NUMBER, "minItems": 3, "maxItems": 3, "description": "座標 [x, y, z]（m）。"}
_LR = _obj({"R": _TEXT, "L": _TEXT}, ("R", "L"))
_BONES = {**_LR, "description": "左右の目の骨を別の名前で指定。省略時は VRM の人型の骨の割り当てを使う。"}
_WINDOW = _obj({"x": _RANGE, "z": _RANGE, "y": {**_NUMBER, "description": "中心の y の上限。"}}, ("x", "z", "y"))
_FIND = _obj({"x": _RANGE, "z": _RANGE, "front_y": _NUMBER}, ("x", "z", "front_y"))

_CHECK = _obj({
    "front_y": {**_NUMBER, "description": "正面に描く三角形を絞る手前の頂点の y の上限（m）。"},
    "window": {**_WINDOW, "description": "目のまわりの部品の中心を探す範囲。"},
    "eyes": _obj({"find": _FIND}, ("find",), description="片目ごとに扇の中心を探す範囲。x は内側から外側。"),
    "sections": _obj({"x": _list(_NUMBER), "z": _list(_NUMBER), "y": _RANGE}, description="縦と横の断面の位置。"),
    "top": _obj({"x": _RANGE, "y": _RANGE, "z": _NUMBER}, description="上から見る断面の範囲と高さ。"),
    "bones": {"type": "array", "items": _obj({"name": _TEXT, "head": _POINT, "tail": _POINT}, ("head", "tail"))},
    "resolution": {**_POSITIVE, "default": 0.0001, "description": "正面の 1 画素の幅（m）。"},
    "section_pixel": {**_POSITIVE, "default": 0.00005, "description": "断面の 1 画素の幅（m）。"},
    "top_pixel": {**_POSITIVE, "default": 0.00025, "description": "上から見た断面の 1 画素の幅（m）。"},
    "margin": {**_POSITIVE, "default": 0.005, "description": "断面の窓を広げる幅（m）。"},
}, ("front_y", "window", "eyes"))

CHECK = {"network_mode": "never", "external_process_mode": "never",
         "parameters": {"status": "schema", "schema": _CHECK}}


def _blender(fields, required=(), *, vrm=True, description=""):
    common = {
        "blender": {**_TEXT, "description": "実行ファイルのパス。--tool blender=PATH で渡す場合は省略。"},
        "blender_extensions": {**_TEXT, "description": "拡張機能のフォルダー。レシピからの相対パスも可。"},
        "addons": {"type": "array", "uniqueItems": True, "default": ["bl_ext.user_default.vrm"] if vrm else [],
                   "items": {"type": "string", "pattern": r"^[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)*$"}},
        "timeout": {**_POSITIVE, "description": "実行時間の上限（秒）。"},
    }
    if vrm:
        common["armature"] = {**_TEXT, "description": "アーマチュアの名前。"}
    schema = _obj({**fields, **common}, required, description=description)
    return {"tools": ["blender"], "network_mode": "never", "external_process_mode": "always",
            "external_process_note": "指定した Blender で実行。事前にアドオンと設定を確認する。",
            "parameters": {"status": "schema", "schema": schema}}


RIG = _blender({"bones": _BONES}, description="両目の球の中心を入力 geometry から読む。VRM Add-on が必要。")
LOOK = _blender({
    "slide": _obj({"horizontal": _POSITIVE, "vertical": _POSITIVE}, ("horizontal", "vertical"),
                  description="最大の視線で瞳が滑る量（m）。"),
    "input_max": {**_POSITIVE, "maximum": 180, "description": "視線の入力角の上限（度）。"},
}, ("slide", "input_max"), description="VRM Add-on が必要。瞳の移動量と入力角に既定値はない。")

_AMOUNTS = {
    "lid_front": {**_POSITIVE, "description": "まぶたとして扱う手前の距離（m）。"},
    "lid_margin": {**_POSITIVE, "description": "目の板からまぶたを離す距離（m）。"},
    "close_below": {**_NUMBER, "description": "下まぶたの縁より下まで閉じる量（m）。"},
    "close_reach": {**_POSITIVE, "maximum": 1, "description": "元のまばたきで閉じる割合。"},
    "close_max_scale": {**_NUMBER, "minimum": 1, "description": "閉じる動きの倍率の上限。"},
    "wide_up": {**_POSITIVE, "description": "見開くときの上まぶたの移動量（m）。"},
    "wide_down": {**_POSITIVE, "description": "見開くときの下まぶたの移動量（m）。"},
    "iris_small": {**_POSITIVE, "description": "小さくするときの瞳の倍率。"},
    "iris_lift": {**_POSITIVE, "description": "瞳の持ち上げ量（m）。"},
    "iris_stretch": _pair(_POSITIVE, description="伸ばすときの横、縦の倍率。"),
    "iris_squash": _pair(_POSITIVE, description="つぶすときの横、縦の倍率。"),
    "side_fade": {**_POSITIVE, "description": "目の外で動きを減らす幅（m）。"},
    "bump_power": {**_POSITIVE, "description": "目頭と目尻に向かって動きを減らす指数。"},
    "upper_fall": {"type": "array", "minItems": 2, "maxItems": 2, "prefixItems": [_NUMBER, _POSITIVE],
                   "description": "縁から減らし始める距離、減らす幅（m）。"},
    "lower_fall": {**_POSITIVE, "description": "下側で減らす幅（m）。"},
}
_PREFIXES = {"wide": "eye_wide_", "small": "iris_small_", "stretch": "iris_wide_", "squash": "iris_squash_"}
_COMBINED = _obj({
    "tolerance_m": {**_NUMBER, "minimum": 0},
    "keys": {"type": "object", "minProperties": 1, "propertyNames": _TEXT,
             "additionalProperties": _pair(_TEXT, uniqueItems=True),
             "description": "両目のキー名ごとに異なる片目のキー名を 2 つ指定。合成先を元キーにしない。"},
}, ("tolerance_m", "keys"))
KEYS = _blender({
    **_AMOUNTS,
    "blink": {**_LR, "default": {"R": "blink_R", "L": "blink_L"}},
    "smile": {"oneOf": [_LR, {"const": False}], "default": {"R": "blink_smile_R", "L": "blink_smile_L"},
              "description": "笑顔の閉じ目。false で補正を省く。"},
    "combined_blink": _COMBINED,
    "names": _obj(dict.fromkeys(_PREFIXES, _TEXT), _PREFIXES, default=_PREFIXES,
                  description="新しい形状キーの接頭辞。異なる名前にする。"),
}, _AMOUNTS, vrm=False, description="量と形はモデルごとに指定。geometry には左右の lid_vertices が必要。")

_LABEL = {"type": "string", "pattern": "^[A-Za-z0-9_.+-]+$",
          "description": "画像名の一部。別の姿勢・向きの組み合わせと重ならない名前にする。"}
_COLOUR = {"type": "array", "minItems": 3, "maxItems": 3, "items": {**_NUMBER, "minimum": 0, "maximum": 1},
           "description": "リニア RGB の 3 値。"}
_POSE = _obj({
    "name": _LABEL, "gaze": _pair(_NUMBER, default=[0, 0], description="瞳が滑る量 [横, 縦]（m）。"),
    "keys": {"type": "object", "propertyNames": _TEXT, "default": {},
             "additionalProperties": {**_NUMBER, "minimum": -10, "maximum": 10}},
}, ("name",))
_VIEW = _obj({
    "name": _LABEL, "target": _POINT,
    "yaw": {**_NUMBER, "description": "横からの角度（度）。"},
    "pitch": {**_NUMBER, "minimum": -89, "maximum": 89, "description": "上下の角度（度）。"},
    "span": {**_POSITIVE, "description": "画面の横に入る幅（m）。"},
    "distance": {**_POSITIVE, "default": 0.5, "description": "狙う点からカメラまでの距離（m）。"},
}, ("name", "target", "yaw", "pitch", "span"))
SHEET = _blender({
    "poses": _list(_POSE), "views": _list(_VIEW), "bones": _BONES,
    "paint": {"oneOf": [{"type": "boolean"}, _obj({"plate": _COLOUR, "iris": _COLOUR}, ("plate", "iris"))],
              "description": "true で板を赤紫、瞳を緑に着色。着色時には左右の plate_vertices が必要。"},
    "size": _pair({"type": "integer", "minimum": 16, "maximum": 4096}, default=[960, 540],
                  description="各画像の幅、高さ（px）。"),
    "background": {**_COLOUR, "default": [0.40, 0.39, 0.38]},
    "aa": {"enum": ["OFF", "FXAA", "5", "8", "11", "16", "32"], "default": "8"},
    "hide": {"type": "array", "items": _TEXT, "default": [], "description": "描かない物体。頭は除外不可。"},
    "cell": {"type": "integer", "minimum": 16, "default": 480,
             "description": "並べる画像の幅（px）。縦横比を保って縮めた高さが 3 px 以上必要。"},
    "quality": {"type": "integer", "minimum": 1, "maximum": 100, "default": 90},
    "font": {**_TEXT, "description": "ラベルの書体ファイル。レシピからの相対パスも可。"},
    "font_size": {"type": "integer", "minimum": 4, "default": 16},
}, ("poses", "views"), description="姿勢と向きの組み合わせごとに描く。名前の重複と出力サイズは実行前にも照合する。")
