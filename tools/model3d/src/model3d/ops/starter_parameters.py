"""同梱デモの工程に渡す parameters の案内。ファイルや工程間の条件は実行時に調べる。"""
from typing import Any


def _local(properties, *, required=(), description="", **constraints):
    schema = {"type": "object", "properties": properties, "additionalProperties": False, **constraints}
    if required:
        schema["required"] = list(required)
    if description:
        schema["description"] = description
    return {"network_mode": "never", "external_process_mode": "never",
            "parameters": {"status": "schema", "schema": schema}}


_PAIR = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_UNITS = {"enum": ["m", "cm", "mm"], "default": "m", "description": "メッシュに記す長さの単位。値を換算しない。"}
_SELECTION = {"type": "array", "items": {"type": "integer", "minimum": 0},
              "description": "対象とする頂点番号。工程の select とは併用しない。"}
_DIRECTIONS = {
    "type": "array", "minItems": 1,
    "items": {"type": "array", "minItems": 3, "maxItems": 3,
              "items": {"type": "number"}, "not": {"const": [0, 0, 0]}},
    "description": "内外を調べる光線の方向。省略時は既定の 3 本。同数を外と数えるため奇数本を推奨。",
}
_CHECK = {
    "strict": {"type": "boolean", "default": False, "description": "検査で不合格のときに工程を止める。"},
    "report_only": {"type": "boolean", "default": False,
                    "description": "測定結果だけを残し、工程の状態は変えない。strict より優先。"},
}
_RATIO = {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.85,
          "description": "正方形の一辺に対する前景の長辺の比。小さくするほど余白が広がる。"}

EXTRUDE = _local({
    "height": {"type": "number", "not": {"const": 0}, "description": "Z 方向への押し出し量。負なら下へ。"},
    "profile": {"type": "array", "minItems": 3, "items": _PAIR,
                "description": "凸断面の頂点列。inputs.profile にファイルを渡す場合はそちらを優先。"},
    "twist_deg": {"type": "number", "default": 0, "description": "上端までの回転角（度）。"},
    "twist_rad": {"type": "number", "description": "ラジアン指定。0 以外の twist_deg と併用しない。"},
    "steps": {"type": "integer", "minimum": 1, "default": 1, "description": "分割数。回転がなければ 1 段。"},
    "offset": {**_PAIR, "default": [0, 0], "description": "上端での XY の移動量。"},
    "name": {"type": "string"}, "units": _UNITS,
}, required=("height",), description="断面を inputs.profile か parameters.profile で渡す。",
    dependentSchemas={"twist_rad": {"properties": {"twist_deg": {"const": 0}}}})

WELD = _local({
    "distance": {"type": "number", "exclusiveMinimum": 0, "description": "結合する頂点間の距離の上限。"},
    "center": {"enum": ["mean", "first"], "default": "mean", "description": "結合先を平均か先頭の頂点にする。"},
    "selection": _SELECTION,
    "use_selection": {"type": "boolean", "default": False,
                      "description": "selection を省略した場合に保存済みの選択を使う。工程の select とは併用しない。"},
}, required=("distance",), description="リグも扱う場合は入力・出力の両方に rig が必要。")

STRUCTURE = _local({
    **_CHECK,
    "required_bone_roles": {"oneOf": [{"enum": ["preset", "humanoid"]}, {"type": "array", "items": {"type": "string"}}],
                            "description": "必須の骨の役割。preset を選ぶ場合は工程にプリセットが必要。"},
    "tolerance": {"type": "number", "default": 0.001, "description": "頂点ごとのウェイト合計と 1 との差の許容値。"},
})

_PARTS = {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}, "description": "mesh の parts の名前。"}
PENETRATION = _local({
    **_CHECK, "directions": _DIRECTIONS,
    "search": {"enum": ["grid", "all"], "default": "grid", "description": "候補を格子で絞るか、総当たりで調べる。"},
    "method": {"enum": ["vertices", "surfaces", "both"], "default": "vertices", "description": "頂点が中にあるか、面どうしの突き抜けか、両方か。"},
    "tolerance": {"type": "number", "minimum": 0, "default": 1e-6, "description": "これ以下の深さは触れているだけとみなす。"},
    "exclude": {"type": "object", "additionalProperties": False, "properties": {"mesh": _PARTS, "collider": _PARTS}},
    "intended": {"type": "array", "items": {
        "type": "object", "required": ["name", "mesh", "collider"], "additionalProperties": False,
        "properties": {"name": {"type": "string", "minLength": 1}, "mesh": _PARTS, "collider": _PARTS,
                       "max_depth": {"type": "number", "minimum": 0},
                       "kinds": {"type": "array", "minItems": 1, "items": {"enum": ["cross", "contained"]}, "default": ["cross"],
                                 "description": "許す種類。突き抜けか、まるごと中に入った部分か。"}}},
        "description": "意図した接触の宣言。"},
    "x_expect": {"type": "string", "description": "デモで期待する結果のメモ。判定には使わない。"},
})

PUSH_OUT = _local({
    "clearance": {"type": "number", "minimum": 0, "description": "閉じた相手の表面から取る余裕。メッシュと同じ単位。"},
    "pad_outside": {"type": "boolean", "default": True, "description": "外にある頂点にも余裕を確保する。"},
    "concave": {"type": "boolean", "default": False, "description": "凹んだ相手で、中に残った頂点と余裕の足りない頂点の出口を探し直す。"},
    "selection": _SELECTION, "directions": _DIRECTIONS,
    "space": {"type": "string", "default": "unknown", "description": "工程に space がない場合の移動量の座標系。"},
}, required=("clearance",))

NO_PARAMETERS = _local({})
PREPARE_REFERENCE = _local({"foreground_ratio": _RATIO})

_FILENAME = {"type": "string", "minLength": 1}
_BACKEND = {
    "type": "object", "required": ["tool", "version", "argv", "outputs"],
    "properties": {
        "tool": {"type": "string", "minLength": 1}, "version": {"type": "string", "minLength": 1},
        "argv": {"type": "array", "minItems": 1, "prefixItems": [_FILENAME], "items": {"type": "string"},
                 "description": "先頭は存在する実行ファイルの絶対パス。信頼できるプログラムだけを指定する。"},
        "outputs": {"type": "object", "required": ["obj"],
                    "properties": {"obj": _FILENAME, "glb": _FILENAME, "result": _FILENAME},
                    "description": "生成器が out_dir に書くファイル名。"},
        "kind": {"enum": ["single_view", "multi_view", "stand_in"], "default": "single_view"},
    },
}

INITIAL_MODEL: dict[str, Any] = {
    **_local({
        "backend": {"oneOf": [_FILENAME, _BACKEND],
                    "description": "生成器の設定。レシピ基準の JSON ファイルか、設定オブジェクトを渡す。"},
        "foreground_ratio": _RATIO,
        "resolution": {"type": "integer", "minimum": 8, "default": 128},
        "density_threshold": {"type": "number", "default": 25.0},
        "seed": {"type": "integer", "default": 20261103},
        "cwd": {"type": "string", "description": "生成器の作業ディレクトリ。"},
        "timeout": {"type": "number", "description": "生成器の実行時間の上限（秒）。"},
        "name": {"type": "string", "description": "省略時は initial_ と生成器名をつなぐ。"},
        "units": _UNITS,
    }, required=("backend",), description="設定した生成器を別プロセスで実行する。常に結果の確認が必要。"),
    "tools": ["configured-process"], "network_mode": "recipe-defined", "external_process_mode": "always",
    "network_note": "設定で選ぶ生成器の実装と設定次第。同梱の stand_in はローカルで動く。",
    "external_process_note": "backend の argv で指定した実行ファイルを起動する。",
}
