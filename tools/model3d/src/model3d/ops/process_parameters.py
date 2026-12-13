"""引数の形だけを調べる。設定ファイルも台本も実行ファイルも開かない。"""

from ..blender_adapter.launcher import ADDON_MODULE


_PATH = {"type": "string", "minLength": 1}
_COMMON = {"cwd": {**_PATH, "description": "実行時の作業フォルダー。"},
           "timeout": {"type": ["number", "null"], "exclusiveMinimum": 0, "description": "実行時間の上限（秒）。"}}
_MODULE = {"type": "string", "pattern": "^" + ADDON_MODULE.pattern + "(?![\\s\\S])"}
_CONFIG = {
    # string のときはパス、object のときは必須キーを個別に報告する。
    "type": ["string", "object"], "minLength": 1, "required": ["tool", "version", "argv"],
    "properties": {
        "tool": {"type": "string", "minLength": 1},
        "version": {"type": ["string", "number"], "minLength": 1, "not": {"const": 0}},
        "argv": {"type": "array", "minItems": 1, "prefixItems": [_PATH], "items": {"type": "string"},
                 "description": "先頭は実行ファイルの絶対パス。実行環境でパスを確認する。"},
    },
}


def _parameters(required, fields, description):
    return {"status": "schema", "schema": {
        "type": "object", "required": [required], "additionalProperties": False,
        "properties": {**_COMMON, **fields}, "description": description,
    }}


PROCESS = _parameters("config", {
    "config": {**_CONFIG, "description": "設定のパスまたは設定の本体。plan は指定先のファイルを読まない。"},
    "placeholders": {"type": "object", "description": "argv で置換する名前と値。"},
    "review_note": {"type": ["string", "null"], "pattern": r"\S", "description": "要確認として記録する内容。"},
}, "別プロセスで実行する。引数や送信先を確認し、信頼できるプログラムだけを指定する。")

BLENDER = _parameters("script", {
    "script": {**_PATH, "description": "Blender で実行する Python の台本。"},
    "blender": {**_PATH, "description": "Blender の実行ファイル。--tool blender=PATH でも指定できる。"},
    "blend": {**_PATH, "description": "開く .blend。入力 blend を優先する。"},
    "args": {"type": "array", "description": "各要素を文字列として台本に渡す。"},
    "factory_startup": {"type": "boolean", "default": True},
    "background": {"type": "boolean", "default": True},
    "addons": {"type": ["array", "null"], "items": _MODULE, "uniqueItems": True},
    "blender_extensions": {**_PATH, "description": "Blender 拡張機能のフォルダー。"},
}, "指定する台本とアドオンの実装を確認する。plan は存在や動作を確かめない。")
