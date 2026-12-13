"""操作の parameters 用の JSON Schema。ファイルの内容や値どうしの大小は実行時に調べる。"""

NUMBER = {"type": "number"}
POSITIVE = {**NUMBER, "exclusiveMinimum": 0}
NONNEGATIVE = {**NUMBER, "minimum": 0}
UNIT = {**NONNEGATIVE, "maximum": 1}
INTEGER = {"type": "integer"}
COUNT = {**INTEGER, "minimum": 1}
INDEX = {**INTEGER, "minimum": 0}
TEXT = {"type": "string"}
NAME = {**TEXT, "minLength": 1}
FLAG = {"type": "boolean"}


def obj(properties, required=(), **constraints):
    schema = {"type": "object", "properties": properties, "additionalProperties": False, **constraints}
    if required:
        schema["required"] = list(required)
    return schema


def array(items, length=None, **constraints):
    schema = {"type": "array", "items": items, **constraints}
    if length is not None:
        schema["minItems"] = schema["maxItems"] = length
    return schema


def nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def parameters(schema):
    """実行方法やツール選択を変えずに capability に重ねる。"""
    return {"parameters": {"status": "schema", "schema": schema}}


def fields(properties, **constraints):
    """記載したキーをすべて必須にする。"""
    return obj(properties, properties, **constraints)


def items(*schemas, **constraints):
    """位置ごとに要件の違う固定長の配列。"""
    return {"type": "array", "prefixItems": list(schemas), "minItems": len(schemas), "items": False, **constraints}


def has(key, schema=None):
    """該当する値が明示されている場合。省略時の既定値は各操作に従う。"""
    return {"required": [key], "properties": {key: schema if schema is not None else {"not": {"type": "null"}}}}


def when(condition, then, otherwise=None):
    rule = {"if": condition, "then": then}
    if otherwise is not None:
        rule["else"] = otherwise
    return rule


POINT = array(NUMBER, 2)
VECTOR = array(NUMBER, 3)
RGB = array({**NONNEGATIVE, "maximum": 255}, 3)
BLENDER = {
    "blender": {**nullable(NAME), "description": "Blender のパス。--tool blender=PATH で渡す場合は省略。"},
    "timeout": {**nullable(POSITIVE), "description": "実行時間の上限（秒）。"},
}
EXTENSIONS = {
    **BLENDER,
    "addons": nullable(
        array(
            {"type": "string", "pattern": r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$"}, uniqueItems=True
        )
    ),
    "blender_extensions": {**NAME, "description": "拡張機能のフォルダー。レシピからの相対パスも可。"},
}
NAMES = array(NAME, minItems=1, uniqueItems=True)
IMAGE_SIZE = array({**COUNT, "maximum": 16384}, 2, description="[幅, 高さ]（画素）。")


def view(*directions):
    """正射影の視点（texture.check_view）。"""
    return fields(
        {
            "from": {"enum": list(directions) or ["-Y", "+Y", "-X", "+X"]},
            "center": {**POINT, "description": "中心の [右, 上]（m）。"},
            "span": {**POSITIVE, "description": "縦に入る長さ（m）。"},
            "size": IMAGE_SIZE,
        }
    )
