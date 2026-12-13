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
