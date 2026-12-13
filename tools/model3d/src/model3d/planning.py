"""Read a RecipeGraph without resolving any paths supplied inside it or executing steps."""

import json

from jsonschema import Draft202012Validator, validators

from . import contracts, ops, recipe
from .io import ToolError, read_json

# JSON Schema treats 3.0 as an integer. Recipe readers check the decoded Python
# type (with booleans excluded), so match them here without changing contracts.
_ParameterValidator = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda _, value: type(value) is int
    ),
)


def _concrete_errors(error):
    """省略可の値で、null と比較したために隠れた個々のエラーを取り出す。"""
    if error.validator == "anyOf" and error.instance is not None:
        choices = error.validator_value
        if len(choices) == 2 and {"type": "null"} in choices:
            null_branch = choices.index({"type": "null"})
            relevant = [item for item in error.context if item.schema_path and item.schema_path[0] != null_branch]
            if relevant:
                for item in relevant:
                    yield from _concrete_errors(item)
                return
    yield error


def _hint(error):
    """設定値や例外文を埋め込まず、定義側の条件だけで説明する。"""
    rule, limit = error.validator, error.validator_value
    if rule == "type" and isinstance(limit, str):
        return {
            "integer": "小数点のない整数で指定してください。",
            "number": "数値で指定してください。",
            "string": "文字列で指定してください。",
            "boolean": "true または false で指定してください。",
            "array": "配列で指定してください。",
            "object": "項目名と値の組で指定してください。",
            "null": "null を指定してください。",
        }.get(limit, "値の種類を確認してください。")
    if rule == "enum" and len(limit) <= 8:
        choices = "、".join(json.dumps(item, ensure_ascii=False) for item in limit)
        if len(choices) <= 96:
            return f"{choices} から選んでください。"
    if rule in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"):
        relation = {"minimum": "以上の", "exclusiveMinimum": "より大きい", "maximum": "以下の", "exclusiveMaximum": "未満の"}
        return f"{limit} {relation[rule]}値を指定してください。"
    if rule in ("minItems", "maxItems", "minLength", "maxLength"):
        unit = "個" if rule.endswith("Items") else "文字"
        bound = "以上" if rule.startswith("min") else "以下"
        return f"{limit} {unit}{bound}にしてください。"
    if rule == "additionalProperties" and error.schema.get("patternProperties"):
        return "指定できる項目名の形式を確認してください。"
    return {
        "required": "missing にある必須項目を追加してください。",
        "additionalProperties": "unknown にある項目の綴りや指定場所を確認してください。",
        "uniqueItems": "配列内で値が重複しています。",
        "enum": "選択肢を確認してください。",
        "oneOf": "指定方法を 1 つだけ選んでください。",
        "anyOf": "指定方法のいずれかに合わせてください。",
        "dependentRequired": "組み合わせて指定する項目を確認してください。",
    }.get(rule, "この項目の指定条件を確認してください。")


def _parameter_issues(schema, values):
    # Do not print raw values, command arguments, or jsonschema's instance dumps.
    issues, hints = [], []
    for parent in _ParameterValidator(schema).iter_errors(values):
        for error in _concrete_errors(parent):
            issue = {"path": list(error.absolute_path), "rule": error.validator}
            if error.validator == "required":
                issue["missing"] = sorted(set(error.validator_value) - set(error.instance))
            if error.validator == "additionalProperties" and not error.schema.get("patternProperties"):
                issue["unknown"] = sorted(set(error.instance) - set(error.schema.get("properties", {})))
            if issue not in issues:
                issues.append(issue)
                hints.append(_hint(error))
    return issues, hints


def _describe(step):
    operation = ops.get(step["operation"])
    capability = operation.capability
    dependencies = set(step.get("depends_on", []))
    for ref in step.get("inputs", {}).values():
        kind, source, *_ = recipe.parse_ref(ref)
        if kind == "step":
            dependencies.add(source)
    result = {
        "id": step["id"], "operation": operation.name, "depends_on": sorted(dependencies),
        "tools": list(capability.get("tools", ())),
        "external_process": capability.get("external_process_mode", "unknown"),
        "network": capability.get("network_mode", "unknown"),
    }
    for key in ("external_process_note", "network_note"):
        if key in capability:
            result[key] = capability[key]
    values = step.get("parameters", {})
    if "blender" in result["tools"] and values.get("addons") and result["network"] == "never":
        result.update(network="recipe-defined", network_note="明示した addons による通信はアドオンの実装次第。")
    settings = capability.get("parameters", {})
    status = settings.get("status", "undocumented")
    result["parameters"] = {"source": status, "checked": False}
    if status == "schema" and isinstance(settings.get("schema"), dict):
        issues, hints = _parameter_issues(settings["schema"], values)
        result["parameters"].update(checked=True, issues=issues)
        if hints:
            result["parameters"]["hints"] = hints
    return result


def plan_recipe(path):
    """Check only the recipe, declared graph and available inline parameter schemas."""
    from .executor import _check_selects

    data = read_json(path)
    problems = contracts.errors("recipe", data)
    if problems:
        # Schema error messages can contain entire steps including secrets in parameters.
        first = problems[0]
        location = "/".join(map(str, first.absolute_path)) or "(root)"
        if first.validator == "required":
            missing = sorted(set(first.validator_value) - set(first.instance))
            raise ToolError(f"recipe の {location} で必須項目が不足しています（{', '.join(missing)}）")
        raise ToolError(f"recipe の形式が違います（{location}、規則 {first.validator}）")
    ordered = recipe.order_steps(data)
    _check_selects(data, ordered)
    steps = [_describe(step) for step in ordered]
    return {
        "executed": False,
        "external_process_review": [s["id"] for s in steps if s["external_process"] != "never"],
        "network_review": [s["id"] for s in steps if s["network"] != "never"],
        "parameters_unchecked": [s["id"] for s in steps if not s["parameters"]["checked"]],
        "parameter_issues": [s["id"] for s in steps if s["parameters"].get("issues")],
        "scope": "レシピ内の参照、実行順、操作名、面選択、公開された引数スキーマを確認。素材・設定ファイル、実行環境、実行結果は未確認。"
                 "外部プロセスと通信の一覧には、設定により使う工程や未申告の工程も含みます。",
        "steps": steps,
    }
