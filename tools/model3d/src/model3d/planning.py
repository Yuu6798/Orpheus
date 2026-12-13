"""Read a RecipeGraph without resolving any paths supplied inside it or executing steps."""

from jsonschema import Draft202012Validator

from . import contracts, ops, recipe
from .io import ToolError, read_json


def _parameter_issues(schema, values):
    # Do not print raw values, command arguments, or jsonschema's instance dumps.
    issues = []
    for error in Draft202012Validator(schema).iter_errors(values):
        issue = {"path": list(error.absolute_path), "rule": error.validator}
        if error.validator == "required":
            issue["missing"] = sorted(set(error.validator_value) - set(error.instance))
        if error.validator == "additionalProperties" and not error.schema.get("patternProperties"):
            issue["unknown"] = sorted(set(error.instance) - set(error.schema.get("properties", {})))
        if issue not in issues:
            issues.append(issue)
    return issues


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
        issues = _parameter_issues(settings["schema"], values)
        result["parameters"].update(checked=True, issues=issues)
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
