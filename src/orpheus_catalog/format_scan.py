"""ソースから、`名前/版` の形の形式名と、それを書く所・確かめる所を拾う（ソース一式の開発用）。

登録簿（`formats.json`）の `writers`・`readers`・`key` はこの結果と一致させる。実行はせず構文木だけを読むので、変数を何段も
経由した形式名は拾えない。拾えない形にしないこと（定数を直に使う）も、登録漏れを防ぐ決まりの一部とする。
"""
from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable
from pathlib import Path

PATTERN = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*/\d+(?:\.\d+)?")
KEYS = ("schema_version", "schema", "format")
TOOL_SOURCES = ("tools/model3d/src", "tools/terpsichore/src", "tools/daedalus/src")
ROOTS = ("src/mv_pipeline", "src/orpheus_catalog", "scripts", *TOOL_SOURCES, "tools/gpu_job", "tools/preview")
NAMERS = {"format_name", "identify"}        # 形式を読む共通の関数


def _files(root: Path, pattern: str) -> list[Path]:
    """形式を探すファイル。tools/ の直下は、フォルダーに分けていない道具。"""
    return sorted({*(root / "tools").glob(pattern), *(path for base in ROOTS for path in (root / base).rglob(pattern))})


def _module(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    for prefix in (("src",), *(Path(base).parts for base in TOOL_SOURCES)):
        if tuple(parts[:len(prefix)]) == prefix:
            parts = parts[len(prefix):]
            break
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _constants(tree: ast.Module, known: dict[str, set[str]] | None = None) -> dict[str, set[str]]:
    """モジュールの上で決めた名前 → 形式名の集合（1 つの文字列、または並び・集合・辞書の鍵）。known は import した定数。"""
    found: dict[str, set[str]] = dict(known or {})
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value else []
        for target in targets:
            if isinstance(target, ast.Name):
                assert isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None
                names = _names(node.value, found, {})
                if names:
                    found[target.id] = names
                if isinstance(node.value, ast.Dict):        # SCHEMAS["mesh"] のように、鍵で引く表
                    for key, value in zip(node.value.keys, node.value.values, strict=True):
                        if isinstance(key, ast.Constant) and isinstance(key.value, str) and _names(value, found, {}):
                            found[f"{target.id}[{key.value}]"] = _names(value, found, {})
            elif isinstance(target, ast.Tuple) and isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple):
                for item, value in zip(target.elts, node.value.elts, strict=False):
                    if isinstance(item, ast.Name) and _names(value, found, {}):
                        found[item.id] = _names(value, found, {})
    return found


def _names(node: ast.AST, local: dict[str, set[str]], modules: dict[str, dict[str, set[str]]]) -> set[str]:
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) and PATTERN.fullmatch(node.value) else set()
    if isinstance(node, ast.Name):
        return local.get(node.id, set())
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return modules.get(node.value.id, {}).get(node.attr, set())
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Constant):
        return local.get(f"{node.value.id}[{node.slice.value}]", set())
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*(_names(item, local, modules) for item in node.elts)) if node.elts else set()
    if isinstance(node, ast.Dict):
        return set().union(*(_names(item, local, modules) for item in node.keys if item is not None)) if node.keys else set()
    if isinstance(node, ast.IfExp):
        return _names(node.body, local, modules) | _names(node.orelse, local, modules)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("frozenset", "set", "tuple", "list"):
        return set().union(*(_names(item, local, modules) for item in node.args)) if node.args else set()
    return set()


def _imports(nodes: Iterable[ast.AST], module: str, package: bool, exported: dict[str, dict[str, set[str]]]):
    """import した定数とモジュールの名前。"""
    local: dict[str, set[str]] = {}
    modules: dict[str, dict[str, set[str]]] = {}
    here = module.split(".") if package else module.split(".")[:-1]
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            base = here[:len(here) - node.level + 1] if node.level else []
            source = ".".join([*base, *(node.module.split(".") if node.module else [])])
            for alias in node.names:
                name = alias.asname or alias.name
                if source in exported and any(key.split("[")[0] == alias.name for key in exported[source]):
                    local.update({name + key[len(alias.name):]: value for key, value in exported[source].items()
                                  if key.split("[")[0] == alias.name})
                elif f"{source}.{alias.name}".lstrip(".") in exported:
                    modules[name] = exported[f"{source}.{alias.name}".lstrip(".")]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in exported:
                    modules[alias.asname or alias.name] = exported[alias.name]
    return local, modules


def _mentions_key(node: ast.AST) -> bool:
    """`x["schema_version"]`・`x.get("schema")`・`format_name(x)` のように、形式の欄を読む式か。"""
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Constant) and child.slice.value in KEYS:
            return True
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Attribute) and child.func.attr == "get" and child.args \
                    and isinstance(child.args[0], ast.Constant) and child.args[0].value in KEYS:
                return True
            called = child.func.attr if isinstance(child.func, ast.Attribute) else getattr(child.func, "id", None)
            if called in NAMERS:
                return True
    return False


def _const(schema: dict) -> list[str]:
    """JSON Schema が受け取る形式名（schema_version などの const か enum）。"""
    for key in KEYS:
        rule = schema.get("properties", {}).get(key)
        if isinstance(rule, dict):
            return [name for name in rule.get("enum", [rule.get("const")]) if isinstance(name, str) and PATTERN.fullmatch(name)]
    return []


def _inline_schemas(tree: ast.Module, names: dict[str, set[str]]):
    """ソースの中に辞書で書いた JSON Schema。(変数の名前, 形式名) を返す。"""
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Dict):
            fields = dict(_pairs(node.value))
            for key, rule in _pairs(fields.get("properties")):
                if key in KEYS:
                    for name in _names(dict(_pairs(rule)).get("const", rule), names, {}):
                        yield node.targets[0].id, name


def _pairs(node):
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if isinstance(key, ast.Constant):
                yield key.value, value


def _scan_dict(node: ast.Dict, where: str, local, modules, add) -> None:
    for key, value in zip(node.keys, node.values, strict=True):
        if not isinstance(key, ast.Constant):
            continue
        if key.value in KEYS:
            add(_names(value, local, modules), "writers", where)
            add(_names(value, local, modules), "keys", key.value)
        elif key.value == "const":        # JSON Schema の const は、受け取る版
            add(_names(value, local, modules), "readers", where)


def _scan_call(node: ast.Call, where: str, local, modules, kinds, add) -> None:
    called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
    if called == "spec_version" and len(node.args) > 1:
        add(_names(node.args[1], local, modules), "readers", where)
    if (
        called in ("validate", "load")
        and isinstance(node.func, ast.Attribute)
        and getattr(node.func.value, "id", "") == "contracts"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):      # model3d は種類の名前で確かめる
        add(kinds.get(f"SCHEMAS[{node.args[0].value}]", set()), "readers", where)
    for keyword in node.keywords:
        if keyword.arg in KEYS:
            found = _names(keyword.value, local, modules)
            add(found, "writers", where)
            add(found, "keys", keyword.arg)


def _scan_node(node: ast.AST, where: str, local, modules, kinds, add) -> None:
    if isinstance(node, ast.Constant):
        add(_names(node, {}, {}), "files", where)
    elif isinstance(node, ast.Dict):
        _scan_dict(node, where, local, modules, add)
    elif (
        isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Subscript)
        and isinstance(node.targets[0].slice, ast.Constant)
        and node.targets[0].slice.value in KEYS
    ):
        found = _names(node.value, local, modules)
        add(found, "writers", where)
        add(found, "keys", node.targets[0].slice.value)
    elif isinstance(node, ast.Compare):
        parts = [node.left, *node.comparators]
        if any(_mentions_key(part) for part in parts):
            add(set().union(*(_names(part, local, modules) for part in parts)), "readers", where)
    elif isinstance(node, ast.Call):
        _scan_call(node, where, local, modules, kinds, add)


def scan(root: str | Path) -> dict[str, dict[str, set[str]]]:
    """{形式名: {files, writers, readers, keys, schemas}}。files は形式名の字が出るファイル、schemas は JSON Schema の場所。"""
    root = Path(root)
    trees = {
        path: ast.parse(path.read_text(encoding="utf-8"))
        for path in _files(root, "*.py")
        if "tests" not in path.relative_to(root).parts
    }
    nodes = {path: list(ast.walk(tree)) for path, tree in trees.items()}
    imported = {path: [node for node in found if isinstance(node, (ast.Import, ast.ImportFrom))] for path, found in nodes.items()}
    exported = {_module(path, root): _constants(tree) for path, tree in trees.items()}
    for _ in range(3):          # __init__ から出し直した定数と、それを並べた表も解く
        for path, tree in trees.items():
            name = _module(path, root)
            local, _ = _imports(imported[path], name, path.name == "__init__.py", exported)
            exported[name] = _constants(tree, local)
    result: dict[str, dict[str, set[str]]] = {}

    def add(names, field, value):
        for name in names:
            result.setdefault(name, {k: set() for k in ("files", "writers", "readers", "keys", "schemas")})[field].add(value)

    for path in _files(root, "*.schema.json"):
        add(_const(json.loads(path.read_text(encoding="utf-8"))), "schemas", path.relative_to(root).as_posix())
    kinds = exported.get("model3d", {})
    for path, tree in trees.items():
        name, where = _module(path, root), path.relative_to(root).as_posix()
        local, modules = _imports(imported[path], name, path.name == "__init__.py", exported)
        local = {**local, **exported[name]}
        for variable, format_name in _inline_schemas(tree, local):
            add({format_name}, "schemas", f"{where}:{variable}")
        for node in nodes[path]:
            _scan_node(node, where, local, modules, kinds, add)
    return result
