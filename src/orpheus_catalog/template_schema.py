"""Generate examples for registered Orpheus schemas, checking choices against their constraints."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

Schema = Mapping[str, Any]

_VOCAB_FIELDS = {
    "bone": "bones",
    "joint": "bones",
    "root_bone": "bones",
    "joints": "bones",
    "material": "materials",
    "mat": "materials",
    "part": "parts",
    "mesh_part": "parts",
    "expression": "expressions",
    "morph": "expressions",
    "view": "views",
    "pose": "poses",
    "animation": "animations",
    "region": "regions",
}


def _context(name: str, vocab: Schema) -> Any:
    key = _VOCAB_FIELDS.get(name, name)
    items = vocab.get(key)
    if items and key in _VOCAB_FIELDS.values():
        return items[:4] if name in (key, "joints") else items[0]
    if name in ("width", "height", "duration_s", "duration"):
        key = "duration_s" if name == "duration" else name
        return next((media[key] for media in vocab.get("media", ()) if key in media), None)
    return None


def _combine(base: Schema, extra: Schema) -> dict[str, Any]:
    """Keep fields of the parent when a branch refines a property or adds required keys."""
    merged = {**base, **extra}
    if "required" in extra:
        merged["required"] = list(dict.fromkeys([*base.get("required", ()), *extra["required"]]))
    if isinstance(base.get("items"), Mapping) and isinstance(extra.get("items"), Mapping):
        merged["items"] = _combine(base["items"], extra["items"])
    if "properties" in extra:
        props = dict(base.get("properties", {}))
        for name, value in extra["properties"].items():
            props[name] = _combine(props[name], value) if name in props else value
        merged["properties"] = props
    return merged


def _resolve(node: Schema, root: Schema) -> Schema:
    ref = node.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return node
    current = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if key not in current:  # Some old versions reference absent, optional definitions.
            return node
        current = current[key]
    return _combine(current, {k: v for k, v in node.items() if k != "$ref"})


def _kind(node: Schema) -> str | None:
    kind = node.get("type")
    if isinstance(kind, list):
        return next((t for t in kind if t != "null"), "null")
    if kind:
        return kind
    if "properties" in node or "required" in node or "minProperties" in node:
        return "object"
    if "items" in node or "prefixItems" in node:
        return "array"
    return None


def _guide_entry(node: Schema, pointer: str, required: bool) -> dict[str, Any]:
    keys = (
        "type",
        "const",
        "default",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "minProperties",
        "multipleOf",
    )
    entry = {"pointer": pointer, "required": required, **{k: node[k] for k in keys if k in node}}
    if "enum" in node:
        entry["enum"] = node["enum"][:20]
    desc = node.get("description") or node.get("title")
    if desc:
        entry["description"] = desc.strip()[:160]
    return entry


def _string(node: Schema, name: str, index: int) -> str:
    # Common patterns in the registry. Digests and paths are placeholders, never provenance.
    suffix = str(index) if index else ""
    choices = (
        f"<{name.upper() or 'VALUE'}{suffix}>",
        f"example{index}",
        "0" * 64,
        "eval.example",
        "2000-01-01",
        "#000000",
        "mv.demo",
        "1:1",
        "ph1",
        "1k",
        "sin(1.00Hz)",
        "$inputs.source",
        "frame_{frame:04d}.png",
        "{arm}",
        "{side}",
        "{side}_{finger}_{part}",
        "0,1",
        "0",
    )
    for value in choices:
        value = value.ljust(node.get("minLength", 0), "0")[: node.get("maxLength")]
        if re.search(node.get("pattern", ""), value):
            return value
    return choices[0]


def _number(node: Schema, kind: str, index: int) -> float | int:
    low = node.get("minimum", node.get("exclusiveMinimum", 0))
    high = node.get("maximum", node.get("exclusiveMaximum", math.inf))
    value = min(low + index if "minimum" in node or kind == "integer" else 1 + index, high)
    if "exclusiveMinimum" in node:
        value = min(low + 1, (low + high) / 2)
    if "exclusiveMaximum" in node and value >= high:
        value = high - 1
    if node.get("not", {}).get("const") == value:
        value += 1
    if kind == "integer":
        value = math.ceil(value)
    if unit := node.get("multipleOf"):
        value = math.ceil(value / unit) * unit
    return value


def _property(node: Schema, key: str) -> Schema:
    if key in node.get("properties", {}):
        return node["properties"][key]
    for pattern, constraints in node.get("patternProperties", {}).items():
        if re.search(pattern, key):
            return constraints
    extra = node.get("additionalProperties")
    return extra if isinstance(extra, Mapping) else {}


class _Example:
    def __init__(self, schema: Schema, vocab: Schema):
        from jsonschema.validators import validator_for

        self.root = schema
        self.vocab = vocab
        self.validator = validator_for(schema)(schema)
        self.guide: dict[str, dict[str, Any]] = {}

    def valid(self, node: Schema, value: Any) -> bool:
        return self.validator.evolve(schema=node).is_valid(value)

    def obj(self, node: Schema, path: str, index: int) -> dict[str, Any]:
        required = list(node.get("required", ()))
        props = node.get("properties", {})
        keys = list(required)
        for name, prop in props.items():
            subpath = f"{path}/{name}"
            if name in required:
                continue
            if not path or len(self.guide) < 80:
                self.guide[subpath] = _guide_entry(_resolve(prop, self.root), subpath, False)
            context = _context(name, self.vocab)
            if len(keys) < node.get("minProperties", 0) or (context is not None and self.valid(prop, context)):
                keys.append(name)
        while len(keys) < node.get("minProperties", 0):
            names = _resolve(node.get("propertyNames", {}), self.root)
            choices = names.get("enum") or self.vocab.get(path.rsplit("/", 1)[-1]) or []
            key = next((k for k in choices if k not in keys and self.valid(names, k)), None)
            if key is None:
                key = (
                    self.build({"type": "string", **names}, f"{path}/<key>", True, len(keys))
                    if names
                    else f"example{len(keys)}"
                )
            keys.append(key)
        for key, deps in node.get("dependentRequired", {}).items():
            if key in keys:
                keys.extend(dep for dep in deps if dep not in keys)
        return {k: self.build(_property(node, k), f"{path}/{k}", k in required, index) for k in keys}

    def array(self, node: Schema, path: str) -> list[Any]:
        prefix = node.get("prefixItems", ())
        contains = node.get("contains")
        size = max(node.get("minItems", 0), node.get("minContains", 1) if contains else 0)
        result = []
        for i in range(size):
            child = prefix[i] if i < len(prefix) else node.get("items", {})
            if contains and i < node.get("minContains", 1):
                child = _combine(_resolve(child, self.root), contains)
            result.append(self.build(child, f"{path}/{i}", True, i if node.get("uniqueItems") else 0))
        return result

    def value(self, node: Schema, path: str, index: int) -> Any:
        if "const" in node:
            return node["const"]
        name = path.rsplit("/", 1)[-1]
        ctx = _context(name, self.vocab)
        if ctx is not None and self.valid(node, ctx):
            return ctx
        if "default" in node and self.valid(node, node["default"]):
            return node["default"]
        if "enum" in node:
            return node["enum"][index % len(node["enum"])]
        kind = _kind(node)
        if kind == "object":
            return self.obj(node, path, index)
        if kind == "array":
            return self.array(node, path)
        if kind == "string":
            return _string(node, name, index)
        if kind in ("integer", "number"):
            return _number(node, kind, index)
        if kind == "boolean":
            return False
        return None if kind == "null" else {}

    def build(self, node: Schema, path: str, required: bool, index: int = 0) -> Any:
        if path.count("/") > 24:
            return None
        node = _resolve(node, self.root)
        base = {k: v for k, v in node.items() if k not in ("allOf", "anyOf", "oneOf", "if", "then", "else")}
        conditions = []
        for part in node.get("allOf", ()):
            part = _resolve(part, self.root)
            if "if" in part:
                conditions.append(part)
            else:
                choices = part.get("oneOf") or part.get("anyOf")
                base = _combine(base, _resolve(choices[0], self.root) if choices else part)
        if "if" in node:
            conditions.append(node)
        choices = node.get("oneOf") or node.get("anyOf") or [{}]
        for choice in sorted(choices, key=lambda branch: branch.get("type") == "null"):
            selected = _combine(base, _resolve(choice, self.root))
            if path:
                self.guide[path] = _guide_entry(selected, path, required)
            sample = self.value(selected, path, index)
            for cond in conditions:
                branch = cond.get("then" if self.valid(cond["if"], sample) else "else")
                if branch:
                    selected = _combine(selected, _resolve(branch, self.root))
                    sample = self.build(selected, path, required, index)
            if len(choices) == 1 or self.valid(node, sample):
                return sample
        return sample


def synthesize_from_schema(
    schema: Schema,
    vocabulary: Schema | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Build a compact example and a guide, including constraints for omitted optional arguments."""
    example = _Example(schema, vocabulary or {})
    sample = example.build(schema, "", True)
    if not example.validator.is_valid(sample):
        if vocabulary:
            # Two individually valid media hints can violate a cross-field constraint together.
            return synthesize_from_schema(schema)
        from .capability_catalog import CatalogError

        issue = next(iter(example.validator.iter_errors(sample)))
        raise CatalogError(
            "TEMPLATE_ERROR", "雛形がスキーマに一致しません", path=issue.json_path, rule=issue.validator
        )
    return sample, list(example.guide.values())[:100]
