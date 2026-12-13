"""公開する能力カタログJSON Schemaの読込みと検証。"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any

__all__ = ("SCHEMA_FILES", "names", "load_schema", "validation_errors")

# Keys are the stable names accepted by `orpheus schema NAME`.
SCHEMA_FILES = {
    "catalog": "catalog.schema.json",
    "search": "search.schema.json",
    "response": "response.schema.json",
    "brief": "brief.schema.json",
    "evaluations": "evaluations.schema.json",
    "evaluations-brief": "evaluations-brief.schema.json",
    "doctor": "doctor.schema.json",
    "mv-response": "mv-response.schema.json",
    "mv-recovery": "mv-recovery.schema.json",
}


def names() -> tuple[str, ...]:
    return tuple(SCHEMA_FILES)


@lru_cache(maxsize=16)
def _schema_text(name: str) -> str:
    if name not in SCHEMA_FILES:
        raise KeyError(name)
    resource = files("orpheus_catalog.schemas").joinpath(SCHEMA_FILES[name])
    return resource.read_text(encoding="utf-8")


def load_schema(name: str) -> dict[str, Any]:
    return json.loads(_schema_text(name))


@lru_cache(maxsize=16)
def _validator(name: str):
    from jsonschema import Draft202012Validator
    return Draft202012Validator(load_schema(name))


def validation_errors(name: str, instance: Any) -> list[dict[str, Any]]:
    validator = _validator(name)
    errors = sorted(validator.iter_errors(instance), key=lambda error: list(error.absolute_path))
    return [{"path": list(error.absolute_path), "message": error.message,
             "validator": error.validator} for error in errors]
