"""Shared, factual recovery records for CLI failures and workflow results.

Commands describe a possible next step; nothing here executes or retries them.
An unresolved prerequisite must be supplied/repaired before resuming.
"""
from __future__ import annotations

import os
import sys

SCHEMA = "mv-recovery/0.1"
STATUSES = {"missing", "invalid", "stale", "unconfirmed", "blocked", "satisfied"}


def absolute(path):
    return os.path.abspath(os.fspath(path)) if path is not None else None


def cli_argv(*args):
    # Resolving symlinks would turn a venv interpreter into its base interpreter.
    return [absolute(sys.executable), "-m", "mv_pipeline.cli", "--response-json",
            *(str(a) for a in args)]


def invocation(argv=None):
    """Keep the real Python flags/entry point, bound to the running interpreter."""
    if argv is None and getattr(sys, "orig_argv", None):
        return [absolute(sys.executable), *sys.orig_argv[1:]]
    return [absolute(sys.executable), "-m", "mv_pipeline.cli", *(argv or [])]


def requirement(id, kind, status, reason, *, path=None, field=None, evidence=None):
    if status not in STATUSES:
        raise ValueError(f"Unknown recovery input status: {status}")
    if evidence is not None and not isinstance(evidence, dict):
        raise TypeError("Recovery input evidence must be an object")
    value = {"id": str(id), "kind": str(kind), "status": status, "reason": str(reason)}
    if path is not None:
        value["path"] = absolute(path)
    if field is not None:
        value["field"] = str(field)
    if evidence is not None:
        value["evidence"] = evidence
    return value


def action(id, kind, description, *, argv=None, cwd=None, requires=()):
    return {"id": str(id), "kind": str(kind), "description": str(description),
            "argv": None if argv is None else [str(a) for a in argv],
            "cwd": absolute(cwd), "requires": list(requires), "automatic": False}


def build(required_inputs=(), next_actions=(), *, target=None, argv=None, cwd=None,
          requires=None, ready=False, retryable=None, status=None):
    inputs, actions = list(required_inputs), list(next_actions)
    for item in inputs:
        if "evidence" in item and not isinstance(item["evidence"], dict):
            raise TypeError("Recovery input evidence must be an object")
    unmet = [item["id"] for item in inputs if item["status"] != "satisfied"]
    if requires is None:
        requires = unmet
    if status is None:
        status = "needs_input" if unmet else "actionable" if actions or argv else "unknown"
    if status not in {"needs_input", "actionable", "unknown"}:
        raise ValueError(f"Unknown recovery status: {status}")
    return {"schema_version": SCHEMA, "status": status, "required_inputs": inputs,
            "next_actions": actions, "resume": {"target": target,
            "argv": None if argv is None else [str(a) for a in argv],
            "cwd": absolute(cwd), "requires": list(requires),
            "ready": bool(ready and argv is not None and not unmet)},
            "retryable": retryable, "automatic_retry": False}


def pointer(parts):
    """JSON Pointer: root is ''; a property named '' is '/'."""
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def schema_requirements(errors, *, path=None, kind="json"):
    requirements, seen = [], set()
    for error in errors:
        locations = [list(error.absolute_path)]
        if error.validator == "required" and isinstance(error.instance, dict):
            locations = [list(error.absolute_path) + [key] for key in error.validator_value
                         if key not in error.instance]
        for location in locations:
            field = pointer(location)
            key = (field, error.validator)
            if key in seen:
                continue
            seen.add(key)
            reason = (f"{location[-1]!r} is a required property"
                      if error.validator == "required" else error.message)
            requirements.append(requirement(f"schema:{len(requirements)}", kind,
                "missing" if error.validator == "required" else "invalid", reason,
                path=path, field=field,
                evidence={"validator": error.validator, "expected": error.validator_value}))
    return requirements
