"""Agent-native CLI envelope, fuzzy option recovery, and unified capability execution.

Provides:
- ``is_agent_mode()``: checks ``ORPHEUS_AGENT=1`` environment switch.
- ``suggest_cli_tokens()``: extracts unrecognized flags/choices and computes valid
  Did-You-Mean candidates for structured error ``details``.
- ``exec_capability()``: runs any registered capability across root and ``tools/*``
  subprojects with transparent virtual-environment resolution and structured output.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .capability_catalog import CatalogError
from .resources import ROOT

AGENT_ENV = "ORPHEUS_AGENT"
EXEC_SCHEMA = "orpheus-exec/0.1"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Common flag synonyms AI agents frequently guess across CLIs
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "--limit": ("--per-kind", "--max-chars", "--count", "--frames"),
    "--per-kind": ("--limit", "--count"),
    "--max-chars": ("--limit",),
    "--json": ("--response-json", "--compact", "--brief"),
    "--response-json": ("--compact", "--brief"),
    "--format": ("--response-json", "--schema", "--text", "--brief"),
    "--out": ("--output", "--dir", "--target"),
    "--output": ("--out", "--dir"),
    "-o": ("--out", "--output"),
    "--input": ("--for", "--spec", "--source", "--audio", "--mesh"),
    "--in": ("--for", "--spec", "--source"),
    "--dry-run": ("--sheet-only", "--check", "--brief"),
    "--quiet": ("--brief", "--compact"),
    "-q": ("--brief", "--compact"),
}

_UNRECOGNIZED_RE = re.compile(r"unrecognized arguments:\s*(.+)$")
_INVALID_CHOICE_RE = re.compile(r"invalid choice:\s*'([^']+)'")


def is_agent_mode(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get(AGENT_ENV, "").strip().lower() in _TRUTHY


def _active_subparser(root_parser: argparse.ArgumentParser, argv: Sequence[str]) -> argparse.ArgumentParser:
    current = root_parser
    tokens = [tok for tok in argv if not tok.startswith("-")]
    for token in tokens:
        sub_actions = [a for a in current._actions if isinstance(a, argparse._SubParsersAction)]
        if not sub_actions:
            break
        matched = next((a.choices[token] for a in sub_actions if token in a.choices), None)
        if matched is None:
            break
        current = matched
    return current


def _collect_valid_tokens(target_parser: argparse.ArgumentParser) -> tuple[list[str], list[str]]:
    options: list[str] = []
    choices: list[str] = []
    for action in target_parser._actions:
        for opt in action.option_strings:
            if opt not in ("-h", "--help") and opt not in options:
                options.append(opt)
        if isinstance(action, argparse._SubParsersAction):
            for name in action.choices:
                if name not in choices:
                    choices.append(name)
        elif action.choices is not None and not action.option_strings:
            for choice in action.choices:
                text = str(choice)
                if text not in choices:
                    choices.append(text)
    return options, choices


def suggest_cli_tokens(
    root_parser: argparse.ArgumentParser,
    argv: Sequence[str],
    error_message: str,
) -> dict[str, Any]:
    """Compute actionable Did-You-Mean candidates for an argparse failure."""
    active = _active_subparser(root_parser, argv)
    valid_options, valid_choices = _collect_valid_tokens(active)
    root_options, _ = _collect_valid_tokens(root_parser)
    option_pool = list(dict.fromkeys([*valid_options, *root_options]))

    bad_tokens: list[str] = []
    if match := _UNRECOGNIZED_RE.search(error_message):
        for raw in match.group(1).split():
            token = raw.split("=", 1)[0]
            if token.startswith("-") or not bad_tokens:
                bad_tokens.append(token)
    elif match := _INVALID_CHOICE_RE.search(error_message):
        bad_tokens.append(match.group(1))
    else:
        for raw in argv:
            token = raw.split("=", 1)[0]
            if token.startswith("-") and token not in option_pool and token not in ("-h", "--help"):
                bad_tokens.append(token)

    candidates: list[str] = []
    for bad in bad_tokens:
        pool = option_pool if bad.startswith("-") else (valid_choices or option_pool)
        synonyms = [syn for syn in _SYNONYMS.get(bad, ()) if syn in pool]
        for close in synonyms or difflib.get_close_matches(bad, pool, n=3, cutoff=0.45):
            if close not in candidates:
                candidates.append(close)

    details: dict[str, Any] = {}
    if bad_tokens:
        details["invalid_tokens"] = bad_tokens
    if candidates:
        details["candidates"] = candidates[:5]
        details["fix_hint"] = f"有効な候補: {', '.join(candidates[:5])}"
    elif valid_options:
        details["valid_options"] = valid_options[:15]
    return details


def suggest_ids(target_id: str, known_ids: Sequence[str], *, limit: int = 5) -> list[str]:
    """Suggest closest capability/workflow/format IDs when an agent passes an unknown ID."""
    lower_map = {item.lower(): item for item in known_ids}
    needle = target_id.lower()
    substr = [item for item in known_ids if needle in item.lower() or item.lower().endswith(f".{needle}")]
    fuzzy = [lower_map[m] for m in difflib.get_close_matches(needle, list(lower_map), n=limit, cutoff=0.45)]
    merged = list(dict.fromkeys([*substr[:limit], *fuzzy]))
    return merged[:limit]


def _venv_executable(venv_dir: Path, name: str) -> Path:
    if sys.platform == "win32":
        suffix = ".exe" if not name.lower().endswith(".exe") else ""
        return venv_dir / "Scripts" / f"{name}{suffix}"
    return venv_dir / "bin" / name


def resolve_capability_argv(entrypoint_argv: Sequence[str], *, root: Path | None = None) -> list[str]:
    """Resolve catalog entrypoint argv to concrete local executables without redundant uv startups."""
    repo_root = Path(root or ROOT).resolve()
    argv = list(entrypoint_argv)
    if not argv:
        raise CatalogError("NOT_EXECUTABLE", "実行可能なコマンド列が定義されていません")

    # Fast-path for `uv run --no-sync --project tools/<pkg> <cli> ...`
    if len(argv) >= 6 and argv[:4] == ["uv", "run", "--no-sync", "--project"]:
        project_rel = argv[4]
        cli_name = argv[5]
        rest = argv[6:]
        venv_dir = repo_root / project_rel / ".venv"
        direct_bin = _venv_executable(venv_dir, cli_name)
        if direct_bin.is_file() and _venv_executable(venv_dir, "python").is_file():
            return [str(direct_bin), *rest]
        raise CatalogError(
            "DEPENDENCY_ERROR",
            f"{project_rel} の仮想環境または {cli_name} が見つかりません",
            project=project_rel,
            fix_hint=f"uv sync --locked --project {project_rel}",
        )

    head = argv[0]
    if head == "python":
        if len(argv) > 1 and argv[1].endswith(".py"):
            argv[1] = str(repo_root / argv[1])
        return [sys.executable, *argv[1:]]
    if head in ("mv", "orpheus-mv", "orpheus", "model3d", "orpheus-start"):
        # POSIX venv interpreters commonly symlink to the system interpreter.
        current_venv = Path(sys.executable).absolute().parent
        candidate = current_venv / (f"{head}.exe" if sys.platform == "win32" else head)
        if candidate.is_file():
            return [str(candidate), *argv[1:]]
        module_map = {
            "mv": "mv_pipeline.cli",
            "orpheus-mv": "mv_pipeline.cli",
            "orpheus": "orpheus_catalog.capabilities_cli",
            "model3d": "model3d.cli",
            "orpheus-start": "mv_pipeline.start",
        }
        return [sys.executable, "-m", module_map[head], *argv[1:]]
    return argv


def _check_operation(target_id: str, args: Sequence[str]) -> None:
    """A specific operation ID must not silently run other steps from a different recipe."""
    if list(args) in (["--help"], ["-h"]):
        return
    hint = f"orpheus template {target_id} --out recipe.json を編集し、orpheus exec {target_id} -- recipe.json"
    if not args or args[0].startswith("-"):
        raise CatalogError("ARGUMENT_ERROR", "先頭にレシピ JSON を指定してください", fix_hint=hint)
    try:
        data = json.loads(Path(args[0]).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise CatalogError("ARGUMENT_ERROR", f"レシピを読めません: {exc}", fix_hint=hint) from exc
    steps = data.get("steps") if isinstance(data, dict) else None
    if (
        not isinstance(steps, list)
        or len(steps) != 1
        or not isinstance(steps[0], dict)
        or steps[0].get("operation") != target_id.removeprefix("model3d.")
    ):
        raise CatalogError(
            "ARGUMENT_ERROR",
            f"{target_id} 単独のレシピを指定してください",
            fix_hint="複数の工程を実行する場合は orpheus exec model3d.run -- recipe.json",
        )


def exec_capability(
    catalog: Mapping[str, Any],
    target_id: str,
    extra_args: Sequence[str] = (),
    *,
    timeout: float | None = None,
    root: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Execute a registered capability with ORPHEUS_AGENT=1 and wrap its output uniformly."""
    if timeout is not None and not 0 < timeout <= 3600:
        raise CatalogError(
            "ARGUMENT_ERROR", "timeout は 0 より大きく 3600 秒以下にしてください", timeout=str(timeout)
        )

    by_id = {item["id"]: item for key in ("capabilities", "workflows") for item in catalog.get(key, ())}
    if target_id not in by_id:
        candidates = suggest_ids(target_id, list(by_id))
        extra: dict[str, Any] = {"id": target_id}
        if candidates:
            extra["candidates"] = candidates
            extra["fix_hint"] = f"近い ID: {', '.join(candidates)}"
        raise CatalogError("NOT_FOUND", f"指定された ID は見つかりません: {target_id}", **extra)

    item = by_id[target_id]
    if item["kind"] == "workflow":
        step_ids = [step["capability"] for step in item.get("steps", ())]
        raise CatalogError(
            "NOT_EXECUTABLE",
            f"{target_id} は workflow です。個別の工程 ID を指定してください",
            id=target_id,
            candidates=step_ids[:8],
            fix_hint=f"工程 ID 例: {', '.join(step_ids[:5])}",
        )
    if item["kind"] == "command-group":
        prefix = f"{target_id}."
        children = [cid for cid in by_id if cid.startswith(prefix)]
        raise CatalogError(
            "NOT_EXECUTABLE",
            f"{target_id} はコマンド群です。サブコマンド ID を指定してください",
            id=target_id,
            candidates=children[:8],
            fix_hint=f"サブコマンド例: {', '.join(children[:5])}",
        )
    if not (item.get("availability") or {}).get("available", True):
        raise CatalogError(
            "UNAVAILABLE_CAPABILITY",
            f"{target_id} は現在の環境で利用できません: {(item.get('availability') or {}).get('reason')}",
            id=target_id,
        )

    clean_extra = list(extra_args)
    repo_root = Path(root or ROOT).resolve()
    base_argv = (item.get("entrypoint") or {}).get("argv") or []
    if base_argv and base_argv[-1] == "RECIPE":
        base_argv = base_argv[:-1]
    if item["kind"] == "operation":
        _check_operation(target_id, clean_extra)
    resolved = [*resolve_capability_argv(base_argv, root=repo_root), *clean_extra]
    child_env = {**os.environ, AGENT_ENV: "1", "PYTHONIOENCODING": "utf-8"}
    if base_argv[:2] == ["python", "-m"]:
        # Resolve the registered module from this checkout, without changing
        # where the caller's relative inputs and outputs are interpreted.
        child_env["PYTHONSAFEPATH"] = "1"
        inherited = child_env.get("PYTHONPATH")
        child_env["PYTHONPATH"] = str(repo_root) + (os.pathsep + inherited if inherited else "")

    try:
        if timeout is None:
            completed = subprocess.run(
                resolved, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                encoding="utf-8", errors="replace", check=False, env=child_env,
            )
        else:
            # Load the runtime only on execution. Its capture helper owns a
            # Windows job or POSIX process group, including inherited workers.
            from mv_pipeline import process

            completed, expired = process.capture(resolved, None, child_env, timeout, stdin=subprocess.DEVNULL)
            if expired:
                raise CatalogError(
                    "PROCESS_TIMEOUT",
                    f"{target_id} が {timeout:g} 秒以内に完了しませんでした",
                    id=target_id,
                    timeout_s=timeout,
                    process_ended=completed.returncode is not None,
                )
    except OSError as exc:
        raise CatalogError(
            "PROCESS_FAILED",
            f"{target_id} の起動に失敗しました: {type(exc).__name__}: {exc}",
            id=target_id,
        ) from exc

    stdout_text = completed.stdout.strip()
    stderr_text = completed.stderr.strip()
    parsed_output: Any = None
    for candidate_stream in (stdout_text, stderr_text):
        if candidate_stream.startswith(("{", "[")):
            try:
                parsed_output = json.loads(candidate_stream)
                break
            except ValueError:
                pass
    if parsed_output is None:
        parsed_output = stdout_text if stdout_text else stderr_text

    result: dict[str, Any] = {
        "schema_version": EXEC_SCHEMA,
        "target": target_id,
        "argv": [*base_argv, *clean_extra],
        "exit_code": completed.returncode,
        "child_ok": completed.returncode == 0,
        "output": parsed_output,
    }
    if stderr_text and parsed_output != stderr_text and not stderr_text.startswith("{"):
        result["diagnostics"] = stderr_text[-1000:]
    return (0 if completed.returncode == 0 else 1), result
