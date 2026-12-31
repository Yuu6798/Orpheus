"""Opt-in machine-readable CLI responses; production verdicts remain in result.

This is an output adapter, not a retry policy. Only typed exception information is
classified. A generic PipelineError does not establish which input to replace or
whether repeating a partially completed command would be safe.
"""
import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from orpheus_catalog.agent_mode import is_agent_mode, suggest_cli_tokens
from orpheus_catalog.console import write_stdout

from . import recovery
from .io import PipelineError, RecoveryError, input_error

SCHEMA = "mv-cli-response/0.1"


class ArgumentError(Exception):
    def __init__(self, command, message, usage, required_inputs=(), *, hints=None):
        self.command, self.message, self.usage = command, message, usage
        self.required_inputs = list(required_inputs)
        self.hints = hints or {}


class HelpRequested(Exception):
    def __init__(self, command, text):
        self.command, self.text = command, text


class ArgumentParser(argparse.ArgumentParser):
    """Subparsers inherit this class, so their errors/help use the same envelope."""

    def _parse_known_args(self, arg_strings, namespace, *args, **kwargs):
        self._recovery_seen = set()
        self._recovery_invalid = None
        self._raw_argv = tuple(arg_strings)
        return super()._parse_known_args(arg_strings, namespace, *args, **kwargs)

    def _get_values(self, action, arg_strings):
        if arg_strings or action.option_strings:
            self._recovery_seen.add(action)
        try:
            return super()._get_values(action, arg_strings)
        except argparse.ArgumentError:
            self._recovery_invalid = action
            raise

    def _match_argument(self, action, arg_strings_pattern):
        try:
            return super()._match_argument(action, arg_strings_pattern)
        except argparse.ArgumentError:
            self._recovery_invalid = action
            raise

    def error(self, message):
        invalid = getattr(self, "_recovery_invalid", None)
        missing = [a for a in self._actions if a.required and
                   a not in getattr(self, "_recovery_seen", set())]
        items = []
        for item in ([invalid] if invalid is not None else missing):
            field = item.option_strings[0] if item.option_strings else item.dest
            evidence = {"options": item.option_strings, "destination": item.dest}
            if item.choices is not None:
                evidence["choices"] = list(item.choices)
            if item.type is not None:
                evidence["type"] = getattr(item.type, "__name__", str(item.type))
            items.append(recovery.requirement(f"argument:{item.dest}", "argument",
                "invalid" if invalid is not None else "missing", message,
                field=field, evidence=evidence))
        hint_details = suggest_cli_tokens(self, getattr(self, "_raw_argv", ()), message)
        if not items:
            evidence = {"usage": self.format_usage(), **hint_details}
            items.append(recovery.requirement("arguments", "argument", "invalid", message,
                evidence=evidence))
        raise ArgumentError(self.prog, message, self.format_usage(), items, hints=hint_details)

    def print_help(self, file=None):
        raise HelpRequested(self.prog, self.format_help())


def requested(argv):
    # A filename following -- is not an output-mode switch. Do not remove or move
    # arguments: a misplaced global switch must remain an argparse error.
    options = argv[:argv.index("--")] if "--" in argv else argv
    return "--response-json" in options or is_agent_mode()


def command_name(parser, args):
    while True:
        selectors = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        child = next((a.choices.get(getattr(args, a.dest, None)) for a in selectors), None)
        if child is None:
            return parser.prog
        parser = child


@contextmanager
def diagnostics_to_stderr():
    """Keep Python prints and inherited child stdout away from the JSON stream.

    The CLI owns the process during this context. Restore fd 1 even on failure;
    in embedded/captured calls without real fds, redirect Python output only.
    """
    saved = None
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            stdout_fd, stderr_fd = sys.stdout.fileno(), sys.stderr.fileno()
        except (AttributeError, OSError, ValueError):
            stdout_fd = stderr_fd = None
        if stdout_fd is not None and stderr_fd is not None:
            saved = os.dup(1)
            os.dup2(stderr_fd, 1)
        with redirect_stdout(sys.stderr):
            yield
    finally:
        if saved is not None:
            try:
                sys.stderr.flush()
            finally:
                os.dup2(saved, 1)
                os.close(saved)


# --detailed-exit-codes のときの終了コード。1 は「検査は動いたが不合格・未完了」だけに使い、エラーと分ける。
DETAILED_CODES = {
    2: ("ARGUMENT_ERROR",),
    3: ("INVALID_INPUT", "INVALID_JSON", "SCHEMA_ERROR", "STALE_INPUT"),
    4: ("FILE_NOT_FOUND",),
    5: ("DEPENDENCY_ERROR",),
    6: ("PROJECT_LOCKED", "OUTPUT_LOCKED"),
    7: ("PROCESS_TIMEOUT",),
    8: ("PROCESS_FAILED",),
    9: ("FILE_EXISTS", "OUTPUT_CONFLICT"),
    10: ("IO_ERROR", "PERMISSION_DENIED"),
    70: ("INTERNAL_ERROR",),
    130: ("INTERRUPTED",),
}
OTHER_ERROR = 11
CODES_ENV = "ORPHEUS_EXIT_CODES"


def detailed_codes(args):
    value = os.environ.get(CODES_ENV, "")
    if value not in ("", "detailed"):
        raise input_error(f"{CODES_ENV} には detailed を指定するか、空にしてください（指定値 {value!r}）。",
                          id="exit_codes", kind="argument", field=CODES_ENV)
    return bool(getattr(args, "detailed_exit_codes", False)) or value == "detailed"


def exit_code(error, detailed=False):
    """既定は 1（中断だけ 130）。detailed なら原因ごとに分ける。"""
    code = error_code(error)
    if not detailed:
        return 130 if code == "INTERRUPTED" else 1
    if code == "PIPELINE_ERROR" and getattr(error, "recovery_inputs", None):
        return 3          # 直す入力が分かっている検証エラー（error.code は以前のまま）
    return next((number for number, codes in DETAILED_CODES.items() if code in codes), OTHER_ERROR)


def error_code(error):
    if isinstance(error, ArgumentError):
        return "ARGUMENT_ERROR"
    if isinstance(error, RecoveryError):
        return error.recovery_code
    for kind, code in ((FileNotFoundError, "FILE_NOT_FOUND"), (PermissionError, "PERMISSION_DENIED"), (FileExistsError, "FILE_EXISTS"),
                       (json.JSONDecodeError, "INVALID_JSON"), (ImportError, "DEPENDENCY_ERROR"), (OSError, "IO_ERROR"),
                       (subprocess.CalledProcessError, "PROCESS_FAILED"), (PipelineError, "PIPELINE_ERROR"),
                       ((ValueError, KeyError), "INVALID_INPUT"), (KeyboardInterrupt, "INTERRUPTED")):
        if isinstance(error, kind):
            return code
    return "INTERNAL_ERROR"


def _error_summary(error):
    details = {"type": type(error).__name__}
    message = str(error)
    if isinstance(error, ArgumentError):
        return error.message, {"usage": error.usage, **error.hints}
    if isinstance(error, RecoveryError):
        details.update(error.recovery_details)
        return message, details
    if isinstance(error, json.JSONDecodeError):
        details.update(line=error.lineno, column=error.colno)
        return message, details
    if isinstance(error, ImportError):
        if error.name:
            details["module"] = error.name
        return message, details
    if isinstance(error, subprocess.CalledProcessError):
        details["returncode"] = error.returncode
        return message, details
    if isinstance(error, KeyboardInterrupt):
        return "操作を中断しました。", details
    if isinstance(error, OSError):
        if error.errno is not None:
            details["errno"] = error.errno
        if error.filename is not None:
            details["path"] = os.fsdecode(error.filename)
    return message, details


def failure(command, error, exit_code=1, *, argv=None, cwd=None):
    code = error_code(error)
    message, details = _error_summary(error)
    recover = failure_recovery(command, error, argv=argv, cwd=cwd)
    return {"schema_version": SCHEMA, "command": command, "ok": False, "exit_code": exit_code,
            "error": {"code": code, "message": message, "details": details,
                      "retryable": recover["retryable"], "recovery": recover}}


def failure_recovery(command, error, *, argv=None, cwd=None):
    cwd = cwd or os.getcwd()
    inputs, actions, resume, retryable = [], [], None, None
    if isinstance(error, ArgumentError):
        inputs = error.required_inputs
        actions = [recovery.action("correct_arguments", "manual",
                   "表示された引数を追加または修正し、もう一度実行してください。",
                   requires=[])]
        retryable = True
    elif isinstance(error, RecoveryError):
        inputs, actions = error.recovery_inputs, error.recovery_actions
        retryable = error.recovery_retryable
        resume = argv if error.allow_resume else None
    elif isinstance(error, FileNotFoundError) and error.filename is not None:
        inputs = [recovery.requirement("input", "file", "missing", str(error), path=error.filename)]
        resume, retryable = argv, True
    elif isinstance(error, FileExistsError) and error.filename is not None:
        inputs = [recovery.requirement("output", "output", "blocked", str(error), path=error.filename)]
        retryable = True
    elif isinstance(error, PermissionError) and error.filename is not None:
        inputs = [recovery.requirement("permission", "permission", "blocked", str(error), path=error.filename)]
        resume, retryable = argv, True
    elif isinstance(error, ImportError) and error.name:
        inputs = [recovery.requirement("dependency", "dependency", "missing", str(error),
                                      evidence={"module": error.name})]
        resume, retryable = argv, True
    if inputs and not actions:
        if any(item["kind"] == "output" for item in inputs):
            description = "別の保存先を選ぶか、既存のファイルを確認してからもう一度実行してください。"
        elif any(item["kind"] == "lock" for item in inputs):
            description = "実行中の処理が終わってから再開してください。待つ場合は mv の直後に --lock-wait 秒数 を付けます。"
        else:
            description = "表示された入力を用意するか、内容を直してから再開してください。"
        actions = [recovery.action("repair_inputs", "manual",
                   description,
                   requires=[])]
    return recovery.build(inputs, actions, target=command, argv=resume,
                          cwd=cwd if resume is not None else None, retryable=retryable,
                          status="unknown" if not inputs and resume is None else None)


def success(command, result, exit_code=0):
    # Match the old CLI's handling of Path / other top-level objects. Do not
    # reinterpret strings as JSON or infer accepted/technical_pass from exit 0.
    if not isinstance(result, (dict, list, tuple, str, int, float, bool, type(None))):
        result = str(result)
    return {"schema_version": SCHEMA, "command": command, "ok": True,
            "exit_code": exit_code, "result": result}


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Result contains a non-JSON value: {type(value).__name__}")


def emit(payload):
    try:
        text = json.dumps(payload, ensure_ascii=True, allow_nan=False, default=_json_default, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        payload = failure(payload["command"], error)
        payload["error"]["code"] = "RESULT_SERIALIZATION_ERROR"
        text = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return payload["exit_code"] if write_stdout(text) else 1


def run(function, args, command, *, argv=None, cwd=None):
    # --brief / command-local --json select representation only. Keep the full
    # structured result when opting into a structured response.
    # story plan/compare/replan/prepare use "brief" for a positional script path.
    if getattr(args, "brief", None) is True:
        args.brief = False
    if hasattr(args, "json"):
        args.json = True
    detailed = detailed_codes(args)
    try:
        with diagnostics_to_stderr():
            result = function(args)
        payload = success(command, result, getattr(args, "failed", 0))
    except (KeyboardInterrupt, Exception) as error:
        payload = failure(command, error, exit_code(error, detailed), argv=argv, cwd=cwd)
    return emit(payload)
