"""Opt-in machine-readable CLI responses; production verdicts remain in result.

This is an output adapter, not a retry policy. Only typed exception information is
classified. A generic PipelineError does not establish which input to replace or
whether repeating a partially completed command would be safe.
"""
import argparse
from contextlib import contextmanager, redirect_stdout
import errno
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

from .io import PipelineError, RecoveryError
from . import recovery

SCHEMA = "mv-cli-response/0.1"


class ArgumentError(Exception):
    def __init__(self, command, message, usage, required_inputs=()):
        self.command, self.message, self.usage = command, message, usage
        self.required_inputs = list(required_inputs)


class HelpRequested(Exception):
    def __init__(self, command, text):
        self.command, self.text = command, text


class ArgumentParser(argparse.ArgumentParser):
    """Subparsers inherit this class, so their errors/help use the same envelope."""

    def _parse_known_args(self, arg_strings, namespace, *args, **kwargs):
        self._recovery_seen = set()
        self._recovery_invalid = None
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
        if not items:
            items.append(recovery.requirement("arguments", "argument", "invalid", message,
                evidence={"usage": self.format_usage()}))
        raise ArgumentError(self.prog, message, self.format_usage(), items)

    def print_help(self, file=None):
        raise HelpRequested(self.prog, self.format_help())


def requested(argv):
    # A filename following -- is not an output-mode switch. Do not remove or move
    # arguments: a misplaced global switch must remain an argparse error.
    options = argv[:argv.index("--")] if "--" in argv else argv
    return "--response-json" in options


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


def failure(command, error, exit_code=1, *, argv=None, cwd=None):
    details = {"type": type(error).__name__}
    retryable = None
    if isinstance(error, ArgumentError):
        code, message = "ARGUMENT_ERROR", error.message
        details = {"usage": error.usage}
        retryable = True  # The caller must first correct the arguments.
    else:
        message = str(error)
        if isinstance(error, RecoveryError):
            code = error.recovery_code
            details.update(error.recovery_details)
        elif isinstance(error, FileNotFoundError):
            code = "FILE_NOT_FOUND"
        elif isinstance(error, PermissionError):
            code = "PERMISSION_DENIED"
        elif isinstance(error, FileExistsError):
            code = "FILE_EXISTS"
        elif isinstance(error, json.JSONDecodeError):
            code = "INVALID_JSON"
            details.update(line=error.lineno, column=error.colno)
        elif isinstance(error, ImportError):
            code = "DEPENDENCY_ERROR"
            if error.name:
                details["module"] = error.name
        elif isinstance(error, OSError):
            code = "IO_ERROR"
        elif isinstance(error, subprocess.CalledProcessError):
            code = "PROCESS_FAILED"
            details["returncode"] = error.returncode
        elif isinstance(error, PipelineError):
            code = "PIPELINE_ERROR"
        elif isinstance(error, (ValueError, KeyError)):
            code = "INVALID_INPUT"
        elif isinstance(error, KeyboardInterrupt):
            code, message = "INTERRUPTED", "Interrupted by user"
        else:
            code = "INTERNAL_ERROR"
        if isinstance(error, OSError):
            if error.errno is not None:
                details["errno"] = error.errno
            if error.filename is not None:
                details["path"] = os.fsdecode(error.filename)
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
                   "Supply or correct the indicated arguments, then invoke the command again.",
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
            description = "Choose a different output destination, or review the existing output before invoking again."
        elif any(item["kind"] == "lock" for item in inputs):
            description = "Wait for the existing project operation to finish before resuming."
        else:
            description = "Supply or repair the indicated inputs before resuming."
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


def _closed_pipe(error, fd):
    if isinstance(error, BrokenPipeError):
        return True
    # Windows can report a disconnected pipe as EINVAL. Keep that error
    # visible for regular files, terminals and streams without a descriptor.
    if sys.platform != "win32" or error.errno != errno.EINVAL or fd is None:
        return False
    try:
        return stat.S_ISFIFO(os.fstat(fd).st_mode)
    except OSError:
        return False


def emit(payload):
    try:
        text = json.dumps(payload, ensure_ascii=True, allow_nan=False, default=_json_default, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        payload = failure(payload["command"], error)
        payload["error"]["code"] = "RESULT_SERIALIZATION_ERROR"
        text = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    try:
        # ASCII escapes also work on a redirected Windows cp932/ASCII stdout.
        print(text, flush=True)
    except OSError as error:
        # A failed flush can leave bytes in TextIOWrapper's buffer. Redirect the
        # already-lost output before interpreter shutdown retries that flush
        # (which would otherwise replace exit 1 with exit 120).
        try:
            fd = sys.stdout.fileno()
        except (AttributeError, OSError, ValueError):
            fd = None
        if not _closed_pipe(error, fd):
            raise
        if fd is not None:
            sink = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(sink, fd)
            finally:
                os.close(sink)
        return 1  # The reader is gone; no response can be delivered.
    return payload["exit_code"]


def run(function, args, command, *, argv=None, cwd=None):
    # --brief / command-local --json select representation only. Keep the full
    # structured result when opting into a structured response.
    if hasattr(args, "brief"):
        args.brief = False
    if hasattr(args, "json"):
        args.json = True
    try:
        with diagnostics_to_stderr():
            result = function(args)
        payload = success(command, result, getattr(args, "failed", 0))
    except KeyboardInterrupt as error:
        payload = failure(command, error, 130, argv=argv, cwd=cwd)
    except Exception as error:
        payload = failure(command, error, argv=argv, cwd=cwd)
    return emit(payload)
