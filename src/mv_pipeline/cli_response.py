"""Opt-in machine-readable CLI responses; production verdicts remain in result.

This is an output adapter, not a retry policy. Only typed exception information is
classified. A generic PipelineError does not establish which input to replace or
whether repeating a partially completed command would be safe.
"""
import argparse
from contextlib import contextmanager, redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

from .io import PipelineError

SCHEMA = "mv-cli-response/0.1"


class ArgumentError(Exception):
    def __init__(self, command, message, usage):
        self.command, self.message, self.usage = command, message, usage


class HelpRequested(Exception):
    def __init__(self, command, text):
        self.command, self.text = command, text


class ArgumentParser(argparse.ArgumentParser):
    """Subparsers inherit this class, so their errors/help use the same envelope."""

    def error(self, message):
        raise ArgumentError(self.prog, message, self.format_usage())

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


def failure(command, error, exit_code=1):
    details = {"type": type(error).__name__}
    retryable = None
    if isinstance(error, ArgumentError):
        code, message = "ARGUMENT_ERROR", error.message
        details = {"usage": error.usage}
        retryable = True  # The caller must first correct the arguments.
    else:
        message = str(error)
        if isinstance(error, FileNotFoundError):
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
    return {"schema_version": SCHEMA, "command": command, "ok": False, "exit_code": exit_code,
            "error": {"code": code, "message": message, "details": details, "retryable": retryable}}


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
    try:
        # ASCII escapes also work on a redirected Windows cp932/ASCII stdout.
        print(text, flush=True)
    except BrokenPipeError:
        # A failed flush can leave bytes in TextIOWrapper's buffer. Redirect the
        # already-lost output before interpreter shutdown retries that flush
        # (which would otherwise replace exit 1 with exit 120).
        try:
            fd = sys.stdout.fileno()
        except (AttributeError, OSError, ValueError):
            fd = None
        if fd is not None:
            sink = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(sink, fd)
            finally:
                os.close(sink)
        return 1  # The reader is gone; no response can be delivered.
    return payload["exit_code"]


def run(function, args, command):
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
        payload = failure(command, error, 130)
    except Exception as error:
        payload = failure(command, error)
    return emit(payload)
