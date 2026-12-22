"""Local program execution shared by image handoff and visual inspection."""
import os
from pathlib import Path

from . import process
from .io import PipelineError, process_timeout
from .live_log import LiveLog


def timeout_seconds(value) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise PipelineError("設定の timeout_s は正の秒数で指定してください")
    return process.seconds(value)


def run(args: list[str], timeout: float, log: Path, label: str):
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    live = LiveLog(log)
    result, expired = process.capture(args, None, env, timeout_seconds(timeout), log=live)
    header = f"timeout after {timeout} s\n" if expired else ""
    log_error = None
    try:
        live.finish(result.stdout + result.stderr, head=header)
    except OSError as error:
        if not expired:
            raise
        log_error = f"ログに書き込めませんでした。{log} ({error})"
    if expired:
        raise process_timeout(args, timeout, result.returncode, log=log, log_error=log_error, adapter=label)
    return result
