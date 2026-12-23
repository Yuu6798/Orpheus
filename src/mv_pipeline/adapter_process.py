"""Local program execution shared by image handoff and visual inspection."""
import os
from pathlib import Path, PureWindowsPath

from . import process
from .io import PipelineError, process_timeout
from .live_log import LiveLog

# 自分でも --allow-send を求める、同梱の送信プログラム
ASKING = ("image_gemini.py", "video_gemini_omni.py", "vlm_claude.py", "vlm_gemini.py", "vlm_openai_compat.py")


def with_consent(args: list[str]) -> list[str]:
    """使う人が mv に付けた --allow-send を、同梱の送信プログラムへ渡す。許可を確かめた後だけ呼ぶ。ほかのプログラムの引数は変えない。"""
    asks = any(PureWindowsPath(part).name.lower() in ASKING for part in args)
    return [*args, "--allow-send"] if asks and "--allow-send" not in args else args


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
