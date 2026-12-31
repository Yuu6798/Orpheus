"""Atomic publication with bounded retries for transient Windows file locks."""
from __future__ import annotations

import os
import time


def atomic_replace(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    attempts: int | None = None,
    step_s: float = 0.05,
) -> None:
    """os.replace の Windows ファイルロック（ウイルス検査や状態照会の一瞬の競合）耐性ラッパー。"""
    tries = (40 if os.name == "nt" else 1) if attempts is None else max(1, attempts)
    for attempt in range(tries):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(step_s)
