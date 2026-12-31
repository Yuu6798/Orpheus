"""Atomic publication with bounded retries for transient Windows file locks."""

from __future__ import annotations

import os
from time import monotonic as monotonic
from time import sleep
from time import time_ns as time_ns


def atomic_replace(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    attempts: int | None = None,
    step_s: float = 0.05,
    exclusive: bool = False,
) -> None:
    """os.replace の Windows ファイルロック（ウイルス検査や状態照会の一瞬の競合）耐性ラッパー。"""
    tries = (40 if os.name == "nt" else 1) if attempts is None else max(1, attempts)
    for attempt in range(tries):
        try:
            if not exclusive:
                os.replace(source, target)
            elif os.name == "nt":
                os.rename(source, target)  # Fails atomically if target already exists.
            else:
                os.link(source, target)
                os.unlink(source)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            sleep(step_s)
