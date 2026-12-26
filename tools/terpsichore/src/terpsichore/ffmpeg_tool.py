"""ffmpeg の実行ファイルの選び方。mv・model3d・terpsichore で同じ順にする（docs/dependencies.md の「FFmpeg の選び方」）。

1. 環境変数 ORPHEUS_FFMPEG（実行ファイルのパス。system なら PATH の版）。使えなければ止まり、別の版には変えない
2. imageio-ffmpeg の wheel に入っている版（IMAGEIO_FFMPEG_EXE は見ない）
3. PATH の ffmpeg

2 と 3 は、3 秒以内に `-version` に答えたものだけを使う。別々に入れる 3 つのパッケージなので、このファイルは
tools/terpsichore/src/terpsichore/ffmpeg_tool.py と同じ中身を置き、tests/test_ffmpeg_three_packages.py で揃いを確かめる。
"""
import os
import shutil
import subprocess
from importlib.resources import files
from pathlib import Path


def bundled():
    try:
        from imageio_ffmpeg._definitions import FNAME_PER_PLATFORM
        from imageio_ffmpeg._utils import get_platform

        name = FNAME_PER_PLATFORM.get(get_platform())
        return str(files("imageio_ffmpeg.binaries") / name) if name else None
    except (ImportError, OSError, AttributeError, TypeError):
        return None


def _problem(path):
    """使えない理由。使えるなら None。"""
    if not path or not Path(path).is_file():
        return "実行ファイルがありません"
    if not os.access(path, os.X_OK):
        return "実行できるファイルではありません"
    try:
        shown = subprocess.run([path, "-version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=3)
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)
    if shown.returncode or not shown.stdout.startswith(b"ffmpeg version "):
        return f"-version に答えません（終了コード {shown.returncode}）"
    return None


def resolve():
    """(絶対パス, 選んだ理由の一覧)。使えるものが無ければ (None, 理由の一覧)。"""
    configured = os.environ.get("ORPHEUS_FFMPEG")
    if configured == "system":
        candidates = [("ORPHEUS_FFMPEG=system", shutil.which("ffmpeg"))]
    elif configured:
        path = os.path.expanduser(configured)
        candidates = [("ORPHEUS_FFMPEG", shutil.which(path) or path)]
    else:
        candidates = [("imageio-ffmpeg", bundled()), ("PATH", shutil.which("ffmpeg"))]
    reasons = []
    for source, path in candidates:
        problem = _problem(path)
        if problem is None and path is not None:
            return str(Path(path).resolve()), reasons
        reasons.append(f"{source}: {problem}" + (f"（{path}）" if path else ""))
    return None, reasons
