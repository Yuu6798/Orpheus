"""Resolve MV's FFmpeg without inheriting imageio's unrelated environment override.

Passive discovery never starts a process. Execution checks are bounded; successful
checks are reused only while the executable's identity and metadata stay the same.
An explicit ORPHEUS_FFMPEG selection fails closed instead of silently changing it.
"""
import os
import shutil
import subprocess
from importlib.resources import files
from pathlib import Path

_PROBED = {}


def bundled_ffmpeg():
    """Return the installed platform wheel's binary, not imageio's env/PATH choice."""
    try:
        from imageio_ffmpeg._definitions import FNAME_PER_PLATFORM
        from imageio_ffmpeg._utils import get_platform
        name = FNAME_PER_PLATFORM.get(get_platform())
        return str(files("imageio_ffmpeg.binaries") / name) if name else None
    except (ImportError, OSError, AttributeError, TypeError):
        return None


def _probe(path, timeout):
    try:
        stat = Path(path).stat()
        key = (str(Path(path).resolve()), stat.st_dev, stat.st_ino,
               stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_mode)
        if key in _PROBED:
            return _PROBED[key], None
        result = subprocess.run([path, "-version"], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", timeout=timeout)
        first = result.stdout.splitlines()[0] if result.stdout else ""
        tokens = first[len("ffmpeg version "):].split() if first.startswith("ffmpeg version ") else []
        if result.returncode or not tokens:
            return None, f"FFmpeg version probe failed ({result.returncode}): {first[:200]}"
        version = tokens[0]
        if len(_PROBED) >= 32:
            _PROBED.clear()
        _PROBED[key] = version
        return version, None
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)


def resolve_ffmpeg(*, probe=False, timeout=3.0):
    """Return path/source/version/runnable/fallbacks/error for the selected binary.

    Order: ORPHEUS_FFMPEG (path or 'system'), bundled wheel, PATH. Missing or
    blocked default binaries fall through; explicit selections never do. The
    passive result describes discovery only (runnable=None), not execution.
    """
    configured = os.environ.get("ORPHEUS_FFMPEG")
    if configured == "system":
        candidates = [(shutil.which("ffmpeg"), "system")]
    elif configured:
        expanded = os.path.expanduser(configured)
        candidates = [(shutil.which(expanded) or expanded, "override")]
    else:
        candidates = [(bundled_ffmpeg(), "bundled"), (shutil.which("ffmpeg"), "path")]
    failures = []
    for path, source in candidates:
        version = None
        if not path or not Path(path).is_file():
            error = "FFmpeg executable was not found"
        elif not os.access(path, os.X_OK):
            error = "FFmpeg executable is not executable"
        elif probe:
            version, error = _probe(path, timeout)
        else:
            error = None
        if error is None and path:
            return {"path": str(Path(path).resolve()), "source": source, "version": version,
                    "runnable": True if probe else None, "fallbacks": failures, "error": None}
        failures.append({"path": path, "source": source, "reason": error})
    return {"path": None, "source": candidates[0][1] if configured else None,
            "version": None, "runnable": False, "fallbacks": failures,
            "error": "; ".join(f"{item['source']}: {item['reason']}" for item in failures)}
