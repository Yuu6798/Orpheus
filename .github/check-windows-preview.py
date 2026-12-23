"""Run the preview's actual launcher from isolated folders, without GUI or uploads."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.preview import windows  # noqa: E402


def check(folder, env, code=None):
    result = subprocess.run(
        [os.environ["COMSPEC"], "/d", "/c", r".\Start-Orpheus.cmd --check"],
        cwd=folder,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=240,
    )
    output = result.stdout.decode("utf-8", errors="replace")
    if code:
        assert result.returncode != 0 and code in output and "Windows-Help.html" in output, output
    else:
        assert result.returncode == 0 and "fx OK" in output, output
    print(folder.name, code or "fx OK")


def move(folder, target, seconds=30):
    """Rename a folder. Windows may still be scanning programs that just ran, so try again for a while."""
    limit = time.monotonic() + seconds
    while True:
        try:
            return folder.rename(target)
        except PermissionError:
            if time.monotonic() > limit:
                raise
            time.sleep(0.5)


def main():
    with tempfile.TemporaryDirectory(prefix="Orpheus 試用 & ") as temp:
        base = Path(temp)
        files = windows.runtime_files(base)
        minimal = os.environ["SystemRoot"] + r"\System32"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("VIRTUAL_ENV", "ORPHEUS_", "PYTHONPATH"))}
        for mode in ("uv", "pip"):
            home = base / mode
            home.mkdir()
            for name, data in files.items():
                (home / name).write_bytes(data)
            check(home, {**env, "PATH": minimal}, "ORP-01")
            without_uv = {"PATH": minimal, "ORPHEUS_PYTHON": str(Path(sys.base_prefix) / "python.exe")}
            check(home, {**env, **(without_uv if mode == "pip" else {})})
            offline = {**env, "PATH": minimal, "UV_OFFLINE": "1", "PIP_NO_INDEX": "1"}
            check(home, offline)
            home = move(home, base / f"{mode} 移動 後")
            check(home, offline)
            (home / "requirements.txt").write_bytes(b"")
            check(home, offline, "ORP-02")


if __name__ == "__main__":
    main()
