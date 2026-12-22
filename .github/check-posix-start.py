"""Exercise the macOS and Linux launcher: error routes, the real start, a moved folder, and a second start without uv."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("ORPHEUS_", "PYTHONPATH", "VIRTUAL_ENV"))}


def run(folder, code=None, **changed):
    # The double-click entry must work from any current directory.
    result = subprocess.run(["/bin/sh", str(folder / "Start-Orpheus.command"), "--check"], cwd="/", env={**ENV, **changed},
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
    output = result.stdout.decode("utf-8", errors="replace")
    if code:
        assert result.returncode != 0 and code in output, output
    else:
        assert result.returncode == 0 and "fx OK" in output, output
    print(folder.name, code or "fx OK", flush=True)
    return output


def check():
    for name in ("Start-Orpheus.sh", "Start-Orpheus.command"):
        assert os.access(ROOT / name, os.X_OK), name
    with tempfile.TemporaryDirectory(prefix="Orpheus 起動 & ") as temp:
        blank = Path(temp) / "blank"
        blank.mkdir()
        for name in ("Start-Orpheus.sh", "Start-Orpheus.command"):
            shutil.copy(ROOT / name, blank)
        run(blank, "ORP-01", PATH="/usr/bin:/bin")
        run(blank, "ORP-02")
        assert not (blank / ".venv-orpheus").exists()
        source = Path(temp) / "source"
        files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout.decode().split("\0")
        for name in filter(None, files):
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, source / name)
        # Some machines lack Tk or a display. The launcher must then say so instead of opening nothing.
        first = subprocess.run(["uv", "run", "--no-project", "--python", ">=3.11,<3.14", "python", "-c", "import tkinter; tkinter.Tk().destroy()"], cwd="/", env=ENV)
        if first.returncode:
            output = run(source, "ORP-03")
            assert "Tk" in output or "画面を開けません" in output, output
            return
        run(source)
        moved = source.rename(Path(temp) / "移動 後")
        run(moved)
        run(moved, PATH="/usr/bin:/bin")
        run(moved, "ORP-03", ORPHEUS_FFMPEG=str(blank / "missing"))


if __name__ == "__main__":
    check()
