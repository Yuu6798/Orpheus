"""Exercise the interactive launcher's error routes without opening a browser or pausing."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(directory, code, **vars):
    # Pass only a fixed command to cmd. The working directory can contain spaces and '&'.
    result = subprocess.run(
        [os.environ["COMSPEC"], "/d", "/c", r"call .\Start-Orpheus.cmd --check"],
        cwd=directory, env={**os.environ, **vars}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=90,
    )
    output = result.stdout.decode("utf-8", errors="replace")
    assert result.returncode != 0 and code in output and "Windows-Help.html" in output, output
    assert "Press any key" not in output
    print(code, "ok")


def check():
    guide = (ROOT / "Windows-Help.html").read_text(encoding="utf-8")
    for phrase in ["ORP-01", "ORP-02", "ORP-03", "Smart App Control", "--check"]:
        assert phrase in guide
    with tempfile.TemporaryDirectory(prefix="Orpheus 起動 & ") as folder:
        blank = Path(folder)
        shutil.copyfile(ROOT / "Start-Orpheus.cmd", blank / "Start-Orpheus.cmd")
        run(blank, "ORP-01", PATH=os.environ["SystemRoot"] + r"\System32")
        assert not (blank / ".venv-orpheus").exists()
        run(blank, "ORP-02", UV_OFFLINE="1")
        assert not (blank / ".venv-orpheus").exists()
        (blank / "tools/preview").mkdir(parents=True)
        shutil.copyfile(ROOT / "tools/preview/prepare.py", blank / "tools/preview/prepare.py")
        (blank / "pyproject.toml").write_text("[wrong", encoding="ascii")
        (blank / "uv.lock").write_text("", encoding="ascii")
        run(blank, "ORP-02", UV_OFFLINE="1")
        # The preceding CI step installed the locked environment. An explicit bad
        # FFmpeg selection must report the runtime error, never use another one.
        run(ROOT, "ORP-03", ORPHEUS_FFMPEG=str(blank / "missing.exe"), UV_OFFLINE="1")


if __name__ == "__main__":
    check()
