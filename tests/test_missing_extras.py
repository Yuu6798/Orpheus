"""extra が足りない環境の知らせ。別の pytest を起動し、import できないふりをした環境で確かめる。"""
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = """import importlib.util
import sys
real = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a: None if name in {"janome", "wordfreq"} else real(name, *a)
sys.modules["janome"] = None
import pytest
sys.exit(pytest.main(sys.argv[1:]))
"""


def run(tmp_path, code):
    (tmp_path / "conftest.py").write_text((ROOT / "tests/conftest.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n\ndef test_words():\n    pytest.importorskip('janome')\n", encoding="utf-8")
    env = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, "-c", code, "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                           str(tmp_path)], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)


def test_a_missing_extra_is_named_with_the_command_that_adds_it(tmp_path):
    result = run(tmp_path, BLOCK)
    assert result.returncode == 0 and "未検証あり: 1 件" in result.stdout, result.stdout + result.stderr
    assert "japanese" in result.stdout and "--extra japanese" in result.stdout


def test_nothing_is_added_when_every_extra_is_present(tmp_path):
    stub = BLOCK.replace("None if name in", "object() if True or name in").replace('sys.modules["janome"] = None\n', "")
    assert "未検証あり" not in run(tmp_path, stub).stdout


def test_the_setup_instructions_install_every_extra_the_tests_need():
    EXTRAS = runpy.run_path(str(ROOT / "tests/conftest.py"))["EXTRAS"]
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for extra in EXTRAS:
        assert re.search(rf"^{extra} = \[", project, re.M)
    for path in ("CLAUDE.md", "docs/setup.md"):
        command = next(line for line in (ROOT / path).read_text(encoding="utf-8").splitlines()
                       if line.startswith("uv sync --locked") and "model3d" in line)
        assert all(f"--extra {extra}" in command for extra in EXTRAS), (path, command)
