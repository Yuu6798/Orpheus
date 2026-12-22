"""CI の補助スクリプト: Windows / macOS の分担に漏れが無いこと、許していない skip が不合格になること。"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def helper(name, *args):
    return subprocess.run([sys.executable, str(ROOT / ".github" / name), *map(str, args)], capture_output=True, timeout=60)


def test_desktop_parts_cover_every_test_file_except_the_fixed_reference_comparisons():
    parts = [helper("list-desktop-tests.py", part, 2).stdout for part in (0, 1)]
    assert all(b"\r" not in part for part in parts)
    listed = [name for part in parts for name in part.decode().split()]
    every = {path.relative_to(ROOT).as_posix() for folder in ("tests", "tools/model3d/tests")
             for path in (ROOT / folder).glob("test_*.py")}
    assert len(listed) == len(set(listed)) and set(listed) < every
    assert {Path(name).name for name in every - set(listed)} == {
        "test_output_golden.py", "test_dance_compat.py", "test_m3d_output_golden.py"}


@pytest.mark.parametrize(("reasons", "allowed", "code"), [
    ((), (), 0), (("symlinks unavailable",), ("symlink",), 0), (("symlinks unavailable",), (), 1),
    (("symlinks unavailable", "could not import 'cv2'"), ("symlink",), 1)])
def test_only_the_named_skip_reasons_are_accepted(tmp_path, reasons, allowed, code):
    skipped = "".join(f'<testcase classname="a" name="s"><skipped message="{text}"/></testcase>' for text in reasons)
    report = tmp_path / "report.xml"
    report.write_text(f'<testsuite><testcase classname="a" name="ran"/>{skipped}</testsuite>', encoding="utf-8")
    assert helper("assert-no-pytest-skips.py", report, *allowed).returncode == code
    report.write_text("<testsuite/>", encoding="utf-8")
    assert helper("assert-no-pytest-skips.py", report).returncode == 1
