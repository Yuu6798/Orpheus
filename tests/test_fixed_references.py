"""The local reference comparison must never write the current golden records."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools import check_golden

    return check_golden


def test_remove_output_overrides_and_use_a_pinned_commit(checker, monkeypatch):
    for name in (
        "ORPHEUS_UPDATE_GOLDEN",
        "ORPHEUS_GOLDEN_DIR",
        "PYTEST_ADDOPTS",
        "UV_PROJECT_ENVIRONMENT",
        "VIRTUAL_ENV",
        "PYTHONPATH",
    ):
        monkeypatch.setenv(name, "not-the-reference")
        assert name not in checker.environment()
    expected = checker.WINDOWS_REFERENCE if sys.platform == "win32" else checker.CI_REFERENCE
    assert checker.REFERENCE == expected and len(expected) == 40 and int(expected, 16)


def test_refuse_existing_output_even_if_fetch_requested(checker, tmp_path, monkeypatch):
    keep = tmp_path / "original.txt"
    keep.write_text("original", encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("should stop before running git"))
    with pytest.raises(FileExistsError):
        checker.prepare(tmp_path / "temp", tmp_path, fetch=True)
    assert keep.read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("body", ["", '<testcase name="example"><skipped message="missing"/></testcase>'])
def test_skipped_or_empty_comparisons_fail(checker, monkeypatch, tmp_path, body):
    def pytest_run(directory, *args, **extra):
        assert directory == checker.ROOT and extra == {"ORPHEUS_GOLDEN_DIR": str(tmp_path / "expected")}
        assert all(test in args for test in (*checker.TESTS, checker.DANCE))
        (argument,) = [a for a in args if a.startswith("--junitxml=")]
        Path(argument.split("=", 1)[1]).write_text(f"<testsuite>{body}</testsuite>", encoding="utf-8")

    monkeypatch.setattr(checker, "_python", pytest_run)
    with pytest.raises(subprocess.CalledProcessError):
        checker.compare(tmp_path / "expected")
