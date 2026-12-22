"""The temporary Pillow decision must fail closed without relying on a live index."""

import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "check-dependency-audit.py"
NOW = datetime(2026, 12, 22, tzinfo=UTC)
CVE = "CVE-2026-137940"
GHSA = "GHSA-rr9w-vmjp-9cg9"


@pytest.fixture
def audit(monkeypatch):
    spec = importlib.util.spec_from_file_location("audit", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=lambda args: SimpleNamespace(returncode=1)))
    return module


def report():
    alert = {"id": CVE, "aliases": [GHSA], "fix_versions": []}
    return {"dependencies": [{"name": "pillow", "version": "13.0.0", "vulns": [alert]}], "fixes": []}


def test_approved_finding_remains_visible_and_a_clean_audit_needs_no_exception(audit, capsys):
    module = audit
    module.check_report(report(), 1, NOW)
    warning = capsys.readouterr().out
    assert "::warning::" in warning and CVE in warning and "2027-01-05" in warning
    clean = {"dependencies": [{"name": "pillow", "version": "14.0.0", "vulns": []}], "fixes": []}
    module.check_report(clean, 0, datetime(2027, 2, 1, tzinfo=UTC))
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    ("package", "advisory"),
    [
        ({"name": "other"}, {}),
        ({"version": "12.0.0"}, {}),
        ({}, {"fix_versions": ["13.0.1"]}),
        ({}, {"aliases": []}),
        ({}, {"id": "other"}),
    ],
)
def test_only_one_exact_unfixed_advisory(audit, package, advisory):
    module = audit
    data = report()
    dep = data["dependencies"][0]
    dep.update(package)
    dep["vulns"][0].update(advisory)
    with pytest.raises(ValueError):
        module.check_report(data, 1, NOW)


@pytest.mark.parametrize("status", [0, 1, 2])
def test_incomplete_report_extra_finding_and_status_errors_stop(audit, status):
    module = audit
    data = report()
    dep = data["dependencies"][0]
    cases = [[], [dep, dep], [dep, {"name": "another", "skip_reason": "missing"}]]
    if status != 1:
        cases.append([dep])
    for deps in cases:
        with pytest.raises(ValueError):
            module.check_report({"dependencies": deps, "fixes": []}, status, NOW)


def test_reminder_starts_14_days_before_the_deadline_and_the_deadline_stops(audit, capsys):
    module = audit
    for now, days in ((datetime(2026, 12, 21, 23, 59, tzinfo=UTC), None), (NOW, "14 days"),
                      (datetime(2027, 1, 4, 23, 59, tzinfo=UTC), "0 days")):
        module.check_report(report(), 1, now)
        out = capsys.readouterr().out
        assert out.count("::warning") == (2 if days else 1) and (days is None or days in out)
    with pytest.raises(ValueError, match="expired"):
        module.check_report(report(), 1, datetime(2027, 1, 5, tzinfo=UTC))


def test_each_run_asks_pypi_with_a_new_cache_and_passes_its_answer_on(tmp_path):
    """別プロセスで動かす。pip_audit の代役が、受け取った cache の場所と中身を書き残す。"""
    (tmp_path / "pip_audit.py").write_text(
        "import json, os, pathlib, sys\n"
        "cache = pathlib.Path(sys.argv[sys.argv.index('--cache-dir') + 1])\n"
        "assert cache.is_dir() and not any(cache.iterdir())\n"
        "(cache / 'old').write_text('x')\n"
        "with open(pathlib.Path(__file__).with_name('log'), 'a') as log: log.write(str(cache) + '\\n')\n"
        "vulns = json.loads(os.environ['VULNS'])\n"
        "dep = {'name': 'pillow', 'version': '13.0.0', 'vulns': vulns}\n"
        "print(json.dumps({'dependencies': [dep], 'fixes': []}))\n"
        "sys.exit(1 if vulns else 0)\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    fixed = [{"id": CVE, "aliases": [GHSA], "fix_versions": ["13.0.1"]}]
    for vulns, code in (([], 0), (fixed, 1)):
        done = subprocess.run([sys.executable, str(SCRIPT), "unused.txt"], env={**env, "VULNS": json.dumps(vulns)},
                              cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert done.returncode == code, done.stderr
    assert "unapproved" in done.stderr
    caches = (tmp_path / "log").read_text().split()
    assert len(set(caches)) == 2 and not any(Path(cache).exists() for cache in caches)


@pytest.mark.parametrize("reference", ["from PIL import ImageMath", "import PIL._imagingmath"])
def test_tracked_reference_blocks_the_exception(audit, reference, monkeypatch, tmp_path):
    module = audit
    module.subprocess = subprocess
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(ValueError, match="grep failed"):
        module.check_report(report(), 1, NOW)
    subprocess.run(["git", "init", "-q"], check=True)
    source = tmp_path / "sample.py"
    source.write_text("from PIL import Image\n", encoding="utf-8")
    subprocess.run(["git", "add", "sample.py"], check=True)
    module.check_report(report(), 1, NOW)
    source.write_text(reference + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ImageMath"):
        module.check_report(report(), 1, NOW)
