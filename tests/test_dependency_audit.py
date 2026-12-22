"""The temporary Pillow decision must fail closed without relying on a live index."""

import importlib.util
import json
import subprocess
from datetime import UTC, datetime
from io import BytesIO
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
    release = {
        "info": {"version": "13.0.0"},
        "vulnerabilities": [{"id": GHSA, "aliases": [CVE], "fixed_in": [], "withdrawn": None}],
    }
    monkeypatch.setattr(module, "urlopen", lambda url, timeout: BytesIO(json.dumps(release).encode()))
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=lambda args: SimpleNamespace(returncode=1)))
    return module, release


def report():
    alert = {"id": CVE, "aliases": [GHSA], "fix_versions": []}
    return {"dependencies": [{"name": "pillow", "version": "13.0.0", "vulns": [alert]}], "fixes": []}


def test_approved_finding_remains_visible_and_a_clean_audit_needs_no_exception(audit, capsys):
    module, release = audit
    module.check_report(report(), 1, NOW)
    warning = capsys.readouterr().out
    assert "::warning::" in warning and CVE in warning and "2027-01-05" in warning
    release.clear()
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
    module, _ = audit
    data = report()
    dep = data["dependencies"][0]
    dep.update(package)
    dep["vulns"][0].update(advisory)
    with pytest.raises(ValueError):
        module.check_report(data, 1, NOW)


@pytest.mark.parametrize("status", [0, 1, 2])
def test_incomplete_report_extra_finding_and_status_errors_stop(audit, status):
    module, _ = audit
    data = report()
    dep = data["dependencies"][0]
    cases = [[], [dep, dep], [dep, {"name": "another", "skip_reason": "missing"}]]
    if status != 1:
        cases.append([dep])
    for deps in cases:
        with pytest.raises(ValueError):
            module.check_report({"dependencies": deps, "fixes": []}, status, NOW)


def test_expiration_release_or_advisory_change_and_lookup_failure(audit):
    module, release = audit
    with pytest.raises(ValueError, match="expired"):
        module.check_report(report(), 1, datetime(2027, 1, 5, tzinfo=UTC))
    release["vulnerabilities"][0]["fixed_in"] = ["13.0.1"]
    with pytest.raises(ValueError, match="advisory changed"):
        module.check_report(report(), 1, NOW)
    release["info"]["version"] = "13.0.1"
    with pytest.raises(ValueError, match="release or advisories changed"):
        module.check_report(report(), 1, NOW)
    release.clear()
    with pytest.raises(KeyError):
        module.check_report(report(), 1, NOW)


@pytest.mark.parametrize("reference", ["from PIL import ImageMath", "import PIL._imagingmath"])
def test_tracked_reference_blocks_the_exception(audit, reference, monkeypatch, tmp_path):
    module, _ = audit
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
