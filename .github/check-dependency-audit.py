"""Run the locked pip-audit. Remove the temporary check when both locks move off Pillow 13.0.0."""

import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta

CVE = "CVE-2026-137940"
GHSA = "GHSA-rr9w-vmjp-9cg9"
VERSION = "13.0.0"
EXPIRES = datetime(2027, 1, 5, tzinfo=UTC)  # Only the owner may move this date (docs/dependencies.md).
REMIND = timedelta(days=14)


def check_sources() -> None:
    # Run at the checkout root. A grep error must never count as "no references".
    result = subprocess.run(
        [
            "git",
            "grep",
            "-il",
            "-e",
            "ImageMath",
            "-e",
            "_imagingmath",
            "--",
            "*.py",
            "*.pyi",
            "*.pyw",
            "*.pyx",
            "*.ipynb",
            "*.ps1",
            "*.sh",
            ":(exclude).github/check-dependency-audit.py",
            ":(exclude)tests/test_dependency_audit.py",
        ]
    )
    if result.returncode != 1:
        raise ValueError("Pillow ImageMath referenced or git grep failed")


def check_report(report: dict, status: int, now: datetime) -> None:
    dependencies = report["dependencies"]
    if not dependencies or report["fixes"] != []:
        raise ValueError("Unexpected pip-audit report")
    findings = []
    for dep in dependencies:
        if "skip_reason" in dep or not dep["name"] or not dep["version"] or not isinstance(dep["vulns"], list):
            raise ValueError("Incomplete pip-audit result")
        findings.extend((dep["name"], dep["version"], v) for v in dep["vulns"])
    if status == 0 and not findings:
        return
    expected = ("pillow", VERSION, {"id": CVE, "aliases": [GHSA], "fix_versions": []})
    if status != 1 or findings != [expected]:
        raise ValueError("pip-audit failed or found an unapproved vulnerability")
    if now >= EXPIRES:
        raise ValueError(f"{CVE} exception expired, update both locks")
    check_sources()
    left = EXPIRES - now
    print(f"::warning::Pillow {VERSION} {CVE} remains open. Unused API exception expires {EXPIRES.isoformat()}")
    if left <= REMIND:
        print(
            f"::warning title=Pillow exception expires in {left.days} days::"
            "Every CI run fails from that date. Follow docs/dependencies.md (Pillow の例外の期限)"
        )


if __name__ == "__main__":
    # A new, empty HTTP cache: every finding, fix version and withdrawal comes from PyPI in this run.
    with tempfile.TemporaryDirectory() as cache:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--strict",
                "--no-deps",
                "--disable-pip",
                "--cache-dir",
                cache,
                "--format",
                "json",
                "--desc",
                "off",
                "--aliases",
                "on",
                "-r",
                sys.argv[1],
            ],
            stdout=subprocess.PIPE,
        )
    print(result.stdout.decode(), flush=True)
    check_report(json.loads(result.stdout), result.returncode, datetime.now(UTC))
