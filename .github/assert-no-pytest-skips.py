"""Require the selected CI tests to run, including tests skipped during collection.

Usage: assert-no-pytest-skips.py REPORT.xml [REASON ...]. A skip is accepted only if its reason contains a REASON.
"""
import sys
from xml.etree import ElementTree


def main(path: str, *allowed: str) -> str | None:
    cases = ElementTree.parse(path).findall(".//testcase")  # noqa: S314 (pytest wrote this file in the same job)
    if not cases:
        return "pytest reported no test cases"
    skipped = [(case, found.get("message") or "") for case in cases if (found := case.find("skipped")) is not None]
    refused = [(case, reason) for case, reason in skipped if not any(text in reason for text in allowed)]
    for case, reason in skipped:
        print(f"{case.get('classname')}::{case.get('name')} ({reason})")
    if refused:
        return f"pytest skipped {len(refused)} of {len(cases)} cases"
    print(f"pytest ran {len(cases) - len(skipped)} of {len(cases)} selected cases")
    return None


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
