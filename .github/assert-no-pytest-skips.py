"""Require the selected CI tests to run, including tests skipped during collection."""
import sys
from xml.etree import ElementTree


if __name__ == "__main__":
    cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
    if not cases:
        sys.exit("pytest reported no test cases")
    skipped = [case for case in cases if case.find("skipped") is not None]
    if skipped:
        for case in skipped:
            print(f"{case.get('classname')}::{case.get('name')} ({case.find('skipped').get('message')})")
        sys.exit(f"pytest skipped {len(skipped)} of {len(cases)} cases")
    print(f"pytest ran all {len(cases)} selected cases")
