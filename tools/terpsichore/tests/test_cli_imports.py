"""Check the real parser in fresh interpreters, independently of pytest's numerical fixtures."""

import subprocess
import sys

import pytest

from terpsichore import ARRANGEMENTS, generation
from terpsichore.patterns import PATTERNS


def test_arrangement_choices_follow_the_generator():
    assert ARRANGEMENTS == generation.ARRANGEMENTS == ("study", "phrase", *PATTERNS)


@pytest.mark.parametrize(
    "args", [("--version",), ("--help",), ("demo", "--help"), ("rig", "--help"), ("sway", "--help")]
)
def test_cli_information_needs_no_numerical_backend(args):
    probe = """
import sys
from terpsichore.cli import main
try:
    main(sys.argv[1:])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError("expected an argparse exit")
assert not {"numpy", "scipy", "PIL"}.intersection(sys.modules)
"""
    completed = subprocess.run([sys.executable, "-c", probe, *args], capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout
