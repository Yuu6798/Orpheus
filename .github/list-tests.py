"""Print the pytest files for one part of a job: list-tests.py PART PARTS [--portable]."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("tests", "tools/model3d/tests")  # testpaths in pyproject.toml
# These compare bytes with references that only the Linux job builds on its own CPU. --portable leaves them out.
FIXED_REFERENCE = {"test_output_golden.py", "test_dance_compat.py", "test_m3d_output_golden.py"}


def files(part: int, parts: int, portable: bool = False) -> list[str]:
    found = [path.relative_to(ROOT).as_posix() for folder in FOLDERS for path in sorted((ROOT / folder).glob("test_*.py"))
             if not (portable and path.name in FIXED_REFERENCE)]
    return found[part::parts]


if __name__ == "__main__":
    names = files(int(sys.argv[1]), int(sys.argv[2]), "--portable" in sys.argv[3:])
    # Bytes: with text output, Bash on Windows would keep a CR in every name.
    sys.stdout.buffer.write(("\n".join(names) + "\n").encode())
