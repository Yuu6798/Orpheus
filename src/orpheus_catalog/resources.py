"""Paths shared by catalog and commands, independent of the caller's current directory."""
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
# Only an editable install has the original src layout. Never fall back to a
# caller's working copy or the parent directory of site-packages in a wheel.
SOURCE_TREE = _PACKAGE.parent.name == "src" and (_PACKAGE.parents[1] / "pyproject.toml").is_file()
ROOT = _PACKAGE.parents[1] if SOURCE_TREE else _PACKAGE / "_resources"
