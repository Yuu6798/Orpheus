"""Takes that several tests look at. They are calculated once and never changed: a test that breaks one copies it."""

import shutil
from pathlib import Path

import pytest

from athena.api import build

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Gives the folder and the summary of a scene: "demo" or the name of an example."""
    home, done = tmp_path_factory.mktemp("takes"), {}

    def get(name):
        if name not in done:
            from athena.demo import build_score

            source = build_score() if name == "demo" else EXAMPLES / f"{name}.py"
            done[name] = home / name, build(source, home / name)
        return done[name]

    return get


@pytest.fixture
def copied(built, tmp_path):
    """A take that may be damaged."""

    def get(name):
        return Path(shutil.copytree(built(name)[0], tmp_path / name))

    return get
