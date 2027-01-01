"""The reference has to name everything that a score can hold and everything that a take contains."""

from pathlib import Path

import pytest

from athena.contract import read
from athena.gates import JOINT_LIMITS
from athena.score import CLASH, EVENTS, HIT

TEXT = (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8")


def rows(name):
    """All table rows that begin with this name."""
    return [line for line in TEXT.splitlines() if line.startswith("|") and f"`{name}`" in line.split("|")[1]]


@pytest.mark.parametrize("kind, fields", [*EVENTS.items(), ("add_blade_clash", CLASH), ("add_causal_hit", HIT)])
def test_every_field_is_explained(kind, fields):
    (row,) = rows(kind)
    assert [name for name in fields if f"`{name}`" not in row] == []


def test_every_cue_and_every_joint_is_listed(built):
    kinds = {
        c["kind"] for n in ("demo", "duel", "spear_arena") for c in read(built(n)[0] / "action_cues.json")["cues"]
    }
    assert len(kinds) >= 12
    assert [kind for kind in sorted(kinds) if not rows(kind)] == []
    assert [name for name in JOINT_LIMITS if not rows(name)] == []


def test_every_file_of_a_take_is_listed(built):
    take = built("demo")[0]
    for path in take.rglob("*"):
        if path.is_file():
            assert rows(path.name) or rows("actors/NAME/" + path.name), path.name
