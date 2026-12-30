"""Work side by side gives what work one after the other gives: the same values in the same order, and the same files."""

import threading

import numpy as np
import pytest
from toy import toy

from daedalus import blocks, crew
from daedalus.contract import hashes
from daedalus.sheets import look


def test_results_come_in_the_order_of_the_list_also_from_within():
    met, inner = threading.Barrier(2, timeout=20), []

    def outer(i):
        if i < 2:
            met.wait()  # only passes if two are at it at once
        inner.append(crew.together(lambda k: 10 * i + k, range(5)))
        return i

    if crew.CORES > 1:
        assert crew.together(outer, range(9)) == list(range(9))
        assert sorted(inner) == [[10 * i + k for k in range(5)] for i in range(9)]


def test_the_first_error_of_the_list_is_the_one_that_is_told():
    def fail(i):
        if i in (3, 7):
            raise ValueError(f"number {i}")
        return i

    with pytest.raises(ValueError, match="number 3"):
        crew.together(fail, range(9))


def test_a_process_of_its_own_gives_the_same_numbers():
    a = np.random.default_rng(3).normal(size=(40, 3))
    assert np.array_equal(crew.away(np.linalg.svd, a)[1], np.linalg.svd(a)[1])
    assert crew.away(lambda: 5) == 5  # cannot be sent, so it is done here
    with pytest.raises(ValueError):  # fails there, and then here with its own message
        crew.away(np.reshape, a, (7, 7))


def test_a_file_is_held_by_one_at_a_time(tmp_path):
    with crew.held(tmp_path / "turn") as mine:
        assert mine
        with crew.held(tmp_path / "turn") as other:
            assert not other
    with crew.held(tmp_path / "turn") as mine:
        assert mine


def test_blocks_that_helpers_made_are_found(tmp_path, monkeypatch):
    spec, folder = toy(tmp_path / "toy"), tmp_path / "ledger"
    first = blocks.Ledger(folder)
    monkeypatch.setattr(blocks, "beside", lambda work, *words: getattr(blocks, work.split(":")[1])(*words))
    if not first.helped:
        told = look(spec, tmp_path / "helped", folder, poses=["rest"], height=120)
        assert "made new" in told["ledger"]["blocks"].values()
        look(spec, tmp_path / "alone", poses=["rest"], height=120)
        assert hashes(tmp_path / "helped") == hashes(tmp_path / "alone")


def test_a_helper_leaves_a_block_that_somebody_is_at_and_waits_when_it_needs_it(tmp_path):
    helper, asked = blocks.Helper(tmp_path / "ledger"), []
    with crew.held(tmp_path / "turn"):
        later = helper._turn(
            tmp_path / "turn", lambda: asked.append(1) or (dict(content="c"), dict(parts=[1], more={"a": 2}))
        )
        assert list(later) == [] and not asked
    assert later["a"] == 2 and list(later) == [1] and blocks.fingerprint(later) and asked == [1]
