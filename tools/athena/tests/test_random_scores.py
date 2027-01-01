"""A few of the random scores behind docs/evaluations.md. They have to go on working."""

import pytest
from random_scores import drawn_score, plain_score, tried


@pytest.mark.parametrize("seed", [2002, 2012, 2015, 2023, 2046])
def test_scores_with_random_values_pass(seed):
    assert tried(drawn_score(seed)).get("failed") == []


@pytest.mark.parametrize("seed", [1003, 1010])
def test_scores_with_nothing_but_times_pass(seed):
    assert tried(plain_score(seed)).get("failed") == []


def test_what_cannot_be_done_is_refused_with_a_reason():
    assert "It could land at" in tried(drawn_score(2042))["refused"]
