"""合成したモーラ列で口形の切り替わりを調べる。音声やキャラクターの絵は不要。"""
import math

import pytest

from mv_pipeline.lipsync import LipSync


REST = dict.fromkeys("AIUEOM", 0.0)


@pytest.mark.parametrize("syllable, shape", [
    ("kya", "A"), ("shi", "I"), ("tsu", "U"), ("e", "E"), ("jo", "O"), ("n", "M"), ("Q", "M"),
])
def test_sustained_shape_and_silence(syllable, shape):
    sync = LipSync([[syllable, 1, 1.4]])
    assert sync.weights(1.6) == sync.weights(0.8) == LipSync([]).weights(0) == REST
    weights = sync.weights(1.2)
    assert weights[shape] > 0.9
    assert {**weights, shape: 0} == REST


@pytest.mark.parametrize("syllable", ["mu", "bu", "pu"])
def test_bilabial_closes_early_and_releases_into_vowel(syllable):
    sync = LipSync([("o", 0.25, 0.5), (syllable, 0.5, 0.75)])
    assert sync.weights(0.45) == pytest.approx({**REST, "M": 0.972})
    onset = sync.weights(0.5)
    assert onset == pytest.approx({**REST, "M": 0.799348100469, "U": 0.17433902254})
    quiet = sync.weights(0.5, strength=0.4)
    assert quiet["M"] == onset["M"]
    assert quiet["U"] == pytest.approx(0.4 * onset["U"])
    assert sync.weights(0.6)["M"] == 0


def test_blending_is_not_normalized_and_time_can_be_sampled_in_any_order():
    rows = [["a", 0.25, 0.5], ["i", 0.5, 0.75]]
    sync = LipSync(rows)
    blend = sync.weights(0.488)
    assert blend["A"] > 0 and blend["I"] > 0
    assert sum(blend.values()) > 1
    rows[1][0] = "Q"
    assert sync.weights(0.7)["I"] > 0
    assert sync.weights(0.488) == blend


def test_consonant_dip_long_vowel_and_breath():
    sync = LipSync([["mu", 0.5, 0.75], ["sha", 0.75, 1], ["e", 1.2, 2.4]])
    assert sync.weights(0.72) == pytest.approx({**REST, "U": 0.534367680726, "A": 0.288065434869})
    assert sync.weights(1.1) == REST
    assert sync.weights(1.4)["E"] == pytest.approx(0.919672280897)
    assert sync.weights(1.8)["E"] == pytest.approx(0.981933454937)
    assert sync.weights(2.4)["E"] == pytest.approx(0.352627492165)
    assert sync.weights(2.5) == REST


@pytest.mark.parametrize("mora", [
    None, {}, "ai", [None], [["a", 0]], [["a", 0, 1, 2]],
    [["", 0, 1]], [["hello", 0, 1]], [["kk", 0, 1]], [[[], 0, 1]],
    [["a", -1, 1]], [["a", 1, 1]], [["a", 2, 1]], [["a", 0, 1], ["i", 0.99, 2]],
    [["a", 1, 2], ["i", 0, 1]],
])
def test_bad_mora_rejected_at_construction(mora):
    with pytest.raises(ValueError, match="mora"):
        LipSync(mora)


@pytest.mark.parametrize("value", [True, "1", None, math.nan, math.inf, -math.inf, 10**400, 1e308])
def test_only_finite_numbers(value):
    with pytest.raises(ValueError, match="mora"):
        LipSync([["a", value, 2]])
    with pytest.raises(ValueError, match="mora"):
        LipSync([["a", 0, value]])
    with pytest.raises(ValueError, match="t"):
        LipSync([]).weights(value)
    with pytest.raises(ValueError, match="strength"):
        LipSync([]).weights(0, strength=value)


def test_sample_bounds():
    sync = LipSync([["a", 0, 1]])
    assert sync.weights(0.5, strength=0) == REST
    with pytest.raises(ValueError):
        sync.weights(-0.01)
    for strength in (-0.1, 1.1):
        with pytest.raises(ValueError):
            sync.weights(0, strength=strength)
