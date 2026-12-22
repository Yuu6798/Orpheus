"""文字の時刻と変形の合成テスト。フォントや映像は不要。"""

import math

import pytest

from mv_pipeline.lyric_motion import MODES, LyricMotion


def test_pulse_on_exact_frame_beat():
    phrase = LyricMotion("空", [0], 4, 80, 80, 40, mode="echo", bpm=144)
    t = 70 / 24
    assert phrase.sample(t)[-1].size == pytest.approx(40 * (1.04 + .25 * math.exp(-7 * t)))
    assert phrase.sample(t - 1 / 24)[-1].size < 40.1


def test_simultaneous_onsets_do_not_lose_early_letters():
    phrase = LyricMotion("あ" * 20, [1] * 20, 1.25, 400, 80, 32)
    assert len([g for g in phrase.sample(1) if g.opacity == 1]) == 20


def phrase(**kw):
    args = dict(text="春　風", glyphs=[1, 2], stop=3, x=100, y=50, size=[20, 40])
    return LyricMotion(**(args | kw))


def test_timing_whitespace_and_repeatable_seek():
    times, sizes = [1, 2], [20, 40]
    p = phrase(glyphs=times, size=sizes, mode="rain")
    times[0] = sizes[0] = 0
    assert p.sample(.8) == p.sample(3.01) == ()
    first, = p.sample(.93)
    assert 0 < first.opacity < 1
    a, b = p.sample(2.4)
    assert (a.index, a.char, b.index, b.char) == (0, "春", 1, "風")
    assert (a.x, b.x) == (80, 110)
    assert (a.y, b.y) == pytest.approx((61.2, 53.2))
    assert a.opacity == b.opacity == 1
    a_end, b_end = p.sample(2.94)
    assert 0 < a_end.opacity < b_end.opacity < 1
    assert p.sample(.93) == (first,)


def test_layout_spacing_angle_arc_and_vertical_baseline():
    p = phrase(glyphs=[0, 0], spacing=2, arc=9, angle=90, mode="rain")
    a, b = p.sample(.5)
    assert (a.x, b.x) == pytest.approx((100, 100))
    assert (a.y, b.y) == pytest.approx((98, 35))
    assert a.angle == b.angle == 90
    a, b = phrase(vertical=True, mode="rain", glyphs=[0, 0]).sample(.5)
    assert (a.y, b.y) == pytest.approx((34, 64))
    assert a.x == pytest.approx(100 + 5 * math.sin(1.5 - .14))


def test_lead_advances_entry_without_moving_stop():
    p = phrase(mode="rain", lead=.25)
    assert p.sample(.75) == phrase(mode="rain").sample(1.)
    assert p.sample(2.99) and not p.sample(3.01)


@pytest.mark.parametrize("mode", ["impact", "echo", "surge"])
def test_trail_immediately_precedes_its_glyph(mode):
    opts = dict(mode=mode, size=60, glyphs=[1, 1])
    p = phrase(**opts)
    after, a, after_b, b = p.sample(1)
    assert after.trail and after_b.trail and not a.trail and not b.trail
    assert (after.index, after_b.index) == (a.index, b.index)
    assert (after.x, after.y) == pytest.approx((a.x - 36, a.y + 22))
    assert after.size == pytest.approx(a.size * 1.26)
    assert after.opacity == a.opacity / 2
    assert phrase(trail=False, **opts).sample(1) == (a, b)
    assert not any(g.trail for g in p.sample(1.5))


def test_beat_phase_wraps_at_the_requested_tempo():
    opts = dict(mode="echo", trail=False, beat_origin=.25, size=100)
    on = phrase(bpm=60, **opts).sample(1.25)[0]
    half = phrase(bpm=90, **opts).sample(1.25)[0]
    assert on.size - half.size == pytest.approx(4 * (1 - math.exp(-3.5)))


def test_all_modes_have_distinct_motion_and_valid_opacity():
    poses = set()
    for mode in MODES:
        p = phrase(mode=mode, trail=False)
        poses.add(p.sample(.95))
        for frame in range(100):
            for g in p.sample(frame / 30):
                assert 0 <= g.opacity <= 1 and g.size > 0
                assert all(math.isfinite(v) for v in (g.x, g.y, g.angle, g.size))
    assert len(poses) == 9


def test_tune_and_split_use_the_characters_position_in_the_phrase():
    a, b = phrase(mode="tune", glyphs=[1, 1], size=100).sample(1.5)
    assert (a.angle, b.angle) == pytest.approx((2.1, -2.1))
    assert a.y == b.y == 51
    a, b = phrase(mode="split", glyphs=[1, 1], size=100).sample(.9)
    assert a.x > 100 > b.x


@pytest.mark.parametrize(("key", "value"), [
    ("text", "　 \t"), ("text", None), ("glyphs", [1]), ("glyphs", "12"),
    ("glyphs", [2, 1]), ("glyphs", [-1, 2]), ("glyphs", [1, math.nan]),
    ("stop", 1.8), ("stop", math.inf), ("x", False), ("y", "0"),
    ("size", []), ("size", [1, 0]), ("size", -2), ("size", True),
    ("mode", "unknown"), ("lead", -.1), ("angle", math.inf), ("arc", None),
    ("spacing", 0), ("bpm", 0), ("beat_origin", math.nan),
    ("vertical", "false"), ("trail", 1),
])
def test_invalid_phrase_is_rejected_before_sampling(key, value):
    with pytest.raises(ValueError, match=key):
        phrase(**{key: value})


def test_invalid_time():
    with pytest.raises(ValueError, match="t"):
        phrase().sample(math.nan)


# ---- 字の分け方（units。既定はコードポイントのまま） ------------------------------------------

def test_graphemes_take_one_time_each():
    text = "か\u3099 e\u0301"
    assert len(LyricMotion(text, [0] * 4, 1, 0, 0, 10).text) == 4
    motion = LyricMotion(text, [0, .5], 1, 0, 0, 10, units="grapheme")
    assert motion.text == ("か\u3099", "e\u0301")
    with pytest.raises(ValueError, match="units"):
        LyricMotion("a", [0], 1, 0, 0, 10, units="word")


def test_vertical_units_turn_and_shift_punctuation():
    text = "「ー」、っ12Love"
    options = dict(mode="float", vertical=True, trail=False)
    motion = LyricMotion(text, [0] * 10, 9, 0, 0, 100, units="vertical", **options)
    assert motion.text == ("「", "ー", "」", "、", "っ", "12", "L", "o", "v", "e")
    glyphs = motion.sample(3)
    assert [round(g.angle) for g in glyphs] == [-90, -90, -90, 0, 0, 0, -90, -90, -90, -90]
    column = glyphs[5].x
    assert glyphs[3].x > column + 20 and glyphs[4].x > column + 4
    gaps = [b.y - a.y for a, b in zip(glyphs, glyphs[1:])]
    assert gaps[-1] < .8 * gaps[0]                      # 横倒しの欧文は詰める
    plain = LyricMotion("あ、い", [0] * 3, 9, 0, 0, 100, **options).sample(3)
    assert [g.angle for g in plain] == [0, 0, 0] and max(g.x for g in plain) - min(g.x for g in plain) < 11
