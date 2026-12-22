import json

import pytest

from mv_pipeline import cli
from mv_pipeline.io import PipelineError, atomic_json, read_json
from mv_pipeline.lipsync import _SYLLABLES, LipSync
from mv_pipeline.mora_draft import draft
from mv_pipeline.mora_reading import _KANA, _PAIRS, estimate, hangul_sounds, kana_sounds, spelled_sounds


def _row(*texts, **extra):
    words = [{"text": text, "t": float(i), "end": i + 1.0} for i, text in enumerate(texts)]
    return {"text": "".join(texts), "words": words, **extra}


@pytest.mark.parametrize("text,sounds", [
    ("モーツァルト", "mo o tsa ru to"), ("クォーツ", "kwo o tsu"), ("トゥナイト", "tu na i to"), ("デュエット", "dyu e Q to"),
    ("ねぇ", "ne e"), ("んー", "n n"), ("フューチャー", "fyu u cha a"), ("ヴォイス", "vo i su"), ("ドゥ", "du"), ("ティー", "ti i"),
    ("きゃりー", "kya ri i"), ("ズィ", "zi"),
])
def test_kana_combinations(text, sounds):
    assert kana_sounds(text) == sounds.split()


def test_every_table_entry_is_a_mouth_shape_and_unclear_kana_stay_unresolved():
    assert {*_KANA.values(), *_PAIRS.values()} <= _SYLLABLES
    for text in ("っー", "かゃ", "空", "abc"):
        assert kana_sounds(text) is None


def test_shape_tokens_close_the_lips():
    weights = LipSync([["A", 0, .3], ["M", .3, .6]])
    assert weights.weights(.15)["A"] > .7 and weights.weights(.45)["M"] > .7 and weights.weights(.45)["A"] < .05


def test_other_scripts_are_near_mouth_shapes():
    assert hangul_sounds("사랑") == ["sa", "ra"] and hangul_sounds("밤") == ["pa", "M"] and hangul_sounds("a") is None
    assert spelled_sounds("baby time") == ["ba", "bi", "i", "M"] and spelled_sounds("Hmm") is None


def test_estimates_are_marked_never_replace_written_readings_and_do_not_block():
    pytest.importorskip("janome")
    rows = [_row("君", "は", "空", "へ"), _row("寂", "しい"), _row("東", "京"), _row("love", "サラ"),
            {"text": "夜", "words": [{"text": "夜", "t": 9, "end": 10, "reading": ["yo", "ru"]}]}]
    rows[1]["words"][0]["t"] = 4.0
    filled, count = estimate(rows)
    assert [w["reading"] for w in filled[0]["words"]] == [["ki", "mi"], ["wa"], ["so", "ra"], ["e"]]
    assert filled[1]["words"][0]["reading"] == ["sa", "bi"] and "reading" not in filled[1]["words"][1]
    assert all("reading" not in w for w in filled[2]["words"])            # 「東京」の中の境は決めない
    assert filled[3]["words"][0]["reading_source"] == "estimated:spelling" and "reading" not in filled[3]["words"][1]
    assert filled[4] == rows[4] and count == {"janome": 5, "spelling": 1}
    assert "reading" not in rows[0]["words"][0]
    report, timing = draft([filled[0]])
    assert timing and [i["code"] for i in report["issues"]] == ["estimated_reading"] * 4
    assert not any(i["blocking"] for i in report["issues"])
    assert [i["code"] for i in draft([rows[0]])[0]["issues"]] == ["missing_reading"] * 2


def test_spaces_do_not_shift_a_reading_and_digits_are_not_skipped():
    pytest.importorskip("janome")
    plain = [w["reading"] for w in estimate([_row("夜", "は", "空", "へ")])[0][0]["words"] if "reading" in w]
    for texts in ((" 夜", "は", "空", "へ"), ("夜", "は ", " 空", "へ  "), ("\u3000", "夜", "は", "空", "へ")):
        words = estimate([_row(*texts)])[0][0]["words"]
        assert [w["reading"] for w in words if "reading" in w] == plain and len(plain) == 4 and plain[-1] == ["e"]
    assert spelled_sounds("route 66") is None


def test_cli_option_is_off_by_default_and_reports_a_missing_dictionary(tmp_path, capsys, monkeypatch):
    pytest.importorskip("janome")
    from mv_pipeline import typesetting

    words = tmp_path / "words.json"
    atomic_json(words, [_row("空", "へ")])
    args = ["--response-json", "mora-draft", str(words), "--out"]
    assert cli.main([*args, str(tmp_path / "plain")]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["status"] == "needs_edits"
    assert cli.main([*args, str(tmp_path / "guess"), "--estimate-readings"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["status"] == "draft" and result["estimated_readings"] == {"janome": 2}
    assert read_json(tmp_path / "guess/timing.json")[0]["mora"][2][0] == "e"
    monkeypatch.setattr(typesetting, "_tokenizer", lambda: None)
    with pytest.raises(PipelineError, match="Janome"):
        estimate([_row("空")])
