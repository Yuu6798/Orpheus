"""歌詞の組み方の部品（禁則・文節・ルビ・縦書きの単位）。描画はしない。"""
import pytest

from mv_pipeline import typesetting as t
from mv_pipeline.io import PipelineError


def test_graphemes_keep_one_visible_letter_together():
    assert t.graphemes("か\u3099e\u0301👩\u200d👩\u200d👧🇯🇵🇫🇷👍🏽葛\U000e0100") == [
        "か\u3099", "e\u0301", "👩\u200d👩\u200d👧", "🇯🇵", "🇫🇷", "👍🏽", "葛\U000e0100"]
    plain = "声をツナイデ sing! 12"
    assert t.graphemes(plain) == list(plain)


@pytest.mark.parametrize("text", ["אהבה", "حب", "नमस्ते", "สวัสดี", "👩\u200d👧"])
def test_unsupported_scripts_are_refused(text):
    with pytest.raises(PipelineError, match="描けません"):
        t.require_script(text, "L1")


def test_common_scripts_are_accepted():
    for text in ("声をつなぐ", "사랑", "Ünïcode", "Привет", "👍🏽", "é"):
        t.require_script(text, "L1")


@pytest.mark.parametrize("pair", ["あ、", "あ」", "「あ", "カー", "きゃ", "……", "5%", "￥5", "ab", "?!", "3.", "々々"])
def test_no_break_inside(pair):
    assert not t.may_break(*pair)


def test_breaks_obey_the_rules_and_lose_nothing():
    text = "「声をつないで」、いつか歩き出す……その日まで。"
    for prefer in ("phrase", "char"):
        for width in range(5, 24):
            rows = t.break_lines(text, len, width, prefer=prefer)
            assert "".join(rows) == text and max(map(len, rows)) <= width
            assert all(t.may_break(a[-1], b[0]) for a, b in zip(rows, rows[1:]))
            assert not any(row[0] in t.NO_START or row[-1] in t.NO_END for row in rows)


def test_phrase_breaks_avoid_the_middle_of_a_phrase(monkeypatch):
    text = "遠い空へ声をつないで"
    monkeypatch.setattr(t, "_tokenizer", lambda: None)     # Janome の無い環境
    assert t.phrases(text) == (["遠い", "空へ", "声をつないで"], "script")
    assert t.break_lines(text, len, 7) == ["遠い空へ", "声をつないで"]


def test_janome_phrases_when_installed():
    pytest.importorskip("janome")
    found, how = t.phrases("永遠の空を見上げて歩き出す")
    assert how == "janome" and "".join(found) == "永遠の空を見上げて歩き出す" and found[0] == "永遠の"


def test_kept_range_and_line_limit():
    assert t.break_lines("一二三四五六", len, 4, prefer="char", keep=[(2, 5)]) != ["一二三", "四五六"]
    with pytest.raises(PipelineError, match="2 行以内"):
        t.break_lines("一二三四五六", len, 2, max_lines=2)
    with pytest.raises(PipelineError, match="分けられません"):
        t.break_lines("unbreakable", len, 4)


def test_kept_range_counts_from_the_given_text_and_the_limit_finds_a_way():
    assert "".join(t.break_lines("  いろはに", len, 3, prefer="char", keep=[(4, 6)])) == "いろはに"
    assert "はに" in t.break_lines("  いろはに", len, 3, prefer="char", keep=[(4, 6)])
    # 文節を避けた安い分け方が行数を使い切っても、上限に収まる分け方を見つける
    rows = t.break_lines("b と空びAっ、…bAとb、bと。1く", len, 4, max_lines=5)
    assert len(rows) <= 5 and "".join("".join(rows).split()) == "bと空びAっ、…bAとb、bと。1く"


def test_ruby_notation():
    assert t.parse_ruby("｜君の街《ここ》で永遠《とわ》に") == ("君の街で永遠に", ((0, 3, "ここ"), (4, 6, "とわ")))
    assert t.find_ruby("空と空", [["空", "そら"], ["空", "くう"]]) == ((0, 1, "そら"), (2, 3, "くう"))
    assert t.slice_ruby(((0, 3, "a"), (4, 6, "b")), 3, 7) == ((1, 3, "b"),)
    for bad in ("《あ》", "空《そら"):
        with pytest.raises(PipelineError, match="記法"):
            t.parse_ruby(bad)
    with pytest.raises(PipelineError, match="見つかりません"):
        t.find_ruby("空", [["海", "うみ"]])


def test_vertical_units():
    text = "第12話ー「A」2026年 Love's、っ!?"
    units = t.vertical_units(text)
    assert "".join(u.text for u in units) == text
    assert [text[u.start:u.start + len(u.text)] for u in units] == [u.text for u in units]
    kinds = {u.text: u.kind for u in units}
    assert kinds == {"第": "upright", "12": "combine", "話": "upright", "ー": "turn", "「": "turn", "A": "upright", "」": "turn",
                     "2026": "side", "年": "upright", " ": "space", "Love's": "side", "、": "corner", "っ": "small", "!?": "combine"}
    assert [u.kind for u in t.vertical_units("2026", combine=4)] == ["combine"]
