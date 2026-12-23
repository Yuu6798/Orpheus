"""User word lists: format checks, suggestions, long readings, and recorded versions."""

import json

import pytest

from mv_pipeline import cli
from mv_pipeline.io import PipelineError, sha256
from mv_pipeline.story import dictionary, kanji
from mv_pipeline.story.common import load

LONG = "ほしふるおかのだいてんもんだい"  # 15 kana, longer than the usual window


def write(path, body, encoding="utf-8"):
    path.write_bytes(body.encode(encoding))
    return path


def test_three_formats_give_the_same_word(tmp_path):
    full = write(tmp_path / "a.csv", "月読殿,1288,1288,4000,名詞,固有名詞,一般,*,*,*,月読殿,ツクヨミデン,ツクヨミデン\n")
    simple = write(tmp_path / "b.csv", "月読殿,固有名詞,ツクヨミデン\n")
    tabs = write(tmp_path / "c.txt", "!Dictionary Tool\r\nつくよみでん\t月読殿\t固有名詞\r\n", "utf-16")
    found = [dictionary.read(p) for p in (full, simple, tabs)]
    assert [r["format"] for _, r in found] == ["ipadic", "simple", "tsv"]
    assert {(rows[0][0], rows[0][4], rows[0][7]) for rows, _ in found} == {("月読殿", "名詞,固有名詞,一般,*", "つくよみでん")}
    assert found[0][1]["sha256"] == sha256(full) and found[2][1]["suggestible"] == 1


@pytest.mark.parametrize(
    "body, message",
    [
        ("月読殿,名詞\n", r"1 行目: 列の数"),
        ("月読殿,名詞,ツクヨミ\n月,1285,1285,1,名詞,一般,*,*,*,*,月,ツキ,ツキ\n", r"2 行目: .*別の形式"),
        ("月読殿,名詞,moon\n", r"1 行目: よみ"),
        ("月,9999,1,1,名詞,一般,*,*,*,*,月,ツキ,ツキ\n", r"左文脈 ID"),
        ("月,1285,1285,x,名詞,一般,*,*,*,*,月,ツキ,ツキ\n", r"コスト"),
        ("# comment only\n", r"語がありません"),
        (" 月,名詞,ツキ\n", r"表記"),
        ('"月,名詞,ツキ\n', r"1 行目"),
    ],
)
def test_bad_rows_are_named_by_line(tmp_path, body, message):
    with pytest.raises(PipelineError, match=message):
        dictionary.read(write(tmp_path / "d.csv", body))


def test_unknown_encoding_and_duplicate_file_are_refused(tmp_path):
    with pytest.raises(PipelineError, match="UTF-8"):
        dictionary.read(write(tmp_path / "d.csv", "月読殿,名詞,ツクヨミ\n", "cp932"))
    path = write(tmp_path / "e.csv", "月読殿,名詞,ツクヨミ\n")
    with pytest.raises(PipelineError, match="重複"):
        dictionary.Words([path, path])


def test_standard_suggestions_use_the_list_and_default_report_is_unchanged(tmp_path):
    song = write(tmp_path / "song.txt", "つくよみでんの夜\nかのつくよみでんです\n")
    words = write(tmp_path / "w.tsv", "つくよみでん\t月読殿\t固有名詞\nつかわない\t不使用\n")
    kanji.review(song, tmp_path / "plain")
    plain = load(tmp_path / "plain/report.json")
    assert "dictionaries" not in plain and not any(c["reading"] == "つくよみでん" for c in plain["candidates"])
    result = kanji.review(song, tmp_path / "with", user=[words])
    report = load(tmp_path / "with/report.json")
    found = [c for c in report["candidates"] if c["reading"] == "つくよみでん"]
    assert found[0]["options"] == ["月読殿"] and found[0]["reason"] == "利用者の辞書の表記" and result["applied"] == 0
    assert report["dictionaries"]["user"][0]["sha256"] == sha256(words)
    body = (tmp_path / "with/index.html").read_text("utf-8")
    assert "不使用" not in body and "w.tsv" in body


def test_extended_reads_long_words_and_records_versions(tmp_path, capsys):
    pytest.importorskip("janome")
    pytest.importorskip("wordfreq")
    song = write(tmp_path / "song.txt", f"ぼくらは{LONG}みたいだ\n")
    words = write(tmp_path / "w.csv", f"星降丘大天門台,固有名詞,{LONG}\n")
    base = ["story", "kanji", str(song)]
    args = [*base, str(tmp_path / "a"), "--extended", "--user-dictionary", str(words)]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    report = load(tmp_path / "a/report.json")
    row = next(c for c in report["candidates"] if c["source"] == LONG)
    assert row["options"][0] == "星降丘大天門台" and row["reason"] == "利用者の辞書の読み"
    assert result["dictionaries"]["max_span"] == len(LONG) and result["dictionaries"]["janome"]
    # A window set by hand is respected, so the word is not found. The strict boundary rule skips it as well.
    assert cli.main([*base, str(tmp_path / "b"), "--extended", "--user-dictionary", str(words), "--max-span", "12"]) == 0
    assert not any(c["source"] == LONG and c["basis"] == "extended" for c in load(tmp_path / "b/report.json")["candidates"])
    capsys.readouterr()
    assert cli.main([*base, str(tmp_path / "c"), "--extended", "--record-versions"]) == 0
    assert load(tmp_path / "c/report.json")["dictionaries"]["user"] == []
    assert cli.main([*base, str(tmp_path / "d"), "--extended", "--max-span", "4"]) != 0


def test_own_words_are_not_pushed_out_by_the_limit_of_five(tmp_path):
    song = write(tmp_path / "song.txt", "つきの夜\n")
    rules = tmp_path / "rules.json"
    many = ["月", "槻", "付き", "憑き", "突き", "搗き"]
    rules.write_text(json.dumps({"entries": {"つき": many}}, ensure_ascii=False), "utf-8")
    words = write(tmp_path / "w.tsv", "つき\t都岐\t地名\n")
    kanji.review(song, tmp_path / "own", user=[words])
    assert load(tmp_path / "own/report.json")["candidates"][0]["options"][0] == "都岐"
    # The list written for this work still comes first.
    kanji.review(song, tmp_path / "both", dictionary=rules, user=[words])
    assert load(tmp_path / "both/report.json")["candidates"][0]["options"] == many[:5]


def test_ignored_lines_and_unknown_categories_are_reported(tmp_path):
    rows, record = dictionary.read(write(tmp_path / "w.tsv", "!IME\n# note\nつき\t都岐\tカ行五段\n"))
    assert len(rows) == 1 and record["comment_lines"] == 2 and record["read_as_noun"] == ["カ行五段"]
    assert dictionary.read(write(tmp_path / "b.csv", "!月,名詞,ツキ\n"))[1]["entries"] == 1


def test_window_without_the_reading_dictionary_is_refused(tmp_path):
    song = write(tmp_path / "song.txt", "つきの夜\n")
    with pytest.raises(PipelineError, match="--extended"):
        kanji.review(song, tmp_path / "out", max_span=20)


def test_review_page_is_one_file_without_the_shared_script_left_out(tmp_path):
    song = write(tmp_path / "song.txt", "きもちをうたう\n")
    kanji.review(song, tmp_path / "out")
    page = (tmp_path / "out/index.html").read_text("utf-8")
    assert "PAGE_TOOLS" not in page and "function editing(" in page and "\nexport " not in page
    assert "media-src blob:" in page and "connect-src" not in page
