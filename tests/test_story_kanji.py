import codecs
import copy
import json

import pytest
from PIL import ImageFont

from mv_pipeline.cli import main
from mv_pipeline.io import PipelineError
from mv_pipeline.story import kanji, spelling
from mv_pipeline.story.common import load, write_new


def answers(line, rules=None, **kwargs):
    return spelling.suggest([{"id": "a", "text": line}], rules or {}, **kwargs)


@pytest.mark.parametrize(
    ("lyric", "old", "new"),
    [
        ("川のはしを渡る", "はし", "橋"),
        ("机のはしへ", "はし", "端"),
        ("はしでご飯を食べる", "はし", "箸"),
        ("橋で食べる", "橋", "箸"),
        ("川の箸を渡る", "箸", "橋"),
        ("君に合いたい", "合いたい", "会いたい"),
        ("飴が降る", "飴", "雨"),
        ("鳥が泣く", "泣く", "鳴く"),
        ("猫がなく", "なく", "鳴く"),
        ("気もちを伝える", "気もち", "気持ち"),
        ("ふねで行く", "ふね", "船"),
        ("星を描く。手紙をかいた", "かいた", "書いた"),
        ("歌をうたう", "うたう", "歌う"),
    ],
)
def test_suggestions_are_explicit_choices(lyric, old, new):
    row = next(r for r in answers(lyric) if r["source"] == old)
    assert lyric[row["start"] : row["end"]] == old and row["options"][0] == new
    assert old not in row["options"] and row["reading"] and row["reason"]


@pytest.mark.parametrize(
    "lyric",
    [
        "はしる",
        "はしご",
        "はしら",
        "走れはしない",
        "ひと晩",
        "ひと打ち",
        "きみどり",
        "きっと",
        "川の橋を渡る",
        "紙の端",
        "[こころ]",
        "こいのぼり",
    ],
)
def test_no_partial_or_unneeded_substitutions(lyric):
    assert all(r["source"] == lyric for r in answers(lyric))


def test_multiple_senses_artist_preference_and_protected_names():
    rows = answers("はし")
    assert set(rows[0]["options"]) == {"箸", "橋", "端"}
    assert not answers("あすか　黒いそら", {"protect": ["あすか", "そら"]})
    result = answers(
        "あると　歌をうたう",
        {"entries": {"あると": ["或人", "有都"]}, "preferred": {"あると": "有都", "うた": "唄"}},
    )
    assert [r["options"][0] for r in result][:2] == ["有都", "唄"]
    mixed = spelling.suggest([{"id": "a", "text": "子ども"}, {"id": "b", "text": "子供"}], {})
    assert [r["kind"] for r in mixed] == ["variant", "variant"]
    assert not answers("ことば", {"protect": ["ことば"]})


def _selection(tmp, report, rows):
    path = tmp / "pick.json"
    write_new(path, {"report": report["digest"], "selected": rows})
    return path


def test_text_round_trip_preserves_whitespace_bom_and_supplementary_characters(tmp_path):
    path = tmp_path / "raw.txt"
    raw = codecs.BOM_UTF8 + "🌠　はしでご飯を食べる\r\n\r\nそら　うみ\n[Chorus]\r\n</script><img src=x>".encode()
    path.write_bytes(raw)
    out = tmp_path / "list"
    assert main(["story", "kanji", str(path), str(out)]) == 0
    report = load(out / "report.json")
    assert report["lines"][1]["row"] == 2
    assert "</script><img src=x>" not in (out / "index.html").read_text("utf-8")
    choices = _selection(tmp_path, report, [{"id": c["id"], "text": c["options"][0]} for c in report["candidates"]])
    edits = tmp_path / "changed.txt"
    assert main(["story", "apply-kanji", str(path), str(out / "report.json"), str(choices), str(edits)]) == 0
    assert edits.read_bytes() == raw.replace("はし".encode(), "箸".encode()).replace(
        "そら".encode(), "空".encode()
    ).replace("うみ".encode(), "海".encode())
    assert path.read_bytes() == raw
    with pytest.raises(FileExistsError):
        kanji.apply(path, out / "report.json", choices, path)
    assert path.read_bytes() == raw


def test_timed_json_selected_only_and_report_quotations(tmp_path):
    path = tmp_path / "brief.json"
    body = {
        "title": "untouched",
        "lyrics": [
            {"id": "x", "text": "あめが降る", "start_s": 0.25, "end_s": 2.0, "section": "verse"},
            {"id": "y", "text": "こころ", "start_s": 2.1, "end_s": 3.7, "section": "chorus"},
        ],
        "panels": [{"id": "intro", "intent": "「あめが」で寄る"}],
    }
    write_new(path, body)
    out = tmp_path / "out"
    result = kanji.review(path, out)
    assert not result["applied"] and load(path) == body
    r = load(out / "report.json")
    pick = _selection(tmp_path, r, [{"id": r["candidates"][0]["id"], "text": "雨"}])
    new = tmp_path / "other.json"
    done = kanji.apply(path, out / "report.json", pick, new)
    assert done["quotes_to_review"] == [{"panel": "intro", "quote": "あめが", "lines": []}]
    expected = copy.deepcopy(body)
    expected["lyrics"][0]["text"] = "雨が降る"
    assert load(new) == expected and load(path) == body


@pytest.mark.parametrize("fault", ["report", "source", "option", "duplicate", "stale", "mora", "font"])
def test_refuse_stale_unseen_or_undrawable_edits(tmp_path, fault):
    path = tmp_path / "raw.json"
    row = {"id": "a", "text": "きみ"}
    if fault == "mora":
        row["moras"] = [{"text": "き", "frame": 1}]
    write_new(path, {"lines": [row]})
    font = tmp_path / "small.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    out = tmp_path / "check"
    kanji.review(path, out, fonts=[font] if fault == "font" else [])
    report = out / "report.json"
    r = load(report)
    if fault == "report":
        r["candidates"][0]["options"] = ["架空"]
        report.write_text(json.dumps(r), encoding="utf-8")
    if fault == "source":
        path.write_bytes(path.read_bytes() + b" ")
    if fault == "stale":
        r["digest"] = "old"
    choice = {"id": "c0001", "text": "未知" if fault == "option" else "君"}
    choices = _selection(tmp_path, r, [choice, choice] if fault == "duplicate" else [choice])
    target = tmp_path / "edit.json"
    with pytest.raises(PipelineError):
        kanji.apply(path, report, choices, target)
    assert not target.exists()


def test_reference_matches_the_reading_not_just_line_number(tmp_path):
    path = tmp_path / "raw.txt"
    path.write_text("なみだ\nあめ\nそら", encoding="utf-8")
    ref = tmp_path / "other.txt"
    ref.write_text("涙\n飴\n冬", encoding="utf-8")
    dest = tmp_path / "review"
    kanji.review(path, dest, reference=ref)
    rows = load(dest / "report.json")["candidates"]
    assert [c["options"][0] for c in rows] == ["涙", "飴", "空"]
    assert [c["basis"] for c in rows] == ["reference", "reference", "word"]


def test_local_dictionary_and_inflection():
    pytest.importorskip("janome")
    pytest.importorskip("wordfreq")
    rows = answers("扉をひらいて　はしる　走れはしない", extended=True)
    assert any(r["options"][0] == "走る" for r in rows)
    assert all("飛来" not in r["options"] and "市内" not in r["options"] for r in rows)
