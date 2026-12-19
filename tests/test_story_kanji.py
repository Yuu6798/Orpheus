import codecs
import io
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
    expected = load(path)
    expected["lyrics"][0]["text"] = "雨が降る"
    assert load(new) == expected and load(path) == body


def test_explicit_quote_sync_changes_only_the_exact_fragment(tmp_path):
    path = tmp_path / "story.json"
    body = {
        "lyrics": [{"id": "v", "text": "きみと　🌠　あめが降る　そらを見た", "start_s": 1, "end_s": 3}],
        "panels": [{"id": "scene", "intent": "あめが降る。『あめが降る』から「そらを」で寄る"}],
        "title": "そらを見た",
    }
    write_new(path, body)
    dest = tmp_path / "list"
    kanji.review(path, dest)
    report = load(dest / "report.json")
    choices = _selection(tmp_path, report, [{"id": r["id"], "text": r["options"][0]} for r in report["candidates"]])
    target = tmp_path / "synced.json"
    assert (
        main(
            [
                "story",
                "apply-kanji",
                str(path),
                str(dest / "report.json"),
                str(choices),
                str(target),
                "--sync-quotes",
            ]
        )
        == 0
    )
    assert load(path) == body
    body["lyrics"][0]["text"] = "君と　🌠　雨が降る　空を見た"
    body["panels"][0]["intent"] = "あめが降る。『雨が降る』から「空を」で寄る"
    assert load(target) == body


@pytest.mark.parametrize(
    "quote,other,second",
    [
        ("あめが", "あめが降る", ""),
        ("あめが", "雨が降る", ""),
        ("あめが", "遠い町", "「あめが」"),
        ("あめが", "遠い町", "「降る」"),
        ("あめが", "遠い町", "「雨が」"),
        ("めが", "遠い町", ""),
        ("あめ", "遠い町", ""),
        ("あ めが", "遠い町", ""),
    ],
)
def test_unsafe_quote_sync_fails_before_creating_output(tmp_path, quote, other, second):
    path = tmp_path / "source.json"
    body = {
        "lyrics": [{"id": "v", "text": "あめが降る"}, {"id": "w", "text": other}],
        "panels": [{"id": "a", "intent": f"「{quote}」"}, {"id": "b", "intent": second}],
    }
    write_new(path, body)
    dest = tmp_path / "list"
    kanji.review(path, dest)
    report = load(dest / "report.json")
    choices = _selection(tmp_path, report, [{"id": report["candidates"][0]["id"], "text": "雨"}])
    target = tmp_path / "out.json"
    with pytest.raises(PipelineError, match="引用"):
        kanji.apply(path, dest / "report.json", choices, target, sync_quotes=True)
    assert not target.exists() and load(path) == body
    result = kanji.apply(path, dest / "report.json", choices, target)
    assert result["quotes_applied"] == 0 and result["quote_conflicts"]
    assert load(target)["panels"] == body["panels"]


@pytest.mark.parametrize("fault", ["report", "source", "option", "duplicate", "stale", "mora", "font"])
def test_refuse_stale_unseen_or_undrawable_edits(tmp_path, fault):
    path = tmp_path / "raw.json"
    row = {"id": "a", "text": "きみ"}
    if fault == "mora":
        row["moras"] = [{"text": "き", "frame": 1}]
    write_new(path, {"lines": [row]})
    font = tmp_path / "small.ttf"
    small = ImageFont.load_default()
    assert isinstance(small, ImageFont.FreeTypeFont) and isinstance(small.path, io.BytesIO)
    font.write_bytes(small.path.getvalue())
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
    assert not any("性" in r["options"] for r in answers("君のせいじゃない", extended=True))
    assert all("飛来" not in r["options"] and "市内" not in r["options"] for r in rows)


def test_single_character_context_does_not_split_longer_reading():
    assert [(r["source"], r["options"][0]) for r in answers("あのひとを")] == [("ひと", "人")]
    assert not any(r["source"] == "ひと" for r in answers("ひととき"))
    assert answers("あのひの空")[0]["options"][0] == "日"


def test_first_person_and_modifier_boundaries():
    assert [r["options"][0] for r in answers("ぼくたちの　ほんとうの声")] == ["僕たち", "本当"]
    assert [r["options"][0] for r in answers("わたしたちの　おれない花")] == ["私たち"]
    assert answers("すこしずつ")[0]["options"][0] == "少し"


def test_extended_preserves_pronouns_and_grammatical_endings():
    pytest.importorskip("janome")
    pytest.importorskip("wordfreq")
    lyrics = [
        "そばにいて",
        "そこへ向かう",
        "どうか",
        "ここにいたい",
        "君といたい",
        "したいこと",
        "くれないか",
        "たまにはね",
        "照れはしない",
        "そばを食べる",
        "足がいたい",
        "あのひと",
        "星をとる",
        "このひとつだけ",
    ]
    rows = spelling.suggest([{"id": str(i), "text": line} for i, line in enumerate(lyrics)], {}, extended=True)
    for i, line in enumerate(lyrics):
        offered = {option for row in rows if row["line"] == str(i) for option in row["options"]}
        if i < 9:
            assert not offered & {"蕎麦", "底", "死体", "痛い", "同化", "暮れ", "羽", "市内"}, line
        else:
            assert ["蕎麦", "痛い", "人", "取る", "一つ"][i - 9] in offered, (line, offered)
