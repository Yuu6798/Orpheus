"""歌詞の時刻の形式の変換（mv lyrics）。入力はすべて合成。"""
import itertools
import json
import math
import re

import pytest

from mv_pipeline import cli, lyric_text_formats, lyric_timing, subtitles, validate
from mv_pipeline.io import PipelineError, read_json

SHA = "a" * 64


def save(path, value):
    path.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def words(*rows):
    return [{"text": text, "start_s": start, "end_s": end} for text, start, end in rows]


@pytest.fixture
def doc():
    return {"schema_version": lyric_timing.SCHEMA, "audio_sha256": SHA, "tags": {"ti": "合成の歌"}, "lines": [
        {"id": "a", "text": "窓の向こう", "start_s": 1.0, "end_s": 3.0, "section": "verse", "track": "main", "timing_source": "model",
         "words": words(("窓の", 1.0, 1.5), ("向こう", 2.0, 3.0))},
        {"id": "b", "text": "sing along", "start_s": 3.5, "end_s": 5.25, "section": "chorus", "track": "main", "timing_source": "interpolated",
         "words": [{**words(("sing ", 3.5, 4.0))[0], "timing_source": "interpolated"}, *words(("along", 4.0, 5.25))]},
    ]}


@pytest.fixture
def analysis():
    row = {"alignment_text": "x", "start_s": None, "end_s": None, "timing_source": "unknown", "review_status": "unreviewed", "confidence": None}
    base = {"schema_version": "0.1", "analysis_id": "demo", "audio": {
        "path": "work/audio/clip.wav", "sha256": SHA, "source_sha256": SHA, "sample_rate": 8000, "sample_count": 80000,
        "duration_s": 10.0, "source_start_s": 0}, "bpm": None, "beats_s": [], "sections": [], "issues": [],
        "provenance": [], "lyrics": [{**row, "id": "a", "text": "窓の向こう"}, {**row, "id": "b", "text": "sing along"}]}
    validate.schema("analysis", base)
    return base


@pytest.fixture
def props():
    return {"schema_version": "remotion-props/0.1", "fps": 24, "width": 640, "height": 360, "duration_frames": 240,
            "lines": [{"id": "x", "text": "old"}], "untimed": [], "sources": {"audio_sha256": SHA}}


def again(tmp_path, doc, kind, **options):
    text, report = lyric_timing.render(doc, kind, options, tmp_path)
    suffix = {"lrc": "lrc", "elrc": "lrc", "ass": "ass"}.get(kind, "json")
    return lyric_timing.load(save(tmp_path / f"made.{suffix}", text), kind)[0], report


def test_every_format_can_be_read_back(tmp_path, doc, analysis, props):
    bases = {"analysis": analysis, "remotion-props": props}
    for line in doc["lines"]:
        line["glyphs"] = lyric_timing.estimate_glyphs(line)
    for kind in lyric_timing.WRITERS:
        back, report = again(tmp_path, doc, kind, base=bases.get(kind))
        assert [line["text"] for line in back["lines"]] == ["窓の向こう", "sing along"], kind
        assert not report["dropped_lines"] and report["max_time_shift_ms"] <= 1000 / 24 + .001, kind
        assert [line["start_s"] for line in back["lines"]] == [1.0, 3.5]


def test_loss_is_reported_by_field(tmp_path, doc):
    assert again(tmp_path, doc, "timing")[1] == {"dropped_lines": [], "lost_fields": {}, "max_time_shift_ms": 0.0}
    _, report = again(tmp_path, doc, "words")
    assert report["lost_fields"] == {"audio_sha256": 1, "tags": 1}
    lost = again(tmp_path, doc, "ass")[1]["lost_fields"]
    assert lost == {"audio_sha256": 1, "id": 2, "section": 2, "timing_source": 2, "words.timing_source": 1}
    lost = again(tmp_path, doc, "lrc")[1]["lost_fields"]
    assert lost["words.text"] == 4 and lost["track"] == 2


@pytest.mark.parametrize("kind", ["elrc", "ass", "dance", "words"])
def test_word_times_survive(tmp_path, doc, kind):
    back, _ = again(tmp_path, doc, kind)
    for before, after in zip(doc["lines"], back["lines"]):
        assert [w["text"] for w in after["words"]] == [w["text"] for w in before["words"]]
        assert [w["start_s"] for w in after["words"]] == [w["start_s"] for w in before["words"]]
        assert [w["end_s"] for w in after["words"]] == [w["end_s"] for w in before["words"]]


def test_analysis_never_receives_an_unsupported_claim(tmp_path, doc, analysis):
    source = lyric_timing.load(save(tmp_path / "a.lrc", "[00:01.00]窓の向こう\n[00:03.00]\n[00:03.50]sing along\n[00:05.00]\n"))[0]
    back, report = again(tmp_path, source, "analysis", base=analysis)
    assert report["unstated_as"] == {"timing_source": "interpolated", "lines": 2}
    assert {line["timing_source"] for line in back["lines"]} == {"interpolated"}
    assert {line["review_status"] for line in back["lines"]} == {"unreviewed"}
    doc["lines"][1]["timing_source"] = "unknown"
    back, _ = again(tmp_path, doc, "analysis", base=analysis)
    assert back["lines"][1]["start_s"] is None and back["lines"][0]["timing_source"] == "model"
    doc["lines"][0]["text"] = "別の歌詞"
    with pytest.raises(PipelineError, match="本文が違います"):
        again(tmp_path, doc, "analysis", base=analysis)


def test_manual_times_go_to_the_edit_sheet_not_the_aligner_format(tmp_path, doc):
    doc["lines"][0]["timing_source"] = "manual"
    with pytest.raises(PipelineError, match="apply-edits"):
        again(tmp_path, doc, "alignment")
    assert again(tmp_path, doc, "timings")[0]["lines"][0]["timing_source"] == "manual"


def test_aligner_offset_is_applied_once(tmp_path):
    source = save(tmp_path / "align.json", {"audio_sha256": SHA, "offset_s": -.5, "tool": {"name": "x", "version": "1"}, "lyrics": [
        {"id": "a", "text": "空", "start_s": 1.5, "end_s": 2.0, "timing_source": "model"},
        {"id": "b", "text": "海", "start_s": None, "end_s": None, "timing_source": "unknown"}]})
    doc, kind, notes = lyric_timing.load(source)
    assert kind == "alignment" and notes and doc["lines"][0]["start_s"] == 1.0 and doc["lines"][1]["start_s"] is None
    _, report = again(tmp_path, doc, "fx-draft")
    assert report["dropped_lines"] == ["b"]


def test_remotion_frames_use_the_shared_rounding(tmp_path, doc, props):
    doc["lines"][0]["start_s"] = doc["lines"][0]["words"][0]["start_s"] = 1.01
    text, report = lyric_timing.render(doc, "remotion-props", {"base": props}, tmp_path)
    first = json.loads(text)["lines"][0]
    assert (first["start_frame"], first["end_frame"]) == validate.frame_span(1.01, 3.0, 24, 240)
    assert report["max_time_shift_ms"] == pytest.approx(10, abs=.001)


def test_cues_keep_the_part_so_that_one_singer_can_be_chosen(tmp_path):
    note = lambda text, start: [[text, start, start + .5]]  # noqa: E731
    rows = [{"text": "空", "track": "main", "section": "A", "mora": note("so", 1.0), "mode": "rain"},
            {"text": "海", "track": "harmony", "mora": note("u", 1.2)}]
    doc, _, _ = lyric_timing.load(save(tmp_path / "cues.json", rows))
    text, report = lyric_timing.render(doc, "cues", {}, tmp_path)
    assert [(row.get("track"), row.get("section")) for row in json.loads(text)] == [("main", "A"), ("harmony", None)]
    assert "track" not in report["lost_fields"] and "section" not in report["lost_fields"]
    both = save(tmp_path / "both.json", text)
    command = ["lipsync", str(both), "--out", str(tmp_path / "mouth"), "--fps", "24", "--frames", "48"]
    assert cli.main(command) != 0                                  # 重なる 2 人の口は 1 つにできない
    assert cli.main([*command, "--track", "main"]) == 0


def test_remotion_shows_one_line_at_a_time(tmp_path, doc, props):
    """Remotion は同時に 1 行しか出さないので、重なる歌詞を「変換できた」と言わない。"""
    first, second = doc["lines"][:2]
    first.update(start_s=1.0, end_s=2.01, words=None)
    second.update(start_s=2.02, end_s=3.0, words=None)
    text, _ = lyric_timing.render(doc, "remotion-props", {"base": props}, tmp_path)
    rows = json.loads(text)["lines"]                                 # 同じコマに掛かる隣の行は、次の行の始まりで切る
    assert [(row["start_frame"], row["end_frame"]) for row in rows[:2]] == [(24, 48), (48, 72)]
    second["start_s"] = 1.5
    with pytest.raises(PipelineError, match="--track"):
        lyric_timing.render(doc, "remotion-props", {"base": props}, tmp_path)


def test_exported_cues_with_names_can_be_drawn(tmp_path):
    """歌い手と区間の名前を残した cues を、そのまま lyric-motion・cue-editor・cue-movie の読み方で読める。"""
    from mv_pipeline.cli_commands.lyric_motion import _phrase

    doc = {"schema_version": "lyric-timing/0.1", "lines": [
        {"id": "a", "text": "ab", "start_s": 0.0, "end_s": 1.0, "track": "main", "section": "A", "glyphs": [0.0, 0.5]}]}
    rows = lyric_timing._write_cues(doc, {})
    assert rows[0]["track"] == "main" and rows[0]["section"] == "A"
    motion, *_ = _phrase(rows[0], 320, 180)
    assert motion.text == "ab"
    with pytest.raises(ValueError, match="invalid motion options"):
        _phrase({**rows[0], "trck": "main"}, 320, 180)              # 書き間違いは、今までどおり断る


def test_cues_need_glyphs_or_an_explicit_estimate(tmp_path, doc):
    with pytest.raises(PipelineError, match="estimate-glyphs"):
        again(tmp_path, doc, "cues")
    back, report = again(tmp_path, doc, "cues", estimate_glyphs=True)
    assert report["estimated_glyphs"] == 5 + 9
    assert back["lines"][0]["glyphs"] == pytest.approx([1.0, 1.25, 2.0, 2 + 1 / 3, 2 + 2 / 3])
    rows = [{"text": "空", "mora": [["so", 1.0, 1.5], ["ra", 1.5, 2.0]], "mode": "rain", "x": 30}]
    source, kind, _ = lyric_timing.load(save(tmp_path / "cues.json", rows))
    assert kind == "cues" and (source["lines"][0]["start_s"], source["lines"][0]["end_s"]) == (1.0, 2.0)
    text, report = lyric_timing.render(source, "cues", {}, tmp_path)
    assert json.loads(text)[0]["mode"] == "rain" and not report["lost_fields"]


def test_dance_times_written_in_beats_become_seconds(tmp_path):
    spec = {"schema_version": "dance-shot/0.3", "output": {"width": 320, "height": 180, "fps": 24}, "duration_s": 4.0,
            "stage": {"path": "stage.png"}, "performer": {"clips": [{"path": "a.mp4", "start": 0, "end": 4}]},
            "beats": {"bpm": 120, "count": 9},
            "lyrics": {"layers": {"band": {}}, "lines": [{"layer": "band", "text": "ab", "start": {"beat": 1}, "end": 3.0,
                                                           "words": [{"text": "a", "t": {"beat": 2}}, {"text": "b"}]}]}}
    path = save(tmp_path / "spec.json", spec)
    doc, kind, notes = lyric_timing.load(path)
    assert kind == "dance" and notes and (doc["lines"][0]["start_s"], doc["lines"][0]["words"][0]["start_s"]) == (0.5, 1.0)
    text, report = lyric_timing.render(doc, "dance", {"base": spec}, tmp_path)
    assert json.loads(text)["stage"] == spec["stage"] and not report["lost_fields"]


# ---- LRC ------------------------------------------------------------------------------------

def test_enhanced_lrc_words_gaps_and_offset():
    text = "[ar:A]\n[offset:+500]\n[00:01.50] <00:01.50>窓<00:01.80>の<00:02.00> <00:02.50>空<00:03.00>\n[00:04.00][00:06.00]again\n[00:05.00]\n"
    lines, tags, notes = lyric_text_formats.read_lrc(text)
    assert tags == {"ar": "A"} and any("offset" in note for note in notes)
    assert [(line["text"], line["start_s"], line["end_s"]) for line in lines] == [
        ("窓の 空", 1.0, 2.5), ("again", 3.5, 4.5), ("again", 5.5, None)]
    assert lines[0]["words"] == [{"text": "窓", "start_s": 1.0}, {"text": "の ", "start_s": 1.3, "end_s": 1.5},
                                 {"text": "空", "start_s": 2.0, "end_s": 2.5}]


@pytest.mark.parametrize("text", ["[offset:abc]\n[00:01.00]空", "[offset:2000]\n[00:01.00]空", "[00:01.00]<00:03.00>a<00:02.00>b"])
def test_bad_lrc_is_an_error(text):
    with pytest.raises(PipelineError):
        lyric_text_formats.read_lrc(text)


def test_lrc_cannot_hold_overlapping_parts(tmp_path, doc):
    other = {**doc["lines"][0], "id": "h", "track": "harmony"}
    doc["lines"].append(other)
    with pytest.raises(PipelineError, match="--track"):
        again(tmp_path, doc, "lrc")
    assert len(again(tmp_path, lyric_timing.select(doc, "harmony"), "lrc")[0]["lines"]) == 1
    back, report = again(tmp_path, doc, "ass")
    assert sorted(line["track"] for line in back["lines"]) == ["harmony", "main", "main"] and "track" not in report["lost_fields"]


# ---- ASS ------------------------------------------------------------------------------------

def test_karaoke_lengths_do_not_drift():
    step = 1 / 3
    line = {"id": "a", "text": "あ" * 30, "start_s": .004, "end_s": 10.004,
            "words": words(*[("あ", .004 + k * step, .004 + (k + 1) * step) for k in range(30)])}
    text = lyric_text_formats.write_ass([line], {})
    lines, _, _ = lyric_text_formats.read_ass(text)
    assert all(math.isclose(a["start_s"], b["start_s"], abs_tol=.00501) for a, b in zip(line["words"], lines[0]["words"], strict=True))


def test_foreign_ass_tags_and_formats():
    text = """[Script Info]
Title: T
[Events]
Format: Start, End, Style, Text
Comment: 0:00:00.00,0:00:01.00,A,skip
Dialogue: 0:00:01.00,0:00:03.00,A,{\\pos(1,2)\\k50}{\\c&HFF&}空{\\k0}{\\K100}へ, 行く\\Nよ
Dialogue: 0:00:01.00,0:00:02.00,B,ハモリ
"""
    lines, tags, notes = lyric_text_formats.read_ass(text)
    assert tags == {"ti": "T"} and notes and [line["track"] for line in lines] == ["A", "B"]
    assert lines[0]["text"] == "空へ, 行く\nよ"
    assert [(w["text"], w["start_s"], w["end_s"]) for w in lines[0]["words"]] == [("空", 1.0, 1.5), ("へ, 行く\nよ", 1.5, 2.5)]


def test_text_that_ass_would_execute_is_refused():
    with pytest.raises(PipelineError, match="区別できない"):
        lyric_text_formats.write_ass([{"id": "a", "text": "{\\b1}x", "start_s": 0, "end_s": 1}], {})


# ---- 形式をまたぐ往復 ---------------------------------------------------------------------------

def _part(track, shift):
    """隙間なく続く行・間のある行・行の途中の休み・行より早く終わる語を持つ 1 つのパート。"""
    def line(name, *sung, end=None):
        return {"id": f"{track}-{name}", "text": "".join(row[0] for row in sung), "start_s": sung[0][1], "end_s": end or sung[-1][2],
                "track": track, "timing_source": "unstated", "words": words(*sung)}
    s = shift
    return [line("a", ("窓の", 1 + s, 1.4 + s), ("向こう", 1.4 + s, 2 + s)), line("b", ("sing ", 2 + s, 2.35 + s), ("along", 2.5 + s, 3 + s)),
            line("c", ("空へ", 3 + s, 3.6 + s), end=4.5 + s), line("d", ("また", 4.5 + s, 5 + s)), line("e", ("歌う", 6 + s, 6.5 + s))]


def _spans(doc):
    return [(line["track"], line["text"], round(line["start_s"], 6), round(line["end_s"], 6)) for line in doc["lines"]]


def _sung(doc):
    return [(w["text"], round(w["start_s"], 6), round(w["end_s"], 6)) for line in doc["lines"] for w in line.get("words", [])]


def _through(tmp_path, doc, kind):
    """1 つの形式に書いて読み直す。LRC はパートごとに書き、merge で戻す。"""
    if kind == "ass":
        return again(tmp_path, doc, kind)[0]
    names = list(dict.fromkeys(line["track"] for line in doc["lines"]))
    return lyric_timing.merge([(name, again(tmp_path, lyric_timing.select(doc, name), kind)[0]) for name in names])


def _srt(path, out):
    subtitles.export(path, out, formats=("srt",), lead=0, tail=0, duration=20.0)
    found = re.findall(r"\n(\S+) --> (\S+)\n(.+)\n", next(out.glob("*.srt")).read_text(encoding="utf-8"))
    seconds = [[sum(float(v) * k for v, k in zip(re.split("[:]", t.replace(",", ".")), (3600, 60, 1), strict=True)) for t in row[:2]] for row in found]
    return [(text, *map(lambda t: round(t, 6), times)) for (*_, text), times in zip(found, seconds, strict=True)]


@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("route", list(itertools.product(["lrc", "elrc", "ass"], repeat=2)))
def test_times_text_and_parts_survive_every_route(tmp_path, route, parts):
    rows = [*_part("main", 0), *(_part("harmony", .25) if parts == 2 else [])]
    doc = {"schema_version": lyric_timing.SCHEMA, "audio_sha256": None, "tags": {},
           "lines": sorted(rows, key=lambda line: line["start_s"])}
    now = doc
    for kind in route:
        now = _through(tmp_path, now, kind)
        assert _spans(now) == _spans(doc)
    if "lrc" not in route:
        assert _sung(now) == _sung(doc)
    save(tmp_path / "before.json", doc)
    save(tmp_path / "after.json", now)
    srt = _srt(tmp_path / "after.json", tmp_path / "after")
    assert srt == _srt(tmp_path / "before.json", tmp_path / "before") == [span[1:] for span in _spans(doc)]
    if parts == 1:       # LRC のファイルからそのまま SRT にしても同じ
        for kind in ("lrc", "elrc"):
            save(tmp_path / f"{kind}.lrc", lyric_timing.render(now, kind, {}, tmp_path)[0])
            assert _srt(tmp_path / f"{kind}.lrc", tmp_path / kind) == srt


def test_lrc_from_the_subtitle_export_and_plain_lrc_become_ass(tmp_path):
    """mv export subtitles と普通の LRC は、続く行の間に終わりの印を書かない。次の行の頭で補い、補ったことを残す。"""
    doc = {"schema_version": lyric_timing.SCHEMA, "audio_sha256": None, "tags": {}, "lines": _part("main", 0)}
    subtitles.export(save(tmp_path / "a.json", doc), tmp_path / "out", formats=("lrc",))
    read, _, notes = lyric_timing.load(tmp_path / "out/a.lrc")
    assert [(line["start_s"], line["end_s"]) for line in read["lines"]] == [(1, 2), (2, 3), (3, 4.5), (4.5, 5), (6, 6.5)]
    assert any("3 行" in note for note in notes)
    back, _ = again(tmp_path, read, "ass")
    assert [(line["start_s"], line["end_s"]) for line in back["lines"]] == [(1, 2), (2, 3), (3, 4.5), (4.5, 5), (6, 6.5)]
    # 明示の印と語の終わりは補わない。最後の行の終わりは分からないまま
    text = "[00:01.00]a\n[00:01.50]\n[00:02.00]<00:02.00>b<00:02.40>\n[00:03.00]c\n[00:04.00]d\n"
    read, _, notes = lyric_timing.load(save(tmp_path / "p.lrc", text))
    assert [line["end_s"] for line in read["lines"]] == [1.5, 2.4, 4.0, None] and any("1 行" in note for note in notes)
    with pytest.raises(PipelineError, match="終わりの時刻がありません"):
        again(tmp_path, read, "ass")


# ---- CLI ------------------------------------------------------------------------------------

def test_cli_convert_and_merge(tmp_path, capsys):
    main = save(tmp_path / "main.lrc", "[00:01.00]空\n[00:02.00]\n")
    harmony = save(tmp_path / "h.lrc", "[00:01.50]ああ\n[00:02.50]\n")
    assert cli.main(["lyrics", "merge", "--track", f"main={main}", "--track", f"harmony={harmony}", "--out", str(tmp_path / "duet.json")]) == 0
    assert [line["id"] for line in read_json(tmp_path / "duet.json")["lines"]] == ["main-lyric-001", "harmony-lyric-001"]
    capsys.readouterr()
    run = ["lyrics", "convert", str(tmp_path / "duet.json"), "--to", "ass", "--out", str(tmp_path / "duet.ass"), "--karaoke", "k", "--size", "720", "1280"]
    assert cli.main(run) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["timing_sources"] == {"unstated": 2} and result["lost_fields"] == {"id": 2}
    assert "PlayResY: 1280" in (tmp_path / "duet.ass").read_text(encoding="utf-8")
    assert cli.main(run) == 1 and "既にあります" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["duet.ass", "duet.json", "h.lrc", "main.lrc"]


@pytest.mark.parametrize("tracks, expected", [
    # 付け直した名前が、もともとある id と同じになる
    ({"main": ["lyric-001"], "harmony": ["lyric-001", "main-lyric-001"]}, ["main-lyric-001-2", "harmony-lyric-001", "main-lyric-001"]),
    # 付け直した名前どうしが同じになる（a + b-x と a-b + x）
    ({"a": ["b-x", "x"], "a-b": ["x", "b-x"]}, ["a-b-x", "a-x", "a-b-x-2", "a-b-b-x"]),
    ({"main": ["one"], "harmony": ["two"]}, ["one", "two"])])
def test_merged_ids_never_collide_and_can_be_read_again(tmp_path, tracks, expected):
    run, start = ["lyrics", "merge"], 0
    for name, ids in tracks.items():
        rows = []
        for key in ids:
            start += 1
            rows.append({"id": key, "text": key, "start_s": start, "end_s": start + .5, "timing_source": "model"})
        path = save(tmp_path / f"{name}.json", json.dumps({"schema_version": lyric_timing.SCHEMA, "audio_sha256": None, "tags": {}, "lines": rows}))
        run += ["--track", f"{name}={path}"]
    assert cli.main([*run, "--out", str(tmp_path / "all.json")]) == 0
    assert [line["id"] for line in read_json(tmp_path / "all.json")["lines"]] == expected
    assert cli.main(["lyrics", "convert", str(tmp_path / "all.json"), "--to", "cues", "--estimate-glyphs", "--out", str(tmp_path / "cues.json")]) == 0


def test_usual_enhanced_lrc_without_word_ends_becomes_karaoke(tmp_path):
    """語の終わりを持たない普通の拡張 LRC。次の語の頭か行の終わりまでを歌う長さとし、補った数を返す。"""
    source = tmp_path / "a.lrc"
    source.write_text("[00:01.00]<00:01.00>one <00:01.75>two\n[00:02.50]\n", encoding="utf-8")
    doc, _, _ = lyric_timing.load(source)
    text, report = lyric_timing.render(doc, "ass", {}, tmp_path)
    assert "{\\kf75}one {\\kf75}two" in text and report["inferred_word_ends"] == 2 and not report["lost_fields"]


def test_ass_still_reports_the_lines_it_cannot_write(tmp_path):
    rows = [{"text": "one", "start": 1, "end": 2}, {"text": "two", "start": None, "end": None}]
    source = tmp_path / "rows.json"
    source.write_text(json.dumps(rows), encoding="utf-8")
    doc, _, _ = lyric_timing.load(source, "lines")
    assert len(lyric_timing.render(doc, "ass", {}, tmp_path)[1]["dropped_lines"]) == 1
