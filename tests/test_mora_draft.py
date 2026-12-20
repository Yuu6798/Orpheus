import json
import wave

import pytest

from mv_pipeline import cli
from mv_pipeline.io import atomic_json, read_json
from mv_pipeline.mora_draft import draft


def line(*words):
    return {"text": "".join(w["text"] for w in words), "words": list(words)}


def test_draft_keeps_rests_and_uses_word_times_in_project_clock():
    row = line({"text": "きょう", "t": .25, "end": .75},
               {"text": "　パッと", "t": 1, "end": 1.75},
               {"text": "チーズ！", "t": 2, "end": 2.75})
    review, timing = draft([row])
    assert review["issues"] == [] and "suggestion" not in row
    assert timing == [{"text": row["text"], "mora": [
        ["kyo", .25, .5], ["u", .5, .75], ["pa", 1, 1.25], ["Q", 1.25, 1.5],
        ["to", 1.5, 1.75], ["chi", 2, 2.25], ["i", 2.25, 2.5], ["zu", 2.5, 2.75]]}]
    assert draft(review["lines"]) == (review, timing)


def test_old_starts_only_report_interpolation_and_long_hold():
    row = line({"text": "う", "t": .1}, {"text": "た", "t": 5})
    row.update(end=5, interpolated_words=[0])
    review, timing = draft([row])
    assert timing is None and review["inferred_ends"] == 2
    assert [i["code"] for i in review["issues"]] == ["zero_duration", "interpolated", "long_hold"]
    assert review["issues"][0]["word"] == 2
    row["words"][0]["end"] = .7
    row["end"] = 6
    review, timing = draft([row])
    assert review["review_status"] == "unreviewed"
    assert timing[0]["mora"] == [["u", .1, .7], ["ta", 5, 6]]


def test_unresolved_rows_cannot_silently_disappear_and_can_be_replaced():
    row = {"text": "空", "timing_source": "unknown", "reason": "boundary"}
    review, timing = draft([row, line({"text": "風", "t": 1, "end": 1.5})])
    assert timing is None
    assert [i["code"] for i in review["issues"]] == ["missing_words", "missing_reading"]
    edited = review["lines"]
    assert edited[0]["reason"] == "boundary"
    edited[0]["mora"] = [["so", 0, .5], ["ra", .5, 1]]
    edited[1]["words"][0]["reading"] = ["ka", "ze"]
    assert draft(edited)[1][1]["mora"] == [["ka", 1, 1.25], ["ze", 1.25, 1.5]]
    edited[1]["words"][0]["t"] = .9
    review, timing = draft(edited)
    assert timing is None and review["issues"][0]["code"] == "line_overlap"


@pytest.mark.parametrize("start,end,code", [
    (.5, .3, "reversed"), (None, 1, "missing_time"), (.5, None, "missing_time"),
    (0, True, "missing_time"), (0, float("inf"), "missing_time"), (-1, 0, "missing_time"),
    (.3, .7, "overlap"),
])
def test_invalid_intervals_are_located(start, end, code):
    review, timing = draft([line({"text": "わ", "t": 0, "end": .4},
                                 {"text": "ら", "t": start, "end": end})])
    assert timing is None
    assert review["issues"] == [{"code": code, "line": 1, "word": 2, "blocking": True}]


def test_mismatched_text_and_missing_sounds():
    row = line({"text": "雨", "t": 0, "end": 1, "reading": "あめ"})
    row["text"] = "風"
    assert draft([row])[0]["issues"][0]["code"] == "text_mismatch"
    with pytest.raises(ValueError, match="word 1"):
        draft([line({"text": "雨", "t": 0, "end": 1, "reading": ["invalid"]})])
    assert draft([line({"text": "。", "t": 0, "end": 1})])[1] is None


def test_listen_correct_rerun_and_feed_lipsync(tmp_path, capsys):
    def run(source, output):
        code = cli.main(["--response-json", "mora-draft", str(source), "--out", str(output),
                         "--audio", str(tmp_path / "clip.wav")])
        reply = json.loads(capsys.readouterr().out)
        assert code == reply["exit_code"] == 0
        return reply["result"]

    with wave.open(str(tmp_path / "clip.wav"), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 32000)
    source = tmp_path / "words.json"
    row = line({"text": "花", "t": 1, "end": 1.5}, {"text": "よ", "t": 2, "end": 2})
    atomic_json(source, {"offset_s": 12, "lines": [row]})
    result = run(source, tmp_path / "draft")
    assert result["timing"] is None and result["blocking"] == 2
    assert not (tmp_path / "draft/timing.json").exists()
    review = read_json(result["review"])
    clip = review["clips"][0]
    assert (clip["start"], clip["end"]) == (.5, 2.5)
    with wave.open(str(tmp_path / "draft" / clip["file"]), "rb") as wav:
        assert wav.getnframes() == 16000
    words = review["lines"][0]["words"]
    words[0]["reading"] = "はな"
    words[1]["t"] = 1.75
    atomic_json(result["review"], review)
    ready = run(result["review"], tmp_path / "fixed")
    assert ready["status"] == "draft" and ready["issues"] == 0
    assert read_json(ready["timing"])[0]["mora"][-1] == ["yo", 1.75, 2]
    assert cli.main(["lipsync", ready["timing"], "--out", str(tmp_path / "voice"),
                     "--fps", "24", "--frames", "48"]) == 0
    assert read_json(tmp_path / "voice/weights.json")["frames"][45]["O"] > .5
    assert read_json(source) == {"offset_s": 12, "lines": [row]}


def test_bad_wave_leaves_no_partial_draft(tmp_path):
    p = tmp_path / "words.json"
    atomic_json(p, [{"text": "花"}])
    wav = tmp_path / "bad.wav"
    wav.write_bytes(b"")
    out = tmp_path / "out"
    assert cli.main(["mora-draft", str(p), "--out", str(out), "--audio", str(wav)]) == 1
    assert not out.exists()


def test_listening_gap_groups_untimed_lines_without_guessing_times():
    from mv_pipeline.cli_commands.mora_draft import _windows

    rows = [line({"text": "あ", "t": .3, "end": 1}), {"text": "い"}, {"text": "う"},
            line({"text": "え", "t": 4, "end": 5}), {"text": "お"}]
    report, timing = draft(rows)
    assert timing is None and list(_windows(report)) == [(2, 3, 1, 4)]
    assert report["lines"][1:3] == rows[1:3]


def test_spaces_in_lines_and_space_tokens_do_not_block_timing():
    row = {
        "text": "そら うみ",
        "words": [
            {"text": "そら", "t": 0.0, "end": 0.8, "reading": "そら"},
            {"text": " ", "t": 0.8, "end": 0.8},
            {"text": "うみ", "t": 1.0, "end": 1.8, "reading": "うみ"},
        ],
    }
    review, timing = draft([row])
    assert review["issues"] == []
    assert timing == [{"text": "そら うみ", "mora": [
        ["so", 0.0, 0.4], ["ra", 0.4, 0.8], ["u", 1.0, 1.4], ["mi", 1.4, 1.8]]}]

    omitted = {
        "text": "よぞらにひびく このめろでぃ",
        "words": [
            {"text": "よぞらにひびく", "t": 0.0, "end": 1.2, "reading": "よぞらにひびく"},
            {"text": "このめろでぃ", "t": 1.4, "end": 2.6, "reading": "このめろでぃ"},
        ],
    }
    review, timing = draft([omitted])
    assert review["issues"] == [] and timing is not None
    assert [note[0] for note in timing[0]["mora"][:3]] == ["yo", "zo", "ra"]


def test_needs_edits_cli_says_timing_was_not_written(tmp_path, capsys):
    source = tmp_path / "words.json"
    atomic_json(source, [{"text": "花", "words": [{"text": "風", "t": 0, "end": 1, "reading": "かぜ"}]}])
    out = tmp_path / "draft"
    assert cli.main(["--response-json", "mora-draft", str(source), "--out", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["status"] == "needs_edits"
    assert result["timing"] is None and result["timing_written"] is False
    assert "text_mismatch" in result["blocking_codes"]
    assert "timing.json" in result["note"]
    assert not (out / "timing.json").exists()
    assert (out / "review.json").is_file()
