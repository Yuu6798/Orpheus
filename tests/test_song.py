"""End-user route. All fixtures are local, with no real audio or personal data."""
import json
import wave
from pathlib import Path

import pytest
from PIL import Image

from mv_pipeline import cli, song_frames, song_input, workflow
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256
from orpheus_catalog import capability_catalog as catalog
from orpheus_catalog.schemas import validation_errors


def invoke(capsys, project, *args):
    code = cli.main(["--response-json", "song", str(project), "--quiet", *map(str, args)])
    response = json.loads(capsys.readouterr().out)
    assert code == response["exit_code"] and not validation_errors("mv-response", response)
    return response


def fixtures(folder):
    audio = folder / "my song.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(bytes(48000 * 3 + 2000))  # neither a whole second nor a whole frame
    image = folder / "空.png"
    Image.new("RGBA", (480, 270), (80, 65, 72, 172)).save(image)
    text = folder / "lines.txt"
    text.write_text("High Tide\nPaper moon\n", encoding="utf-8-sig")
    return audio, image, text


@pytest.mark.parametrize("option", ["audio", "lyrics", "image"])
@pytest.mark.parametrize("folder", [True, False])
def test_song_reports_the_selected_file_without_publishing(tmp_path, capsys, option, folder):
    pytest.importorskip("cv2")
    audio, image, lyrics = fixtures(tmp_path)
    paths = {"audio": audio, "lyrics": lyrics, "image": image}
    bad = paths[option]
    bad.unlink()
    if folder:
        bad.mkdir()
    project = tmp_path / "初回"
    reply = invoke(capsys, project, "--audio", audio, "--image", image, "--lyrics", lyrics)
    error = reply["error"]
    item, = error["recovery"]["required_inputs"]
    assert item["id"] == option and item["path"] == str(bad)
    assert item["status"] == ("invalid" if folder else "missing")
    assert f"--{option}" in error["message"] and str(bad) in error["message"]
    assert not error["recovery"]["automatic_retry"]
    assert not any(p.name != ".lock" for p in project.rglob("*") if p.is_file())


def test_bad_image_identifies_the_file_and_retains_diagnostics(tmp_path, capsys):
    pytest.importorskip("cv2")
    audio, image, lyrics = fixtures(tmp_path)
    image.write_bytes(b"not a picture")
    project = tmp_path / "初回"
    reply = invoke(capsys, project, "--audio", audio, "--image", image, "--lyrics", lyrics)
    error = reply["error"]
    assert error["code"] == "PIPELINE_ERROR" and "画像が読み込めません" in error["message"]
    item, = error["recovery"]["required_inputs"]
    assert item["id"] == "image" and item["path"] == str(image) and item["status"] == "invalid"
    assert image.read_bytes() == b"not a picture"


def test_preview_to_checked_video_from_own_audio(tmp_path, capsys):
    pytest.importorskip("cv2")
    audio, image, text = fixtures(tmp_path)
    original = [sha256(x) for x in (audio, image, text)]
    args = ("--audio", audio, "--image", image, "--size", "180x320", "--fps", 12)
    first, second = tmp_path / "初回 1", tmp_path / "確認 2"
    reply = invoke(capsys, first, *args, "--lyrics", text)
    assert reply["ok"], reply
    draft = reply["result"]
    assert draft["workflow"] == "incomplete" and draft["technical_pass"] and not draft["accepted"]
    assert draft["review"] == "unreviewed" and draft["frames"] == 37
    assert draft["size"] == [180, 320] and Path(draft["video"]).name == "preview.mp4"
    assert not (first / "confirmed.json").exists() and not (first / "master.mp4").exists()
    assert all(row["review_status"] == "unreviewed" for row in read_json(first / "lyrics/analysis.json")["lyrics"])
    assert read_json(first / "sheet.json")["columns"] == 2
    edits = read_json(first / "timings.json")
    edits["lyrics"][0]["start_s"] = .25
    revised = tmp_path / "reviewed.json"
    atomic_json(revised, edits)
    reply = invoke(capsys, second, *args, "--lyrics", revised, "--reviewed", "--motion", "echo")
    assert reply["ok"], reply
    final = reply["result"]
    assert final["workflow"] == "complete_with_omissions" and final["omitted"] == ["beats"]
    assert final["technical_pass"] and not final["accepted"] and final["review"] == "user_confirmed"
    assert read_json(second / "confirmed.json")[0] == {"text": "High Tide", "start": .25}
    assert read_json(second / "props.json")["lines"][0]["start_frame"] == 3
    assert sha256(Path(final["video"])) == final["sha256"] and Path(final["sheet"]).is_file()
    # The review has to be a current one. The existing workflow replays the evidence.
    (second / "frames/000003.png").write_bytes((second / "frames/000000.png").read_bytes())
    assert workflow.check(second / "workflow.json")["overall"] == "failed"
    assert [sha256(x) for x in (audio, image, text)] == original
    assert not invoke(capsys, first, *args, "--lyrics", text)["ok"]
    assert sha256(Path(draft["video"])) == draft["sha256"]
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(bytes(48000 * 4))
    stale = invoke(capsys, tmp_path / "third", *args, "--lyrics", revised, "--reviewed")
    assert not stale["ok"] and "一致" in stale["error"]["message"]


def test_demo_and_default_output(tmp_path, capsys):
    pytest.importorskip("cv2")
    project = tmp_path / "歌詞 MV"
    assert cli.main(["song", str(project), "--demo", "--size", "320x180", "--fps", "12", "--quiet"]) == 0
    human = capsys.readouterr().out
    assert "master.mp4" in human and "歌声なし" in human
    result = read_json(project / "result.json")
    assert result["review"] == "synthetic_fixture" and result["workflow"] == "complete" and not result["accepted"]
    assert result["frames"] == 144 and result["lines"] == 3
    assert len(list((project / "frames").glob("*.png"))) == 144
    assert read_json(project / "lyric-timeline.json")["measured"]["split_on_gaps"] is True
    assert not read_json(project / "lyric-timeline.json")["measured"]["unseen_lines"]


def test_song_catalog():
    item = catalog.get_item(catalog.build_catalog(), "mv.song")
    assert item["maturity"] == "verified" and item["entrypoint"]["docs"] == "docs/song.md"
    assert "fx" in item["requires"]["extras"]
    assert item["requires"]["tools"] == ["ffmpeg"]


def test_strict_lrc_keeps_interior_spaces_and_end_marker(tmp_path):
    path = tmp_path / "timed.lrc"
    path.write_text("[ar:A]\n[offset:0]\n[00:00.26]a  b\n[00:01.23]a　b\n[00:02.37]\n", encoding="utf-8-sig")
    rows, kind, _ = song_input.read_lyrics(path, True)
    result, shortened = song_input.display_rows(rows, 3, 24, False)
    assert kind == ".lrc" and shortened == [1]
    assert result[0] == {"text": "a  b", "start_s": .26, "end_s": 28/24}
    assert result[1] == {"text": "a　b", "start_s": 1.23, "end_s": 2.37}


@pytest.mark.parametrize("bad", [
    "[00:01.00]hello\nforgot time", "[00:03.00]one\n[00:02.00]two", "[00:60.00]one",
    "[00:01.00][00:02.00]repeat", "[offset:x]\n[00:01.00]wrong", "[offset:2000]\n[00:01.00]early", "[00:01.00]<00:01.25>one<00:01.10>",
    "[ti:name]", "", "[00:00.10]first\n[00:00.10]second",
])
def test_malformed_lrc_is_not_silently_skipped(tmp_path, bad):
    path = tmp_path / "song.lrc"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(PipelineError):
        song_input.read_lyrics(path, False)


def test_estimated_times_offsets_and_far_words_are_reported(tmp_path):
    audio, _, _ = fixtures(tmp_path)
    rows = [{"id": "a", "text": "one", "start_s": .2, "end_s": .9, "timing_source": "model"},
            {"id": "b", "text": "two", "start_s": 1, "end_s": 1.6, "timing_source": "interpolated"},
            {"id": "c", "text": "three", "start_s": 1.8, "end_s": 2.2, "timing_source": "manual"}]
    atomic_json(tmp_path / "t.json", {"schema_version": "lyric-timing/0.1", "lines": rows})
    (tmp_path / "out").mkdir()
    props, timing = song_input.prepare(tmp_path / "out", audio, tmp_path / "t.json", 12, (320, 180), False)
    assert [r["timing_source"] for r in props["lines"]] == ["model", "interpolated", "manual"] and "notes" not in timing
    second = song_input.harmony(tmp_path / "out", tmp_path / "t.json", props, timing["audio_seconds"], props["sources"]["audio_sha256"])
    assert [r["timing_source"] for r in second["lines"]] == ["model", "interpolated", "manual"]

    (tmp_path / "s.lrc").write_text("[offset:100]\n[00:00.50]one\n[00:01.00]\n", encoding="utf-8")
    (tmp_path / "shifted").mkdir()
    props, timing = song_input.prepare(tmp_path / "shifted", audio, tmp_path / "s.lrc", 10, (320, 180), False)
    assert props["lines"][0]["start_frame"] == 4 and "offset" in timing["notes"][0]

    for row in rows:
        row["words"] = [{"text": row["text"], "start_s": 60, "end_s": 61}]
    atomic_json(tmp_path / "far.json", {"schema_version": "lyric-timing/0.1", "lines": rows})
    with pytest.raises(PipelineError, match="語の時刻が、行の時刻の外"):
        song_input._word_times(tmp_path / "far.json", song_input.read_lyrics(tmp_path / "far.json", False)[0], None)


@pytest.mark.parametrize("data", [
    [{"text": "a", "start": .1, "end": 1}, {"text": "b", "start": .9}],
    [{"text": "a", "start": 0}, {"text": "b", "start": .02}],
    [{"text": "a", "start": .5, "end": .5}], [{"text": "a", "start": 1, "end": 2.5}],
])
def test_cues_must_fit(data, tmp_path):
    p = tmp_path / "lines.json"
    atomic_json(p, data)
    source, _, _ = song_input.read_lyrics(p, False)
    with pytest.raises(PipelineError):
        song_input.display_rows(source, 2, 24, False)


@pytest.mark.parametrize("args", [
    (), ("--demo", "--reviewed"), ("--demo", "--bpm", "120"), ("--demo", "--audio", "other.wav"),
    ("--demo", "--size", "31x180"), ("--demo", "--fps", "0"), ("--demo", "--fps", "61"),
    ("--audio", "a", "--lyrics", "b", "--image", "c", "--bpm", "nan"),
])
def test_invalid_request_never_publishes(tmp_path, args, capsys):
    project = tmp_path / "bad"
    assert not invoke(capsys, project, *args)["ok"]
    assert not project.is_dir() or all(x.name == ".lock" for x in project.iterdir())


def test_invalid_material_can_be_fixed_before_retry(tmp_path, capsys):
    pytest.importorskip("cv2")
    audio, image, text = fixtures(tmp_path)
    project = tmp_path / "fix"
    args = ("--audio", audio, "--image", image, "--lyrics", text, "--size", "320x180")
    assert not invoke(capsys, project, *args, "--reviewed")["ok"]
    text.write_bytes(b"\xff")
    assert "UTF-8" in invoke(capsys, project, *args)["error"]["message"]
    text.write_bytes(b"Hi\n")
    image.write_bytes(b"invalid")
    assert "画像" in invoke(capsys, project, *args)["error"]["message"]
    assert {p.name for p in project.iterdir()} == {".lock"}


@pytest.mark.parametrize("motion", ["still", "impact", "float", "echo"])
def test_exact_alpha_and_readable_word_break(tmp_path, motion):
    assert song_frames._break("well lit", len, 6) == ["well", "lit"]
    props = {"width": 180, "height": 320, "fps": 12, "duration_frames": 12,
             "lines": [{"id": "line", "display": "We cross the water", "start_frame": 2, "end_frame": 10}]}
    render, _ = song_frames.compose(props, motion=motion)
    render(tmp_path / "layer")
    for i in range(12):
        with Image.open(tmp_path / f"layer/{i:06d}.png") as im:
            assert (im.getchannel("A").getextrema()[1] > 64) == (2 <= i < 10)
            if im.getbbox():
                x0, y0, x1, y1 = im.getbbox()
                assert 0 < x0 < x1 < 180 and 0 < y0 < y1 < 320
