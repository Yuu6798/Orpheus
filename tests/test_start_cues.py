"""The desktop timing tool produces a new edit folder, never a reviewed song."""
import json
from pathlib import Path
import threading
import wave

import pytest

from mv_pipeline import start
from mv_pipeline.io import PipelineError


def sheet(directory):
    timing = directory / "発音 & 文字.json"
    timing.write_text(json.dumps([{"text": "空", "mora": [["so", .1, .6], ["ra", .6, .9]],
                                   "glyphs": [.1], "stop": 1}]), encoding="utf-8")
    return str(timing)


def audio(directory):
    path = directory / "試聴 & 音声.wav"
    with wave.open(str(path), "wb") as track:
        track.setparams((1, 3, 44100, 0, "NONE", ""))
        track.writeframes(bytes(3 * 44100))
    return str(path)


@pytest.mark.parametrize("with_audio", [False, True])
def test_picker_creates_a_separate_editor(tmp_path, with_audio):
    request = start.Request(tmp_path, "cues", audio=audio(tmp_path) if with_audio else "",
                            lyrics=sheet(tmp_path), fps="23.976", reviewed=True, previous="old",
                            images=("image.png",), bpm="123", font="no.ttf")
    events = []
    result = start.run(request, events.append, threading.Event())
    path = Path(result["project"])
    assert path.parent == tmp_path
    assert result["review_page"] == result["editor"] == str(path / "edit.html")
    assert (path / "edit.html").is_file()
    assert "review" not in result and "accepted" not in result
    assert result["fps"] == 23.976 and result["mora"] == 2 and result["glyphs"] == 1
    assert (path / "audio.wav").is_file() is with_audio
    assert start.describe_progress(events[-1])[0] == 1
    assert "台本" in start.describe_progress(events[-1])[1]
    again = start.run(request, events.append, threading.Event())
    assert again["project"] != result["project"]


@pytest.mark.parametrize("fps", ["", "no", "inf", "nan", "0", "240.1"])
def test_reject_bad_frame_clock(tmp_path, fps):
    req = start.Request(tmp_path, "cues", lyrics="lyrics.json", fps=fps)
    with pytest.raises(PipelineError, match="fps"):
        start.run(req, lambda _: None, threading.Event())
    assert not list(tmp_path.iterdir())


def test_need_separate_script(tmp_path):
    req = start.Request(tmp_path, "cues", previous="result.json")
    with pytest.raises(PipelineError, match="台本"):
        start.run(req, lambda _: None, threading.Event())
    source = tmp_path / "timings.json"
    source.write_text('{"lyrics": []}', encoding="utf-8")
    req = start.Request(tmp_path, "cues", lyrics=str(source))
    with pytest.raises(ValueError, match="glyphs"):
        start.run(req, lambda _: None, threading.Event())
    assert not list(tmp_path.glob("Orpheus-*"))


@pytest.mark.parametrize("with_audio", [False, True])
def test_stop_before_publication_discards_partial_copy(tmp_path, with_audio):
    stop = threading.Event()
    request = start.Request(tmp_path, "cues", lyrics=sheet(tmp_path), audio=audio(tmp_path) if with_audio else "")

    def halt(message):
        if "台本" in message:
            stop.set()

    with pytest.raises(start.Cancelled):
        start.run(request, halt, stop)
    assert not list(tmp_path.glob("Orpheus-*"))
    assert not list(tmp_path.glob(".render-*"))
    assert (tmp_path / "発音 & 文字.json").is_file()
    if with_audio:
        assert (tmp_path / "試聴 & 音声.wav").is_file()
