"""The desktop sends the editor's timing file to a movie without reusing any song confirmation."""

from pathlib import Path
import threading
import wave

from PIL import Image
import pytest

from mv_pipeline import cli, start
from mv_pipeline.io import PipelineError, atomic_json, read_json


def material(tmp_path):
    base = tmp_path / "背景 & 空.png"
    Image.new("RGB", (192, 108), "#384050").save(base)
    cue = tmp_path / "cues.edited.json"
    atomic_json(cue, [{"mora": [["a", 0, .5], ["n", .5, .7]], "glyphs": [.1], "text": "A", "end": .85}])
    audio = tmp_path / "song.wav"
    with wave.open(str(audio), "wb") as clip:
        clip.setparams((1, 2, 8000, 0, "NONE", ""))
        clip.writeframes(bytes(16000))
    return {"base": str(base), "lyrics": str(cue), "audio": str(audio), "mouth": ("134", "60", "38")}


def test_editor_download_to_checked_but_unreviewed_preview(tmp_path):
    request = start.Request(tmp_path, "movie", **material(tmp_path), reviewed=True, fps="12", previous="ignore",
                            images=("unused.png",), strength="0.9", frames="12")
    events = []
    result = start.run(request, events.append, threading.Event())
    root = Path(result["project"])
    assert root.parent == tmp_path and result["review"] == "unreviewed" and not result["accepted"]
    assert Path(result["video"]).is_file() and result["technical_pass"] and result["audio"]
    assert result["frames"] == 12 and result["strength"] == .9
    assert result["mora"] == 2 and result["glyphs"] == 1
    assert read_json(root / "cues.json") == read_json(Path(request.lyrics))
    steps = [start.describe_progress(msg)[0] for msg in events]
    assert steps[0] is None and steps[1:] == sorted(steps[1:])
    assert 3.5 in steps and 4 in steps


def test_movie_cancel_during_drawing(tmp_path):
    request = start.Request(tmp_path, "movie", **material(tmp_path))
    stop = threading.Event()
    original = set(tmp_path.iterdir())

    def cancel(message):
        if message.startswith("[cue movie] "):
            stop.set()

    with pytest.raises(start.Cancelled):
        start.run(request, cancel, stop)
    assert set(tmp_path.iterdir()) == original


@pytest.mark.parametrize("bad", [
    {"lyrics": ""}, {"base": ""}, {"fps": "nan"}, {"frames": "-1"}, {"frames": "1.2"},
    {"audio": ""}, {"mouth": ("3", "", "")}, {"mouth": ("2", "3", "3.5")}, {"track": "both.json"},
    {"strength": "nan"}, {"strength": "-0.1"}, {"strength": "loud"},
])
def test_incomplete_form_never_starts(tmp_path, bad):
    request = start.Request(tmp_path, "movie", **{**material(tmp_path), **bad})
    with pytest.raises(PipelineError):
        request.arguments(tmp_path / "new")


def test_track_and_silent_mode_are_explicit(tmp_path):
    data = material(tmp_path)
    request = start.Request(tmp_path, "movie", **{**data, "mouth": ("", "", "")}, track="-move & track.json",
                            silent=True, reviewed=True, font="my font.ttf")
    args = cli.parser().parse_args(request.arguments(tmp_path / "result"))
    assert args.silent and args.audio is None and args.mouth is None
    assert args.mouth_track == Path("-move & track.json").absolute()
    assert args.font == Path("my font.ttf").absolute()
    assert args.base == Path(data["base"]) and args.timing == Path(data["lyrics"])
