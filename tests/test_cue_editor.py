"""A local timing editor preserves the original script and hands off to both renderers."""
from argparse import Namespace
import json
from pathlib import Path
import re
import wave

import pytest

from mv_pipeline import cli
from mv_pipeline.cli_commands.cue_editor import cue_editor_command
from mv_pipeline.io import atomic_json
from orpheus_catalog.capability_catalog import build_catalog, search_catalog


SAMPLE = Path(__file__).parents[1] / "examples/lyric-motion/timing.json"


def _read(page):
    html = page.read_text(encoding="utf-8")
    assert html.count("</script>") == 2
    assert str(page.parent) not in html
    assert "default-src 'none'" in html
    assert "function mount(" in html
    return json.loads(re.search(r'<script id="model" type="application/json">(.*?)</script>', html, re.S)[1])


def _args(folder, rows, **kwargs):
    timing = folder / "test.json"
    atomic_json(timing, rows)
    return Namespace(timing=timing, out=folder / "new", fps=kwargs.get("fps", 24), audio=kwargs.get("audio"))


def test_paired_tracks_use_their_own_clock(tmp_path, capsys):
    dest = tmp_path / "日本語 & 音"
    args = ["cue-editor", str(SAMPLE), "--fps", "23.976", "--out", str(dest)]
    assert cli.main(["--response-json", *args]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert (result["glyphs"], result["mora"], result["rows"]) == (5, 6, 2)
    assert not result["audio_copied"]
    assert not (dest / "audio.wav").exists()
    page = Path(result["editor"])
    assert page == dest / "edit.html"
    model = _read(page)
    assert model["letters"][1] == ["空", "へ"]
    assert model["fps"] == 23.976
    assert model["rows"] == json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert cli.main(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert _read(page) == model


def test_unicode_and_markup_are_data(tmp_path):
    text = "空 　🌱"
    rows = [{"text": text, "glyphs": [0, 0], "end": 1.5},
            {"text": "</script> /* ORPHEUS_SCRIPT */ __ORPHEUS_DATA__ &", "mora": [["n", 0, .5]]}]
    args = _args(tmp_path, rows)
    res = cue_editor_command(args)
    model = _read(Path(res["editor"]))
    assert model["letters"] == [["空", "🌱"], []]
    assert model["rows"] == rows


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("width", [2, 3, 4])
def test_local_audio_has_exact_samples_and_per_bin_peaks(tmp_path, channels, width):
    source = tmp_path / "input.wav"
    silent = bytes(width * channels)
    last = bytes(width - 1) + b"\x80" + bytes(width * (channels - 1))
    samples = silent * 80000 + last
    with wave.open(str(source), "wb") as wav:
        wav.setparams((channels, width, 8000, 0, "NONE", ""))
        wav.writeframes(samples)
    res = cue_editor_command(_args(tmp_path, [{"mora": [["n", 0, .5]]}], audio=source))
    page = Path(res["editor"])
    assert res["audio_copied"]
    model = _read(page)
    assert model["audio"] == {"duration": 80001 / 8000, "interval": .01, "peaks": [0] * 1000 + [100]}
    with wave.open(str(page.with_name("audio.wav")), "rb") as clip:
        assert clip.getsampwidth() == width
        assert clip.readframes(80001) == samples
    assert source.name not in page.read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", ["empty", "truncated", "eight", "not_wav"])
def test_unreadable_audio_cannot_publish_an_incomplete_project(tmp_path, bad):
    wav = tmp_path / "source.wav"
    with wave.open(str(wav), "wb") as track:
        track.setparams((2, 1 if bad == "eight" else 2, 48000, 0, "NONE", ""))
        if bad != "empty":
            track.writeframes(bytes(48000))
    if bad == "truncated":
        wav.write_bytes(wav.read_bytes()[:-6])
    if bad == "not_wav":
        wav.write_bytes(b"no")
    args = _args(tmp_path, [{"mora": [["a", 0, .5]]}], audio=wav)
    with pytest.raises(ValueError, match="音源"):
        cue_editor_command(args)
    assert not args.out.exists()
    assert not list(tmp_path.glob(".render-*"))


@pytest.mark.parametrize("rows", [
    {}, [], [None], [{"text": "空"}], [{"mora": "a"}],
    [{"mora": [["a", 0, 1]]}, {"mora": [["i", .99, 1.2]]}],
    [{"mora": [["unknown", 0, 1]]}],
    [{"text": "hi", "glyphs": [0], "stop": 1.5}],
    [{"text": "hi", "glyphs": [.2, .1], "stop": 1.5}],
    [{"text": "hi", "glyphs": [0, .1], "stop": .05}],
    [{"text": "雲", "glyphs": [0], "stop": 86401}],
    [{"mora": [["Q", 0, 86401]]}],
])
def test_invalid_script_stops_before_writing(tmp_path, rows):
    args = _args(tmp_path, rows)
    with pytest.raises(ValueError):
        cue_editor_command(args)
    assert not args.out.exists()


@pytest.mark.parametrize("fps", [0, -1, 241, float("nan"), float("inf")])
def test_frame_rate_must_be_usable(tmp_path, fps):
    args = _args(tmp_path, [{"mora": [["a", 0, 1]]}], fps=fps)
    with pytest.raises(ValueError, match="fps"):
        cue_editor_command(args)
    assert not args.out.exists()


def test_editor_is_discoverable_without_changing_render_routes():
    catalog = build_catalog(runtime=False)
    for query in ("発音と文字の時刻を別々に直す", "モーラの時刻を編集", "発音の境界を動かす", "mv.cue-editor"):
        assert search_catalog(catalog, query, limit=1)["results"][0]["item"]["id"] == "mv.cue-editor"
