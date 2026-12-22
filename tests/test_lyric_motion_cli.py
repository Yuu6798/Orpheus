import json
from pathlib import Path

import pytest
from PIL import Image

from mv_pipeline import cli
from mv_pipeline.io import REPO, atomic_json, read_json

ROW = {"text": "A B", "glyphs": [.32, .70], "stop": 1.05, "mode": "surge",
       "size": [30, 30], "color": ["#FF0000", "#0088FF"], "mora": [["a", .32, .50], ["bi", .70, .90]]}


def render(tmp_path, capsys, *rows):
    path = tmp_path / "phrases.json"
    atomic_json(path, rows)
    args = ["--response-json", "lyric-motion", str(path), "--size", "160", "90", "--fps", "10",
            "--frames", "12", "--out", str(tmp_path / "lyrics")]
    code = cli.main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == code
    return result


def test_letter_layer(tmp_path, capsys):
    result = render(tmp_path, capsys, ROW)
    assert result["ok"] and result["result"]["glyphs"] == 2
    files = sorted((tmp_path / "lyrics").glob("*.png"))
    assert [p.name for p in files] == [f"{i:06d}.png" for i in range(12)]
    with Image.open(files[0]) as first, Image.open(files[-1]) as last:
        assert first.mode == "RGBA" and first.size == (160, 90)
        assert not first.getbbox() and not last.getbbox()
    with Image.open(files[5]) as one, Image.open(files[8]) as both:
        assert one.getbbox()[2] < both.getbbox()[2]
        assert one.getchannel("R").getextrema()[1] > 240
        assert both.getchannel("B").getextrema()[1] > 240
    assert not render(tmp_path, capsys, ROW)["ok"]


def test_example_also_drives_singing(tmp_path):
    from mv_pipeline.lipsync import LipSync
    from mv_pipeline.lyric_motion import LyricMotion
    rows = read_json(REPO / "examples/lyric-motion/timing.json")
    voice = LipSync([m for r in rows for m in r["mora"]])
    phrase = LyricMotion(**{k: v for k, v in rows[1].items() if k not in ("mora", "color")})
    assert voice.weights(1.65)["A"] > .5
    assert [x.char for x in phrase.sample(1.60)] == ["空"]


def test_reject_missing_glyph_before_render(tmp_path, capsys):
    result = render(tmp_path, capsys, ROW | {"text": "A\x01"})
    assert not result["ok"] and "U+0001" in str(result)
    assert not (tmp_path / "lyrics").exists()


@pytest.mark.parametrize("override", [
    {"color": "#GGEEEE"}, {"color": ["#ffffaa"]}, {"glyphs": [.2]}, {"mod": "rain"},
    {"text": "みず"}, {"text": "  "}, {"size": 10000}, {"mode": "typo"},
])
def test_invalid_input_does_not_leave_a_layer(tmp_path, capsys, override):
    result = render(tmp_path, capsys, ROW, ROW | override)
    assert not result["ok"] and "row 1" in str(result)
    assert not (tmp_path / "lyrics").exists()


def test_out_of_frame_vertical_caption_is_recorded(tmp_path, capsys):
    path = tmp_path / "clip.json"
    row = {"text": "HELLO", "glyphs": [0.1, 0.2, 0.3, 0.4, 0.5], "stop": 1.0,
           "vertical": True, "x": 80, "y": 8, "size": 36}
    atomic_json(path, [row])
    args = ["--response-json", "lyric-motion", str(path), "--size", "160", "90", "--fps", "10",
            "--frames", "12", "--out", str(tmp_path / "clipped")]
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)["result"]
    assert result["clipping"]["clipped"] is True
    assert result["clipping"]["glyph_count"] >= 1
    assert "top" in {edge for hit in read_json(tmp_path / "clipped/clipping.json")["glyphs"] for edge in hit["edges"]}
    report = read_json(tmp_path / "clipped/clipping.json")
    assert report["clipped"] and report["bounds_px"][1] < 0
    assert "画面外" in captured.err
    assert (tmp_path / "clipped/000000.png").is_file()


def test_in_frame_caption_reports_no_clipping(tmp_path, capsys):
    path = tmp_path / "inside.json"
    row = {"text": "AB", "glyphs": [0.2, 0.4], "stop": 1.0, "x": 80, "y": 45, "size": 16,
           "mode": "float", "trail": False}
    atomic_json(path, [row])
    args = ["--response-json", "lyric-motion", str(path), "--size", "160", "90", "--fps", "10",
            "--frames", "12", "--out", str(tmp_path / "inside")]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["clipping"]["clipped"] is False
    report = read_json(tmp_path / "inside/clipping.json")
    assert report["clipped"] is False and report["glyphs"] == []


def test_graphemes_are_drawn_and_right_to_left_is_refused(tmp_path, capsys):

    from mv_pipeline import cli
    row = {"text": "e\u0301a", "glyphs": [0, .1], "end": 1, "units": "grapheme"}
    timing = tmp_path / "t.json"
    timing.write_text(json.dumps([row]), encoding="utf-8")
    args = ["lyric-motion", str(timing), "--fps", "4", "--frames", "2", "--size", "64", "64"]
    font = next((p for p in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if Path(p).exists()), None)
    if font:
        assert cli.main([*args, "--font", font, "--out", str(tmp_path / "out")]) == 0
        assert json.loads(capsys.readouterr().out)["glyphs"] == 2
        timing.write_text(json.dumps([{"text": "שלום", "glyphs": [0, .1, .2, .3], "end": 1}]), encoding="utf-8")
        assert cli.main([*args, "--font", font, "--out", str(tmp_path / "rtl")]) == 1
        assert "右から左" in capsys.readouterr().err and not (tmp_path / "rtl").exists()
