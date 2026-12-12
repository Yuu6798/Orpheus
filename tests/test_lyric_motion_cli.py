import json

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
