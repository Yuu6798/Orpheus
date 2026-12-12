import json

import pytest
from PIL import Image

from mv_pipeline import cli
from mv_pipeline.io import REPO, read_json


def run(tmp_path, capsys, *extra):
    path = REPO / "examples/lipsync/timing.json"
    args = ["--response-json", "lipsync", str(path), "--fps", "24", "--frames", "54",
            "--out", str(tmp_path / "run"), *extra]
    code = cli.main(args)
    reply = json.loads(capsys.readouterr().out)
    assert code == reply["exit_code"]
    return reply


def test_weights_only(tmp_path, capsys):
    reply = run(tmp_path, capsys)
    assert reply["ok"] and reply["result"]["layer"] is None
    weights = read_json(tmp_path / "run/weights.json")
    assert len(weights["frames"]) == 54
    assert weights["frames"][2]["M"] > 0
    assert weights["frames"][7]["A"] > .8
    assert sum(weights["frames"][-1].values()) == 0
    assert not run(tmp_path, capsys, "--frames", "3")["ok"]
    assert weights == read_json(tmp_path / "run/weights.json")


def test_transparent_mouth_layer(tmp_path, capsys):
    reply = run(tmp_path, capsys, "--mouth", "160", "90", "80", "45", "64")
    assert reply["ok"]
    frames = sorted((tmp_path / "run/mouth").glob("*.png"))
    assert [p.stem for p in frames] == [f"{i:06d}" for i in range(54)]
    with Image.open(frames[0]) as rest, Image.open(frames[7]) as vowel:
        assert vowel.mode == "RGBA" and vowel.size == (160, 90)
        assert vowel.getpixel((0, 0))[3] == 0
        assert vowel.getbbox()[3] > rest.getbbox()[3]


@pytest.mark.parametrize("extra", [
    ["--mouth", "128", "72", "500", "36", "32"], ["--fps", "nan"], ["--strength", "-1"],
    ["--frames", "0"], ["--frames", "1" + "0" * 400],
])
def test_invalid_options_do_not_publish(tmp_path, capsys, extra):
    assert not run(tmp_path, capsys, *extra)["ok"]
    assert not list(tmp_path.iterdir())
