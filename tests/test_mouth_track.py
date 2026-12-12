import json

import pytest
from PIL import Image

from mv_pipeline import cli
from mv_pipeline.io import atomic_json, read_json
from mv_pipeline.mouth_track import MouthPose, MouthTrack


def track(keys):
    return {"size": [240, 160], "fps": 24, "keys": keys}


def test_samples_exact_keys_linear_width_and_short_angle_arc():
    path = MouthTrack(track([[0, 30, 40, 30, 175], [2, 60, 50, 50, -175],
                             [3, 90.25, 49, 60.5, 0]]), frames=4, fps=24)
    assert path.sample(0) == MouthPose(30, 40, 30, 175)
    assert path.sample(1) == MouthPose(45, 45, 40, 180)
    assert path.sample(2) == MouthPose(60, 50, 50, -175)
    assert path.sample(3) == MouthPose(90.25, 49, 60.5, 0)
    for index in (-1, 4, 1.5, True):
        with pytest.raises(ValueError):
            path.sample(index)


@pytest.mark.parametrize("data", [
    None, track([]), {**track([[0, 0, 0, 4, 0]]), "fps": 25},
    {**track([[0, 0, 0, 4, 0]]), "size": [True, 90]},
    track([[0, 0, 0, 40, 0], [0, 9, 0, 40, 0]]),
    track([[0, 0, 0, 40, 0], [2, 0, 0, 40, 0], [1, 0, 0, 40, 0]]),
    track([[1, 0, 0, 40, 0], [2, 20, 0, 40, 0]]),
    track([[0, 0, 0, 40, 0], [1, 20, 0, 40, 0]]),
    track([[0, 0, 0, 40, 0], [3, 20, 0, 40, 0]]),
    *[track([item, [2, 0, 0, 40, 0]]) for item in (
        [0, 0, 0, 4], [False, 0, 0, 4, 0], [0, 240, 1, 4, 0], [0, 2, -1, 4, 0],
        [0, 0, 0, 3, 0], [0, 0, 0, 241, 0], [0, 0, 0, 4, float("inf")],
        [0, False, 0, 4, 0], [0, 0, 0, 4, 10**400])],
])
def test_bad_tracks_are_rejected(data):
    with pytest.raises(ValueError):
        MouthTrack(data, frames=3, fps=24)


def render(folder, capsys, *opts):
    source = folder.parent / "input.json"
    atomic_json(source, [{"mora": [["a", 0, .5]]}])
    code = cli.main(["--response-json", "lipsync", str(source), "--fps", "24", "--frames", "3",
                     "--out", str(folder), *map(str, opts)])
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == code
    return result


def test_mouth_layer_changes_position_scale_and_rotation_only(tmp_path, capsys):
    path = tmp_path / "track.json"
    atomic_json(path, track([[0, 60, 45, 50, 0], [2, 160, 80, 80, 90]]))
    moving, still = tmp_path / "moving", tmp_path / "still"
    result = render(moving, capsys, "--mouth-track", path)["result"]
    assert result["layer"] == str(moving / "mouth")
    assert render(still, capsys, "--mouth", 240, 160, 60, 45, 50)["ok"]
    assert read_json(moving / "weights.json") == read_json(still / "weights.json")
    # No resampling for integer unrotated keys, including the first and last pose.
    assert (moving / "mouth/000000.png").read_bytes() == (still / "mouth/000000.png").read_bytes()
    with Image.open(moving / "mouth/000001.png") as middle:
        a, b, c, d = middle.getbbox()
        assert a < 110 < c and b < 62.5 < d
    with Image.open(moving / "mouth/000002.png") as last:
        assert last.size == (240, 160) and last.mode == "RGBA"
        left, top, right, bottom = last.getbbox()
        assert left < 160 < right and top < 80 < bottom
        assert bottom - top > 58 and bottom - top > right - left
        assert right - 160 > 160 - left  # CCW turns the lower lip to the right.


def test_mismatched_track_does_not_publish_any_output(tmp_path, capsys):
    path = tmp_path / "bad.json"
    atomic_json(path, track([[0, 60, 45, 50, 0]]))
    assert not render(tmp_path / "run", capsys, "--mouth-track", path)["ok"]
    assert not (tmp_path / "run").exists()
