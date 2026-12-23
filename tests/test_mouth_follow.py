"""動きが分かっている合成の映像で、口の印の追跡を確かめる（実写や作画の顔では確かめていない）。"""
import json
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mv_pipeline import cli  # noqa: E402
from mv_pipeline.io import atomic_json, read_json  # noqa: E402
from mv_pipeline.mouth_follow import follow  # noqa: E402
from mv_pipeline.mouth_track import MouthTrack  # noqa: E402

SIZE = (320, 240)


def _texture(seed):
    noise = np.random.default_rng(seed).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    return cv2.resize(noise, SIZE, interpolation=cv2.INTER_CUBIC)


def _moving(count, seed=1, *, dx=1.2, dy=-.5, turn=.6, grow=1.004):
    """画面の中心を軸に回しながら動かす。口は毎コマ開閉する（動きの手掛かりにしてはいけない）。"""
    face, frames, truth = _texture(seed), [], []
    for i in range(count):
        matrix = cv2.getRotationMatrix2D((160, 120), turn * i, grow ** i)
        matrix[:, 2] += (dx * i, dy * i)
        still = face.copy()
        cv2.ellipse(still, (160, 150), (20, 3 + 9 * (i % 2)), 0, 0, 360, (40, 0, 20), -1)
        frames.append(cv2.warpAffine(still, matrix, SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
        truth.append((*(matrix @ (160, 150, 1)), 40 * grow ** i, turn * i))
    return frames, truth


def test_one_mark_follows_move_turn_and_scale_despite_the_moving_mouth():
    frames, truth = _moving(24)
    track, record = follow(frames, {0: truth[0]}, size=SIZE, fps=24, count=24)
    assert record["gaps"] == [] and record["tracked"] == 24 and "gaps" not in track
    path = MouthTrack(track, fps=24, frames=24)
    for i in (6, 12, 23):
        pose = path.sample(i)
        assert math.hypot(pose.x - truth[i][0], pose.y - truth[i][1]) < 1.5
        assert pose.width == pytest.approx(truth[i][2], rel=.03) and pose.angle == pytest.approx(truth[i][3], abs=1)


def test_a_cut_or_unmarked_part_is_a_gap_not_a_guess():
    first, truth = _moving(8)
    dark = [frame // 5 for frame in _moving(8, seed=7)[0]]
    track, record = follow(first + dark, {2: truth[2]}, size=SIZE, fps=24, count=16)
    assert track["gaps"] == [[0, 1], [8, 15]] and record["lost"] == [{"frame": 8, "reason": "cut"}]
    path = MouthTrack(track, fps=24, frames=16)
    assert path.sample(0) is None and path.sample(2) is not None and path.sample(8) is None
    flat = [np.full((240, 320, 3), 128, np.uint8)] * 3
    assert follow(flat, {0: truth[0]}, size=SIZE, fps=24, count=3)[1]["lost"][0]["reason"] == "few_points"


def test_second_mark_wins_and_reports_the_drift():
    frames, truth = _moving(12)
    marked = (truth[10][0] + 5, truth[10][1], truth[10][2], truth[10][3])
    track, record = follow(frames, {0: truth[0], 10: marked}, size=SIZE, fps=24, count=12)
    assert record["drift"][0]["frame"] == 10 and record["drift"][0]["px"] == pytest.approx(5, abs=1.5)
    path = MouthTrack(track, fps=24, frames=12)
    assert path.sample(10).x == pytest.approx(marked[0], abs=1e-3)
    assert path.sample(5).x - truth[5][0] == pytest.approx(2.5, abs=1)


def test_a_far_second_mark_is_named():
    frames, truth = _moving(8)
    for shift, far in ((4, False), (14, True)):
        marked = (truth[7][0] + shift, *truth[7][1:])
        record = follow(frames, {0: truth[0], 7: marked}, size=SIZE, fps=24, count=8)[1]
        assert record.get("large_drift") == ([7] if far else None)


def test_cli_track_feeds_lipsync(tmp_path, capsys):
    from mv_pipeline.encode import write_video

    frames, truth = _moving(12)
    video, out = tmp_path / "face.mp4", tmp_path / "track.json"
    write_video(video, iter(frames), SIZE, 24, 12, 12, None)
    args = ["--response-json", "mouth-track", str(video), "--out", str(out)]
    assert cli.main(args) == 1 and not out.exists()
    capsys.readouterr()
    assert cli.main([*args, "--key", "0", *map(str, truth[0])]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["estimated"] and result["gaps"] == [] and result["frames"] == 12
    assert read_json(out)["source"] == "optical_flow_estimate"
    # 追って推した位置は、次に渡しても人の印に変わらない
    again = [*args[:-1], str(tmp_path / "again.json"), "--keys", str(out)]
    assert cli.main([*again, "--key", "11", *map(str, truth[11])]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["marked"] == 2
    turned = [[0, *truth[0], 10, 0]]
    atomic_json(tmp_path / "turned.json", turned)
    assert cli.main([*args[:-1], str(tmp_path / "t2.json"), "--keys", str(tmp_path / "turned.json")]) == 1
    assert "yaw" in capsys.readouterr().out
    timing = tmp_path / "t.json"
    atomic_json(timing, [{"mora": [["a", 0, .4]]}])
    assert cli.main(["lipsync", str(timing), "--fps", "24", "--frames", "12", "--mouth-track", str(out), "--out", str(tmp_path / "m")]) == 0
    assert len(list((tmp_path / "m" / "mouth").iterdir())) == 12
