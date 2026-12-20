"""同一動画の連続再生に対する注意だけを検証。画の合否は判定しない。"""
from pathlib import Path

import numpy as np
import pytest

from mv_pipeline import encode
from mv_pipeline.fx import sequence
from mv_pipeline.io import atomic_json, read_json


def _timeline():
    return {"schema_version": "fx-timeline/0.2", "duration_s": 9, "output": {"width": 1280, "height": 720, "fps": 24},
            "shots": [{"video": {"path": "source.mp4", "speed": .5, "offset_s": 1}, "start": 0,
                       "camera": {"keys": [{"t": 0, "center": [.5, .5]}, {"t": 12, "center": [.53, .5]}]}},
                      {"video": {"path": "./source.mp4", "offset_s": 5}, "start": 8,
                       "camera": {"keys": [{"t": 0, "center": [.51, .5]}]},
                       "transition_in": {"type": "xfade", "duration_s": .55}}]}


def test_eight_second_warning_in_plan_render_manifest_and_log(tmp_path):
    pytest.importorskip("cv2")
    raw = _timeline()
    raw["shots"][0]["video"].update(speed=1, offset_s=0)
    raw["shots"][1]["video"]["offset_s"] = 8
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[:, 80:85] = 220
    encode.write_video(tmp_path / "source.mp4", (frame for _ in range(216)), (160, 90), 24, 18, 216)
    path = tmp_path / "timeline.json"
    atomic_json(path, raw)
    warning, = sequence.load_timeline(path).warnings
    assert all(part in warning for part in ("xfade_camera_mismatch", "8 秒", "0.55 秒", "0.52", "0.51", "-12.80"))
    assert warning in sequence.plan_text(path)
    result = sequence.render_run(path, scale=.125, start=7.9, duration=.75, quiet=True)
    assert result["technical_pass"] and warning in result["warnings"]
    folder = Path(result["run_dir"])
    assert warning in read_json(folder / "manifest.json")["warnings"]
    assert warning in (folder / "render.log").read_text(encoding="utf-8")


def test_only_continuous_video_and_different_boundary_camera(tmp_path):
    for name in ("source.mp4", "other.mp4"):
        (tmp_path / name).touch()  # plan は画像や動画の復号を必要としない
    raw = _timeline()
    right = raw["shots"][1]

    def warned():
        return any("xfade_camera_mismatch" in w for w in sequence.parse_timeline(raw, tmp_path).warnings)

    assert warned()
    for key, value in [("path", "other.mp4"), ("offset_s", 5.1)]:
        old = right["video"][key]
        right["video"][key] = value
        assert not warned()
        right["video"][key] = old
    fade = right["transition_in"]
    right["transition_in"] = {"type": "cut"}
    assert not warned()
    right["transition_in"] = fade
    key = right["camera"]["keys"][0]
    key["center"] = [.52, .5]
    assert not warned()
    key["zoom"] = 1.05
    assert warned()
    right["camera"]["punch"] = {"amount": .1, "duration_s": .2}
    assert not warned()  # max(1, 1.05 * 0.9) は前のコマの zoom と同じ
