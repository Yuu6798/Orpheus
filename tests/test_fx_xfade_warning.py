"""同一動画の連続再生に対する注意だけを検証。画の合否は判定しない。"""
from pathlib import Path

import numpy as np
import pytest
from fx_synth import run_cli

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
    assert "最大差" not in warning  # 途中でさらに離れても、開始時に違う場合は従来の値を表示
    assert warning in sequence.plan_text(path)
    result = sequence.render_run(path, scale=.125, start=7.9, duration=.75, quiet=True)
    assert result["technical_pass"] and warning in result["warnings"]
    folder = Path(result["run_dir"])
    assert warning in read_json(folder / "manifest.json")["warnings"]
    assert warning in (folder / "render.log").read_text(encoding="utf-8")


def test_brief_render_keeps_interval_video_and_warnings_on_reuse(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.chdir(tmp_path)
    frame = np.zeros((90, 160, 3), np.uint8)
    encode.write_video(Path("source.mp4"), (frame for _ in range(216)), (160, 90), 24, 18, 216)
    atomic_json(Path("timeline.json"), _timeline())
    args = ("fx", "timeline", "render", "timeline.json", "--start", "7.9", "--duration", ".75", "--scale", ".125", "--brief")
    code, brief, err = run_cli(*args)
    assert code == 0 and not err, err
    video = Path(brief["video"])
    assert video.is_file() and not video.is_absolute()
    assert brief["technical_pass"] and not brief["reused"] and brief["interval"]["frames"] == 18
    assert any("xfade_camera_mismatch" in line for line in brief["warnings"])
    code, cached, err = run_cli(*args)
    assert code == 0 and not err and cached == {**brief, "reused": True}
    code, response, err = run_cli("--response-json", *args)
    assert code == 0, err
    full = response["result"]
    assert Path(full["run_dir"]).resolve() == video.parent.resolve()
    assert Path(full["video"]).resolve() == video.resolve()
    for key in ("technical_pass", "reused", "interval", "size", "warnings"):
        assert full[key] == cached[key]


def test_only_continuous_video_and_different_cameras(tmp_path):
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
    assert warned()  # 入りは同じでも、前のショットだけパンが続く
    raw["shots"][0]["camera"]["keys"] = [{"t": 0, "center": [.52, .5]}]
    assert not warned()  # 同じ静止カメラ
    key["zoom"] = 1.05
    assert warned()
    right["camera"]["punch"] = {"amount": .1, "duration_s": .2}
    warning, = sequence.parse_timeline(raw, tmp_path).warnings
    # 入りは max(1, 1.05 * 0.9) == 1。押し込みが戻った後の最初の標本は 5/24 秒。
    assert "xfade_camera_mismatch" in warning and "8.20833" in warning and "zoom 1 → 1.05" in warning


def test_matching_pan_and_different_frame_settings(tmp_path):
    (tmp_path / "source.mp4").touch()
    raw = _timeline()
    camera = raw["shots"][1]["camera"]
    camera["keys"] = [{"t": 0, "center": [.52, .5]}, {"t": 4, "center": [.53, .5]}]
    assert not sequence.parse_timeline(raw, tmp_path).warnings  # 同じ速度の連続パン
    for field, value, change in (("frame", "source", "cover → source"), ("clamp", True, "false → true")):
        camera[field] = value
        warning, = sequence.parse_timeline(raw, tmp_path).warnings
        assert "xfade_camera_mismatch" in warning and f"camera.{field} {change}" in warning
        assert "center (0.52, 0.5)" in warning and "最大差" not in warning
        del camera[field]


def test_largest_interior_camera_gap_uses_timeline_seconds(tmp_path):
    (tmp_path / "source.mp4").touch()
    raw = _timeline()
    left, right = raw["shots"]
    del left["camera"]
    # 両端は一致。出力 24 fps の 3 コマ目と 9 コマ目が同じ最大差。
    right["camera"]["keys"] = [
        {"t": t, "center": [.5, y]} for t, y in ((0, .5), (.125, .55), (.25, .5), (.375, .55), (.5, .5))
    ]
    warning, = sequence.parse_timeline(raw, tmp_path).warnings
    assert all(part in warning for part in ("xfade_camera_mismatch", "8.125 秒", "0.55 秒", "(0.5, 0.55)", "+36.00 px"))
    right["camera"]["keys"] = [{"t": .55}, {"t": .56, "zoom": 1.2}]
    assert not sequence.parse_timeline(raw, tmp_path).warnings  # 重なりが終わってからの動き


@pytest.mark.parametrize("duration", [.01, .55])
def test_xfade_checks_the_end_even_between_output_frames(tmp_path, duration):
    (tmp_path / "source.mp4").touch()
    raw = _timeline()
    right = raw["shots"][1]
    right["transition_in"]["duration_s"] = duration
    right["camera"]["keys"][0]["center"] = [.52, .5]
    warning, = sequence.parse_timeline(raw, tmp_path).warnings
    assert f"{8 + duration:g} 秒" in warning and f"{-3.2 * duration:+.2f}" in warning


def test_identical_cameras_share_the_pulse_at_section_boundaries(tmp_path):
    (tmp_path / "source.mp4").touch()
    raw = _timeline()
    raw["beats"] = {"bpm": 120}
    raw["pulse"] = {"amount": .1, "sections": [[.425, .55]]}
    raw["shots"] = [
        {"video": {"path": "source.mp4"}, "start": 0},
        {"video": {"path": "source.mp4"}, "start": .1},
        {"video": {"path": "source.mp4", "offset_s": .2}, "start": .3,
         "transition_in": {"type": "xfade", "duration_s": .4}},
    ]
    # 0.1 + (0.3 - 0.1 + 3/24) と 0.3 + 3/24 の丸めの違いで脈の有無が変わらない。
    assert not sequence.parse_timeline(raw, tmp_path).warnings
