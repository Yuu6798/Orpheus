"""枠の追跡と、外の検出器の受け取り。動きを決めて描いた合成の動画の、正解の位置と比べる。"""
import json
import math
import subprocess
import sys

import numpy as np
import pytest
from fx_synth import run_cli

pytest.importorskip("cv2")

from mv_pipeline import encode, media  # noqa: E402
from mv_pipeline.gate import checks, track  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402

W, H, FPS, SIDE = 320, 240, 30, 40
RNG = np.random.default_rng(5)
PATCH = np.repeat(np.repeat(RNG.integers(60, 256, (8, 8, 3)), 5, axis=0), 5, axis=1).astype(np.uint8)
GROUND = np.repeat(np.repeat(RNG.integers(0, 90, (24, 32, 3)), 10, axis=0), 10, axis=1).astype(np.uint8)


def where(i):
    return int(round(60 + 2.5 * i)), int(round(100 + 40 * math.sin(i / 12)))


def write(path, count=60, hidden=()):
    def frames():
        for i in range(count):
            image = GROUND.copy()
            if i not in hidden:
                x, y = where(i)
                image[y:y + SIDE, x:x + SIDE] = PATCH
            yield image
    encode.write_video(path, frames(), (W, H), FPS, 10, count)
    return path


def box(i):
    x, y = where(i)
    return [x / W, y / H, (x + SIDE) / W, (y + SIDE) / H]


def test_the_box_follows_the_known_path_in_both_directions(tmp_path):
    video = write(tmp_path / "v.mp4")
    result = track.track(video, tmp_path / "out", 1.0, box(30), name="顔")
    assert result["tracked"] == 60 and result["lost"] == [] and result["estimated"] is True
    points = json.loads((tmp_path / "out" / "tracks.json").read_text(encoding="utf-8"))["顔"]
    errors = [math.dist((x, y), (where(i)[0] + SIDE / 2, where(i)[1] + SIDE / 2)) for i, (_, x, y) in enumerate(points)]
    assert max(errors) < 2.5 and float(np.median(errors)) < 1.0
    faces = json.loads((tmp_path / "out" / "faces.json").read_text(encoding="utf-8"))
    assert all(face["estimated"] and face["role"] == "main" for face in faces) and faces[0]["end"] == pytest.approx(1 / FPS, abs=1e-5)


def test_tracking_stops_where_the_target_disappears(tmp_path):
    video = write(tmp_path / "v.mp4", hidden=range(40, 60))
    result = track.track(video, tmp_path / "out", 0.5, box(15), min_score=0.7)
    assert result["frames"] == [0, 39] and [row["frame"] for row in result["lost"]] == [40]


def test_the_tracked_face_reaches_the_gate_as_an_estimate(tmp_path):
    video = write(tmp_path / "v.mp4")
    track.track(video, tmp_path, 1.0, box(30))
    line = {"layer": "band", "text": "字", "start": 0.0, "end": 2.0, "box": [0.0, 0.3, 1.0, 0.8]}
    (tmp_path / "timeline.json").write_text(json.dumps({"fps": FPS, "duration_s": 2.0, "lyrics": [line], "ui_regions": []}), encoding="utf-8")
    (tmp_path / "gate.json").write_text(json.dumps({"timeline": "timeline.json", "faces": "faces.json", "tracks": "tracks.json"}), encoding="utf-8")
    report, _ = checks.run(tmp_path / "gate.json")
    rows = {row["check"]: row for row in report["checks"]}
    assert rows["字と顔"]["status"] == "warn" and "（推定）" in rows["字と顔"]["problems"][0]["detail"]
    assert rows["揺れ"]["status"] == "pass"


DETECTOR = '''
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
folder, out = Path(sys.argv[1]), Path(sys.argv[2])
frames = {}
for path in sorted(folder.glob("*.png")):
    bright = np.asarray(Image.open(path)).max(axis=2) > 150
    ys, xs = np.nonzero(bright)
    h, w = bright.shape
    frames[path.name] = [] if not len(xs) else [{"box": [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)], "score": 0.9},
                                                 {"box": [0.0, 0.0, 0.05, 0.05], "score": 0.5}]
out.write_text(json.dumps({"schema_version": "gate-detections/0.1", "frames": frames}))
'''


def test_a_local_detector_is_run_and_its_boxes_become_estimated_faces(tmp_path):
    video = write(tmp_path / "v.mp4", 20)
    script = tmp_path / "detector.py"
    script.write_text(DETECTOR, encoding="utf-8")
    code, result, _ = run_cli("gate", "detect", video, "--out", tmp_path / "out", "--every", "10", "--", sys.executable, script)
    assert code == 0 and result["frames_checked"] == 2 and result["boxes"] == 4
    faces = json.loads((tmp_path / "out" / "faces.json").read_text(encoding="utf-8"))
    assert [f["role"] for f in faces] == ["main", "other"] * 2 and all(f["estimated"] for f in faces)
    assert faces[2]["box"] == pytest.approx(box(10), abs=0.06) and faces[2]["start"] == pytest.approx(10 / FPS, abs=1e-5)


def test_the_points_of_a_pose_estimator_reach_the_seam_check(tmp_path):
    video = write(tmp_path / "v.mp4", 20)
    script = tmp_path / "pose.py"
    # 10 コマ目から姿勢が横へ 0.2 ずれる偽物の推定器
    script.write_text("""
import json, sys
from pathlib import Path
frames = {p.name: [{"box": [0.2, 0.2, 0.4, 0.6], "points": [[0.3 + 0.2 * (int(p.stem) >= 10), 0.3], [0.3 + 0.2 * (int(p.stem) >= 10), 0.5]]},
                   {"box": [0.0, 0.0, 0.05, 0.05]}] for p in Path(sys.argv[1]).glob("*.png")}
Path(sys.argv[2]).write_text(json.dumps({"schema_version": "gate-detections/0.1", "frames": frames}))
""", encoding="utf-8")
    assert track.detect(video, tmp_path, [sys.executable, str(script)], every=1)["poses"] == 20
    data = {"fps": FPS, "duration_s": 20 / FPS, "lyrics": [], "ui_regions": [], "seams": [5 / FPS, 10 / FPS]}
    (tmp_path / "timeline.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "gate.json").write_text(json.dumps({"timeline": "timeline.json", "poses": "poses.json"}), encoding="utf-8")
    report, _ = checks.run(tmp_path / "gate.json")
    row = next(row for row in report["checks"] if row["check"] == "つなぎ目")
    assert row["status"] == "warn" and [p["t"] for p in row["problems"]] == [pytest.approx(10 / FPS)] and "0.200" in row["problems"][0]["detail"]
    script.write_text(script.read_text(encoding="utf-8").replace("[[0.3 +", "[[0.1, 0.1]] * int(p.stem) + [[0.3 +"), encoding="utf-8")
    with pytest.raises(PipelineError, match="points の数"):
        track.detect(video, tmp_path, [sys.executable, str(script)])


BOXES = """
import json, sys
from pathlib import Path
item = {"box": [0.2, 0.2, 0.4, 0.6], **({"points": [[0.3, 0.3]]} if sys.argv[1] == "pose" else {})}
Path(sys.argv[3]).write_text(json.dumps({"schema_version": "gate-detections/0.1", "frames": {p.name: [item] for p in Path(sys.argv[2]).glob("*.png")}}))
"""


def test_a_rerun_leaves_no_poses_of_the_previous_video(tmp_path):
    script, out = tmp_path / "d.py", tmp_path / "out"
    script.write_text(BOXES, encoding="utf-8")
    first, second = write(tmp_path / "a.mp4", 20), write(tmp_path / "b.mp4", 12)
    track.detect(first, out, [sys.executable, str(script), "pose"], every=1)
    assert len(json.loads((out / "poses.json").read_text(encoding="utf-8"))) == 20
    track.detect(second, out, [sys.executable, str(script), "box"], every=1)
    assert json.loads((out / "poses.json").read_text(encoding="utf-8")) == []
    data = {"fps": FPS, "duration_s": 12 / FPS, "lyrics": [], "ui_regions": [], "seams": [5 / FPS]}
    (out / "timeline.json").write_text(json.dumps(data), encoding="utf-8")
    (out / "gate.json").write_text(json.dumps({"timeline": "timeline.json", "poses": "poses.json"}), encoding="utf-8")
    row = next(row for row in checks.run(out / "gate.json")[0]["checks"] if row["check"] == "つなぎ目")
    assert row["status"] == "warn" and "骨格がなく" in row["problems"][0]["detail"]
    track.detect(second, tmp_path / "new", [sys.executable, str(script), "box"])       # 姿勢の無い推定器だけなら poses.json は作らない
    assert not (tmp_path / "new" / "poses.json").exists()


def test_results_of_two_videos_do_not_share_a_folder(tmp_path):
    script, out = tmp_path / "d.py", tmp_path / "out"
    script.write_text(BOXES, encoding="utf-8")
    first, second = write(tmp_path / "a.mp4", 20), write(tmp_path / "b.mp4", 12)
    track.track(first, out, 0.1, box(3))
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(PipelineError, match="別の動画"):            # 残る tracks.json は a.mp4 のもの
        track.detect(second, out, [sys.executable, str(script), "box"])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    track.detect(first, out, [sys.executable, str(script), "pose"])
    with pytest.raises(PipelineError, match="別の動画"):
        track.track(second, out, 0.1, box(3))
    track.track(first, out, 0.2, box(6))


def _uneven(path):
    """はじめの 30 コマは 1/30 秒おき、残りの 30 コマは 0.5 秒おき（平均は 4 fps ほど）。"""
    even = write(path.with_name("even.mp4"), 60)
    subprocess.run([media.ffmpeg(), "-y", "-loglevel", "error", "-i", str(even), "-vf", "setpts='if(lt(N,30),N,30+(N-30)*15)/30/TB'",
                    "-fps_mode", "vfr", "-crf", "10", "-video_track_timescale", "30000", str(path)], check=True)
    return path


def test_uneven_frames_get_the_times_at_which_they_are_shown(tmp_path):
    video, script = _uneven(tmp_path / "v.mp4"), tmp_path / "detector.py"
    script.write_text(DETECTOR, encoding="utf-8")
    result = track.track(video, tmp_path / "track", 0.5, box(15), end=1.0)
    assert result["tracked"] == 30 and json.loads((tmp_path / "track/track_report.json").read_text(encoding="utf-8"))["video"]["resampled"]
    points = json.loads((tmp_path / "track/tracks.json").read_text(encoding="utf-8"))["face"]
    assert max(math.dist(p[1:], (where(round(p[0] * 30))[0] + SIDE / 2, where(round(p[0] * 30))[1] + SIDE / 2)) for p in points) < 2.5
    track.detect(video, tmp_path / "detect", [sys.executable, str(script)], every=10)
    faces = [f for f in json.loads((tmp_path / "detect/faces.json").read_text(encoding="utf-8")) if f["role"] == "main"]
    assert faces[2]["start"] == pytest.approx(20 / 30, abs=1e-5) and faces[2]["box"] == pytest.approx(box(20), abs=0.06)
    late = next(f for f in faces if f["start"] == pytest.approx(4.0, abs=1e-5))                 # 1 + (n - 30) / 2 = 4 秒の n = 36
    assert late["box"] == pytest.approx(box(36), abs=0.06)


def test_a_failing_or_malformed_detector_is_an_error(tmp_path):
    video = write(tmp_path / "v.mp4", 4)
    bad = tmp_path / "bad.py"
    bad.write_text("import sys; sys.exit(3)", encoding="utf-8")
    with pytest.raises(PipelineError, match="終了コード 3"):
        track.detect(video, tmp_path / "o", [sys.executable, str(bad)])
    bad.write_text("import sys; open(sys.argv[2], 'w').write('{}')", encoding="utf-8")
    with pytest.raises(PipelineError, match="gate-detections"):
        track.detect(video, tmp_path / "o", [sys.executable, str(bad)])
    with pytest.raises(PipelineError, match="起動できません"):
        track.detect(video, tmp_path / "o", [str(tmp_path / "missing.exe")])


def test_bad_boxes_and_flat_areas_stop(tmp_path):
    video = write(tmp_path / "v.mp4", 4)
    for bad in ([0.5, 0.1, 0.4, 0.2], [0.0, 0.0, 0.01, 0.01], [-0.2, 0.0, 0.5, 0.5]):
        with pytest.raises(PipelineError):
            track.track(video, tmp_path / "o", 0.0, bad)
    flat = tmp_path / "flat.mp4"
    encode.write_video(flat, iter([np.full((H, W, 3), 90, np.uint8)] * 4), (W, H), FPS, 10, 4)
    with pytest.raises(PipelineError, match="1 色"):
        track.track(flat, tmp_path / "o", 0.0, [0.1, 0.1, 0.4, 0.4])
