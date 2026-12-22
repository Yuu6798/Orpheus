"""顔の見切れ（`mv gate faces` と `mv gate check` の "face_cut"）。素材はすべて合成（左右で色の違う横長の画像と、横に動く縦の窓）。

縦 90×160 の出力に、横 320×180 の元画像を frame: source・zoom 1 で写す。窓の幅は元画像の高さいっぱいの 9:16 = 0.31640625（正規化座標）で、
中心を 0.5 から 0.2 へ等速で動かすと、x 0.45〜0.55 の枠は右の辺から画面の外へ出ていき、最後は全部外になる。
"""
import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mv_pipeline.gate import checks  # noqa: E402
from mv_pipeline.gate import faces as gatefaces  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402

WINDOW = 180 * 9 / 16 / 320          # zoom 1 の窓の幅（元画像の正規化座標）
FACE = [0.45, 0.3, 0.55, 0.6]
FPS, DURATION = 12, 1.0


def scene(tmp_path, pan_to=0.2, extra_faces=None):
    image = np.zeros((180, 320, 3), np.uint8)
    image[:, :160] = (200, 30, 30)
    image[:, 160:] = (30, 30, 200)
    cv2.imencode(".png", image)[1].tofile(str(tmp_path / "base.png"))
    spec = {"schema_version": "fx-shot/0.3", "output": {"width": 90, "height": 160, "fps": FPS}, "duration_s": DURATION,
            "assets": {"base": "base.png"},
            "camera": {"keys": [{"t": 0, "zoom": 1.0, "center": [0.5, 0.5]}, {"t": DURATION, "zoom": 1.0, "center": [pan_to, 0.5]}],
                       "frame": "source"},
            "faces": [{"box": FACE}] + (extra_faces or [])}
    (tmp_path / "a.json").write_text(json.dumps(spec), encoding="utf-8")
    timeline = {"schema_version": "fx-timeline/0.2", "output": {"width": 90, "height": 160, "fps": FPS}, "duration_s": DURATION,
                "shots": [{"spec": "a.json", "start": 0}]}
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps(timeline), encoding="utf-8")
    return path


def expected_visible(t, pan_to=0.2, box=FACE):
    """窓の中心を等速で動かしたときの、枠の横の幅のうち窓に入っている割合（縦は全部入る）。"""
    center = 0.5 + (pan_to - 0.5) * t / DURATION
    left, right = center - WINDOW / 2, center + WINDOW / 2
    return max(0.0, min(box[2], right) - max(box[0], left)) / (box[2] - box[0])


def test_projection_counts_frames_where_the_face_leaves_the_frame(tmp_path):
    path = scene(tmp_path)
    timeline, interval, frames = gatefaces.project(path)
    assert interval == (0.0, 1.0, FPS, 12) and len(frames) == 12
    records = gatefaces.faces_records(frames, FPS)
    assert len(records) == 12 and all(r["role"] == "main" and r["estimated"] is True for r in records)
    got = [r["visible"] for r in records]
    want = [expected_visible(i / FPS) for i in range(12)]
    assert max(abs(a - b) for a, b in zip(got, want)) < 0.005           # 写し方の画素の端の扱いの差まで
    assert got[0] == 1.0 and all(a >= b for a, b in zip(got, got[1:]))   # 離れていくほど減る
    gone = [r for r in records if r["visible"] == 0]
    assert gone and all(r["box"][0] == r["box"][2] for r in gone)     # 全部外の枠は面積 0 の箱で残す（字とは交わらない）
    rep = gatefaces.report(timeline, interval, frames)
    row = rep["shots"][0]
    assert rep["frames_with_cut"] == sum(v < 1 - 1e-6 for v in got) == row["cut_frames"]
    assert row["min_visible"] == 0 and row["sides"] == ["right"] and row["first_cut_t"] == pytest.approx(min(
        i / FPS for i, v in enumerate(got) if v < 1 - 1e-6))
    gate_row = checks.check_face_cut({"fps": FPS, "duration_s": 1.0}, records, checks.face_cut_settings({}, "x"))
    assert f"切れたコマ {rep['frames_with_cut']}（" in gate_row["summary"]   # 報告と mv gate check が同じコマを数える


def test_faces_match_the_render_for_the_boxes_inside_the_frame(tmp_path):
    from mv_pipeline.fx import sequence
    path = scene(tmp_path, pan_to=0.45)
    summary = sequence.render_run(path, quiet=True)
    rendered = json.loads(Path(summary["faces"]).read_text(encoding="utf-8"))
    result = gatefaces.write(path, tmp_path / "gf")
    mine = json.loads((tmp_path / "gf" / "faces.json").read_text(encoding="utf-8"))
    assert [{k: v for k, v in r.items() if k != "visible"} for r in mine if r["visible"] > 0] == rendered
    assert result["frames"] == 12 and result["boxes"] == 12 and result["frames_with_cut"] == 0 and result["cut_shots"] == []


def test_min_visible_and_extra_boxes(tmp_path):
    path = scene(tmp_path, pan_to=0.35)
    extra = tmp_path / "boxes.json"
    extra.write_text(json.dumps({"schema_version": "gate-boxes/0.1", "boxes": [
        {"shot": "a.json", "box": [0.40, 0.7, 0.44, 0.8], "label": "手"},
        {"shot": 0, "box": [0.50, 0.1, 0.52, 0.2], "role": "main", "estimated": False}]}), encoding="utf-8")
    timeline, interval, frames = gatefaces.project(path, extra_path=extra)
    records = gatefaces.faces_records(frames, FPS)
    assert len(records) == 36 and sum(r.get("label") == "手" for r in records) == 12
    hands = [r for r in records if r.get("label") == "手"]
    assert all(r["role"] == "other" and r["estimated"] is True for r in hands)
    strict = gatefaces.report(timeline, interval, frames, 1.0)
    loose = gatefaces.report(timeline, interval, frames, 0.5)
    assert strict["frames_with_cut"] > loose["frames_with_cut"] >= 0
    with_other = gatefaces.report(timeline, interval, frames, 1.0, roles=("main", "other"))
    assert with_other["frames_with_cut"] >= strict["frames_with_cut"]
    bad = tmp_path / "bad.json"
    for boxes, message in (([{"shot": "z.json", "box": [0, 0, 1, 1]}], "ショットにありません"),
                           ([{"shot": 3, "box": [0, 0, 1, 1]}], "番号"),
                           ([{"shot": 0, "box": [0.5, 0, 0.4, 1]}], "x0 < x1"),
                           ([{"shot": 0, "box": [0, 0, 1, 1], "role": "hand"}], "role"),
                           ([{"shot": 0, "box": [0, 0, 1, 1], "colour": 1}], "知らない鍵")):
        bad.write_text(json.dumps({"schema_version": "gate-boxes/0.1", "boxes": boxes}), encoding="utf-8")
        with pytest.raises(PipelineError, match=message):
            gatefaces.project(path, extra_path=bad)
    bad.write_text(json.dumps({"boxes": []}), encoding="utf-8")
    with pytest.raises(PipelineError, match="gate-boxes/0.1"):
        gatefaces.project(path, extra_path=bad)
    with pytest.raises(PipelineError, match="min-visible"):
        gatefaces.write(path, tmp_path / "x", min_visible=0)
    with pytest.raises(PipelineError, match="収まりません"):
        gatefaces.project(path, start=0.5, duration=1.0)


def test_gate_check_face_cut_row(tmp_path):
    record = {"fps": 12, "duration_s": 1.0}
    faces = [{"start": i / 12, "end": (i + 1) / 12, "box": [0.1, 0.1, 0.2, 0.2], "role": "main", "estimated": True,
              "visible": 1.0 if i < 4 else 0.5} for i in range(12)]
    faces += [{"start": i / 12, "end": (i + 1) / 12, "box": [0.5, 0.5, 0.6, 0.6], "role": "other", "estimated": True,
               "visible": 0.2, "label": "手"} for i in range(12)]
    settings = checks.face_cut_settings({}, "x")
    row = checks.check_face_cut(record, faces, settings)
    assert row["status"] == "warn" and "切れたコマ 8" in row["summary"] and len(row["problems"]) == 1
    assert row["problems"][0]["t"] == pytest.approx(4 / 12) and "8 コマ" in row["problems"][0]["detail"] and "0.50" in row["problems"][0]["detail"]
    both = checks.check_face_cut(record, faces, checks.face_cut_settings({"roles": ["main", "other"]}, "x"))
    assert [p["text"] for p in both["problems"]] == ["手", "主役の顔"]
    assert checks.check_face_cut(record, faces, checks.face_cut_settings({"min_visible": 0.4}, "x"))["status"] == "pass"
    windowed = checks.check_face_cut({"fps": 12, "duration_s": 1.0, "interval": {"start": 0.0, "duration": 4 / 12}}, faces, settings)
    assert windowed["status"] == "pass"                                    # 描いた区間の外の枠は見ない
    assert checks.check_face_cut(record, [{k: v for k, v in f.items() if k != "visible"} for f in faces], settings)["status"] == "skip"
    assert checks.check_face_cut(record, None, settings)["status"] == "skip"
    for value, message in (([], "辞書"), ({"min_visible": 0}, "min_visible"), ({"roles": ["hand"]}, "roles"), ({"x": 1}, "知らない鍵")):
        with pytest.raises(PipelineError, match=message):
            checks.face_cut_settings(value, "x")


def test_gate_run_adds_the_row_only_when_configured(tmp_path):
    from mv_pipeline.fx import sequence
    path = scene(tmp_path)
    summary = sequence.render_run(path, quiet=True)
    gatefaces.write(path, tmp_path / "gf")
    base = {"timeline": str(next((tmp_path / "fx_runs").glob("*/timeline.json"))), "faces": str(tmp_path / "gf" / "faces.json")}
    config = tmp_path / "gate.json"
    config.write_text(json.dumps(base), encoding="utf-8")
    plain, _ = checks.run(config, tmp_path / "r1")
    assert checks.FACE_CUT_CHECK not in [c["check"] for c in plain["checks"]] and "face_cut" not in plain
    config.write_text(json.dumps({**base, "video": summary["video"], "face_cut": {"min_visible": 0.9}}), encoding="utf-8")
    report, out = checks.run(config, tmp_path / "r2")
    row = next(c for c in report["checks"] if c["check"] == checks.FACE_CUT_CHECK)
    assert row["status"] == "warn" and report["face_cut"] == {"min_visible": 0.9, "roles": ["main"]}
    assert row["problems"][0].get("still")                                 # 問題のコマの静止画（video から）
    assert (out / "gate_report.md").read_text(encoding="utf-8").count(checks.FACE_CUT_CHECK) >= 2


def test_cli_gate_faces(tmp_path):
    import contextlib
    import io

    from mv_pipeline import cli
    path = scene(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(["gate", "faces", str(path), "--out", str(tmp_path / "gf"), "--start", "0.25", "--duration", "0.5",
                         "--min-visible", "0.95"])
    result = json.loads(out.getvalue())
    assert code == 0 and result["frames"] == 6 and result["min_visible"] == 0.95
    rep = json.loads((tmp_path / "gf" / "faces_report.json").read_text(encoding="utf-8"))
    assert rep["schema_version"] == "gate-faces-report/0.1" and rep["interval"]["start"] == 0.25 and rep["faces"] == "faces.json"


def _make_png(path, width, height):
    image = np.zeros((height, width, 3), np.uint8)
    image[:, : width // 2] = (180, 40, 40)
    image[:, width // 2 :] = (40, 40, 180)
    cv2.imencode(".png", image)[1].tofile(str(path))
    return path.name


def _make_video(path, width, height, rotation=None):
    import subprocess

    from mv_pipeline import media

    ff = str(media.ffmpeg())
    plain = path.with_name(f"plain_{path.name}")
    subprocess.run(
        [ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"testsrc2=size={width}x{height}:rate={FPS}",
         "-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(plain)],
        check=True,
    )
    if rotation is None:
        plain.replace(path)
    else:
        subprocess.run(
            [ff, "-hide_banner", "-loglevel", "error", "-y",
             "-display_rotation", str(rotation), "-i", str(plain), "-c", "copy", str(path)],
            check=True,
        )
        plain.unlink(missing_ok=True)
    return path.name


@pytest.mark.parametrize("case", [
    "spec_cover",
    "spec_source",
    "spec_source_plate_full",
    "spec_clamp",
    "spec_punch",
    "spec_pulse",
    "video_cover",
    "video_source",
    "video_rot90_source",
    "video_rot90_cover",
    "video_xfade_tail",
])
def test_gate_camera_path_matches_render_context_exactly(tmp_path, case):
    """_shot_camera_path の経路が描画の Context.shot(i).path と複数時刻の screen_box で厳密一致する。"""
    from mv_pipeline.fx import camera, sequence

    out = {"width": 90, "height": 160, "fps": FPS}
    keys = [{"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5]}, {"t": 1.0, "zoom": 1.3, "center": [0.35, 0.45]}]
    timeline_data = {"schema_version": "fx-timeline/0.2", "output": out, "duration_s": 1.0, "shots": []}
    probe_times_by_shot = {0: [0.0, 0.25, 0.5, 0.75, 1.0]}

    def write_spec(name, img_size, cam_cfg, duration=1.0):
        img = _make_png(tmp_path / f"{name}.png", *img_size)
        spec = {
            "schema_version": "fx-shot/0.3",
            "output": out,
            "duration_s": duration,
            "assets": {"base": img},
            "camera": cam_cfg,
            "faces": [{"box": FACE, "role": "main", "estimated": False}],
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(spec), encoding="utf-8")
        return f"{name}.json"

    if case == "spec_cover":
        sp = write_spec("s_cov", (320, 180), {"keys": keys})
        timeline_data["shots"] = [{"spec": sp, "start": 0.0}]
    elif case == "spec_source":
        sp = write_spec("s_src", (643, 361), {"keys": keys, "frame": "source"})
        timeline_data["shots"] = [{"spec": sp, "start": 0.0}]
    elif case == "spec_source_plate_full":
        # 1000x700 -> 90x160 では cover=160/700, 1000*cover=228.571... で縮小時の板幅が整数にならない
        sp = write_spec("s_full", (1000, 700), {"keys": keys, "frame": "source", "plate": "full"})
        timeline_data["shots"] = [{"spec": sp, "start": 0.0}]
    elif case == "spec_clamp":
        clamp_keys = [{"t": 0.0, "zoom": 1.0, "center": [0.05, 0.1]}, {"t": 1.0, "zoom": 1.2, "center": [0.95, 0.9]}]
        sp = write_spec("s_clamp", (643, 361), {"keys": clamp_keys, "frame": "source", "clamp": True})
        timeline_data["shots"] = [{"spec": sp, "start": 0.0}]
    elif case == "spec_punch":
        sp = write_spec("s_punch", (643, 361), {
            "keys": keys, "frame": "source", "punch": {"amount": 0.15, "duration_s": 0.4},
        })
        timeline_data["shots"] = [{"spec": sp, "start": 0.0}]
        probe_times_by_shot[0] = [0.0, 0.1, 0.25, 0.4, 0.75, 1.0]
    elif case == "spec_pulse":
        sp = write_spec("s_pulse", (643, 361), {"keys": keys, "frame": "source"})
        timeline_data["beats"] = {"bpm": 120.0, "offset_s": 0.0, "count": 4}
        timeline_data["pulse"] = {"amount": 0.08, "decay": 9.0}
        timeline_data["shots"] = [{"spec": sp, "start": 0.0}]
        probe_times_by_shot[0] = [0.0, 0.1, 0.5, 0.6, 0.9]
    elif case == "video_cover":
        clip = _make_video(tmp_path / "v_cov.mp4", 320, 180)
        timeline_data["shots"] = [{"video": {"path": clip}, "start": 0.0, "camera": {"keys": keys}, "faces": [{"box": FACE}]}]
    elif case == "video_source":
        clip = _make_video(tmp_path / "v_src.mp4", 320, 180)
        timeline_data["shots"] = [{"video": {"path": clip}, "start": 0.0, "camera": {"keys": keys, "frame": "source"}, "faces": [{"box": FACE}]}]
    elif case == "video_rot90_source":
        clip = _make_video(tmp_path / "v_rot90_s.mp4", 320, 180, rotation=90)
        timeline_data["shots"] = [{"video": {"path": clip}, "start": 0.0, "camera": {"keys": keys, "frame": "source"}, "faces": [{"box": FACE}]}]
    elif case == "video_rot90_cover":
        clip = _make_video(tmp_path / "v_rot90_c.mp4", 320, 180, rotation=90)
        timeline_data["shots"] = [{"video": {"path": clip}, "start": 0.0, "camera": {"keys": keys}, "faces": [{"box": FACE}]}]
    elif case == "video_xfade_tail":
        clip = _make_video(tmp_path / "v_tail.mp4", 320, 180)
        tail_keys = [{"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5]}, {"t": 0.75, "zoom": 1.25, "center": [0.35, 0.45]}]
        sp = write_spec("s_after", (320, 180), {"keys": keys, "frame": "source"}, duration=0.5)
        timeline_data["shots"] = [
            {"video": {"path": clip}, "start": 0.0, "camera": {"keys": tail_keys, "frame": "source"}, "faces": [{"box": FACE}]},
            {"spec": sp, "start": 0.5, "transition_in": {"type": "xfade", "duration_s": 0.25}},
        ]
        probe_times_by_shot = {0: [0.0, 0.25, 0.5, 0.65, 0.75], 1: [0.0, 0.25, 0.5]}

    tl_path = tmp_path / "timeline.json"
    tl_path.write_text(json.dumps(timeline_data), encoding="utf-8")
    timeline = sequence.load_timeline(tl_path)
    size = sequence.output_size(timeline.data, 1.0)
    ctx = sequence.Context(timeline, 1.0, None)
    try:
        for i, times in probe_times_by_shot.items():
            gate_path = gatefaces._shot_camera_path(timeline, i, size)
            render_path = ctx.shot(i).path
            for t in times:
                assert camera.screen_box(gate_path, t, FACE) == camera.screen_box(render_path, t, FACE)
    finally:
        ctx.close()


@pytest.mark.parametrize("rotation", [None, 90])
def test_video_size_matches_source_reader(tmp_path, rotation):
    """video_size が回転メタデータ付きの動画を含め描画の読み手 Source と同じ寸法を返す。"""
    from mv_pipeline.dance.clips import Source, video_size

    clip = tmp_path / (f"rot_{rotation}.mp4" if rotation else "plain.mp4")
    _make_video(clip, 320, 180, rotation=rotation)
    src = Source(clip)
    try:
        assert video_size(clip) == (src.width, src.height)
    finally:
        src.close()
