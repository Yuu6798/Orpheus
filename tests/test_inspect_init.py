"""`mv inspect init`: 自分の動画から検品の設定（inspect/0.1）を書く。合成の動画だけで確かめる（実作品の素材は使わない）。

書く・読むのは cv2 なしで動く（動画の大きさ・fps・尺は ffmpeg で読む）。check まで通すテストだけ cv2（fx extra）が要る。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from fx_synth import run_cli  # noqa: E402

from mv_pipeline import encode  # noqa: E402
from mv_pipeline.inspection import config as inspect_config  # noqa: E402
from mv_pipeline.inspection import init_config  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402
from orpheus_catalog import docs_reader  # noqa: E402
from orpheus_catalog.capability_catalog import build_catalog, get_item  # noqa: E402
from orpheus_catalog.capability_workflows import WORKFLOWS  # noqa: E402

W, H, FPS, N, CUT = 160, 90, 24, 48, 24       # 2 秒・24 コマ目（1.0 秒）で別の絵に切り替わる


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """24 コマ目でカットする合成の動画（前半は右へ流れる縞、後半は下へ流れる縞）。"""
    folder = tmp_path_factory.mktemp("media")
    yy, xx = np.mgrid[0:H, 0:W]
    frames = []
    for i in range(N):
        image = np.zeros((H, W, 3), np.uint8)
        if i < CUT:
            image[..., 0] = (xx * 3 + 4 * i) % 256
            image[..., 1] = 80
            image[..., 2] = (yy * 2) % 256
        else:
            image[..., 0] = 30
            image[..., 1] = (yy * 3 + 4 * i) % 256
            image[..., 2] = (xx * 2) % 256
        frames.append(image)
    path = folder / "clip.mp4"
    encode.write_video(path, iter(frames), (W, H), FPS, 16, N)
    return path


@pytest.fixture
def sheet(tmp_path):
    path = tmp_path / "sheets" / "front.png"
    path.parent.mkdir()
    Image.new("RGBA", (40, 80), (200, 40, 60, 255)).save(path)
    return path


def test_init_writes_a_config_that_check_reads(clip, tmp_path):
    out = tmp_path / "work" / "inspect"
    code, summary, err = run_cli("inspect", "init", clip, "--out", out, "--cuts", "1.5", "--cut-frames", f"{CUT}")
    assert code == 0, err
    raw = json.loads((out / "inspect.json").read_text(encoding="utf-8"))
    assert raw["schema_version"] == "inspect/0.1" and raw["foreground"] == "none"
    clip_entry = raw["clips"][0]
    assert not Path(clip_entry["path"]).is_absolute() and (out / clip_entry["path"]).resolve() == clip.resolve()
    assert clip_entry["cues"] == {"cuts": [CUT / FPS, 1.5]}                    # コマ番号 ÷ fps の秒と秒を、昇順にまとめる
    assert raw["x_init"]["video"] == {"kind": "video", "width": W, "height": H, "fps": FPS, "seconds": N / FPS}
    loaded = inspect_config.load(out / "inspect.json")                         # check と同じ読み方で読める
    assert loaded.clips[0]["cues"]["cuts"] == [1.0, 1.5] and loaded.clips[0]["id"] == "clip"
    assert summary["status"] == "written" and summary["cuts_s"] == [1.0, 1.5] and summary["foreground"] == "none"
    assert summary["checks"] == ["continuity", "motion", "shape", "costume"]
    assert any("未実施" in note for note in summary["notes"])                    # 切り抜きが無いので見ない検査を言う
    assert summary["next"] == f"uv run mv inspect check {(out / 'inspect.json').as_posix()} --brief"


def test_init_keeps_a_hand_edited_config_unless_forced(clip, tmp_path):
    out = tmp_path / "inspect"
    assert run_cli("inspect", "init", clip, "--out", out, "--cuts", "1.0")[0] == 0
    code, summary, _ = run_cli("inspect", "init", clip, "--out", out, "--cuts", "1.0")
    assert code == 0 and summary["status"] == "unchanged"
    path = out / "inspect.json"
    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["thresholds"] = {"jump_min": 0.08}                                    # 手で足したしきい値
    path.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
    code, _, err = run_cli("inspect", "init", clip, "--out", out, "--cuts", "1.0")
    assert code == 1 and "--force" in err
    assert json.loads(path.read_text(encoding="utf-8"))["thresholds"] == {"jump_min": 0.08}   # 止まったときは書き換えない
    code, summary, _ = run_cli("inspect", "init", clip, "--out", out, "--cuts", "1.0", "--force")
    assert code == 0 and summary["status"] == "overwritten" and "thresholds" not in json.loads(path.read_text(encoding="utf-8"))


def test_init_writes_the_cutout_sheets_window_and_checks(clip, sheet, tmp_path):
    out = tmp_path / "inspect"
    code, summary, err = run_cli("inspect", "init", clip, "--out", out, "--key", "green", "--reference", f"{sheet}@front",
                                 "--frames", "6,40", "--id", "cut_01", "--checks", "continuity,costume")
    assert code == 0, err
    raw = json.loads((out / "inspect.json").read_text(encoding="utf-8"))
    assert raw["foreground"] == {"key": {"color": [0, 255, 0]}}
    assert raw["reference"] == [{"path": "../sheets/front.png", "view": "front"}]
    assert raw["clips"][0]["frames"] == [6, 40] and raw["clips"][0]["id"] == "cut_01" and "cues" not in raw["clips"][0]
    assert raw["checks"] == ["continuity", "costume"]
    assert summary["foreground"] == "key" and summary["reference"] == ["../sheets/front.png@front"] and summary["notes"] == []
    code, summary, err = run_cli("inspect", "init", clip, "--out", tmp_path / "box", "--box", "0.2,0.1,0.8,0.95",
                                 "--reference", sheet)
    assert code == 0, err
    raw = json.loads((tmp_path / "box" / "inspect.json").read_text(encoding="utf-8"))
    assert raw["foreground"] == {"box": [0.2, 0.1, 0.8, 0.95]} and raw["reference"] == [{"path": "../sheets/front.png"}]


def test_a_sheet_whose_file_name_has_an_at_sign_is_read_whole(clip, tmp_path):
    path = tmp_path / "sheet@back.png"
    Image.new("RGB", (20, 20), (10, 10, 10)).save(path)
    raw, _ = init_config.build(clip, tmp_path / "inspect", references=[str(path)])
    assert raw["reference"] == [{"path": "../sheet@back.png"}]                   # ファイルがあれば @ の後ろを向きと読まない


@pytest.mark.parametrize("options, message", [
    ({"cuts": "2.5"}, "尺"),                                                    # 2 秒の動画の 2.5 秒
    ({"cut_frames": "0"}, "最初のコマ"),
    ({"cuts": "0"}, "0 秒より後"),
    ({"cuts": "1,a"}, "カンマ"),
    ({"frames": "10,5"}, "START < END"),
    ({"key": "green", "box": "0,0,1,1"}, "どちらか 1 つ"),
    ({"key": "0,300,0"}, "0〜255"),
    ({"box": "0.5,0,0.4,1"}, "x0 < x1"),
    ({"checks": "continuity,colour"}, "--checks"),
    ({"clip_id": "カット1"}, "--id"),
    ({"references": ["missing.png"]}, "設定画が見つかりません"),
])
def test_init_stops_on_inputs_it_cannot_write(clip, tmp_path, options, message):
    with pytest.raises(PipelineError, match=message):
        init_config.create(clip, tmp_path / "inspect", **options)
    assert not (tmp_path / "inspect" / "inspect.json").exists()


def test_a_still_image_gets_a_config_without_cuts(tmp_path, sheet):
    code, summary, err = run_cli("inspect", "init", sheet, "--out", tmp_path / "inspect")
    assert code == 0, err
    assert summary["video"]["kind"] == "image" and summary["cuts_s"] == []
    with pytest.raises(PipelineError, match="動画のときだけ"):
        init_config.create(sheet, tmp_path / "other", cuts="1.0")


def test_brief_is_a_few_lines_that_end_with_the_next_command(clip, tmp_path):
    out = tmp_path / "inspect"
    import contextlib
    import io

    from mv_pipeline import cli
    text = io.StringIO()
    with contextlib.redirect_stdout(text), contextlib.redirect_stderr(io.StringIO()):
        assert cli.main(["inspect", "init", str(clip), "--out", str(out), "--cut-frames", str(CUT), "--brief"]) == 0
    lines = text.getvalue().strip().splitlines()
    assert lines[0].startswith("inspect init: written ") and lines[1].startswith(f"  clip clip ({W}x{H} {FPS}fps 2s) cuts 1 cutout none")
    assert lines[-1] == f"  next: uv run mv inspect check {(out / 'inspect.json').as_posix()} --brief" and len(lines) == 4
    text.getvalue().encode("cp932")                                              # stdout が cp932 でも書ける字だけ


def test_init_then_check_writes_the_cut_beside_the_event_it_meets(clip, tmp_path):
    pytest.importorskip("cv2")
    out = tmp_path / "inspect"
    assert run_cli("inspect", "init", clip, "--out", out, "--cut-frames", f"{CUT}")[0] == 0
    code, _, err = run_cli("inspect", "check", out / "inspect.json", "--quiet")
    assert code == 0, err
    report = json.loads((out / "inspect_report" / "inspect_report.json").read_text(encoding="utf-8"))
    at_cut = [e for e in report["events"] if e["frames"][0] <= CUT <= e["frames"][1]]
    assert at_cut and all(any(c["kind"] == "cut" for c in e["cues"]) for e in at_cut)   # カットの出来事も消さずに、カットを書き添える


def test_the_catalog_lists_init_without_the_fx_extra_and_points_to_the_settings_section():
    catalog = build_catalog()
    item = get_item(catalog, "mv.inspect.init")
    assert item["requires"]["tools"] == ["ffmpeg"] and item["requires"]["external_process"]["mode"] == "always"
    assert item["requires"]["network"]["mode"] == "never" and item["availability"]["available"] is True
    steps = next(w for w in WORKFLOWS if w["id"] == "workflow.inspect_and_repair")["steps"]
    assert steps[0] == {"capability": "mv.inspect.init", "purpose": steps[0]["purpose"], "required": False}
    for item_id in ("mv.inspect.init", "mv.inspect.check"):
        headings = [s["heading"] for s in docs_reader.excerpt_for_item(get_item(catalog, item_id))["sections"]]
        assert "設定（inspect/0.1）" in headings, (item_id, headings)


def test_init_imports_a_rendered_timeline_and_records_its_hash(clip, tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.inspection import run
    from mv_pipeline.io import sha256
    timeline = tmp_path / "timeline.json"
    timeline.write_text(json.dumps({"schema_version": "dance-timeline/0.1", "fps": FPS, "size": [W, H], "duration_s": 4,
        "interval": {"start": 2, "duration": 2, "frames": N}, "lyrics": [], "ui_regions": [],
        "seam_info": [{"t": 3, "from": 0, "to": 1, "kind": "cut", "beat_exempt": False}],
        "x_inspect_stills": [[2.25, 2.75]]}), encoding="utf-8")
    out = tmp_path / "inspect"
    code, summary, err = run_cli("inspect", "init", clip, "--out", out, "--timeline", timeline)
    assert code == 0, err
    assert summary["cuts_s"] == [1] and summary["timeline"] == "../timeline.json"
    loaded = inspect_config.load(out / "inspect.json")
    assert loaded.clips[0]["cues"]["stills"] == [[0.25, 0.75]]
    result, _ = run.run(out / "inspect.json")
    assert {"role": "cues_timeline", "path": "../timeline.json", "sha256": sha256(timeline)} in result["run"]["inputs"]


def test_init_does_not_write_when_timeline_is_a_source_spec(clip, tmp_path):
    timeline = tmp_path / "timeline.json"
    timeline.write_text('{"schema_version":"fx-timeline/0.2"}', encoding="utf-8")
    with pytest.raises(PipelineError, match="描画記録"):
        init_config.create(clip, tmp_path / "inspect", timeline=timeline)
    assert not (tmp_path / "inspect" / "inspect.json").exists()


def test_init_and_check_accept_fractional_fps_without_relaxing_frame_count(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.inspection import run

    fps, count = 24000 / 1001, 24
    clip = tmp_path / "fractional.mp4"
    encode.write_video(clip, (np.full((H, W, 3), 20 + i, np.uint8) for i in range(count)), (W, H), fps, 16, count)
    timeline = tmp_path / "timeline.json"
    record = {"schema_version": "dance-timeline/0.1", "fps": fps, "size": [W, H], "duration_s": count / fps,
              "interval": {"start": 0, "duration": count / fps, "frames": count}, "lyrics": [], "ui_regions": []}
    timeline.write_text(json.dumps(record), encoding="utf-8")
    out = tmp_path / "inspect"
    summary = init_config.create(clip, out, timeline=timeline)
    assert summary["video"]["fps"] == pytest.approx(fps, rel=2e-3)  # ffmpeg prints 23.98 for this rate.
    result, _ = run.run(out / "inspect.json")
    assert result["clips"][0]["frames_total"] == count

    # Accepting the rounded rate must not accept a truncated video or replace the last good report.
    report_path = out / "inspect_report" / "inspect_report.json"
    previous = report_path.read_bytes()
    record["interval"]["frames"] = count + 1
    timeline.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(PipelineError, match="コマ数"):
        run.run(out / "inspect.json")
    assert report_path.read_bytes() == previous
