"""検出→同じ素材の検品とシート。合成のハードカットを使い、意図や画質は採点しない。"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline import encode, media, sheet
from mv_pipeline.inspection import cuts, init_config, video
from mv_pipeline.io import PipelineError, atomic_json, read_json


@pytest.fixture(scope="module")
def pv(tmp_path_factory):
    folder = tmp_path_factory.mktemp("candidate")
    path = folder / "pv.mp4"
    # 15 秒 37 ショット。先頭・末尾と、等分にならない中央の丸めも見る。
    starts = [(i * 360) // 37 for i in range(38)]
    frames = (np.full((90, 160, 3), 210 if i % 2 else 30, np.uint8)
              for i in range(37) for _ in range(starts[i + 1] - starts[i]))
    encode.write_video(path, frames, (160, 90), 24, 18, 360)
    return path, starts


def test_cuts_into_sheet_and_inspect(pv, tmp_path):
    path, starts = pv
    report = tmp_path / "cuts.json"
    code, result, err = run_cli("inspect", "cuts", path, "--out", report)
    assert code == 0 and result["shots"] == 37, err
    data = read_json(report)
    for field, expected in {"width": 160, "height": 90, "fps": 24, "frames": 360, "pix_fmt": "yuv420p",
                            "matrix": "bt709", "primaries": "bt709", "transfer": "bt709", "range": "tv"}.items():
        assert result[field] == data["video"][field] == expected
    assert [item["frame"] for item in data["cuts"]] == starts[1:-1]
    assert [item["time_s"] for item in data["cuts"]] == [i / 24 for i in starts[1:-1]]
    centers = [(a + b) // 2 for a, b in zip(starts, starts[1:])]
    assert [s["center_s"] for s in data["shots"]] == [i / 24 for i in centers]
    code, result, err = run_cli("inspect", "init", path, "--out", tmp_path / "inspect", "--cuts", report)
    assert code == 0 and result["cuts_s"] == [round(i / 24, 6) for i in starts[1:-1]], err
    for name, value in (("detect", "auto"), ("reuse", report)):
        out = tmp_path / f"{name}.png"
        code, result, err = run_cli("sheet", path, "--cuts", value, "--guides", "--units", "px", "--out", out)
        assert code == 0 and result["cells"] == 37, err
        record = read_json(out.with_suffix(".json"))
        assert [c["frame"] for c in record["cells"]] == centers
        assert record["guides"]["units"] == "px"
    assert (tmp_path / "reuse.png").read_bytes() == (tmp_path / "detect.png").read_bytes()


def test_many_shot_centers_keep_their_frame_numbers_and_pixels(tmp_path):
    path = tmp_path / "source.mp4"
    starts = [i * 220 // 105 for i in range(106)]
    spans = list(zip(starts, starts[1:]))
    # 2〜3 コマのショット。中央の代わりに隣のコマを読んでも区別できるよう明度を少し変える。
    frames = (np.full((36, 64, 3), (190 if i % 2 else 18) + 12 * (j - a), np.uint8)
              for i, (a, b) in enumerate(spans) for j in range(a, b))
    encode.write_video(path, frames, (64, 36), 24, 12, 220)
    centers = [(a + b) // 2 for a, b in spans]
    info = video.describe(path)
    reference = dict(video.frames(path, None, info))
    grabbed = video.grab(path, centers, info)
    selected = list(video.selected_frames(path, centers, info))
    assert list(grabbed) == [index for index, _ in selected] == centers
    for index, image in selected:
        np.testing.assert_array_equal(grabbed[index], reference[index])
        np.testing.assert_array_equal(image, reference[index])

    report = tmp_path / "cuts.json"
    code, result, err = run_cli("inspect", "cuts", path, "--out", report)
    assert code == 0 and result["shots"] == 105, err
    for name, mode in (("centers", report), ("automatic", "auto")):
        out = tmp_path / f"{name}.png"
        code, result, err = run_cli("sheet", path, "--cuts", mode, "--guides", "--cell-width", "96", "--out", out)
        assert code == 0 and result["cells"] == 105, err
        assert [cell["frame"] for cell in read_json(out.with_suffix(".json"))["cells"]] == centers


@pytest.mark.parametrize("count", [80, 81])
def test_both_readers_bound_the_select_expression(pv, monkeypatch, count):
    path, _ = pv
    info = video.describe(path)
    reader = video._reader
    filters_used = []

    def record(path, filters, errors, **options):
        filters_used.append("select=" in filters)
        return reader(path, filters, errors, **options)

    monkeypatch.setattr(video, "_reader", record)
    assert len(video.grab(path, range(count), info)) == count
    assert len(list(video.selected_frames(path, range(count), info))) == count
    assert filters_used == [count == 80, count == 80]


def test_refinish_recipe_renders_the_cut_report_source(pv, tmp_path):
    pytest.importorskip("cv2")
    path, _ = pv
    recipe = Path(__file__).resolve().parents[1] / "docs/recipes/video-refinish.md"
    raw = json.loads(re.findall(r"```json\n(.*?)\n```", recipe.read_text(encoding="utf-8"), re.S)[0])
    source = tmp_path / raw["shots"][0]["video"]["path"]
    source.write_bytes(path.read_bytes())
    report = cuts.detect(source)
    raw["output"].update({field: report["video"][field] for field in ("width", "height", "fps")})
    raw["duration_s"] = report["shots"][-1]["end_s"]
    timeline = tmp_path / "timeline.json"
    atomic_json(timeline, raw)
    code, result, err = run_cli("fx", "timeline", "render", timeline, "--start", "5", "--duration", "1", "--quiet")
    assert code == 0 and result["technical_pass"], err
    assert result["interval"]["frames"] == 24 and not result["warnings"]
    assert read_json(result["timeline"])["cues"][0]["frame"] == 5  # 5.2 秒以降の最初のコマ、区間内で 0 始まり


def test_auto_shares_one_strict_full_scan(pv, tmp_path, monkeypatch):
    from mv_pipeline.fx import probe

    frames = cuts.video.frames
    calls = []

    def scan(path, size, info, **options):
        calls.append((size, options))
        yield from frames(path, size, info, **options)

    monkeypatch.setattr(cuts.video, "frames", scan)
    monkeypatch.setattr(probe, "decode", lambda *args: pytest.fail("redundant count-only decode"))
    result = sheet.build(pv[0], tmp_path / "sheet.png", cuts="auto", guides=True)
    assert calls == [((160, 90), {"strict": True})]
    record = read_json(result["json"])
    assert record["source"]["sha256"] == record["cuts"]["video"]["sha256"]
    assert record["cuts"]["video"]["matrix"] == "bt709"
    assert len(record["cells"]) == 37


def test_save_auto_report_matches_separate_commands(pv, tmp_path, monkeypatch, capsys):
    from mv_pipeline import cli
    from mv_pipeline.fx import probe

    monkeypatch.chdir(tmp_path)
    path = pv[0]
    report = "P/cuts.json"  # Windows でも --cuts で渡したときと同じ区切りを残す
    out = Path("P/centers.png")
    args = ["sheet", str(path), "--guides", "--out", str(out), "--cuts"]
    code, separate, err = run_cli("inspect", "cuts", path, "--out", report)
    assert code == 0, err
    code, sheet_info, err = run_cli(*args, report)
    assert code == 0, err
    files = [Path(report), out, out.with_suffix(".json")]
    expected = [p.read_bytes() for p in files]
    for p in files:
        p.unlink()
    monkeypatch.setattr(probe, "decode", lambda *args: pytest.fail("redundant count-only decode"))
    both = [*args, "auto", "--cuts-out", report, "--brief"]
    assert cli.main(both) == 0
    text = capsys.readouterr().out
    assert all(s in text for s in ("centers.png", "cuts.json", "37 ショット", "160x90", "360 コマ", "24", "matrix=bt709"))
    assert [p.read_bytes() for p in files] == expected
    assert len(cuts.load(report, path)["shots"]) == 37
    code, response, err = run_cli("--response-json", *both)
    assert code == 0 and response["result"] == {**sheet_info, "cut_report": separate}, err
    assert [p.read_bytes() for p in files] == expected


def test_save_auto_rejects_conflicts_and_restores_all_outputs(pv, tmp_path, monkeypatch):
    from mv_pipeline import publish

    out = tmp_path / "centers.png"
    meta, report = out.with_suffix(".json"), tmp_path / "cuts.json"
    original = {path: path.name.encode() for path in (out, meta, report)}
    for path, data in original.items():
        path.write_bytes(data)
    for cuts_arg, dest in (("auto", meta), ("auto", tmp_path / "CENTERS.JSON"),
                           ("auto", tmp_path / "data.txt"), ("auto", tmp_path / "sub/cuts.json"),
                           (str(report), report), (None, report)):
        with pytest.raises(PipelineError, match="--cuts-out"):
            sheet.build(pv[0], out, cuts=cuts_arg, cuts_out=dest)
    for args in (("--out", out, "--with", pv[0]), ("--out", tmp_path / "rows.mp4")):
        code, _, err = run_cli("sheet", pv[0], "--cuts-out", report, *args)
        assert code != 0 and "--cuts" in err
    replace = publish.os.replace

    def fail_last(src, dst):
        if Path(dst) == meta:
            raise OSError("cannot publish sheet record")
        replace(src, dst)

    monkeypatch.setattr(publish.os, "replace", fail_last)
    with pytest.raises(OSError, match="cannot publish"):
        sheet.build(pv[0], out, cuts="auto", cuts_out=report)
    assert {p: p.read_bytes() for p in original} == original


def test_cut_metadata_uses_decoded_size_and_exact_rate_and_old_reports_still_load(pv, tmp_path, monkeypatch):
    path, _ = pv
    rate = 24000 / 1001
    monkeypatch.setattr(media, "constant_frame_rate", lambda path: (360, rate))
    monkeypatch.setattr(cuts.video, "frames", lambda *a, **kw: ((i, np.zeros((2, 2, 3), np.uint8)) for i in range(360)))
    data = cuts.detect(path, info={"width": 720, "height": 1280, "fps": 23.98, "matrix": "smpte170m"})
    info = data["video"]
    assert (info["width"], info["height"]) == (720, 1280)
    assert data["method"]["size"] != [720, 1280]
    assert info["matrix"] == "smpte170m" and info["transfer"] is None
    assert info["fps"] == rate and data["shots"][-1]["end_s"] == 360 / rate
    data["video"] = {key: info[key] for key in ("name", "sha256", "frames", "fps")}
    report = tmp_path / "old.json"
    atomic_json(report, data)
    assert cuts.load(report, path) == data


def test_cuts_guard_inputs_and_grid(pv, tmp_path):
    path, _ = pv
    data = cuts.detect(path, threshold=1)
    assert not data["cuts"] and data["shots"][0]["center_frame"] == 180
    report = tmp_path / "cuts.json"
    atomic_json(report, data)
    assert init_config.create(path, tmp_path, cuts=report)["cuts_s"] == []
    with pytest.raises(PipelineError, match="入力と出力"):
        sheet.build(path, report.with_suffix(".png"), cuts=report)
    with pytest.raises(PipelineError, match="--cuts"):
        sheet.build(path, tmp_path / "s.png", cuts=report, at=[0])
    data["shots"][0]["center_frame"] = 360
    atomic_json(report, data)
    with pytest.raises(PipelineError, match="中央"):
        sheet.build(path, tmp_path / "s.png", cuts=report)
    data["video"]["sha256"] = "0" * 64
    atomic_json(report, data)
    with pytest.raises(PipelineError, match="SHA-256"):
        init_config.create(path, tmp_path, cuts=report)
    for args in ({"threshold": 0}, {"threshold": float("nan")}, {"threshold": 1.1}, {"min_frames": 0}):
        with pytest.raises(PipelineError):
            cuts.detect(path, **args)


def test_grid_after_crop_and_resize(tmp_path):
    seq = tmp_path / "seq"
    seq.mkdir()
    Image.new("RGB", (1000, 500), "black").save(seq / "0.png")
    for units, crop in [("px", [100, 0, 900, 500]), ("norm", [.1, 0, .9, 1])]:
        out = tmp_path / f"{units}.png"
        sheet.build(seq, out, at=[0], columns=1, fps=24, guides=True, crop=crop, units=units, cell_width=400)
        with Image.open(out) as image:
            # x=200/1000 maps to (200-100)/800*400, not 0.2*400.
            assert image.getpixel((50, image.height - 10))[2] > 100
            assert image.getpixel((80, image.height - 10)) == (0, 0, 0)
    assert (tmp_path / "px.png").read_bytes() != (tmp_path / "norm.png").read_bytes()


def test_fractional_cuts_and_manual_frames_share_the_same_clock(tmp_path):
    path = tmp_path / "fractional.mp4"
    frames = (np.full((36, 64, 3), 255 if i >= 7 else 0, np.uint8) for i in range(13))
    encode.write_video(path, frames, (64, 36), 23.976, 18, 13)
    out = tmp_path / "cuts.json"
    cuts.run(path, out)
    config, info = init_config.build(path, tmp_path, cuts=out, cut_frames="7")
    assert info["fps"] == pytest.approx(23.976)
    assert config["clips"][0]["cues"]["cuts"] == [round(7 / info["fps"], 6)]


def test_rotation_is_applied_before_guides_and_detection(pv, tmp_path):
    path, _ = pv
    rotated = tmp_path / "portrait.mp4"
    subprocess.run([media.ffmpeg(), "-v", "error", "-display_rotation", "90", "-i", str(path),
                    "-c", "copy", str(rotated)], check=True)
    report = cuts.detect(rotated)
    assert report["method"]["size"] == [90, 160] and len(report["shots"]) == 37
    assert [report["video"][axis] for axis in ("width", "height")] == [90, 160]
    assert sheet.describe_source(rotated)["size"] == [90, 160]
    result = sheet.build(rotated, tmp_path / "sheet.png", at=[.2], units="px", guides=True, crop=[0, 100, 90, 160])
    assert read_json(result["json"])["cells"][0]["crop"] == [0, 100, 90, 160]


def test_cuts_reject_nonuniform_pts(monkeypatch, pv):
    path, _ = pv
    monkeypatch.setattr(cuts.media, "video_packets", lambda _: (1, [(0, 10), (10, 10), (30, 10)]))
    with pytest.raises(PipelineError, match="一定 fps"):
        cuts.detect(path)
