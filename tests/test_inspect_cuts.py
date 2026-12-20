"""検出→同じ素材の検品とシート。合成のハードカットを使い、意図や画質は採点しない。"""
import numpy as np
import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline import encode, sheet
from mv_pipeline.inspection import cuts, init_config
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


def test_cuts_reject_nonuniform_pts(monkeypatch, pv):
    path, _ = pv
    monkeypatch.setattr(cuts.media, "video_packets", lambda _: (1, [(0, 10), (10, 10), (30, 10)]))
    with pytest.raises(PipelineError, match="一定 fps"):
        cuts.detect(path)

