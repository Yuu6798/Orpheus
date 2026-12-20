"""SDR の色変換、時刻と再利用。タグを書き換えただけの動画は赤の輝度が合わない。"""
import subprocess

import numpy as np
import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline import media
from mv_pipeline.fx import clipnorm, clipprep, probe
from mv_pipeline.io import PipelineError, atomic_json, read_json

pytest.importorskip("cv2")


def _source(path, *, vfr=False, untagged=False):
    filters = [r"select=not(eq(n\,5))"] if vfr else []
    if not untagged:
        filters.append("setparams=colorspace=smpte170m:color_primaries=bt709:color_trc=bt709:range=tv")
    change = ["-vf", ",".join(filters), "-fps_mode", "vfr"] if filters else []
    tags = [] if untagged else ["-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    subprocess.run([media.ffmpeg(), "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=red:s=160x90:r=30:d=1",
                    "-f", "lavfi", "-i", "sine=d=1", *change, "-c:v", "libx264", "-pix_fmt", "yuv420p", *tags,
                    "-c:a", "aac", str(path)], check=True)


def _luma(path):
    frame = subprocess.check_output([media.ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-frames:v", "1",
                                     "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
    return np.frombuffer(frame, dtype=np.uint8, count=160 * 90).mean()


def _plan(tmp_path, **config):
    path = tmp_path / "clips.json"
    data = {"schema_version": "fx-clips/0.1", "clips": [
        {"id": "test", "source": "red.mp4", "out": "ready.mp4", "normalize_bt709": True, **config}]}
    atomic_json(path, data)
    return path


def test_mixed_tags_vfr_cfr_pixels_and_cache(tmp_path):
    source, target = tmp_path / "red.mp4", tmp_path / "ready.mp4"
    _source(source, vfr=True)
    with pytest.raises(PipelineError, match="一定 fps"):
        media.constant_frame_rate(source)
    plan = _plan(tmp_path)
    code, result, err = run_cli("fx", "clips", plan)
    assert code == 0 and result["written"] == ["test"], err
    assert media.constant_frame_rate(target) == (24, 24)
    assert probe.check_video(target, bt709=True, fps=24, frames=24, audio=False)["pass"]
    assert _luma(source) == pytest.approx(81, abs=2)
    assert _luma(target) == pytest.approx(63, abs=2)
    clip = read_json(result["record"])["clips"]["test"]
    assert clip["source"]["frames"] == 29 and clip["out"]["frames"] == 24
    assert clip["normalize_bt709"]["input"]["matrix"] == "smpte170m"
    assert clip["normalize_bt709"]["input"]["primaries"] == clip["normalize_bt709"]["input"]["transfer"] == "bt709"
    assert not clip["normalize_bt709"]["assumed"]
    assert clip["out"]["video"]["matrix"] == "bt709"
    assert clipprep.make_clips(plan)["written"] == []
    _plan(tmp_path, normalize_bt709={"fps": 12})
    assert clipprep.make_clips(plan)["written"] == ["test"]
    assert media.constant_frame_rate(target) == (12, 12)


def test_normalize_then_stabilize_and_color(tmp_path):
    _source(tmp_path / "red.mp4", untagged=True)
    Image.new("RGB", (160, 90), "red").save(tmp_path / "still.png")
    plan = _plan(tmp_path, normalize_bt709={"assume": "smpte170m", "fps": 12}, stabilize={}, measure_from="red.mp4",
                 color={"reference": "still.png"})
    result = clipprep.make_clips(plan)
    record = read_json(result["record"])["clips"]["test"]
    assert len(record["stabilize"]["tx"]) == 12 and record["color"]
    assert record["normalize_bt709"]["assumed"]["matrix"] == "smpte170m"
    assert record["out"]["frames"] == 12 and record["source"]["frames"] == 30
    assert any("色タグ" in w for w in result["warnings"])


@pytest.mark.parametrize("fps", [24000 / 1001, 30000 / 1001])
@pytest.mark.parametrize("correction", [None, "stabilize", "color"])
def test_fractional_normalization_keeps_the_same_frame_clock(tmp_path, fps, correction):
    _source(tmp_path / "red.mp4")
    config = {}
    if correction == "color":
        Image.new("RGB", (160, 90), "red").save(tmp_path / "still.png")
        config["color"] = {"reference": "still.png"}
    if correction == "stabilize":
        config["stabilize"] = {}
    plan = _plan(tmp_path, normalize_bt709={"fps": fps}, **config)
    result = clipprep.make_clips(plan)
    frames, actual = media.constant_frame_rate(tmp_path / "ready.mp4")
    assert frames == round(fps)
    assert actual == pytest.approx(fps, rel=1e-10)
    assert read_json(result["record"])["clips"]["test"]["out"]["fps"] == actual


def test_invalid_and_unsupported_source(tmp_path):
    partial = {"pix_fmt": "yuv420p", "matrix": "smpte170m", "primaries": "unknown", "transfer": None, "range": "tv"}
    assert clipnorm._input(partial, {})[1] == {"primaries": "bt709", "transfer": "bt709"}
    assert clipnorm._input(partial, {"assume": "smpte170m"})[1] == {"primaries": "smpte170m", "transfer": "smpte170m"}
    for value in ({"fps": 0}, {"fps": True}, {"fps": 250}, {"assume": "arbitrary"}, "yes"):
        with pytest.raises(PipelineError):
            clipprep.load_plan(_plan(tmp_path, normalize_bt709=value))
    with pytest.raises(PipelineError, match="HDR"):
        clipnorm._input({"pix_fmt": "yuv420p10le", "matrix": "bt709", "primaries": "bt709", "transfer": "smpte2084"}, {})
