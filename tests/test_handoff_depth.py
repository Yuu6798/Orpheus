"""深度の色の復号（カラーマップの指定・合わないときの警告）と、束の場所の控え・マスク編集の寸法。"""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import depth_colormaps, handoff_crop, handoff_job, handoff_packet, handoff_unpack
from mv_pipeline.io import PipelineError


def _coloured(name, values):
    t, lut = depth_colormaps.curve(name)
    order = np.argsort(t)
    rgb = np.stack([np.interp(values, t[order], lut[order, k]) for k in range(3)], axis=-1)
    return np.round(rgb * 255).astype(np.uint8)


@pytest.mark.parametrize("name", list(depth_colormaps.COLORMAPS))
def test_every_colormap_round_trips(name):
    values = np.repeat(np.linspace(0.02, 0.98, 160)[None], 8, axis=0)
    depth, residual = depth_colormaps.decode(_coloured(name, values), name)
    assert np.abs(depth - values).max() < 0.012 and residual.max() < 6


def test_curves_match_opencv():
    cv2 = pytest.importorskip("cv2")
    ramp = np.arange(256, dtype=np.uint8)[None]
    for name, tolerance in (("viridis", 0), ("plasma", 0), ("jet", 2)):
        expected = cv2.applyColorMap(ramp, getattr(cv2, f"COLORMAP_{name.upper()}"))[0][:, ::-1].astype(float)
        assert np.abs(depth_colormaps.curve(name)[1] * 255 - expected).max() <= tolerance + 0.01, name
    # turbo は従来の多項式の近似。端の色はずれるが、復号した深度の誤差は小さい
    depth, _ = depth_colormaps.decode(cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)[:, :, ::-1], "turbo")
    assert np.abs(depth[0] - ramp[0] / 255).max() < 0.03


def test_metric_rainbow_follows_the_published_distances():
    # 公式文書の表: 0.80 m 赤、1.83 m 黄、3.23 m 緑、5.28 m シアン、8.71 m 青、16.5 m マゼンタ
    colours = [(255, 0, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255)]
    near, _ = depth_colormaps.decode(np.array([colours], dtype=np.uint8), "metric-rainbow")
    metres = 10 * (near[0] ** -0.5 - 1)
    assert np.allclose(metres, [0.80, 1.83, 3.23, 5.28, 8.71, 16.5], rtol=0.02)


def _depth_packet(tmp_path, image, **settings):
    Image.new("RGB", (160, 90), (80, 80, 80)).save(tmp_path / "base.png")
    Image.fromarray(image).save(tmp_path / "depth.png")
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"schema_version": "image-job/0.1", "kind": "depth", "settings": settings,
                               "inputs": [{"role": "base", "path": "base.png"}]}), encoding="utf-8")
    return handoff_job.take_result(job, tmp_path / "depth.png")[1]


def test_wrong_colormap_warns_and_the_named_one_decodes(tmp_path):
    values = np.repeat(np.linspace(0.1, 0.9, 160)[None], 90, axis=0)
    packet = _depth_packet(tmp_path, _coloured("viridis", values))
    report, _ = handoff_unpack.unpack_packet(packet)
    assert report["encoding_detected"] == "turbo_rgb" and "viridis" in report["warnings"][0]
    report, out = handoff_unpack.unpack_packet(packet, depth_colormap="viridis")
    assert report["warnings"] == [] and report["encoding_detected"] == "viridis_rgb"
    decoded = np.asarray(Image.open(out / "depth_16bit.png")) / 65535
    assert np.abs(decoded - values).max() < 0.012
    _, out = handoff_unpack.unpack_packet(packet, depth_colormap="viridis", depth_near="low")
    assert np.abs(np.asarray(Image.open(out / "depth_16bit.png")) / 65535 - (1 - values)).max() < 0.012


def test_colormap_from_the_job_and_a_picture_that_fits_nothing(tmp_path):
    values = np.repeat(np.linspace(0.1, 0.9, 160)[None], 90, axis=0)
    packet = _depth_packet(tmp_path, _coloured("jet", values), depth_colormap="jet")
    assert handoff_unpack.unpack_packet(packet)[0]["encoding_detected"] == "jet_rgb"
    photo = np.zeros((90, 160, 3), dtype=np.uint8)
    photo[..., 0], photo[..., 1], photo[:, 80:, 2] = 230, 190, 200
    warnings = handoff_unpack.unpack_packet(_depth_packet(tmp_path, photo))[0]["warnings"]
    assert warnings and "合いません" in warnings[0]


def _edit_packet(tmp_path, size=(600, 520), **job):
    folder = tmp_path / "work"
    folder.mkdir(exist_ok=True)
    Image.new("RGB", size, (90, 90, 90)).save(folder / "base.png")
    path = folder / "edit.json"
    path.write_text(json.dumps({"schema_version": "image-job/0.1", "kind": "edit", "prompt": "fix", "regions": [[10, 10, 90, 90]],
                                "inputs": [{"role": "base", "path": "base.png"}], **job}), encoding="utf-8")
    handoff_job.take_result(path, folder / "base.png")
    return folder / "edit_packet"


def test_packet_moves_with_its_folder(tmp_path):
    packet = _edit_packet(tmp_path)
    local = json.loads((packet / "packet_local.json").read_text(encoding="utf-8"))
    assert local["schema_version"] == "image-job-local/0.2" and local["base"]["relative"] == "../base.png"
    # フォルダーごと移す（絶対パスは切れる）
    shutil.move(tmp_path / "work", tmp_path / "moved")
    assert handoff_job.check_from_job(tmp_path / "moved/edit_packet", out=tmp_path / "r1")[0]["status"] == "warn"
    # 束だけを移す（相対パスは切れ、同じ場所に別の絵があっても、中身の合う絶対パスの方を使う）
    (tmp_path / "moved").rename(tmp_path / "work")
    (tmp_path / "other").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "other/base.png")
    shutil.move(tmp_path / "work/edit_packet", tmp_path / "other/edit_packet")
    assert handoff_job.check_from_job(tmp_path / "other/edit_packet", out=tmp_path / "r2")[0]["status"] == "warn"


def test_old_local_paths_are_read_and_rewritten_without_history(tmp_path):
    packet = _edit_packet(tmp_path)
    old = {"schema_version": "image-job-local/0.1", "job_path": "x", "base_path": str(tmp_path / "work/base.png")}
    (packet / "packet_local.json").write_text(json.dumps(old), encoding="utf-8")
    assert handoff_job.check_from_job(packet, out=tmp_path / "r")[0]["status"] == "warn"
    handoff_job.write_packet(tmp_path / "work/edit.json")
    assert json.loads((packet / "packet_local.json").read_text(encoding="utf-8"))["schema_version"] == handoff_packet.LOCAL_META_SCHEMA
    assert not (packet / "history").exists()


def test_pending_submission_survives_a_rerun_but_not_force(tmp_path):
    packet = _edit_packet(tmp_path)
    for name in ("pending.json", "response_raw.json"):
        (packet / name).write_text("{}", encoding="utf-8")
    handoff_packet.archive_existing_result(packet, keep_pending=True)
    assert (packet / "pending.json").exists() and (packet / "response_raw.json").exists() and not (packet / "result.json").exists()
    handoff_packet.archive_existing_result(packet)
    assert (packet / "history/run_002/pending.json").exists() and not (packet / "pending.json").exists()


def test_whole_picture_within_the_2k_budget_can_be_sent(tmp_path):
    packet = _edit_packet(tmp_path, (2720, 1530))
    request = json.loads((packet / "request.json").read_text(encoding="utf-8"))
    assert request["edit"]["crop_box"] is not None               # 既定は従来どおり切り出す
    packet = _edit_packet(tmp_path, (2720, 1530), settings={"crop": "never"})
    request = json.loads((packet / "request.json").read_text(encoding="utf-8"))
    assert request["edit"]["crop_box"] is None and request["inputs"][0]["size"] == [2720, 1530]
    with pytest.raises(PipelineError, match="2K の枠"):
        handoff_crop.validate_edit_dimensions(2560, 2048)
    with pytest.raises(PipelineError, match="2K の枠"):
        _edit_packet(tmp_path, (4096, 2048), settings={"crop": "never"})
