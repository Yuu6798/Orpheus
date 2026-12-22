"""`mv handoff unpack`（layers / cutout 結果の展開・確認画像・機械計測）のテスト。"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import cli, depth_colormaps, handoff_job, handoff_unpack
from mv_pipeline.io import PipelineError

REPO_ROOT = Path(__file__).resolve().parents[1]
STANDIN_SCRIPT = REPO_ROOT / "scripts" / "image_standin.py"


def _write_rgb(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format="PNG")
    return path


def _write_rgba(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(path, format="PNG")
    return path


def _standin_adapter(path: Path) -> Path:
    cfg = {
        "tool": "image-standin",
        "version": "0.1",
        "argv": [sys.executable, str(STANDIN_SCRIPT), "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"],
        "sends_data": False,
    }
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _make_job(tmp_path: Path, kind: str, base_path: Path, name: str = "job.json") -> Path:
    job = {
        "schema_version": "image-job/0.1",
        "kind": kind,
        "inputs": [{"role": "base", "path": base_path.name}],
    }
    jpath = tmp_path / name
    jpath.write_text(json.dumps(job), encoding="utf-8")
    return jpath


def test_unpack_layers_preserves_outside_base_pixels_and_detects_best_order(tmp_path):
    # 合成元絵 (160x90): 格子模様の背景＋中央に青 (30,60,220)、手前右寄りに赤 (230,40,40) が重なる
    h, w = 90, 160
    yy, xx = np.indices((h, w))
    chk = (((xx // 8) + (yy // 8)) % 2).astype(np.uint8)
    bg_true = np.stack([40 + chk * 110, 50 + ((xx // 6) % 2) * 90, 60 + ((yy // 6) % 2) * 80], axis=2).astype(np.uint8)
    base = bg_true.copy()
    base[20:70, 50:110] = [30, 60, 220]      # 奥の前景 (青)
    base[30:60, 70:120] = [230, 40, 40]      # 手前の前景 (赤、青の一部を覆う)
    base_path = _write_rgb(tmp_path / "base.png", base)

    # 外部生成結果を模擬:
    # - layer_00: クリーン背景だが、前景の外でも意図的に色ズレ (+25) を持たせる
    # - layer_01: 手前の赤（手前→奥の逆順で返ってきたケース）
    # - layer_02: 奥の青
    imp_dir = tmp_path / "ext_layers"
    l0 = np.clip(bg_true.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    # 穴の中（青の背後）は真の背景に近づける
    l0[20:70, 50:110] = [10, 200, 120]
    _write_rgb(imp_dir / "layer_00.png", l0)

    l1 = np.zeros((h, w, 4), dtype=np.uint8)
    l1[30:60, 70:120] = [230, 40, 40, 255]
    l1[0:4, 0:4] = [100, 100, 100, 8]        # alpha < 16 の低アルファごみ
    _write_rgba(imp_dir / "layer_01.png", l1)

    l2 = np.zeros((h, w, 4), dtype=np.uint8)
    l2[20:70, 50:110] = [30, 60, 220, 255]
    _write_rgba(imp_dir / "layer_02.png", l2)

    job_path = _make_job(tmp_path, "layers", base_path)
    pkt = tmp_path / "pkt"
    handoff_job.take_result(job_path, imp_dir, out=pkt, tool_name="manual")

    report, out_dir = handoff_unpack.unpack_packet(pkt, hole_margin_px=4, alpha_threshold=16)
    assert report["schema_version"] == handoff_unpack.UNPACK_REPORT_SCHEMA
    assert report["kind"] == "layers"
    assert report["layer_count"] == 3
    assert report["layer_00_is_background"] is True
    assert report["foreground_indices"] == [1, 2]
    assert "status" not in report                                  # 合否は出さない

    # 逆順 (0, 2, 1: 青の上に赤) のほうが元絵に一致し、順方向 (0, 1, 2) より MAE が小さい
    assert report["recomposition"]["lower_diff_order"] == "reverse"
    assert report["recomposition"]["reverse"]["mae"] < report["recomposition"]["forward"]["mae"]

    # 重なり (layer 1 と layer 2) が計測されている
    assert len(report["overlaps"]) == 1
    assert report["overlaps"][0]["layers"] == [1, 2] and report["overlaps"][0]["overlap_fraction"] > 0.05

    # 背景の前景外ドリフト (+25) が計測され、位置ずれは (0, 0)
    drift = report["background_drift_outside_foreground"]
    assert drift["outside_fraction"] > 0.6
    assert drift["mae"] > 15.0
    assert drift["best_shift_px"]["dx"] == 0 and drift["best_shift_px"]["dy"] == 0

    # background_plate.png: 穴の十分外 (例: 左上・右下) は元の base とビット単位で一致し、穴の芯は layer_00 の色
    plate = np.asarray(Image.open(out_dir / "background_plate.png").convert("RGB"))
    assert np.array_equal(plate[0:10, 0:20], base[0:10, 0:20])
    assert np.array_equal(plate[80:90, 135:160], base[80:90, 135:160])
    assert np.array_equal(plate[35:55, 75:105], l0[35:55, 75:105])

    # 低アルファごみ (alpha=8) は mask_layer_01.png で 0 に落ちている
    m1 = np.asarray(Image.open(out_dir / "mask_layer_01.png"))
    assert m1[0:4, 0:4].max() == 0
    assert (out_dir / "mask_layer_02.png").is_file()
    assert (out_dir / "mask_foreground_union.png").is_file()
    assert (out_dir / "layers_preview.png").is_file()
    assert (out_dir / "unpack_report.json").is_file()


def test_unpack_layers_all_rgba_parts_skips_background_plate(tmp_path):
    # 透過 RGBA 単体のパーツ分解（layer_00 も透過 RGBA のケース）
    h, w = 80, 120
    base = np.zeros((h, w, 4), dtype=np.uint8)
    base[20:60, 30:70] = [180, 180, 210, 255]
    base[30:55, 50:90] = [60, 40, 80, 255]
    base_path = _write_rgba(tmp_path / "char.png", base)

    imp_dir = tmp_path / "parts"
    p0 = np.zeros((h, w, 4), dtype=np.uint8)
    p0[20:60, 30:70] = [180, 180, 210, 255]
    _write_rgba(imp_dir / "layer_00.png", p0)
    p1 = np.zeros((h, w, 4), dtype=np.uint8)
    p1[30:55, 50:90] = [60, 40, 80, 255]
    _write_rgba(imp_dir / "layer_01.png", p1)

    job_path = _make_job(tmp_path, "layers", base_path)
    pkt = tmp_path / "pkt_parts"
    handoff_job.take_result(job_path, imp_dir, out=pkt, tool_name="manual")

    report, out_dir = handoff_unpack.unpack_packet(pkt)
    assert report["layer_00_is_background"] is False
    assert report["background_plate"] is None
    assert report["background_drift_outside_foreground"] is None
    assert report["foreground_indices"] == [0, 1]
    assert report["recomposition"]["forward"]["space"] == "RGBA"
    assert report["recomposition"]["forward"]["mae"] == 0.0
    assert (out_dir / "mask_layer_00.png").is_file() and (out_dir / "mask_layer_01.png").is_file()
    assert not (out_dir / "background_plate.png").exists()


def test_unpack_cutout_cleans_low_alpha_and_reports_color_and_mask(tmp_path):
    h, w = 80, 120
    base = np.full((h, w, 3), [40, 90, 160], dtype=np.uint8)
    base[20:60, 30:90] = [210, 130, 70]
    base_path = _write_rgb(tmp_path / "base.png", base)

    # 2 倍解像度で返ってきた切り抜き（低アルファごみ alpha=10 と半透明縁 alpha=128 を含む）
    ch, cw = h * 2, w * 2
    cut = np.zeros((ch, cw, 4), dtype=np.uint8)
    cut[40:120, 60:180] = [210, 130, 70, 255]
    cut[38:40, 60:180] = [210, 130, 70, 128]     # 半透明縁
    cut[0:10, 0:10] = [90, 90, 90, 10]           # alpha < 16 のごみ (100 画素)
    cut_path = _write_rgba(tmp_path / "cut_raw.png", cut)

    job_path = _make_job(tmp_path, "cutout", base_path)
    pkt = tmp_path / "pkt_cut"
    handoff_job.take_result(job_path, cut_path, out=pkt, tool_name="manual")

    report, out_dir = handoff_unpack.unpack_packet(pkt, alpha_threshold=16)
    assert report["kind"] == "cutout"
    assert report["cleaned_pixels"] == 100
    assert report["semi_fraction"] > 0.0
    assert report["low_alpha_noise_fraction"] > 0.0
    assert report["opaque_color_vs_base"]["mae"] == 0.0
    assert report["opaque_color_vs_base"]["best_shift_px"] == {"dx": 0, "dy": 0, "mae": 0.0}

    cleaned = np.asarray(Image.open(out_dir / "cutout_clean.png").convert("RGBA"))
    assert cleaned.shape == (ch, cw, 4)
    assert cleaned[0:10, 0:10, 3].max() == 0
    assert cleaned[0:10, 0:10, :3].max() == 0

    mask = np.asarray(Image.open(out_dir / "mask_cutout.png"))
    assert mask.shape == (h, w)
    assert mask[0:5, 0:5].max() == 0 and mask[30:50, 40:80].min() == 255
    assert (out_dir / "cutout_preview.png").is_file()


def test_unpack_layers_zero_threshold_keeps_transparent_pixels_outside(tmp_path):
    base = np.full((8, 10, 3), 15, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    inputs = tmp_path / "layers"
    _write_rgb(inputs / "00.png", np.full_like(base, 160))
    fg = np.zeros((8, 10, 4), dtype=np.uint8)
    fg[2, 3, 3] = 1
    _write_rgba(inputs / "01.png", fg)
    _write_rgba(inputs / "02.png", np.zeros_like(fg))
    job = _make_job(tmp_path, "layers", base_path)
    _, packet = handoff_job.take_result(job, inputs)

    report, out = handoff_unpack.unpack_packet(packet, alpha_threshold=0, hole_margin_px=0)
    expected = base.copy()
    expected[2, 3] = 160
    with Image.open(out / "background_plate.png") as plate:
        np.testing.assert_array_equal(plate, expected)
    assert report["layers"][1]["bbox_px"] == [3, 2, 4, 3]
    assert report["layers"][2]["area_fraction"] == 0.0
    assert report["overlaps"] == []
    assert report["background_drift_outside_foreground"]["outside_fraction"] == 79 / 80


@pytest.mark.parametrize("perturb_samples", [False, True])
def test_best_shift_large_preview_retains_full_resolution_baseline(perturb_samples):
    yy, xx = np.indices((16, 1024))
    img = np.stack((50 * (xx % 4), 50 * (yy % 4), 10 * (xx % 17)), axis=-1).astype(np.float32)
    shifted = img.copy()
    if perturb_samples:
        # 間引いた画素だけは 2 px のずれを示すが、原寸では動かさないほうが近い。
        shifted[::2, ::2] = np.roll(img[::2, ::2], 1, axis=1)
    mask = np.ones(xx.shape, dtype=bool)
    result = handoff_unpack._best_shift(img, shifted, mask, 3)
    assert result == {"dx": 0, "dy": 0, "mae": round(float(np.abs(img - shifted).mean()), 4)}


@pytest.mark.parametrize("kind", ["layers", "cutout"])
def test_unpack_orients_imported_images_before_measuring_or_exporting(tmp_path, kind):
    stored = np.zeros((6, 8, 4), dtype=np.uint8)
    stored[1:3, 4:7] = [80, 90, 100, 255]
    expected = np.rot90(stored, k=-1)
    base = _write_rgba(tmp_path / "base.png", expected)
    external = tmp_path / "external.png"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(stored).save(external, exif=exif)
    job = _make_job(tmp_path, kind, base)
    _, packet = handoff_job.take_result(job, external)

    report, out = handoff_unpack.unpack_packet(packet)
    if kind == "layers":
        assert report["layers"][0]["size"] == [6, 8]
        assert report["recomposition"]["forward"]["mae"] == 0.0
        mask_path = out / "mask_layer_00.png"
    else:
        with Image.open(out / "cutout_clean.png") as clean:
            np.testing.assert_array_equal(clean, expected)
        mask_path = out / report["mask"]
    with Image.open(mask_path) as mask:
        np.testing.assert_array_equal(mask, expected[..., 3])


def test_unpack_cli_and_standin_roundtrip_and_invalid_kind_rejection(tmp_path, capsys):
    base = np.full((64, 96, 3), [80, 120, 180], dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    adapter = _standin_adapter(tmp_path / "adapter.json")

    # standin layers -> CLI mv handoff unpack
    job_layers = _make_job(tmp_path, "layers", base_path, name="job_layers.json")
    pkt_layers = tmp_path / "pkt_layers"
    handoff_job.run_job(job_layers, adapter, out=pkt_layers)

    rc = cli.main(["handoff", "unpack", str(pkt_layers)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "layers" and payload["layer_count"] == 2
    assert Path(payload["background_plate"]).is_file()

    # edit パケットは unpack 対象外（check --job を案内してエラー）
    job_edit = {
        "schema_version": "image-job/0.1",
        "kind": "edit",
        "inputs": [{"role": "base", "path": base_path.name}],
        "regions": [[10, 10, 40, 40]],
        "prompt": "test",
    }
    je = tmp_path / "job_edit.json"
    je.write_text(json.dumps(job_edit), encoding="utf-8")
    # 512px 以上が必要なので小さな絵ではなく 512px の絵で作る
    big_path = _write_rgb(tmp_path / "big.png", np.full((512, 512, 3), 100, dtype=np.uint8))
    job_edit["inputs"] = [{"role": "base", "path": big_path.name}]
    je.write_text(json.dumps(job_edit), encoding="utf-8")
    pkt_edit = tmp_path / "pkt_edit"
    handoff_job.run_job(je, adapter, out=pkt_edit)
    with pytest.raises(PipelineError, match="check --job"):
        handoff_unpack.unpack_packet(pkt_edit)


def test_unpack_outputs_plug_directly_into_fx_masks_and_fx_shot_v04(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline import fx
    from mv_pipeline.fx import masks as fxmasks
    from mv_pipeline.fx import render as fxrender
    from mv_pipeline.fx import spec as fxspec

    h, w = 90, 160
    base = np.full((h, w, 3), [40, 60, 110], dtype=np.uint8)
    base[20:70, 50:110] = [220, 70, 60]
    base_path = _write_rgb(tmp_path / "base.png", base)

    # layers (背景板あり) と cutout の 2 パケットを展開
    imp_layers = tmp_path / "imp_layers"
    _write_rgb(imp_layers / "layer_00.png", np.full((h, w, 3), [30, 190, 80], dtype=np.uint8))
    fg = np.zeros((h, w, 4), dtype=np.uint8)
    fg[20:70, 50:110] = [220, 70, 60, 255]
    _write_rgba(imp_layers / "layer_01.png", fg)

    j_layers = _make_job(tmp_path, "layers", base_path, name="job_l.json")
    pkt_l = tmp_path / "pkt_l"
    handoff_job.take_result(j_layers, imp_layers, out=pkt_l, tool_name="manual")
    _, unp_l = handoff_unpack.unpack_packet(pkt_l, out=tmp_path / "unpacked_l")

    j_cut = _make_job(tmp_path, "cutout", base_path, name="job_c.json")
    pkt_c = tmp_path / "pkt_c"
    handoff_job.take_result(j_cut, imp_layers / "layer_01.png", out=pkt_c, tool_name="manual")
    _, unp_c = handoff_unpack.unpack_packet(pkt_c, out=tmp_path / "unpacked_c")

    # 1. cutout_clean.png を mv fx masks (op: image) へそのまま渡せる
    plan = {
        "schema_version": "fx-masks/0.1",
        "base": "base.png",
        "masks": [{"id": "subject", "steps": [{"op": "image", "path": "unpacked_c/cutout_clean.png"}]}],
    }
    plan_path = tmp_path / "masks.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    fxmasks.make_masks(plan_path, out=tmp_path / "fx_masks")
    fx_mask_path = tmp_path / "fx_masks" / "mask_subject.png"
    assert fx_mask_path.is_file()
    assert float((np.asarray(Image.open(fx_mask_path)) > 127).mean()) > 0.15

    # 2. background_plate.png と mask_subject.png を fx-shot/0.4 へ渡して描画できる
    shot = {
        "schema_version": fx.SCHEMA_VERSION,
        "output": {"width": w, "height": h, "fps": 12},
        "duration_s": 1.0,
        "assets": {
            "base": "base.png",
            "background": "unpacked_l/background_plate.png",
            "masks": {"subject": "fx_masks/mask_subject.png"},
        },
        "camera": {"keys": [{"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5]}, {"t": 1.0, "zoom": 1.0, "center": [0.65, 0.5]}]},
        "layers": {
            "background": {"parallax": 0.2, "inpaint_px": 4},
            "planes": [{"id": "subject", "mask": "subject", "z": 2, "parallax": 1.0}],
            "effects": [],
        },
    }
    ctx = fxrender.prepare(fxspec.parse_spec(shot, tmp_path))
    img = fxrender.frame(ctx, 1.0, "layers")
    assert img.shape == (h, w, 3)
    # 穴の外は元の base と一致
    outside = ctx.hole == 0
    assert np.array_equal(ctx.background[outside], ctx.assets.plate[outside])


def test_unpack_upscale_corrects_aspect_quantization_and_measures_downscale_diff(tmp_path):
    # 元絵 160x90 (16:9 = 1.7778) に対し、64px 丸めを模擬した 320x192 (5:3 = 1.6667、6.25% 比率ズレ) の超解像出力
    h, w = 90, 160
    yy, xx = np.indices((h, w))
    chk = (((xx // 10) + (yy // 10)) % 2).astype(np.uint8)
    base = np.stack([50 + chk * 140, 80 + ((xx // 8) % 2) * 100, 90 + ((yy // 8) % 2) * 80], axis=2).astype(np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)

    # 1. 比率ズレあり (320x192) -> aspect_corrected=True、320x180 (16:9 偶数) へ補正される
    stretched = Image.fromarray(base, mode="RGB").resize((320, 192), Image.Resampling.BICUBIC)
    up_bad = tmp_path / "up_stretched.png"
    stretched.save(up_bad, format="PNG")

    job_up = _make_job(tmp_path, "upscale", base_path, name="job_up.json")
    pkt_up = tmp_path / "pkt_up"
    handoff_job.take_result(job_up, up_bad, out=pkt_up, tool_name="manual")

    report, out_dir = handoff_unpack.unpack_packet(pkt_up)
    assert report["kind"] == "upscale"
    assert report["output_size"] == [320, 192]
    assert report["aligned_size"] == [320, 180]
    assert report["fx_aspect_compatible_raw"] is False
    assert report["aspect_corrected"] is True
    assert report["aspect_error_fraction"] > 0.05
    assert "p99" in report["downscale_vs_base_raw"]
    assert report["downscale_vs_base_raw"]["best_shift_px"]["dx"] == 0
    assert report["downscale_vs_base_raw"]["best_shift_px"]["dy"] == 0
    assert Image.open(out_dir / "upscaled_aligned.png").size == (320, 180)
    assert (out_dir / "upscale_preview.png").is_file()

    # 2. 比率完全一致 (320x180) -> aspect_corrected=False、無変換で出力
    exact = Image.fromarray(base, mode="RGB").resize((320, 180), Image.Resampling.NEAREST)
    up_ok = tmp_path / "up_exact.png"
    exact.save(up_ok, format="PNG")
    pkt_exact = tmp_path / "pkt_up_exact"
    handoff_job.take_result(job_up, up_ok, out=pkt_exact, tool_name="manual")
    rep2, out2 = handoff_unpack.unpack_packet(pkt_exact)
    assert rep2["fx_aspect_compatible_raw"] is True
    assert rep2["aspect_corrected"] is False
    assert rep2["aligned_size"] == [320, 180]
    assert rep2["downscale_vs_base_raw"]["mae"] == 0.0
    assert Image.open(out2 / "upscaled_aligned.png").size == (320, 180)


@pytest.mark.parametrize("height", [128, 144])
def test_unpack_upscale_preserves_oriented_rgba_and_previews_actual_pixels(tmp_path, height):
    y, x = np.indices((height, 2048))
    pixels = np.stack([x % 256, y % 256, (x % 2) * 255, (x % 3) * 127], axis=-1).astype(np.uint8)
    output = Image.fromarray(pixels)
    expected_size = (2048, 128)
    base = tmp_path / "base.png"
    output.convert("RGB").resize((256, 16)).save(base)
    job = _make_job(tmp_path, "upscale", base)
    exif = Image.Exif()
    exif[274] = 6
    rotated = tmp_path / "oriented.png"
    output.transpose(Image.Transpose.ROTATE_90).save(rotated, exif=exif)
    _, packet = handoff_job.take_result(job, rotated)

    report, out = handoff_unpack.unpack_packet(packet, shift_radius=0)
    assert report["output_size"] == [2048, height]
    assert report["aspect_corrected"] == (height != 128)
    assert report["aligned_size"] == list(expected_size)
    expected = output.resize(expected_size, Image.Resampling.LANCZOS)
    with Image.open(out / report["upscaled_aligned"]) as aligned:
        assert aligned.mode == "RGBA"
        assert np.array_equal(np.asarray(aligned), np.asarray(expected))
    with Image.open(out / report["preview"]) as preview:
        width = (preview.width - 36) // 2
        height = preview.height - 52
        x0, y0 = (expected.width - width) // 2, (expected.height - height) // 2
        right = preview.crop((24 + width, 40, 24 + 2 * width, 40 + height))
        assert np.array_equal(np.asarray(right), np.asarray(expected.convert("RGB"))[y0:y0+height, x0:x0+width])


@pytest.mark.parametrize("roles,output_count,supported", [
    (["reference"], 1, True),
    (["base", "reference"], 1, True),
    (["base", "base"], 1, False),
    (["base"], 2, False),
])
def test_unpack_upscale_requires_unambiguous_comparison(tmp_path, roles, output_count, supported):
    base = tmp_path / "base.png"
    Image.new("RGB", (48, 32)).save(base)
    job = {"schema_version": "image-job/0.1", "kind": "upscale",
           "inputs": [{"role": role, "path": base.name} for role in roles]}
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    for index in range(output_count):
        Image.new("RGB", (96, 64)).save(images / f"{index}.png")
    _, packet = handoff_job.take_result(job_path, images)
    if supported:
        report, _ = handoff_unpack.unpack_packet(packet)
        assert report["base_size"] == [48, 32]
    else:
        with pytest.raises(PipelineError, match="比較対象"):
            handoff_unpack.unpack_packet(packet)


def test_unpack_depth_decodes_turbo_rgb_to_16bit_png_and_loads_in_fx(tmp_path):
    h, w = 90, 160
    base_path = _write_rgb(tmp_path / "base.png", np.full((h, w, 3), 80, dtype=np.uint8))

    # 1. Turbo カラーマップで左 (0.1 遠景) → 右 (0.9 手前) のグラデーションを生成
    t_vals, lut = depth_colormaps._turbo_lut(256)
    ramp = np.linspace(0.1, 0.9, w, dtype=np.float32)
    idx = np.clip(np.round(ramp * 255).astype(int), 0, 255)
    turbo_rgb = np.broadcast_to((lut[idx] * 255.0).astype(np.uint8)[None, :, :], (h, w, 3)).copy()
    depth_rgb_path = _write_rgb(tmp_path / "depth_turbo.png", turbo_rgb)

    job_d = _make_job(tmp_path, "depth", base_path, name="job_depth.json")
    pkt_d = tmp_path / "pkt_depth"
    handoff_job.take_result(job_d, depth_rgb_path, out=pkt_d, tool_name="manual")

    report, out_dir = handoff_unpack.unpack_packet(pkt_d)
    assert report["kind"] == "depth"
    assert report["encoding_detected"] == "turbo_rgb"
    assert report["lut_residual_rgb"]["mean"] < 2.0
    assert report["lut_residual_rgb"]["undecodable_fraction"] == 0.0
    assert report["depth_range"]["span_p02_p98"] > 0.7

    d16_img = Image.open(out_dir / "depth_16bit.png")
    assert d16_img.mode.startswith("I") and d16_img.size == (w, h)
    d16 = np.asarray(d16_img, dtype=np.float32) / 65535.0
    # 左端 ≈ 0.1、右端 ≈ 0.9 に単調復元される
    assert abs(float(d16[:, 0].mean()) - 0.1) < 0.02
    assert abs(float(d16[:, -1].mean()) - 0.9) < 0.02
    assert (out_dir / "depth_preview.png").is_file()

    # cv2 があれば fx の assets.depth (normalize: none, near: white) でそのまま読めることも確認
    try:
        import cv2  # noqa: F401
    except ImportError:
        return
    from mv_pipeline import fx
    from mv_pipeline.fx import assets as fxassets
    from mv_pipeline.fx import spec as fxspec
    shot = {
        "schema_version": fx.SCHEMA_VERSION,
        "output": {"width": w, "height": h, "fps": 12},
        "duration_s": 1.0,
        "assets": {
            "base": "base.png",
            "depth": {"path": "pkt_depth/unpacked/depth_16bit.png", "near": "white", "normalize": "none"},
        },
    }
    loaded = fxassets.load_assets(fxspec.parse_spec(shot, tmp_path), (w, h))
    assert loaded.depth is not None
    assert float(loaded.depth[:, -1].mean()) > float(loaded.depth[:, 0].mean()) + 0.6


def test_unpack_normal_measures_unit_vectors_and_writes_normalized_map(tmp_path):
    h, w = 90, 160
    base_path = _write_rgb(tmp_path / "base.png", np.full((h, w, 3), 80, dtype=np.uint8))

    # カメラ空間法線: 左半分は正面 (0, 0, 1)、右半分は右上向き (0.5, 0.5, 0.707)
    n_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    n_rgb[:, :w // 2] = [128, 128, 255]
    n_rgb[:, w // 2:] = [191, 191, 218]
    n_path = _write_rgb(tmp_path / "normal_raw.png", n_rgb)

    job_n = _make_job(tmp_path, "normal", base_path, name="job_normal.json")
    pkt_n = tmp_path / "pkt_normal"
    handoff_job.take_result(job_n, n_path, out=pkt_n, tool_name="manual")

    report, out_dir = handoff_unpack.unpack_packet(pkt_n)
    assert report["kind"] == "normal"
    assert report["unit_norm"]["within_015_fraction"] == 1.0
    assert report["unit_norm"]["z_positive_fraction"] == 1.0
    assert (out_dir / "normal_unit.png").is_file()
    assert (out_dir / "normal_preview.png").is_file()
    assert Image.open(out_dir / "normal_unit.png").size == (w, h)


@pytest.mark.parametrize("dtype,factor", [(np.uint16, 1), (np.uint8, 257)])
def test_unpack_depth_preserves_low_grayscale_values_and_orientation(tmp_path, dtype, factor):
    values = (np.arange(8 * 16).reshape(8, 16) % 256).astype(dtype)
    base = _write_rgb(tmp_path / "base.png", np.zeros((8, 16, 3), dtype=np.uint8))
    source = tmp_path / "depth.png"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(values).transpose(Image.Transpose.ROTATE_90).save(source, exif=exif)
    job = _make_job(tmp_path, "depth", base)
    _, packet = handoff_job.take_result(job, source)
    report, out = handoff_unpack.unpack_packet(packet)
    assert report["output_size"] == [16, 8]
    assert report["encoding_detected"] == "grayscale"
    with Image.open(out / report["depth_16bit"]) as depth:
        np.testing.assert_array_equal(np.asarray(depth), values.astype(np.uint16) * factor)


def test_unpack_normal_orients_and_uses_forward_direction_for_ambiguous_vectors(tmp_path):
    base = _write_rgb(tmp_path / "base.png", np.zeros((2, 3, 3), dtype=np.uint8))
    raw = np.empty((4, 6, 3), dtype=np.uint8)
    raw[:, 0] = [0, 127, 127]
    raw[:, 1] = [255, 128, 128]  # この 2 列を平均するとベクトルが相殺される
    raw[:, 2:4] = [128, 128, 128]  # 量子化したゼロベクトル
    raw[:, 4:] = [255, 128, 128]
    exif = Image.Exif()
    exif[274] = 6
    source = tmp_path / "normal.png"
    Image.fromarray(raw).transpose(Image.Transpose.ROTATE_90).save(source, exif=exif)
    _, packet = handoff_job.take_result(_make_job(tmp_path, "normal", base), source)
    report, out = handoff_unpack.unpack_packet(packet)
    assert report["output_size"] == [6, 4]
    expected = np.array([[128, 128, 255], [128, 128, 255], [255, 128, 128]], dtype=np.uint8)
    with Image.open(out / report["normal_unit"]) as normal:
        np.testing.assert_array_equal(np.asarray(normal), np.broadcast_to(expected, (2, 3, 3)))
