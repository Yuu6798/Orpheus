"""mv handoff request / run / take / check --job の合成素材テスト（ネットワーク送信なし）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fx_synth import run_cli
from PIL import Image, PngImagePlugin

from mv_pipeline import handoff_job
from mv_pipeline.io import PipelineError, sha256

REPO = Path(__file__).resolve().parents[1]
STANDIN = REPO / "scripts" / "image_standin.py"


def _write_rgb(path: Path, array: np.ndarray, *, text_meta: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")
    if text_meta:
        info = PngImagePlugin.PngInfo()
        for k, v in text_meta.items():
            info.add_text(k, v)
        img.save(path, format="PNG", pnginfo=info)
    else:
        img.save(path, format="PNG")
    return path


def _write_rgba(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGBA").save(path, format="PNG")
    return path


def _write_gray(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L").save(path, format="PNG")
    return path


def _write_adapter(path: Path, *, tool: str = "image-standin", sends_data: bool = False, extra_args=()) -> Path:
    cfg = {
        "tool": tool,
        "version": "0.1",
        "sends_data": sends_data,
        "timeout_s": 60,
        "argv": [
            sys.executable,
            str(STANDIN),
            "--request", "{request}",
            "--output", "{output}",
            "--outputs-dir", "{outputs_dir}",
            *extra_args,
        ],
    }
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_edit_job(
    path: Path,
    base_path: Path,
    regions=None,
    *,
    mask_path: Path | None = None,
    settings=None,
    sha=None,
    prompt="change inside mask",
) -> Path:
    inp = {"role": "base", "path": base_path.name}
    if sha is not None:
        inp["sha256"] = sha
    inputs = [inp]
    if mask_path is not None:
        inputs.append({"role": "mask", "path": mask_path.name})
    job = {
        "schema_version": "image-job/0.1",
        "kind": "edit",
        "prompt": prompt,
        "inputs": inputs,
        "settings": settings or {},
    }
    if regions is not None:
        job["regions"] = regions
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_request_run_and_check_end_to_end_and_portable_request_sha(tmp_path):
    rng = np.random.default_rng(101)
    base = rng.integers(20, 200, (512, 512, 3), dtype=np.uint8)
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    base_a = _write_rgb(dir_a / "base.png", base)
    base_b = _write_rgb(dir_b / "base.png", base)
    job_a = _write_edit_job(dir_a / "edit.json", base_a, [[128, 128, 384, 384]], sha=sha256(base_a))
    job_b = _write_edit_job(dir_b / "edit.json", base_b, [[128, 128, 384, 384]], sha=sha256(base_b))
    adapter_path = _write_adapter(tmp_path / "standin.json", sends_data=False)

    # 1. request: フォルダが違っても request.json に絶対パスが入らず request_sha256 が一致する
    code, req_a, err = run_cli("handoff", "request", job_a, "--out", tmp_path / "pkt_a")
    assert code == 0, err
    code, req_b, err = run_cli("handoff", "request", job_b, "--out", tmp_path / "pkt_b")
    assert code == 0, err
    assert req_a["request_sha256"] == req_b["request_sha256"]
    req_raw = (tmp_path / "pkt_a" / "request.json").read_text(encoding="utf-8")
    assert str(dir_a) not in req_raw and "base_path" not in req_raw and "source_path" not in req_raw

    mask = np.asarray(Image.open(tmp_path / "pkt_a" / "inputs" / "mask.png"))
    assert mask.shape == (512, 512) and int(mask[200, 200]) == 255 and int(mask[10, 10]) == 0

    # 2. run: standin アダプタを実行し、同じアダプタの 2 回目はキャッシュ再利用
    code, res1, err = run_cli("handoff", "run", job_a, "--adapter", adapter_path, "--out", tmp_path / "pkt_a")
    assert code == 0 and res1["status"] == "ok" and res1["cached"] is False, err
    leak_same_tool = _write_adapter(tmp_path / "leak_same.json", tool="image-standin", sends_data=False, extra_args=["--leak"])
    code, res2, err = run_cli("handoff", "run", job_a, "--adapter", leak_same_tool, "--out", tmp_path / "pkt_a")
    assert code == 0 and res2["cached"] is True and res2["outputs"][0]["sha256"] == res1["outputs"][0]["sha256"], err

    # 3. check --job: 範囲内だけ変わっているので pass、--restore で復元画も書ける
    restored_path = tmp_path / "restored.png"
    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt_a", "--restore", restored_path, "--feather", "4")
    assert code == 0 and chk["status"] == "pass" and chk["outside_changed"] == 0 and chk["inside_changed"] > 0, err
    assert restored_path.is_file()

    # 4. --force で再実行すると前の結果が history/run_001/ に退避され、新しい leak 結果で check が fail になる
    code, res3, err = run_cli("handoff", "run", job_a, "--adapter", leak_same_tool, "--out", tmp_path / "pkt_a", "--force")
    assert code == 0 and res3["cached"] is False, err
    archived_res = tmp_path / "pkt_a" / "history" / "run_001" / "result.json"
    archived_img = tmp_path / "pkt_a" / "history" / "run_001" / "outputs" / "out_00.png"
    assert archived_res.is_file() and archived_img.is_file()
    assert sha256(archived_img) == res1["outputs"][0]["sha256"]

    code, chk_fail, _ = run_cli("handoff", "check", "--job", tmp_path / "pkt_a")
    assert code == 1 and chk_fail["status"] == "fail" and chk_fail["outside_changed"] > 0


def test_cache_distinguishes_adapter_tool_and_caches_blocked(tmp_path):
    base = np.full((512, 512, 3), 100, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    job_path = _write_edit_job(tmp_path / "edit.json", base_path, [[128, 128, 384, 384]])

    # 1. 設定の tool 名（my-standin）とアダプタが result.json に書く tool.name（image-standin）が食い違っても
    #    Orpheus が記録した x_adapter_tool で照合され、2 回目はキャッシュが効く（history が増えない）
    custom = _write_adapter(tmp_path / "custom.json", tool="my-standin", sends_data=False, extra_args=["--fill", "10,20,30"])
    code, c1, err = run_cli("handoff", "run", job_path, "--adapter", custom, "--out", tmp_path / "pkt_custom")
    assert code == 0 and c1["cached"] is False, err
    saved_res = json.loads((tmp_path / "pkt_custom" / "result.json").read_text(encoding="utf-8"))
    assert saved_res["x_adapter_tool"] == "my-standin" and saved_res["tool"]["name"] == "image-standin"
    code, c2, err = run_cli("handoff", "run", job_path, "--adapter", custom, "--out", tmp_path / "pkt_custom")
    assert code == 0 and c2["cached"] is True, err
    assert not (tmp_path / "pkt_custom" / "history").exists()

    # 2. 別名アダプタ（other-engine）を呼ぶとキャッシュを使わず退避（response_raw.json 含む）→再実行される
    (tmp_path / "pkt_custom" / "response_raw.json").write_text('{"raw": 1}\n', encoding="utf-8")
    other = _write_adapter(tmp_path / "a2.json", tool="other-engine", sends_data=False, extra_args=["--fill", "200,10,10"])
    code, r2, err = run_cli("handoff", "run", job_path, "--adapter", other, "--out", tmp_path / "pkt_custom")
    assert code == 0 and r2["cached"] is False and r2["outputs"][0]["sha256"] != c1["outputs"][0]["sha256"], err
    assert (tmp_path / "pkt_custom" / "history" / "run_001" / "result.json").is_file()
    assert (tmp_path / "pkt_custom" / "history" / "run_001" / "response_raw.json").is_file()

    # 3. blocked になった依頼は、同じアダプタで再実行してもキャッシュから返り黙って再送しない
    blk = _write_adapter(tmp_path / "blk.json", tool="my-blk", sends_data=False, extra_args=["--block", "safety_filter"])
    code, b1, _ = run_cli("handoff", "run", job_path, "--adapter", blk, "--out", tmp_path / "pkt_blk")
    assert code == 1 and b1["status"] == "blocked" and b1["cached"] is False
    ok_same = _write_adapter(tmp_path / "ok_same.json", tool="my-blk", sends_data=False)
    code, b2, _ = run_cli("handoff", "run", job_path, "--adapter", ok_same, "--out", tmp_path / "pkt_blk")
    assert code == 1 and b2["status"] == "blocked" and b2["cached"] is True


def test_sends_data_requires_allow_send(tmp_path):
    base = np.full((512, 512, 3), 100, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    job_path = _write_edit_job(tmp_path / "edit.json", base_path, [[128, 128, 384, 384]])
    send_adapter = _write_adapter(tmp_path / "send.json", sends_data=True)

    code, _, err = run_cli("handoff", "run", job_path, "--adapter", send_adapter, "--out", tmp_path / "pkt")
    assert code == 1 and "--allow-send" in err
    assert not (tmp_path / "pkt" / "result.json").exists()

    code, res, err = run_cli("handoff", "run", job_path, "--adapter", send_adapter, "--out", tmp_path / "pkt", "--allow-send")
    assert code == 0 and res["status"] == "ok", err


def test_large_and_wide_image_auto_crop_and_paste_back(tmp_path):
    """2400×2400 の正方形と 4096×1024 の細長画像が、公式縦横比に合う枠で切り出されて無劣化貼り戻しできる。"""
    base = np.zeros((2400, 2400, 3), dtype=np.uint8)
    base[:, :] = [40, 80, 120]
    base[100:200, 100:200] = [250, 240, 10]
    base_path = _write_rgb(tmp_path / "tex.png", base)
    job_path = _write_edit_job(tmp_path / "crop_job.json", base_path, [[1050, 1080, 1350, 1320]])
    adapter_path = _write_adapter(tmp_path / "standin.json", sends_data=False, extra_args=["--fill", "210,30,190"])

    code, req_out, err = run_cli("handoff", "request", job_path, "--out", tmp_path / "pkt")
    assert code == 0, err
    crop_box = req_out["crop_box"]
    assert crop_box[2] - crop_box[0] == 1024 and crop_box[3] - crop_box[1] == 1024

    code, res, err = run_cli("handoff", "run", job_path, "--adapter", adapter_path, "--out", tmp_path / "pkt")
    assert code == 0 and res["outputs"][0]["size"] == [1024, 1024], err

    restored_path = tmp_path / "restored_full.png"
    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt", "--restore", restored_path, "--feather", "8")
    assert code == 0 and chk["status"] == "pass" and chk["outside_changed"] == 0, err
    restored = np.asarray(Image.open(restored_path))
    assert (restored[100:200, 100:200] == base[100:200, 100:200]).all()
    assert tuple(restored[1200, 1200]) == (210, 30, 190)

    # 細長画像 4096×1024（範囲幅 1100 + 余白 128 = 1228 → 公式縦横比 5:4 = 1280×1024 を選択。表に無い 2048×1024 にはならない）
    wide_crop = handoff_job.plan_edit_crop(4096, 1024, [[1400, 200, 2500, 800]], margin=64)
    cw, ch = wide_crop[2] - wide_crop[0], wide_crop[3] - wide_crop[1]
    assert ch == 1024 and cw == 1280
    # 端に近い 1400×800 の範囲は既定余白 128 でも画像端で切り詰められて止まらない（1024 の高さに収まる）
    edge_crop = handoff_job.plan_edit_crop(4096, 1024, [[1000, 112, 2400, 912]], margin=128)
    assert edge_crop[3] - edge_crop[1] == 1024 and edge_crop[2] - edge_crop[0] <= 2048
    # 短辺が 512 未満の細長画像（3000×400）は手元で停止する
    with pytest.raises(PipelineError, match="512"):
        handoff_job.plan_edit_crop(3000, 400, [[1000, 50, 1500, 350]], margin=32)


def test_exif_oriented_jpeg_base_passes_request_run_check_restore(tmp_path):
    """EXIF Orientation=6 の 1024×768 JPEG（正立 768×1024）でも、check --job と --restore が正立で一致して通る。"""
    raw_arr = np.full((768, 1024, 3), 70, dtype=np.uint8)
    raw_arr[100:200, 100:300] = [200, 120, 40]
    img = Image.fromarray(raw_arr, mode="RGB")
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW -> 正立は 768×1024
    base_jpg = tmp_path / "portrait_exif.jpg"
    img.save(base_jpg, format="JPEG", quality=95, exif=exif)

    job_path = _write_edit_job(tmp_path / "exif_job.json", base_jpg, [[200, 300, 500, 700]])
    adapter = _write_adapter(tmp_path / "st.json", sends_data=False, extra_args=["--fill", "20,210,180"])
    code, req_out, err = run_cli("handoff", "request", job_path, "--out", tmp_path / "pkt")
    assert code == 0 and req_out["inputs"][0]["size"] == [768, 1024], err

    code, res, err = run_cli("handoff", "run", job_path, "--adapter", adapter, "--out", tmp_path / "pkt")
    assert code == 0 and res["outputs"][0]["size"] == [768, 1024], err

    restored_path = tmp_path / "restored_exif.png"
    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt", "--restore", restored_path, "--feather", "4")
    assert code == 0 and chk["status"] == "pass" and chk["outside_changed"] == 0, err
    assert Image.open(restored_path).size == (768, 1024)


def test_alpha_restore_preserves_every_outside_rgba_pixel(tmp_path):
    """1024² RGBA の元絵で、範囲外の半透明（alpha=128）・完全透明（alpha=0）・不透明すべての RGBA が 1 ビットも変わらない。"""
    rgba = np.zeros((1024, 1024, 4), dtype=np.uint8)
    rgba[:, :] = [40, 80, 160, 255]
    rgba[0:100, :, :] = [30, 200, 30, 128]      # 範囲外: 半透明 102,400 画素
    rgba[100:300, 0:200, :] = [200, 30, 30, 0]  # 範囲外: 完全透明 40,000 画素
    base_path = _write_rgba(tmp_path / "sprite.png", rgba)
    job_path = _write_edit_job(tmp_path / "alpha_job.json", base_path, [[600, 600, 800, 800]])
    adapter_path = _write_adapter(tmp_path / "standin.json", sends_data=False, extra_args=["--fill", "250,180,20"])

    code, req_out, err = run_cli("handoff", "request", job_path, "--out", tmp_path / "pkt")
    assert code == 0 and req_out["inputs"][0]["flattened_alpha"] is True, err
    assert Image.open(tmp_path / "pkt" / "inputs" / "base.png").mode == "RGB"

    code, _, err = run_cli("handoff", "run", job_path, "--adapter", adapter_path, "--out", tmp_path / "pkt")
    assert code == 0, err

    restored_path = tmp_path / "sprite_restored.png"
    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt", "--restore", restored_path, "--feather", "8")
    assert code == 0 and chk["status"] == "pass", err

    out_arr = np.asarray(Image.open(restored_path))
    assert out_arr.shape == (1024, 1024, 4)
    inside = np.zeros((1024, 1024), dtype=bool)
    inside[600:800, 600:800] = True
    outside = ~inside
    # 範囲外の全画素（半透明・透明・不透明すべて）の RGBA 4 チャンネルが元絵と 1 ビット単位で一致
    assert (out_arr[outside] == rgba[outside]).all()
    # 範囲の芯は standin の色が入っている
    assert tuple(out_arr[700, 700, :3]) == (250, 180, 20)


def test_take_archives_previous_and_preserves_metadata(tmp_path):
    base = np.full((512, 512, 3), 90, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    manual1 = base.copy()
    manual1[160:352, 160:352] = [10, 200, 120]
    m1_path = _write_rgb(tmp_path / "from_app_1.png", manual1)
    manual2 = base.copy()
    manual2[160:352, 160:352] = [200, 10, 120]
    m2_path = _write_rgb(tmp_path / "from_app_2.png", manual2)
    job_path = _write_edit_job(tmp_path / "manual_job.json", base_path, [[128, 128, 384, 384]])

    code, t1, err = run_cli("handoff", "take", job_path, "--from", m1_path, "--out", tmp_path / "pkt", "--tool", "gemini-app")
    assert code == 0 and t1["status"] == "ok", err
    code, t2, err = run_cli("handoff", "take", job_path, "--from", m2_path, "--out", tmp_path / "pkt", "--tool", "gemini-app")
    assert code == 0 and t2["status"] == "ok", err
    # 1 回目の取り込み画像と result.json が history/run_001/ に残っている
    arch_img = tmp_path / "pkt" / "history" / "run_001" / "outputs" / "out_00.png"
    assert arch_img.is_file() and sha256(arch_img) == t1["outputs"][0]["sha256"]

    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt")
    assert code == 0 and chk["status"] == "pass", err


def test_take_can_import_current_outputs_and_keeps_result_on_invalid_input(tmp_path):
    base_path = _write_rgb(tmp_path / "base.png", np.full((512, 512, 3), 90, dtype=np.uint8))
    job = _write_edit_job(tmp_path / "job.json", base_path, [[0, 0, 64, 64]])
    packet = tmp_path / "packet"
    first, _ = handoff_job.take_result(job, base_path, out=packet)
    second, _ = handoff_job.take_result(job, packet / "outputs", out=packet)
    assert second["outputs"] == first["outputs"]
    archive = packet / "history" / "run_001"
    assert sha256(archive / first["outputs"][0]["file"]) == sha256(base_path)

    malformed = tmp_path / "bad.png"
    malformed.write_bytes(b"invalid")
    with pytest.raises(PipelineError):
        handoff_job.take_result(job, malformed, out=packet)
    assert json.loads((packet / "result.json").read_text(encoding="utf-8")) == second
    assert sha256(packet / second["outputs"][0]["file"]) == sha256(base_path)
    assert not (packet / "history" / "run_002").exists()


def test_png_text_metadata_stripped_for_layers_and_upscale(tmp_path):
    base = np.full((512, 512, 3), 120, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "tagged.png", base, text_meta={"Software": "SecretLocalTool", "Comment": "private"})
    for kind in ("layers", "upscale"):
        job = {
            "schema_version": "image-job/0.1",
            "kind": kind,
            "inputs": [{"role": "base", "path": base_path.name}],
            "settings": {},
        }
        job_path = tmp_path / f"{kind}.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        pkt = tmp_path / f"pkt_{kind}"
        handoff_job.write_packet(job_path, out=pkt)
        raw_bytes = (pkt / "inputs" / "base.png").read_bytes()
        assert b"SecretLocalTool" not in raw_bytes and b"tEXt" not in raw_bytes


def test_upscale_preserves_individual_inputs_for_repeated_roles(tmp_path):
    inputs = []
    roles = ["base", "mask", "reference", "mask", "base", "reference"]
    for index, role in enumerate(roles):
        name = f"input_{index}.png"
        Image.new("RGB", (2, 2), (index, 0, 0)).save(tmp_path / name)
        inputs.append({"role": role, "path": name})
    job_path = tmp_path / "upscale.json"
    job_path.write_text(json.dumps({"schema_version": "image-job/0.1", "kind": "upscale", "inputs": inputs}))
    packet_path, request, _ = handoff_job.write_packet(job_path)
    assert len({item["file"] for item in request["inputs"]}) == len(inputs)
    for index, item in enumerate(request["inputs"]):
        path = packet_path.parent / item["file"]
        assert item["sha256"] == sha256(path)
        with Image.open(path) as image:
            assert image.getpixel((0, 0)) == (index, 0, 0)


@pytest.mark.parametrize("mode", ["P", "RGB", "L"])
def test_png_transparency_key_survives_packet_sanitizing(tmp_path, mode):
    src = tmp_path / "transparent.png"
    image = Image.new(mode, (2, 1))
    if mode == "P":
        image.putpalette([10, 20, 30, 40, 50, 60])
    image.putpixel((1, 0), (1, 2, 3) if mode == "RGB" else 1)
    transparency = {"P": bytes([0, 170]), "RGB": (0, 0, 0), "L": 0}[mode]
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comment", "private")
    image.save(src, transparency=transparency, pnginfo=metadata)
    job_path = tmp_path / "cutout.json"
    job = {"schema_version": "image-job/0.1", "kind": "cutout", "inputs": [{"role": "base", "path": src.name}]}
    job_path.write_text(json.dumps(job))
    packet_path, request, _ = handoff_job.write_packet(job_path)
    item = request["inputs"][0]
    with Image.open(src) as original, Image.open(packet_path.parent / item["file"]) as clean:
        assert clean.mode == "RGBA"
        assert clean.tobytes() == original.convert("RGBA").tobytes()
        assert "Comment" not in clean.info
    assert item["pixel_sha256"] == handoff_job.pixel_sha256(src)


def test_edit_rejects_multiple_masks(tmp_path):
    job = {
        "schema_version": "image-job/0.1", "kind": "edit", "prompt": "edit both masks",
        "inputs": [{"role": role, "path": f"{index}.png"} for index, role in enumerate(("base", "mask", "mask"))],
    }
    job_path = tmp_path / "edit.json"
    job_path.write_text(json.dumps(job))
    with pytest.raises(PipelineError, match="role='mask'"):
        handoff_job.write_packet(job_path)


def _packet_versions(root):
    base = _write_rgb(root / "a.png", np.full((512, 512, 3), 56, dtype=np.uint8))
    other = _write_rgb(root / "b.png", np.full((512, 512, 3), 215, dtype=np.uint8))
    first = _write_edit_job(root / "a.json", base, [[20, 20, 120, 120]])
    data = json.loads(first.read_text("utf-8"))
    data["inputs"].append({"role": "reference", "path": other.name})
    first.write_text(json.dumps(data), encoding="utf-8")
    later = _write_edit_job(root / "b.json", other, [[120, 120, 220, 220]])
    out = root / "packet"
    handoff_job.write_packet(first, out)
    return first, later, out


def _packet_hashes(root):
    return {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob("*") if p.is_file() and p.name != ".lock"}


def test_request_only_switches_inputs_after_validating_the_entire_packet(tmp_path):
    first, later, out = _packet_versions(tmp_path)
    before = _packet_hashes(out)
    handoff_job.write_packet(first, out)
    assert not (out / "history").exists()
    black = _write_gray(tmp_path / "black.png", np.zeros((512, 512), dtype=np.uint8))
    bad = _write_edit_job(tmp_path / "bad.json", tmp_path / "b.png", mask_path=black)
    with pytest.raises(PipelineError, match="白い画素"):
        handoff_job.write_packet(bad, out)
    assert _packet_hashes(out) == before
    path, request, digest = handoff_job.write_packet(later, out)
    assert digest == sha256(path)
    assert {p.name for p in (out / "inputs").iterdir()} == {"mask.png", "base.png"}
    assert all(sha256(out / row["file"]) == row["sha256"] for row in request["inputs"])
    assert _packet_hashes(out / "history" / "request_001") == before
    handoff_job.write_packet(later, out)
    assert not (out / "history" / "request_002").exists()


@pytest.mark.parametrize("at", range(1, 7))
def test_request_replacement_failure_restores_previous_inputs(tmp_path, monkeypatch, at):
    _, later, out = _packet_versions(tmp_path)
    previous = _packet_hashes(out)
    original, calls = Path.replace, []

    def interrupt(source, target):
        if source.parent == out or Path(target).parent == out:
            calls.append(source.name)
            if len(calls) == at:
                raise OSError("failed to move packet file")
        return original(source, target)

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(OSError, match="failed to move"):
        handoff_job.write_packet(later, out)
    assert _packet_hashes(out) == previous
    assert not (out / "history").exists()


def test_request_detects_an_image_changed_after_inspection(tmp_path, monkeypatch):
    _, later, out = _packet_versions(tmp_path)
    previous = _packet_hashes(out)
    original = handoff_job._inspect_image

    def change_after_read(path):
        info = original(path)
        Image.new("RGB", (512, 512), "red").save(path)
        return info

    monkeypatch.setattr(handoff_job, "_inspect_image", change_after_read)
    with pytest.raises(PipelineError, match="準備中"):
        handoff_job.write_packet(later, out)
    assert _packet_hashes(out) == previous


def test_locked_or_unrelated_packet_is_left_alone(tmp_path):
    from mv_pipeline.runner import project_lock

    _, later, out = _packet_versions(tmp_path)
    previous = _packet_hashes(out)
    with project_lock(out), pytest.raises(PipelineError):
        handoff_job.write_packet(later, out)
    assert _packet_hashes(out) == previous
    elsewhere = tmp_path / "another"
    (elsewhere / "inputs").mkdir(parents=True)
    original = elsewhere / "inputs" / "drawing.txt"
    original.write_text("keep", encoding="utf-8")
    with pytest.raises(PipelineError, match="--out"):
        handoff_job.write_packet(later, elsewhere)
    assert original.read_text("utf-8") == "keep" and not (elsewhere / "request.json").exists()


def test_validation_guards_and_base_sha256_check(tmp_path):
    # 300×300 の元絵は手元で停止
    small = _write_rgb(tmp_path / "small.png", np.full((300, 300, 3), 80, dtype=np.uint8))
    j_small = _write_edit_job(tmp_path / "j_small.json", small, [[50, 50, 150, 150]])
    with pytest.raises(PipelineError, match="512"):
        handoff_job.write_packet(j_small, out=tmp_path / "p_small")

    # 白画素 0 のマスクは手元で停止
    ok_img = _write_rgb(tmp_path / "ok.png", np.full((512, 512, 3), 80, dtype=np.uint8))
    black_mask = _write_gray(tmp_path / "black.png", np.zeros((512, 512), dtype=np.uint8))
    j_black = _write_edit_job(tmp_path / "j_black.json", ok_img, regions=None, mask_path=black_mask)
    with pytest.raises(PipelineError, match="白い画素"):
        handoff_job.write_packet(j_black, out=tmp_path / "p_black")

    # 空 prompt の edit は停止
    j_empty = _write_edit_job(tmp_path / "j_empty.json", ok_img, [[100, 100, 200, 200]], prompt="   ")
    with pytest.raises(PipelineError, match="prompt"):
        handoff_job.write_packet(j_empty, out=tmp_path / "p_empty")

    # upscale に prompt / aspect_ratio を付けると停止
    j_up = tmp_path / "j_up.json"
    j_up.write_text(json.dumps({
        "schema_version": "image-job/0.1", "kind": "upscale", "prompt": "make sharper",
        "inputs": [{"role": "base", "path": ok_img.name}],
    }), encoding="utf-8")
    with pytest.raises(PipelineError, match="upscale"):
        handoff_job.write_packet(j_up, out=tmp_path / "p_up")

    # 依頼後に元絵を書き換えると check --job が sha256 不一致で停止
    base_mut = _write_rgb(tmp_path / "mut.png", np.full((512, 512, 3), 100, dtype=np.uint8))
    j_mut = _write_edit_job(tmp_path / "j_mut.json", base_mut, [[128, 128, 384, 384]])
    adapter = _write_adapter(tmp_path / "st.json", sends_data=False)
    code, _, err = run_cli("handoff", "run", j_mut, "--adapter", adapter, "--out", tmp_path / "p_mut")
    assert code == 0, err
    _write_rgb(base_mut, np.full((512, 512, 3), 150, dtype=np.uint8))  # 依頼後に元絵を改変
    code, _, err = run_cli("handoff", "check", "--job", tmp_path / "p_mut")
    assert code == 1 and "sha256" in err

    # マスクのみの依頼は check --job に --region が要る
    white_mask = np.zeros((512, 512), dtype=np.uint8)
    white_mask[128:384, 128:384] = 255
    mask_only = _write_gray(tmp_path / "m_only.png", white_mask)
    j_monly = _write_edit_job(tmp_path / "j_monly.json", ok_img, regions=None, mask_path=mask_only)
    code, _, err = run_cli("handoff", "run", j_monly, "--adapter", adapter, "--out", tmp_path / "p_monly")
    assert code == 0, err
    code, _, err = run_cli("handoff", "check", "--job", tmp_path / "p_monly")
    assert code == 1 and "--region" in err
    code, chk_ok, err = run_cli("handoff", "check", "--job", tmp_path / "p_monly", "--region", "128,128,384,384")
    assert code == 0 and chk_ok["status"] == "pass", err
