"""mv handoff request / run / take / check --job の合成素材テスト（ネットワーク送信なし）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fx_synth import run_cli
from mv_pipeline import handoff_job
from mv_pipeline.io import PipelineError, sha256

REPO = Path(__file__).resolve().parents[1]
STANDIN = REPO / "scripts" / "image_standin.py"


def _write_rgb(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB").save(path, format="PNG")
    return path


def _write_rgba(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGBA").save(path, format="PNG")
    return path


def _write_adapter(path: Path, *, sends_data: bool = False, extra_args=()) -> Path:
    cfg = {
        "tool": "image-standin",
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


def _write_edit_job(path: Path, base_path: Path, regions, *, settings=None, sha=None, prompt="change inside mask") -> Path:
    inp = {"role": "base", "path": base_path.name}
    if sha is not None:
        inp["sha256"] = sha
    job = {
        "schema_version": "image-job/0.1",
        "kind": "edit",
        "prompt": prompt,
        "inputs": [inp],
        "regions": regions,
        "settings": settings or {},
    }
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_request_run_and_check_end_to_end_with_standin(tmp_path):
    rng = np.random.default_rng(101)
    base = rng.integers(20, 200, (96, 128, 3), dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    job_path = _write_edit_job(tmp_path / "edit.json", base_path, [[32, 24, 96, 72]], sha=sha256(base_path))
    adapter_path = _write_adapter(tmp_path / "standin.json", sends_data=False)

    # 1. request: 送らずに束と白黒マスク PNG を書く
    code, req_out, err = run_cli("handoff", "request", job_path, "--out", tmp_path / "pkt")
    assert code == 0, err
    assert req_out["kind"] == "edit" and req_out["crop_box"] is None and len(req_out["inputs"]) == 2
    mask = np.asarray(Image.open(tmp_path / "pkt" / "inputs" / "mask.png"))
    assert mask.shape == (96, 128) and int(mask[40, 60]) == 255 and int(mask[5, 5]) == 0

    # 2. run: standin アダプタを実行し、2 回目はキャッシュを再利用（再起動しない）
    code, res1, err = run_cli("handoff", "run", job_path, "--adapter", adapter_path, "--out", tmp_path / "pkt")
    assert code == 0, err
    assert res1["status"] == "ok" and res1["cached"] is False and len(res1["outputs"]) == 1
    assert res1["outputs"][0]["pixel_sha256"]

    # アダプタを --leak に差し替えても、同じ依頼ならキャッシュが返って再実行されない
    leak_adapter = _write_adapter(tmp_path / "leak.json", sends_data=False, extra_args=["--leak"])
    code, res2, err = run_cli("handoff", "run", job_path, "--adapter", leak_adapter, "--out", tmp_path / "pkt")
    assert code == 0, err
    assert res2["cached"] is True and res2["outputs"][0]["sha256"] == res1["outputs"][0]["sha256"]

    # 3. check --job: 範囲内だけ変わっているので pass、--restore で復元画も書ける
    restored_path = tmp_path / "restored.png"
    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt", "--restore", restored_path, "--feather", "4")
    assert code == 0, err
    assert chk["status"] == "pass" and chk["outside_changed"] == 0 and chk["inside_changed"] > 0
    assert restored_path.is_file()

    # 4. --force で leak アダプタを再実行 → check --job が fail（終了コード 1）になる
    code, res3, err = run_cli("handoff", "run", job_path, "--adapter", leak_adapter, "--out", tmp_path / "pkt", "--force")
    assert code == 0, err
    assert res3["cached"] is False
    code, chk_fail, err = run_cli("handoff", "check", "--job", tmp_path / "pkt")
    assert code == 1 and chk_fail["status"] == "fail" and chk_fail["outside_changed"] > 0


def test_sends_data_requires_allow_send(tmp_path):
    base = np.full((64, 64, 3), 100, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    job_path = _write_edit_job(tmp_path / "edit.json", base_path, [[16, 16, 48, 48]])
    send_adapter = _write_adapter(tmp_path / "send.json", sends_data=True)

    # --allow-send 無しでは起動前に止まる
    code, _, err = run_cli("handoff", "run", job_path, "--adapter", send_adapter, "--out", tmp_path / "pkt")
    assert code == 1 and "--allow-send" in err
    assert not (tmp_path / "pkt" / "result.json").exists()

    # --allow-send 有りなら起動できる
    code, res, err = run_cli("handoff", "run", job_path, "--adapter", send_adapter, "--out", tmp_path / "pkt", "--allow-send")
    assert code == 0 and res["status"] == "ok", err


def test_large_image_auto_crop_and_paste_back_lossless(tmp_path):
    """2048 px を超える大画像（2400×2400）を 1024² に切り出して送り、拡縮なしで元絵へ貼り戻して検査・復元する。"""
    base = np.zeros((2400, 2400, 3), dtype=np.uint8)
    base[:, :, 0] = 40
    base[:, :, 1] = 80
    base[:, :, 2] = 120
    # 切り出し外にも目印の模様を置く
    base[100:200, 100:200] = [250, 240, 10]
    base_path = _write_rgb(tmp_path / "tex4k.png", base)
    # 中央付近の 300×240 を変更範囲にする
    job_path = _write_edit_job(tmp_path / "crop_job.json", base_path, [[1050, 1080, 1350, 1320]])
    adapter_path = _write_adapter(tmp_path / "standin.json", sends_data=False, extra_args=["--fill", "210,30,190"])

    code, req_out, err = run_cli("handoff", "request", job_path, "--out", tmp_path / "pkt")
    assert code == 0, err
    crop_box = req_out["crop_box"]
    assert crop_box is not None
    assert crop_box[2] - crop_box[0] == 1024 and crop_box[3] - crop_box[1] == 1024
    assert req_out["inputs"][0]["size"] == [1024, 1024]

    code, res, err = run_cli("handoff", "run", job_path, "--adapter", adapter_path, "--out", tmp_path / "pkt")
    assert code == 0 and res["outputs"][0]["size"] == [1024, 1024], err

    restored_path = tmp_path / "restored_full.png"
    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt", "--restore", restored_path, "--feather", "8")
    assert code == 0, err
    assert chk["status"] == "pass" and chk["outside_changed"] == 0 and chk["inside_changed"] > 0

    restored = np.asarray(Image.open(restored_path))
    assert restored.shape == (2400, 2400, 3)
    # 切り出し外の目印も、切り出し内かつ範囲外も 1 ビットも変わらず元絵のまま
    assert (restored[100:200, 100:200] == base[100:200, 100:200]).all()
    assert (restored[crop_box[1] + 5, crop_box[0] + 5] == base[crop_box[1] + 5, crop_box[0] + 5]).all()
    # 範囲の芯は standin の色が入っている
    assert tuple(restored[1200, 1200]) == (210, 30, 190)


def test_alpha_flattening_and_restoration(tmp_path):
    """透過あり元絵は不透明 PNG として束に出し、--restore で元のアルファチャンネルを復元する。"""
    rgba = np.zeros((80, 80, 4), dtype=np.uint8)
    rgba[10:70, 10:70, :3] = [60, 140, 200]
    rgba[10:70, 10:70, 3] = 255
    rgba[0:10, :, 3] = 0  # 上端は完全透過
    base_path = _write_rgba(tmp_path / "sprite.png", rgba)
    job_path = _write_edit_job(tmp_path / "alpha_job.json", base_path, [[25, 25, 55, 55]])
    adapter_path = _write_adapter(tmp_path / "standin.json", sends_data=False, extra_args=["--fill", "250,180,20"])

    code, req_out, err = run_cli("handoff", "request", job_path, "--out", tmp_path / "pkt")
    assert code == 0 and req_out["inputs"][0]["flattened_alpha"] is True, err
    sent_base = Image.open(tmp_path / "pkt" / "inputs" / "base.png")
    assert sent_base.mode == "RGB"

    code, _, err = run_cli("handoff", "run", job_path, "--adapter", adapter_path, "--out", tmp_path / "pkt")
    assert code == 0, err

    restored_path = tmp_path / "sprite_restored.png"
    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt", "--restore", restored_path, "--feather", "2")
    assert code == 0 and chk["status"] == "pass", err
    out_img = Image.open(restored_path)
    assert out_img.mode == "RGBA"
    out_arr = np.asarray(out_img)
    assert (out_arr[:, :, 3] == rgba[:, :, 3]).all()


def test_take_manual_result_and_check(tmp_path):
    """アプリや手作業で作った画像を mv handoff take で取り込み、そのまま check --job に通せる。"""
    base = np.full((64, 64, 3), 90, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    manual = base.copy()
    manual[20:44, 20:44] = [10, 200, 120]
    manual_path = _write_rgb(tmp_path / "from_app.png", manual)
    job_path = _write_edit_job(tmp_path / "manual_job.json", base_path, [[16, 16, 48, 48]])

    code, taken, err = run_cli(
        "handoff", "take", job_path, "--from", manual_path, "--out", tmp_path / "pkt",
        "--tool", "gemini-app", "--model", "nano-banana-3",
    )
    assert code == 0, err
    assert taken["status"] == "ok" and taken["tool"]["name"] == "gemini-app" and len(taken["outputs"]) == 1

    code, chk, err = run_cli("handoff", "check", "--job", tmp_path / "pkt")
    assert code == 0 and chk["status"] == "pass", err


def test_blocked_result_and_validation_errors(tmp_path):
    base = np.full((64, 64, 3), 120, dtype=np.uint8)
    base_path = _write_rgb(tmp_path / "base.png", base)
    job_path = _write_edit_job(tmp_path / "blk.json", base_path, [[16, 16, 48, 48]])
    blk_adapter = _write_adapter(tmp_path / "block.json", sends_data=False, extra_args=["--block", "safety_filter"])

    code, res, err = run_cli("handoff", "run", job_path, "--adapter", blk_adapter, "--out", tmp_path / "pkt")
    assert code == 1 and res["status"] == "blocked" and res["reason"] == "safety_filter"

    # sha256 不一致の入力は束書き出し前に停止
    bad_job = _write_edit_job(tmp_path / "bad_sha.json", base_path, [[16, 16, 48, 48]], sha="0" * 64)
    with pytest.raises(PipelineError, match="sha256"):
        handoff_job.write_packet(bad_job, out=tmp_path / "bad_pkt")

    # 切り出しサイズが合わないときの check --job（allow_resize 無しは fail、有りは warn）
    resize_adapter = _write_adapter(tmp_path / "resize.json", sends_data=False, extra_args=["--resize", "512x512"])
    big = np.full((2200, 2200, 3), 100, dtype=np.uint8)
    big_path = _write_rgb(tmp_path / "big.png", big)
    # 中心 1024 の切り出し枠 [512, 512, 1536, 1536] の偶数境界に揃えた範囲（2x 縮小・拡大で境界にじみが起きない）
    big_job = _write_edit_job(tmp_path / "big_job.json", big_path, [[900, 900, 1148, 1148]])
    code, _, err = run_cli("handoff", "run", big_job, "--adapter", resize_adapter, "--out", tmp_path / "big_pkt")
    assert code == 0, err
    code, fail_chk, _ = run_cli("handoff", "check", "--job", tmp_path / "big_pkt")
    assert code == 1 and fail_chk["status"] == "fail"
    code, warn_chk, err = run_cli("handoff", "check", "--job", tmp_path / "big_pkt", "--allow-resize")
    assert code == 0 and warn_chk["status"] == "warn", err
