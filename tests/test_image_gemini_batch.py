"""scripts/image_gemini_batch.py の単体テスト（モック HTTP・ローカル 127.0.0.1 のみ。外部 API へは一切送信しない）。"""
import base64
import hashlib
import http.server
import importlib.util
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import handoff_job, handoff_packet, handoff_unpack

REPO = Path(__file__).resolve().parents[1]


def _load_batch_mod():
    spec = importlib.util.spec_from_file_location("image_gemini_batch", REPO / "scripts" / "image_gemini_batch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png_bytes(w: int, h: int, color=(40, 80, 120), mode="RGB") -> bytes:
    buf = io.BytesIO()
    if mode == "RGBA":
        arr = np.full((h, w, 4), color, dtype=np.uint8)
    elif mode == "L":
        arr = np.full((h, w), color if isinstance(color, int) else color[0], dtype=np.uint8)
    else:
        arr = np.full((h, w, 3), color, dtype=np.uint8)
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize(("mode", "color", "lossless"), [
    ("RGB", (83, 40, 120), False),
    ("RGB", (83, 40, 120), True),
    ("RGBA", (83, 40, 120, 117), False),
])
def test_webp_result_dimensions(mode, color, lossless):
    buf = io.BytesIO()
    Image.new(mode, (37, 19), color).save(buf, format="WEBP", lossless=lossless)
    assert _load_batch_mod().gc.image_dimensions(buf.getvalue()) == [37, 19]


@pytest.mark.parametrize("response", [
    {"usageMetadata": {"promptTokenCount": 52, "candidatesTokenCount": 100, "thoughtsTokenCount": 0, "totalTokenCount": 152}},
    {"usage_metadata": {"prompt_token_count": 52, "candidates_token_count": 100, "thoughts_token_count": 0, "total_token_count": 152}},
])
def test_result_usage_survives_asset_registration(response):
    from mv_pipeline.handoff_assets import _flatten_generation_params

    result = {"request_sha256": "a" * 64, "usage": _load_batch_mod()._extract_gc_usage(response)}
    params = _flatten_generation_params({}, result, "b" * 64)
    assert params["total_input_tokens"] == 52
    assert params["total_output_tokens"] == 100
    assert params["total_thought_tokens"] == 0
    assert params["total_tokens"] == 152


def test_collection_requires_image_bytes_for_success(tmp_path):
    inline = {"mimeType": "image/png", "data": base64.b64encode(b"no image available").decode("ascii")}
    response = {"response": {"candidates": [{"content": {"parts": [{"inlineData": inline}]}}]}}
    item = {"kind": "generate", "request_sha256": "a" * 64, "key": "packet"}
    result = _load_batch_mod()._stage_packet_result(item, response, "batches/test", "model", "", 0.0, tmp_path)
    assert result["status"] == "failed"
    assert result["outputs"] == []
    assert not (tmp_path / "outputs").exists()


class _FakeResponse:
    def __init__(self, status: int, body: bytes, headers: dict | None = None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _make_packet(
    tmp_path: Path,
    name: str,
    kind: str = "generate",
    prompt: str = "anime character front view",
    size: tuple[int, int] = (512, 512),
    settings: dict | None = None,
) -> tuple[Path, str]:
    w, h = size
    pkt = tmp_path / name
    (pkt / "inputs").mkdir(parents=True, exist_ok=True)
    inputs = []
    if kind != "generate":
        base_bytes = _png_bytes(w, h, (50, 60, 70))
        (pkt / "inputs" / "base.png").write_bytes(base_bytes)
        inputs.append({"role": "base", "file": "inputs/base.png", "size": [w, h], "sha256": hashlib.sha256(base_bytes).hexdigest()})
    if kind == "edit":
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[128:256, 128:256] = 255
        buf = io.BytesIO()
        Image.fromarray(mask, mode="L").save(buf, format="PNG")
        (pkt / "inputs" / "mask.png").write_bytes(buf.getvalue())
        inputs.append({"role": "mask", "file": "inputs/mask.png", "size": [w, h], "sha256": hashlib.sha256(buf.getvalue()).hexdigest()})
    req = {
        "schema_version": "image-job-request/0.1",
        "kind": kind,
        "prompt": prompt,
        "inputs": inputs,
        "settings": settings or {},
        "expected": {},
        "output_format": "PNG",
    }
    raw = json.dumps(req, ensure_ascii=False).encode("utf-8")
    (pkt / "request.json").write_bytes(raw)
    return pkt, hashlib.sha256(raw).hexdigest()


def test_dry_run_allow_send_guard_and_upscale_request(tmp_path, monkeypatch, capsys):
    mod = _load_batch_mod()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    p1, sha1 = _make_packet(tmp_path, "pkt_gen", kind="generate", prompt="portrait sheet", settings={"aspect_ratio": "16:9", "image_size": "2K"})
    p2, _ = _make_packet(tmp_path, "pkt_edit", kind="edit", prompt="change eye color", size=(512, 512))
    state = tmp_path / "batch_state.json"

    # --dry-run は鍵不要・無送信・base64 伏せ字・state 未作成
    rc = mod.main(["submit", "--state", str(state), "--packet", str(p1), "--packet", str(p2), "--dry-run"])
    assert rc == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True
    assert preview["endpoint"].endswith("/models/gemini-nano-banana-3:batchGenerateContent")
    assert preview["mode"] == "inline"
    assert preview["item_count"] == 2
    assert preview["items"][0]["request_sha256"] == sha1
    assert preview["items"][0]["request"]["generationConfig"]["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "2K"}
    assert preview["items"][1]["request"]["contents"][0]["parts"][0]["inlineData"]["data"].startswith("<base64 ")
    assert not state.exists()

    # --allow-send 無しは終了コード 2 で拒否
    rc_no = mod.main(["submit", "--state", str(state), "--packet", str(p1)])
    assert rc_no == 2
    assert "--allow-send" in capsys.readouterr().err
    assert not state.exists()

    # upscale は指示文なしの task で送り、generateContent に無い 8K は送信前に拒否
    p_up, _ = _make_packet(tmp_path, "pkt_up", kind="upscale", prompt="")
    entry = mod.build_batch_entries([p_up])[0][0]["gc_request"]
    assert entry["generationConfig"]["imageConfig"] == {"imageSize": "2K", "task": "UPSCALE"}
    assert [list(part) for part in entry["contents"][0]["parts"]] == [["inlineData"]]
    p_8k, _ = _make_packet(tmp_path, "pkt_8k", kind="upscale", prompt="", settings={"image_size": "8K"})
    with pytest.raises(ValueError, match="4K"):
        mod.build_batch_entries([p_8k])


def test_inline_submit_status_collect_cache_and_history_archive(tmp_path):
    mod = _load_batch_mod()
    # 本物の mv handoff request パケット（edit）と generate パケットを混在させる
    base_img = tmp_path / "base.png"
    base_img.write_bytes(_png_bytes(512, 512, (60, 70, 80)))
    job_path = tmp_path / "edit_job.json"
    job_path.write_text(json.dumps({
        "schema_version": "image-job/0.1",
        "kind": "edit",
        "prompt": "brighten box",
        "inputs": [{"role": "base", "path": str(base_img)}],
        "regions": [[128, 128, 256, 256]],
    }), encoding="utf-8")
    pkt_edit = tmp_path / "pkt_edit"
    _, _, sha_edit = handoff_job.write_packet(job_path, out=pkt_edit)
    pkt_gen, sha_gen = _make_packet(tmp_path, "pkt_gen", kind="generate", prompt="three-view sheet")

    # 返却する画像（edit の範囲内だけ変更＋範囲外 1 画素ドリフトさせ、check --job --restore まで検証）
    edit_arr = np.full((512, 512, 3), (60, 70, 80), dtype=np.uint8)
    edit_arr[150:220, 150:220] = (200, 180, 90)
    edit_arr[10, 10] = (120, 70, 80)  # 範囲外ドリフト
    buf = io.BytesIO()
    Image.fromarray(edit_arr, mode="RGB").save(buf, format="PNG")
    edit_out_png = buf.getvalue()
    gen_out_png = _png_bytes(512, 512, (10, 150, 220))
    thought_png = _png_bytes(64, 64, (255, 0, 0))

    state = tmp_path / "batch_state.json"
    calls = []

    def fake_open(req, timeout=None):
        calls.append((req.get_method(), req.full_url))
        if req.get_method() == "POST" and req.full_url.endswith(":batchGenerateContent"):
            body = json.loads(req.data.decode("utf-8"))
            reqs = body["batch"]["input_config"]["requests"]["requests"]
            assert len(reqs) == 2
            return _FakeResponse(200, json.dumps({
                "name": "batches/test-inline-001",
                "metadata": {"state": "JOB_STATE_PENDING"},
            }).encode("utf-8"))
        if req.get_method() == "GET" and req.full_url.endswith("/v1beta/batches/test-inline-001"):
            # 1 回目の GET は RUNNING、2 回目以降は SUCCEEDED
            get_count = sum(1 for m, _ in calls if m == "GET")
            if get_count == 1:
                return _FakeResponse(200, json.dumps({
                    "name": "batches/test-inline-001",
                    "done": False,
                    "metadata": {"state": "JOB_STATE_RUNNING"},
                }).encode("utf-8"))
            resp = {
                "name": "batches/test-inline-001",
                "done": True,
                "metadata": {"state": "JOB_STATE_SUCCEEDED"},
                "response": {
                    "inlinedResponses": {
                        "inlinedResponses": [
                            {
                                "metadata": {"key": "item_000"},
                                "response": {
                                    "candidates": [{"content": {"parts": [
                                        {"thought": True, "thoughtSignature": "S" * 200, "inlineData": {"mimeType": "image/png", "data": base64.b64encode(thought_png).decode()}},
                                        {"text": "edited"},
                                        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(edit_out_png).decode()}},
                                    ]}}],
                                    "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 1120, "totalTokenCount": 1420},
                                },
                            },
                            {
                                "metadata": {"key": "item_001"},
                                "response": {
                                    "candidates": [{"content": {"parts": [
                                        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(gen_out_png).decode()}},
                                    ]}}],
                                    "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 1120, "totalTokenCount": 1170},
                                },
                            },
                        ]
                    }
                },
            }
            return _FakeResponse(200, json.dumps(resp).encode("utf-8"))
        raise AssertionError(f"unexpected request: {req.get_method()} {req.full_url}")

    # 検証できない古い結果は送信対象になり、正常回収時に退避される。
    old_result = b"{}\n"
    (pkt_edit / "result.json").write_bytes(old_result)
    # 1. submit
    sub_res, rc = mod.submit_batch([pkt_edit, pkt_gen], state, api_key="SECRET_KEY_123", opener=fake_open)
    assert rc == 0 and sub_res["submitted"] is True and sub_res["batch_name"] == "batches/test-inline-001"
    assert "SECRET_KEY_123" not in state.read_text(encoding="utf-8")
    state_before = state.read_bytes()
    with pytest.raises(ValueError, match="既に"):
        mod.submit_batch([pkt_edit, pkt_gen], state, api_key="SECRET_KEY_123", opener=fake_open)
    assert state.read_bytes() == state_before and len(calls) == 1

    # 2. collect 1 回目（まだ RUNNING → exit code 3、パケットには未書き込み）
    col_wait, rc_wait = mod.collect_batch(state, api_key="SECRET_KEY_123", opener=fake_open)
    assert rc_wait == 3 and col_wait["collected"] is False and col_wait["state"] == "JOB_STATE_RUNNING"
    assert (pkt_edit / "result.json").read_bytes() == old_result

    # 3. collect 2 回目（SUCCEEDED → 各パケットへ書き出し、schema 適合 & thought 除外 & signature 伏せ字）
    col_ok, rc_ok = mod.collect_batch(state, api_key="SECRET_KEY_123", opener=fake_open)
    assert rc_ok == 0 and col_ok["collected"] is True and col_ok["ok"] == 2
    r_edit = handoff_job.read_result(pkt_edit / "result.json", sha_edit)
    r_gen = handoff_job.read_result(pkt_gen / "result.json", sha_gen)
    assert r_edit["status"] == "ok" and (pkt_edit / r_edit["outputs"][0]["file"]).read_bytes() == edit_out_png
    assert r_gen["status"] == "ok" and (pkt_gen / r_gen["outputs"][0]["file"]).read_bytes() == gen_out_png
    assert "cost" not in r_edit and "price" not in r_edit
    raw_saved = json.loads((pkt_edit / "response_raw.json").read_text(encoding="utf-8"))
    parts0 = raw_saved["response"]["candidates"][0]["content"]["parts"]
    assert parts0[0]["thoughtSignature"] == "<signature 200 chars>"
    assert parts0[2]["inlineData"]["data"].startswith("<base64 ")

    # 4. 回収した edit パケットをそのまま mv handoff check --job --restore へ通せる
    restored = tmp_path / "restored.png"
    chk, _ = handoff_job.check_from_job(pkt_edit, out=tmp_path / "chk_out", restore=restored)
    assert chk["status"] == "fail"  # 生出力は範囲外 1 画素ドリフトを検知
    assert restored.is_file()
    restored_arr = np.asarray(Image.open(restored).convert("RGB"))
    assert tuple(restored_arr[10, 10]) == (60, 70, 80)  # 範囲外は復元済み

    # 5. 既に ok のパケットは再 submit でスキップされる（二重課金防止）
    sub_again, rc_again = mod.submit_batch([pkt_edit, pkt_gen], state, api_key="SECRET_KEY_123", opener=fake_open)
    assert rc_again == 0 and sub_again["submitted"] is False and sub_again["skipped_count"] == 2

    # 6. 同じ応答の再 collect は既に保存した結果を再利用する。
    first_result = (pkt_edit / "result.json").read_bytes()
    col_again, rc_col_again = mod.collect_batch(state, api_key="SECRET_KEY_123", opener=fake_open)
    assert rc_col_again == 0
    assert (pkt_edit / "history" / "run_001" / "result.json").read_bytes() == old_result
    assert (pkt_edit / "result.json").read_bytes() == first_result
    assert not (pkt_edit / "history" / "run_002").exists()
    damaged = pkt_gen / r_gen["outputs"][0]["file"]
    damaged.write_bytes(b"incomplete")
    entries, skipped = mod.build_batch_entries([pkt_edit, pkt_gen])
    assert [e["packet_dir"] for e in entries] == [str(pkt_gen)] and len(skipped) == 1
    damaged.unlink()
    entries, _ = mod.build_batch_entries([pkt_gen])
    assert len(entries) == 1
    assert mod.collect_batch(state, api_key="SECRET_KEY_123", opener=fake_open)[1] == 0
    assert damaged.read_bytes() == gen_out_png

    # 送信後に更新されたパケットに古いバッチの結果を取り込まない。
    with (pkt_edit / "request.json").open("ab") as f:
        f.write(b"\n")
    summary, code = mod.collect_batch(state, api_key="SECRET_KEY_123", opener=fake_open)
    assert code == 1 and [("依頼が変更" in (i["reason"] or "")) for i in summary["items"]].count(True) == 1
    assert (pkt_edit / "result.json").read_bytes() == first_result


def test_file_mode_resumable_upload_jsonl_download_and_layers_unpack(tmp_path):
    mod = _load_batch_mod()
    pkt_layers, sha_layers = _make_packet(tmp_path, "pkt_layers", kind="layers", prompt="", size=(64, 64))
    bg_png = _png_bytes(64, 64, (40, 50, 60, 255), mode="RGBA")
    fg_arr = np.zeros((64, 64, 4), dtype=np.uint8)
    fg_arr[16:48, 16:48] = (200, 100, 50, 255)
    buf = io.BytesIO()
    Image.fromarray(fg_arr, mode="RGBA").save(buf, format="PNG")
    fg_png = buf.getvalue()

    state = tmp_path / "file_batch.json"
    upload_url = "https://generativelanguage.googleapis.com/upload/v1beta/files?upload_id=abc123"
    seen = []

    def fake_open(req, timeout=None):
        seen.append((req.get_method(), req.full_url, req.headers.get("X-goog-api-key")))
        if req.full_url == "https://generativelanguage.googleapis.com/upload/v1beta/files":
            return _FakeResponse(200, b"", headers={"x-goog-upload-url": upload_url})
        if req.full_url == upload_url:
            lines = [json.loads(ln) for ln in req.data.decode("utf-8").splitlines() if ln.strip()]
            assert len(lines) == 1 and lines[0]["key"] == "item_000"
            return _FakeResponse(200, json.dumps({"file": {"name": "files/input-jsonl-99"}}).encode("utf-8"))
        if req.full_url.endswith(":batchGenerateContent"):
            body = json.loads(req.data.decode("utf-8"))
            assert body["batch"]["input_config"] == {"file_name": "files/input-jsonl-99"}
            return _FakeResponse(200, json.dumps({"name": "batches/file-job-77", "metadata": {"state": "JOB_STATE_PENDING"}}).encode("utf-8"))
        if req.full_url.endswith("/v1beta/batches/file-job-77"):
            return _FakeResponse(200, json.dumps({
                "name": "batches/file-job-77",
                "done": True,
                "metadata": {"state": "JOB_STATE_SUCCEEDED"},
                "response": {"responsesFile": "files/output-jsonl-77"},
            }).encode("utf-8"))
        if req.full_url == "https://generativelanguage.googleapis.com/download/v1beta/files/output-jsonl-77:download?alt=media":
            line = json.dumps({
                "key": "item_000",
                "response": {
                    "candidates": [{"content": {"parts": [
                        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(bg_png).decode()}},
                        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(fg_png).decode()}},
                    ]}}],
                },
            }) + "\n"
            return _FakeResponse(200, line.encode("utf-8"))
        raise AssertionError(f"unexpected: {req.full_url}")

    sub, rc = mod.submit_batch([pkt_layers], state, api_key="KEY_FILE", mode="file", opener=fake_open)
    assert rc == 0 and sub["mode"] == "file" and sub["batch_name"] == "batches/file-job-77"
    col, rc2 = mod.collect_batch(state, api_key="KEY_FILE", opener=fake_open)
    assert rc2 == 0 and col["ok"] == 1
    r = handoff_job.read_result(pkt_layers / "result.json", sha_layers)
    assert len(r["outputs"]) == 2 and r["outputs"][0]["file"] == "outputs/layer_00.png"

    # 回収した layers パケットをそのまま mv handoff unpack へ通せる
    unpacked, _ = handoff_unpack.unpack_packet(pkt_layers, out=tmp_path / "unpacked_layers")
    assert unpacked["kind"] == "layers" and unpacked["layer_count"] == 2 and unpacked["layer_00_is_background"] is True


def test_result_keys_are_unique_and_reordered_rows_reach_their_packet(tmp_path):
    mod = _load_batch_mod()
    requests = [_make_packet(tmp_path, f"packet{i}") for i in range(2)]
    state = tmp_path / "batch.json"
    state.write_text(json.dumps({
        "batch_name": "batches/keyed", "items": [
            {"key": f"item_{i:03d}", "packet_dir": str(packet), "request_sha256": sha, "kind": "generate"}
            for i, (packet, sha) in enumerate(requests)
        ],
    }))
    rows = [{"key": "item_001", "error": {"message": "second"}}] * 2
    def opener(req, timeout):
        return _FakeResponse(200, json.dumps({
            "done": True, "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
            "response": {"inlinedResponses": rows},
        }).encode())

    with pytest.raises(ValueError, match="重複"):
        mod.collect_batch(state, "mock-key", opener=opener)
    assert all(not (packet / "result.json").exists() for packet, _ in requests)
    rows[1] = {"key": "item_000", "error": {"message": "first"}}
    result, rc = mod.collect_batch(state, "mock-key", opener=opener)
    assert rc == 1 and result["state"] == "JOB_STATE_SUCCEEDED"
    assert "first" in result["items"][0]["reason"] and "second" in result["items"][1]["reason"]
    assert mod._extract_batch_state({"done": True, "metadata": {"state": "BATCH_STATE_RUNNING"},
                                     "error": {"code": 1}}) == "JOB_STATE_CANCELLED"


def test_uncertain_submission_reserves_state_but_confirmed_refusal_can_retry(tmp_path):
    mod = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "packet")
    state = tmp_path / "batch.json"

    def refused(req, timeout):
        return _FakeResponse(400, b'{"error":{"message":"invalid request"}}')

    def timeout_after_post(req, timeout):
        raise TimeoutError("lost response")

    with pytest.raises(RuntimeError, match="HTTP 400"):
        mod.submit_batch([packet], state, "mock-key", opener=refused)
    assert not state.exists()
    with pytest.raises(mod.ext.UncertainSend, match="不明"):
        mod.submit_batch([packet], state, "mock-key", opener=timeout_after_post)
    assert json.loads(state.read_text(encoding="utf-8"))["state"] == "SUBMITTING"
    with pytest.raises(ValueError, match="既に"):
        mod.submit_batch([packet], state, "mock-key", opener=refused)


def _created(name="batches/one"):
    return _FakeResponse(200, json.dumps({"name": name, "metadata": {"state": "JOB_STATE_PENDING"}}).encode())


def _succeeded(count, usage=True):
    data = base64.b64encode(_png_bytes(8, 8)).decode("ascii")
    row = {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": data}}]}}],
           **({"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 40, "totalTokenCount": 50}} if usage else {})}
    return _FakeResponse(200, json.dumps({"name": "batches/one", "done": True, "metadata": {"state": "JOB_STATE_SUCCEEDED"}, "response": {
        "inlinedResponses": [{"metadata": {"key": f"item_{n:03d}"}, "response": row} for n in range(count)]}}).encode())


def test_cost_limit_holds_before_the_usage_is_known(tmp_path):
    mod = _load_batch_mod()
    packets = [_make_packet(tmp_path, f"p{n}")[0] for n in range(5)]
    prices = {"models": {mod.DEFAULT_MODEL: {"per_million_output_tokens": 1000}}}
    posts = []

    def submit(n, **limits):
        with mod.ext.Budget(tmp_path / "ledger.sqlite", prices=prices, **limits) as budget:
            return mod.submit_batch([packets[n]], tmp_path / f"s{n}.json", "KEY", budget=budget,
                                    opener=lambda req, timeout: (posts.append(n), _created(f"batches/b{n}"))[1])

    submit(0, max_cost=1)
    for n in range(1, 5):
        with pytest.raises(mod.ext.BudgetExceeded, match="--tokens-per-call"):
            submit(n, max_cost=1)
        assert not (tmp_path / f"s{n}.json").exists() and not (packets[n] / mod.NOTE_NAME).exists()
    submit(1, max_cost=1, tokens_per_call=400)
    with pytest.raises(mod.ext.BudgetExceeded, match="--max-cost 1 "):
        submit(2, max_cost=1, tokens_per_call=400)
    assert posts == [0, 1]


def test_packets_with_a_send_in_progress_are_not_batched(tmp_path):
    mod = _load_batch_mod()
    first, second = (_make_packet(tmp_path, name) for name in ("a", "b"))
    note = mod.ext.JobNote(second[0] / mod.NOTE_NAME)
    note.begin(second[1], model="m")                            # 単発の送信が受付不明のまま

    def never(req, timeout):
        pytest.fail("送信してはいけない")

    with pytest.raises(ValueError, match="途中の送信"):
        mod.submit_batch([first[0], second[0]], tmp_path / "s.json", "KEY", opener=never)
    assert note.load()["model"] == "m" and not (first[0] / mod.NOTE_NAME).exists() and not (tmp_path / "s.json").exists()

    # 上限で送らなかったときは、--force でも前の控えを捨てない
    with pytest.raises(mod.ext.BudgetExceeded):
        mod.submit_batch([second[0]], tmp_path / "s.json", "KEY", opener=never, force=True, budget=mod.ext.Budget(max_calls=0))
    assert note.load()["model"] == "m"

    mod.submit_batch([first[0], second[0]], tmp_path / "s.json", "KEY", opener=lambda req, timeout: _created(), force=True)
    assert note.load()["batch_name"] == "batches/one"
    with pytest.raises(ValueError, match="途中の送信"):
        mod.submit_batch([first[0]], tmp_path / "s2.json", "KEY", opener=never)

    # 単発の側も、Batch の途中なら送らない。そのとき書かれた結果は、回収の邪魔をしない
    spec = importlib.util.spec_from_file_location("image_gemini", REPO / "scripts" / "image_gemini.py")
    single = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(single)
    request = json.loads((first[0] / "request.json").read_text(encoding="utf-8"))
    refused, _ = single.run_request(request, first[1], first[0], first[0] / "outputs", "KEY", opener=never,
                                    result_path=first[0] / "result.json")
    assert refused["status"] == "failed" and "collect" in refused["reason"]
    summary, code = mod.collect_batch(tmp_path / "s.json", "KEY", opener=lambda req, timeout: _succeeded(2))
    assert code == 0 and summary["ok"] == 2
    assert not note.path.exists() and not (first[0] / mod.NOTE_NAME).exists()


def test_collect_needs_the_ledger_of_the_submission(tmp_path):
    mod = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "p")
    state = tmp_path / "s.json"
    budget = mod.ext.Budget(tmp_path / "ledger.sqlite")
    mod.submit_batch([packet], state, "KEY", opener=lambda req, timeout: _created(), budget=budget)
    for other in (None, mod.ext.Budget(tmp_path / "other.sqlite")):
        with pytest.raises(ValueError, match="同じ --ledger"):
            mod.collect_batch(state, "KEY", opener=lambda req, timeout: pytest.fail("通信の前に止まる"), budget=other)
    assert mod.collect_batch(state, "KEY", opener=lambda req, timeout: _succeeded(1), budget=budget)[1] == 0
    assert budget.totals()["tokens"] == 50 and budget.totals()["unmeasured_calls"] == 0
    budget.close()


@pytest.mark.parametrize("how", ["forced", "sending", "changed", "missing", "broken_note"])
def test_one_replaced_packet_does_not_stop_the_others(tmp_path, how):
    mod = _load_batch_mod()
    packets = [_make_packet(tmp_path, name)[0] for name in "abc"]
    state, budget = tmp_path / "s.json", mod.ext.Budget(tmp_path / "ledger.sqlite")
    mod.submit_batch(packets, state, "KEY", opener=lambda req, timeout: _created(), budget=budget)
    first, note = packets[0], mod.ext.JobNote(packets[0] / mod.NOTE_NAME)
    mine = None
    if how in ("forced", "sending"):                          # mv handoff run --force: 控えを履歴へ移して単発で送った
        handoff_packet.archive_existing_result(first)
        if how == "forced":
            mine = b'{"status": "ok"}'
            (first / "result.json").write_bytes(mine)
        else:
            note.begin("0" * 64, model="m")
    elif how == "changed":
        with (first / "request.json").open("ab") as stream:
            stream.write(b"\n")
    elif how == "missing":
        first.rename(tmp_path / "moved")
    else:
        note.path.write_text("{", encoding="utf-8")

    for _ in range(2):                                        # もう一度回収しても同じ。履歴は増えない
        summary, code = mod.collect_batch(state, "KEY", opener=lambda req, timeout: _succeeded(3), budget=budget)
        assert code == 1 and summary["ok"] == 2 and [i["status"] for i in summary["items"]] == ["failed", "ok", "ok"]
    for packet in packets[1:]:
        assert (packet / "outputs/out_00.png").is_file() and not (packet / mod.NOTE_NAME).exists()
    assert budget.totals()["tokens"] == 150                   # 差し替わった束の分も使っている
    budget.close()

    reason, kept = summary["items"][0]["reason"], [p.parent for p in first.glob("history/run_*/result.json")]
    if how in ("missing", "broken_note"):                     # 直してもう一度 collect すれば受け取れる
        assert "もう一度 collect" in reason and not kept
        (tmp_path / "moved").rename(first) if how == "missing" else note.clear()
        with mod.ext.Budget(tmp_path / "ledger.sqlite") as again:
            assert mod.collect_batch(state, "KEY", opener=lambda req, timeout: _succeeded(3), budget=again)[1] == 0
        return
    assert f"history/{kept[0].name}" in reason and len(kept) == 1 and (kept[0] / "outputs/out_00.png").is_file()
    assert (first / "result.json").read_bytes() == mine if mine else not (first / "result.json").exists()
    assert note.path.exists() == (how == "sending")           # 別の送信の控えには触れない


def test_failed_record_after_the_submission_does_not_hide_the_paid_image(tmp_path):
    mod = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "p")
    mod.submit_batch([packet], tmp_path / "s.json", "KEY", opener=lambda req, timeout: _created())
    handoff_packet.archive_existing_result(packet)
    (packet / "result.json").write_text('{"status": "failed"}', encoding="utf-8")
    assert mod.collect_batch(tmp_path / "s.json", "KEY", opener=lambda req, timeout: _succeeded(1))[1] == 0
    assert any(json.loads(p.read_text(encoding="utf-8")) == {"status": "failed"} for p in packet.glob("history/run_*/result.json"))


@pytest.mark.parametrize("ending", ["JOB_STATE_FAILED", "JOB_STATE_EXPIRED", "JOB_STATE_CANCELLED", "errors"])
def test_a_batch_without_usage_says_why_the_next_one_is_refused(tmp_path, ending):
    mod = _load_batch_mod()
    packets = [_make_packet(tmp_path, name)[0] for name in "ab"]

    def finished(req, timeout):
        rows = [{"metadata": {"key": "item_000"}, "error": {"code": 3, "message": "x"}}]
        return _FakeResponse(200, json.dumps({"name": "batches/one", "metadata": {
            "state": "JOB_STATE_SUCCEEDED" if ending == "errors" else ending}, "response": {"inlinedResponses": rows}}).encode())

    def submit(n, **limits):
        with mod.ext.Budget(tmp_path / "ledger.sqlite", max_tokens=1000, **limits) as budget:
            return mod.submit_batch([packets[n]], tmp_path / f"s{n}.json", "KEY", opener=lambda req, timeout: _created(), budget=budget)

    submit(0)
    with pytest.raises(mod.ext.BudgetExceeded, match="使用量待ち 1.*collect すれば"):
        submit(1)
    with mod.ext.Budget(tmp_path / "ledger.sqlite") as budget:
        assert mod.collect_batch(tmp_path / "s0.json", "KEY", opener=finished, budget=budget)[1] == 1
        assert budget.totals()["calls"] == 1 and budget.totals()["unestimated_calls"] == 1       # 課金の有無は不明のまま
    with pytest.raises(mod.ext.BudgetExceeded, match="使用量が返らずに終わった 1.*待っても台帳に入りません.*--tokens-per-call") as refused:
        submit(1)
    assert "collect" not in str(refused.value)
    assert submit(1, tokens_per_call=400)[1] == 0


def test_partly_measured_batch_keeps_the_rest_unmeasured(tmp_path):
    mod = _load_batch_mod()
    row = {"response": {"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 40}}}
    budget = mod.ext.Budget()
    ticket = budget.reserve(tool="t", model="m", calls=3)
    for _ in range(2):                                         # 回収をやり直しても増えない
        budget.finish(ticket, *mod._batch_usage([row, {"error": {}}, {"response": {}}]))
        totals = budget.totals()
        assert (totals["calls"], totals["unmeasured_calls"], totals["tokens"]) == (3, 2, 150)      # 残りは 1 回あたりの実績で見込む


def test_http_408_on_batch_creation_is_unknown_and_a_failed_batch_frees_the_packets(tmp_path):
    mod = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "p")
    budget = mod.ext.Budget()
    with pytest.raises(RuntimeError, match="408"):
        mod.submit_batch([packet], tmp_path / "a.json", "KEY", opener=lambda req, timeout: _FakeResponse(408, b"{}"), budget=budget)
    assert budget.totals()["calls"] == 1 and (tmp_path / "a.json").exists() and (packet / mod.NOTE_NAME).exists()

    mod.submit_batch([packet], tmp_path / "b.json", "KEY", opener=lambda req, timeout: _created(), force=True)
    failed = b'{"name":"batches/one","metadata":{"state":"JOB_STATE_EXPIRED"}}'
    assert mod.collect_batch(tmp_path / "b.json", "KEY", opener=lambda req, timeout: _FakeResponse(200, failed))[1] == 1
    assert not (packet / mod.NOTE_NAME).exists()


def test_security_host_restrictions_redirect_block_refusal_and_cancel(tmp_path):
    mod = _load_batch_mod()

    # 1. URL / リソース名検証
    assert mod.is_allowed_api_url("https://generativelanguage.googleapis.com/v1beta/batches/abc") is True
    assert mod.is_allowed_api_url("http://generativelanguage.googleapis.com/v1beta/batches/abc") is False
    assert mod.is_allowed_api_url("https://evil.invalid/upload") is False
    assert mod.is_allowed_api_url("https://evil.example\\@generativelanguage.googleapis.com/x") is False
    assert mod.is_allowed_api_url("https://user@generativelanguage.googleapis.com/x") is False

    assert mod.validate_resource_name("batches/job-123_a.b", "batches") == "batches/job-123_a.b"
    with pytest.raises(ValueError):
        mod.validate_resource_name("batches/../evil", "batches")
    with pytest.raises(ValueError):
        mod.validate_resource_name("https://evil.invalid/batches/1", "batches")
    with pytest.raises(ValueError):
        mod.validate_resource_name("files/abc", "batches")

    # 2. Resumable upload で外部ホストの x-goog-upload-url が返ったら即中止（外部へ一切送らない）
    pkt, _ = _make_packet(tmp_path, "pkt_sec", kind="generate", prompt="test")
    state = tmp_path / "sec_state.json"
    upload_hits = []

    def malicious_upload_start(req, timeout=None):
        upload_hits.append(req.full_url)
        return _FakeResponse(200, b"", headers={"x-goog-upload-url": "https://evil.invalid/steal-bytes"})

    with pytest.raises(ValueError, match="許可されていないアップロード先"):
        mod.submit_batch([pkt], state, api_key="TOP_SECRET", mode="file", opener=malicious_upload_start)
    assert len(upload_hits) == 1  # start だけで止まり、evil.invalid へは 0 回

    # 3. 実ローカルサーバー 2 台で _default_open が 3xx リダイレクトを追わないことを確認
    target_hits = []

    class _TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            target_hits.append(self.headers.get("x-goog-api-key"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"reached")
        def log_message(self, format, *args):
            pass

    target_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
    target_port = target_srv.server_address[1]

    class _RedirHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
            self.end_headers()
        def log_message(self, format, *args):
            pass

    redir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirHandler)
    redir_port = redir_srv.server_address[1]
    threading.Thread(target=target_srv.serve_forever, daemon=True).start()
    threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
    try:
        req_obj = urllib.request.Request(
            f"http://127.0.0.1:{redir_port}/start",
            headers={"x-goog-api-key": "SECRET_NEVER_FORWARD"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            mod._default_open(req_obj, timeout=5.0)
        assert exc_info.value.code == 302
        assert target_hits == []
    finally:
        redir_srv.shutdown()
        target_srv.shutdown()
        redir_srv.server_close()
        target_srv.server_close()

    # 4. SAFETY 拒否は blocked、項目エラーは failed、cancel は :cancel を叩く
    pkt_blk, sha_blk = _make_packet(tmp_path, "pkt_blk", kind="generate", prompt="blocked test")
    pkt_err, sha_err = _make_packet(tmp_path, "pkt_err", kind="generate", prompt="error test")
    state_blk = tmp_path / "blk_state.json"
    state_blk.write_text(json.dumps({
        "schema_version": "image-batch-state/0.1",
        "batch_name": "batches/blk-01",
        "model": mod.DEFAULT_MODEL,
        "items": [
            {"key": "item_000", "packet_dir": str(pkt_blk), "request_sha256": sha_blk, "kind": "generate"},
            {"key": "item_001", "packet_dir": str(pkt_err), "request_sha256": sha_err, "kind": "generate"},
        ],
    }), encoding="utf-8")

    def refusal_open(req, timeout=None):
        if req.full_url.endswith(":cancel"):
            return _FakeResponse(200, b"{}")
        return _FakeResponse(200, json.dumps({
            "name": "batches/blk-01",
            "done": True,
            "metadata": {"state": "JOB_STATE_SUCCEEDED"},
            "response": {"inlinedResponses": {"inlinedResponses": [
                {"metadata": {"key": "item_000"}, "response": {"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}},
                {"metadata": {"key": "item_001"}, "error": {"code": 500, "message": "internal error (key=SECRET_XYZ)"}},
            ]}},
        }).encode("utf-8"))

    col_blk, rc_blk = mod.collect_batch(state_blk, api_key="SECRET_XYZ", opener=refusal_open)
    assert rc_blk == 1 and col_blk["ok"] == 0
    r0 = handoff_job.read_result(pkt_blk / "result.json", sha_blk)
    r1 = handoff_job.read_result(pkt_err / "result.json", sha_err)
    assert r0["status"] == "blocked"
    assert r1["status"] == "failed" and "SECRET_XYZ" not in (r1["reason"] or "") and "***" in (r1["reason"] or "")

    can_res, rc_can = mod.cancel_batch(state_blk, api_key="SECRET_XYZ", opener=refusal_open)
    assert rc_can == 0 and can_res["cancel_requested"] is True
    assert json.loads(state_blk.read_text(encoding="utf-8"))["state"] == "JOB_STATE_SUCCEEDED"
