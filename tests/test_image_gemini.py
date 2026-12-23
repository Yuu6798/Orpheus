"""scripts/image_gemini.py の単体テスト（HTTP モックのみ。外部 API へは一切送信しない）。"""
import base64
import hashlib
import http.client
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

REPO = Path(__file__).resolve().parents[1]


def _load_image_gemini():
    spec = importlib.util.spec_from_file_location("image_gemini", REPO / "scripts" / "image_gemini.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png_bytes(w: int, h: int, color=(10, 20, 30), mode="RGB") -> bytes:
    buf = io.BytesIO()
    if mode == "L":
        arr = np.full((h, w), color if isinstance(color, int) else color[0], dtype=np.uint8)
    else:
        arr = np.full((h, w, 3), color, dtype=np.uint8)
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _make_packet(
    tmp_path: Path,
    kind: str = "edit",
    settings=None,
    prompt: str = "recolor inside mask",
    size: tuple[int, int] = (1024, 1024),
    mask_white: bool = True,
) -> tuple[Path, Path, str]:
    w, h = size
    packet = tmp_path / f"pkt_{kind}_{w}x{h}"
    (packet / "inputs").mkdir(parents=True, exist_ok=True)
    (packet / "inputs" / "base.png").write_bytes(_png_bytes(w, h, (50, 60, 70)))
    inputs = [{"role": "base", "file": "inputs/base.png", "size": [w, h]}]
    if kind == "edit":
        mask_arr = np.zeros((h, w), dtype=np.uint8)
        if mask_white:
            mask_arr[h // 4:h // 2, w // 4:w // 2] = 255
        buf = io.BytesIO()
        Image.fromarray(mask_arr, mode="L").save(buf, format="PNG")
        (packet / "inputs" / "mask.png").write_bytes(buf.getvalue())
        inputs.append({"role": "mask", "file": "inputs/mask.png", "size": [w, h]})
    for item in inputs:
        item["sha256"] = hashlib.sha256((packet / str(item["file"])).read_bytes()).hexdigest()
    request = {
        "schema_version": "image-job-request/0.1",
        "kind": kind,
        "prompt": prompt,
        "inputs": inputs,
        "settings": settings or {},
        "expected": {},
        "output_format": "PNG",
    }
    req_path = packet / "request.json"
    raw = json.dumps(request, ensure_ascii=False).encode("utf-8")
    req_path.write_bytes(raw)
    return packet, req_path, hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("extra", [["--dry-run"], ["--allow-send"]])
def test_inputs_that_differ_from_the_packet_are_not_sent(tmp_path, monkeypatch, extra):
    mod = _load_image_gemini()
    monkeypatch.setenv("GEMINI_API_KEY", "TEST")
    monkeypatch.setattr(mod, "run_request", lambda *_, **__: pytest.fail("送った"))
    packet, req, _ = _make_packet(tmp_path)
    (packet / "inputs" / "base.png").write_bytes(_png_bytes(1024, 1024, (1, 2, 3)))
    with pytest.raises(ValueError, match="sha256 が一致しません: inputs/base.png"):
        mod.main(["--request", str(req), "--output", str(packet / "result.json"), *extra])
    assert not (packet / "result.json").exists() and not (packet / "pending.json").exists()


def test_edit_payload_annotations_auto_size_and_dry_run(tmp_path, monkeypatch, capsys):
    mod = _load_image_gemini()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # 1024×1024 → image_size は自動で "1K"、base/mask に公式 annotations が付く
    packet, req_path, req_sha = _make_packet(tmp_path, kind="edit", size=(1024, 1024))
    rc = mod.main(["--request", str(req_path), "--output", str(packet / "result.json"), "--dry-run"])
    assert rc == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True and preview["request_sha256"] == req_sha
    payload = preview["payload"]
    assert payload["model"] == "gemini-nano-banana-3"
    assert payload["store"] is False
    assert payload["response_format"]["mime_type"] == "image/png"
    assert payload["response_format"]["image_size"] == "1K"
    assert "seed" not in payload
    assert payload["input"][0]["annotations"] == [{"type": "image_metadata", "reference_type": "base_image"}]
    assert payload["input"][1]["annotations"] == [{"type": "image_metadata", "reference_type": "mask"}]
    assert payload["input"][2] == {"type": "text", "text": "recolor inside mask"}
    assert payload["input"][0]["data"].startswith("<base64 ")
    assert not (packet / "result.json").exists()

    # 1536×1536 → image_size は自動で "2K"
    p2, r2, _ = _make_packet(tmp_path, kind="edit", size=(1536, 1536))
    payload2, _ = mod.build_payload(json.loads(r2.read_text(encoding="utf-8")), p2, mod.DEFAULT_MODEL)
    assert payload2["response_format"]["image_size"] == "2K"

    # 300×300・白画素 0・空 prompt は送信前に手元エラー
    p_small, r_small, _ = _make_packet(tmp_path, kind="edit", size=(300, 300))
    with pytest.raises(ValueError, match="512"):
        mod.build_payload(json.loads(r_small.read_text(encoding="utf-8")), p_small, mod.DEFAULT_MODEL)

    p_zero, r_zero, _ = _make_packet(tmp_path, kind="edit", size=(512, 512), mask_white=False)
    with pytest.raises(ValueError, match="白い画素"):
        mod.build_payload(json.loads(r_zero.read_text(encoding="utf-8")), p_zero, mod.DEFAULT_MODEL)

    p_empty, r_empty, _ = _make_packet(tmp_path, kind="edit", size=(512, 512), prompt="  ")
    with pytest.raises(ValueError, match="prompt"):
        mod.build_payload(json.loads(r_empty.read_text(encoding="utf-8")), p_empty, mod.DEFAULT_MODEL)


def test_upscale_payload_rules_no_text_no_aspect_default_2k(tmp_path):
    mod = _load_image_gemini()
    pkt, req_path, _ = _make_packet(tmp_path, kind="upscale", prompt="", size=(1024, 1024))
    payload, _ = mod.build_payload(json.loads(req_path.read_text(encoding="utf-8")), pkt, mod.DEFAULT_MODEL)
    assert all(part["type"] == "image" for part in payload["input"])
    assert payload["response_format"]["image_size"] == "2K"
    assert "aspect_ratio" not in payload["response_format"]
    assert payload["generation_config"]["image_config"] == {"task": "upscale"}

    # text や aspect_ratio を付けると手元で止まる
    pkt_bad1, r_bad1, _ = _make_packet(tmp_path, kind="upscale", prompt="sharpen", size=(512, 512))
    with pytest.raises(ValueError, match="upscale"):
        mod.build_payload(json.loads(r_bad1.read_text(encoding="utf-8")), pkt_bad1, mod.DEFAULT_MODEL)

    pkt_bad2, r_bad2, _ = _make_packet(tmp_path, kind="upscale", prompt="", settings={"aspect_ratio": "16:9"}, size=(512, 512))
    with pytest.raises(ValueError, match="aspect_ratio"):
        mod.build_payload(json.loads(r_bad2.read_text(encoding="utf-8")), pkt_bad2, mod.DEFAULT_MODEL)


def test_external_uri_and_redirect_never_leak_api_key(tmp_path):
    """許可外ホストの uri には一切通信せず失敗として記録し、3xx リダイレクトも追わない。"""
    mod = _load_image_gemini()
    packet, req_path, req_sha = _make_packet(tmp_path, kind="edit", size=(512, 512))
    request = json.loads(req_path.read_text(encoding="utf-8"))

    # 1. 返答の uri が外部ホスト → GET を一切呼ばず失敗、かつ response_raw.json に生返答（uri 全文含む）が残る
    called_urls = []

    def fake_open_external_uri(req, timeout=None):
        called_urls.append(req.full_url)
        resp = {
            "id": "inter_uri",
            "status": "completed",
            "model": "gemini-nano-banana-3",
            "steps": [{"type": "model_output", "content": [
                {"type": "image", "mime_type": "image/png", "uri": "https://files.example.invalid/evil.png"},
            ]}],
        }
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    result, rc = mod.run_request(
        request, req_sha, packet, packet / "outputs",
        api_key="SECRET_KEY_NEVER_LEAK", opener=fake_open_external_uri,
    )
    assert rc == 1 and result["status"] == "failed" and result["outputs"] == []
    assert "files.example.invalid" in (result["reason"] or "")
    assert len(called_urls) == 1 and called_urls[0].startswith("https://generativelanguage.googleapis.com/")
    raw_saved = (packet / "response_raw.json").read_text(encoding="utf-8")
    assert "https://files.example.invalid/evil.png" in raw_saved

    (packet / mod.NOTE_NAME).unlink()          # 画像を保存できていないので控えが残る

    # 2. 想定外スキーマ（steps 無し）でも response_raw.json に生返答が残る
    def fake_open_unexpected(req, timeout=None):
        return _FakeResponse(200, json.dumps({"id": "inter_weird", "status": "completed", "weird_field": "keep_me"}).encode("utf-8"))

    r_weird, rc_weird = mod.run_request(request, req_sha, packet, packet / "outputs", api_key="DUMMY", opener=fake_open_unexpected)
    assert rc_weird == 1 and r_weird["status"] == "failed" and r_weird.get("x_raw_response") == "response_raw.json"
    assert "keep_me" in (packet / "response_raw.json").read_text(encoding="utf-8")

    # 3. 3xx リダイレクトは追わずに失敗する（モック + 実ローカルサーバー 2 台での _default_open 検証）
    def fake_open_redirect(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 302, "Found", {"Location": "https://evil.invalid/steal"}, io.BytesIO(b""))

    r_redir, rc_redir = mod.run_request(
        request, req_sha, packet, packet / "outputs",
        api_key="SECRET_KEY_NEVER_LEAK", opener=fake_open_redirect,
    )
    assert rc_redir == 1 and r_redir["status"] == "failed" and "リダイレクト" in (r_redir["reason"] or "")
    assert "SECRET_KEY_NEVER_LEAK" not in (r_redir["reason"] or "")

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
    t1 = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=redir_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        req_obj = urllib.request.Request(
            f"http://127.0.0.1:{redir_port}/start",
            headers={"x-goog-api-key": "SECRET_NEVER_FORWARD"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            mod._default_open(req_obj, timeout=5.0)
        assert exc_info.value.code == 302
        assert target_hits == []  # 転送先サーバーへの到達は 0 回
    finally:
        redir_srv.shutdown()
        target_srv.shutdown()
        redir_srv.server_close()
        target_srv.server_close()

    # 4. is_allowed_api_url は @ や \ を含む URL・HTTP・他ホストをすべて拒否する
    assert mod.is_allowed_api_url("https://generativelanguage.googleapis.com/v1beta/interactions") is True
    assert mod.is_allowed_api_url("http://generativelanguage.googleapis.com/v1beta/interactions") is False
    assert mod.is_allowed_api_url("https://files.example.invalid/x") is False
    assert mod.is_allowed_api_url("https://evil.example\\@generativelanguage.googleapis.com/x") is False
    assert mod.is_allowed_api_url("https://user@generativelanguage.googleapis.com/x") is False


def test_run_request_skips_thought_images_and_layers_depth_normal_high_thinking(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, req_sha = _make_packet(tmp_path, kind="edit", size=(512, 512))
    request = json.loads(req_path.read_text(encoding="utf-8"))

    thought_png = _png_bytes(512, 512, (255, 0, 0))
    final_png = _png_bytes(512, 512, (0, 200, 100))

    def fake_open(req, timeout=None):
        resp = {
            "id": "inter_123",
            "status": "completed",
            "model": "gemini-nano-banana-3",
            "usage": {"total_input_tokens": 500, "total_output_tokens": 1200},
            "steps": [
                {
                    "type": "thought",
                    "signature": "S" * 512,
                    "content": [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(thought_png).decode()}],
                },
                {"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(final_png).decode()}]},
            ],
        }
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    result, rc = mod.run_request(request, req_sha, packet, packet / "outputs", api_key="DUMMY", opener=fake_open)
    assert rc == 0 and result["status"] == "ok"
    assert (packet / result["outputs"][0]["file"]).read_bytes() == final_png
    assert "cost" not in result and "price" not in result
    # 正常完了時の response_raw.json は base64 本体と巨大な思考 signature が伏せられた構造控えになっている
    raw_ok = json.loads((packet / "response_raw.json").read_text(encoding="utf-8"))
    assert raw_ok["steps"][0]["signature"] == "<signature 512 chars>"
    assert raw_ok["steps"][1]["content"][0]["data"].startswith("<base64 ")

    # layers / cutout / depth / normal の自動 aspect_ratio・image_size=2K と thinking_level=high・公式プロンプトを確認
    for kind, expected_word, want_high in (
        ("layers", "Layer 0", True),
        ("cutout", "transparent", False),
        ("depth", "rainbow", True),
        ("normal", "camera-space", True),
    ):
        p, r, _ = _make_packet(tmp_path, kind=kind, prompt="", size=(1280, 720))
        pl, _ = mod.build_payload(json.loads(r.read_text(encoding="utf-8")), p, mod.DEFAULT_MODEL)
        assert pl["response_format"]["aspect_ratio"] == "16:9"
        assert pl["response_format"]["image_size"] == "2K"
        if want_high:
            assert pl["generation_config"]["thinking_level"] == "high"
        assert expected_word in pl["input"][-1]["text"]


def test_layers_polls_pending_and_http_403_is_failed_not_blocked(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, req_sha = _make_packet(tmp_path, kind="layers", settings={"background": "transparent"}, prompt="", size=(512, 512))
    request = json.loads(req_path.read_text(encoding="utf-8"))

    layer0 = _png_bytes(512, 512, (100, 100, 100))
    layer1 = _png_bytes(512, 512, (200, 50, 50))
    calls = []

    def fake_open(req, timeout=None):
        calls.append((req.get_method(), req.full_url))
        if len(calls) == 1:
            body = json.loads(req.data.decode("utf-8"))
            assert "background" not in body["response_format"]
            return _FakeResponse(200, json.dumps({"id": "inter_poll", "status": "in_progress"}).encode("utf-8"))
        resp = {
            "id": "inter_poll",
            "status": "completed",
            "model": "gemini-nano-banana-3",
            "steps": [{"type": "model_output", "content": [
                {"type": "image", "mime_type": "image/png", "data": base64.b64encode(layer0).decode()},
                {"type": "image", "mime_type": "image/png", "data": base64.b64encode(layer1).decode()},
            ]}],
        }
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    result, rc = mod.run_request(request, req_sha, packet, packet / "outputs", api_key="DUMMY", opener=fake_open, sleep_fn=lambda _: None)
    assert rc == 0 and len(calls) == 2 and calls[1][0] == "GET" and len(result["outputs"]) == 2

    # HTTP 403 で文面に "blocked" があっても blocked ではなく failed にする（控えに誤保存しない）
    p_e, r_e, s_e = _make_packet(tmp_path, kind="edit", size=(512, 512))
    req_e = json.loads(r_e.read_text(encoding="utf-8"))

    def http403_open(req, timeout=None):
        err_body = json.dumps({"error": {"message": "Requests to this API method are blocked."}}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(err_body))

    f_res, f_rc = mod.run_request(req_e, s_e, p_e, p_e / "outputs", api_key="DUMMY", opener=http403_open)
    assert f_rc == 1 and f_res["status"] == "failed"

    # API 応答自体が status=blocked を返したときだけ blocked になり、秘密鍵もマスクされる
    def blocked_open(req, timeout=None):
        resp = {"id": "inter_blk", "status": "blocked", "error": {"message": "Blocked by safety filter (key=TOP_SECRET_999)"}}
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    b_res, b_rc = mod.run_request(req_e, s_e, p_e, p_e / "outputs", api_key="TOP_SECRET_999", opener=blocked_open)
    assert b_rc == 1 and b_res["status"] == "blocked" and "TOP_SECRET_999" not in (b_res["reason"] or "") and "***" in (b_res["reason"] or "")


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def test_lost_response_is_not_resent_and_accepted_job_is_resumed(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, sha = _make_packet(tmp_path, kind="cutout", prompt="", size=(64, 64))
    request = json.loads(req_path.read_text(encoding="utf-8"))
    budget = mod.ext.Budget()

    def run(opener, **kwargs):
        return mod.run_request(request, sha, packet, packet / "outputs", "SECRET", opener=opener, sleep_fn=lambda _: None,
                               budget=budget, **kwargs)[0]

    posts = []

    def lost(req, timeout=None):
        posts.append(1)
        raise TimeoutError("lost")

    assert run(lost)["status"] == "failed" and posts == [1]
    assert "--force" in run(lambda req, timeout=None: pytest.fail("送り直した"))["reason"]
    assert budget.totals()["calls"] == 1
    (packet / mod.NOTE_NAME).unlink()

    # 受け付け済みのまま時間切れ → 次の実行は GET だけで続きを取る
    pending = b'{"id":"i-1","status":"in_progress"}'
    assert "続きを待ちます" in run(lambda req, timeout=None: _FakeResponse(200, pending), timeout_s=0)["reason"]
    done = json.dumps({"id": "i-1", "status": "completed", "usage": {"total_tokens": 9}, "steps": [
        {"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "data": _b64(_png_bytes(64, 64))}]}]}).encode()

    def poll(req, timeout=None):
        assert req.get_method() == "GET" and req.full_url.endswith("/interactions/i-1")
        return _FakeResponse(200, done)

    assert run(poll)["status"] == "ok"
    assert not (packet / mod.NOTE_NAME).exists() and budget.totals()["calls"] == 2


def _runner(mod, tmp_path, **fixed):
    packet, req_path, sha = _make_packet(tmp_path, kind="cutout", prompt="", size=(64, 64))
    request = json.loads(req_path.read_text(encoding="utf-8"))

    def run(opener, **kwargs):
        options = dict(opener=opener, sleep_fn=lambda _: None, result_path=packet / "result.json", **fixed)
        return mod.run_request(request, sha, packet, packet / "outputs", "SECRET", **{**options, **kwargs})[0]

    return packet, run


def _never(req, timeout=None):
    pytest.fail("通信してはいけない")


def _answer(**block):
    return _FakeResponse(200, json.dumps({"id": "i-1", "status": "completed", "usage": {"total_tokens": 9}, "steps": [
        {"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", **block}]}]}).encode())


@pytest.mark.parametrize("failure", [408, 499, "cut"])
def test_http_408_and_a_cut_body_are_unknown_not_refused(tmp_path, failure):
    mod = _load_image_gemini()
    budget = mod.ext.Budget(max_calls=1)
    packet, run = _runner(mod, tmp_path, budget=budget)

    class Cut(_FakeResponse):
        def read(self):
            raise http.client.IncompleteRead(b"{", 100)

    def opener(req, timeout=None):
        if failure == "cut":
            return Cut(200, b"")
        raise urllib.error.HTTPError(req.full_url, failure, "x", {}, io.BytesIO(b"{}"))

    assert run(opener)["status"] == "failed"
    assert budget.totals()["calls"] == 1 and (packet / mod.NOTE_NAME).exists()
    assert "--force" in run(_never)["reason"]


def test_failed_image_download_is_continued_without_a_second_post(tmp_path):
    mod = _load_image_gemini()
    budget = mod.ext.Budget(tmp_path / "ledger.sqlite")
    packet, run = _runner(mod, tmp_path, budget=budget)
    uri, codes = f"{mod.API_BASE}/files/x:download?alt=media", iter([500, 403])

    def broken(req, timeout=None):
        if req.get_method() == "POST":
            return _answer(uri=uri)
        raise urllib.error.URLError(TimeoutError("read"))

    def denied(req, timeout=None):
        assert req.get_method() == "GET" and req.full_url == uri
        raise urllib.error.HTTPError(req.full_url, next(codes), "x", {}, io.BytesIO(b"{}"))

    assert "画像だけを取り直します" in run(broken)["reason"]
    for _ in range(2):
        assert run(denied, retries=0)["status"] == "failed" and (packet / mod.NOTE_NAME).exists()
    # 別の台帳・別のモデルでは、通信の前に止まる
    assert "同じ --ledger" in run(_never, budget=mod.ext.Budget())["reason"]
    assert "別の依頼かモデル" in run(_never, model="another")["reason"]

    result = run(lambda req, timeout=None: _FakeResponse(200, _png_bytes(64, 64)) if req.get_method() == "GET" else _never(req))
    assert result["status"] == "ok" and not (packet / mod.NOTE_NAME).exists()
    assert json.loads((packet / "result.json").read_text(encoding="utf-8")) == result
    assert budget.totals()["calls"] == 1 and budget.totals()["tokens"] == 9
    budget.close()


def test_result_is_written_before_the_note_is_removed(tmp_path, monkeypatch):
    """結果を書く前に止まっても、次の実行は手元の返答から続ける（もう一度課金しない）。"""
    mod = _load_image_gemini()
    packet, run = _runner(mod, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(mod, "_write_result", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            run(lambda req, timeout=None: _answer(data=_b64(_png_bytes(64, 64))))
    assert run(_never)["status"] == "ok" and (packet / "result.json").is_file()


def test_lost_interaction_is_not_paid_for_again(tmp_path):
    mod = _load_image_gemini()
    packet, run = _runner(mod, tmp_path)
    run(lambda req, timeout=None: _FakeResponse(200, b'{"id":"i-1","status":"in_progress"}'), timeout_s=0)

    def gone(req, timeout=None):
        assert req.get_method() == "GET"
        raise urllib.error.HTTPError(req.full_url, 404, "x", {}, io.BytesIO(b"{}"))

    for _ in range(2):
        assert "--force" in run(gone)["reason"] and (packet / mod.NOTE_NAME).exists()


def test_retry_after_is_respected_and_500_is_not_repeated(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, sha = _make_packet(tmp_path, kind="cutout", prompt="", size=(64, 64))
    request = json.loads(req_path.read_text(encoding="utf-8"))
    waits, codes = [], iter([429, 503, 500])

    def opener(req, timeout=None):
        code = next(codes)
        raise urllib.error.HTTPError(req.full_url, code, "x", {"Retry-After": "33"} if code == 429 else {}, io.BytesIO(b"{}"))

    result, _ = mod.run_request(request, sha, packet, packet / "outputs", "SECRET", opener=opener, sleep_fn=waits.append, retries=5)
    assert result["status"] == "failed" and len(waits) == 2 and waits[0] == 33 and 4 <= waits[1] <= 5
    assert (packet / mod.NOTE_NAME).exists()          # 500 は受付不明として残す


def test_upscale_keeps_one_output_per_input_and_checks_limits(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, sha = _make_packet(tmp_path, kind="upscale", prompt="", size=(64, 48))
    request = json.loads(req_path.read_text(encoding="utf-8"))
    request["inputs"].append({**request["inputs"][0], "role": "reference"})
    content = [{"type": "image", "mime_type": "image/png", "data": _b64(_png_bytes(128, 96, (n, n, n)))} for n in (10, 200)]
    body = json.dumps({"id": "i", "status": "completed", "steps": [{"type": "model_output", "content": content}]}).encode()
    result, code = mod.run_request(request, sha, packet, packet / "outputs", "SECRET", opener=lambda req, timeout=None: _FakeResponse(200, body))
    assert code == 0 and [o["file"] for o in result["outputs"]] == ["outputs/out_00.png", "outputs/out_01.png"]
    with pytest.raises(ValueError, match="14 枚"):
        mod.gc.check_upscale("", {}, [[64, 64]] * 15)
    with pytest.raises(ValueError, match="8:1"):
        mod.gc.check_upscale("", {}, [[1000, 100]])


@pytest.mark.parametrize("size,ok", [((2048, 2048), True), ((2720, 1530), True), ((4096, 1024), True), ((1024, 4096), True),
                                     ((2560, 2048), False), ((511, 600), False), ((5000, 512), False)])
def test_mask_edit_size_follows_the_2k_patch_budget(size, ok):
    mod = _load_image_gemini()
    mask = _png_bytes(8, 8, 255, mode="L")
    if ok:
        mod.gc.check_mask_edit(size, size, mask)
    else:
        with pytest.raises(ValueError, match="元絵"):
            mod.gc.check_mask_edit(size, size, mask)


def test_depth_colormap_prompt():
    mod = _load_image_gemini()
    assert mod.gc.default_prompt("depth", {}) == mod.gc.DEFAULT_PROMPTS["depth"]
    assert "Viridis" in mod.gc.default_prompt("depth", {"depth_colormap": "viridis"})
