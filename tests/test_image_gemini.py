"""scripts/image_gemini.py の単体テスト（HTTP モックのみ。外部 API へは一切送信しない）。"""
import base64
import hashlib
import importlib.util
import io
import json
import urllib.error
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
    inputs = [{"role": "base", "file": "inputs/base.png", "size": [w, h], "sha256": "a" * 64}]
    if kind == "edit":
        mask_arr = np.zeros((h, w), dtype=np.uint8)
        if mask_white:
            mask_arr[h // 4:h // 2, w // 4:w // 2] = 255
        buf = io.BytesIO()
        Image.fromarray(mask_arr, mode="L").save(buf, format="PNG")
        (packet / "inputs" / "mask.png").write_bytes(buf.getvalue())
        inputs.append({"role": "mask", "file": "inputs/mask.png", "size": [w, h], "sha256": "b" * 64})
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

    # 1. 返答の uri が外部ホスト → GET を一切呼ばず失敗（鍵は外部へ絶対に出ない）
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

    # 2. 3xx リダイレクトは追わずに失敗する
    def fake_open_redirect(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 302, "Found", {"Location": "https://evil.invalid/steal"}, io.BytesIO(b""))

    r_redir, rc_redir = mod.run_request(
        request, req_sha, packet, packet / "outputs",
        api_key="SECRET_KEY_NEVER_LEAK", opener=fake_open_redirect,
    )
    assert rc_redir == 1 and r_redir["status"] == "failed" and "リダイレクト" in (r_redir["reason"] or "")
    assert "SECRET_KEY_NEVER_LEAK" not in (r_redir["reason"] or "")

    # 3. _http_json 自体も許可外ホストを拒否する
    assert mod.is_allowed_api_url("https://generativelanguage.googleapis.com/v1beta/interactions") is True
    assert mod.is_allowed_api_url("http://generativelanguage.googleapis.com/v1beta/interactions") is False
    assert mod.is_allowed_api_url("https://files.example.invalid/x") is False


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
                {"type": "thought", "content": [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(thought_png).decode()}]},
                {"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(final_png).decode()}]},
            ],
        }
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    result, rc = mod.run_request(request, req_sha, packet, packet / "outputs", api_key="DUMMY", opener=fake_open)
    assert rc == 0 and result["status"] == "ok"
    assert (packet / result["outputs"][0]["file"]).read_bytes() == final_png
    assert "cost" not in result and "price" not in result

    # layers / depth / normal の既定 thinking_level=high と公式寄りプロンプトを確認
    for kind, expected_word in (("layers", "Layer 0"), ("depth", "rainbow"), ("normal", "camera-space")):
        p, r, _ = _make_packet(tmp_path, kind=kind, prompt="", size=(512, 512))
        pl, _ = mod.build_payload(json.loads(r.read_text(encoding="utf-8")), p, mod.DEFAULT_MODEL)
        assert pl["generation_config"]["thinking_level"] == "high"
        assert expected_word in pl["input"][-1]["text"]


def test_layers_polls_pending_and_safety_block_redacts_key(tmp_path):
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

    # safety block 時の秘密鍵マスク
    def blocked_open(req, timeout=None):
        resp = {"id": "inter_blk", "status": "blocked", "error": {"message": "Blocked by safety filter (key=TOP_SECRET_999)"}}
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    p_e, r_e, s_e = _make_packet(tmp_path, kind="edit", size=(512, 512))
    b_res, b_rc = mod.run_request(json.loads(r_e.read_text(encoding="utf-8")), s_e, p_e, p_e / "outputs", api_key="TOP_SECRET_999", opener=blocked_open)
    assert b_rc == 1 and b_res["status"] == "blocked" and "TOP_SECRET_999" not in (b_res["reason"] or "") and "***" in (b_res["reason"] or "")
