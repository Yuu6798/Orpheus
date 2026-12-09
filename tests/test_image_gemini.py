"""scripts/image_gemini.py の単体テスト（HTTP モックのみ。外部 API へは一切送信しない）。"""
import base64
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def _load_image_gemini():
    spec = importlib.util.spec_from_file_location("image_gemini", REPO / "scripts" / "image_gemini.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png_bytes(w: int, h: int, color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    arr = np.full((h, w, 3), color, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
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


def _make_packet(tmp_path: Path, kind: str = "edit", settings=None, prompt: str = "recolor inside mask") -> tuple[Path, Path, str]:
    packet = tmp_path / "pkt"
    (packet / "inputs").mkdir(parents=True)
    (packet / "inputs" / "base.png").write_bytes(_png_bytes(64, 48, (50, 60, 70)))
    inputs = [{"role": "base", "file": "inputs/base.png", "size": [64, 48], "sha256": "a" * 64}]
    if kind == "edit":
        (packet / "inputs" / "mask.png").write_bytes(_png_bytes(64, 48, (255, 255, 255)))
        inputs.append({"role": "mask", "file": "inputs/mask.png", "size": [64, 48], "sha256": "b" * 64})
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
    import hashlib
    return packet, req_path, hashlib.sha256(raw).hexdigest()


def test_dry_run_requires_no_key_and_redacts_base64(tmp_path, monkeypatch, capsys):
    mod = _load_image_gemini()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    packet, req_path, req_sha = _make_packet(tmp_path, kind="edit", settings={"image_size": "2K", "thinking_level": "medium"})

    rc = mod.main(["--request", str(req_path), "--output", str(packet / "result.json"), "--dry-run"])
    assert rc == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True and preview["request_sha256"] == req_sha
    assert preview["input_count"] == 2
    payload = preview["payload"]
    assert payload["model"] == "gemini-nano-banana-3"
    assert payload["store"] is False
    assert payload["response_format"]["mime_type"] == "image/png"
    assert payload["response_format"]["image_size"] == "2K"
    assert payload["generation_config"]["thinking_level"] == "medium"
    assert "seed" not in payload and "seed" not in payload.get("generation_config", {})
    # 画像データは base64 本文ではなくプレースホルダに伏せられている
    assert payload["input"][0]["data"].startswith("<base64 ")
    assert payload["input"][-1]["type"] == "text"
    assert not (packet / "result.json").exists()


def test_run_request_skips_thought_images_and_keeps_final_output(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, req_sha = _make_packet(tmp_path, kind="edit")
    request = json.loads(req_path.read_text(encoding="utf-8"))

    thought_png = _png_bytes(64, 48, (255, 0, 0))
    final_png = _png_bytes(64, 48, (0, 200, 100))
    captured = {}

    def fake_open(req, timeout=None):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        resp = {
            "id": "inter_123",
            "status": "completed",
            "model": "gemini-nano-banana-3",
            "usage": {"total_input_tokens": 500, "total_output_tokens": 1200},
            "steps": [
                {"type": "thought", "content": [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(thought_png).decode()}]},
                {"type": "model_output", "content": [
                    {"type": "text", "text": "done"},
                    {"type": "image", "mime_type": "image/png", "data": base64.b64encode(final_png).decode()},
                ]},
            ],
        }
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    result, rc = mod.run_request(
        request, req_sha, packet, packet / "outputs",
        api_key="SECRET_KEY_TEST_123", opener=fake_open,
    )
    assert rc == 0 and result["status"] == "ok"
    assert captured["headers"]["x-goog-api-key"] == "SECRET_KEY_TEST_123"
    assert captured["headers"]["api-revision"] == mod.API_REVISION
    assert "SECRET_KEY_TEST_123" not in captured["url"]
    assert captured["body"]["response_format"]["mime_type"] == "image/png"
    assert captured["body"]["store"] is False
    assert len(result["outputs"]) == 1
    saved = (packet / result["outputs"][0]["file"]).read_bytes()
    assert saved == final_png  # thought 画像ではなく最終 model_output 画像のみ採用
    assert result["outputs"][0]["size"] == [64, 48]
    assert result["usage"]["total_output_tokens"] == 1200
    # 料金フィールドは書かない
    assert "cost" not in result and "price" not in result


def test_layers_saves_multiple_outputs_and_polls_pending(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, req_sha = _make_packet(tmp_path, kind="layers", settings={"background": "transparent"}, prompt="")
    request = json.loads(req_path.read_text(encoding="utf-8"))

    layer0 = _png_bytes(64, 48, (100, 100, 100))
    layer1 = _png_bytes(64, 48, (200, 50, 50))
    calls = []

    def fake_open(req, timeout=None):
        calls.append((req.get_method(), req.full_url))
        if len(calls) == 1:
            body = json.loads(req.data.decode("utf-8"))
            # layers では background=transparent を送らない（Layer 0 背景補完のため）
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

    result, rc = mod.run_request(
        request, req_sha, packet, packet / "outputs",
        api_key="DUMMY_KEY", opener=fake_open, sleep_fn=lambda _: None,
    )
    assert rc == 0 and len(calls) == 2 and calls[1][0] == "GET"
    assert len(result["outputs"]) == 2
    assert [o["role"] for o in result["outputs"]] == ["background", "layer"]
    assert (packet / result["outputs"][0]["file"]).read_bytes() == layer0
    assert (packet / result["outputs"][1]["file"]).read_bytes() == layer1


def test_safety_block_and_secret_redaction_on_error(tmp_path):
    mod = _load_image_gemini()
    packet, req_path, req_sha = _make_packet(tmp_path, kind="edit")
    request = json.loads(req_path.read_text(encoding="utf-8"))

    def blocked_open(req, timeout=None):
        resp = {"id": "inter_blk", "status": "blocked", "error": {"message": "Blocked by safety filter (key=TOP_SECRET_999)"}}
        return _FakeResponse(200, json.dumps(resp).encode("utf-8"))

    result, rc = mod.run_request(
        request, req_sha, packet, packet / "outputs",
        api_key="TOP_SECRET_999", opener=blocked_open,
    )
    assert rc == 1 and result["status"] == "blocked" and result["outputs"] == []
    assert "TOP_SECRET_999" not in (result["reason"] or "")
    assert "***" in (result["reason"] or "")
