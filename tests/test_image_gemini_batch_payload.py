"""バッチ送信前に、手元のパケットと画像出力の設定を照合する。"""
import base64
import json

import pytest
from test_image_gemini_batch import _FakeResponse, _load_batch_mod, _make_packet, _png_bytes


@pytest.mark.parametrize(
    "kind,settings,background,thinking",
    [
        ("generate", {"background": "opaque", "thinking_level": "low"}, "OPAQUE", "LOW"),
        ("cutout", {}, "TRANSPARENT", None),
        ("depth", {}, None, "HIGH"),
        ("normal", {"thinking_level": "minimal"}, None, "MINIMAL"),
        ("layers", {}, None, "HIGH"),
    ],
)
def test_packet_image_output_settings(tmp_path, kind, settings, background, thinking):
    module = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "packet", kind=kind, settings=settings)
    request = json.loads((packet / "request.json").read_text(encoding="utf-8"))
    payload, _ = module.build_generate_content_request(request, packet)
    config = payload["generationConfig"]
    assert config["responseFormat"]["image"] == {"mimeType": "IMAGE_PNG", "delivery": "INLINE"}
    assert "text" in config["responseFormat"]
    assert config.get("imageConfig", {}).get("background") == background
    assert config.get("thinkingConfig", {}).get("thinkingLevel") == thinking


def test_changed_packet_input_stops_before_encoding(tmp_path):
    module = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "packet", kind="edit")
    (packet / "inputs/base.png").write_bytes(_png_bytes(512, 512, (120, 120, 120)))
    with pytest.raises(ValueError, match="sha256"):
        module.build_batch_entries([packet])


def test_structured_mask_mode_marks_roles_and_checks_the_mask(tmp_path):
    module = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "packet", kind="edit")
    request = json.loads((packet / "request.json").read_text(encoding="utf-8"))
    text, _ = module.build_generate_content_request(request, packet)
    parts = text["contents"][0]["parts"]
    assert "imageMetadata" not in parts[0] and "white region" in parts[2]["text"]
    parts = module.build_generate_content_request(request, packet, "structured")[0]["contents"][0]["parts"]
    assert [p.get("imageMetadata") for p in parts] == [{"referenceType": "BASE_IMAGE"}, {"referenceType": "MASK"}, None]
    assert parts[2]["text"] == request["prompt"]
    small, _ = _make_packet(tmp_path, "small", kind="edit", size=(300, 300))
    request = json.loads((small / "request.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="512"):
        module.build_generate_content_request(request, small, "structured")


def _batch_reply(state, *images, usage=None):
    parts = [{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(raw).decode()}} for raw in images]
    rows = [{"metadata": {"key": "item_000"}, "response": {"candidates": [{"content": {"parts": parts}}], "usageMetadata": usage or {}}}]
    body = {"name": "batches/b1", "metadata": {"state": state}}
    if images:
        body["response"] = {"inlinedResponses": {"inlinedResponses": rows}}
    return _FakeResponse(200, json.dumps(body).encode())


def test_wait_ledger_and_two_upscaled_outputs(tmp_path):
    module = _load_batch_mod()
    packet, _ = _make_packet(tmp_path, "packet", kind="upscale", prompt="", size=(64, 64))
    request = json.loads((packet / "request.json").read_text(encoding="utf-8"))
    request["inputs"].append({**request["inputs"][0], "role": "reference"})
    (packet / "request.json").write_text(json.dumps(request), encoding="utf-8")
    state, waits = tmp_path / "state.json", []
    with module.ext.Budget(tmp_path / "ledger.sqlite", max_calls=1) as budget:
        module.submit_batch([packet], state, "K", opener=lambda req, timeout: _batch_reply("JOB_STATE_PENDING"), budget=budget)
        states = iter(["JOB_STATE_RUNNING", "JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"])

        def poll(req, timeout):
            name = next(states)
            images = [_png_bytes(128, 128, (n, n, n)) for n in (10, 90)] if name.endswith("SUCCEEDED") else []
            return _batch_reply(name, *images, usage={"promptTokenCount": 5, "candidatesTokenCount": 20, "totalTokenCount": 25})

        result, code = module.collect_batch(state, "K", opener=poll, wait_s=600, sleep_fn=waits.append, budget=budget)
        assert code == 0 and result["ok"] == 1 and waits == [5.0, 7.5]
        assert budget.totals()["tokens"] == 25
        saved = json.loads((packet / "result.json").read_text(encoding="utf-8"))
        assert [o["file"] for o in saved["outputs"]] == ["outputs/out_00.png", "outputs/out_01.png"]
        other, _ = _make_packet(tmp_path, "other")
        with pytest.raises(module.ext.BudgetExceeded):
            module.submit_batch([other], tmp_path / "other.json", "K", opener=lambda *a, **k: pytest.fail("送った"), budget=budget)
        assert not (tmp_path / "other.json").exists()
