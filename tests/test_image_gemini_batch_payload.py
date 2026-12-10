"""バッチ送信前に、手元のパケットと画像出力の設定を照合する。"""
import json

import pytest

from test_image_gemini_batch import _load_batch_mod, _make_packet, _png_bytes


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
