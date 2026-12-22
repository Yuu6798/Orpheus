"""VLM のアダプタ（Claude・Gemini・OpenAI 互換）の依頼・返答・上限・やり直し・キャッシュと、続きのコマを並べる見せ方。
どれも偽の client か手元の偽サーバーで確かめる（外へは送らない）。"""
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("cv2")

from PIL import Image

from mv_pipeline.inspection import demo, run, strip, vlm
from mv_pipeline.io import PipelineError, read_json, sha256

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    root = tmp_path_factory.mktemp("adapters")
    demo.create(root, anomalies=["glitch", "fragment"])
    _, out = run.run(root / "inspect.json", root / "out", vlm_packet=True)
    path = out / "vlm" / "request.json"
    request = read_json(path)
    request["frames"] = request["frames"][:3]
    small = path.with_name("small.json")
    small.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
    return small


@pytest.fixture
def server():
    """replies の順に (状態, ヘッダー, 本文) を返し、来た依頼を requests に残す。足りなくなったら最後のものを返し続ける。"""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            status, headers, reply = self.server.replies.pop(0) if len(self.server.replies) > 1 else self.server.replies[0]
            data = json.dumps(reply(body) if callable(reply) else reply).encode()
            self.send_response(status)
            for key, value in {"Content-Type": "application/json", "Content-Length": str(len(data)), **headers}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests, httpd.replies = [], []
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _gemini(findings, **extra):
    text = json.dumps({"findings": findings})
    return {"id": "i1", "status": "completed", "model": "served", "usage": {"total_input_tokens": 100, "total_output_tokens": 10, "total_tokens": 150},
            "steps": [{"type": "thought", "content": [{"type": "text", "text": "途中"}]}, {"type": "model_output", "content": [{"type": "text", "text": text}]}], **extra}


def test_gemini_request_and_reply_keep_the_key_out_and_turn_the_box_around(packet, server, tmp_path, monkeypatch):
    module = _load("vlm_gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-value")
    ids = [item["id"] for item in read_json(packet)["frames"]]
    server.replies = [(200, {}, _gemini([{"frame_id": ids[0], "category": "shape", "description": "腕の先に塊", "box_2d": [100, 200, 300, 600]},
                                         {"frame_id": "x@9", "category": "shape", "description": "依頼に無い"}])),
                      (400, {}, {"error": {"message": "bad key secret-key-value"}})]
    out = tmp_path / "r.json"
    args = ["--request", str(packet), "--output", str(out), "--base-url", server.url + "/v1beta", "--batch-size", "2", "--ledger", str(tmp_path / "l.sqlite"),
            "--prices", _prices(tmp_path)]
    assert module.main(args) == 0
    call = server.requests[0]
    assert call["path"] == "/v1beta/interactions" and call["headers"]["x-goog-api-key"] == "secret-key-value" and call["body"]["store"] is False
    assert call["body"]["response_format"]["schema"]["properties"]["findings"]["items"]["properties"]["frame_id"]["enum"] == ids[:2]
    assert sum(part["type"] == "image" for part in call["body"]["input"]) == 3                      # 設定画 1 枚とコマ 2 枚
    response = read_json(out)
    assert response["findings"] == [{"frame_id": ids[0], "category": "shape", "description": "腕の先に塊", "box": [0.2, 0.1, 0.6, 0.3]}]
    assert response["x_dropped"] == 1                                                                # 捨てた指摘を、無かったことにしない
    assert response["request_sha256"] == sha256(packet) and [u["frame_id"] for u in response["x_unreviewed"]] == ids[2:]
    assert response["x_usage"] == {"input_tokens": 100, "output_tokens": 50} and response["x_budget"]["cost"] == pytest.approx(0.0006)
    assert response["x_calls"] == 2 and response["x_budget"]["calls"] == 1                               # 断られた送信は、台帳では数えない
    assert "secret-key-value" not in out.read_text(encoding="utf-8") and b"secret-key-value" not in (tmp_path / "l.sqlite").read_bytes()


def test_only_the_official_host_or_this_machine_gets_the_key(packet, tmp_path, monkeypatch, server):
    common, module = _load("vlm_common"), _load("vlm_gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    for url in ("http://generativelanguage.googleapis.com/v1beta", "https://example.com/v1", "https://generativelanguage.googleapis.com@example.com/", "file:///etc"):
        with pytest.raises(SystemExit):
            module.main(["--request", str(packet), "--output", str(tmp_path / "r.json"), "--base-url", url])
    assert common.check_url("https://generativelanguage.googleapis.com/v1beta", module.HOST).endswith("/v1beta")
    with pytest.raises(ValueError):
        common.check_url("https://example.com/v1")
    assert common.check_url("https://example.com/v1", allow_remote=True) and pytest.raises(ValueError, common.check_url, "http://example.com/v1", None, True)
    server.replies = [(302, {"Location": "http://127.0.0.1:9/elsewhere"}, {})]                      # 転送は追わない
    assert "302" in common.post_json(server.url, {}, {"x": "k"}, 5)["error"] and len(server.requests) == 1


def test_only_refusals_before_acceptance_are_sent_again(packet, server, tmp_path, monkeypatch):
    module = _load("vlm_gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    waits = []
    monkeypatch.setattr(module.common.time, "sleep", waits.append)
    base = ["--request", str(packet), "--base-url", server.url, "--batch-size", "3"]
    server.replies = [(429, {"Retry-After": "7"}, {}), (503, {}, {}), (200, {}, _gemini([]))]
    assert module.main([*base, "--output", str(tmp_path / "a.json")]) == 0
    assert waits[0] == 7.0 and 4.0 <= waits[1] <= 5.0 and read_json(tmp_path / "a.json")["x_calls"] == 3 and read_json(tmp_path / "a.json")["x_unreviewed"] == []
    for status, headers, times in ((503, {}, 3), (500, {}, 1), (400, {}, 1), (429, {"Retry-After": "9999"}, 1)):   # 500 は受け付けられたかもしれない
        server.replies, server.requests[:] = [(status, headers, {})], []
        assert module.main([*base, "--output", str(tmp_path / "b.json")]) == 1 and len(server.requests) == times    # 1 枚も見られなければ終了コード 1
        assert f"HTTP {status}" in read_json(tmp_path / "b.json")["x_unreviewed"][0]["reason"]


def _prices(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"currency": "x", "models": {"gemini-3.8-flash": {"per_million_input_tokens": 1, "per_million_output_tokens": 10}}}), encoding="utf-8")
    return str(path)


def test_the_limits_stop_before_sending_and_add_up_in_the_ledger(packet, server, tmp_path, monkeypatch):
    module = _load("vlm_gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    server.replies = [(200, {}, _gemini([], usage={"total_input_tokens": 0, "total_output_tokens": 10000, "total_tokens": 10000}))]
    base = ["--request", str(packet), "--output", str(tmp_path / "r.json"), "--base-url", server.url, "--batch-size", "1"]
    with pytest.raises(SystemExit):
        module.main([*base, "--max-cost", "1"])
    with pytest.raises(SystemExit):
        module.main([*base, "--max-cost", "1", "--prices", _prices(tmp_path), "--model", "unpriced"])
    assert module.main([*base, "--prices", _prices(tmp_path), "--max-cost", "0.25"]) == 0                 # 1 回 0.1。3 回目は 0.3 の見込みなので送らない
    result = read_json(tmp_path / "r.json")
    assert len(server.requests) == 2 and result["x_budget"]["cost"] == pytest.approx(0.2)
    assert len(result["x_unreviewed"]) == 1 and "--max-cost" in result["x_unreviewed"][0]["reason"]
    ledger = ["--ledger", str(tmp_path / "l.sqlite"), "--max-calls", "4"]
    server.requests[:] = []
    assert module.main([*base, *ledger]) == 0 and module.main([*base, *ledger]) == 0 and len(server.requests) == 4  # 2 回の実行の累計


def test_the_cache_answers_the_same_batch_without_sending(packet, server, tmp_path, monkeypatch, capsys):
    module = _load("vlm_gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    ids = [item["id"] for item in read_json(packet)["frames"]]
    server.replies = [(200, {}, _gemini([{"frame_id": ids[0], "category": "motion", "description": "飛び"}])), (503, {}, {})]
    base = ["--request", str(packet), "--base-url", server.url, "--batch-size", "2", "--cache", str(tmp_path / "cache")]
    assert module.main([*base, "--output", str(tmp_path / "a.json"), "--max-calls", "2"]) == 0
    first = read_json(tmp_path / "a.json")
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 1                                          # 失敗したバッチは残さない
    capsys.readouterr()
    assert module.main([*base, "--output", "unused", "--dry-run"]) == 0 and json.loads(capsys.readouterr().out)["cached"] == 1
    server.requests[:] = []
    assert module.main([*base, "--output", str(tmp_path / "b.json"), "--max-calls", "0"]) == 0 and server.requests == []
    second = read_json(tmp_path / "b.json")
    assert second["findings"] == first["findings"] != [] and second["x_batches"][0]["cached"] and second["x_usage"] is None
    assert module.main([*base, "--output", str(tmp_path / "c.json"), "--max-calls", "0", "--model", "other"]) == 1      # モデルが違えば別
    monkeypatch.setattr(module, "API_REVISION", "later")
    assert module.main([*base, "--output", str(tmp_path / "e.json"), "--max-calls", "0"]) == 1                    # API の版・送り先が違っても別
    monkeypatch.undo()
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    other = [server.url + "/v2" if a == server.url else a for a in base]
    assert module.main([*other, "--output", str(tmp_path / "f.json"), "--max-calls", "0"]) == 1
    stored = next((tmp_path / "cache").rglob("*.json"))
    assert not any(word in stored.read_text(encoding="utf-8") for word in ("base64", "instructions", "data"))
    stored.write_text("{", encoding="utf-8")
    assert module.main([*base, "--output", str(tmp_path / "d.json"), "--max-calls", "0"]) == 1                    # 壊れていれば使わない


def test_a_local_openai_style_server_is_used_only_on_this_machine(packet, server, tmp_path):
    module = _load("vlm_openai_compat")
    ids = [item["id"] for item in read_json(packet)["frames"]]

    def reply(body):
        wanted = next(i for i in ids if any(i in part.get("text", "") for part in body["messages"][1]["content"]))
        text = json.dumps({"findings": [{"frame_id": wanted, "category": "other", "description": "透かし", "box": [0.1, 0.1, 0.5, 0.5]}]})
        return {"model": "local", "choices": [{"finish_reason": "stop", "message": {"content": f"```json\n{text}\n```" if "response_format" not in body else text}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
    server.replies = [(200, {}, reply)]
    base = ["--request", str(packet), "--output", str(tmp_path / "r.json"), "--model", "m"]
    assert module.main([*base, "--base-url", server.url + "/v1"]) == 0
    assert len(server.requests) == 3 and server.requests[0]["path"] == "/v1/chat/completions" and "authorization" not in server.requests[0]["headers"]
    assert server.requests[0]["body"]["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/")
    result = read_json(tmp_path / "r.json")
    assert [f["frame_id"] for f in result["findings"]] == ids and result["x_usage"] == {"prompt_tokens": 21, "completion_tokens": 9}
    assert module.main([*base, "--base-url", server.url + "/v1", "--plain-json"]) == 0 and len(read_json(tmp_path / "r.json")["findings"]) == 3
    with pytest.raises(SystemExit):
        module.main([*base, "--base-url", "https://example.com/v1"])


def test_a_failure_that_may_have_been_accepted_is_counted(packet, server, tmp_path, monkeypatch):
    common, module = _load("vlm_common"), _load("vlm_gemini")
    assert {s: common.refused(s) for s in (0, 400, 408, 429, 499, 500, 502, 503, 504, 529)} == {
        400: "refused", 429: "refused", 503: "refused", 529: "refused", **{s: "unknown" for s in (0, 408, 499, 500, 502, 504)}}
    assert not any(common.resend(s) for s in (0, 408, 499, 500, 504))
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    base = ["--request", str(packet), "--output", str(tmp_path / "r.json"), "--base-url", server.url, "--batch-size", "3"]
    for reply, calls, reason in (((408, {}, {}), 1, "HTTP 408"), ((400, {}, {}), 0, "HTTP 400"),
                                 ((200, {"Content-Length": "9999", "Connection": "close"}, {"id": "x"}), 1, "受け付けられたか分かりません")):   # 返答の途中で切れる
        server.replies, server.requests[:] = [reply], []
        assert module.main(base) == 1 and len(server.requests) == 1                                          # 落ちずに記録し、送り直さない
        result = read_json(tmp_path / "r.json")
        assert result["x_budget"]["calls"] == calls and reason in result["x_unreviewed"][0]["reason"]


def test_without_usage_a_token_limit_stops_at_the_second_batch(packet, server, tmp_path):
    module = _load("vlm_openai_compat")
    server.replies = [(200, {}, {"choices": [{"finish_reason": "stop", "message": {"content": '{"findings": []}'}}]})]    # usage を返さない相手
    base = ["--request", str(packet), "--output", str(tmp_path / "r.json"), "--model", "m", "--base-url", server.url, "--max-tokens", "100000"]
    assert module.main(base) == 0 and len(server.requests) == 1
    assert [("見込みが立たない" in u["reason"]) for u in read_json(tmp_path / "r.json")["x_unreviewed"]] == [True, True]
    server.requests[:] = []
    assert module.main([*base, "--tokens-per-call", "1000"]) == 0 and len(server.requests) == 3 and read_json(tmp_path / "r.json")["x_unreviewed"] == []


def test_findings_the_adapter_cannot_read_are_kept_as_other_or_counted(packet, server, tmp_path):
    module = _load("vlm_openai_compat")
    ids = [item["id"] for item in read_json(packet)["frames"]]
    text = json.dumps({"findings": [{"frame_id": ids[0], "category": "形状", "description": "指が多い", "box": [0, 0, 300, 400]},
                                    {"frame_id": "コマ 3", "category": "shape", "description": "腕"}]})
    server.replies = [(200, {}, {"choices": [{"finish_reason": "stop", "message": {"content": text}}]})]
    base = ["--request", str(packet), "--output", str(tmp_path / "r.json"), "--model", "m", "--base-url", server.url, "--batch-size", "3", "--plain-json",
            "--cache", str(tmp_path / "cache")]
    for _ in range(2):                                                                                # キャッシュから答えたときも同じ
        assert module.main(base) == 0
        response = read_json(tmp_path / "r.json")
        assert response["findings"] == [{"frame_id": ids[0], "category": "other", "description": "指が多い", "box": None}] and response["x_dropped"] == 1
    assert len(server.requests) == 1
    _, warnings = vlm.read_response(tmp_path / "r.json", read_json(packet), sha256(packet))
    assert any("1 件" in w and "取り込んでいません" in w for w in warnings)


def test_a_bundled_sender_cannot_be_called_as_local(tmp_path):
    def config(name, *extra):
        path = tmp_path / "a.json"
        path.write_text(json.dumps({"tool": "t", "version": "1", "sends_data": False, "argv": [sys.executable, str(SCRIPTS / name), *extra]}), encoding="utf-8")
        return path
    for name, extra in (("vlm_claude.py", ()), ("vlm_gemini.py", ()), ("vlm_openai_compat.py", ("--allow-remote",))):
        with pytest.raises(PipelineError, match="sends_data"):
            vlm.load_adapter(config(name, *extra))
    assert vlm.load_adapter(config("vlm_openai_compat.py"))["sends_data"] is False


def test_frames_that_cannot_be_decoded_are_not_counted_as_shown(tmp_path, monkeypatch):
    demo.create(tmp_path, anomalies=["glitch"])
    real = vlm.write_packet

    def lossy(out, selection, grabbed, *rest):
        grabbed["demo"].pop(30, None)
        return real(out, selection, grabbed, *rest)
    monkeypatch.setattr(vlm, "write_packet", lossy)
    result, _ = run.run(tmp_path / "inspect.json", tmp_path / "out", vlm_packet=True)
    assert [e["frames"] for e in result["vlm"]["frames"]["unsent"]] == [[30, 31]]
    assert any(s["check"] == "vlm" and "30 は復号できず" in s["reason"] for s in result["skipped"])


class _Client:
    """anthropic.Anthropic の beta.messages.create の形だけを真似る。例外を渡すと投げる。"""

    def __init__(self, *replies):
        self.replies, self.calls, self.beta = list(replies), [], self
        self.messages, self.stop_reason = self, "end_turn"

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        block = type("Block", (), {"type": "text", "text": json.dumps({"findings": reply})})
        return type("Message", (), {"content": [block], "stop_reason": self.stop_reason, "model": "served", "usage": None})


class _Status(Exception):
    def __init__(self, status, wait):
        super().__init__("busy")
        self.status_code, self.message, self.response = status, "busy", type("Response", (), {"headers": {"retry-after": wait}})


def test_claude_counts_its_own_retries_and_can_ask_for_pixels(packet):
    module, waits = _load("vlm_claude"), []
    request = read_json(packet)
    ids = [item["id"] for item in request["frames"]]
    with Image.open(packet.parent / request["frames"][0]["file"]) as picture:
        width, height = picture.size
    client = _Client(_Status(529, "3"), [{"frame_id": ids[0], "category": "shape", "description": "塊", "box": [0, 0, width / 2, height]}])
    session = module.common.Session("t", "claude-opus-5-5", sleep=waits.append)
    findings, unreviewed, log, _ = module.review(client, request, packet.parent, "claude-opus-5-5", "high", 3, lambda t: None, (_Status, KeyError), session, "pixels")
    assert findings[0]["box"] == [0.0, 0.0, 0.5, 1.0] and unreviewed == [] and waits[0] >= 3.0 and len(waits) == 1 and log[0]["calls"] == 2
    assert "画素" in client.calls[0]["system"] and client.calls[0]["fallbacks"] == "default" and client.calls[0]["model"] == "claude-opus-5-5"
    session = module.common.Session("t", "claude-opus-5-5")                                            # 状態番号の分からない失敗は、受け付け不明として数える
    _, unreviewed, _, _ = module.review(_Client(_Status(None, "1")), request, packet.parent, "claude-opus-5-5", "high", 3, lambda t: None, (_Status, KeyError), session)
    assert len(unreviewed) == 3 and session.sent == 1 and session.budget.totals()["calls"] == 1
    client = _Client([])
    client.stop_reason = "schema_enforcement_failed"                                                  # 途中で終わった返答を、指摘なしにしない
    _, unreviewed, _, _ = module.review(client, request, packet.parent, "claude-opus-5-6", "high", 3, lambda t: None, (_Status, KeyError))
    assert len(unreviewed) == 3 and "schema_enforcement_failed" in unreviewed[0]["reason"]
    client = _Client([])
    module.review(client, request, packet.parent, "claude-haiku-5-5", "low", 3, lambda t: None, (_Status, KeyError))
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0] and "画素" not in client.calls[0]["system"]


def test_a_strip_shows_neighbouring_frames_and_its_box_goes_back_to_the_frame(tmp_path):
    demo.create(tmp_path, anomalies=["glitch"])
    raw = read_json(tmp_path / "inspect.json")
    (tmp_path / "s.json").write_text(json.dumps({**raw, "vlm": {"layout": "strip", "max_frames": 4, "strip_frames": 4, "strip_gap_s": 0.05}}), encoding="utf-8")
    _, out = run.run(tmp_path / "s.json", tmp_path / "a", vlm_packet=True)
    request = read_json(out / "vlm" / "request.json")
    item = next(f for f in request["frames"] if f["why"].startswith("event:"))
    assert len(item["panels"]) == 4 and item["frame"] in [p["frame"] for p in item["panels"]] and "時刻の順" in request["instructions"]
    with Image.open(out / "vlm" / item["file"]) as picture:
        assert max(picture.size) <= 1536
    panel = item["panels"][-1]
    x0, y0, x1, y1 = panel["box"]
    box = [x0 + 0.5 * (x1 - x0), y0, x1, y1]
    response = {"schema_version": "inspect-vlm-response/0.1", "tool": {"name": "hand"}, "request_sha256": sha256(out / "vlm" / "request.json"),
                "findings": [{"frame_id": item["id"], "category": "motion", "description": "飛び", "box": box}]}
    (tmp_path / "r.json").write_text(json.dumps(response), encoding="utf-8")
    result, _ = run.run(tmp_path / "s.json", tmp_path / "b", vlm_response=tmp_path / "r.json")
    signal = next(s for e in result["events"] for s in e["signals"] if s["check"] == "vlm")
    assert signal["peak"] == panel["frame"] and signal["region"] == pytest.approx([0.5, 0, 1, 1], abs=0.01) and signal["frame_id"] == item["id"]
    _, single = run.run(tmp_path / "inspect.json", tmp_path / "c", vlm_packet=True)                   # 既定の依頼は今までと同じ形
    default = read_json(single / "vlm" / "request.json")
    assert not any("panels" in f or "strip" in f for f in default["frames"]) and "時刻の順" not in default["instructions"]


def test_strip_frames_stay_inside_the_inspected_range():
    clip = {"fps": 10, "inspected": [5, 30]}
    settings = {"strip_frames": 5, "strip_gap_s": 0.2}
    assert strip.frames_for({"frame": 15}, clip, settings) == [11, 13, 15, 17, 19]
    assert strip.frames_for({"frame": 5}, clip, settings) == [5, 7, 9, 11, 13]
    assert strip.frames_for({"frame": 29}, clip, settings) == [21, 23, 25, 27, 29]
    assert strip.locate({"frame": 9, "panels": [{"frame": 8, "box": [0, 0, 0.5, 1]}]}, None) == (9, None)
