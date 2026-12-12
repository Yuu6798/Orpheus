"""scripts/video_gemini_omni.py のオフライン単体テスト（送信なし・モック HTTP・実ローカル 3xx 拒否）。"""
from __future__ import annotations

import base64
import http.server
import importlib.util
import io
import json
import threading
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "video_gemini_omni.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("video_gemini_omni", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_mod()


class _FakeResp:
    def __init__(self, raw: bytes):
        self._raw = raw

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _write_tiny_png(path: Path) -> None:
    # Valid 1x1 RGB PNG
    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    path.write_bytes(base64.b64decode(png_b64))


def test_is_allowed_api_url_enforces_host_and_rejects_tricks():
    assert MOD.is_allowed_api_url("https://generativelanguage.googleapis.com/v1beta/interactions")
    assert MOD.is_allowed_api_url("https://generativelanguage.googleapis.com:443/v1beta/files/abc?alt=media")
    assert not MOD.is_allowed_api_url("http://generativelanguage.googleapis.com/v1beta/interactions")
    assert not MOD.is_allowed_api_url("https://files.example.invalid/video.mp4")
    assert not MOD.is_allowed_api_url("https://evil.example\\@generativelanguage.googleapis.com/x")
    assert not MOD.is_allowed_api_url("https://user@generativelanguage.googleapis.com/x")
    assert not MOD.is_allowed_api_url("https://generativelanguage.googleapis.com:8443/v1beta/interactions")


def test_default_open_refuses_real_3xx_redirect_without_reaching_target():
    target_hits = []

    class _TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            target_hits.append(self.headers.get("x-goog-api-key"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"leaked")

        def log_message(self, *args):
            pass

    target_srv = http.server.HTTPServer(("127.0.0.1", 0), _TargetHandler)
    target_port = target_srv.server_address[1]

    class _RedirHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
            self.end_headers()

        def log_message(self, *args):
            pass

    redir_srv = http.server.HTTPServer(("127.0.0.1", 0), _RedirHandler)
    redir_port = redir_srv.server_address[1]
    t1 = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=redir_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        req = MOD.urllib.request.Request(
            f"http://127.0.0.1:{redir_port}/start",
            headers={"x-goog-api-key": "SECRET-TOKEN"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            MOD._default_open(req, timeout=5.0)
        assert ei.value.code == 302
        assert target_hits == []
    finally:
        redir_srv.shutdown()
        target_srv.shutdown()


def test_allow_send_guard_and_dry_run(tmp_path):
    img = tmp_path / "start.png"
    _write_tiny_png(img)
    out = tmp_path / "out.mp4"

    with pytest.raises(PermissionError):
        MOD.run_one(out_mp4=out, prompt="steady breeze", image_path=img, allow_send=False, dry_run=False)

    dry = MOD.run_one(out_mp4=out, prompt="steady breeze", image_path=img, duration="4s", dry_run=True)
    assert dry["status"] == "dry_run"
    assert dry["store"] is False
    assert dry["response_format"] == {
        "type": "video",
        "delivery": "uri",
        "aspect_ratio": "16:9",
        "duration": "4s",
        "resolution": "1080p",
    }
    assert not out.exists()


def test_run_one_uri_download_and_foreign_host_rejection(tmp_path):
    img = tmp_path / "start.png"
    _write_tiny_png(img)
    out = tmp_path / "ok.mp4"
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42FAKEVIDEO"
    seen_urls = []

    def _ok_opener(req, timeout):
        seen_urls.append((req.get_method(), req.full_url, req.get_header("X-goog-api-key")))
        if req.get_method() == "POST":
            body = {
                "status": "completed",
                "output_video": {"uri": "https://generativelanguage.googleapis.com/v1beta/files/vid123"},
                "usage": {"total_tokens": 500},
            }
            return _FakeResp(json.dumps(body).encode("utf-8"))
        return _FakeResp(fake_mp4)

    res = MOD.run_one(
        out_mp4=out,
        prompt="camera locked, hair sways",
        image_path=img,
        allow_send=True,
        api_key="DUMMY-KEY",
        opener=_ok_opener,
    )
    assert res["status"] == "ok"
    assert out.read_bytes() == fake_mp4
    assert res["bytes"] == len(fake_mp4)
    assert len(seen_urls) == 2
    assert seen_urls[1][1].endswith("alt=media")
    assert out.with_suffix(".result.json").exists()
    assert out.with_suffix(".response_raw.json").exists()

    # Foreign URI must be rejected without sending a GET request and raw response preserved
    out_bad = tmp_path / "bad.mp4"
    bad_calls = []

    def _foreign_opener(req, timeout):
        bad_calls.append(req.full_url)
        return _FakeResp(json.dumps({"output_video": {"uri": "https://files.example.invalid/evil.mp4"}}).encode())

    res_bad = MOD.run_one(
        out_mp4=out_bad,
        prompt="test",
        image_path=img,
        allow_send=True,
        api_key="DUMMY-KEY",
        opener=_foreign_opener,
    )
    assert res_bad["status"] == "failed"
    assert res_bad["fatal"] is True
    assert len(bad_calls) == 1
    assert not out_bad.exists()
    raw = json.loads(out_bad.with_suffix(".response_raw.json").read_text(encoding="utf-8"))
    assert raw["output_video"]["uri"] == "https://files.example.invalid/evil.mp4"


def test_fatal_402_and_rpd_stop_immediately_without_retries(tmp_path):
    img = tmp_path / "start.png"
    _write_tiny_png(img)
    for code, msg in [(402, '{"error":"Payment Required"}'), (429, '{"error":"Quota exceeded: requests per day"}')]:
        calls = []

        def _err_opener(req, timeout, _code=code, _msg=msg):
            calls.append(1)
            raise urllib.error.HTTPError(req.full_url, _code, "ERR", {}, io.BytesIO(_msg.encode()))

        res = MOD.run_one(
            out_mp4=tmp_path / f"fail_{code}.mp4",
            prompt="test",
            image_path=img,
            retries=3,
            allow_send=True,
            api_key="DUMMY-KEY",
            opener=_err_opener,
            sleep_fn=lambda _: None,
        )
        assert res["status"] == "failed"
        assert res["fatal"] is True
        assert len(calls) == 1  # No retry storm on 402 or RPD!


def test_transient_503_retries_and_succeeds(tmp_path):
    img = tmp_path / "start.png"
    _write_tiny_png(img)
    calls = []
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42RETRYOK"

    def _flaky_opener(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b"busy"))
        return _FakeResp(
            json.dumps({"output_video": {"data": base64.b64encode(fake_mp4).decode("ascii")}}).encode()
        )

    out = tmp_path / "retry_ok.mp4"
    res = MOD.run_one(
        out_mp4=out,
        prompt="test",
        image_path=img,
        retries=2,
        allow_send=True,
        api_key="DUMMY-KEY",
        opener=_flaky_opener,
        sleep_fn=lambda _: None,
    )
    assert res["status"] == "ok"
    assert len(calls) == 2
    assert out.read_bytes() == fake_mp4
    stripped = json.loads(out.with_suffix(".response_raw.json").read_text(encoding="utf-8"))
    assert "data" in stripped["output_video"]
    # Short fake payload is under 256 bytes; verify helper strips large base64
    assert MOD._strip_large_base64({"data": "A" * 300})["data"].startswith("<omitted base64")


def test_run_manifest_skips_existing_and_aborts_after_fatal(tmp_path, monkeypatch):
    img = tmp_path / "start.png"
    _write_tiny_png(img)
    out_dir = tmp_path / "clips"
    out_dir.mkdir()
    (out_dir / "V01.mp4").write_bytes(b"already-here")

    manifest = tmp_path / "jobs.json"
    manifest.write_text(
        json.dumps([
            {"id": "V01", "image": "start.png", "prompt": "skip me"},
            {"id": "V02", "image": "start.png", "prompt": "trigger fatal"},
            {"id": "V03", "image": "start.png", "prompt": "should abort"},
        ]),
        encoding="utf-8",
    )

    called = []

    def _fake_run_one(**kwargs):
        called.append(kwargs["out_mp4"].name)
        return {"status": "failed", "fatal": True, "error": "HTTP 402"}

    monkeypatch.setattr(MOD, "run_one", _fake_run_one)
    results = MOD.run_manifest(
        manifest_path=manifest,
        out_dir=out_dir,
        workers=1,
        stagger_s=0.0,
        allow_send=True,
    )
    assert [r["status"] for r in results] == ["skipped_existing", "failed", "aborted_fatal"]
    assert called == ["V02.mp4"]


def test_get_retry_reuses_the_accepted_generation(tmp_path):
    seen = []

    def opener(req, timeout):
        seen.append((req.get_method(), req.full_url))
        if req.get_method() == "POST":
            return _FakeResp(b'{"output_video":{"uri":"files/job1"}}')
        if len(seen) == 2:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b"busy"))
        return _FakeResp(b"mp4-body")

    result = MOD.run_one(out_mp4=tmp_path / "clip.mp4", prompt="test", allow_send=True, api_key="TEST",
                         opener=opener, retries=1, sleep_fn=lambda _: None)
    assert result["status"] == "ok"
    assert [method for method, _ in seen] == ["POST", "GET", "GET"]
    assert seen[1] == seen[2]


@pytest.mark.parametrize("failure", ["invalid_json", "write", "lost_response", "empty_download"])
def test_post_is_not_repeated_on_an_uncertain_or_local_failure(tmp_path, monkeypatch, failure):
    seen = []

    def opener(req, timeout):
        seen.append(req.get_method())
        if failure == "invalid_json":
            return _FakeResp(b"not-json")
        if failure == "lost_response":
            raise TimeoutError()
        if req.get_method() == "POST":
            return _FakeResp(b'{"output_video":{"uri":"files/job2"}}')
        return _FakeResp(b"" if failure == "empty_download" else b"video")

    out = tmp_path / "job.mp4"
    if failure == "write":
        original = MOD.os.replace

        def fail_save(src, dest):
            if dest == out:
                raise OSError("no space")
            return original(src, dest)
        monkeypatch.setattr(MOD.os, "replace", fail_save)

    result = MOD.run_one(out_mp4=out, prompt="test", allow_send=True, api_key="TEST",
                         opener=opener, retries=2, sleep_fn=lambda _: None)
    assert result["status"] == "failed"
    assert seen.count("POST") == 1
    assert not out.exists()
    if failure == "invalid_json":
        assert out.with_suffix(".response_raw.json").read_bytes() == b"not-json"


def test_fatal_interrupts_a_worker_already_waiting_to_submit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    waiting = threading.Event()

    class Stop(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(3)

    calls = []

    def run(**kwargs):
        calls.append(kwargs["out_mp4"].name)
        assert waiting.wait(3)
        return {"status": "failed", "fatal": True}

    # Coordinate both workers without depending on which thread starts first or on machine speed.
    monkeypatch.setattr(MOD, "threading", SimpleNamespace(Event=Stop, Lock=threading.Lock))
    monkeypatch.setattr(MOD, "time", SimpleNamespace(monotonic=lambda: 1000.))
    monkeypatch.setattr(MOD, "run_one", run)
    manifest = tmp_path / "jobs.json"
    manifest.write_text(json.dumps([{"id": name, "prompt": "test"} for name in ("a", "b")]))
    results = MOD.run_manifest(manifest_path=manifest, out_dir=tmp_path, workers=2, stagger_s=5, allow_send=True)
    assert sorted(r["status"] for r in results) == ["aborted_fatal", "failed"]
    assert len(calls) == 1


def test_fatal_error_during_retry_backoff_stops_further_posts(tmp_path):
    seen = []

    class CancelOnWait(threading.Event):
        def wait(self, timeout=None):
            self.set()
            return True

    def busy(req, timeout):
        seen.append(req.get_method())
        raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b"busy"))

    result = MOD.run_one(out_mp4=tmp_path / "job.mp4", prompt="test", allow_send=True, api_key="TEST",
                         opener=busy, retries=2, stop_event=CancelOnWait())
    assert seen == ["POST"] and result["status"] == "aborted_fatal"


def test_daily_limit_beyond_error_preview_still_cancels(tmp_path):
    def limited(req, timeout):
        body = io.BytesIO(b"x" * 600 + b"RequestsPerDayPerProjectPerModel")
        raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, body)

    result = MOD.run_one(out_mp4=tmp_path / "job.mp4", prompt="test", allow_send=True, api_key="TEST",
                         opener=limited, sleep_fn=lambda _: pytest.fail("daily limit cannot retry"))
    assert result["fatal"] is True and len(result["error"]) < 550


@pytest.mark.parametrize("ids", [("same", "same"), ("first", "../other"), ("first", ""), (1, "1")])
def test_invalid_manifest_outputs_stop_before_first_job(tmp_path, monkeypatch, ids):
    manifest = tmp_path / "jobs.json"
    manifest.write_text(json.dumps([dict(id=cid, prompt="test") for cid in ids]))
    monkeypatch.setattr(MOD, "run_one", lambda **kw: pytest.fail("job submitted"))
    with pytest.raises(ValueError, match="id"):
        MOD.run_manifest(manifest_path=manifest, out_dir=tmp_path, allow_send=True)


def test_manifest_honors_explicit_store_in_dry_run(tmp_path, capsys):
    manifest = tmp_path / "jobs.json"
    manifest.write_text(json.dumps([dict(id="clip", prompt="test")]))
    args = ["--manifest", str(manifest), "--out-dir", str(tmp_path), "--dry-run"]
    for flags, expected in [([], False), (["--store"], True)]:
        assert MOD.main(args + flags) == 0
        assert json.loads(capsys.readouterr().out)[0]["store"] is expected
