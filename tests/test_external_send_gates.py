"""外部 API の全入口（画像・Batch・動画・視覚モデル）で、--dry-run・--allow-send なし・上限の引数が、どの形でも送る前に効くこと。

本物の main を通し、通信の口（urllib と anthropic の SDK）だけを、数えて返す偽物に替える。"""
import base64
import hashlib
import importlib.util
import io
import json
import sys
import time
import types
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from mv_pipeline import adapter_process, cli, handoff_job, handoff_video
from mv_pipeline.inspection import external
from mv_pipeline.io import PipelineError

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
VLM = [name for name in ("vlm_claude", "vlm_gemini", "vlm_openai_compat") if (SCRIPTS / f"{name}.py").is_file()]
MODELS = ("gemini-nano-banana-3", "gemini-omni-1.2-flash")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"gate_{name}", SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png():
    data = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(data, "PNG")
    return data.getvalue()


PNG = _png()


class _Reply:
    status = 200

    def __init__(self, body, headers=None):
        self.body, self.headers = json.dumps(body).encode(), headers or {}

    def read(self, *_):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


@pytest.fixture
def sent(monkeypatch):
    """通信の口を替え、来た要求の (メソッド, URL) を残す。鍵はどれもある状態にする。"""
    seen = []

    def fake_open(self, request, data=None, timeout=None):
        url, method = request.full_url, request.get_method()
        seen.append((method, url))
        encoded = base64.b64encode(PNG).decode()
        if "/upload/" in url:
            return _Reply({}, {"x-goog-upload-url": "https://generativelanguage.googleapis.com/put"})
        if url.endswith("/put"):
            return _Reply({"file": {"name": "files/f1", "state": "ACTIVE"}})
        if "batch" in url:
            rows = [{"metadata": {"key": "item_000"}, "response": {"candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "image/png", "data": encoded}}]}}]}}]
            return _Reply({"name": "batches/one", "metadata": {"state": "JOB_STATE_PENDING" if method == "POST" else "JOB_STATE_SUCCEEDED"},
                           "response": {"inlinedResponses": rows}})
        return _Reply({"id": "i1", "status": "completed", "output_video": {"data": encoded}, "usage": {"total_tokens": 5},
                       "steps": [{"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "data": encoded}]}]})

    class Client:
        def __init__(self, **_):
            pass

        def __getattr__(self, name):
            return self

        def __call__(self, *_, **__):
            seen.append(("POST", "anthropic"))
            raise Failure("偽の失敗")

    class Failure(Exception):
        status_code, response, message = 400, None, "偽の失敗"

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(
        Anthropic=Client, APIStatusError=Failure, APIConnectionError=ConnectionError, __version__="0"))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setenv("GEMINI_API_KEY", "TEST")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "TEST")
    monkeypatch.delenv("ORPHEUS_API_LEDGER", raising=False)
    return seen


def _files(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _packet(root, **request):
    root.mkdir()
    (root / "start.png").write_bytes(PNG)
    path = root / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return path


def _video_packet(root):
    return _packet(root / "pkt", schema_version="video-job-request/0.1", prompt="wind", inputs=[{"role": "start_frame", "file": "start.png"}],
                   settings={"duration_s": 4})


def _image_packet(root):
    return _packet(root / "pkt", schema_version="image-job-request/0.1", kind="generate", prompt="portrait", inputs=[], settings={},
                   expected={}, output_format="PNG")


def _adapter_args(request):
    return ["--request", str(request), "--output", str(request.with_name("result.json"))]


# それぞれの形: (script, [送る引数])。--allow-send は付けずに返す。
def _video_single(root):
    return "video_gemini_omni", ["--prompt", "wind", "--out", str(root / "clip.mp4")]


def _video_manifest(root):
    (root / "jobs.json").write_text(json.dumps([{"id": "a", "prompt": "wind"}, {"id": "b", "prompt": "rain"}]), encoding="utf-8")
    return "video_gemini_omni", ["--manifest", str(root / "jobs.json"), "--out-dir", str(root / "clips"), "--stagger-s", "0"]


def _video_request(root):
    request = _video_packet(root)
    return "video_gemini_omni", [*_adapter_args(request), "--outputs-dir", str(request.parent / "outputs")]


def _image_request(root):
    return "image_gemini", _adapter_args(_image_packet(root))


def _batch_inline(root):
    return "image_gemini_batch", ["submit", "--state", str(root / "state.json"), "--packet", str(_image_packet(root).parent), "--mode", "inline"]


def _batch_file(root):
    return "image_gemini_batch", [*_batch_inline(root)[1][:-1], "file"]


def _vlm(name):
    def build(root):
        request = _packet(root / "pkt", schema_version="inspect-vlm-request/0.1", language="ja", instructions="見る", categories={"shape": "形"},
                          reference=[], frames=[{"id": "f1", "file": "start.png", "clip": "c", "frame": 0, "t": 0.0}], response_schema={})
        return name, [*_adapter_args(request), *(["--model", "m"] if name == "vlm_openai_compat" else [])]
    build.__name__ = f"_{name}"
    return build


SHAPES = [_video_single, _video_manifest, _video_request, _batch_inline, _batch_file, _image_request, *map(_vlm, VLM)]
LOCAL = {"_vlm_openai_compat"}                             # 既定の相手はこの PC。--allow-send は要らない
GUARDED = [shape for shape in SHAPES if shape.__name__ not in LOCAL]


def _run(script, argv):
    """main を呼ぶ → 終了コード（引数の誤りは SystemExit の番号、送信の拒否は 1）。"""
    try:
        return _load(script).main(argv)
    except SystemExit as error:
        return error.code
    except (PermissionError, RuntimeError, ValueError):
        return 1


def _posts(sent):
    return [url for method, url in sent if method != "GET"]


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_really_sends_when_allowed(shape, tmp_path, sent):
    """この表の偽の口が、通るときは確かに数えること（下の 0 回が、口を外しただけの見かけにならないように）。"""
    script, argv = shape(tmp_path)
    _run(script, [*argv, "--allow-send"])
    assert _posts(sent)


@pytest.mark.parametrize("allowed", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_dry_run_never_sends_or_writes(shape, allowed, tmp_path, sent, capsys):
    script, argv = shape(tmp_path)
    before = _files(tmp_path)
    extra = ["--allow-send"] if allowed else []
    assert _run(script, [*argv, "--dry-run", *extra]) == 0
    assert sent == [] and _files(tmp_path) == before
    assert json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("shape", GUARDED)
def test_without_allow_send_nothing_is_sent_or_written(shape, tmp_path, sent):
    script, argv = shape(tmp_path)
    before = _files(tmp_path)
    assert _run(script, argv) != 0
    assert sent == [] and _files(tmp_path) == before


@pytest.mark.parametrize("name", VLM)
def test_a_vision_adapter_asks_only_before_leaving_this_machine(name, tmp_path, sent, capsys):
    """手元のサーバーへは許可なしで渡せる。外の相手は、--allow-remote だけでは送らない。"""
    script, argv = _vlm(name)(tmp_path)
    if name != "vlm_claude":
        _run(script, [*argv, "--base-url", "http://127.0.0.1:9/v1", "--output", str(tmp_path / "local.json")])
        assert sent and all(url.startswith("http://127.0.0.1:9/") for _, url in sent)
        sent.clear()
    away = ["--base-url", "https://example.com/v1", "--allow-remote"] if name == "vlm_openai_compat" else []
    assert _run(script, [*argv, *away]) == 2 and sent == [] and "--allow-send" in capsys.readouterr().err
    _run(script, [*argv, *away, "--allow-send"])
    assert _posts(sent)


@pytest.mark.parametrize("limit", ["calls", "tokens", "cost"])
@pytest.mark.parametrize("shape", [s for s in SHAPES if s.__name__ != "_vlm_claude" or (SCRIPTS / "vlm_common.py").is_file()])
def test_limits_stop_every_shape_before_sending(shape, limit, tmp_path, sent):
    script, argv = shape(tmp_path)
    prices = tmp_path / "prices.json"
    models = (*MODELS, "m", *(getattr(_load(script), name) for name in ("DEFAULT_MODEL",) if hasattr(_load(script), name)))
    prices.write_text(json.dumps({"currency": "X", "models": {m: {"per_million_input_tokens": 1, "per_million_output_tokens": 1} for m in models}}),
                      encoding="utf-8")
    limits = {"calls": ["--max-calls", "0"], "tokens": ["--max-tokens", "10", "--tokens-per-call", "11"],
              "cost": ["--max-cost", "0.000001", "--tokens-per-call", "1000", "--prices", str(prices)]}[limit]
    assert _run(script, [*argv, *limits, "--allow-send"]) != 0
    assert sent == []


def _pending(shape, root):
    """受け付け済みの依頼の続き（控えがある状態）を作る。"""
    script, argv = shape(root)
    module = _load(script)
    if shape is _video_single:
        payload, inputs = module.build_payload(prompt="wind")
        note, sha = root / "clip.job.json", module.ext.fingerprint(module.request_record(payload, inputs, False))
    elif shape is _video_request:
        payload, inputs = module.build_payload(prompt="wind", image_path=root / "pkt/start.png", duration="4s")
        note, sha = root / "pkt/pending.json", module.ext.fingerprint(module.request_record(payload, inputs, False))
    else:
        note, sha = root / "pkt/pending.json", hashlib.sha256((root / "pkt/request.json").read_bytes()).hexdigest()
    note = module.ext.JobNote(note)
    note.begin(sha, model=module.DEFAULT_MODEL)
    note.accepted(interaction_id="i1")
    return script, argv


@pytest.mark.parametrize("shape", [_video_single, _video_request, _image_request])
def test_resuming_follows_the_same_rules(shape, tmp_path, sent):
    script, argv = _pending(shape, tmp_path)
    before = _files(tmp_path)
    assert _run(script, [*argv, "--dry-run"]) == 0 and sent == []
    assert _run(script, argv) != 0 and sent == []
    assert _files(tmp_path) == before
    assert _run(script, [*argv, "--max-calls", "0", "--allow-send"]) == 0       # 送ったときに数えてあるので、続きの受け取りは上限で止めない
    assert sent and _posts(sent) == []


def test_batch_follow_ups_never_create_a_job(tmp_path, sent):
    script, argv = _batch_inline(tmp_path)
    assert _run(script, [*argv, "--allow-send"]) == 0
    sent.clear()
    state = ["--state", str(tmp_path / "state.json")]
    assert _run(script, ["cancel", *state]) != 0 and sent == []
    assert _run(script, ["status", *state]) == 0
    assert _run(script, ["collect", *state, "--max-calls", "0"]) == 0
    assert sent and _posts(sent) == []


# ---- mv handoff run から（アダプタの起動を、同じ main の呼び出しに替える）------------------------

HANDOFF = {"image_gemini.py": handoff_job, "video_gemini_omni.py": handoff_video}


def _handoff(root, script, sends, *extra):
    if script == "image_gemini.py":
        job = {"schema_version": "image-job/0.1", "kind": "generate", "prompt": "portrait"}
        argv = [*extra, "--request", "{request}", "--output", "{output}"]
    else:
        job = {"schema_version": "video-job/0.1", "prompt": "wind", "inputs": [], "settings": {"duration_s": 4}}
        argv = [*extra, "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"]
    (root / "job.json").write_text(json.dumps(job), encoding="utf-8")
    (root / "adapter.json").write_text(json.dumps({"tool": "gemini", "version": "1", "sends_data": sends,
                                                   "argv": [sys.executable, str(SCRIPTS / script), *argv]}), encoding="utf-8")
    return root / "job.json", root / "adapter.json"


@pytest.fixture
def launched(monkeypatch):
    seen = []

    def run(args, timeout, log, label):
        seen.append(args)
        return types.SimpleNamespace(returncode=_run(Path(args[1]).stem, args[2:]), stdout="", stderr="")

    monkeypatch.setattr(adapter_process, "run", run)
    return seen


@pytest.mark.parametrize("script", HANDOFF)
def test_handoff_run_asks_before_starting_a_sender(script, tmp_path, sent, launched):
    job, adapter = _handoff(tmp_path, script, True)
    with pytest.raises(PipelineError, match="--allow-send"):
        HANDOFF[script].run_job(job, adapter)
    for allow in (False, True):                       # 送らないと書いた設定で、同梱の送信プログラムを動かさない
        job, adapter = _handoff(tmp_path, script, False)
        with pytest.raises(PipelineError, match="sends_data"):
            HANDOFF[script].run_job(job, adapter, allow_send=allow)
    assert sent == [] and launched == []


@pytest.mark.parametrize("script", HANDOFF)
def test_handoff_run_passes_dry_run_and_limits_through(script, tmp_path, sent, launched):
    job, adapter = _handoff(tmp_path, script, True, "--dry-run")
    with pytest.raises(PipelineError, match="結果"):
        HANDOFF[script].run_job(job, adapter, allow_send=True)
    job, adapter = _handoff(tmp_path, script, True, "--max-calls", "0")
    result, _, _ = HANDOFF[script].run_job(job, adapter, allow_send=True)
    assert result["status"] == "failed" and "--max-calls" in result["reason"]
    assert len(launched) == 2 and sent == []


@pytest.mark.parametrize("written", [[], ["--allow-send"]])
@pytest.mark.parametrize("script", HANDOFF)
def test_handoff_run_passes_the_permission_once(script, written, tmp_path, sent, launched):
    """mv に付けた許可を渡す。設定に書いてあっても（以前の動画の設定の形）重ねない。"""
    job, adapter = _handoff(tmp_path, script, True, *written)
    HANDOFF[script].run_job(job, adapter, allow_send=True)
    assert launched[0].count("--allow-send") == 1 and _posts(sent)


def test_the_permission_reaches_only_bundled_senders(tmp_path, launched):
    """ほかのプログラムの引数は変えず、許可を確かめていない実行では、送信プログラムにも渡さない。"""
    def config(name, sends=True):
        path = tmp_path / "vlm.json"
        path.write_text(json.dumps({"tool": "t", "version": "1", "sends_data": sends, "argv": [sys.executable, str(SCRIPTS / name), "--help"]}), encoding="utf-8")
        return external.load(path)

    def run(adapter):
        launched.clear()
        external.run(adapter, {}, tmp_path, tmp_path / "log.txt")
        return "--allow-send" in launched[0]

    for name in VLM:
        adapter = config(f"{name}.py")
        assert not run(adapter)
        with pytest.raises(PipelineError, match="--allow-send"):
            external.require_send(adapter, False)
        external.require_send(adapter, True)
        assert run(adapter)
    for name, sends in (("vlm_standin.py", True), ("vlm_openai_compat.py", False)):
        adapter = config(name, sends)
        external.require_send(adapter, True)
        assert not run(adapter)


def test_every_guarded_adapter_is_told_about_the_permission(tmp_path):
    """--allow-send を自分で求めるアダプタを足したら、mv から渡す一覧にも足す。Batch は mv からは呼ばない。"""
    names = {shape(tmp_path / str(number))[0] for number, shape in enumerate(SHAPES) if not (tmp_path / str(number)).mkdir()}
    asking = {f"{name}.py" for name in names} - {"image_gemini_batch.py"}
    assert asking == set(adapter_process.ASKING)


def test_register_sends_nothing(tmp_path, sent, launched):
    job, adapter = _handoff(tmp_path, "image_gemini.py", True)
    _, packet, _ = handoff_job.run_job(job, adapter, allow_send=True)
    assert len(_posts(sent)) == 1
    sent.clear()
    assert cli.main(["handoff", "register", str(packet), "--assets-json", str(tmp_path / "assets.json"), "--id", "hero", "--dest", "hero.png"]) == 0
    assert (tmp_path / "hero.png").is_file() and sent == [] and len(launched) == 1


@pytest.mark.parametrize("extra", [["--force"], ["--regenerate-changed"], ["--adopt-existing"], ["--prompt", "x"], ["--manifest", "jobs.json"]])
def test_request_refuses_options_it_would_ignore(extra, tmp_path, sent, capsys):
    script, argv = _video_request(tmp_path)
    assert _run(script, [*argv, "--allow-send", *extra]) == 2 and extra[0] in capsys.readouterr().err and sent == []


def test_every_script_with_dry_run_is_in_the_table(tmp_path):
    """新しい送信プログラムを足したら、この表にも足す。"""
    covered = {shape(tmp_path / str(number))[0] for number, shape in enumerate(SHAPES) if not (tmp_path / str(number)).mkdir()}
    senders = {path.stem for path in SCRIPTS.glob("*.py")          # vlm_common は、vlm_* が共有する引数の置き場
               if any(mark in path.read_text(encoding="utf-8") for mark in ('"--dry-run"', "import vlm_common"))} - {"vlm_common"}
    assert covered == senders
