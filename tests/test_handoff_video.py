"""動画の依頼の束（video-job/0.1）を、代役のアダプタと偽の応答で通す。外部へは送らない。"""
import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fx_synth import run_cli
from PIL import Image, PngImagePlugin

from mv_pipeline import cli, handoff_video
from mv_pipeline.ffmpeg_runtime import resolve_ffmpeg
from mv_pipeline.io import PipelineError, sha256

REPO = Path(__file__).resolve().parents[1]


def _adapter(path, script, *extra, sends=False):
    argv = [sys.executable, str(REPO / "scripts" / script), *extra, "--request", "{request}", "--output", "{output}", "--outputs-dir",
            "{outputs_dir}"]
    path.write_text(json.dumps({"tool": path.stem, "version": "0.1", "sends_data": sends, "argv": argv}), encoding="utf-8")
    return path


def _job(tmp_path, **settings):
    meta = PngImagePlugin.PngInfo()
    meta.add_text("comment", "private-note")
    Image.new("RGB", (320, 180), (200, 40, 40)).save(tmp_path / "start.png", pnginfo=meta)
    Image.new("RGBA", (320, 180), (40, 40, 200, 128)).save(tmp_path / "end.png")
    job = tmp_path / "clip.json"
    job.write_text(json.dumps({
        "schema_version": "video-job/0.1", "prompt": "slow pan",
        "inputs": [{"role": "start_frame", "path": "start.png"}, {"role": "end_frame", "path": "end.png"}],
        "settings": {"duration_s": 1, "resolution": "360p", "aspect_ratio": "16:9", **settings}}), encoding="utf-8")
    return job


def test_request_strips_metadata_and_local_paths(tmp_path):
    path, request, digest = handoff_video.write_packet(_job(tmp_path))
    assert str(tmp_path) not in path.read_text(encoding="utf-8") and digest == sha256(path)
    assert [item["role"] for item in request["inputs"]] == ["start_frame", "end_frame"]
    assert [item["flattened_alpha"] for item in request["inputs"]] == [False, True]
    assert b"private-note" not in (path.parent / request["inputs"][0]["file"]).read_bytes()


def test_the_request_command_summarises_a_video_packet(tmp_path):
    code, shown, error = run_cli("handoff", "request", _job(tmp_path))
    assert code == 0, error
    packet = Path(shown["packet"])
    assert shown["schema_version"] == "video-job-request/0.1" and shown["request_sha256"] == sha256(packet / "request.json")
    assert [(i["role"], i["size"], i["flattened_alpha"]) for i in shown["inputs"]] == [
        ("start_frame", [320, 180], False), ("end_frame", [320, 180], True)]
    assert shown["settings"]["duration_s"] == 1 and str(tmp_path / "start.png") not in json.dumps(shown)


def test_standin_run_records_media_and_reuses_the_result(tmp_path, capsys):
    ffmpeg = resolve_ffmpeg()["path"]
    job = _job(tmp_path)
    adapter = _adapter(tmp_path / "standin.json", "video_standin.py", "--ffmpeg", ffmpeg)
    assert cli.main(["handoff", "run", str(job), "--adapter", str(adapter)]) == 0
    shown = capsys.readouterr().out
    result, packet, cached = handoff_video.run_job(job, adapter)
    assert cached and "frames" in shown
    media = result["outputs"][0]["media"]
    assert media["size"] == [640, 360] and media["fps"] == 24 and media["frames"] == 24 and media["audio"] is None
    assert handoff_video.result_summary(result, packet)["outputs"][0]["differences"] == []
    # 依頼を変えると、前の束と結果を残して作り直す
    changed, packet, cached = handoff_video.run_job(_job(tmp_path, duration_s=2), adapter)
    assert not cached and changed["outputs"][0]["media"]["frames"] == 48
    assert (packet / "history/request_001/request.json").is_file() and (packet / "history/run_001/outputs/out_00.mp4").is_file()


def test_differences_are_facts_only():
    media = {"size": [1280, 720], "fps": 24.0, "frames": 120, "duration_s": 5.0, "audio": None}
    assert handoff_video.differences({"duration_s": 5, "aspect_ratio": "16:9", "resolution": "720p"}, media) == []
    notes = handoff_video.differences({"duration_s": 8, "aspect_ratio": "9:16", "resolution": "1080p"}, media)
    assert [note.split(":")[0] for note in notes] == ["尺", "縦横比", "解像度"]
    assert handoff_video.differences({}, None) == ["動画の情報を読めませんでした"]


def test_take_keeps_an_unreadable_video(tmp_path):
    (tmp_path / "made.mp4").write_bytes(b"not a video")
    result, packet = handoff_video.take_result(_job(tmp_path), tmp_path / "made.mp4", tool_name="app")
    item = result["outputs"][0]
    assert item["media"] is None and item["x_media_error"] and (packet / item["file"]).read_bytes() == b"not a video"
    with pytest.raises(PipelineError, match="見つかりません"):
        handoff_video.take_result(_job(tmp_path), tmp_path / "start.png")


@pytest.mark.parametrize("change,message", [
    ({"prompt": " "}, "video-job/0.1"), ({"settings": {"resolution": "999p"}}, "video-job/0.1"),
    ({"inputs": [{"role": "start_frame", "path": "start.png"}] * 2}, "1 つまで"),
])
def test_invalid_jobs(tmp_path, change, message):
    job = _job(tmp_path)
    job.write_text(json.dumps({**json.loads(job.read_text(encoding="utf-8")), **change}), encoding="utf-8")
    with pytest.raises(PipelineError, match=message):
        handoff_video.write_packet(job)


def test_send_guard(tmp_path):
    adapter = _adapter(tmp_path / "omni.json", "video_gemini_omni.py", sends=True)
    with pytest.raises(PipelineError, match="--allow-send"):
        handoff_video.run_job(_job(tmp_path), adapter)


def test_whole_seconds_are_one_request_however_they_are_written(tmp_path):
    spec = importlib.util.spec_from_file_location("video_gemini_omni", REPO / "scripts" / "video_gemini_omni.py")
    assert spec and spec.loader
    omni = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(omni)
    path, _, digest = handoff_video.write_packet(_job(tmp_path, duration_s=5))
    before = path.read_bytes()
    path, request, again = handoff_video.write_packet(_job(tmp_path, duration_s=5.0))
    assert again == digest and path.read_bytes() == before and not (path.parent / "history").exists()     # 課金済みの結果を使い回せる
    dry = lambda: omni.run_packet(path, path.parent / "result.json", path.parent / "outputs", dry_run=True)  # noqa: E731
    first = dry()
    request["settings"]["duration_s"] = 5.0                       # 前の版が書いた束や、手で書いた束
    path.write_text(json.dumps(request), encoding="utf-8")
    assert '"duration_s": 5.0' in path.read_text(encoding="utf-8")
    assert dry()["request_sha256"] == first["request_sha256"] and dry()["response_format"]["duration"] == "5s"
    path, request, _ = handoff_video.write_packet(_job(tmp_path, duration_s=5.5))
    assert request["settings"]["duration_s"] == 5.5
    with pytest.raises(ValueError, match="5.5s"):
        dry()


@pytest.mark.parametrize("name", ["inputs/start_frame_00.png", "inputs/end_frame_01.png"])
def test_omni_adapter_refuses_inputs_that_differ_from_the_packet(tmp_path, name):
    spec = importlib.util.spec_from_file_location("video_gemini_omni", REPO / "scripts" / "video_gemini_omni.py")
    omni = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(omni)
    path, _, _ = handoff_video.write_packet(_job(tmp_path, duration_s=4))
    packet = path.parent
    Image.new("RGB", (64, 36), (1, 2, 3)).save(packet / name)            # 束を作った後で差し替わった
    args = (path, packet / "result.json", packet / "outputs")
    for options in ({"dry_run": True}, {"allow_send": True, "api_key": "TEST", "opener": lambda *_, **__: pytest.fail("送った")}):
        with pytest.raises(ValueError, match=f"sha256 が一致しません: {name}"):
            omni.run_packet(*args, **options)
    assert not (packet / "result.json").exists() and not (packet / "pending.json").exists()


def test_omni_adapter_reads_the_packet_and_resumes(tmp_path):
    spec = importlib.util.spec_from_file_location("video_gemini_omni", REPO / "scripts" / "video_gemini_omni.py")
    assert spec and spec.loader
    omni = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(omni)
    path, _, digest = handoff_video.write_packet(_job(tmp_path, duration_s=4))
    packet, sent = path.parent, []

    class Reply:
        def __init__(self, body):
            self.body, self.status = json.dumps(body).encode(), 200

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def opener(req, timeout):
        sent.append(req.get_method())
        if len(sent) == 1:
            payload = json.loads(req.data)
            assert [part["type"] for part in payload["input"]] == ["image", "image", "text"]
            assert payload["response_format"]["duration"] == "4s" and payload["response_format"]["resolution"] == "360p"
            return Reply({"id": "v1", "status": "in_progress"})
        return Reply({"id": "v1", "status": "completed", "output_video": {"data": base64.b64encode(b"movie").decode()}})

    options = dict(api_key="TEST", opener=opener, sleep_fn=lambda _: None, allow_send=True)
    args = (path, packet / "result.json", packet / "outputs")
    assert omni.run_packet(*args, wait=False, **options)["status"] == "submitted"
    assert handoff_video.read_result(packet / "result.json", digest, packet)["status"] == "failed"
    assert (packet / "pending.json").is_file()
    assert omni.run_packet(*args, **options)["status"] == "ok" and sent == ["POST", "GET"]
    result = handoff_video.read_result(packet / "result.json", digest, packet)
    assert (packet / result["outputs"][0]["file"]).read_bytes() == b"movie" and not (packet / "pending.json").exists()
