"""examples/story の mondo_live・mondo_batch・mondo_worker・resume/align。Mondo の代わりに、同じ 1 行 1 JSON のやり取りをする子プロセスを使う。

本物の Mondo（別のリポジトリとモデルが要る）はここでは動かさない。確かめるのは、こちら側の起動・照合・終了と、版の違う Mondo を断ること。
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from test_story import detailed, ledger, preview_for_scene, reseal, unlocked  # noqa: F401  # ledger は fixture

from mv_pipeline.io import PipelineError, sha256

STORY = Path(__file__).resolve().parents[1] / "examples" / "story"
FAKE = '''
import json, os, sys
from pathlib import Path
from mv_pipeline.io import sha256
from mv_pipeline.story import timing
here = Path(__file__).parent
_, wav, _, _ = sys.argv[1:5]
state = json.loads((here / "state.json").read_text(encoding="utf-8"))
engine = {"version": "1.12.6", "commit": "c", "settings_sha256": state["settings"], "models_sha256": "b" * 64}
say = lambda row: print(json.dumps(row), flush=True)
with (here / "starts.txt").open("a", encoding="utf-8") as log:
    log.write(" ".join(sys.argv[5:] or ["serve"]) + " " + os.environ.get("GEMINI_API_KEY", "-") + "\\n")
if sys.argv[5:] == ["--identify"]:
    say({"status": "identified", "audio_sha256": sha256(wav), "engine": engine})
    raise SystemExit
if state.get("die"):
    raise SystemExit("could not start")
say({"status": "ready", "audio_sha256": state.get("audio") or sha256(wav), **engine})
quote = json.loads((here / "quote.json").read_text(encoding="utf-8"))
for count, line in enumerate(sys.stdin):
    body = json.loads(line)
    with (here / "requests.txt").open("a", encoding="utf-8") as log:
        log.write(line)
    say({"status": "quote", "method": "mcp", "cache_before": min(count, 1), "preview_times": [0.1], "mcp_seconds": 0.1,
         "runs": state.get("runs", 0), "quote": quote if body["mode"] == "full" else timing.compact(timing.source(quote, sha256(wav)))})
say({"status": "closed", "runs": 0})
'''


@pytest.fixture
def mondo(monkeypatch, tmp_path):
    """(読み込んだ mondo_live, 起動の引数, 代わりのプロセスの設定を書く関数, 記録を読む関数)。"""
    for name in ("mondo_live", "mondo_rebind", "mondo_batch"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(STORY))
    live = importlib.import_module("mondo_live")
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "worker.py").write_text(FAKE, encoding="utf-8")
    (fake / "quote.json").write_text(json.dumps(preview_for_scene()), encoding="utf-8")
    wav = tmp_path / "song.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", ""))
        out.writeframes(bytes(2 * 8000 * 8))
    monkeypatch.setattr(live, "_command", lambda interpreter, *paths: [str(interpreter), str(fake / "worker.py"), *map(str, paths)])
    monkeypatch.setenv("GEMINI_API_KEY", "must-not-leak")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(STORY.parents[1] / "src"), os.environ.get("PYTHONPATH", "")]))

    def configure(**state):
        (fake / "state.json").write_text(json.dumps({"settings": "d" * 64, **state}), encoding="utf-8")

    def lines(name):
        path = fake / name
        return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []

    configure()
    yield live, (Path(sys.executable), tmp_path / "repo", wav, tmp_path / "laya", tmp_path / "writer"), configure, lines
    for name in ("mondo_live", "mondo_rebind", "mondo_batch"):
        sys.modules.pop(name, None)


def _request(*directions):
    return {"kind": "video", "title": "t", "song": "song.wav", "direction": "", "seed": 0, "render_seed": 0, "backend": "local_h3",
            "aspect": "16:9", "beats_per_bar": 4, "bars_per_phrase": 8, "analysis_driver": "mix", "vocab_selection": "legacy",
            "style_id": "daylight", "storyboard": {"enabled": True, "mode": "narrative", "panels": [{"direction": d} for d in directions]}}


def test_the_client_talks_to_one_worker_and_hides_api_keys(mondo, tmp_path):
    live, args, _, lines = mondo
    long = ["一枚目。" * 60, "二枚目。" * 60]
    with live.Mondo(*args, tmp_path, "log", experimental=True) as client:
        assert client.engine["experimental_reassign"] is True
        first = client.preview(_request(*long), 0)
        second = client.preview(_request(long[0], "別の二枚目"), 1)
    assert client.info["exit"] == {"status": "closed", "runs": 0} and client.calls == 2 and client.proc.poll() == 0
    assert (first["request_delta"], second["request_delta"]) == (False, True) and second["sent_bytes"] < first["sent_bytes"]
    sent = [json.loads(line) for line in lines("requests.txt")]
    rebind = importlib.import_module("mondo_rebind")
    assert rebind.apply_delta(sent[0]["request"], sent[1]["patch"]) == _request(long[0], "別の二枚目")
    assert lines("starts.txt") == ["serve -"]


def test_bad_requests_and_untrusted_workers_are_refused(mondo, tmp_path):
    live, args, configure, lines = mondo
    with live.Mondo(*args, tmp_path, "log") as client:
        for request, options in [({}, {}), (_request(), {}), (_request(*["x"] * 25), {}), (_request("x"), {"beats": True, "compact": False}),
                                 (_request("x"), {"repair_clock": True, "compact": False})]:
            with pytest.raises(PipelineError):
                client.preview(request, **options)
    assert lines("requests.txt") == []
    configure(runs=1)                                   # 生成を始めた応答は受け取らない
    with pytest.raises(PipelineError, match="プレビュー照合"), live.Mondo(*args, tmp_path, "log") as client:
        client.preview(_request("x"))
    configure(audio="0" * 64)
    with pytest.raises(PipelineError, match="音源の照合"):
        live.Mondo(*args, tmp_path, "log").close()
    configure(die=True)
    with pytest.raises(RuntimeError, match=r"inspect log\.log"):
        live.Mondo(*args, tmp_path, "log")
    assert "could not start" in (tmp_path / "log.log").read_text(encoding="utf-8")


def _job_files(tmp_path, wav):
    brief = unlocked()
    song = reseal(detailed(), audio_sha256=sha256(wav))
    request = _request(*(panel["intent"] for panel in brief["panels"]))
    jobs = {"jobs": [{"id": "a", "brief": "brief.json", "request": "request.json"},
                     {"id": "b", "brief": "brief.json", "request": "request.json", "gain": 0.46, "profile": "linger"},
                     {"id": "off", "brief": "brief.json", "request": "request.json", "gain": 0}]}
    for name, value in (("brief", brief), ("song", song), ("request", request), ("jobs", jobs)):
        (tmp_path / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return [str(tmp_path / f"{name}.json") for name in ("jobs", "song", "brief", "request")]


def _options(args, cache):
    return ["--python", str(args[0]), "--mondo", str(args[1]), "--laya", str(args[3]), "--writer", str(args[4]), "--cache", str(cache)]


def test_a_batch_asks_once_for_the_same_timing_and_reuses_it_next_time(mondo, ledger, tmp_path, capsys):  # noqa: F811
    _, args, configure, lines = mondo
    batch = importlib.import_module("mondo_batch")
    tasks, song, _, _ = _job_files(tmp_path, args[2])
    cache = tmp_path / "cache"
    cache.mkdir()

    def run(name):
        code = batch.main([str(ledger.root), str(args[2]), tasks, str(tmp_path / name), "--analysis", song, *_options(args, cache)])
        return code, json.loads(capsys.readouterr().out)

    code, first = run("one")
    assert code == 0 and first == json.loads((tmp_path / "one" / "batch.json").read_text(encoding="utf-8"))
    assert first["studio_started"] and first["mcp_previews"] == 1 and len(lines("requests.txt")) == 1
    assert [row["connection"]["mcp_calls"] for row in first["jobs"]] == [1, 0, 0]
    assert [row["connection"]["status"] for row in first["jobs"]][1:] == ["memory", "disabled"]
    code, second = run("two")
    assert code == 0 and not second["studio_started"] and second["mcp_previews"] == 0
    assert lines("starts.txt") == ["serve -", "--identify -"]            # 2 回目は版の照合だけで、スタジオは起動しない
    for job in "a", "b", "off":
        boards = [json.loads((tmp_path / name / job / "board.json").read_text(encoding="utf-8")) for name in ("one", "two")]
        assert boards[0] == boards[1]
    configure(settings="e" * 64)                                        # 条件が変われば、保存した時刻は使わない
    code, third = run("three")
    assert code == 0 and third["mcp_previews"] == 1


def test_a_live_plan_is_written_and_a_mismatched_order_is_refused(mondo, ledger, tmp_path, capsys):  # noqa: F811
    live, args, _, lines = mondo
    _, song, brief, request = _job_files(tmp_path, args[2])
    common = [str(ledger.root), brief, str(args[2]), request]
    assert live.main([*common, str(tmp_path / "out"), "--analysis", song, *_options(args, tmp_path / "cache")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["connection"]["studio_started"] and result["connection"]["requests"][0]["method"] == "mcp"
    assert (tmp_path / "out" / "board.json").is_file()
    Path(request).write_text(json.dumps(_request("順番", "違い")), encoding="utf-8")
    before = lines("starts.txt")
    assert live.main([*common, str(tmp_path / "bad"), "--analysis", song, *_options(args, tmp_path / "cache")]) == 1
    assert "場面順" in capsys.readouterr().err and not (tmp_path / "bad").exists() and lines("starts.txt") == before


@pytest.mark.skipif(shutil.which("git") is None, reason="git が無い")
def test_the_worker_and_the_aligner_refuse_another_version_before_importing_it(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mmv.py").write_text("raise SystemExit('imported')", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "x"]):
        subprocess.run([*git, *command], check=True)
    writer = tmp_path / "writer"
    writer.write_bytes(b"")
    for script, arguments, message in (("mondo_worker.py", [repo, tmp_path, tmp_path, writer], "unexpected commit"),
                                       ("resume/align.py", [repo], "Mondoの版が変更されています")):
        done = subprocess.run([sys.executable, str(STORY / script), *map(str, arguments)], input="{}", capture_output=True, text=True,
                              encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
        assert done.returncode == 1 and message in done.stderr and "imported" not in done.stderr and done.stdout == ""


def test_the_worker_and_the_aligner_pin_the_same_version(mondo):
    rebind = importlib.import_module("mondo_rebind")
    assert f'"{rebind.COMMIT}"' in (STORY / "mondo_worker.py").read_text(encoding="utf-8")
