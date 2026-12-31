"""更新・工程・再開を本当に強制終了し、混ざった記録で成功と言わないこと、やり直せば終わることを確かめる。"""
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from mv_pipeline import cli, demo, lyric_changes, pipeline, validate
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256

# 書き込みを数え、stop 回目の手前で止まる。atomic_json は os.replace、ほかは copy2・write_text・unlink で書く
KILLED = """
import os, shutil, sys
from pathlib import Path
from mv_pipeline import cli
stop, count = int(sys.argv[1]), 0
def wrap(owner, name):
    original = getattr(owner, name)
    def step(*args, **options):
        global count
        if count == stop:
            os._exit(9)
        count += 1
        return original(*args, **options)
    setattr(owner, name, step)
wrap(os, "replace"), wrap(shutil, "copy2"), wrap(Path, "write_text"), wrap(Path, "unlink")
raise SystemExit(cli.main(sys.argv[2:]))
"""


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    return demo.create(tmp_path_factory.mktemp("killed") / "song", 320, 180)


def state(root):
    """結果を決める記録。退避の名前や時刻は含めない。"""
    files = ("inputs/lyrics.txt", "project.json", "edits/timings.json", "work/analysis.raw.json", "analysis.json", "storyboard.json")
    return {name: (root / name).read_bytes() for name in files}


def prepare(root, command):
    a = read_json(root / "analysis.json")
    first, last = a["lyrics"]
    source = root.parent / "input"
    if command == "update-lyrics":
        source.write_text(f"はじめの一行\n{first['text']}\n", encoding="utf-8")
    elif command == "apply-edits":
        edits = read_json(root / "edits/timings.json")
        edits["lyrics"][0]["start_s"] += .1
        atomic_json(source, edits)
    elif command == "import-alignment":
        # 手直しの無い行だけに、同期の時刻が表に出る
        edits = read_json(root / "edits/timings.json")
        atomic_json(root / "one.json", {**edits, "lyrics": edits["lyrics"][:1]})
        pipeline.import_edits(root, root / "one.json")
        lyric_changes.rebase_storyboard(root)
        rows = [{"id": row["id"], "text": row["text"], "start_s": 4.0 + i, "end_s": 4.5 + i} for i, row in enumerate(a["lyrics"])]
        atomic_json(source, {"audio_sha256": a["audio"]["sha256"], "offset_s": 0, "tool": {"name": "t", "version": "1"}, "lyrics": rows})
    return [command, str(root), str(source)]


@pytest.mark.parametrize("command", ["update-lyrics", "apply-edits", "import-alignment"])
def test_a_killed_update_is_never_used_as_finished_and_can_be_repeated(original, tmp_path, command):
    base = tmp_path / "base"
    shutil.copytree(original, base)
    argv = prepare(base, command)
    before = state(base)
    done = tmp_path / "done"
    shutil.copytree(base, done)
    assert cli.main([command, str(done), argv[2]]) == 0
    finished = state(done)
    assert finished["analysis.json"] != before["analysis.json"] and not (done / validate.UPDATING).exists()
    blocked = stop = 0
    while True:
        root = tmp_path / f"stop{stop}"
        shutil.copytree(base, root)
        code = subprocess.run([sys.executable, "-c", KILLED, str(stop), command, str(root), argv[2]], capture_output=True).returncode
        if code == 0:
            break
        assert code == 9
        try:
            validate.bundle(root, "preview")
        except PipelineError as error:
            blocked += "途中で止まって" in str(error)
        else:                                        # 使えるのは、まだ何も変えていないときだけ
            assert state(root) == before
        assert cli.main(["--lock-wait", "10", command, str(root), argv[2]]) == 0
        # 番号を記録した後に止まると、足した行の番号は 1 つ飛ぶ（使い回すより安全な側）
        assert {name: data.replace(b"lyric-004", b"lyric-003") for name, data in state(root).items()} == finished
        assert not (root / validate.UPDATING).exists()
        shutil.rmtree(root)
        stop += 1
    assert stop >= 6 and blocked


def test_a_killed_rebase_leaves_a_whole_storyboard(original, tmp_path):
    base = tmp_path / "base"
    shutil.copytree(original, base)
    argv = prepare(base, "apply-edits")
    assert cli.main(argv) == 0
    old = (base / "storyboard.json").read_bytes()
    stop = 0
    while True:
        root = tmp_path / f"stop{stop}"
        shutil.copytree(base, root)
        code = subprocess.run([sys.executable, "-c", KILLED, str(stop), "rebase-storyboard", str(root)], capture_output=True).returncode
        if code == 0:
            break
        if (root / "storyboard.json").read_bytes() == old:
            with pytest.raises(PipelineError, match="rebase-storyboard"):
                validate.bundle(root)
        else:
            validate.bundle(root)
        assert cli.main(["--lock-wait", "10", "rebase-storyboard", str(root)]) == 0
        validate.bundle(root)
        stop += 1
    assert stop >= 2


SLOW_ALIGNER = """import json, os, sys, time
from pathlib import Path
here = Path(__file__).parent
analysis = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
slow = not (here / 'started').exists()
(here / 'started').write_text('x')
if slow:
    end = time.monotonic() + 60
    while not (here / 'release').exists() and time.monotonic() < end:
        time.sleep(.02)
rows = [{'id': r['id'], 'text': r['text'], 'start_s': i + (.5 if slow else 0), 'end_s': i + .9} for i, r in enumerate(analysis['lyrics'])]
Path(sys.argv[2]).write_text(json.dumps({'audio_sha256': analysis['audio']['sha256'], 'offset_s': 0,
    'tool': {'name': 'fixture', 'version': '1'}, 'lyrics': rows}), encoding='utf-8')
(here / ('late' if slow else 'quick')).write_text('x')
if not slow:      # 新しい同期器が書き終えた直後に、残っていた古い同期器が書く
    (here / 'release').write_text('x')
    end = time.monotonic() + 20
    while not (here / 'late').exists() and time.monotonic() < end:
        time.sleep(.02)
"""


def wait_for(path):
    end = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < end, path
        time.sleep(.02)


def test_resume_after_a_killed_adapter_does_not_take_the_old_result(original, tmp_path, monkeypatch, capsys):
    root = tmp_path / "song"
    shutil.copytree(original, root)
    script = tmp_path / "aligner.py"
    script.write_text(SLOW_ALIGNER, encoding="utf-8")
    atomic_json(root / "aligner.json", {"tool": "fixture", "version": "1", "argv": ["{python}", str(script), "{analysis}", "{output}"]})
    code = """import os, sys
print(os.getpid(), flush=True)
from mv_pipeline import cli
if sys.platform == "win32":
    # Job の割り当てが拒否され、親の強制終了後も古い同期器が残る環境を再現する。
    from unittest.mock import patch
    from orpheus_catalog import _windows_job
    patch.object(_windows_job._kernel(), "AssignProcessToJobObject", return_value=False).start()
cli.main(sys.argv[1:])
"""
    child = subprocess.Popen([sys.executable, "-c", code, "run-adapter", str(root), str(root / "aligner.json"), "--kind", "alignment"],
                             stdout=subprocess.PIPE, text=True)
    pid = int(child.stdout.readline())               # Windows の venv では、起動した python.exe の子が本体
    try:
        wait_for(tmp_path / "started")
        assert read_json(root / "job.json")["stages"]["alignment"]["status"] == "running"
        os.kill(pid, 9)
        child.wait(20)
        capsys.readouterr()
        assert cli.main(["status", str(root)]) == 0
        assert "途中で止まって" in capsys.readouterr().err
        monkeypatch.setattr(pipeline, "render", lambda root, profile: "rendered")
        assert cli.main(["--lock-wait", "10", "resume", str(root), "--from", "alignment"]) == 0
        assert (tmp_path / "late").exists()          # 古い同期器も、実際に最後まで書いた
    finally:
        (tmp_path / "release").write_text("x")       # 残った同期器を終わらせる
        if child.poll() is None:
            child.kill()
    assert [row["start_s"] for row in read_json(root / "work/analysis.raw.json")["lyrics"]] == [0, 1]
    job = read_json(root / "job.json")["stages"]["alignment"]
    assert job["status"] == "succeeded" and all(sha256(root / path) == digest for path, digest in job["outputs"].items())


RENDER = """
import json, os, sys, time
from pathlib import Path
from mv_pipeline import cli, pipeline
def verify(video, audio, settings):
    return {"technical_pass": True}
def run(args, *extra, **options):
    if args[0] == "node":
        Path(args[-1]).write_bytes(b"video")
        if sys.argv[1] == "hang":
            print(os.getpid(), flush=True)
            time.sleep(60)
pipeline.run, pipeline.media.verify_video, pipeline.media.node = run, verify, lambda: "node"
pipeline.renderer_fingerprint = lambda: {"code": sys.argv[2]}
raise SystemExit(cli.main(sys.argv[3:]))
"""


def test_a_killed_render_keeps_the_last_good_video_and_resume_finishes(original, tmp_path):
    root = tmp_path / "song"
    shutil.copytree(original, root)

    def render(mode, code, *argv):
        # A pipe on Windows can otherwise encode the Japanese resume notice in the local code page.
        return subprocess.run(
            [sys.executable, "-X", "utf8", "-c", RENDER, mode, code, "--lock-wait", "10", *argv, str(root)],
            capture_output=True, text=True, encoding="utf-8",
        )

    assert render("finish", "1", "render").returncode == 0
    good = read_json(root / "job.json")["current_run_id"]
    child = subprocess.Popen([sys.executable, "-c", RENDER, "hang", "2", "render", str(root)], stdout=subprocess.PIPE, text=True)
    os.kill(int(child.stdout.readline()), 9)
    child.wait(20)
    job = read_json(root / "job.json")
    assert job["stages"]["render"]["status"] == "running" and job["current_run_id"] == good
    result = render("finish", "2", "resume")
    assert result.returncode == 0 and "途中で止まって" in result.stderr
    job = read_json(root / "job.json")
    assert job["stages"]["render"]["status"] == "succeeded" and job["current_run_id"] not in (good, None)
    assert json.loads((root / "runs" / job["current_run_id"] / "verification.json").read_text(encoding="utf-8"))["technical_pass"] is True
