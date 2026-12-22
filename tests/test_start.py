"""The file picker and CLI share argument validation and the same rendering pipeline."""
import threading
from pathlib import Path

import pytest

from mv_pipeline import start
from mv_pipeline.cli_commands import song
from mv_pipeline.io import PipelineError


def test_demo_excludes_personal_inputs_and_confirmation(tmp_path):
    request = start.Request(tmp_path, "demo", audio="a.wav", lyrics="lyrics.json", images=("a.png",),
                            previous="revision", reviewed=True, bpm="120", size="640x360")
    assert request.arguments(tmp_path) == ["song", str(tmp_path), "--demo", "--size", "640x360"]


def test_new_song_keeps_paths_and_order_without_shell_interpolation(tmp_path, monkeypatch):
    request = start.Request(tmp_path, "new", audio="my & song.wav", lyrics="歌詞 1.lrc",
                            images=("カット2.png", "カット1.jpg"), font="local.ttf", anchor="lower",
                            motion="echo", size="720x1280", bpm="114.5")
    monkeypatch.setattr(song, "render_song", lambda args, progress: args)
    args = start.run(request, lambda message: None, threading.Event())
    assert args.project.parent == tmp_path and not args.project.exists()
    assert args.audio == Path(request.audio) and args.lyrics == Path(request.lyrics)
    assert args.image == list(map(Path, request.images)) and not args.reviewed
    assert args.font == Path("local.ttf") and (args.anchor, args.motion, args.bpm) == ("lower", "echo", 114.5)
    assert args.size == "720x1280"


def test_revision_inherits_only_when_fields_are_blank(tmp_path, monkeypatch):
    previous = tmp_path / "old"
    previous.mkdir()
    request = start.Request(tmp_path, "revise", previous=str(previous), audio="do not use.wav")
    monkeypatch.setattr(song, "render_song", lambda args, progress: args)
    def invoke():
        return start.run(request, lambda message: None, threading.Event())
    a, b = invoke(), invoke()
    assert a.project != previous and b.project != a.project
    assert a.from_project == previous and a.audio is a.lyrics is a.image is a.size is a.motion is a.bpm is None
    assert not a.reviewed
    request = start.Request(tmp_path, "revise", previous=str(previous), lyrics="edited.json", reviewed=True)
    assert invoke().reviewed


@pytest.mark.parametrize("settings", [
    {"mode": "new", "lyrics": "words.lrc", "audio": "song.wav"},
    {"mode": "revise"}, {"mode": "other"},
    {"mode": "revise", "previous": "old", "lyrics": "words.TXT", "reviewed": True},
    *({"mode": "revise", "previous": "old", "bpm": value} for value in ("0", "601", "数", "NaN", "inf")),
])
def test_incomplete_fields_fail_before_writing(settings, tmp_path):
    with pytest.raises(PipelineError):
        start.run(start.Request(tmp_path, **settings), lambda message: None, threading.Event())
    assert not list(tmp_path.iterdir())


def test_cancel_is_checked_during_progress(tmp_path, monkeypatch):
    stop = threading.Event()
    def render(args, progress):
        stop.set()
        progress("next frame")
        pytest.fail("continued rendering")
    monkeypatch.setattr(song, "render_song", render)
    with pytest.raises(start.Cancelled, match="中止"):
        start.run(start.Request(tmp_path), lambda message: None, stop)

@pytest.mark.parametrize(("message", "expected"), [
    ("1/5  確認", 0), ("[lyrics] 10/40 コマ", 1.125), ("[stills] 2/4 枚", .5),
    ("[lyrics check] 10/40 コマ", 1.625), ("[deliver] 1/4 元の映像を確認", 3.75),
    ("[fx timeline] 100/200 コマ 経過 3.0 秒", 2.5), ("[overlay] 40/40 コマ", 3.75),
    ("5/5  照合", 4), ("[overlay] 0/0 コマ", None), ("[fx] technical_pass=True", None),
])
def test_progress_only_uses_real_steps_and_frame_counts(message, expected):
    value, text = start.describe_progress(message)
    assert value == expected
    if expected is not None:
        assert "/5" in text


def test_stop_ends_a_running_program_and_reports_a_cancellation(tmp_path, monkeypatch):
    import sys
    import time

    from mv_pipeline import io, process
    stop, notes = threading.Event(), []

    def render(args, progress):
        progress("1/5  ")
        threading.Timer(.5, start.cancel, args=(stop,)).start()
        io.run([sys.executable, "-c", "import time; time.sleep(60)"])

    monkeypatch.setattr(song, "render_song", render)
    began = time.monotonic()
    with pytest.raises(start.Cancelled, match="中止"):
        start.run(start.Request(tmp_path), notes.append, stop)
    assert time.monotonic() - began < 15 and process._cancel is None
    with process.cancellable(stop), pytest.raises(PipelineError, match="中止"):
        io.run([sys.executable, "-c", "raise SystemExit('must not start')"])
    assert io.run([sys.executable, "-c", "print('ok')"]).strip() == "ok"


def test_failure_keeps_the_fix_the_next_step_and_the_log(tmp_path):
    from mv_pipeline.io import RecoveryError
    from mv_pipeline.recovery import action, requirement
    record = start.explain(RecoveryError("書き出せません。", code="PROCESS_FAILED", details={"log": "C:/x/render.log"},
                           inputs=[requirement("image", "file", "invalid", "画像を開けません", path=tmp_path / "a.png")],
                           actions=[action("retry", "manual", "画像を差し替えてください。")]))
    text = start.explanation(record)
    for part in ("書き出せません。", "直す所", "a.png", "次にすること", "画像を差し替えてください。", "C:/x/render.log", "PROCESS_FAILED"):
        assert part in text
    assert not record["unexpected"] and not record["cancelled"]
    try:
        None.missing            # プログラムの誤りは、報告に使える跡を残す
    except AttributeError as exc:
        record = start.explain(exc)
    assert record["unexpected"] and "Traceback" in start.explanation(record)
