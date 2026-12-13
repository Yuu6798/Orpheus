"""Exercise the capability lists locally. No executable or personal media required."""
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from mv_pipeline import encode, media, song_runtime
from mv_pipeline.io import PipelineError, RecoveryError
from orpheus_catalog import runtime

_TABLES = {
    "formats": """Formats:
 D. = Demuxing supported
 .E = Muxing supported
 D  concat             Virtual concatenation
 D  mov,mp4,m4a        QuickTime
 DE wav                Wave
 DE rawvideo           raw video
  E mp4                MP4
  E ipod               iPod
  E framecrc           framecrc
  E f32le              PCM
  E null               null
""",
    "filters": """Filters:
 ..   aresample         A->A  Resample
 T.   afade             A->A  Fade
 ...  format            V->V  Convert
 ..C  scale             V->V  Scale
 ..   setparams         V->V  Set
""",
    "encoders": """Encoders:
 V....D libx264          Encode
 V....D rawvideo         Uncompressed
 A....D aac              Audio
 A....D pcm_f32le        Float
 A....D pcm_s16le        PCM
""",
    "decoders": """Decoders:
 VFS..D h264             H.264
 V..... rawvideo         Raw
 A....D aac              AAC
 A....D pcm_s16le        PCM
""",
}


def _mock(monkeypatch, edit=None):
    calls = []

    def inspect(command, **options):
        assert command[:3] == ["chosen", "-hide_banner", "-nostdin"]
        assert options["stdin"] == subprocess.DEVNULL
        name = command[-1].removeprefix("-")
        calls.append((name, options["timeout"]))
        result = _TABLES[name]
        if edit:
            result = result.replace(*edit)
        return SimpleNamespace(returncode=0, stdout=result)

    monkeypatch.setattr(song_runtime.subprocess, "run", inspect)
    return calls


def test_feature_lists_are_read_from_the_selected_binary_and_bounded(monkeypatch):
    calls = _mock(monkeypatch)
    assert song_runtime.check_ffmpeg("chosen", timeout=1.5)[0] == "pass"
    assert sorted(calls) == sorted((name, 1.5) for name in _TABLES)


@pytest.mark.parametrize(("source", "changed", "missing"), [
    ("DE rawvideo", " E rawvideo", "rawvideo"),
    ("  E ipod", "  D ipod", "ipod"),
    ("  E framecrc", "  E uncodedframecrc", "framecrc"),
    ("..   aresample", "..   another", "aresample"),
    ("..   setparams", "..   other", "setparams"),
    ("libx264", "libx264rgb", "libx264"),
    ("A....D aac", "A....D another", "aac"),
    ("VFS..D h264", "VFS..D other", "h264"),
])
def test_requires_exact_capabilities_without_substring_matches(monkeypatch, source, changed, missing):
    _mock(monkeypatch, (source, changed))
    status, reason = song_runtime.check_ffmpeg("chosen")
    assert status == "fail" and missing in reason and "ORPHEUS_FFMPEG" in reason


def test_tail_format_only_required_for_demo_or_checked_export(monkeypatch):
    _mock(monkeypatch, (" E f32le", " D f32le"))
    assert song_runtime.check_ffmpeg("chosen", finishing=False)[0] == "pass"
    assert song_runtime.check_ffmpeg("chosen", finishing=True)[0] == "fail"


@pytest.mark.parametrize("failure", [OSError(), subprocess.TimeoutExpired("test", 1), None])
def test_unreadable_listing_is_distinct_from_known_missing_feature(monkeypatch, failure):
    def unavailable(*args, **kw):
        if failure:
            raise failure
        return SimpleNamespace(returncode=0, stdout="ffmpeg version unknown\n")

    monkeypatch.setattr(song_runtime.subprocess, "run", unavailable)
    monkeypatch.setattr(media, "ffmpeg", lambda: "chosen")
    assert song_runtime.check_ffmpeg("chosen")[0] == "unknown"
    with pytest.raises(RecoveryError):
        song_runtime.require_ffmpeg(finishing=True, strict=True)
    song_runtime.require_ffmpeg(finishing=False)


def test_bad_encoder_stops_before_creating_a_song_project(tmp_path, monkeypatch):
    from mv_pipeline import song
    _mock(monkeypatch, ("libx264", "no_h264"))
    monkeypatch.setattr(media, "ffmpeg", lambda: "chosen")
    dest = tmp_path / "revision"
    with pytest.raises(RecoveryError, match="libx264") as exc:
        song.run(SimpleNamespace(project=dest, reviewed=False, demo=True), lambda msg: None)
    assert exc.value.recovery_code == "DEPENDENCY_ERROR" and not dest.exists()


def test_song_doctor_keeps_other_ffmpeg_users_and_discovery_untouched(monkeypatch):
    calls = _mock(monkeypatch, ("DE rawvideo", " E rawvideo"))
    base = {"id": "ffmpeg", "path": "chosen", "status": "pass", "reason": "version"}
    probe = SimpleNamespace(active=False, timeout=4, tool=lambda req: base)
    info = {"id": "mv.song", "kind": "command", "availability": {"available": True},
            "requires": {"extras": [], "tool_requirements": [{"name": "ffmpeg"}],
                         "network": {"mode": "never"}, "external_process": {"mode": "always"}}}
    assert runtime.capability_checks(info, probe) == [base] and not calls
    probe.active = True
    assert runtime.capability_checks({**info, "id": "mv.deliver.join"}, probe) == [base] and not calls
    result, = runtime.capability_checks(info, probe)
    assert result["status"] == "fail" and "rawvideo" in result["reason"]
    assert base["status"] == "pass" and calls[0][-1] == 4


def test_writer_reports_encoder_output_on_windows_pipe_error_and_keeps_prior_video(tmp_path, monkeypatch):
    class Input:
        def write(self, data):
            raise OSError(22, "Invalid argument")

        def close(self):
            pass

    def stopped(cmd, **kw):
        kw["stderr"].write(b"Unknown input format: rawvideo\n")
        return SimpleNamespace(stdin=Input(), wait=lambda: 1), None

    target = tmp_path / "master.mp4"
    target.write_bytes(b"previous")
    monkeypatch.setattr(encode, "ffmpeg_command", lambda *a: ["chosen"])
    monkeypatch.setattr(encode.process, "_launch", stopped)
    with pytest.raises(PipelineError, match="Unknown input format"):
        encode.write_video(target, [np.zeros((16, 16, 3), dtype=np.uint8)], (16, 16), 24, 18, 1)
    assert target.read_bytes() == b"previous" and not encode.partial_path(target).exists()


def test_frame_source_error_is_not_relabelled_as_an_encoder_error(tmp_path, monkeypatch):
    class Proc:
        stdin = SimpleNamespace(close=lambda: None, write=lambda data: len(data))
        killed = False

        def kill(self):
            self.killed = True

        def wait(self):
            return 1

    def images():
        raise OSError(22, "source image")
        yield

    child = Proc()
    monkeypatch.setattr(encode, "ffmpeg_command", lambda *a: ["chosen"])
    monkeypatch.setattr(encode.process, "_launch", lambda *a, **kw: (child, None))
    monkeypatch.setattr(encode.process, "_stop", lambda proc, job: proc.kill())
    with pytest.raises(OSError, match="source image"):
        encode.write_video(tmp_path / "render.mp4", images(), (16, 16), 24, 18, 1)
    assert child.killed
