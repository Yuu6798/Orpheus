"""The creation kit stays separate from the browser-only trial and the developer checkout."""

import io
from pathlib import Path
from zipfile import ZipFile

import pytest

from mv_pipeline.io import PipelineError


@pytest.fixture()
def kit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.preview import windows

    return windows


def test_only_the_runtime_and_editable_inputs_are_added(kit):
    assert kit.ALLOWED - kit.browser.ALLOWED == {
        "Start-Orpheus.cmd",
        "Start-Orpheus.sh",
        "Start-Orpheus.command",
        "prepare.py",
        "Windows-Help.html",
        "uv.toml",
        "requirements.txt",
        kit.WHEEL,
        "sample/motion/face.png",
        "sample/motion/timing.json",
    }
    original = (kit.samples.HERE / "start.html").read_bytes()
    page = kit._home(original).decode()
    for item in (
        "Windows-Help.html",
        "Start-Orpheus.cmd",
        "Smart App Control",
        "cues.edited.json",
        "動画にする",
        "face.png",
        "audio.wav",
        "幅 70",
        "60 コマ",
    ):
        assert item in page
    for item in ("ORP-01", "ORP-02", "ORP-03", "Smart App Control", "ORPHEUS_PYTHON", "pip"):
        assert item in kit._help().decode()
    assert "uv.lock" not in kit._help().decode()
    assert "Start-Orpheus.cmd" not in original.decode()
    launchers = kit._launchers()
    assert b"\n" not in launchers["Start-Orpheus.cmd"].replace(b"\r\n", b"")
    assert all(b"\r" not in launchers[name] and launchers[name].startswith(b"#!/bin/sh\n") for name in kit.LAUNCHERS[1:])


def fake_wheel(kit, *more, omit=None):
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for name in (
            *kit.PAGES,
            "mv_pipeline/start.py",
            "mv_pipeline/start_ui.py",
            kit.DIST + "licenses/LICENSE",
            kit.DIST + "METADATA",
            kit.DIST + "RECORD",
            *more,
        ):
            if name != omit:
                z.writestr(name, b"bytes")
    return data.getvalue()


def test_every_page_in_the_package_is_allowed_in_the_windows_wheel(kit):
    """画面のファイルを足して体験版の一覧に足し忘れると、CI で体験版を作る所まで気付けない。"""
    source = kit.samples.REPO / "src"
    found = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file() and p.suffix in {".html", ".mjs", ".js", ".css", ".svg"}}
    assert found == kit.PAGES


@pytest.mark.parametrize("page", ["review", "kanji"])
def test_story_viewer_is_required_in_the_windows_wheel(kit, page):
    with pytest.raises(PipelineError, match="必要なファイルが足りません"):
        kit.inspect_wheel(fake_wheel(kit, omit=f"mv_pipeline/story/{page}.html"))


@pytest.mark.parametrize(
    "name",
    [
        "../secret.key",
        "tests/test_private.py",
        "mv_pipeline/a.wav",
        "mv_pipeline/story/other.html",
        "mv_pipeline/../private.py",
        "mv_pipeline/START.PY",
        "orpheus_catalog/_resources/.claude/note.md",
        "orpheus_catalog/_resources/docs/secret.env",
        "mv_pipeline/a.log",
        "orpheus_catalog/.env",
        "projects/meta.json",
    ],
)
def test_disallow_non_package_files_even_inside_the_wheel(kit, name):
    with pytest.raises(PipelineError):
        kit.inspect_wheel(fake_wheel(kit, name))


def test_backslash_does_not_become_a_valid_path_on_windows(kit):
    data = fake_wheel(kit, "mv_pipeline/a.py")
    with pytest.raises(PipelineError):
        kit.inspect_wheel(data.replace(b"mv_pipeline/a.py", b"mv_pipeline\\a.py"))


def test_pin_the_local_wheel_and_every_dependency(kit):
    wheel = fake_wheel(kit, "orpheus_catalog/_resources/docs/start.md")
    kit.inspect_wheel(wheel)
    locked = kit._requirements(b"demo==1.0 \\\r\n   --hash=sha256:" + b"0" * 64 + b"\r\n", wheel)
    assert b"\r" not in locked and kit.archive.digest(wheel).encode() in locked
    files = {"requirements.txt": locked, kit.WHEEL: wheel}
    runtime = kit._script(files)
    assert kit.archive.digest(locked).encode() in runtime
    assert kit.archive.digest(wheel).encode() in runtime
    compile(runtime, "prepare.py", "exec")
    for deps in [
        b"",
        b"sample==1",
        b"sample>=1 --hash=sha256:" + b"0" * 64,
        b"-r more.txt",
        b"sample==1 --hash=sha256:b",
    ]:
        with pytest.raises(PipelineError):
            kit._requirements(deps, wheel)


def test_bundled_wheels_must_be_in_the_locked_list(kit, tmp_path):
    (tmp_path / "demo-1.0-py3-none-any.whl").write_bytes(b"demo")
    locked = f"demo==1.0 --hash=sha256:{kit.archive.digest(b'demo')}\n".encode()
    assert kit._wheels(None, locked) == {} and kit._wheels(tmp_path, locked) == {"wheels/demo-1.0-py3-none-any.whl": b"demo"}
    (tmp_path / "other-1.0-py3-none-any.whl").write_bytes(b"other")
    with pytest.raises(PipelineError, match="other"):
        kit._wheels(tmp_path, locked)
    (tmp_path / "empty").mkdir()
    with pytest.raises(PipelineError, match="whl"):
        kit._wheels(tmp_path / "empty", locked)


def test_an_unsigned_archive_is_called_unsigned(kit, tmp_path):
    path = tmp_path / "trial.zip"
    path.write_bytes(b"zip")
    report = kit.signature(path)
    assert report["signed"] is False and "署名はありません" in report["note"]
    (tmp_path / "trial.zip.asc").write_bytes(b"not a signature")
    report = kit.signature(path)
    assert report["signed"] is None and report["files"] == ["trial.zip.asc"] and "確かめていません" in report["note"]
