import json
import wave

import pytest

from mv_pipeline import cli, creation, pipeline
from mv_pipeline.io import PipelineError, read_json
from orpheus_catalog.schemas import validation_errors


def run(capsys, *args):
    code = cli.main(["--response-json", *map(str, args)])
    reply = json.loads(capsys.readouterr().out)
    assert not validation_errors("mv-response", reply)
    assert code == reply["exit_code"]
    return reply


def audio(tmp_path):
    path = tmp_path / "input.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(bytes(48000))
    return path


@pytest.mark.parametrize("command,edited", [
    ("demo", "work/fixture/lyrics.txt"), ("gate demo", "gate.json"),
    ("fx demo", "spec.json"), ("fx timeline demo", "shots/shot_b.json"),
    ("dance demo", "spec.json"), ("inspect demo", "inspect.json"),
])
def test_examples_never_overwrite_user_work(tmp_path, capsys, command, edited):
    dest = tmp_path / "編集済み demo"
    path = dest / edited
    path.parent.mkdir(parents=True)
    path.write_bytes(b"modified")
    before = set(dest.rglob("*"))
    result = run(capsys, *command.split(), dest)
    assert not result["ok"] and result["error"]["code"] == "FILE_EXISTS"
    assert set(dest.rglob("*")) == before
    assert path.read_bytes() == b"modified"


def test_bad_lyrics_do_not_strand_a_half_created_project(tmp_path, capsys):
    root = tmp_path / "project"
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_bytes(b"\xff\xfe")
    args = ("init", root, "--audio", audio(tmp_path), "--lyrics", lyrics)
    failed = run(capsys, *args)
    assert "UTF-8" in failed["error"]["message"]
    assert {p.name for p in root.iterdir()} == {".lock"}
    lyrics.write_text("雨が降る\n", encoding="utf-8-sig")
    assert run(capsys, *args)["ok"]
    assert read_json(root / "analysis.json")["lyrics"][0]["text"] == "雨が降る"
    assert not list(root.glob(".init-*"))
    original = (root / "project.json").read_bytes()
    assert run(capsys, *args)["error"]["code"] == "FILE_EXISTS"
    assert (root / "project.json").read_bytes() == original


@pytest.mark.parametrize("option", ["audio", "lyrics"])
@pytest.mark.parametrize("folder", [True, False])
def test_init_names_the_input_before_copying(tmp_path, capsys, option, folder):
    root = tmp_path / "project"
    paths = {"audio": audio(tmp_path), "lyrics": tmp_path / "歌詞.txt"}
    paths["lyrics"].write_text("line", encoding="utf-8")
    bad = paths[option]
    bad.unlink()
    if folder:
        bad.mkdir()
    reply = run(capsys, "init", root, "--audio", paths["audio"], "--lyrics", paths["lyrics"])
    error = reply["error"]
    assert error["code"] == ("INVALID_INPUT" if folder else "FILE_NOT_FOUND")
    item, = error["recovery"]["required_inputs"]
    assert item["path"] == str(bad) and item["id"] == option
    assert item["status"] == ("invalid" if folder else "missing")
    assert f"--{option}" in error["message"] and str(bad) in error["message"]
    assert {p.name for p in root.iterdir()} == {".lock"}


def test_bad_audio_preserves_original_and_allows_retry(tmp_path, capsys):
    root = tmp_path / "project"
    src = tmp_path / "input.wav"
    src.write_bytes(b"not audio")
    lines = tmp_path / "text.txt"
    lines.write_text("test", encoding="utf-8")
    args = ("init", root, "--audio", src, "--lyrics", lines, "--start", "0.1", "--duration", "0.5")
    error = run(capsys, *args)["error"]
    assert error["code"] == "PROCESS_FAILED"
    assert error["details"]["source_audio"] == str(src)
    assert "log" not in error["details"]
    first, diagnostic = error["message"].split("\n", 1)
    assert str(src) in first and "再生" in first and "空き" in first
    assert "--start" in first and "--duration" in first
    assert "exited " + str(error["details"]["returncode"]) in diagnostic
    action, = error["recovery"]["next_actions"]
    assert action["id"] == "inspect_process" and "終了コード" in action["description"]
    assert not action["automatic"] and error["recovery"]["resume"]["argv"] is None
    assert src.read_bytes() == b"not audio"
    assert {p.name for p in root.iterdir()} == {".lock"}
    audio(tmp_path)
    assert run(capsys, *args)["ok"]


@pytest.mark.parametrize("existing", ["inputs/lyrics.txt", "work/audio/clip.wav", "analysis.json",
                                      "edits/timings.json", "work/audio/normalize.log"])
def test_init_preserves_existing_destinations(tmp_path, existing):
    root = tmp_path / "project"
    path = root / existing
    path.parent.mkdir(parents=True)
    path.write_bytes(b"my original")
    text = tmp_path / "lines.txt"
    text.write_text("line", encoding="utf-8")
    before = set(root.rglob("*"))
    with pytest.raises(PipelineError):
        pipeline.initialize(root, audio(tmp_path), text)
    assert set(root.rglob("*")) == before and path.read_bytes() == b"my original"


def test_no_hard_links_and_preexisting_source_material(monkeypatch, tmp_path):
    def unavailable(src, dst):
        raise OSError("no hardlinks")

    root = tmp_path / "song"
    (root / "work/example").mkdir(parents=True)
    text = root / "work/example/lyrics.txt"
    text.write_text("my song", encoding="utf-8")
    with monkeypatch.context() as context:
        context.setattr(creation.os, "link", unavailable)
        assert pipeline.initialize(root, audio(tmp_path), text) == root
    assert text.read_text(encoding="utf-8") == "my song"
    assert (root / "job.json").is_file() and (root / "project.json").is_file()


def test_install_failure_rolls_back_only_new_outputs(monkeypatch, tmp_path):
    original = creation._install_file

    def interrupted(src, dst):
        if dst.name == "project.json":
            raise OSError("disk")
        original(src, dst)

    root = tmp_path / "project"
    (root / "work").mkdir(parents=True)
    text = root / "work/words.txt"
    text.write_bytes(b"lyrics")
    before = set(root.rglob("*"))
    monkeypatch.setattr(creation, "_install_file", interrupted)
    with pytest.raises(OSError, match="disk"):
        pipeline.initialize(root, audio(tmp_path), text)
    assert set(root.rglob("*")) == before
    assert text.read_bytes() == b"lyrics"


def test_rollback_keeps_changes_by_other_programs(monkeypatch, tmp_path):
    root = tmp_path / "project"
    original = creation._install_file
    copied = root / "inputs/lyrics.txt"

    def interrupted(src, dst):
        if dst.name == "project.json":
            copied.write_bytes(b"edited by another program")
            raise OSError("disk")
        original(src, dst)

    text = tmp_path / "words.txt"
    text.write_bytes(b"lyrics")
    monkeypatch.setattr(creation, "_install_file", interrupted)
    with pytest.raises(OSError, match="disk"):
        pipeline.initialize(root, audio(tmp_path), text)
    assert copied.read_bytes() == b"edited by another program"
    assert text.read_bytes() == b"lyrics"
    assert not (root / "project.json").exists()
