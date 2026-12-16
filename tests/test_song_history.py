"""Use small generated files. Projects and restored revisions must be independent."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from mv_pipeline import cli
from mv_pipeline import song_history as history
from mv_pipeline.io import PipelineError, atomic_json, sha256


def make(root, text="first"):
    (root / "lyrics/edits").mkdir(parents=True)
    (root / "review.html").write_text(text, encoding="utf-8")
    (root / "preview.mp4").write_bytes(b"shared" * 1024)
    for name in ["timeline.json", "props.json", "timings.json", "lyrics/project.json", "lyrics/analysis.json"]:
        atomic_json(root / name, {})
    atomic_json(root / "result.json", {"technical_pass": True, "review": "unreviewed",
                                       "sha256": sha256(root / "preview.mp4"), "video": "not/an/input"})
    return root


def content(folder):
    return {p.relative_to(folder).as_posix(): sha256(p) if p.is_file() else None for p in folder.rglob("*")}


def run(capsys, *args):
    code = cli.main(["--response-json", "song-history", *map(str, args), "--quiet"])
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == code
    return result


def test_summary_counts_all_selected_files_before_packing(tmp_path):
    folder = make(tmp_path / "版")
    extra = folder / "個人メモ.txt"
    extra.write_text("private", encoding="utf-8")
    files = [p for p in folder.rglob("*") if p.is_file()]
    messages = []
    summary = history.source_summary(folder, messages.append)
    assert summary == {"project": str(folder.resolve()), "name": folder.name,
                       "files": len(files), "bytes": sum(p.stat().st_size for p in files)}
    assert messages and set(tmp_path.iterdir()) == {folder}
    (folder / "preview.mp4").unlink()
    with pytest.raises(PipelineError):
        history.source_summary(folder)


def test_pack_list_verify_restore_and_edit(tmp_path, capsys):
    a = make(tmp_path / "前の版")
    b = make(tmp_path / "修正 1", "second")
    lib = tmp_path / "work.orpheus"
    packed = run(capsys, "pack", lib, a, b)["result"]
    assert packed["verified"] and packed["objects"] == 5
    assert packed["total_bytes"] > packed["archive_bytes"] == lib.stat().st_size
    assert [row["revision"] for row in packed["revisions"]] == [1, 2]
    assert not run(capsys, "list", lib)["result"]["verified"]
    assert run(capsys, "verify", lib)["result"] == packed
    copy = tmp_path / "independent"
    result = run(capsys, "restore", lib, "--revision", 2, "--out", copy)["result"]
    assert content(copy) == content(b)
    assert Path(result["video"]).parent == copy
    assert not Path(result["video"]).samefile(b / "preview.mp4")
    Path(result["video"]).write_bytes(b"edit")
    history.restore(lib, 1, tmp_path / "a")
    assert content(tmp_path / "a") == content(a)
    assert history.inspect(lib, verify=True)["verified"]
    assert sha256(a / "preview.mp4") == sha256(b / "preview.mp4")


def test_cannot_replace_or_merge_with_other_files(tmp_path, capsys):
    first = make(tmp_path / "first")
    before = content(first)
    lib = tmp_path / "work.zip"
    assert not run(capsys, "pack", first / "nested/sub/file", first)["ok"]
    assert not run(capsys, "pack", lib, first, first)["ok"]
    assert not run(capsys, "pack", lib)["ok"]
    assert not run(capsys, "restore", lib, "--out", first)["ok"]
    assert not run(capsys, "list", lib, first)["ok"]
    assert not run(capsys, "verify", lib, "--revision", 1)["ok"]
    assert not lib.exists()
    history.pack(lib, [first])
    saved = sha256(lib)
    with pytest.raises(PipelineError):
        history.pack(lib, [first])
    with pytest.raises(PipelineError):
        history.restore(lib, 1, first)
    with pytest.raises(PipelineError):
        history.restore(lib, 0, tmp_path / "invalid")
    assert sha256(lib) == saved and content(first) == before
    assert not (tmp_path / "invalid").exists()


def rewrite(lib, dest, change):
    with ZipFile(lib) as z:
        files = {k: z.read(k) for k in z.namelist()}
    doc = json.loads(files["history.json"])
    change(doc["revisions"][0], files)
    files["history.json"] = json.dumps(doc).encode()
    with ZipFile(dest, "x") as z:
        for name, data in files.items():
            z.writestr(name, data)


@pytest.mark.parametrize("name", ["../other", "/other", "D:/other", "lyrics/../../other", "none/file",
                                 r"lyrics\bad", "NUL.txt", "x:alternate", "lyrics/", ".", "PREVIEW.MP4"])
def test_invalid_paths_rejected_before_writing(tmp_path, name):
    src = make(tmp_path / "source")
    lib = tmp_path / "ok.zip"
    bad = tmp_path / "bad.zip"
    history.pack(lib, [src])
    rewrite(lib, bad, lambda row, _: row["files"].append([name, row["files"][0][1]]))
    with pytest.raises(PipelineError):
        history.restore(bad, 1, tmp_path / "target")
    assert not (tmp_path / "target").exists() and not (tmp_path / "other").exists()


def test_corruption_and_cancellation_publish_nothing(tmp_path):
    src = make(tmp_path / "source")
    lib = tmp_path / "ok.zip"
    bad = tmp_path / "bad.zip"
    history.pack(lib, [src])

    def corrupt(row, payload):
        payload["objects/" + dict(row["files"])["preview.mp4"]] = b"bad"

    rewrite(lib, bad, corrupt)
    with pytest.raises(PipelineError):
        history.inspect(bad, verify=True)
    with pytest.raises(PipelineError):
        history.restore(bad, 1, tmp_path / "broken")

    def stop(message):
        raise PipelineError("cancelled")

    with pytest.raises(PipelineError, match="cancelled"):
        history.restore(lib, 1, tmp_path / "cancelled", stop)
    with pytest.raises(PipelineError, match="cancelled"):
        history.pack(tmp_path / "aborted.zip", [src], stop)
    assert set(tmp_path.iterdir()) == {src, lib, bad}


def test_changed_project_does_not_create_an_archive(tmp_path):
    src = make(tmp_path / "source")
    target = tmp_path / "x.orpheus"

    def edit(message):
        (src / "added").write_bytes(b"new data")

    with pytest.raises(PipelineError):
        history.pack(target, [src], edit)
    assert not target.exists()
    (src / "preview.mp4").write_bytes(b"new")
    with pytest.raises(PipelineError):
        history.pack(target, [src])
    assert not target.exists()


def test_output_created_during_processing_is_kept(tmp_path):
    src = make(tmp_path / "source")
    archive = tmp_path / "history"
    with pytest.raises(PipelineError):
        history.pack(archive, [src], lambda _: archive.write_text("keep"))
    assert archive.read_text() == "keep"


def test_insufficient_space_leaves_destination_unused(tmp_path, monkeypatch):
    from types import SimpleNamespace

    archive = tmp_path / "history"
    history.pack(archive, [make(tmp_path / "a")])
    monkeypatch.setattr(history.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(PipelineError, match="空き容量"):
        history.restore(archive, 1, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_invalid_index_and_unknown_compression(tmp_path):
    for n, value in enumerate((b"bad", b"[]", b"{}")):
        broken = tmp_path / f"test{n}.zip"
        with ZipFile(broken, "x") as z:
            z.writestr("history.json", value)
        with pytest.raises(PipelineError):
            history.inspect(broken, verify=True)
    from zipfile import ZIP_DEFLATED
    with ZipFile(tmp_path / "compressed.zip", "x", compression=ZIP_DEFLATED) as z:
        z.writestr("history.json", b"{}")
    with pytest.raises(PipelineError, match="格納方法"):
        history.inspect(tmp_path / "compressed.zip")


def test_restored_demo_is_revisable_in_another_location(tmp_path, capsys):
    pytest.importorskip("cv2")
    old, restored = tmp_path / "old", tmp_path / "restored"
    assert cli.main(["--response-json", "song", str(old), "--demo", "--fps", "6", "--size", "256x144", "--quiet"]) == 0
    original = json.loads(capsys.readouterr().out)["result"]
    history.pack(tmp_path / "demo.zip", [old])
    old.rename(tmp_path / "moved")
    history.restore(tmp_path / "demo.zip", 1, restored)
    assert cli.main(["--response-json", "song", str(tmp_path / "new"), "--from", str(restored), "--quiet"]) == 0
    revised = json.loads(capsys.readouterr().out)["result"]
    assert revised["review"] == "unreviewed" and revised["accepted"] is False
    assert original["sha256"] == revised["sha256"]
    assert revised["reuse"]["background"]
