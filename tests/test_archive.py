"""Exercise a complete offline archive cycle and fail-closed release boundaries."""
import json
import os
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from mv_pipeline import archive, cli
from mv_pipeline import archive_drive as drive
from mv_pipeline import archive_paths as paths
from mv_pipeline.io import PipelineError, sha256


def put(path, content=b"clip"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def snapshot(folder, dst):
    owner = {"shared": False, "permissions": [{"type": "user", "role": "owner"}]}
    data = {"observed_at": int(time.time()),
            "folder": {**owner, "id": "folder", "mime_type": drive.FOLDER},
            "files": [{**owner, "id": str(i), "parent_ids": ["folder"], "title": p.name,
                       "size": str(p.stat().st_size), "sha256_checksum": sha256(p)}
                      for i, p in enumerate(sorted(folder.iterdir()))]}
    dst.write_bytes(paths.encode(data))
    return data


@pytest.fixture
def studio(tmp_path):
    base = tmp_path.resolve()
    root = base / "studio"
    put(root / "trial/a.wav", b"a" * 1024**2)
    put(root / "trial/再利用.wav", b"a" * 1024**2)
    put(root / "trial/pin/b.wav")
    put(root / "outputs/note.txt", b"notes")
    return root


@pytest.fixture
def staged(studio):
    base = studio.parent
    bundle, sync, proof = base / "bundle", base / "sync", base / "cloud.json"
    plan = base / "plan.json"
    paths.plan(studio, ["trial"], ["outputs"], ["trial/PIN"], 0, plan)
    info = archive.pack(studio, plan, bundle, 1)
    assert (info["files"], info["unique"], info["parts"], info["release_files"]) == (3, 2, 2, 2)
    sync.mkdir()
    drive.bind(sync)
    snapshot(sync, proof)
    auth = {"folder_id": "folder", "evidence": proof}
    for _ in range(2):
        assert drive.send(bundle, sync, **auth)["status"] == "awaiting_drive"
    with pytest.raises(PipelineError):
        drive.verify_drive(sync, **auth)
    snapshot(sync, proof)
    return dict(folder=sync, root=studio, confirm=info["index_sha256"],
                receipt=base / "record.jsonl", drop_parts=bundle, **auth)


def test_cycle(staged):
    sync, root = staged["folder"], staged["root"]
    assert drive.verify_drive(sync, folder_id="folder", evidence=staged["evidence"])["verified"]
    assert archive.select(sync, query="再利用")["files"] == 1
    assert archive.select(sync, path="trial")["files"] == 2
    assert drive.release(**staged)["released"] == 2
    assert not (root / "trial/a.wav").exists()
    assert not (root / "trial/再利用.wav").exists()
    assert (root / "trial/pin/b.wav").read_bytes() == b"clip"
    assert (root / "outputs/note.txt").read_bytes() == b"notes"
    assert not list(staged["drop_parts"].glob("*.zip"))
    assert (staged["drop_parts"] / "index.html").is_file()
    journal = [json.loads(line) for line in staged["receipt"].read_bytes().splitlines()]
    assert journal[0]["index_sha256"] == staged["confirm"]
    assert journal[-1]["released"] == 2
    out = root.parent / "recovered"
    assert archive.select(sync, out=out)["verified"]
    for row in archive.select(sync)["matches"]:
        assert sha256(out / row["path"]) == row["sha256"]
    with pytest.raises(PipelineError):
        archive.select(sync, out=out)


@pytest.mark.parametrize("issue", [
    "wrong_folder", "shared", "duplicate", "missing", "old", "size", "checksum", "owner",
    "parent", "trash", "marker", "confirm", "changed", "zip", "staging", "html", "managed",
])
def test_release_stops_before_first_removal(staged, issue):
    root, sync = staged["root"], staged["folder"]
    proof = staged["evidence"]
    data = json.loads(proof.read_bytes())
    item = data["files"][0]
    if issue == "wrong_folder":
        staged["folder_id"] = "different"
    elif issue == "shared":
        data["folder"]["shared"] = True
    elif issue == "duplicate":
        data["files"].append({**item, "id": "another"})
    elif issue == "missing":
        data["files"].pop()
    elif issue == "old":
        data["observed_at"] -= 601
    elif issue == "size":
        item["size"] = "1"
    elif issue == "checksum":
        item["sha256_checksum"] = "0" * 64
    elif issue == "owner":
        item["permissions"][0]["role"] = "reader"
    elif issue == "parent":
        item["parent_ids"] = ["wrong"]
    elif issue == "trash":
        item["trashed"] = True
    elif issue == "marker":
        (sync / drive.MARKER).write_bytes(b"0" * 64)
    elif issue == "confirm":
        staged["confirm"] = "0" * 64
    elif issue == "changed":
        path = root / "trial/再利用.wav"
        old = path.stat()
        path.write_bytes(b"x" * old.st_size)
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    elif issue == "zip":
        next(sync.glob("*.zip")).write_bytes(b"broken")
    elif issue == "staging":
        next(staged["drop_parts"].glob("*.zip")).write_bytes(b"broken")
    elif issue == "html":
        (sync / "index.html").write_bytes(b"broken")
    elif issue == "managed":
        (root / "trial/.git").mkdir()
    proof.write_bytes(paths.encode(data))
    with pytest.raises(PipelineError):
        drive.release(**staged)
    assert (root / "trial/a.wav").exists() and (root / "trial/再利用.wav").exists()
    assert not staged["receipt"].exists()
    assert len(list(staged["drop_parts"].glob("*.zip"))) == 2


def test_proof_cannot_come_from_archive(staged):
    proof = staged["folder"] / "receipt.json"
    proof.write_bytes(staged["evidence"].read_bytes())
    with pytest.raises(PipelineError):
        drive.verify_drive(staged["folder"], evidence=proof, folder_id="folder")


def test_partial_restore_needs_only_selected_zip(staged):
    folder = staged["folder"]
    selected = archive.select(folder, path="outputs")["parts"]
    assert len(selected) == 1
    other = next(p for p in folder.glob("*.zip") if p.name not in selected)
    other.write_bytes(b"broken")
    out = folder.parent / "partial"
    assert archive.select(folder, path="outputs", out=out)["files"] == 1
    assert (out / "outputs/note.txt").read_bytes() == b"notes"
    with pytest.raises(PipelineError):
        archive.select(folder, out=folder.parent / "full")
    assert not (folder.parent / "full").exists()


def test_changed_before_pack(studio):
    plan = studio.parent / "plan"
    paths.plan(studio, ["trial"], [], [], 0, plan)
    (studio / "trial/a.wav").write_bytes(b"edited")
    bundle = studio.parent / "bundle"
    with pytest.raises(PipelineError):
        archive.pack(studio, plan, bundle, 1)
    assert not bundle.exists()


def test_wrong_binding_blocks_upload(staged):
    folder = staged["folder"].parent / "different"
    folder.mkdir()
    drive.bind(folder)
    with pytest.raises(PipelineError):
        drive.send(staged["drop_parts"], folder, folder_id="folder", evidence=staged["evidence"])
    assert [p.name for p in folder.iterdir()] == [drive.MARKER]


def test_candidate_policy(studio):
    trial = studio / "trial"
    for name in ["assets/src.jpg", "final.mp4", ".cache/test.png", "ignored.exe", "env/pyvenv.cfg",
                 "env/a.png", "repo/.git/config", "repo/file.png", "credential.wav", "master.mov"]:
        put(trial / name)
    plan = studio.parent / "first"
    assert paths.plan(studio, ["trial"], [], [], 24, plan)["files"] == 0
    second = studio.parent / "second"
    paths.plan(studio, ["trial"], ["trial/a.wav"], ["TRIAL/PIN"], 0, second)
    rows = json.loads(second.read_bytes())["rows"]
    assert [(r["path"], r["keep"]) for r in rows] == [("trial/a.wav", True), ("trial/再利用.wav", False)]
    put(studio / "outputs/notes.md", b"password = sample")
    with pytest.raises(PipelineError):
        paths.plan(studio, [], ["outputs"], [], 0, studio.parent / "unsafe")
    with pytest.raises(PipelineError):
        paths.plan(studio, ["outputs"], [], [], 0, studio.parent / "unsafe")


def test_link_and_managed_sources(studio):
    outside = put(studio.parent / "outside.wav")
    alias = studio / "trial/alias.wav"
    os.link(outside, alias)
    with pytest.raises(PipelineError):
        paths.plain(alias)
    assert paths.plan(studio, ["trial"], [], [], 0, studio.parent / "plan")["skipped"]["special_or_shared"] == 1
    (studio / ".git").mkdir()
    with pytest.raises(PipelineError):
        paths.owner(studio)


def test_symlink_parent(studio):
    alias = studio.parent / "alias"
    try:
        alias.symlink_to(studio, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(PipelineError):
        paths.plain(alias / "trial/a.wav")
    with pytest.raises(PipelineError):
        paths.plain(alias / "new", new=True)


def test_streamed_files_are_read_only(studio, monkeypatch):
    path = studio / "trial/a.wav"
    original = Path.lstat

    def streamed(self):
        st = original(self)
        if self != path:
            return st
        return SimpleNamespace(st_mode=st.st_mode, st_nlink=0, st_file_attributes=0)

    monkeypatch.setattr(Path, "lstat", streamed)
    assert paths.plain(path) == path
    with pytest.raises(PipelineError):
        paths.plain(path, removing=True)


@pytest.mark.parametrize("bad", ["../escape", "/absolute", "C:/temp", "x/../y", "foo\\x", "a:stream",
                                 "x//y", "nul.wav", "Lpt1.txt", "x./y", "a/./b", "dir/ "])
def test_reject_invalid_paths(bad):
    with pytest.raises(PipelineError):
        paths.relative(bad)


def test_legacy(studio):
    bundle = studio.parent / "legacy"
    bundle.mkdir()
    src = studio / "trial/pin/b.wav"
    z = bundle / "old.zip"
    with zipfile.ZipFile(z, "w") as target:
        target.write(src, "entry")
    csv = studio.parent / "legacy.csv"
    contents = ("Driveのファイル,ZIPのSHA-256,元の相対パス,サイズ B,ZIP内の相対パス,元ファイルのSHA-256,保存状態\n"
                f"old.zip,{sha256(z)},a/b.wav,4,entry,{sha256(src)},手元にも保持\n")
    csv.write_text(contents, encoding="utf-8-sig")
    out = studio.parent / "restored"
    archive.select(bundle, legacy_csv=csv, path="a", out=out)
    assert (out / "a/b.wav").read_bytes() == b"clip"
    csv.write_text(contents.replace("a/b.wav", "../b.wav"), encoding="utf-8-sig")
    with pytest.raises(PipelineError):
        archive.select(bundle, legacy_csv=csv, out=studio.parent / "other")


def test_live_pagination(staged, monkeypatch):
    data = json.loads(staged["evidence"].read_bytes())
    for item in (data["folder"], *data["files"]):
        item.update(ownedByMe=True, trashed=False)
    calls = []

    def fake_get(resource, params):
        calls.append(resource)
        if resource == "/folder":
            return data["folder"]
        if "pageToken" not in params:
            return {"files": data["files"][:1], "nextPageToken": "next"}
        assert params["pageToken"] == "next"
        return {"files": data["files"][1:]}

    monkeypatch.setattr(drive, "_get", fake_get)
    assert drive.verify_drive(staged["folder"], folder_id="folder")["drive"]["source"] == "api"
    assert calls == ["/folder", "", ""]
    del data["folder"]["ownedByMe"]
    with pytest.raises(PipelineError):
        drive.verify_drive(staged["folder"], folder_id="folder")


def test_cli(studio, capsys):
    plan = studio.parent / "cli.json"
    assert cli.main(["--response-json", "archive", "plan", str(studio), "--scope", "trial",
                     "--hours", "0", "--out", str(plan)]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["release_files"] == 3
    assert cli.main(["--response-json", "archive", "bind", str(studio)]) == 2
    assert not (studio / drive.MARKER).exists()
