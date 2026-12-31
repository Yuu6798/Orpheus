"""Portable, content-addressed snapshots of complete, local mv song projects."""
import hashlib
import json
import os
import re
import shutil
import stat
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, BadZipFile, LargeZipFile, ZipFile

from ..creation import _install_file, occupied
from ..io import PipelineError
from ..validate import require

_FORMAT = "orpheus-song-history/1"
_INDEX = "history.json"
_MAX_INDEX = 32 * 1024 * 1024
_MAX_ENTRIES = 200_000
_SHA = re.compile("[0-9a-f]{64}")
_DEVICE = re.compile(r"(?i)(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³])")
_REQUIRED = {"result.json", "timeline.json", "timings.json", "props.json", "review.html",
             "lyrics/project.json", "lyrics/analysis.json"}


def _component(name):
    require(isinstance(name, str) and name and name[-1] not in " ."
            and not re.search(r'[\x00-\x1f<>:"/\\|?*\ud800-\udfff]', name)
            and not _DEVICE.fullmatch(name.partition(".")[0].rstrip()),
            "履歴に使えない名前です。短く、他の端末でも使えるファイル名にしてください。")


def _paths(revision, objects):
    """Validate every path before writing any. Require literal, previously declared parents."""
    require(isinstance(revision, dict), "版の記録を確認できません")
    _component(revision.get("name"))
    dirs, files = revision.get("dirs"), revision.get("files")
    require(isinstance(dirs, list) and isinstance(files, list), "版の一覧がありません")
    parents, seen, mapping = {""}, set(), {}

    def take(path):
        require(isinstance(path, str) and not path.startswith("/") and path.count("/") < 100,
                "履歴の相対パスが不正です")
        parent, _, leaf = path.rpartition("/")
        _component(leaf)
        key = unicodedata.normalize("NFC", path).casefold()
        require(parent in parents and key not in seen, "履歴のファイル名が重複しているか、親フォルダーがありません")
        seen.add(key)

    for path in dirs:
        take(path)
        parents.add(path)
    for row in files:
        require(isinstance(row, list) and len(row) == 2, "ファイルの記録を確認できません")
        path, digest = row
        take(path)
        require(isinstance(digest, str) and digest in objects, "履歴のファイルが不足しています")
        mapping[path] = digest
    require(_REQUIRED <= mapping.keys() and revision.get("video") in ("preview.mp4", "master.mp4")
            and revision["video"] in mapping, "mv song の出力がそろっていません")
    return mapping


def _inventory(root, progress=None):
    # Do not follow links (including junctions) or silently skip unreadable directories.
    files, dirs = {}, []

    def visit(folder):
        for path in sorted(folder.iterdir()):
            if progress and (len(files) + len(dirs)) % 128 == 0:
                progress(f"[history] {len(files)} ファイルを確認")
            info = path.lstat()
            rel = path.relative_to(root).as_posix()
            _component(path.name)
            require(rel.count("/") < 100 and not (getattr(info, "st_file_attributes", 0)
                                                  & stat.FILE_ATTRIBUTE_REPARSE_POINT),
                    f"リンクまたは深すぎるフォルダーは保管できません: {rel}")
            if stat.S_ISDIR(info.st_mode):
                dirs.append(rel)
                visit(path)
            else:
                require(stat.S_ISREG(info.st_mode), f"通常のファイル以外は保管できません: {rel}")
                files[rel] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            require(len(files) + len(dirs) <= _MAX_ENTRIES, "履歴が大きすぎます。版を分けてください")

    visit(root)
    return dirs, files


def _video(data):
    require(isinstance(data, dict) and data.get("technical_pass") is True
            and isinstance(data.get("sha256"), str) and _SHA.fullmatch(data["sha256"]),
            "書き出しを完了した mv song のフォルダーを選んでください")
    return "preview.mp4" if data.get("review") == "unreviewed" else "master.mp4"


def _root(project):
    folder = Path(project)
    info = folder.lstat()
    require(stat.S_ISDIR(info.st_mode) and not (getattr(info, "st_file_attributes", 0)
                                               & stat.FILE_ATTRIBUTE_REPARSE_POINT),
            "リンク先ではなく試写フォルダーそのものを指定してください")
    return folder.resolve()


def source_summary(project, progress=lambda _: None):
    """Describe the selected folder. Only pack performs the full content check."""
    with _errors():
        root = _root(project)
        require((root / "result.json").is_file(), "mv song の出力フォルダーを選んでください")
        _, files = _inventory(root, progress)
        require(_REQUIRED <= files.keys() and files["result.json"][2] <= _MAX_INDEX, "試写の記録が不足しています")
        video = _video(json.loads((root / "result.json").read_bytes()))
        require(video in files, "試写動画が見つかりません")
        return {"project": str(root), "name": root.name, "files": len(files),
                "bytes": sum(stamp[2] for stamp in files.values())}


def _add(z, root, objects, progress):
    # The supplied directory is explicitly selected as a whole. Do not use absolute
    # paths kept by the old result to find any of the actual files.
    require(root.is_dir() and (root / "result.json").is_file(),
            f"mv song の出力フォルダーを選んでください: {root}")
    dirs, files = _inventory(root)
    require(_REQUIRED <= files.keys() and files["result.json"][2] <= _MAX_INDEX, "試写の記録が不足しています")
    result = json.loads((root / "result.json").read_bytes())
    video = _video(result)
    rows = []
    for i, (rel, stamp) in enumerate(files.items(), 1):
        if i == 1 or not i % 32 or i == len(files):
            progress(f"[history] {i}/{len(files)} 保管するファイルを照合")
        with (root / rel).open("rb") as stream:
            info = os.fstat(stream.fileno())
            require((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) == stamp,
                    "保管中に素材が変わりました。編集を終えてから再実行してください")
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest not in objects:
                stream.seek(0)
                with z.open("objects/" + digest, "w", force_zip64=info.st_size >= 2**31 - 1) as dest:
                    shutil.copyfileobj(stream, dest, length=1024 * 1024)
                objects[digest] = info.st_size
        rows.append([rel, digest])
    require(_inventory(root) == (dirs, files), "保管中にフォルダーが変わりました")
    entry = {"name": root.name, "video": video, "dirs": dirs, "files": rows}
    require(_paths(entry, objects)[video] == result["sha256"], "試写動画が書き出し時の記録と異なります")
    return entry


def _index(z):
    infos = z.infolist()
    names = set(z.namelist())
    require(len(infos) == len(names) <= _MAX_ENTRIES + 1 and _INDEX in names, "履歴の目録を確認できません")
    objects = {}
    for info in infos:
        key = info.filename
        require(key == info.orig_filename and info.compress_type == ZIP_STORED
                and info.compress_size == info.file_size and not info.flag_bits & 1,
                "履歴の格納方法に対応していません")
        if key == _INDEX:
            require(info.file_size <= _MAX_INDEX, "履歴の目録が大きすぎます")
        else:
            digest = key.removeprefix("objects/")
            require(key.startswith("objects/") and _SHA.fullmatch(digest), "履歴の格納名が不正です")
            objects[digest] = info.file_size
    doc = json.loads(z.read(_INDEX))
    require(isinstance(doc, dict) and doc.get("format") == _FORMAT and isinstance(doc.get("revisions"), list)
            and doc["revisions"], "対応する履歴形式ではありません")
    used, summaries = set(), []
    for index, entry in enumerate(doc["revisions"], 1):
        files = _paths(entry, objects)
        used.update(files.values())
        result = files["result.json"]
        require(objects[result] <= _MAX_INDEX, "試写の記録が大きすぎます")
        record = json.loads(z.read("objects/" + result))
        require(_video(record) == entry["video"] and record["sha256"] == files[entry["video"]],
                "試写の記録と動画が一致しません")
        summaries.append({"revision": index, "name": entry["name"], "files": len(files),
                          "bytes": sum(objects[h] for h in files.values()), "video": entry["video"]})
    require(used == set(objects), "参照されないファイルが履歴に混ざっています")
    return doc["revisions"], objects, summaries


@contextmanager
def _errors():
    try:
        yield
    except (OSError, BadZipFile, LargeZipFile, ValueError, EOFError, NotImplementedError, RecursionError) as exc:
        raise PipelineError(f"履歴を読み書きできません。ファイルと空き容量を確認してください（{exc}）") from exc


def _copy_checked(z, digest, dest=None):
    check = hashlib.sha256()
    with z.open("objects/" + digest) as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            check.update(chunk)
            if dest is not None:
                dest.write(chunk)
    require(check.hexdigest() == digest, "履歴の内容が検査値と一致しません")


def inspect(archive, *, verify=False, progress=lambda _: None):
    archive = Path(archive)
    with _errors(), ZipFile(archive) as z:
        _, objects, entries = _index(z)
        if verify:
            for i, digest in enumerate(objects, 1):
                if i == 1 or not i % 32 or i == len(objects):
                    progress(f"[history] {i}/{len(objects)} 保管内容を検査")
                _copy_checked(z, digest)
        return {"archive": str(archive), "revisions": entries, "verified": verify, "objects": len(objects),
                "total_bytes": sum(row["bytes"] for row in entries), "archive_bytes": archive.stat().st_size}


def _new(path):
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise occupied(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def pack(archive, projects, progress=lambda _: None):
    with _errors():
        roots = [_root(project) for project in projects]
        require(roots and len(roots) == len(set(roots)), "異なる試写フォルダーを指定してください")
        require(not any(Path(archive).resolve().is_relative_to(r) for r in roots),
                "試写フォルダーの外に履歴を保存してください")
        archive = _new(archive)
        with TemporaryDirectory(dir=archive.parent, prefix=".history-") as tmp:
            pending = Path(tmp) / "versions.zip"
            with ZipFile(pending, "x") as z:
                objects = {}
                entries = [_add(z, root, objects, progress) for root in roots]
                index = json.dumps({"format": _FORMAT, "revisions": entries}, ensure_ascii=False,
                                   separators=(",", ":")).encode()
                require(len(index) <= _MAX_INDEX, "目録が大きすぎます。版を分けてください")
                z.writestr(_INDEX, index)
            summary = inspect(pending, verify=True, progress=progress)
            _install_file(pending, archive)
        return {**summary, "archive": str(archive)}


def restore(archive, revision, out, progress=lambda _: None):
    with _errors(), ZipFile(archive) as z:
        entries, _, summaries = _index(z)
        require(type(revision) is int and 1 <= revision <= len(entries), "一覧にある版の番号を指定してください")
        entry = entries[revision - 1]
        dest = _new(out)
        required = summaries[revision - 1]["bytes"]
        require(shutil.disk_usage(dest.parent).free >= required, "復元先の空き容量が足りません")
        with TemporaryDirectory(dir=dest.parent, prefix=".restore-") as tmp:
            stage = Path(tmp) / "project"
            stage.mkdir()
            for rel in entry["dirs"]:
                (stage / rel).mkdir()
            total = len(entry["files"])
            for i, (rel, digest) in enumerate(entry["files"], 1):
                if i == 1 or not i % 32 or i == total:
                    progress(f"[history] {i}/{total} ファイルを復元")
                with (stage / rel).open("xb") as stream:
                    _copy_checked(z, digest, stream)
            if dest.exists() or dest.is_symlink():
                raise occupied(dest)
            stage.rename(dest)
        return {"project": str(dest), "revision": revision, "video": str(dest / entry["video"]),
                "review_page": str(dest / "review.html"), "verified": True, "bytes": required}
