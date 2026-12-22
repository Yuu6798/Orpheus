"""Protect existing files while preparing a new project or demo."""
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import atomic_json, input_error


def occupied(path):
    return input_error(f"既存のファイルやフォルダーを保護しました。新しい出力先を指定してください（{path}）",
                       id="destination", kind="path", status="blocked", path=path,
                       code="FILE_EXISTS", allow_resume=False)


def demo_directory(directory, *, project=False):
    """A demo writes multiple predetermined names. Refuse a nonempty destination up front."""
    folder = Path(directory)
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise occupied(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if project and item.name == ".lock" and item.is_file() and not item.is_symlink():
            continue
        raise occupied(folder)
    return folder


def _install_file(source, target):
    # Publish without clobbering a file created since the preflight. A link is
    # cheap even for a large WAV. Some removable media do not support links.
    try:
        os.link(source, target)
    except FileExistsError:
        raise occupied(target) from None
    except OSError:
        try:
            dest = target.open("xb")
        except FileExistsError:
            raise occupied(target) from None
        try:
            with dest, source.open("rb") as original:
                shutil.copyfileobj(original, dest, length=1024 * 1024)
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def install_new_json(path, data):
    """Stage the whole document, then publish without replacing a concurrent edit."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".json-") as temp:
        source = Path(temp) / "data.json"
        atomic_json(source, data)
        _install_file(source, target)


def _identity(path, directory):
    info = path.lstat()
    return (info.st_dev, info.st_ino) if directory else (
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


@contextmanager
def project_build(root):
    """Stage under the project lock. Keep user-provided assets and unrelated files."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for path in ("project.json", "analysis.json", "job.json", "storyboard.json", "assets.json",
                 "work/analysis.raw.json", "work/audio/clip.wav", "edits/timings.json"):
        target = root / path
        if target.exists() or target.is_symlink():
            raise occupied(target)
    with TemporaryDirectory(dir=root, prefix=".init-") as temp:
        stage = Path(temp)
        yield stage
        # Validate every destination, including intermediate directories,
        # before committing anything. project.json is the last visible file.
        items = sorted(stage.rglob("*"), key=lambda p: (p == stage / "project.json", len(p.parts)))
        for source in items:
            target = root / source.relative_to(stage)
            if (target.is_symlink() or target.resolve() != target.absolute()
                    or (target.exists() and not (source.is_dir() and target.is_dir()))):
                raise occupied(target)
        created = []
        try:
            for source in items:
                target = root / source.relative_to(stage)
                directory = source.is_dir()
                if target.is_symlink() or target.resolve() != target.absolute():
                    raise occupied(target)
                if directory:
                    if target.exists():
                        if not target.is_dir():
                            raise occupied(target)
                        continue
                    target.mkdir()
                else:
                    _install_file(source, target)
                created.append((target, directory, _identity(target, directory)))
        except BaseException:
            for target, directory, installed in reversed(created):
                try:
                    if _identity(target, directory) != installed:
                        continue  # A different program has edited or replaced it.
                    if directory:
                        target.rmdir()
                    else:
                        target.unlink(missing_ok=True)
                except OSError:
                    # Keep a newly occupied directory; never recursively remove it.
                    pass
            raise
