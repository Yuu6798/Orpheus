"""Replace a group of local outputs, publishing the record last.

Single writer. Each replace is atomic. Before the first replace a journal is written beside the backups, so a group left
half replaced by a killed process is put back by the next `stage_outputs` with the same folder and prefix. A group that was
replaced completely before the kill is kept. Until then a reader can see the mixed group. Data is not flushed for a power failure.
"""
import os
import shutil
import tempfile
import warnings
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from .io import PipelineError, atomic_json, read_json

JOURNAL = "journal.json"
LOCK = "lock"
UNDOING = "undoing"          # a live process has begun to put the group back


def _try_lock(stream) -> bool:
    """OS lock, released when the process dies."""
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _stamp(path: Path) -> list[int] | None:
    """Size and modification time. Both survive os.replace."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return [info.st_size, info.st_mtime_ns]


def _roll_back(tmp: Path, parent: Path) -> None:
    """Put back the group that a dead process left half replaced. A group whose files were all replaced is complete."""
    rows = read_json(tmp / JOURNAL)["files"]
    if not (tmp / UNDOING).exists() and not any(os.path.lexists(tmp / "new" / row["name"]) for row in rows):
        (tmp / JOURNAL).unlink()
        return
    moved = []
    for row in rows:
        old, target = tmp / "old" / row["name"], parent / row["name"]
        restored = not os.path.lexists(old if row["had_old"] else target)      # by a rollback that was itself interrupted
        if not os.path.lexists(tmp / "new" / row["name"]) and not restored:
            moved.append((row, old, target))
    if any(_stamp(target) != row["new"] for row, _, target in moved):
        # Somebody has already written these files again. Keep their work, and the backups.
        (tmp / JOURNAL).replace(tmp / "journal.skipped.json")
        warnings.warn(f"中断した書き出しの後に変更されたファイルがあるため、前の版へ戻しませんでした。前の版: {tmp / 'old'}", stacklevel=4)
        return
    for row, old, target in reversed(moved):
        if row["had_old"]:
            os.replace(old, target)
        else:
            target.unlink()
    (tmp / JOURNAL).unlink()


def recover(parent: Path, prefix: str) -> None:
    """Finish the rollback of interrupted groups. Folders that a live process holds are left alone."""
    for journal in sorted(parent.glob(f"{prefix}*/{JOURNAL}")) if parent.is_dir() else ():
        tmp = journal.parent
        if tmp.is_symlink() or not (tmp / LOCK).is_file():
            continue
        with (tmp / LOCK).open("r+b") as stream:
            if not _try_lock(stream) or not journal.is_file():
                continue
            _roll_back(tmp, parent)
            done = not (tmp / "journal.skipped.json").exists()
        if done:
            shutil.rmtree(tmp, ignore_errors=True)


def clear_interrupted(parent: Path, prefix: str) -> None:
    """For a folder that must hold nothing but the group: recover, then remove what dead processes left without a journal.

    A folder that a live process holds, or that keeps the previous files (`journal.skipped.json`), stops the caller instead.
    """
    recover(parent, prefix)
    for tmp in sorted(parent.glob(f"{prefix}*")) if parent.is_dir() else ():
        if tmp.is_symlink() or not tmp.is_dir():
            continue
        if (tmp / "journal.skipped.json").exists():
            raise PipelineError(f"中断した書き出しの、前の版が残っています。要るものを取り出してから、このフォルダーを消してください: {tmp}")
        free = (tmp / LOCK).is_file()
        if free:
            with (tmp / LOCK).open("r+b") as stream:
                free = _try_lock(stream) and not (tmp / JOURNAL).exists()
        elif not any(tmp.iterdir()):          # killed before it made its lock
            free = True
        if not free:
            raise PipelineError(f"別の処理が書き出し中です: {parent}")
        shutil.rmtree(tmp, ignore_errors=True)


@contextmanager
def stage_outputs(targets: Sequence[Path], *, prefix: str, root: Path | None = None) -> Generator[Path, None, None]:
    """Stage sibling files, or a tree of checked paths relative to an explicit root."""
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Expected distinct output files")
    parent = targets[0].parent if root is None else root
    names = {target: target.relative_to(parent) for target in targets}
    if any(not name.parts or ".." in name.parts or (root is None and len(name.parts) != 1)
           for name in names.values()):
        raise ValueError("Expected files under the output directory")
    parent.mkdir(parents=True, exist_ok=True)
    recover(parent, prefix)
    tmp = Path(tempfile.mkdtemp(dir=parent, prefix=prefix))
    keep_backup = False
    lock = (tmp / LOCK).open("w+b")
    try:
        lock.write(b"0")
        lock.flush()
        _try_lock(lock)
        new = tmp / "new"
        new.mkdir()
        yield new
        backups: dict[Path, Path] = {}
        (tmp / "old").mkdir()
        for target in targets:
            if not (new / names[target]).is_file():
                raise PipelineError(f"書き出すファイルが不足しています: {target.name}")
            if target.exists() or target.is_symlink():
                if not target.is_file():
                    raise PipelineError(f"出力先にファイル以外のものがあります: {target}")
                backup = tmp / "old" / names[target]
                backup.parent.mkdir(parents=True, exist_ok=True)
                # A short-lived link keeps the previous file available across replace,
                # including on a full disk. Fall back to a copy where links are unavailable.
                if target.is_symlink():
                    shutil.copy2(target, backup, follow_symlinks=False)
                else:
                    try:
                        os.link(target, backup)
                    except OSError:
                        shutil.copy2(target, backup)
                backups[target] = backup

        atomic_json(tmp / JOURNAL, {"files": [{"name": names[target].as_posix(), "had_old": target in backups,
                                               "new": _stamp(new / names[target])} for target in targets]})
        published: list[Path] = []
        try:
            for target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(new / names[target], target)
                published.append(target)
            (tmp / JOURNAL).unlink()       # The group is complete from here on.
        except BaseException as error:
            try:
                (tmp / UNDOING).touch()
            except OSError:
                pass
            for target in reversed(published):
                try:
                    if target in backups:
                        os.replace(backups[target], target)
                    else:
                        target.unlink(missing_ok=True)
                except OSError:
                    keep_backup = True
            if keep_backup:
                raise PipelineError(f"書き出し後に元の状態に戻せませんでした。退避先を確認してください: {tmp}") from error
            raise
    finally:
        lock.close()
        if not keep_backup:
            shutil.rmtree(tmp, ignore_errors=True)
