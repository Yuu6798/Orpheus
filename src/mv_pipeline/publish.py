"""Replace a group of local outputs, publishing the record last.

Single writer. Each replace is atomic, the group is not crash-atomic.
"""
import os
import shutil
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from .io import PipelineError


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
    tmp = Path(tempfile.mkdtemp(dir=parent, prefix=prefix))
    keep_backup = False
    try:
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

        published: list[Path] = []
        try:
            for target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(new / names[target], target)
                published.append(target)
        except BaseException as error:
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
        if not keep_backup:
            shutil.rmtree(tmp, ignore_errors=True)
