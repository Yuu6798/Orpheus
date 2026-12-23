"""Build and re-read a ZIP from a closed set of members. Never traverse the working copy."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from mv_pipeline.creation import _install_file
from mv_pipeline.io import PipelineError, sha256
from mv_pipeline.validate import require

INDEX = "SHA256SUMS.txt"
ROOT = "Orpheus/"
LIMIT = 256 * 1024**2


def digest(data):
    return hashlib.sha256(data).hexdigest()


def members(files, allowed):
    require(set(files) == set(allowed) and INDEX not in files, "配布対象のファイルが過不足なくそろっていません")
    require(
        len({name.casefold() for name in [*files, INDEX]}) == len(files) + 1, "配布するファイル名が重複しています"
    )
    lines = []
    for name, data in sorted(files.items()):
        require(
            not any(c in name for c in "\\:\0\r\n") and not set(name.split("/")) & {"", ".", ".."},
            "配布先のファイル名が不正です",
        )
        lines.append(f"{digest(data)}  {name}\n")
    return {**files, INDEX: "".join(lines).encode("utf-8")}


def verify(path, allowed, limit=LIMIT):
    expected = {ROOT + name for name in [*allowed, INDEX]}
    with ZipFile(path) as z:
        require(
            set(z.namelist()) == expected and len(z.infolist()) == len(expected),
            "配布 ZIP の内容が予定した一覧と一致しません",
        )
        require(sum(info.file_size for info in z.infolist()) <= limit, "配布 ZIP の内容が大きすぎます")
        lines = []
        for name in sorted(allowed):
            data = z.read(ROOT + name)
            lines.append(f"{digest(data)}  {name}\n")
        require("".join(lines).encode("utf-8") == z.read(ROOT + INDEX), "配布 ZIP の照合に失敗しました")
    return {"files": len(expected), "sha256": sha256(path), "bytes": path.stat().st_size}


def publish(out, files, allowed, limit=LIMIT):
    out = Path(out).absolute()
    if out.suffix.lower() != ".zip" or out.exists() or out.is_symlink():
        raise PipelineError("新しい ZIP ファイル名を指定してください")
    contents = members(files, allowed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        path = Path(work) / "preview.zip"
        with ZipFile(path, "x") as z:
            for name, data in sorted(contents.items()):
                info = ZipInfo(ROOT + name)
                info.create_system = 3
                # macOS と Linux の起動用だけ、展開したまま実行できるようにする
                info.external_attr = (0o100755 if name.endswith((".sh", ".command")) else 0o100644) << 16
                z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        report = verify(path, allowed, limit)
        _install_file(path, out)
    return {**report, "archive": str(out)}
