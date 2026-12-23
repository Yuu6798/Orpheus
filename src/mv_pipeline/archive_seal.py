"""退避した一式を、利用者が選んだ外部プログラムで暗号化・復号する（`mv archive seal` / `unseal`。実験的）。

暗号の処理と鍵の管理は外部プログラム（age・gpg など）の仕事で、ここでは持たない。設定の JSON（`orpheus-crypt/1`）:

    {"format": "orpheus-crypt/1", "suffix": ".age",
     "encrypt": ["/abs/age", "-R", "/abs/recipients.txt", "-o", "{output}", "{input}"],
     "decrypt": ["/abs/age", "-d", "-i", "/abs/key.txt", "-o", "{output}", "{input}"]}

元の名前は索引（`index.json`）の中だけにあり、索引も暗号化する。`sealed.json` に書くのは暗号化した後の名前・大きさ・SHA-256 だけ。
書き終える前に全部を復号し、元と同じに戻ることを確かめる。
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from . import adapter_process
from .archive import FINDER, INDEX, load, verify
from .archive_paths import encode, plain, separate
from .io import PipelineError, read_json, sha256
from .validate import require

SEALED = "sealed.json"
FORMAT, CONFIG = "orpheus-sealed/1", "orpheus-crypt/1"
_NAME = re.compile(r"(part-[0-9]{5,}\.zip|index\.json|index\.html)(\.[a-z0-9]{1,8})")


def known_name(name: str) -> bool:
    return name == SEALED or _NAME.fullmatch(name) is not None


def _config(path) -> dict:
    data = read_json(plain(path))
    ok = isinstance(data, dict) and data.get("format") == CONFIG and re.fullmatch(r"\.[a-z0-9]{1,8}", str(data.get("suffix")))
    for key in ("encrypt", "decrypt"):
        argv = data.get(key) if ok else None
        ok = (isinstance(argv, list) and argv and all(isinstance(part, str) and part for part in argv)
              and all(sum(part.count(slot) for part in argv) == 1 for slot in ("{input}", "{output}")))
    require(ok, f"暗号化の設定は {CONFIG} で、suffix と、{{input}}・{{output}} を 1 つずつ含む encrypt・decrypt が必要です")
    require(data["suffix"] not in (".zip", ".json", ".html", ".partial"), "suffix は .zip や .json 以外にしてください")
    return data


def _run(argv, source: Path, target: Path, timeout_s, log: Path):
    args = [part.replace("{input}", str(source)).replace("{output}", str(target)) for part in argv]
    done = adapter_process.run(args, timeout_s, log, "暗号化のプログラム")
    if done.returncode or not target.is_file():
        raise PipelineError(f"暗号化のプログラムが失敗しました（終了コード {done.returncode}）: {done.stderr[-400:]}")
    plain(target)


def _names(data) -> list[str]:
    return [*sorted(data["parts"]), FINDER, INDEX]


def seal(bundle, out, config, *, timeout_s=3600) -> dict:
    """bundle（`mv archive pack` の出力）を暗号化して、新しいフォルダ out に置く。bundle は変えない。"""
    bundle, out = plain(bundle, directory=True), plain(out, new=True)
    separate(bundle, out)
    crypt = _config(config)
    data = load(bundle)
    verify(bundle, data)
    files = {}
    # 途中のものは out の隣に置く。復号の確認で一時的に元の内容ができるので、同じディスクの利用者の場所を使い、終わったら消す
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".seal-") as work:
        made = Path(work) / "sealed"
        made.mkdir()
        for name in _names(data):
            target, back, log = made / (name + crypt["suffix"]), Path(work) / "back", Path(work) / "log.txt"
            before = sha256(plain(bundle / name))
            _run(crypt["encrypt"], bundle / name, target, timeout_s, log)
            require(sha256(target) != before, f"暗号化されていません {name}")
            _run(crypt["decrypt"], target, back, timeout_s, log)
            require(sha256(back) == before, f"復号した内容が元と違います {name}")
            back.unlink()
            files[target.name] = {"size": target.stat().st_size, "sha256": sha256(target)}
        (made / SEALED).write_bytes(encode({"format": FORMAT, "suffix": crypt["suffix"], "files": files}))
        made.rename(out)
    return {"sealed": str(out), "files": len(files), "bytes": sum(row["size"] for row in files.values()), "round_trip": True}


def inventory(folder) -> dict:
    """暗号化した一式を照合し、名前ごとの大きさと SHA-256 を返す（`sealed.json` を含む）。鍵は要らない。"""
    folder = plain(folder, directory=True)
    data = read_json(plain(folder / SEALED))
    require(isinstance(data, dict) and data.get("format") == FORMAT and isinstance(data.get("files"), dict) and data["files"],
            "未対応の暗号化した一式です")
    for name, row in data["files"].items():
        require(_NAME.fullmatch(name) and name.endswith(data["suffix"]), f"不正な名前です {name}")
        path = plain(folder / name)
        require(path.stat().st_size == row["size"] and sha256(path) == row["sha256"], f"暗号化したファイルの照合に失敗しました {name}")
    return {**data["files"], SEALED: {"size": (folder / SEALED).stat().st_size, "sha256": sha256(folder / SEALED)}}


def unseal(folder, out, config, *, timeout_s=3600) -> dict:
    """暗号化した一式を復号し、`list`・`restore`・`verify` がそのまま使える元の形へ戻す。"""
    folder, out = plain(folder, directory=True), plain(out, new=True)
    separate(folder, out)
    crypt = _config(config)
    files = inventory(folder)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".unseal-") as work:
        made = Path(work) / "bundle"
        made.mkdir()
        for name in files:
            if name != SEALED:
                found = _NAME.fullmatch(name)
                assert found is not None
                _run(crypt["decrypt"], folder / name, made / found[1], timeout_s, Path(work) / "log.txt")
        data = load(made)
        require({p.name for p in made.iterdir()} == set(_names(data)), "暗号化した一式にファイルの不足か余分があります")
        result = verify(made, data)
        made.rename(out)
    return {**result, "folder": str(out)}
