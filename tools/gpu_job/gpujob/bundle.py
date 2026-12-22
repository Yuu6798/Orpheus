"""束: 入力を断片に切った複製と、その一覧。書き換えに気づけるよう、一覧に署名を付けられる。"""

import hmac
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from . import agent, contract
from .agent import JobError, digest_of, encode, require, safe_path, sign, unique_paths
from .common import MANIFEST_LIMIT, document, now_ms, parse, plain
from .guard import Guard

VERSION = "gpu-job-bundle/0.1"
PART_BYTES = 64 * 1024 * 1024
KEY_ENV = "GPU_JOB_HMAC_KEY"


def signing_key(needed=False):
    value = os.environ.get(KEY_ENV, "")
    require(value or not needed, f"署名を確かめる鍵がありません（環境変数 {KEY_ENV}）")
    require(not value or len(value) >= 32, f"{KEY_ENV} は 32 文字以上にしてください")
    return value.encode("utf-8") or None


@contextmanager
def new_folder(dest):
    """全部できてから名前を付ける。途中で失敗したものは残さない。"""
    dest = plain(dest)
    require(not dest.exists(), f"出力先が既にあります: {dest.name!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=".gpujob-", dir=dest.parent))
    try:
        inner = stage / "data"
        inner.mkdir()
        yield inner
        require(not dest.exists(), f"出力先が既にあります: {dest.name!r}")
        inner.rename(dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def gather(rows, base):
    """契約の inputs を、(渡す名前, 実ファイル) と空のフォルダーの一覧にする。"""
    files, empty = [], []
    for row in rows:
        source = plain(base / row["source"])
        require(source.exists(), f"入力がありません: {row['path']!r}")
        if source.is_dir():
            inside = [(f"{row['path']}/{name}", path, kind) for name, path, kind in agent.walk(source)]
            files += [(name, path) for name, path, kind in inside if kind == "file"]
            empty += [name for name, _, kind in inside if kind == "empty"] or ([] if inside else [row["path"]])
        else:
            require(source.is_file(), f"通常のファイルではありません: {row['path']!r}")
            files.append((row["path"], source))
    for name in (*[f for f, _ in files], *empty):
        safe_path(name)
    unique_paths([*[f for f, _ in files], *empty])
    require(files, "渡すファイルがありません")
    require(len(files) <= 500_000, "ファイルが多すぎます（500,000 個まで）")
    return sorted(files), sorted(empty)


def pack(contract_file, out, receipts=(), allowed=(), part_bytes=PART_BYTES):
    """契約に書いた入力だけを複製して束を作る。どこへも送らない。"""
    contract_file = plain(contract_file)
    spec = contract.check(document(contract_file))
    files, empty = gather(spec["inputs"], contract_file.parent)
    total = sum(path.stat().st_size for _, path in files)
    require(total <= spec["limits"]["max_input_bytes"],
            f"入力の合計 {total} バイトが上限 {spec['limits']['max_input_bytes']} を超えています")
    guard = Guard(spec["secret_env"])
    for name, _ in files:
        guard.path(name)
    remote = contract.for_remote(spec)
    guard.block("（契約）", 0, encode(remote))
    require(not guard.problems(allowed), "秘密の値らしいものがあります。" + " / ".join(guard.problems(allowed)[:20]))
    refs = {}
    for path in receipts:
        info = model3d_receipt(path)
        match = [name for name, file in files if file.resolve() == Path(info["path"])]
        require(len(match) == 1, "控えに対応する入力が契約にありません")
        refs[match[0]] = info["bytes"], info["sha256"]
    key = signing_key()
    with new_folder(out) as stage:
        (stage / "parts").mkdir()
        free = shutil.disk_usage(stage).free
        require(free > total, f"空き容量が足りません（{total} バイト必要、空き {free}）")
        rows, parts = agent.pack_blob(files, stage / "parts", part_bytes, guard.block)
        problems = guard.problems(allowed)
        require(not problems, "秘密の値らしいものがあります。" + " / ".join(problems[:20]))
        listed = {row["path"]: (row["bytes"], row["sha256"]) for row in rows}
        require(all(listed[name] == ref for name, ref in refs.items()), "入力が model3d の控えと一致しません")
        manifest = encode({"schema_version": VERSION, "id": uuid4().hex, "created_ms": now_ms(), "contract": remote,
                           "agent_sha256": digest_of(agent_bytes()), "bytes": total, "part_bytes": part_bytes,
                           "files": rows, "dirs": empty, "parts": parts, "handoff": sorted(refs),
                           "accepted_suspects": sorted(allowed), "signed": key is not None})
        (stage / "manifest.json").write_bytes(manifest)
        if key:
            (stage / "manifest.sig").write_text(sign(key, "bundle", manifest), encoding="ascii")
    return Bundle(out)


def model3d_receipt(path):
    """model3d handoff の控え。検査は予行の道具と同じものを使う（model3d の追加依存が要る）。"""
    import run
    try:
        return run.receipt(path)
    except run.JobError as exc:
        raise JobError(str(exc)) from exc


def agent_bytes():
    """実行先へ送る 1 ファイル。agent.py の processes の import を、その中身に置き換える。"""
    head, rest = Path(agent.__file__).read_text(encoding="utf-8").split("if __package__:\n", 1)
    tail = rest.split("    from processes import ", 1)[1].split("\n", 1)[1]
    return (head + Path(agent.__file__).with_name("processes.py").read_text(encoding="utf-8") + tail).encode()


class Bundle:
    """読むたびに形と署名を確かめた束。"""

    def __init__(self, folder):
        self.folder = plain(folder)
        self.parts = self.folder / "parts"
        file = plain(self.folder / "manifest.json")
        require(file.is_file() and file.stat().st_size <= MANIFEST_LIMIT, "束の一覧がありません")
        self.raw = file.read_bytes()
        self.digest = digest_of(self.raw)
        self.doc = doc = parse(self.raw, "束の一覧")
        names = {"schema_version", "id", "created_ms", "contract", "agent_sha256", "bytes", "part_bytes", "files", "dirs",
                 "parts", "handoff", "accepted_suspects", "signed"}
        require(set(doc) == names and doc["schema_version"] == VERSION and type(doc["signed"]) is bool, "この版の束ではありません")
        self.contract = contract.check_remote(doc["contract"])
        agent.check_parts(doc["parts"])
        unique_paths([*(safe_path(row["path"]) for row in doc["files"]), *(safe_path(d) for d in doc["dirs"])])
        require(sum(row["bytes"] for row in doc["files"]) == sum(p["bytes"] for p in doc["parts"]) == doc["bytes"]
                <= self.contract["limits"]["max_input_bytes"], "束の合計が合いません")
        self.signed = doc["signed"]
        signature = self.folder / "manifest.sig"
        require(self.signed == signature.is_file(), "署名の有無が一覧の記録と違います")
        if self.signed:
            self.key = signing_key(needed=True)
            good = hmac.compare_digest(signature.read_bytes(), sign(self.key, "bundle", self.raw).encode())
            require(good, "束の署名が合いません。書き換えられたか、鍵が違います")
        else:
            self.key = None

    @property
    def id(self):
        return self.doc["id"]

    def check_payload(self):
        """送る直前に、断片の中身まで照合する。"""
        require({p.name for p in self.parts.iterdir()} == {row["name"] for row in self.doc["parts"]}, "束の断片の一覧が違います")
        for row in self.doc["parts"]:
            path = plain(self.parts / row["name"])
            require(path.stat().st_size == row["bytes"] and agent.file_digest(path) == row["sha256"],
                    f"束の断片が書き換わっています: {row['name']}")
        require(digest_of(agent_bytes()) == self.doc["agent_sha256"], "束を作ったあとに道具が変わりました。pack からやり直してください")
