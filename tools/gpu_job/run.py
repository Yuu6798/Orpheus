"""Rehearse a GPU handoff locally. There is no remote runner, command field, or upload."""

import argparse
import hashlib
import json
import re
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

VERSION = "local-rehearsal/0.1"
LIMITS = {"max_bytes", "max_seconds", "valid_seconds", "units_per_minute", "units_per_mib", "max_units"}
CHUNK = 1024 * 1024


class JobError(Exception):
    pass


def require(ok, message):
    if not ok:
        raise JobError(message)


def local(path):
    """Never follow a path from a receipt or a payload link to discover inputs."""
    path = Path(path)
    require(not str(path).startswith(("//", "\\\\")), "ローカルのパスを指定してください")
    for parent in reversed((path, *path.parents)):
        try:
            fs = parent.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(fs.st_mode) or getattr(fs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise JobError("リンクを含まないローカルのパスを指定してください")
    return path


def document(path):
    def unique(pairs):
        require(len(pairs) == len(dict(pairs)), "設定に重複したキーがあります")
        return dict(pairs)

    def invalid_number(_):
        raise JobError("JSON に有限でない数があります")

    file = local(path)
    require(file.is_file() and file.stat().st_size <= CHUNK, "1 MiB 以下の JSON が必要です")
    data = json.loads(file.read_text(encoding="utf-8-sig"), object_pairs_hook=unique, parse_constant=invalid_number)
    require(isinstance(data, dict), "JSON はオブジェクトで指定してください")
    return data


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def fingerprint(data):
    return hashlib.sha256(encode(data)).hexdigest()


@contextmanager
def publish(dest):
    """Only nonempty job directories are ever committed. A terminal state wins once."""
    dest = local(dest)
    require(not dest.exists(), "出力先が既にあります")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".rehearse-") as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        yield stage
        require(not dest.exists(), "既に停止・終了したか、出力先が作られました")
        stage.rename(dest)


def clock_ms():
    return time.time_ns() // 1_000_000


def expiry_ms(plan):
    return plan["created_ms"] + 1000 * plan["settings"]["valid_seconds"]


def estimate(settings, size):
    require(isinstance(settings, dict) and set(settings) == LIMITS, "予算設定を例と照合してください")
    require(all(type(n) is int and n > 0 for n in settings.values()), "上限と単価は正の整数で指定してください")
    require(0 < size <= settings["max_bytes"], "入力の合計が 0 または容量上限を超えています")
    minutes = (settings["max_seconds"] + 59) // 60
    units = minutes * settings["units_per_minute"] + 2 * ((size + CHUNK - 1) // CHUNK) * settings["units_per_mib"]
    require(units <= settings["max_units"], f"予算超過（模擬単位 {units}）")
    return units


def transfer(source, target, size, check):
    """Copy at most the declared number of bytes. Check stop/time on every block."""
    require(local(source).is_file(), "入力ファイルがありません")
    digest = hashlib.sha256()
    count = 0
    with source.open("rb") as stream, target.open("xb") as out:
        while True:
            check()
            block = stream.read(min(CHUNK, size - count + 1))
            if not block:
                break
            count += len(block)
            require(count <= size, "入力が指定サイズを超えました")
            digest.update(block)
            out.write(block)
    require(count == size, "入力が短くなりました")
    return digest.hexdigest()


def receipt(path):
    try:
        from model3d import contracts
        from model3d.io import ToolError
    except ImportError as exc:
        raise JobError("--handoff には model3d の追加依存が必要です") from exc
    try:
        doc = contracts.validate("handoff", document(path))
    except ToolError as exc:
        raise JobError("model3d handoff の形式を確認してください") from exc
    require(doc["run_status"] == "succeeded", "成功した model3d handoff の控えを指定してください")
    return doc["artifact"]


def pack(out, settings, sources, receipts=()):
    require(1 <= len(sources) <= 64, "1〜64 ファイルを明示してください")
    files = [local(path) for path in sources]
    require(all(p.is_file() for p in files), "入力が不足しています")
    require(len({(s.st_dev, s.st_ino) for s in map(Path.stat, files)}) == len(files), "同じ入力が重複しています")
    sizes = [p.stat().st_size for p in files]
    require(all(sizes), "空のファイルは渡せません")
    units = estimate(settings, sum(sizes))
    refs = {}
    for path in receipts:
        info = receipt(path)
        # Compare strings only. The receipt cannot add a file to the job.
        name = Path(info["path"])
        require(name not in refs and any(p.resolve() == name for p in files), "控えに対応する明示入力がありません")
        refs[name] = info
    items = []
    with publish(out) as stage:
        payload = stage / "payload"
        payload.mkdir()
        for i, (path, size) in enumerate(zip(files, sizes, strict=True)):
            digest = transfer(path, payload / f"{i:03d}.bin", size, lambda: None)
            ref = refs.get(path.resolve())
            if ref is not None:
                require((size, digest) == (ref["bytes"], ref.get("sha256")), "成果物が控えと一致しません")
            items.append({"bytes": size, "sha256": digest, "handoff": ref is not None})
        plan = {"schema_version": VERSION, "id": uuid4().hex, "created_ms": clock_ms(),
                "settings": settings, "units": units, "files": items}
        (stage / "job.json").write_bytes(encode(plan))
    return status(out)


def load(job):
    plan = document(job / "job.json")
    require(set(plan) == {"schema_version", "id", "created_ms", "settings", "units", "files"}
            and plan["schema_version"] == VERSION and isinstance(plan["id"], str)
            and re.fullmatch("[0-9a-f]{32}", plan["id"]) and type(plan["created_ms"]) is int, "この版のジョブではありません")
    files = plan["files"]
    require(isinstance(files, list) and 1 <= len(files) <= 64, "入力一覧が不正です")
    for row in files:
        require(isinstance(row, dict) and set(row) == {"bytes", "sha256", "handoff"}
                and type(row["bytes"]) is int and row["bytes"] > 0 and type(row["handoff"]) is bool
                and isinstance(row["sha256"], str) and re.fullmatch("[0-9a-f]{64}", row["sha256"]), "入力の記録が不正です")
    units = estimate(plan["settings"], sum(item["bytes"] for item in files))
    require(type(plan["units"]) is int and units == plan["units"], "見積もりと上限の組が一致しません")
    return plan


def terminal(plan, state, data):
    (data / "state.json").write_bytes(encode({"state": state, "digest": fingerprint(plan)}))


def status(job):
    plan = load(job)
    digest = fingerprint(plan)
    expiry = expiry_ms(plan)
    now = clock_ms()
    claim = local(job / "claim" / "start.json")
    end = local(job / "final")
    state = "ready" if plan["created_ms"] <= now < expiry else "expired"
    if claim.parent.exists():
        start = document(claim)
        require(set(start) == {"digest", "started_ms"} and start.get("digest") == digest and type(start["started_ms"]) is int
                and plan["created_ms"] <= start["started_ms"] < expiry, "開始したジョブと一致しません")
        if state == "ready":
            state = "running" if now < start["started_ms"] + 1000 * plan["settings"]["max_seconds"] else "timed_out"
    if end.exists():
        last = document(end / "state.json")
        state = last.get("state")
        require(set(last) == {"digest", "state"} and last.get("digest") == digest
                and state in ("completed", "failed", "stopped", "timed_out", "expired"),
                "終了記録が不正です")
        require(state == "stopped" or claim.is_file(), "開始した記録がありません")
    return {"local_only": True, "state": state, "id": plan["id"], "digest": digest, "expires_ms": expiry,
            "bytes": sum(row["bytes"] for row in plan["files"]), "units": plan["units"],
            "settings": plan["settings"], "files": plan["files"]}


def stop(job):
    plan = load(job)
    if not local(job / "final").exists():
        with publish(job / "final") as data:
            terminal(plan, "stopped", data)
    return status(job)


def relay(source, output, files, check):
    require(local(source).is_dir(), "入力ディレクトリがありません")
    expected = {f"{i:03d}.bin" for i in range(len(files))}
    if source.name == "final":
        expected.add("state.json")
    require({p.name for p in source.iterdir()} == expected, "ファイルの一覧が記録と違います")
    for i, row in enumerate(files):
        check()
        name = f"{i:03d}.bin"
        digest = transfer(source / name, output / name, row["bytes"], check)
        require(digest == row["sha256"], f"{name} の内容が変わりました")


def simulate(job, confirm):
    plan = load(job)
    require(confirm == fingerprint(plan), "対象が変わったか、照合値が違います")
    summary = status(job)
    require(summary["digest"] == confirm and summary["state"] == "ready", "この模擬ジョブは実行できません。status を確認してください")
    started = time.monotonic()
    now = clock_ms()
    final = job / "final"
    failure = "failed"

    def check():
        nonlocal failure
        require(not final.exists(), "停止済みです")
        wall = clock_ms()
        if not plan["created_ms"] <= now <= wall < expiry_ms(plan):
            failure = "expired"
            raise JobError("有効期間外です")
        if time.monotonic() - started >= plan["settings"]["max_seconds"] or wall - now >= 1000 * plan["settings"]["max_seconds"]:
            failure = "timed_out"
            raise JobError("模擬実行の制限時間を超えました")

    with publish(job / "claim") as claim:
        check()
        (claim / "start.json").write_bytes(encode({"digest": confirm, "started_ms": now}))
    try:
        with publish(final) as data:
            relay(job / "payload", data, plan["files"], check)
            require(fingerprint(load(job)) == confirm, "実行中に設定が変わりました")
            terminal(plan, "completed", data)
            check()
    except (OSError, JobError, ValueError, KeyboardInterrupt):
        if not final.exists():
            with publish(final) as data:
                terminal(plan, failure, data)
        raise
    return status(job)


def collect(job, out):
    plan = load(job)
    summary = status(job)
    require(summary["state"] == "completed" and summary["digest"] == fingerprint(plan), "完了済みの結果が必要です")
    require(not local(out).resolve().is_relative_to(job.resolve()), "回収先をジョブの外に指定してください")
    with publish(out) as data:
        relay(job / "final", data, plan["files"], lambda: None)
        require(status(job) == summary, "回収中に記録が変わりました")
        (data / "receipt.json").write_bytes(encode(summary))
    return summary


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("pack", help="copy only explicitly listed files into a new local job")
    prepare.add_argument("--settings", type=Path, required=True)
    prepare.add_argument("--input", type=Path, action="append", required=True)
    prepare.add_argument("--handoff", type=Path, action="append", default=[])
    prepare.add_argument("--out", type=Path, required=True)
    for name in ("status", "simulate", "stop", "collect"):
        sub = commands.add_parser(name)
        sub.add_argument("job", type=Path)
        if name == "simulate":
            sub.add_argument("--confirm", required=True, help="digest of the reviewed local rehearsal")
        if name == "collect":
            sub.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args(args)
    try:
        if ns.command == "pack":
            result = pack(ns.out, document(ns.settings), ns.input, ns.handoff)
        elif ns.command == "simulate":
            result = simulate(ns.job, ns.confirm)
        elif ns.command == "collect":
            result = collect(ns.job, ns.out)
        else:
            result = stop(ns.job) if ns.command == "stop" else status(ns.job)
    except (OSError, ValueError, JobError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
