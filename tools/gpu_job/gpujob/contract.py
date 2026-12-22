"""ジョブの契約 gpu-job/0.1。何を動かし、何を渡し、何が返り、どこで必ず止めるか。"""

import re
from typing import Any

from .agent import ROOM_ENV, JobError, require, safe_path, unique_paths
from .common import fields, money, text, whole

VERSION = "gpu-job/0.1"
DAY = 24 * 3600
TIB = 1024 ** 4
DIGEST_IMAGE = re.compile(r"[a-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}")
FORMATS = {"png", "jpeg", "webp", "gif", "mp4", "webm", "wav", "flac", "ogg", "json", "npy", "npz", "zip", "glb", "exr"}
RETRY_ON = {"start_failed", "lost", "transfer_failed", "failed", "timed_out", "stalled", "gpu_mismatch"}
# この版では、どの終わり方でも必ず止める。契約から外すことはできない。
STOP_WHEN = ["completed", "failed", "output_invalid", "output_limit", "timed_out", "stalled", "lease_expired", "gpu_mismatch",
             "start_failed", "transfer_failed", "lost", "cost_limit", "interrupted", "stopped"]
NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
OWN_ENV = {"JOB_INPUTS", "JOB_OUTPUTS", "JOB_PROGRESS", ROOM_ENV}


def strings(value, where, most, limit=4096):
    require(isinstance(value, list) and len(value) <= most, f"{where} は {most} 個までの配列です")
    return [text(v, f"{where}[{i}]", limit) for i, v in enumerate(value)]


def check_gpu(gpu):
    if gpu is None:
        return None
    fields(gpu, "gpu", ["types"], ["count", "min_vram_gb", "min_ram_gb", "min_vcpu", "min_cuda"])
    out = {"types": strings(gpu["types"], "gpu.types", 16, 128), "count": whole(gpu.get("count", 1), "gpu.count", 1, 64)}
    require(len(set(out["types"])) == len(out["types"]), "gpu.types に同じ名前があります")
    for name, high in (("min_vram_gb", 4096), ("min_ram_gb", 65536), ("min_vcpu", 4096)):
        out[name] = whole(gpu.get(name, 0), f"gpu.{name}", 0, high)
    out["min_cuda"] = gpu.get("min_cuda")
    require(out["min_cuda"] is None or re.fullmatch(r"\d+\.\d+", str(out["min_cuda"])), "gpu.min_cuda は \"12.4\" の形です")
    return out


def check_output(rule, i):
    where = f"outputs[{i}]"
    fields(rule, where, ["path", "type", "max_bytes"], ["required", "min_bytes", "min_files", "max_files", "suffixes", "format"])
    kind = rule["type"]
    require(kind in ("file", "dir"), f"{where}.type は file か dir です")
    require(kind == "dir" or not {"min_files", "max_files"} & set(rule), f"{where}: ファイル数は dir だけに指定できます")
    require(type(rule.get("required", True)) is bool, f"{where}.required は true か false です")
    suffixes = [s.lower() for s in strings(rule.get("suffixes", []), f"{where}.suffixes", 32, 16)]
    require(all(re.fullmatch(r"\.[a-z0-9.]+", s) for s in suffixes), f"{where}.suffixes は \".png\" の形です")
    require(rule.get("format") in (None, *FORMATS), f"{where}.format は {', '.join(sorted(FORMATS))} のどれかです")
    out = {"path": safe_path(rule["path"]), "type": kind, "required": rule.get("required", True),
           "max_bytes": whole(rule["max_bytes"], f"{where}.max_bytes", 1, 16 * TIB),
           "min_bytes": whole(rule.get("min_bytes", 1), f"{where}.min_bytes", 0, 16 * TIB),
           "suffixes": suffixes, "format": rule.get("format")}
    if kind == "dir":
        out["min_files"] = whole(rule.get("min_files", 1), f"{where}.min_files", 1, 1_000_000)
        out["max_files"] = whole(rule.get("max_files", 100_000), f"{where}.max_files", 1, 1_000_000)
        require(out["min_files"] <= out["max_files"], f"{where} のファイル数の上限と下限が逆です")
    require(out["min_bytes"] <= out["max_bytes"], f"{where} の大きさの上限と下限が逆です")
    return out


def check(doc):
    """書かれた契約を確かめ、省略を埋めた形で返す。知らない項目は黙って無視せず断る。"""
    require(isinstance(doc, dict) and doc.get("schema_version") == VERSION, f"schema_version は {VERSION!r} です")
    fields(doc, "契約", ["schema_version", "name", "command", "inputs", "outputs", "limits"],
           ["image", "env", "secret_env", "gpu", "disk_gb", "currency", "retry", "stop"])
    out: dict = {"schema_version": VERSION}
    require(isinstance(doc["name"], str) and NAME.fullmatch(doc["name"]), "name は英小文字・数字・- の 1〜40 文字です")
    out["name"] = doc["name"]
    out["command"] = strings(doc["command"], "command", 256)
    require(out["command"], "command が空です")
    image = doc.get("image")
    require(image is None or (isinstance(image, str) and len(image) <= 512 and DIGEST_IMAGE.fullmatch(image)),
            "image は名前@sha256:… のように digest で固定してください（タグだけは中身が変わります）")
    out["image"] = image

    env = doc.get("env", {})
    require(isinstance(env, dict) and len(env) <= 64, "env は 64 個までの組です")
    secret = strings(doc.get("secret_env", []), "secret_env", 32, 128)
    for name in (*env, *secret):
        require(ENV_NAME.fullmatch(name) and name not in OWN_ENV, f"環境変数の名前が不正です: {name!r}")
    require(all(isinstance(v, str) and len(v) <= 16384 and "\0" not in v for v in env.values()), "env の値は文字列です")
    require(len({*env, *secret}) == len(env) + len(secret), "env と secret_env の名前が重なります")
    out["env"], out["secret_env"] = dict(env), secret

    out["gpu"] = check_gpu(doc.get("gpu"))
    out["disk_gb"] = whole(doc.get("disk_gb", 20), "disk_gb", 1, 16384)

    require(isinstance(doc["inputs"], list) and 1 <= len(doc["inputs"]) <= 1000, "inputs は 1〜1000 個です")
    out["inputs"] = []
    for i, row in enumerate(doc["inputs"]):
        fields(row, f"inputs[{i}]", ["source", "path"])
        out["inputs"].append({"source": text(row["source"], f"inputs[{i}].source"), "path": safe_path(row["path"])})
    unique_paths([row["path"] for row in out["inputs"]])
    require(isinstance(doc["outputs"], list) and 1 <= len(doc["outputs"]) <= 1000, "outputs は 1〜1000 個です")
    out["outputs"] = [check_output(row, i) for i, row in enumerate(doc["outputs"])]
    unique_paths([row["path"] for row in out["outputs"]])

    limits = doc["limits"]
    fields(limits, "limits", ["max_input_bytes", "max_output_bytes", "run_seconds"],
           ["queue_seconds", "setup_seconds", "collect_seconds", "max_cost"])
    out["limits"] = {
        "max_input_bytes": whole(limits["max_input_bytes"], "limits.max_input_bytes", 1, 16 * TIB),
        "max_output_bytes": whole(limits["max_output_bytes"], "limits.max_output_bytes", 1, 16 * TIB),
        "queue_seconds": whole(limits.get("queue_seconds", 600), "limits.queue_seconds", 0, 7 * DAY),
        "setup_seconds": whole(limits.get("setup_seconds", 1200), "limits.setup_seconds", 1, DAY),
        "run_seconds": whole(limits["run_seconds"], "limits.run_seconds", 1, 7 * DAY),
        "collect_seconds": whole(limits.get("collect_seconds", 1200), "limits.collect_seconds", 1, DAY),
        "max_cost": None if limits.get("max_cost") is None else str(money(limits["max_cost"], "limits.max_cost"))}
    currency = doc.get("currency", "USD")
    require(isinstance(currency, str) and re.fullmatch("[A-Z]{3}", currency), "currency は USD のような 3 文字です")
    out["currency"] = currency

    retry = doc.get("retry", {})
    fields(retry, "retry", [], ["max_attempts", "on", "wait_seconds"])
    kinds = strings(retry.get("on", []), "retry.on", 16, 32)
    require(set(kinds) <= RETRY_ON, f"retry.on は {', '.join(sorted(RETRY_ON))} から選んでください")
    out["retry"] = {"max_attempts": whole(retry.get("max_attempts", 1), "retry.max_attempts", 1, 5), "on": sorted(set(kinds)),
                    "wait_seconds": whole(retry.get("wait_seconds", 30), "retry.wait_seconds", 0, 3600)}
    stop = doc.get("stop", {})
    fields(stop, "stop", [], ["lease_seconds", "verify_seconds", "stall_seconds"])
    out["stop"] = {"lease_seconds": whole(stop.get("lease_seconds", 900), "stop.lease_seconds", 1, DAY),
                   "verify_seconds": whole(stop.get("verify_seconds", 300), "stop.verify_seconds", 1, 3600),
                   "stall_seconds": whole(stop.get("stall_seconds", 0), "stop.stall_seconds", 0, DAY)}
    return out


def for_remote(contract):
    """実行先へ渡す形。手元のパス（source）を除く。"""
    return {**contract, "inputs": [row["path"] for row in contract["inputs"]]}


def check_remote(doc):
    """束の中の契約をもう一度確かめる。"""
    inputs: Any = doc.get("inputs") if isinstance(doc, dict) else None
    require(isinstance(inputs, list), "束の契約が不正です")
    try:
        full = check({**doc, "inputs": [{"source": "-", "path": p} for p in inputs]})
    except (TypeError, KeyError) as exc:
        raise JobError("束の契約が不正です") from exc
    require(for_remote(full) == doc, "束の契約が正規の形ではありません")
    return doc
