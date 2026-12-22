"""結果の照合と受け取り。どの提供元から戻ったものも、ここだけを通る。"""

import hmac
from pathlib import Path

from .agent import RESULT_VERSION, check_parts, encode, require, run_key, safe_path, sign, unpack_blob
from .bundle import new_folder
from .checks import check_outputs
from .common import MANIFEST_LIMIT, parse, plain

RECEIPT = "gpu-job-receipt/0.1"
STATES = {"completed", "failed", "output_invalid", "output_limit", "timed_out", "stalled", "lease_expired", "gpu_mismatch",
          "stopped"}


def read_result(bundle, folder, tag, accept_unsigned=False):
    """result.json がこの束・この起動のもので、署名が合うことを確かめる。"""
    file = plain(Path(folder) / "result.json")
    require(file.is_file() and file.stat().st_size <= MANIFEST_LIMIT, "result.json がありません")
    raw = file.read_bytes()
    doc = parse(raw, "結果")
    require(doc.get("schema_version") == RESULT_VERSION and doc.get("job_digest") == bundle.digest and doc.get("tag") == tag
            and doc.get("state") in STATES, "この束の、この起動の結果ではありません")
    check_parts(doc.get("parts"))
    rows = doc.get("files")
    require(isinstance(rows, list) and all(isinstance(r, dict) and type(r.get("bytes")) is int and r["bytes"] >= 0
                                           and isinstance(r.get("sha256"), str) for r in rows), "結果の一覧が不正です")
    for row in rows:
        safe_path(row.get("path"))
    require(sum(p["bytes"] for p in doc["parts"]) <= bundle.contract["limits"]["max_output_bytes"], "出力が上限を超えています")
    signature = plain(Path(folder) / "result.sig")
    signed = False
    if bundle.key and signature.is_file():
        want = sign(run_key(bundle.key, tag), "result", raw).encode()
        signed = hmac.compare_digest(signature.read_bytes().strip(), want)
        require(signed, "結果の署名が合いません。書き換えられたか、鍵が違います")
    require(signed or not bundle.key or accept_unsigned, "署名した束の結果に署名がありません（承知なら --accept-unsigned）")
    return doc, signed


def deliver(bundle, result, signed, parts, out, log, provider):
    """全部の照合が通ってから、出力先を一度に作る。"""
    require(result["state"] == "completed", f"完了していない結果は受け取れません（{result['state']}）")
    with new_folder(out) as stage:
        files = stage / "outputs"
        files.mkdir()
        unpack_blob(result["files"], result["parts"], parts, files)
        checked = check_outputs(bundle.contract, files, result["files"])
        receipt = {"schema_version": RECEIPT, "job_id": bundle.id, "job_digest": bundle.digest, "tag": result["tag"],
                   "name": bundle.contract["name"], "provider": provider, "image": bundle.contract["image"],
                   "image_used": bool(result.get("image_used")), "gpu_checked": bool(result.get("gpu_checked")),
                   "gpus": result.get("gpus"), "run_seconds": result.get("run_seconds"), "exit_code": result.get("exit_code"),
                   "signed": signed, "format_checked_files": checked, "undeclared": result.get("undeclared"),
                   "undeclared_names": result.get("undeclared_names"), "files": result["files"]}
        (stage / "receipt.json").write_bytes(encode(receipt))
        if log is not None and Path(log).is_file():
            (stage / "log.txt").write_bytes(Path(log).read_bytes())
    return receipt
