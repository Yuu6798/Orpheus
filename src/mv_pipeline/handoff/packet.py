"""依頼の束（request.json と inputs/）の置き換え・控え・退避と、外部アダプタの起動。画像（image-job）と動画（video-job）で共通。

- 束は作り終えてから切り替え、前の依頼は `history/request_NNN/`、前の結果は `history/run_NNN/` に残す。
- `packet_local.json` は手元のファイルの場所の控え（外へ渡さない）。束からの相対パスと絶対パスを並べて書き、束ごと移しても、束だけ
  移しても、同じ中身のファイルを探せるようにする。前の形（絶対パスだけの image-job-local/0.1）も読める。
"""
from __future__ import annotations

import os
import re
import shutil
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import jsonschema

from .. import adapter_process
from ..io import PipelineError, atomic_json, read_json, schema_lines, sha256

REQUEST_NAME = "request.json"
LOCAL_META_NAME = "packet_local.json"
LOCAL_META_SCHEMA = "image-job-local/0.2"
RESULT_NAME = "result.json"
LOG_NAME = "adapter.log"
RAW_RESPONSE_NAME = "response_raw.json"
NOTE_NAME = "pending.json"           # アダプタが書く、送信の途中経過（scripts/external_api.py の JobNote）
HISTORY_DIR = "history"
SENDERS = ("image_gemini.py", "image_gemini_batch.py", "video_gemini_omni.py")     # いつも外へ送る同梱のアダプタ


def validate(value, schema, label):
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(value), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise PipelineError(f"{label}の形が違います:\n" + "\n".join(schema_lines(errors)))
    return value


def _remove_empty(directory: Path) -> None:
    # Only called on rollback. A failed restoration must leave its archive intact.
    with suppress(OSError):
        directory.rmdir()


def publish_packet(staging: Path, packet_dir: Path, request, digest: str, schema: str) -> None:
    """Install request.json last. Keep the old inputs and restore them on replacement errors."""
    names = (REQUEST_NAME, LOCAL_META_NAME, "inputs")
    active = packet_dir / REQUEST_NAME
    inputs = packet_dir / "inputs"
    for name in (*names, HISTORY_DIR):
        target = packet_dir / name
        if target.is_symlink() or target.resolve() != target:
            raise PipelineError(f"束の {name} がリンクです。別の --out を指定してください")
    previous = [packet_dir / name for name in names if (packet_dir / name).exists()]
    if active.is_file():
        old = read_json(active)
        if not isinstance(old, dict) or old.get("schema_version") != schema:
            raise PipelineError(f"{REQUEST_NAME} が別のファイルです。別の --out を指定してください")
        if _current_request_matches(packet_dir, request, digest):
            # 依頼は同じ。手元の場所の控えだけが違うなら、履歴を増やさずに書き換える
            local = packet_dir / LOCAL_META_NAME
            if not local.is_file() or sha256(local) != sha256(staging / LOCAL_META_NAME):
                (staging / LOCAL_META_NAME).replace(local)
            return
    elif any(item != inputs or not inputs.is_dir() or any(inputs.iterdir()) for item in previous):
        raise PipelineError(f"{REQUEST_NAME} のない束に既存ファイルがあります。別の --out を指定してください")

    with ExitStack() as rollback:
        if previous:
            history = packet_dir / HISTORY_DIR
            if not history.exists():
                history.mkdir()
                rollback.callback(_remove_empty, history)
            last = max((int(m[1]) for item in history.iterdir() if (m := re.fullmatch(r"request_(\d+)", item.name))), default=0)
            archive = history / f"request_{last + 1:03d}"
            archive.mkdir()
            rollback.callback(_remove_empty, archive)
            for source in previous:
                saved = archive / source.name
                source.replace(saved)
                rollback.callback(saved.replace, source)
        for name in reversed(names):
            target = packet_dir / name
            (staging / name).replace(target)
            rollback.callback(target.replace, staging / name)
        rollback.pop_all()


def _current_request_matches(packet_dir: Path, request, digest: str) -> bool:
    if sha256(packet_dir / REQUEST_NAME) != digest:
        return False
    inputs = packet_dir / "inputs"
    if not inputs.is_dir() or len(list(inputs.iterdir())) != len(request["inputs"]):
        return False
    for item in request["inputs"]:
        path = packet_dir / item["file"]
        if path.is_symlink() or not path.is_file() or sha256(path) != item["sha256"]:
            return False
    return True


def archive_existing_result(packet_dir: Path, keep_pending: bool = False) -> Path | None:
    """既存の結果・出力・ログ・生返答を history/run_NNN/ へ退避する（seed 非対応のため消さない）。

    keep_pending のとき、途中の送信の控え（pending.json）があれば、控えと生返答はアダプタが続きを取るために残す。"""
    names = [RESULT_NAME, LOG_NAME, RAW_RESPONSE_NAME, NOTE_NAME]
    if keep_pending and (packet_dir / NOTE_NAME).exists():
        names = [RESULT_NAME, LOG_NAME]
    moving = [packet_dir / name for name in names if (packet_dir / name).exists()]
    outputs = packet_dir / "outputs"
    if outputs.is_dir() and any(outputs.iterdir()):
        moving.append(outputs)
    if not moving:
        return None
    history = packet_dir / HISTORY_DIR
    history.mkdir(parents=True, exist_ok=True)
    last = max((int(m[1]) for entry in history.iterdir() if (m := re.fullmatch(r"run_(\d+)", entry.name))), default=0)
    dest = history / f"run_{last + 1:03d}"
    dest.mkdir()
    for source in moving:
        shutil.move(str(source), str(dest / source.name))
    return dest


def load_adapter(path):
    """--adapter の設定。{"tool", "version", "argv", "sends_data"} は必須。argv[0] は存在する絶対パス（シェル不使用）。"""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"アダプタの設定が見つかりません: {path}")
    config = read_json(path)
    if not isinstance(config, dict):
        raise PipelineError("アダプタの設定は JSON のオブジェクトにしてください")
    for key in ("tool", "version"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise PipelineError(f"アダプタの設定に {key} がありません（docs/handoff.md）")
    argv = config.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) for part in argv):
        raise PipelineError("アダプタの設定の argv は文字列の配列にしてください")
    executable = Path(argv[0])
    if not executable.is_absolute() or not executable.is_file():
        raise PipelineError(f"アダプタの設定の argv[0] は存在する実行ファイルの絶対パスにしてください: {argv[0]}")
    if not isinstance(config.get("sends_data"), bool):
        raise PipelineError("アダプタの設定に sends_data（素材を外部へ送るなら true、手元で動くなら false）を書いてください")
    sender = next((part for part in argv if part.replace("\\", "/").rsplit("/", 1)[-1].lower() in SENDERS), None)
    if sender and not config["sends_data"]:          # 書き間違いで、--allow-send を通らずに送らない
        raise PipelineError(f"アダプタ {sender} は素材を外部へ送ります。設定の sends_data を true にしてください")
    timeout = config.get("timeout_s", 660)
    return {**config, "path": str(path.resolve()), "sha256": sha256(path),
            "timeout_s": adapter_process.timeout_seconds(timeout)}


def safe_packet_file(packet_dir, rel):
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise PipelineError(f"結果のファイルパスが束の外を指しています: {rel!r}")
    full = (packet_dir / rel_path).resolve()
    root = packet_dir.resolve()
    if not full.is_relative_to(root):
        raise PipelineError(f"結果のファイルパスが束の外を指しています: {rel!r}")
    return full


def resolve_input(job_dir, raw_path):
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (job_dir / candidate).resolve()


def default_packet_dir(job_path):
    return job_path.with_name(job_path.stem + "_packet")


def file_places(path, packet_dir):
    """手元のファイルの場所。{"relative": 束からの相対パス（別のドライブなら None）, "absolute": 絶対パス}。"""
    path = Path(path).resolve()
    try:
        relative = Path(os.path.relpath(path, Path(packet_dir).resolve())).as_posix()
    except ValueError:
        relative = None
    return {"relative": relative, "absolute": str(path)}


def write_local_meta(staging, packet_dir, job_path, base_path):
    atomic_json(staging / LOCAL_META_NAME, {
        "schema_version": LOCAL_META_SCHEMA, "job": file_places(job_path, packet_dir),
        "base": file_places(base_path, packet_dir) if base_path is not None else None})


def find_base(packet_dir: Path, base_sha256: str | None) -> Path | None:
    """依頼時の元絵を、相対パス・絶対パス（旧形式も）の順に探す。中身（sha256）の合うものを先に選ぶ。"""
    local = packet_dir / LOCAL_META_NAME
    meta = read_json(local) if local.is_file() else None
    if not isinstance(meta, dict):
        return None
    places = meta.get("base") if isinstance(meta.get("base"), dict) else {"absolute": meta.get("base_path")}
    found = [packet_dir / places["relative"]] if places.get("relative") else []
    found += [Path(places["absolute"])] if places.get("absolute") else []
    existing = [path.resolve() for path in found if path.is_file()]
    return next((path for path in existing if sha256(path) == base_sha256), next(iter(existing or found), None))


@contextmanager
def prepared(path, out, inputs, build, schema):
    """束を作って差し替え、使い終わるまでほかの request・run・take に入力を替えさせない。

    `build(staging, packet_dir)` は staging に request.json・packet_local.json・inputs/ を書き、(_, request, digest) を返す。"""
    from ..runner import project_lock

    packet_dir = Path(out).resolve() if out else default_packet_dir(path).resolve()
    for source in (path, *(Path(item).resolve() for item in inputs)):
        if source in (packet_dir / REQUEST_NAME, packet_dir / LOCAL_META_NAME) or source.is_relative_to(packet_dir / "inputs"):
            raise PipelineError(f"依頼や元絵と出力が重なります。別の --out を指定してください: {source.name}")
    if (packet_dir / ".lock").is_symlink():
        raise PipelineError("束の .lock がリンクです。別の --out を指定してください")
    with project_lock(packet_dir):
        with TemporaryDirectory(prefix=".request-", dir=packet_dir) as temp:
            staging = Path(temp)
            _, request, digest = build(staging, packet_dir)
            publish_packet(staging, packet_dir, request, digest, schema)
        yield packet_dir / REQUEST_NAME, request, digest


def cached_result(packet_dir: Path, request_sha: str, adapter_tool: str, read):
    """同じ request_sha256 かつ同じアダプタ設定（x_adapter_tool、無ければ tool.name）の控えがあれば返す（ok / blocked とも再利用）。"""
    result_path = packet_dir / RESULT_NAME
    if not result_path.is_file():
        return None
    try:
        result = read(result_path, request_sha, packet_dir)
    except PipelineError:
        return None
    recorded_tool = result.get("x_adapter_tool") or (result.get("tool") or {}).get("name")
    if recorded_tool != adapter_tool:
        return None
    return result if result["status"] == "blocked" or (result["status"] == "ok" and result["outputs"]) else None


def run_adapter(packet, adapter_path, allow_send, force, read, complete):
    """束をアダプタに渡し、結果を検証して返す。→ (result, packet_dir, cached)。

    `read(result_path, request_sha, packet_dir)` が結果を検証し、`complete(result, packet_dir)` が足りない事実を補って、変えたら True を返す。"""
    request_path, request, request_sha = packet
    packet_dir = request_path.parent
    adapter = load_adapter(adapter_path)

    if not force:
        cached = cached_result(packet_dir, request_sha, adapter["tool"], read)
        if cached is not None:
            return cached, packet_dir, True

    if adapter["sends_data"] and not allow_send:
        raise PipelineError(
            f"アダプタ {Path(adapter['path']).name} は素材を外部へ送ります（sends_data: true）。"
            "送ってよいときだけ --allow-send を付けてください。送らずに確認するなら `mv handoff request` で束だけ書けます"
        )

    # 前の結果・出力は消さずに history/run_NNN/ へ退避する。途中の送信の控えは、続きを取るために残す（--force なら退避）
    archive_existing_result(packet_dir, keep_pending=not force)

    outputs_dir = packet_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    result_path = packet_dir / RESULT_NAME
    log_path = packet_dir / LOG_NAME
    values = {
        "{request}": str(request_path),
        "{output}": str(result_path),
        "{packet}": str(packet_dir),
        "{outputs_dir}": str(outputs_dir),
    }
    args = []
    for part in adapter["argv"]:
        for key, value in values.items():
            part = part.replace(key, value)
        args.append(part)

    if adapter["sends_data"] and allow_send:
        args = adapter_process.with_consent(args)
    completed = adapter_process.run(args, adapter["timeout_s"], log_path, "アダプタ")
    if not result_path.is_file():
        if completed.returncode:
            raise PipelineError(f"アダプタが終了コード {completed.returncode} で失敗しました（ログ: {log_path}）: {completed.stderr[-600:]}")
        raise PipelineError(f"アダプタが結果 {result_path} を書きませんでした（ログ: {log_path}）")

    result = read(result_path, request_sha, packet_dir)
    # 起動したアダプタ設定の tool 名を Orpheus 側で結果へ記録する（アダプタ自身の tool.name と食い違っても控えが効くようにする）
    changed = result.get("x_adapter_tool") != adapter["tool"]
    result["x_adapter_tool"] = adapter["tool"]
    changed = complete(result, packet_dir) or changed
    if changed:
        atomic_json(result_path, result)
    return result, packet_dir, False
