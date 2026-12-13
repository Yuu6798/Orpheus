"""Single-project process lock and content-addressed stage journal."""
import hashlib
import json
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn, NotRequired, TypedDict, cast

from .io import JsonReadError, atomic_json, input_error, read_json, safe_path, sha256


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def project_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # The OS releases this lock even if the process is killed. Do not unlink it:
    # unlinking allows two processes to lock different inodes at the same path.
    with (root / ".lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise input_error("別の処理がこのプロジェクトを使用中です。終了を待ってからもう一度実行してください。", id="project_lock",
                              kind="lock", status="blocked", path=root / ".lock",
                              code="PROJECT_LOCKED", evidence={"project": str(root.resolve())}) from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def cache_key(stage, inputs, settings=None):
    return hashlib.sha256(json.dumps([stage, inputs, settings], sort_keys=True).encode()).hexdigest()


class Job(TypedDict):
    job_id: NotRequired[str]
    input_hashes: dict[str, str | None]
    stages: dict[str, dict[str, Any]]
    current_run_id: str | None
    last_good_run_id: NotRequired[str | None]
    render_profile: NotRequired[str]


def valid_run_id(value):
    """過去の版で保存した名前も許容し、1 フォルダー分の名前か確かめる。"""
    return (isinstance(value, str) and bool(value.strip()) and value not in (".", "..")
            and not any(char in value for char in "/\\:\0"))


MAX_JOB_DEPTH = 256


def read_job_json(path: Path):
    """Read a journal that can be encoded again, including in a CLI envelope."""
    data = read_json(path, finite_floats=True)
    # The decoder's recursion limit varies with Python and the platform.
    # Use one iterator per level, independent of the number of stage outputs.
    stack: list[Iterator[Any]] = [iter((data,))]
    while stack:
        try:
            value = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(value, (dict, list)):
            if len(stack) > MAX_JOB_DEPTH:
                raise JsonReadError(
                    f"{path.name} の入れ子が深すぎます。配列とオブジェクトは合わせて "
                    f"{MAX_JOB_DEPTH} 階層以内にしてください。", path=path,
                )
            stack.append(iter(value.values() if isinstance(value, dict) else value))
    return data


def read_job(path: Path) -> Job:
    """実行・再開・工程確認に使う既存の記録を検査する。ファイルは書き換えない。"""
    def invalid(field: str) -> NoReturn:
        raise input_error(
            f"job.json の形式が正しくありません（{field}）。このファイルを保管し、"
            "同じプロジェクトの正常な記録から復元してください。",
            id="job", kind="json", field=field, path=path,
        )

    data = read_job_json(path)
    if not isinstance(data, dict):
        invalid("全体")
    if not isinstance(data.get("stages"), dict):
        invalid("stages")
    for stage in data["stages"].values():
        if not isinstance(stage, dict):
            invalid("stages の工程")
        if "status" in stage and not isinstance(stage["status"], str):
            invalid("stages の status")
        outputs = stage.get("outputs", {})
        if not isinstance(outputs, dict) or not all(isinstance(digest, str) for digest in outputs.values()):
            invalid("stages の outputs")
    if "current_run_id" not in data:
        invalid("current_run_id")
    for field in ("current_run_id", "last_good_run_id"):
        if data.get(field) is not None and not valid_run_id(data[field]):
            invalid(field)
    if data.get("render_profile", "final") not in ("preview", "final"):
        invalid("render_profile")
    hashes = data.get("input_hashes", {})
    if not isinstance(hashes, dict) or not all(value is None or isinstance(value, str) for value in hashes.values()):
        invalid("input_hashes")
    if "job_id" in data and not isinstance(data["job_id"], str):
        invalid("job_id")
    data.setdefault("input_hashes", {})
    return cast(Job, data)


class Runner:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "job.json"
        self.job: Job = read_job(self.path) if self.path.exists() else {
            "job_id": uuid.uuid4().hex, "input_hashes": {}, "stages": {}, "current_run_id": None,
        }

    def save(self):
        atomic_json(self.path, self.job)

    def record_input(self, name):
        filename = f"{name}.json"
        self.job["stages"][name] = {"status": "succeeded", "outputs": {filename: sha256(self.root / filename)}}

    def stale(self, *names):
        if "render" in names:
            names = (*names, "render.preview", "render.final")
        for name in names:
            if name in self.job["stages"]:
                self.job["stages"][name]["status"] = "stale"
        self.save()

    def execute(self, name, key, action, validate_output=None, *, on_success=None):
        previous = self.job["stages"].get(name, {})
        outputs = previous.get("outputs", {})
        if (previous.get("key") == key
                and previous.get("status") in {"succeeded", "running"}
                and bool(outputs)
                and all(safe_path(self.root, p).is_file() and sha256(safe_path(self.root, p)) == h for p, h in outputs.items())):
            if validate_output:
                validate_output()
            previous["status"] = "succeeded"
            if on_success:
                on_success(previous)
            self.save()
            return list(outputs)
        stage = {"status": "running", "key": key, "started_at": now(), "ended_at": None,
                 "outputs": {}, "exit_code": None, "error": None}
        self.job["stages"][name] = stage
        self.save()
        try:
            paths = action()
            if validate_output:
                validate_output()
            stage.update(status="succeeded", outputs={p: sha256(safe_path(self.root, p)) for p in paths}, exit_code=0)
            if on_success:
                on_success(stage)
            return paths
        except Exception as error:
            stage.update(status="failed", exit_code=1, error=str(error)[:3000])
            raise
        finally:
            stage["ended_at"] = now()
            self.save()

    def waiting(self, name, message):
        self.job["stages"][name] = {"status": "waiting_input", "error": message, "ended_at": now()}
        self.save()


def run_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
