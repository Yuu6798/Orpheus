"""同じ場所へ同時に書かないための OS のファイルロック。

- project_lock(root): フォルダーの .lock を持つ（MV のプロジェクト、fx・dance の出力先など）。
- output_lock(path): 書き出すファイルや新しいフォルダーごと。利用者のフォルダーに余分なファイルを置かないよう、一時フォルダー側で持つ。

どちらもプロセスが止まれば OS が外す。残骸のファイルを消す必要はない。ファイルには使用中の処理の名前・PID・ホスト・開始時刻を
書き、正常に終われば消す。中身が残っていて、しかもロックを取れたなら、前の処理が途中で止まったと分かる。
待つ秒数は waiting()（CLI の --lock-wait）か環境変数 ORPHEUS_LOCK_WAIT_S。既定は 0 で、従来どおりすぐに断る。
"""
import hashlib
import json
import math
import os
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .io import input_error, same_file

WAIT_ENV = "ORPHEUS_LOCK_WAIT_S"
MARK = b"0"            # 先頭の 1 バイトをロックする。以前の版もこの 1 バイトだけを書いていた
MAX_OWNER = 4096
_wait: float | None = None
_command: str | None = None
_held: dict[str, int] = {}
_guard = threading.Lock()


def _seconds(value, name):
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        seconds = -1
    if not math.isfinite(seconds) or seconds < 0:
        raise input_error(f"{name} は 0 以上の秒数で指定してください。", id="lock_wait", kind="argument", field=name)
    return seconds


@contextmanager
def session(command=None, wait=None):
    """この処理の名前と、ロックを待つ秒数を決める。wait を省けば環境変数に従う。"""
    global _command, _wait
    before = _command, _wait
    _command, _wait = command or _command, _wait if wait is None else _seconds(wait, "--lock-wait")
    try:
        yield
    finally:
        _command, _wait = before


def wait_limit():
    return _wait if _wait is not None else _seconds(os.environ.get(WAIT_ENV, 0), WAIT_ENV)


def _try_lock(stream):
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(stream):
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _owner(stream):
    """ロックの隣に書いた使用者の記録。自分たちの形でなければ None。"""
    try:
        stream.seek(1)       # Windows では、ほかの処理が持つ先頭の 1 バイトは読めない
        value = json.loads(stream.read(MAX_OWNER).decode("utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and isinstance(value.get("pid"), int) else None


def _writable(stream, path):
    """使用者を書いてよいファイルか。利用者が置いた別の内容や、ほかの名前からも見えるファイルは書き換えない。"""
    size = os.fstat(stream.fileno()).st_size
    return (size == len(MARK) or _owner(stream) is not None) and os.fstat(stream.fileno()).st_nlink == 1 and not path.is_symlink()


def describe(owner):
    if not owner:
        return ""
    parts = [str(owner.get("command") or "名前の記録なし"), f"PID {owner['pid']}"]
    if owner.get("host") not in (None, socket.gethostname()):
        parts.append(f"ホスト {owner['host']}")
    if owner.get("started_at"):
        parts.append(f"開始 {owner['started_at']}")
    return "、".join(parts)


@contextmanager
def _lock(path, blocked):
    path = Path(path)
    # The OS releases this lock even if the process is killed. Do not unlink it:
    # unlinking allows two processes to lock different inodes at the same path.
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0), 0o666)
    with os.fdopen(descriptor, "r+b", buffering=0) as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            try:
                stream.write(MARK)
            except OSError:
                pass        # 同時に作った相手が先に持った。次の _try_lock が断る
        limit = wait_limit()
        deadline, told = time.monotonic() + limit, False
        while not _try_lock(stream):
            owner = _owner(stream)
            if time.monotonic() >= deadline:
                raise blocked(owner, limit)
            if not told:
                note = describe(owner)
                print(f"ほかの処理が終わるのを最大 {limit:g} 秒待ちます" + (f"（{note}）" if note else ""), file=sys.stderr, flush=True)
                told = True
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        leftover = None
        try:
            if _writable(stream, path):
                leftover = _owner(stream)
                record = {"pid": os.getpid(), "host": socket.gethostname(), "command": _command or Path(sys.argv[0]).name,
                          "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                stream.truncate(1)
                stream.seek(1)
                stream.write(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        except OSError:
            pass            # 記録は案内用。書けなくてもロックは有効
        try:
            yield leftover
        finally:
            try:
                if _writable(stream, path):
                    stream.truncate(1)
            except OSError:
                pass
            _unlock(stream)


def _message(text, owner, limit):
    note = describe(owner)
    return text + (f"使用中の処理は {note} です。" if note else "") + (
        f"{limit:g} 秒待ちましたが終わりませんでした。" if limit else "") + "終了を待ってからもう一度実行してください。"


@contextmanager
def project_lock(root):
    """root の .lock を持つ。前の処理が途中で止まっていれば、その使用者の記録を渡す（無ければ None）。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".lock"

    def blocked(owner, limit):
        return input_error(_message("別の処理がこのプロジェクトを使用中です。", owner, limit), id="project_lock",
                           kind="lock", status="blocked", path=path, code="PROJECT_LOCKED",
                           evidence={"project": str(root.resolve()), "owner": owner, "waited_s": limit})

    with _lock(path, blocked) as leftover:
        yield leftover


def _output_folder():
    uid = getattr(os, "getuid", lambda: "")()
    return Path(tempfile.gettempdir()) / f"orpheus-locks{f'-{uid}' if uid != '' else ''}"


def output_domain():
    """output_lock が排他できる範囲。これが同じ処理どうしなら、ロックを取れた時点で相手はもう動いていない。"""
    return {"host": socket.gethostname(), "locks": str(_output_folder().absolute())}


@contextmanager
def output_lock(target):
    """target（書き出すファイルかフォルダー）を持つ。同じ処理の中で重ねて取ってもよい。"""
    key = same_file(target)
    with _guard:
        nested = _held.get(key) == threading.get_ident()
    if nested:
        yield None
        return
    folder = _output_folder()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / (hashlib.sha256(os.fsencode(key)).hexdigest()[:32] + ".lock")

    def blocked(owner, limit):
        return input_error(_message(f"別の処理が {Path(target).name} へ保存中です。", owner, limit), id="output_lock",
                           kind="lock", status="blocked", path=target, code="OUTPUT_LOCKED",
                           evidence={"owner": owner, "waited_s": limit})

    with _lock(path, blocked) as leftover:
        with _guard:
            _held[key] = threading.get_ident()
        try:
            yield leftover
        finally:
            with _guard:
                _held.pop(key, None)


def _alive(stream, owner):
    # Never take the lock to find out: a command starting at that instant would be refused.
    if os.name == "nt":
        try:
            stream.seek(0)
            stream.read(1)
            return False
        except PermissionError:
            return True                      # 先頭の 1 バイトはロック中は読めない
    if not owner or owner.get("host") != socket.gethostname():
        return owner is not None
    try:
        os.kill(owner["pid"], 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def project_owner(root):
    """root を使用中の処理を、ロックを取らずに調べる。(使用中か, 使用者の記録)。案内用で、排他の判断には使わない。"""
    try:
        with (Path(root) / ".lock").open("rb", buffering=0) as stream:
            owner = _owner(stream)
            return _alive(stream, owner), owner
    except OSError:
        return False, None
