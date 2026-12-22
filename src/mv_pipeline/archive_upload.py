"""退避した一式を Drive API へ直接上げ、取り戻す（`mv archive upload` / `fetch`。実験的）。

トークンは利用者が用意したものだけを使う（`ORPHEUS_DRIVE_TOKEN` か `ORPHEUS_DRIVE_TOKEN_FILE`）。発行や更新はしない。
上げるのは Drive API の再開可能アップロード。途中の位置は Drive に問い合わせ、受け取られた所から続ける。同じ名前の違うファイルは
上書きしない。原本の削除はしない（`mv archive release` の条件は変わらない）。

    https://developers.google.com/workspace/drive/api/guides/manage-uploads （2026-12-22 に読んだ）
"""
from __future__ import annotations

import json
import os
import random
import re
import secrets
import time
from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from . import archive_drive as drive
from . import archive_seal
from .archive import FINDER, INDEX, load, records, verify
from .archive_paths import digest, plain, relative, separate
from .io import PipelineError, atomic_json, read_json, sha256
from .validate import require

STATE = "orpheus-upload/1"
CHUNK_UNIT = 256 * 1024            # 最後のほかは、この倍数で送る
ATTEMPTS = 6                       # 続けて進まなかった回数の上限
sleep: Callable[[float], None] = time.sleep


class _Retry(Exception):
    """時間を置けば続けられる失敗。"""

    def __init__(self, wait: float | None = None):
        super().__init__()
        self.wait = wait


def _call(method, url, *, headers=None, body=None, accept=(200, 201)):
    """→ (状態, ヘッダー, 本文)。accept に無い状態は、やり直せるものは _Retry、ほかは PipelineError。"""
    require(url.startswith(drive.API + "/"), "Drive API 以外の宛先には送りません")
    request = Request(url, data=body, method=method, headers={"Authorization": "Bearer " + drive.access_token(), **(headers or {})})
    try:
        with build_opener(drive._NoRedirect).open(request, timeout=300) as response:
            status, received, content = response.status, response.headers, response.read()
    except HTTPError as error:
        status, received = error.code, error.headers
        try:
            content = error.read()
        except (OSError, HTTPException):
            content = b""
    except (OSError, HTTPException) as error:
        raise _Retry from error
    if status in accept:
        return status, received, content
    if status in (429, 500, 502, 503, 504) or (status == 403 and b"ateLimitExceeded" in content):
        value = received.get("Retry-After", "")
        raise _Retry(float(value) if value.isdecimal() else None)
    if status == 401:
        raise PipelineError("Drive のアクセストークンが無効か期限切れです。新しいトークンを用意し、同じコマンドで続きから再開してください")
    raise PipelineError(f"Drive が要求を断りました（HTTP {status}）。権限・空き容量・フォルダーを確認してください")


def _pause(tries: int, retry: _Retry):
    if tries >= ATTEMPTS:
        raise PipelineError("Drive への接続が続けて失敗しました。同じコマンドで続きから再開できます") from retry
    sleep(retry.wait if retry.wait is not None else min(2 ** tries, 64) + random.random())


def _retrying(action):
    """副作用の無い要求（一覧・セッションの作成・読み取り）を、間隔を空けてやり直す。"""
    tries = 0
    while True:
        try:
            return action()
        except _Retry as retry:
            tries += 1
            _pause(tries, retry)


def _open_session(name, size, folder_id, shared):
    body = json.dumps({"name": name, "parents": [folder_id]}).encode()
    query = urlencode({"uploadType": "resumable", "fields": "id", **shared})
    headers = {"Content-Type": "application/json; charset=UTF-8", "X-Upload-Content-Type": "application/octet-stream",
               "X-Upload-Content-Length": str(size)}
    _, received, _ = _retrying(lambda: _call("POST", f"{drive.API}/upload/drive/v3/files?{query}", headers=headers, body=body))
    session = received.get("Location", "")
    require(session.startswith(drive.API + "/upload/"), "Drive のアップロードの宛先が不正です")
    return session


def _received(headers) -> int:
    """308 の Range（bytes=0-N）から、次に送る位置。無ければ何も受け取られていない。"""
    found = re.fullmatch(r"bytes=0-(\d+)", headers.get("Range") or "")
    return int(found[1]) + 1 if found else 0


def _put(session, content_range, body):
    """→ 次の位置。終わっていれば None、セッションが使えなければ -1。"""
    status, headers, _ = _call("PUT", session, headers={"Content-Range": content_range, "Content-Type": "application/octet-stream"},
                               body=body, accept=(200, 201, 308, 400, 404, 410))
    if status in (200, 201):
        return None
    return _received(headers) if status == 308 else -1


def _send_file(path: Path, size: int, session, open_session, save, arrived, chunk: int):
    """1 ファイルを送り終えるまで続ける。session があれば、受け取られた位置を問い合わせて再開する。

    セッションが無くなっていたら、完了の返事だけを受け取り損ねたのかもしれないので、初めから送る前に arrived で確かめる。
    失敗の回数を戻すのは、これまでの最大（best）より先まで受け取られたときだけ。位置が後ろへ戻ったら、Drive の言う所から送り直し、
    1 回の失敗に数える。"""
    offset = None if session else 0
    known, best = offset, 0                  # Drive が最後に答えた位置（まだ聞いていなければ None）と、その最大
    tries, restarts = 0, 0
    if not session:
        session = open_session()
        save(session)
    with plain(path).open("rb") as stream:
        while True:
            try:
                if offset is None or offset >= size:
                    # 位置が分からないか、全部届いたのに完了の返事が無いとき
                    position = _put(session, f"bytes */{size}", b"")
                    if position is not None and position >= size:
                        raise _Retry
                else:
                    stream.seek(offset)
                    data = stream.read(chunk)
                    require(len(data) == min(chunk, size - offset), f"送信中にファイルが変わりました {path.name}")
                    position = _put(session, f"bytes {offset}-{offset + len(data) - 1}/{size}", data)
            except _Retry as retry:
                tries += 1
                _pause(tries, retry)
                offset = None
                continue
            if position is None:
                return
            if position < 0:                  # 期限切れなど。新しいセッションで初めから
                if arrived():
                    return
                restarts += 1
                require(restarts <= 3, f"Drive のアップロードを始め直せません {path.name}")
                session = open_session()
                save(session)
                offset = known = best = 0
                continue
            if known is None:                # 前の実行の続き。初めて聞いた位置は、進んだのではない
                best = position
            elif position > best:
                best, tries = position, 0
            elif position < known or (offset is not None and position == known):
                tries += 1                   # 後ろへ戻ったか、送ったのに進まない（問い合わせで同じ位置なら、失敗のときに数えてある）
                _pause(tries, _Retry())
            offset = known = position


def _bundle_files(folder: Path) -> tuple[dict, str]:
    """→ (送るファイルの大きさと指紋, 一式の指紋)。送る前に中身を全部照合する。暗号化した一式も受け付ける。"""
    if (folder / archive_seal.SEALED).is_file():
        files = archive_seal.inventory(folder)
        return files, files[archive_seal.SEALED]["sha256"]
    data = load(folder)
    verify(folder, data)
    return drive.inventory(folder, data), digest(data)


def _existing(folder_id, drive_id, files):
    """フォルダーを照合し、もうある（同じ中身の）名前を返す。知らないファイルや、同じ名前の違うファイルがあれば止まる。"""
    snapshot = _live(folder_id, drive_id)
    names = [item["name"] for item in snapshot["files"]]
    require(set(names) <= set(files) and len(set(names)) == len(names), "Drive のフォルダーに別のファイルか同名のファイルがあります")
    for item in snapshot["files"]:
        _access(item, drive_id)
        require(str(item["size"]) == str(files[item["name"]]["size"]) and item.get("sha256Checksum") == files[item["name"]]["sha256"],
                f"Drive に同名の異なるファイルがあります {item['name']}")
    return set(names)


def _access(item, drive_id):
    if drive_id is None:
        drive.private(item, direct=True)
    else:
        drive.in_shared_drive(item, drive_id)


def _live(folder_id, drive_id):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", folder_id), "Drive のフォルダー ID が不正です")
    snapshot = drive.live(folder_id, *([drive_id] if drive_id else []))
    _access(snapshot["folder"], drive_id)
    require(snapshot["folder"]["id"] == folder_id and snapshot["folder"]["mimeType"] == drive.FOLDER, "Drive の対象フォルダーが一致しません")
    return snapshot


def upload(bundle, folder_id, state_path, *, drive_id=None, chunk_mib=32, wait=120):
    bundle = plain(bundle, directory=True)
    state_path = Path(state_path).absolute()
    separate(bundle, state_path)
    require(chunk_mib > 0, "--chunk-mib は正の整数で指定してください")
    marker = bundle / drive.MARKER
    if not os.path.lexists(marker):              # check-drive が照合する確認ファイル。同期フォルダーを使わないので一式の中に置く
        marker.write_text(secrets.token_bytes(32).hex(), encoding="ascii", newline="")
    files, identity = _bundle_files(bundle)
    files[drive.MARKER] = {"size": marker.stat().st_size, "sha256": sha256(plain(marker))}

    state: dict[str, Any] = {"format": STATE, "bundle": identity, "folder_id": folder_id, "sessions": {}}
    if os.path.lexists(state_path):
        saved = read_json(plain(state_path))
        require(isinstance(saved, dict) and {k: saved.get(k) for k in ("format", "bundle", "folder_id")} == {k: state[k] for k in
                ("format", "bundle", "folder_id")} and isinstance(saved.get("sessions"), dict), "別の一式か別のフォルダーの途中経過です")
        state = saved
    done = _existing(folder_id, drive_id, files)
    skipped = len(done)
    shared = {"supportsAllDrives": "true"} if drive_id else {}
    order = [drive.MARKER, *sorted(name for name in files if name not in (drive.MARKER, INDEX, archive_seal.SEALED)),
             *(name for name in (INDEX, archive_seal.SEALED) if name in files)]
    for name in order:
        if name in done:
            state["sessions"].pop(name, None)
            continue
        size = files[name]["size"]

        def save(session, name=name):
            state["sessions"][name] = session
            atomic_json(state_path, state)

        _send_file(bundle / name, size, state["sessions"].get(name), lambda n=name, s=size: _open_session(n, s, folder_id, shared), save,
                   lambda n=name: n in _existing(folder_id, drive_id, files), chunk_mib * 1024 * 1024 // CHUNK_UNIT * CHUNK_UNIT)
        state["sessions"].pop(name, None)
        atomic_json(state_path, state)
    cloud = drive.check_cloud(bundle, folder_id, {k: v for k, v in files.items() if k != drive.MARKER}, wait=wait, drive_id=drive_id)
    state_path.unlink(missing_ok=True)
    return {"status": "uploaded", "files": len(files), "skipped": skipped, "bytes": sum(row["size"] for row in files.values()),
            "sealed": archive_seal.SEALED in files, "drive": cloud, "bundle_sha256": identity}


def _download(item, target: Path):
    """途中まで受け取った <名前>.partial があれば続きから。大きさと SHA-256 を照合してから元の名前にする。"""
    size, expected = int(item["size"]), item.get("sha256Checksum")
    require(expected and re.fullmatch("[0-9a-f]{64}", expected), f"Drive の SHA-256 がありません {item['name']}")
    if os.path.lexists(target):
        require(sha256(plain(target)) == expected, f"同名の異なるファイルがあります {target.name}")
        return False
    partial = target.with_name(target.name + ".partial")
    if os.path.lexists(partial):
        plain(partial)
    url = f"{drive.API}/drive/v3/files/{item['id']}?" + urlencode({"alt": "media", "supportsAllDrives": "true"})
    tries, best = 0, partial.stat().st_size if partial.exists() else 0
    while True:
        have = partial.stat().st_size if partial.exists() else 0
        if have > size:
            partial.unlink()
            have = 0
        if have == size and partial.exists():
            break
        try:
            _receive(url, partial, have, size)
        except _Retry as retry:
            # Range を無視した返答は初めから書き直すので、前回より増えただけでは進んだと数えない
            got = partial.stat().st_size if partial.exists() else 0
            tries, best = (1, got) if got > best else (tries + 1, best)
            _pause(tries, retry)
    if sha256(partial) != expected:
        partial.unlink()
        raise PipelineError(f"ダウンロードした内容の SHA-256 が違います。もう一度実行してください {item['name']}")
    partial.replace(target)
    return True


def _receive(url, partial, have, size):
    headers = {"Authorization": "Bearer " + drive.access_token(), **({"Range": f"bytes={have}-"} if have else {})}
    try:
        with build_opener(drive._NoRedirect).open(Request(url, headers=headers), timeout=300) as response:
            resumed = response.status == 206 and (response.headers.get("Content-Range") or "").startswith(f"bytes {have}-")
            with partial.open("ab" if resumed else "wb") as stream:
                while block := response.read(1024 * 1024):
                    require(stream.tell() + len(block) <= size, "Drive の内容が一覧の大きさを超えています")
                    stream.write(block)
    except HTTPError as error:
        try:
            body = error.read()
        except (OSError, HTTPException):
            body = b""
        if error.code in (429, 500, 502, 503, 504) or (error.code == 403 and b"ateLimitExceeded" in body):
            raise _Retry from error
        raise PipelineError(f"Drive からダウンロードできません（HTTP {error.code}）。トークンと権限を確認してください") from error
    except (OSError, HTTPException) as error:
        raise _Retry from error
    if partial.stat().st_size < size:
        raise _Retry


def fetch(folder_id, out, *, drive_id=None, path=None):
    """退避先から取り戻す。path を渡すと、その復元に要る ZIP だけを取る。中断したら、同じコマンドで続きから。"""
    out = Path(out).absolute()
    if out.exists():
        plain(out, directory=True)
    known = re.compile(r"part-[0-9]{5,}\.zip|index\.(?:json|html)|" + re.escape(drive.MARKER))
    listed = {}
    for item in _live(folder_id, drive_id)["files"]:
        name = item["name"]
        if known.fullmatch(name) or archive_seal.known_name(name):
            require(name not in listed and re.fullmatch(r"[A-Za-z0-9_-]+", item["id"]), "Drive に同名のファイルがあります")
            listed[name] = item
    sealed = archive_seal.SEALED in listed
    require(sealed or INDEX in listed, "Drive のフォルダーに退避の索引がありません")
    require(not (sealed and path), "暗号化した一式は、全体を取り戻して unseal してから復元してください")
    out.mkdir(parents=True, exist_ok=True)
    names = set(listed)
    received = 0
    if not sealed:
        received += _download(listed[INDEX], out / INDEX)
        data = load(out)
        if path:
            prefix = relative(path.rstrip("/"))
            parts = {row["zip"] for row in records(data) if row["path"] == prefix or row["path"].startswith(prefix + "/")}
            require(parts, "復元対象がありません")
        else:
            parts = set(data["parts"])
        names = {INDEX, FINDER, *parts, *({drive.MARKER} & set(listed))}
        require(names <= set(listed), "Drive に足りないファイルがあります")
    received += sum(_download(listed[name], out / name) for name in sorted(names))
    if sealed:
        archive_seal.inventory(out)
    elif not path:
        verify(out, data)
    return {"folder": str(out), "files": len(names), "downloaded": received, "sealed": sealed,
            "verified": sealed or not path}
