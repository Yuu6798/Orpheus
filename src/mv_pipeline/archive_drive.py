"""Google Drive for desktop transport and independent Drive metadata checks."""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import time
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .archive import FINDER, INDEX, load, verify
from .archive_paths import digest, encode, match, plain, separate, unchanged
from .io import PipelineError, read_json, sha256
from .validate import require

MARKER = "orpheus-bind.txt"
API = "https://www.googleapis.com"
FOLDER = "application/vnd.google-apps.folder"
FIELDS = "id,name,mimeType,size,sha256Checksum,parents,shared,trashed,ownedByMe,permissions(type,role)"


def bind(folder):
    folder = plain(folder, directory=True)
    require(not any(folder.iterdir()), "専用の空の同期フォルダーが必要です")
    with (folder / MARKER).open("xb") as f:
        f.write(secrets.token_bytes(32).hex().encode())
    return {"marker": MARKER, "sha256": sha256(folder / MARKER), "status": "awaiting_drive"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def access_token():
    """利用者が用意したトークン。ファイルで渡すと要求ごとに読み直すので、長い処理の途中で利用者の道具が更新できる。"""
    token = os.environ.get("ORPHEUS_DRIVE_TOKEN", "")
    file = os.environ.get("ORPHEUS_DRIVE_TOKEN_FILE", "")
    if not token and file:
        try:
            token = plain(file).read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise PipelineError("ORPHEUS_DRIVE_TOKEN_FILE のファイルを読めません") from exc
    require(token and not re.search(r"\s", token), "Drive のアクセストークンが必要です")
    return token


def _get(resource, params):
    token = access_token()
    url = API + "/drive/v3/files" + resource + "?" + urlencode(params)
    try:
        request = Request(url, headers={"Authorization": "Bearer " + token})
        with build_opener(_NoRedirect).open(request, timeout=30) as response:
            return json.load(response)
    except (OSError, ValueError) as exc:
        raise PipelineError("Drive メタデータを取得できません。認証、接続、権限を確認してください") from exc


def live(folder_id, drive_id=None):
    fields, shared = FIELDS, {}
    if drive_id is not None:
        require(re.fullmatch(r"[A-Za-z0-9_-]+", drive_id), "共有ドライブの ID が不正です")
        fields, shared = FIELDS + ",driveId", {"supportsAllDrives": "true"}
    folder = _get("/" + folder_id, {"fields": fields, **shared})
    files = []
    params = {"q": f"'{folder_id}' in parents and trashed = false", "pageSize": "1000",
              "fields": f"nextPageToken,incompleteSearch,files({fields})", **shared}
    if drive_id is not None:
        params |= {"corpora": "drive", "driveId": drive_id, "includeItemsFromAllDrives": "true"}
    while True:
        page = _get("", params)
        require(not page.get("incompleteSearch"), "Drive の一覧が不完全です")
        files.extend(page["files"])
        if not page.get("nextPageToken"):
            break
        params["pageToken"] = page["nextPageToken"]
    return {"folder": folder, "files": files, "observed_at": int(time.time())}


def private(obj, *, direct):
    if direct:
        require(obj.get("ownedByMe") is True and obj.get("trashed") is False, "Drive の所有者または保存状態が不明です")
    permissions = obj["permissions"]
    require(obj.get("shared") is False and obj.get("ownedByMe", True) is True
            and not obj.get("trashed") and len(permissions) == 1
            and permissions[0]["type"] == "user" and permissions[0]["role"] == "owner",
            "Drive の本人限定設定を確認できません")


def in_shared_drive(obj, drive_id):
    """共有ドライブの項目には所有者がいない。指定したドライブの中で、ゴミ箱の外にあることだけを確かめる。"""
    require(obj.get("driveId") == drive_id and obj.get("trashed") is False, "指定した共有ドライブの項目ではありません")


def check_cloud(folder, folder_id, expected, evidence=None, *, wait=0, drive_id=None):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", folder_id), "Drive のフォルダー ID が不正です")
    require(0 <= wait <= 3600 and (not wait or evidence is None), "待機は --live でのみ指定できます")
    require(drive_id is None or evidence is None, "共有ドライブは --live でのみ照合できます")

    def access(obj):
        if drive_id is None:
            private(obj, direct=evidence is None)
        else:
            in_shared_drive(obj, drive_id)

    if evidence is not None:
        evidence = plain(evidence)
        separate(folder, evidence)
    marker = plain(folder / MARKER)
    require(marker.stat().st_size == 64 and re.fullmatch(rb"[0-9a-f]{64}", marker.read_bytes()), "確認ファイルが不正です")
    expected = {MARKER: {"size": 64, "sha256": sha256(marker)}, **expected}
    deadline = time.monotonic() + wait
    while True:
        snapshot = read_json(plain(evidence)) if evidence is not None else live(folder_id, *([drive_id] if drive_id else []))
        require(-30 <= time.time() - snapshot["observed_at"] <= 600, "Drive の照合情報を再取得してください")
        parent = snapshot["folder"]
        access(parent)
        require(parent["id"] == folder_id and parent.get("mimeType", parent.get("mime_type")) == FOLDER,
                "Drive の対象フォルダーが一致しません")
        found = {}
        for item in snapshot["files"]:
            name = item.get("name", item.get("title"))
            if name not in expected:
                continue
            access(item)
            require(item.get("parents", item.get("parent_ids")) == [folder_id] and name not in found
                    and item["id"] and item["id"] not in found.values(), "Drive の保存先が不明または同名ファイルがあります")
            require(str(item["size"]) == str(expected[name]["size"])
                    and item.get("sha256Checksum", item.get("sha256_checksum")) == expected[name]["sha256"],
                    f"Drive のサイズまたは SHA-256 が違います {name}")
            found[name] = item["id"]
        if found.keys() == expected.keys():
            return {"folder_id": folder_id, "file_ids": found, "observed_at": snapshot["observed_at"],
                    "source": "connector" if evidence is not None else "api"}
        require(time.monotonic() < deadline, "Drive の同期を確認できません。同期後に再照合してください")
        time.sleep(min(3, max(0, deadline - time.monotonic())))


def inventory(folder, data):
    return {**data["parts"], **{name: {"size": (folder / name).stat().st_size,
                                        "sha256": sha256(plain(folder / name))} for name in (INDEX, FINDER)}}


def send(bundle, folder, **auth):
    bundle = plain(bundle, directory=True)
    folder = plain(folder, directory=True)
    separate(bundle, folder)
    data = load(bundle)
    verify(bundle, data)
    files = inventory(bundle, data)
    require({p.name for p in folder.iterdir()} <= {MARKER, *files}, "別のファイルがある同期先です")
    check_cloud(folder, expected={}, **auth)
    for name, meta in files.items():
        path = folder / name
        if os.path.lexists(path):
            require(sha256(plain(path)) == meta["sha256"], f"同名の異なるファイルです {name}")
    for name in [*sorted(data["parts"]), FINDER, INDEX]:
        target = folder / name
        if not os.path.lexists(target):
            with plain(bundle / name).open("rb") as src, plain(target, new=True).open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024**2)
        require(sha256(plain(target)) == files[name]["sha256"], f"同期先へのコピーが不完全です {name}")
    return {"status": "awaiting_drive", "files": len(files), "index_sha256": digest(data)}


def verify_drive(folder, **auth):
    folder = plain(folder, directory=True)
    data = load(folder)
    result = verify(folder, data)
    cloud = check_cloud(folder, expected=inventory(folder, data), **auth)
    return {**result, "drive": cloud, "index_sha256": digest(data)}


def release(folder, root, confirm, receipt, *, drop_parts=None, **auth):
    """Fail closed before the first unlink. Journal each completed deletion."""
    folder = plain(folder, directory=True)
    receipt = plain(receipt, new=True)
    data = load(folder)
    root = match(root, data["plan"])
    separate(folder, root)
    separate(receipt, folder)
    separate(receipt, root)
    if auth.get("evidence") is not None:
        separate(root, plain(auth["evidence"]))
    require(confirm == digest(data), "pack が返した index_sha256 と一致しません")
    targets = [r for r in data["plan"]["rows"] if not r["keep"]]
    require(targets, "整理候補がありません")
    if drop_parts:
        drop_parts = plain(drop_parts, directory=True)
        for other in (folder, root, receipt):
            separate(drop_parts, other)
        require(digest(load(drop_parts)) == confirm, "ローカル ZIP の索引が一致しません")
        verify(drop_parts, data)
        for name in data["parts"]:
            part = plain(drop_parts / name, removing=True)
            require(not part.samefile(folder / name), "同期先の ZIP は削除できません")
    verify(folder, data)
    for row in targets:
        path = unchanged(root, row)
        require(sha256(path) == row["sha256"], f"元の内容が変更されています {row['path']}")
    # Collect fresh proof after the slower, local-only checks.
    files = inventory(folder, data)
    require(files[INDEX]["sha256"] == confirm, "索引が変更されています")
    cloud = check_cloud(folder, expected=files, **auth)
    before = shutil.disk_usage(root).free
    total = 0
    with receipt.open("xb", buffering=0) as log:
        log.write(encode({"index_sha256": confirm, "drive": cloud, "before_free": before}))
        for row in targets:
            path = unchanged(root, row)
            require(sha256(path) == row["sha256"], f"内容が変わりました {row['path']}")
            unchanged(root, row).unlink()
            total += row["size"]
            log.write(encode({"released": row["path"], "sha256": row["sha256"], "bytes": row["size"]}))
        if drop_parts:
            for name, meta in data["parts"].items():
                path = plain(drop_parts / name, removing=True)
                require(sha256(path) == meta["sha256"], "ローカル ZIP が変更されました")
                plain(path, removing=True).unlink()
                log.write(encode({"removed_staging_copy": name}))
        result = {"released": len(targets), "bytes": total, "receipt": str(receipt),
                  "free_delta": shutil.disk_usage(root).free - before}
        log.write(encode(result))
    return result
