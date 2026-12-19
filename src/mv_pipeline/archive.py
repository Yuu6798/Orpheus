"""Portable, content-addressed workspace snapshots. No automatic source deletion."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import zipfile
from collections import defaultdict

from .archive_paths import (
    check_plan,
    check_text,
    digest,
    encode,
    match,
    plain,
    relative,
    separate,
    summary,
    unchanged,
)
from .io import read_json, sha256
from .validate import require

INDEX = "index.json"
FINDER = "index.html"


def records(data):
    return [{**r, "zip": data["locations"][r["sha256"]], "entry": "objects/" + r["sha256"]}
            for r in data["plan"]["rows"]]


def finder(data):
    table = json.dumps([[r["path"], r["zip"], r["entry"], r["keep"]] for r in records(data)],
                       ensure_ascii=False).replace("<", r"\u003c")
    return ("""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Orpheus 退避ファイル検索</title>
<style>body{max-width:65rem;margin:3rem auto;padding:1rem;font:16px/1.6 system-ui;color:#193738}
input{padding:.7rem;width:90%}article{padding:1rem 0;border-bottom:1px solid #ccc;overflow-wrap:anywhere}
small{display:block;color:#357}h1{font-size:1.6rem}</style>
<h1>Orpheus　退避ファイル検索</h1><p>元のパスを選び、mv archive restore の --path に指定できます。
保全専用のファイルは整理対象に含まれません。</p><input type="search" aria-label="パス検索" placeholder="元のファイル名やフォルダーで検索">
<p id="count"></p><main></main><script>
const rows=""" + table + """,q=document.querySelector('input'),main=document.querySelector('main');
function show(){const items=rows.filter(r=>r[0].toLowerCase().includes(q.value.toLowerCase()));
document.querySelector('#count').textContent=items.length+' 件（先頭100件まで表示）';main.replaceChildren();
for(const [p,z,e,k] of items.slice(0,100)){let a=document.createElement('article'),d=document.createElement('small');
a.textContent=p;d.textContent=(k?'保全専用':'整理候補')+' ｜ '+z+' ｜ '+e;a.append(d);main.append(a)}}
q.oninput=show;show()</script></html>""").encode()


def chunks(rows, limit):
    part = []
    size = 0
    for row in rows:
        if part and size + row["size"] > limit:
            yield part
            part, size = [], 0
        part.append(row)
        size += row["size"]
    if part:
        yield part


def pack(root, plan, out, part_mib):
    data = read_json(plain(plan))
    root = match(root, data)
    out = plain(out, new=True)
    separate(root, out)
    require(part_mib > 0, "分割サイズは正の整数で指定してください")
    unique = {}
    for row in data["rows"]:
        path = unchanged(root, row)
        if row["keep"] and path.suffix.lower() in {".json", ".md", ".txt", ".csv", ".ass", ".vtt", ".srt"}:
            check_text(path)
        require(sha256(path) == row["sha256"], f"内容が変わりました {path}")
        unique.setdefault(row["sha256"], row)
    out.mkdir()
    parts, locations = {}, {}
    for i, group in enumerate(chunks(unique.values(), part_mib * 1024**2), 1):
        name = f"part-{i:05d}.zip"
        part = out / name
        with zipfile.ZipFile(part, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for row in group:
                key = row["sha256"]
                locations[key] = name
                with unchanged(root, row).open("rb") as src, z.open("objects/" + key, "w", force_zip64=True) as dest:
                    shutil.copyfileobj(src, dest, 1024**2)
                unchanged(root, row)
        parts[name] = {"size": part.stat().st_size, "sha256": sha256(part)}
    manifest = {"format": "orpheus-archive/1", "plan": data, "parts": parts, "locations": locations}
    inspect_parts(out, records(manifest), parts)
    with (out / FINDER).open("xb") as f:
        f.write(finder(manifest))
    with (out / INDEX).open("xb") as f:
        f.write(encode(manifest))
    return {**summary(data), "archive": str(out), "parts": len(parts), "index_sha256": digest(manifest)}


def load(folder):
    folder = plain(folder, directory=True)
    data = read_json(plain(folder / INDEX))
    require(data["format"] == "orpheus-archive/1", "未対応の退避形式です")
    check_plan(data["plan"])
    require(set(data["locations"]) == {r["sha256"] for r in data["plan"]["rows"]}
            and set(data["locations"].values()) == set(data["parts"]), "割当の欠落または余分な ZIP があります")
    for name in data["parts"]:
        require(re.fullmatch(r"part-[0-9]{5,}\.zip", name), "不正な ZIP 名です")
    return data


def legacy(file):
    """Read the previous Japanese restore CSV without granting any cleanup authority."""
    rows = []
    parts = {}
    with plain(file).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = relative(row["Driveのファイル"])
            require("/" not in name and name.endswith(".zip"), "ZIP名が不正です")
            part = {"sha256": row["ZIPのSHA-256"]}
            require(parts.setdefault(name, part) == part, "ZIP 照合値が一致しません")
            rows.append({"path": relative(row["元の相対パス"]), "size": int(row["サイズ B"]),
                         "zip": name, "entry": relative(row["ZIP内の相対パス"]),
                         "sha256": row["元ファイルのSHA-256"], "keep": row["保存状態"] == "手元にも保持"})
    require(rows and len({str(r["path"]).casefold() for r in rows}) == len(rows), "空または重複した復元一覧です")
    return rows, parts


def inspect_parts(folder, rows, parts, *, output=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row["zip"]].append(row)
    for name in groups:
        path = plain(folder / name)
        meta = parts[name]
        require(("size" not in meta or path.stat().st_size == meta["size"]) and sha256(path) == meta["sha256"],
                f"ZIP の照合に失敗しました {name}")
    if output is not None:
        output.mkdir(parents=True)
    for name, group in groups.items():
        with zipfile.ZipFile(plain(folder / name)) as z:
            require(len(set(z.namelist())) == len(z.infolist()), "ZIP に同名の項目があります")
            verified = set()
            for row in group:
                descriptor = (row["entry"], row["size"], row["sha256"])
                if output is None and descriptor in verified:
                    continue
                info = z.getinfo(row["entry"])
                require(not info.is_dir() and info.file_size == row["size"], "ZIP 内のサイズが違います")
                with z.open(info) as src:
                    if output is None:
                        hasher = hashlib.sha256()
                        for chunk in iter(lambda: src.read(1024**2), b""):
                            hasher.update(chunk)
                        actual = hasher.hexdigest()
                    else:
                        target = plain(output / relative(row["path"]), new=True)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with plain(target, new=True).open("xb") as dest:
                            shutil.copyfileobj(src, dest, 1024**2)
                        actual = sha256(target)
                require(actual == row["sha256"], f"ファイルの照合に失敗しました {row['path']}")
                verified.add(descriptor)


def verify(folder, data):
    require(plain(folder / FINDER).read_bytes() == finder(data), "検索ページの内容が一致しません")
    require(sha256(plain(folder / INDEX)) == digest(data), "索引の内容が変わりました")
    inspect_parts(folder, records(data), data["parts"])
    return {**summary(data["plan"]), "verified": True, "parts": len(data["parts"])}


def select(folder, *, legacy_csv=None, path=None, query="", out=None):
    folder = plain(folder, directory=True)
    if legacy_csv is not None:
        rows, parts = legacy(legacy_csv)
    else:
        data = load(folder)
        rows, parts = records(data), data["parts"]
    if path:
        prefix = relative(path.rstrip("/"))
        rows = [r for r in rows if r["path"] == prefix or r["path"].startswith(prefix + "/")]
    if query:
        rows = [r for r in rows if query.casefold() in str(r["path"]).casefold()]
    result = {"files": len(rows), "bytes": sum(r["size"] for r in rows),
              "parts": sorted({r["zip"] for r in rows})}
    if out is None:
        return {**result, "matches": rows[:100], "truncated": len(rows) > 100}
    require(rows, "復元対象がありません")
    out = plain(out, new=True)
    separate(folder, out)
    inspect_parts(folder, rows, parts, output=out)
    return {**result, "restored": str(out), "verified": True}
