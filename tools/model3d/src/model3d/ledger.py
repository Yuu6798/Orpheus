"""作り直しの台帳（docs/model3d/passes.md の「作り直した物が前と同じかを照らす」）。

フォルダーのファイルを 1 つずつ控え、あとで作り直した物が同じかを答える。npz は配列ごと、PNG は画素で控えるので、
圧縮のしかたが変わっても中身が同じなら同じになり、違うときは配列の名前が分かる。ほかのファイルはバイトで比べる。
"""
import hashlib
from pathlib import Path, PurePosixPath

import numpy as np

from .io import ToolError, sha256

LEDGER = "model3d-ledger/0.1"
KINDS = ("arrays", "pixels", "bytes", "size")


def _type(dtype):
    """型の控え。欄のある型は、欄の名前と型まで書く（dtype.str だけだと `|V8` のように、1 件の大きさしか残らない）。"""
    return dtype.str if dtype.names is None else repr(np.lib.format.dtype_to_descr(dtype))


def _row(array):
    data = np.ascontiguousarray(array)
    return {"dtype": _type(array.dtype), "shape": list(array.shape), "sha256": hashlib.sha256(data.tobytes()).hexdigest()}


def _arrays(path):
    """npz の {名前: 配列}。配列でない中身（説明の文など）は、型の無いバイトの列（|V1）にする。オブジェクト入り・同じ名前が 2 つある物・壊れた物は
    None（バイトで控える）。"""
    try:
        with np.load(path, allow_pickle=False) as data:
            found = {name: data[name] for name in sorted(data.files)}
            twice = len(found) < len(data.files)
        return None if twice else {name: np.frombuffer(value, "V1") if isinstance(value, bytes) else value for name, value in found.items()}
    except Exception:                       # 壊れ方で OSError・EOFError・BadZipFile・zlib.error・RuntimeError などが出る
        return None


def _pixels(path):
    """PNG の画素。読むと違いが消える絵（8 ビットに丸められる 16 ビットの色の絵、8 ビットのほかでは透ける色が当たらない、透ける色を決めた灰色の絵、
    1 コマ目しか読まれない動く PNG）と、読めない物は None（バイトで控える）。"""
    from PIL import Image

    from .checkpoint import _deep
    try:
        with Image.open(path) as image:
            clear = "transparency" in image.info
            grey = image.mode in ("1", "L") or image.mode.startswith("I")
            if getattr(image, "n_frames", 1) > 1 or (clear if grey else _deep(image)):
                return None
            keep = "RGBA" if clear or image.mode in ("P", "PA") else None
            return np.asarray(image.convert(keep) if keep else image).copy()
    except Exception:                       # 壊れ方で OSError・SyntaxError などが出る
        return None


def _content(path):
    """(控え方, 中身)。中身は {名前: 配列}・画素・None。"""
    suffix = path.suffix.lower()
    if suffix == ".npz" and (arrays := _arrays(path)) is not None:
        return "arrays", arrays
    if suffix == ".png" and (pixels := _pixels(path)) is not None:
        return "pixels", pixels
    return "bytes", None


def describe(path, size_only=False):
    """ファイル 1 つの控え。"""
    size = path.stat().st_size
    if size_only:
        return {"kind": "size", "bytes": size}
    kind, content = _content(path)
    if kind == "arrays":
        return {"kind": kind, "bytes": size, "arrays": {name: _row(array) for name, array in content.items()}}
    return {"kind": kind, "bytes": size, **(_row(content) if kind == "pixels" else {"sha256": sha256(path)})}


def check_patterns(value, where):
    """folder の中だけを指す glob の並びを確かめる。"""
    if not isinstance(value, list) or not value:
        raise ToolError(f"{where} は folder から見たファイルの書き方（例 parts/*.npz）の並びにしてください: {value!r}")
    for pattern in value:
        if (not isinstance(pattern, str) or not pattern or "\\" in pattern or ":" in pattern or PurePosixPath(pattern).is_absolute()
                or ".." in PurePosixPath(pattern).parts):
            raise ToolError(f"{where} は folder の中を / 区切りの相対で書いてください（.. と絶対パスは使えません）: {pattern!r}")
    return value


def _found(folder, patterns):
    """glob に当たるファイルの相対の名前（並びは名前の順）。"""
    return sorted({path.relative_to(folder).as_posix() for pattern in patterns for path in folder.glob(pattern) if path.is_file()})


def collect(folder, groups, skip=(), size_only=()):
    """folder の控え {まとまり: {ファイル: 控え}}。"""
    folder = Path(folder)
    left_out, sizes = set(_found(folder, skip)), set(_found(folder, size_only))
    return {group: {name: describe(folder / name, name in sizes) for name in _found(folder, patterns) if name not in left_out}
            for group, patterns in groups.items()}


def check_ledger(data):
    """読んだ台帳の形を確かめて返す。"""
    if not isinstance(data, dict) or data.get("schema_version") != LEDGER:
        raise ToolError(f"入力 ledger は check.rebuild が書いた台帳（{LEDGER}）にしてください")
    groups, files = data.get("groups"), data.get("files")
    good = isinstance(groups, dict) and isinstance(files, dict) and groups and set(groups) == set(files)
    good = good and all(isinstance(rows, dict) and all(isinstance(row, dict) and row.get("kind") in KINDS for row in rows.values()) for rows in files.values())
    if not good:
        raise ToolError("台帳の groups と files が読めません（check.rebuild が書いたままのファイルを渡してください）")
    for group, patterns in groups.items():
        check_patterns(patterns, f"台帳の groups.{group}")
    for key in ("skip", "size_only"):
        if data.get(key):
            check_patterns(data[key], f"台帳の {key}")
    return data


def _numbers(old, new):
    """数の配列どうしの、違う所と、そこの差。どちらも丸めずに比べる: 整数と小数は Python の数にそろえ（小数に直すと、2 の 53 乗を超える整数の違いが
    消える）、整数どうしの差は桁あふれしない型で引く。"""
    whole = [array.dtype.kind in "iub" for array in (old, new)]
    if any(whole) and not all(whole):
        old, new = old.astype(object), new.astype(object)
    changed = ((old != new) & ~((old != old) & (new != new))).astype(bool)                       # NaN どうしは同じとみなす
    a, b = old[changed], new[changed]
    if all(whole):
        wide = np.int64 if max(old.dtype.itemsize, new.dtype.itemsize) <= 4 else object
        a, b = a.astype(wide), b.astype(wide)
    return changed, np.abs(a - b)


def gap(old, new):
    """2 つの配列の違い: 大きさ・型の違い、違う値の数、差のいちばん大きい所（数でない物は数だけ）。"""
    if old.shape != new.shape:
        return {"shape": [list(old.shape), list(new.shape)]}
    kinds = {"dtype": [_type(old.dtype), _type(new.dtype)]} if old.dtype != new.dtype else {}
    if kinds and (old.dtype.names or new.dtype.names):                                          # 欄の違う型どうしは、値を比べられない
        return {**kinds, "changed": int(old.size), "values": int(old.size)}
    if old.dtype.kind not in "fiub" or new.dtype.kind not in "fiub":
        return {**kinds, "changed": int((old != new).sum()), "values": int(old.size)}
    changed, distance = _numbers(old, new)
    finite = len(distance) and np.isfinite(distance.astype(np.float64)).all()
    return {**kinds, "changed": int(changed.sum()), "values": int(old.size), "largest": float(distance.max()) if finite else None}


def _alike(one, other):
    """2 つの控えの中身が同じか（ファイルの大きさは、圧縮のしかたで変わるので見ない）。"""
    return {k: v for k, v in one.items() if k != "bytes"} == {k: v for k, v in other.items() if k != "bytes"}


def _apart(name, old, new, folder, original):
    """違うファイル 1 つの説明。original（控えたときのファイルのあるフォルダー）に、台帳と同じ中身のファイルがあれば、どれだけ違うかも。"""
    row = {"file": name, "kind": new["kind"], "bytes": [old.get("bytes"), new["bytes"]]}
    names = None
    if old["kind"] == new["kind"] == "arrays":
        before, after = old.get("arrays") or {}, new["arrays"]
        names = [key for key in sorted(before) if key in after and before[key] != after[key]]
        row.update(changed=names, removed=sorted(set(before) - set(after)), added=sorted(set(after) - set(before)))
    elif old["kind"] == new["kind"] == "pixels":
        row["shape"] = [old.get("shape"), new["shape"]]
    if original is not None and (Path(original) / name).is_file() and _alike(describe(Path(original) / name), old):
        first, second = _content(Path(original) / name), _content(Path(folder) / name)
        if first[0] == second[0] == "arrays":
            row["difference"] = {key: gap(first[1][key], second[1][key]) for key in names or () if key in first[1]}
        elif first[0] == second[0] == "pixels":
            row["difference"] = gap(first[1], second[1])
    return row


def compare(ledger, folder, original=None):
    """台帳と folder を照らした表 {まとまり: 行}。"""
    now = collect(folder, ledger["groups"], ledger.get("skip") or (), ledger.get("size_only") or ())
    out = {}
    for group, old in ledger["files"].items():
        new = now[group]
        judged = {name: row for name, row in old.items() if row["kind"] != "size"}
        apart = [_apart(name, row, new[name], folder, original) for name, row in judged.items() if name in new and not _alike(row, new[name])]
        missing = [name for name in old if name not in new]
        out[group] = {"files": len(judged), "same": len(judged) - len(apart) - sum(name in judged for name in missing),
                      "arrays": sum(len(row.get("arrays") or ()) for row in judged.values()), "different": apart, "missing": missing,
                      "extra": [name for name in new if name not in old],
                      "size_only": {name: [row.get("bytes"), new[name]["bytes"] if name in new else None] for name, row in old.items() if row["kind"] == "size"}}
    return out


def failures(groups, limit=20):
    """違い・不足を 1 行ずつの言葉に（limit 行まで。残りの数は最後の行に）。"""
    lines = []
    for group, row in groups.items():
        lines += [f"{group}: {name} がありません" for name in row["missing"]]
        for item in row["different"]:
            names = [*item.get("changed", ()), *(f"{key}（消えた）" for key in item.get("removed", ())), *(f"{key}（増えた）" for key in item.get("added", ()))]
            lines.append(f"{group}: {item['file']} が違います" + (f"（配列 {'・'.join(names[:6])}{' ほか' if len(names) > 6 else ''}）" if names else ""))
    return lines[:limit] + ([f"ほかに {len(lines) - limit} 件"] if len(lines) > limit else [])
