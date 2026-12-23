"""回収した出力の形式を、手元で調べる。途中で切れたファイルを見つけるためのもので、出来の良し悪しは見ない。"""

import ast
import json
import math
import re
import struct
import zipfile
from pathlib import Path

from .agent import JobError, require

JSON_LIMIT = 256 * 1024 * 1024
NPY_HEADER_LIMIT = 1024 * 1024


def boxes(stream, size):
    """MP4 の箱をたどり、最後がファイルの終わりと合うことまで見る。"""
    names, at = [], 0
    while at < size:
        stream.seek(at)
        head = stream.read(16)
        require(len(head) >= 8, "MP4 が途中で切れています")
        length, name = struct.unpack(">I4s", head[:8])
        if length == 1:
            require(len(head) == 16, "MP4 が途中で切れています")
            length = struct.unpack(">Q", head[8:])[0]
        elif length == 0:
            length = size - at
        require(length >= 8 and at + length <= size, "MP4 が途中で切れています")
        names.append(name)
        at += length
    return names


def item_size(descr):
    """npy の要素 1 つのバイト数。中身の長さが形から決まらない型（Python の物）なら None。"""
    if isinstance(descr, str):
        found = re.fullmatch(r"[<>|=]?(?:(\?)|O|([biufcmMSUV])(\d+)(?:\[[^\]]*\])?)", descr)
        if found is None:
            raise JobError("npy の型が読めません")
        if found[1]:
            return 1
        return None if found[2] is None else int(found[3]) * (4 if found[2] == "U" else 1)
    require(isinstance(descr, list) and all(isinstance(f, tuple) and len(f) in (2, 3) for f in descr), "npy の型が読めません")
    sizes = [(item_size(field[1]), field[2] if len(field) == 3 else ()) for field in descr]
    return None if any(size is None for size, _ in sizes) else sum(size * count_of(shape) for size, shape in sizes)


def count_of(shape):
    shape = (shape,) if type(shape) is int else shape
    require(isinstance(shape, tuple) and all(type(n) is int and n >= 0 for n in shape), "npy の形が読めません")
    return math.prod(shape)


def check_npy(stream, size):
    """見出しを読み、形と型から決まる長さの中身があることまで見る。値は読まない。"""
    head = stream.read(8)
    require(len(head) == 8 and head[:6] == b"\x93NUMPY" and head[6] in (1, 2, 3), "npy として読めないか、途中で切れています")
    width = 2 if head[6] == 1 else 4
    raw = stream.read(width)
    require(len(raw) == width, "npy が途中で切れています")
    length = int.from_bytes(raw, "little")
    require(length <= NPY_HEADER_LIMIT and 8 + width + length <= size, "npy が途中で切れています")
    try:
        header = ast.literal_eval(stream.read(length).decode("utf-8" if head[6] == 3 else "latin-1").strip())
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        header = None
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise JobError("npy の見出しが読めません")
    each, count, payload = item_size(header["descr"]), count_of(header["shape"]), size - 8 - width - length
    require(payload > 0 if each is None else payload >= each * count, "npy の中身が、見出しの形より短く切れています")


def check_format(path, kind):
    path = Path(path)
    size = path.stat().st_size
    if kind == "json":
        require(size <= JSON_LIMIT, "JSON が大きすぎます")
        try:
            json.loads(path.read_bytes().decode("utf-8-sig"))
        except (ValueError, RecursionError):
            require(False, "JSON として読めません")
        return
    if kind in ("zip", "npz"):
        try:
            with zipfile.ZipFile(path) as box:
                names = box.namelist()
                require(box.testzip() is None, f"{kind} の中身が壊れています")
                for info in box.infolist() if kind == "npz" else []:
                    require(info.filename.endswith(".npy"), "npz の中身が .npy ではありません")
                    with box.open(info) as stream:
                        check_npy(stream, info.file_size)
        except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError):
            require(False, f"{kind} として読めません")
        require(kind == "zip" or names, "npz の中身がありません")
        return
    with open(path, "rb") as stream:
        if kind == "npy":
            return check_npy(stream, size)
        head = stream.read(256)
        stream.seek(max(0, size - 64))
        tail = stream.read()
        good = {
            "png": lambda: head.startswith(b"\x89PNG\r\n\x1a\n") and tail.endswith(b"IEND\xaeB`\x82"),
            "jpeg": lambda: head.startswith(b"\xff\xd8\xff") and b"\xff\xd9" in tail,
            "gif": lambda: head[:6] in (b"GIF87a", b"GIF89a") and tail.endswith(b";"),
            "webp": lambda: head[:4] == b"RIFF" and head[8:12] == b"WEBP" and riff(head) <= size,
            "wav": lambda: head[:4] == b"RIFF" and head[8:12] == b"WAVE" and (riff(head) <= size or head[4:8] == b"\xff" * 4),
            "flac": lambda: head[:4] == b"fLaC",
            "ogg": lambda: head[:4] == b"OggS",
            "webm": lambda: head[:4] == b"\x1aE\xdf\xa3",
            "exr": lambda: head[:4] == b"v/1\x01",
            "glb": lambda: head[:4] == b"glTF" and len(head) >= 12 and struct.unpack("<I", head[8:12])[0] == size,
            "mp4": lambda: head[4:8] == b"ftyp" and b"moov" in boxes(stream, size),
        }[kind]()
    require(good, f"{kind} として読めないか、途中で切れています")


def riff(head):
    return struct.unpack("<I", head[4:8])[0] + 8


def rule_for(rules, name):
    for rule in rules:
        if name == rule["path"] or (rule["type"] == "dir" and name.startswith(rule["path"] + "/")):
            return rule
    return None


def check_outputs(contract, folder, rows):
    """相手の報告を信じず、回収した実物を契約と照らし直す。形式まで見たファイルの数を返す。"""
    from .agent import select_outputs
    _, extra, problems = select_outputs(contract["outputs"], folder, contract["limits"]["max_output_bytes"])
    require(not extra and not problems, "回収した出力が契約と違います: " + " / ".join([*problems, *extra][:10]))
    checked = 0
    for row in rows:
        kind = rule_for(contract["outputs"], row["path"])["format"]
        if kind:
            try:
                check_format(Path(folder) / row["path"], kind)
            except JobError as exc:
                raise JobError(f"{row['path']}: {exc}") from None
            checked += 1
    return checked
