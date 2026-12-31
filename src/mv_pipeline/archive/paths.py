"""Conservative, opt-in selection shared by planning, packing and release."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
from collections import Counter
from pathlib import Path

from ..io import PipelineError, sha256
from ..validate import require

GENERATED = set("qa check checks test tests temp tmp trial trials render renders frames preview previews "
                "draft drafts probe proofs scratch cache intermediate intermediates".split())
PROTECTED = set("input inputs original originals assets source sources raw master masters projects "
                "outputs models reference references ledger backups backup final release publish "
                "production kit node_modules site-packages venv dist secrets credentials".split())
MEDIA = set(".mp4 .mov .mkv .avi .webm .jpg .jpeg .png .webp .gif .wav .flac .mp3 .ogg .m4a".split())
TEXT = {".md", ".json", ".txt", ".csv", ".srt", ".vtt", ".ass"}
SECRET = re.compile(r"(?i)credential|(?:^|[_.-])(?:auth|secret|token|password|id_rsa|private|oauth|api[_-]?key)s?(?:[_.-]|$)")
RESERVED = re.compile(r"(?i)^(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\.|$)")


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def relative(name):
    require(isinstance(name, str) and name and not re.search(r'[:\\*?"<>|\x00-\x1f]', name),
            "安全な相対パスを指定してください")
    for part in name.split("/"):
        require(part.rstrip(" .") == part and part and not RESERVED.match(part), f"無効なパスです {name}")
    return name


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def plain(path, *, directory=False, new=False, removing=False):
    """Reject aliases before resolving the input, including missing link destinations."""
    path = Path(path).absolute()
    require(".." not in path.parts, "親フォルダーを経由せず指定してください")
    for parent in reversed(path.parents):
        if parent == Path(parent.anchor):
            continue
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        require(stat.S_ISDIR(info.st_mode) and not linked(info), f"リンク経由のアクセスはできません {parent}")
    if new:
        require(not os.path.lexists(path), f"既存の保存先です {path}")
    else:
        info = path.lstat()
        # Drive for desktop reports zero links for streamed files. Never unlink those.
        links_ok = info.st_nlink == 1 or (not removing and info.st_nlink == 0)
        ok = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and links_ok
        require(not linked(info) and ok, f"通常のファイルまたはフォルダーが必要です {path}")
    return path


def separate(a, b):
    require(not (a.is_relative_to(b) or b.is_relative_to(a)), "作業元と保存先を分けてください")


def identity(info):
    return f"{info.st_dev}:{info.st_ino}"


def scope_ok(name):
    parts = relative(name).lower().split("/")
    return all(not protected(p) and p not in {"work", "workspace"} for p in parts[1:]) and not protected(parts[0])


def protected(part):
    return (part in PROTECTED or part.startswith((".", "_", "backup-", "test-backup", "sim-backup"))
            or "renderkit" in part or SECRET.search(part) is not None)


def allowed(name, retain):
    return not any(protected(part.lower()) and not (retain and part.lower() in
                   {"outputs", "assets", "inputs", "input", "final"}) for part in name.split("/"))


def candidate(name, scopes):
    parts = relative(name).lower().split("/")
    return (any(name.startswith(s + "/") for s in scopes)
            and not any(protected(p) for p in parts)
            and GENERATED.intersection(parts[:-1])
            and Path(name).suffix.lower() in MEDIA
            and not re.match(r"(?i)^(original|master|source|input|final|keep|cover|thumbnail)(?:[_.-]|$)", parts[-1]))


def managed(folder):
    return any(os.path.lexists(folder / p) for p in (".git", "pyvenv.cfg", "pyproject.toml", "package.json"))


def owner(root):
    root = plain(root, directory=True)
    require(root.parent != root and root != Path.home() and not any(managed(p) for p in (root, *root.parents)),
            "ドライブ全体、ホーム、Git・実行環境は対象外です")
    return root


def unchanged(root, row):
    path = root / relative(row["path"])
    plain(path, removing=True)
    info = path.lstat()
    require((identity(info), info.st_size, info.st_mtime_ns) == (row["id"], row["size"], row["mtime_ns"]),
            f"計画後に変更されています {row['path']}")
    for folder in path.parents:
        require(not managed(folder), f"管理領域を検出しました {folder}")
        if folder == root:
            break
    return path


def check_text(path):
    require(path.stat().st_size <= 16 * 1024**2, f"テキストが大きすぎます {path.name}")
    data = path.read_text(encoding="utf-8-sig")
    require(not re.search(r"(?i)api[_-]?key|access[_-]?token|client_secret|password|private key|"
                          r"authorization\s*:|AIza[\w-]{30}|gh[pousr]_\w{25}|github_pat_|sk-[\w-]{25}", data),
            f"認証情報の可能性があります {path.name}")


def covered(name, prefixes):
    key = name.casefold()
    return any(key == p.casefold() or key.startswith(p.casefold() + "/") for p in prefixes)


def plan(root, scopes, keep, protect, hours, out):
    root = owner(root)
    out = plain(out, new=True)
    separate(root, out)
    require(0 <= hours <= 876000 and (scopes or keep), "対象と経過時間を確認してください")
    scopes = sorted(set(relative(p) for p in scopes))
    keep = sorted(set(relative(p) for p in keep))
    protect = sorted(set(relative(p) for p in protect))
    require(all(scope_ok(p) for p in scopes), "保護対象を整理範囲には指定できません")
    cutoff = time.time_ns() - hours * 3600 * 10**9
    skipped: Counter[str] = Counter()
    rows = {}

    def visit(name, retain):
        path = root / name
        if covered(name, protect) or (not retain and covered(name, keep)):
            skipped["protected"] += 1
            return
        if not allowed(name, retain):
            skipped["protected"] += 1
            return
        st = path.lstat()
        if linked(st):
            skipped["link"] += 1
        elif stat.S_ISDIR(st.st_mode):
            if managed(path):
                skipped["managed"] += 1
                return
            for child in sorted(path.iterdir()):
                visit(relative(name + "/" + child.name), retain)
        elif not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            skipped["special_or_shared"] += 1
        elif not retain and (not candidate(name, scopes) or st.st_mtime_ns > cutoff):
            skipped["outside_policy_or_recent"] += 1
        elif retain and path.suffix.lower() not in MEDIA | TEXT:
            skipped["unsupported"] += 1
        else:
            if path.suffix.lower() in TEXT:
                check_text(path)
            row = {"path": name, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                   "id": identity(st), "keep": retain}
            row["sha256"] = sha256(unchanged(root, row))
            unchanged(root, row)
            rows[name] = row

    for retain, names in ((False, scopes), (True, keep)):
        for name in names:
            path = root / name
            plain(path, directory=path.is_dir())
            if not retain:
                require(path.is_dir(), "整理対象にはフォルダーを指定してください")
            visit(name, retain)
    data = {"format": "orpheus-plan/1", "root_id": identity(root.stat()), "scopes": scopes,
            "keep": keep, "protect": protect, "cutoff_ns": cutoff, "rows": [rows[p] for p in sorted(rows)]}
    if data["rows"]:
        check_plan(data)
    with out.open("xb") as f:
        f.write(encode(data))
    return {**summary(data), "skipped": dict(skipped), "plan": str(out)}


def summary(data):
    files = data["rows"]
    release = [r for r in files if not r["keep"]]
    sizes = {r["sha256"]: r["size"] for r in files}
    return {"files": len(files), "unique": len(sizes), "unique_bytes": sum(sizes.values()),
            "release_files": len(release), "release_bytes": sum(r["size"] for r in release),
            "plan_sha256": digest(data)}


def check_plan(data):
    require(data["format"] == "orpheus-plan/1" and data["rows"], "計画が空か未対応です")
    require(all(scope_ok(p) for p in data["scopes"]), "整理範囲が不正です")
    seen = set()
    sizes = {}
    for row in data["rows"]:
        p = relative(row["path"])
        key = row["sha256"]
        require(p.casefold() not in seen and type(row["keep"]) is bool and type(row["size"]) is int
                and row["size"] >= 0 and re.fullmatch("[0-9a-f]{64}", key)
                and sizes.setdefault(key, row["size"]) == row["size"], f"不正な計画項目です {p}")
        seen.add(p.casefold())
        require(not covered(p, data["protect"]), "保護対象です")
        pinned = covered(p, data["keep"])
        if row["keep"]:
            require(pinned and allowed(p, True) and Path(p).suffix.lower() in MEDIA | TEXT, "保全対象が違います")
        else:
            require(not pinned and candidate(p, data["scopes"]) and row["mtime_ns"] <= data["cutoff_ns"],
                    f"整理対象外です {p}")


def match(root, data):
    root = owner(root)
    check_plan(data)
    if identity(root.stat()) != data["root_id"]:
        raise PipelineError("計画と異なる作業元です")
    return root
