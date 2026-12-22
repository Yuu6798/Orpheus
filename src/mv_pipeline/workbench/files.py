"""ワークベンチが触れてよい場所。許したフォルダーの外は、読むことも名前を確かめることもしない。"""

import os
import re
from pathlib import Path

from ..io import RecoveryError
from ..validate import require

MEDIA = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".aac": "audio/aac", ".flac": "audio/flac", ".ogg": "audio/ogg",
         ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
         ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
SKIP = {"node_modules", "__pycache__", "frames", "fx_runs", "overlay_runs", "work"}
DEPTH, MOST = 5, 20000
_KINDS = (("cue-editor", '<script id="model" type="application/json">'), ("song-review", '<script type="application/json" id="project">'),
          ("story-kanji", 'id="quote-check"'), ("story-review", 'id="payload"'), ("terpsichore-comparison", 'id="landmark-coordinates"'),
          ("terpsichore-viewer", "const take="))


def outside(text):
    return RecoveryError(f"許したフォルダーの外です: {text}", code="PERMISSION_DENIED")


def page_kind(path):
    """画面の種類。Orpheus の画面でなければ other。先頭の決まりの部分だけで見分け、中の利用者の文字は見ない。"""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None, path.name
    title = re.search(r"<title>([^<]{1,120})</title>", text[:4000])
    kind = next((name for name, mark in _KINDS if mark in text), "other")
    return kind, title[1] if title else path.name


class Folders:
    """0/部分の道 の形で場所を表す。先頭の番号は許したフォルダー。"""

    def __init__(self, paths):
        self.roots = []
        for path in paths:
            found = Path(path).expanduser().resolve()
            require(found.is_dir(), f"フォルダーがありません: {path}")
            if found not in self.roots:
                self.roots.append(found)
        require(self.roots, "作業するフォルダーを 1 つ以上指定してください")

    def find(self, text, *, missing=False):
        """番号つきの道か絶対パスを、リンクを解いてから照合する。missing なら、これから作る場所でもよい。"""
        if not isinstance(text, str) or not text.strip() or "\0" in text or len(text) > 4096:
            raise outside("（空の場所）")
        text = text.strip().strip('"')
        index, _, rest = text.replace("\\", "/").partition("/")
        if index.isdecimal() and int(index) < len(self.roots):
            require(":" not in rest, f"この名前は使えません: {rest}")
            path = self.roots[int(index)] / rest if rest else self.roots[int(index)]
        else:
            path = self.roots[0] / text
        real = self._real(path, text)
        if not missing and not real.exists():
            raise RecoveryError(f"見つかりません: {self.name(real)}", code="FILE_NOT_FOUND")
        return real

    def _real(self, path, text):
        # 別の機械の共有は、リンクを解くだけでも通信が起きるので、先に断る
        if path.drive.startswith("\\\\") and path.drive.casefold() not in {root.drive.casefold() for root in self.roots}:
            raise outside(text)
        require(os.name != "nt" or ":" not in str(path).removeprefix(path.drive), f"この名前は使えません: {text}")
        try:
            real = path.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise outside(text) from exc
        if not any(real.is_relative_to(root) for root in self.roots):
            raise outside(text)
        return real

    def hold(self, text):
        """CLI と同じく作業の場所から読んだとき、許したフォルダーの中に収まるか。番号つきの道とは読まない。"""
        return self._real(self.roots[0] / text, text)

    def name(self, path):
        """画面と通信に使う、番号つきの道。"""
        real = Path(path).resolve()
        for index, root in enumerate(self.roots):
            if real.is_relative_to(root):
                rest = real.relative_to(root).as_posix()
                return f"{index}/{rest}" if rest != "." else str(index)
        raise outside(path)

    def list(self, text):
        """1 つのフォルダーの中身。隠しファイルは出さない。"""
        folder = self.find(text)
        require(folder.is_dir(), "フォルダーを選んでください")
        rows = []
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name.startswith(".") or len(rows) >= 2000:
                    continue
                try:
                    real = Path(entry.path).resolve()
                    if any(real.is_relative_to(root) for root in self.roots):
                        rows.append({"name": entry.name, "path": self.name(real), "folder": entry.is_dir()})
                except (OSError, RuntimeError):
                    continue
        rows.sort(key=lambda row: (not row["folder"], row["name"].casefold()))
        parent = folder.parent
        return {"path": self.name(folder), "entries": rows,
                "parent": self.name(parent) if folder not in self.roots and any(parent.is_relative_to(r) for r in self.roots) else None}

    def screens(self, most=200):
        """見つかった画面を新しい順に。深い所と、コマの連番の置き場は見ない。"""
        found, seen = [], 0
        for root in self.roots:
            stack = [(root, 0)]
            while stack and seen < MOST:
                folder, depth = stack.pop()
                try:
                    entries = list(os.scandir(folder))
                except OSError:
                    continue
                for entry in entries:
                    seen += 1
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if depth < DEPTH and entry.name not in SKIP:
                            stack.append((Path(entry.path), depth + 1))
                    elif entry.name.lower().endswith(".html"):
                        found.append((entry.stat().st_mtime, Path(entry.path)))
        found.sort(key=lambda row: row[0], reverse=True)
        rows = []
        for modified, path in found[:most]:
            kind, title = page_kind(path)
            if kind:
                rows.append({"path": self.name(path), "kind": kind, "title": title, "modified": modified})
        return {"screens": rows, "limited": seen >= MOST or len(found) > most}
