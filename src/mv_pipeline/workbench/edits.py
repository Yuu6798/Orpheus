"""画面ごとの編集の控え。元のファイルは書き換えず、確かめを通った内容を番号つきの版として増やす。"""

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from ..io import PipelineError, RecoveryError, atomic_json, read_json
from ..validate import require
from .files import page_kind

SCHEMA = "orpheus-edits/0.1"
AUTOSAVES = 100
TARGETS = {"cue-editor": "cues.edited.json", "song-review": "timings.edited.json"}
SUFFIXES = {".json", ".csv", ".txt", ".srt", ".lrc"}
_DATA = {"cue-editor": r'<script id="model" type="application/json">(.*?)</script>',
         "song-review": r'<script type="application/json" id="project">(.*?)</script>'}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _strict(text):
    def refuse(value):
        raise ValueError(value)
    return json.loads(text, parse_constant=refuse)


def check(kind, state, model):
    """描画に渡せる内容か。だめなら理由を ValueError か PipelineError で返す。"""
    if kind == "cue-editor":
        from ..cli_commands.cue_editor import _check
        _check(state)
        require(len(state) == len(model["rows"]), "行の数が元の台本と違います")
        return
    if kind == "song-review":
        require(isinstance(state, dict) and state.get("audio_sha256") == model["audio_sha256"], "音源が元の画面と違います")
        rows = state.get("lyrics")
        require(isinstance(rows, list) and [r.get("id") if isinstance(r, dict) else None for r in rows] == [r["id"] for r in model["lyrics"]],
                "行の並びが元の時刻表と違います")
        last = 0
        for i, row in enumerate(rows, 1):
            start, end = row.get("start_s"), row.get("end_s")
            require(isinstance(row.get("text"), str) and row["text"].strip(), f"{i} 行目の本文が空です")
            require(all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)) and last <= start < end <= model["duration"] + 1e-6,
                    f"{i} 行目の時刻を確かめてください")
            last = end


class View:
    """1 回開いた画面。同じ画面を別に開き直すと、前の画面からの保存は断る。"""

    def __init__(self, page, folder, token):
        self.page, self.token = page, token
        self.kind, self.title = page_kind(page)
        text = page.read_text(encoding="utf-8")
        found = re.search(_DATA[self.kind], text, re.S) if self.kind in _DATA else None
        self.model = _strict(found[1]) if found else {}
        self.input = self.model.get("input") or _digest(text.encode())
        # 同じ場所に別の入力の画面を作り直したら、別の控えになる
        key = _digest(f"{page}\0{self.kind}\0{self.input}".encode())[:12]
        stem = re.sub(r"[^\w-]+", "-", page.parent.name)[:40] or "page"
        self.folder = Path(folder) / f"{stem}-{key}"
        self.live = self.closed = False
        self.revision = 0             # 受け取った自動保存の、いちばん新しい番号

    @property
    def index(self):
        path = self.folder / "index.json"
        data = read_json(path) if path.is_file() else None
        if data is None or data.get("schema_version") != SCHEMA:
            return {"schema_version": SCHEMA, "page": str(self.page), "kind": self.kind, "input": self.input, "next": 1, "versions": [],
                    "preview": {}}
        return data

    def _open(self):
        if self.closed:
            raise RecoveryError("この画面は別の所で開き直されています。ここでの変更は保存していません。開き直してから編集してください。",
                                code="OUTPUT_CONFLICT")

    def draft(self):
        path = self.folder / "draft.json"
        return read_json(path)["state"] if path.is_file() else None

    def _write(self, index):
        self.folder.mkdir(parents=True, exist_ok=True)
        atomic_json(self.folder / "index.json", index)

    def _last(self, rows):
        """いちばん新しい版と中身。後から書き換えられていたら、無いものとして扱う。"""
        path = self.folder / rows[-1]["file"] if rows else None
        data = path.read_bytes() if path and path.is_file() else None
        return (rows[-1], data) if data is not None and _digest(data) == rows[-1]["sha256"] else (None, None)

    def _add(self, name, data, how):
        index = self.index
        digest = _digest(data)
        rows = index["versions"]
        last, saved = self._last(rows)
        if last and saved == data:
            if how == "manual":
                last["how"] = how
                self._write(index)
            return last
        stem, suffix = Path(name).stem, Path(name).suffix
        self.folder.mkdir(parents=True, exist_ok=True)
        while True:
            row = {"number": index["next"], "file": f"{stem}.{index['next']:04d}{suffix}", "sha256": digest, "how": how,
                   "saved": datetime.now(timezone.utc).isoformat(timespec="seconds"), "used": False}
            index["next"] += 1
            try:
                with (self.folder / row["file"]).open("xb") as stream:
                    stream.write(data)
                break
            except FileExistsError:      # 記録に無いファイルも上書きしない
                continue
        rows.append(row)
        spare = [r for r in rows[:-1] if r["how"] == "auto" and not r["used"]]
        for old in spare[:max(0, len(spare) - AUTOSAVES)]:
            (self.folder / old["file"]).unlink(missing_ok=True)
            rows.remove(old)
        self._write(index)
        return row

    def edit(self, state, revision=None):
        """自動保存。途中の値で描けない内容も draft には残し、描ける内容だけを版にする。

        revision は画面が付ける通し番号。要求は並行に届くので、残した番号以下のもの（遅れて着いた古い内容や再送）では何も変えない。
        """
        self._open()
        if revision is not None and revision <= self.revision:
            return {"version": None, "note": ""}
        result = self._edit(state)
        self.revision = revision or self.revision      # 残せなかった番号は使わない
        return result

    def _edit(self, state):
        if state is None:                                    # 元の内容へ戻した
            (self.folder / "draft.json").unlink(missing_ok=True)
            return {"version": None, "note": ""}
        require(self.kind in TARGETS, "この画面は自動保存に対応していません")
        self.folder.mkdir(parents=True, exist_ok=True)
        atomic_json(self.folder / "draft.json", {"schema_version": SCHEMA, "input": self.input, "state": state})
        try:
            check(self.kind, state, self.model)
        except (ValueError, PipelineError) as exc:           # 途中の値。draft には残したので、保存の失敗ではない
            return {"version": None, "note": str(exc)}
        return {"version": self._keep(state), "note": ""}

    def _keep(self, state):
        last, saved = self._last(self.index["versions"])
        if last and last["file"].endswith(".json") and json.loads(saved) == state:
            return last                                      # 画面が書き出した保存と、数の書き方だけが違うことがある
        data = (json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        return self._add(TARGETS[self.kind], data, "auto")

    def current(self):
        """いま画面にある内容の版。元の内容へ戻した後は、元の内容を版にする。描けない途中の値なら、理由を出して止まる。"""
        self._open()
        if self.kind not in TARGETS:
            raise RecoveryError("この画面には短い試写がありません。", code="INVALID_INPUT")
        state = self.draft()
        if state is None:
            state = self.model["rows"] if self.kind == "cue-editor" else {key: self.model[key] for key in ("audio_sha256", "lyrics")}
        check(self.kind, state, self.model)
        return self._keep(state)

    def save(self, name, text):
        """保存ボタン。画面が書き出した内容をそのまま版にする。"""
        self._open()
        require(isinstance(name, str) and re.fullmatch(r"[\w][\w. -]{0,79}", name) and Path(name).suffix.lower() in SUFFIXES,
                "この名前では保存できません")
        require(isinstance(text, str), "保存する内容がありません")
        if name.lower().endswith(".json"):
            try:
                state = _strict(text)
            except ValueError as exc:
                raise ValueError("保存する JSON を読めません") from exc
            if self.kind in TARGETS:
                check(self.kind, state, self.model)
        return self._add(name, text.encode("utf-8"), "manual")

    def version(self, number):
        for row in self.index["versions"]:
            if row["number"] == number:
                path = self.folder / row["file"]
                require(path.is_file() and _digest(path.read_bytes()) == row["sha256"], f"版 {number} のファイルが、保存したときと違います")
                return path
        raise RecoveryError(f"版 {number} がありません", code="FILE_NOT_FOUND")

    def use(self, number, preview=None):
        """試写や書き出しに使った版は、自動保存の整理で消さない。"""
        path = self.version(number)
        index = self.index
        for row in index["versions"]:
            row["used"] = row["used"] or row["number"] == number
        if preview is not None:
            index["preview"] = preview
        self._write(index)
        return path
