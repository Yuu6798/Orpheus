"""Ledger format 2: per-event differences, resumable checkpoints and named branches.

An event stores the change from the revision it was proposed against. Every CHAIN steps it stores
the whole world, so reading any revision opens a bounded number of files. World fingerprints are
the same as in format 1, so boards pinned to a migrated ledger stay valid.
"""

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from ..io import PipelineError, atomic_json, safe_path, sha256
from ..runner import now
from ..validate import require
from .common import digest, ident, indexed, intact, integer, load, new_directory, seal, text
from .world import Ledger, blob_path

SCHEMA = "story-ledger/0.2"
MARKER = "ledger.json"
MAIN = "main"
CHAIN = 32
INTERVAL = 64
KEEP_CHECKPOINTS = 2
SECTIONS = ("entities", "rules", "assets")


def make_patch(before, after):
    """変わった項目だけ。並び順は、残した順の後ろに足した順と違うときだけ書く。"""
    patch: dict = {"set": {k: after[k] for k in after if k not in SECTIONS and before.get(k) != after[k]}}
    gone = [k for k in before if k not in SECTIONS and k not in after]
    require(not gone, "世界設定の必須の項目がありません")
    for name in SECTIONS:
        old, new = indexed(before.get(name, []), name), indexed(after[name], name)
        write = [item for key, item in new.items() if key not in old or digest(old[key]) != digest(item)]
        remove = [key for key in old if key not in new]
        row: dict = {}
        if write:
            row["write"] = write
        if remove:
            row["remove"] = remove
        natural = [k for k in old if k in new] + [i["id"] for i in write if i["id"] not in old]
        if natural != list(new):
            row["order"] = list(new)
        if row:
            patch[name] = row
    return patch


def apply_patch(before, patch):
    after = {**before, **patch["set"]}
    for name in SECTIONS:
        items = indexed(before.get(name, []), name)
        row = patch.get(name, {})
        for key in row.get("remove", []):
            require(key in items, f"差分の削除元がありません: {name}/{key}")
            del items[key]
        items.update(indexed(row.get("write", []), name))
        order = row.get("order", list(items))
        require(sorted(order) == sorted(items), f"差分の並び順が項目と一致しません: {name}")
        after[name] = [items[key] for key in order]
    return after


def _write(path, entry):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            json.dump(entry, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def is_compact(root):
    return (Path(root) / MARKER).is_file()


def create(root, origin=None):
    root = Path(root)
    require(not is_compact(root) and not (root / "events").exists(), f"台帳が既にあります: {root}")
    row = {"schema": SCHEMA, "created": now(), "chain": CHAIN, **({"origin": origin} if origin else {})}
    atomic_json(root / MARKER, seal(row))


class CompactLedger(Ledger):
    """Ledger と同じ読み方ができる。履歴の全件は log・entries を使ったときだけ読む。"""

    def __init__(self, root, *, resume=True, until=None):
        self.root = Path(root).resolve()
        self.marker = load(self.root / MARKER)
        require(self.marker.get("schema") == SCHEMA and intact(self.marker), "台帳の形式を確認してください")
        self.chain = integer(self.marker.get("chain"), "chain", 1)
        self.count, self._last = 0, None
        self._branches = {MAIN: 0}
        self.revisions, self.pending, self.boards = {}, {}, set()
        self._cache: dict = {}
        self._log = safe_path(self.root, "log")
        files = self._files()[:until]
        if resume:
            self._resume(files)
        for number in range(self.count + 1, len(files) + 1):
            self._apply(self._event(number, follow=True))

    def _files(self):
        names = sorted(p.name for p in self._log.glob("*.json")) if self._log.is_dir() else []
        require(names == [f"{n:09d}.json" for n in range(1, len(names) + 1)], "台帳の履歴が不連続です")
        return names

    @property
    def last_digest(self):
        return self._last

    @property
    def head(self):
        return self._branches[MAIN]

    @property
    def branches(self):
        return dict(self._branches)

    @property
    def entries(self):
        """形式 1 と同じ全件の一覧（世界設定を復元するので遅い）。"""
        rows = []
        for number in range(1, self.count + 1):
            row = self._event(number)
            rows.append({**row, "world": self._world_at(number)} if row["action"] == "propose" else row)
        return rows

    def _event(self, number, *, follow=False):
        entry = load(self._log / f"{number:09d}.json")
        require(
            entry.get("event") == number
            and intact(entry)
            and (not follow or entry.get("parent") == self._last),
            f"台帳の履歴が不連続です: {number:09d}.json",
        )
        return entry

    # State -------------------------------------------------------------

    def _state(self):
        return {
            "event": self.count,
            "last": self._last,
            "branches": self._branches,
            "revisions": [{"revision": k, **v} for k, v in self.revisions.items()],
            "pending": [{"event": k, **v} for k, v in self.pending.items()],
            "boards": sorted(self.boards),
        }

    def _resume(self, files):
        """壊れた・合わない控え点は使わず、一つ前か先頭から読み直す。"""
        for path in sorted((self.root / "checkpoints").glob("*.json"), reverse=True):
            try:
                row = load(path)
                if not intact(row) or not 0 < row["event"] <= len(files):
                    continue
                if self._event(row["event"])["digest"] != row["last"]:
                    continue
            except (PipelineError, OSError, KeyError):
                continue
            self.count, self._last = row["event"], row["last"]
            self._branches = row["branches"]
            self.revisions = {r["revision"]: {k: v for k, v in r.items() if k != "revision"} for r in row["revisions"]}
            self.pending = {r["event"]: {k: v for k, v in r.items() if k != "event"} for r in row["pending"]}
            self.boards = set(row["boards"])
            return

    def checkpoint(self):
        folder = self.root / "checkpoints"
        _write(folder / f"{self.count:09d}.json", seal(self._state()))
        for old in sorted(folder.glob("*.json"))[:-KEEP_CHECKPOINTS]:
            old.unlink()

    def _apply(self, entry):
        kind, number = entry["action"], entry["event"]
        branch = entry.get("branch", MAIN)
        if kind == "propose":
            row = {k: entry[k] for k in ("base", "depth", "world_sha256", "world_id")}
            self.pending[number] = {**row, "branch": branch, **({"merge": entry["merge"]} if "merge" in entry else {})}
        elif kind in ("accept", "reject"):
            require(entry["proposal"] in self.pending, f"台帳の判断に対応する提案がありません: {number}")
            row = self.pending.pop(entry["proposal"])
            if kind == "accept":
                parents = [row["base"]] if row["base"] else []
                other = row.get("merge", {}).get("revision")
                self._adopt(entry, branch, {**row, "event": entry["proposal"]}, parents + ([other] if other else []))
        elif kind == "restore":
            require(entry["from_revision"] in self.revisions, f"復元元の版がありません: {number}")
            self._adopt(entry, branch, self.revisions[entry["from_revision"]], [entry["base"]])
        elif kind == "branch":
            require(entry["from_revision"] in self.revisions, f"分岐元の版がありません: {number}")
            self._branches[branch] = entry["from_revision"]
        elif kind == "usage":
            self.boards.add(entry["board"])
        else:
            raise PipelineError(f"この版で読めない台帳の記録です: {kind}")
        self.count, self._last = number, entry["digest"]

    def _adopt(self, entry, branch, source, parents):
        require(entry["revision"] == len(self.revisions) + 1, f"台帳の版番号が不連続です: {entry['event']}")
        row = {k: source[k] for k in ("event", "depth", "world_sha256", "world_id")}
        self.revisions[entry["revision"]] = {**row, "parents": parents, "branch": branch}
        self._branches[branch] = entry["revision"]

    # Reads -------------------------------------------------------------

    def _world_at(self, event):
        chain = []
        cursor = event
        while cursor not in self._cache:
            entry = self._event(cursor)
            chain.append(entry)
            if "world" in entry:
                break
            require(entry["from_event"] < cursor and len(chain) <= self.chain, "台帳の差分の連鎖が不正です")
            cursor = entry["from_event"]
        world = self._cache.get(cursor)
        for entry in reversed(chain):
            world = entry["world"] if "world" in entry else apply_patch(world, entry["patch"])
            require(digest(world) == entry["world_sha256"], f"台帳の世界設定を復元できません: {entry['event']:09d}.json")
            self._cache[entry["event"]] = world
        while len(self._cache) > 4:
            self._cache.pop(next(iter(self._cache)))
        # Callers may edit a proposal before saving it elsewhere. Never share the cached object.
        return json.loads(json.dumps(world, ensure_ascii=False))

    def _row(self, revision):
        number = self.head if revision is None else integer(revision, "revision", 1)
        require(number in self.revisions, f"採用された世界設定の版がありません: {number}")
        return number, self.revisions[number]

    def world(self, revision=None):
        return self._world_at(self._row(revision)[1]["event"])

    def pin(self, revision=None):
        number, row = self._row(revision)
        return {"id": row["world_id"], "revision": number, "sha256": row["world_sha256"]}

    def proposal(self, event):
        require(1 <= event <= self.count, "提案番号が不正です")
        row = self._event(event)
        require(row["action"] == "propose", "指定したイベントは提案ではありません")
        return {**row, "world": self._world_at(event)}

    def recorded(self, board):
        return board in self.boards

    def log(self):
        for number in range(1, self.count + 1):
            row = self._event(number)
            yield {k: v for k, v in row.items() if k not in ("world", "patch")}

    def ancestor(self, a, b):
        """両方の版の祖先のうち、いちばん新しい版。"""

        def lineage(start):
            seen, stack = set(), [start]
            while stack:
                key = stack.pop()
                if key and key not in seen:
                    seen.add(key)
                    stack.extend(self.revisions[key]["parents"])
            return seen

        return max(lineage(a) & lineage(b), default=0)

    # Writes ------------------------------------------------------------

    def _payload(self, world, base):
        whole = {"world": world, "depth": 0}
        if not base:
            return whole
        row = self.revisions[base]
        if row["depth"] + 1 >= self.chain:
            return whole
        patch = make_patch(self._world_at(row["event"]), world)
        if len(json.dumps(patch)) * 2 > len(json.dumps(world)):
            return whole
        return {"patch": patch, "from_event": row["event"], "depth": row["depth"] + 1}

    def append(self, action, note, *, branch=MAIN, time=None, origin=None, **data):
        base = self.branch_head(branch) if action != "branch" else data["from_revision"]
        base = data.pop("base", base)
        if action == "propose":
            world = data.pop("world")
            data = {**self._payload(world, base), "world_sha256": digest(world), "world_id": world["id"], **data}
        elif action in ("accept", "restore"):
            data["revision"] = len(self.revisions) + 1
        entry = seal(
            {
                "event": self.count + 1,
                "time": time or now(),
                "action": action,
                "parent": self._last,
                "base": base,
                "note": text(note, "変更理由"),
                **({"branch": branch} if branch != MAIN else {}),
                **({"origin_digest": origin} if origin else {}),
                **data,
            }
        )
        path = safe_path(self.root, f"log/{entry['event']:09d}.json")
        require(not path.exists(), "台帳を読み直してください")
        _write(path, entry)
        self._apply(entry)
        if self.count % INTERVAL == 0:
            self.checkpoint()
        return {
            "event": entry["event"],
            "action": action,
            "digest": entry["digest"],
            "head": self.pin(self.branches[branch]) if self.branches[branch] else None,
            **({"branch": branch} if branch != MAIN else {}),
        }

    def branch(self, name, revision, note):
        ident(name, "分岐の名前")
        require(re.fullmatch(r"[\w.-]{1,60}", name) and name not in self.branches, f"分岐が既にあります: {name}")
        number, _ = self._row(revision)
        return self.append("branch", note, branch=name, from_revision=number)


def migrate(source, out):
    """形式 1 の全件を読み、新しいフォルダーに形式 2 で書き直す。元の台帳は変えない。"""
    require(not is_compact(source), "既に新しい形式の台帳です")
    old = Ledger(source)
    require(old.entries, f"台帳がありません: {source}")
    with new_directory(out) as tmp:
        create(tmp, {"schema": "story-ledger/0.1", "events": len(old.entries), "digest": old.last_digest})
        new = CompactLedger(tmp)
        for entry in old.entries:
            extra = {k: v for k, v in entry.items() if k not in ("event", "time", "action", "parent", "note", "digest")}
            new.append(entry["action"], entry["note"], time=entry["time"], origin=entry["digest"], **extra)
        blobs = sorted((old.root / "objects").glob("*")) if (old.root / "objects").is_dir() else []
        (tmp / "objects").mkdir(exist_ok=True)
        for path in blobs:
            if path.is_file() and re.fullmatch(r"[0-9a-f]{64}", path.name):
                shutil.copyfile(path, tmp / "objects" / path.name)
                require(sha256(tmp / "objects" / path.name) == path.name, f"保管素材が破損しています: {path.name}")
        new.checkpoint()
        check = CompactLedger(tmp, resume=False)
        require(
            check.head == old.head
            and list(check.pending) == list(old.pending)
            and all(check.pin(k) == old.pin(k) for k in old.revisions)
            and all(check.proposal(k)["world"] == row["world"] for k, row in old.pending.items()),
            "移した台帳の版・提案が元の台帳と一致しません",
        )
        size = sum(p.stat().st_size for p in (tmp / "log").glob("*.json"))
    before = sum(p.stat().st_size for p in (old.root / "events").glob("*.json"))
    return {"directory": str(out), "format": 2, "events": len(old.entries), "revisions": len(old.revisions),
            "head": old.pin() if old.head else None, "history_bytes": {"before": before, "after": size}}


def _objects(root, worlds):
    problems, seen = [], set()
    for world in worlds:
        for asset in world["assets"]:
            if asset["sha256"] in seen:
                continue
            seen.add(asset["sha256"])
            try:
                blob_path(root, asset)
            except (PipelineError, OSError) as exc:
                problems.append({"kind": "object", "asset": asset["id"], "sha256": asset["sha256"], "message": str(exc)})
    folder = Path(root) / "objects"
    stored = {p.name for p in folder.glob("*") if p.is_file()} if folder.is_dir() else set()
    return problems, len(seen), len(stored - seen)


def verify(root):
    """履歴を先頭から全部読み、鎖・世界設定の指紋・控え点・保管素材を確かめる。何も書き換えない。"""
    compact = is_compact(root)
    problems: list[dict] = []
    ledger: Ledger
    result = {"schema": "story-ledger-check/0.1", "format": 2 if compact else 1}
    try:
        ledger = CompactLedger(root, resume=False) if compact else Ledger(root)
    except (PipelineError, KeyError, TypeError) as exc:
        problems.append({"kind": "history", "message": str(exc)})
        return {**result, "ok": False, "problems": problems}
    worlds = {}
    rows = ledger.log() if compact else ledger.entries
    for row in rows:
        if row["action"] != "propose":
            continue
        try:
            world = ledger.proposal(row["event"])["world"]
        except PipelineError as exc:
            problems.append({"kind": "world", "event": row["event"], "message": str(exc)})
            continue
        worlds.update({digest(asset): asset for asset in world["assets"]})
    if isinstance(ledger, CompactLedger):
        for path in sorted((ledger.root / "checkpoints").glob("*.json")):
            problems.extend(_checkpoint_problem(ledger, path))
    broken, used, unused = _objects(root, [{"assets": list(worlds.values())}])
    problems.extend(broken)
    count = ledger.count if isinstance(ledger, CompactLedger) else len(ledger.entries)
    return {**result, "ok": not problems, "events": count, "revisions": len(ledger.revisions),
            "head": ledger.pin() if ledger.head else None, "objects": used, "unreferenced_objects": unused,
            **({"branches": dict(ledger.branches)} if compact else {}), "problems": problems}


def _checkpoint_problem(ledger, path):
    try:
        row = load(path)
        replay = CompactLedger(ledger.root, resume=False, until=integer(row.get("event"), "event", 1))
        if intact(row) and digest({k: v for k, v in row.items() if k != "digest"}) == digest(replay._state()):
            return []
    except (PipelineError, OSError, KeyError, TypeError) as exc:
        return [{"kind": "checkpoint", "file": path.name, "message": str(exc)}]
    return [{"kind": "checkpoint", "file": path.name, "message": "履歴から作り直した状態と違います"}]
