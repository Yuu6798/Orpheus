"""Append-only local world ledger. No external identifiers are used as storage paths."""

import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

from PIL import Image

from ..io import PipelineError, atomic_json, safe_path, sha256
from ..runner import now, project_lock
from ..validate import require
from . import clips, depictions
from .common import (
    attributes,
    digest,
    fields,
    ident,
    indexed,
    intact,
    integer,
    load,
    new_directory,
    seal,
    strings,
    text,
)

ENTITIES = {"law", "character", "place", "ritual", "custom", "item", "faction", "thread", "event", "work", "state"}
ASSETS = {
    "image",
    "sheet",
    "costume",
    "palette",
    "expression",
    "model",
    "rig",
    "motion",
    "recipe",
    "clip",
    "depth",
    "normal",
    "mask",
    "plate",
    "reference",
}
IMAGE_TYPES = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


def closure(assets, roots, *, proofs=False):
    """Dependency order; report missing or cyclic assets at registration time."""
    ordered = []
    seen = set()
    active = set()
    for root in roots:
        stack = [(root, False)]
        while stack:
            key, done = stack.pop()
            if done:
                ordered.append(key)
                active.remove(key)
                seen.add(key)
            elif key not in seen:
                require(key in assets and key not in active, f"依存素材が未定義または循環しています: {key}")
                active.add(key)
                stack.append((key, True))
                links = assets[key].get("depends", [])
                if proofs:
                    links = [*links, *depictions.citations(assets[key])]
                stack.extend((child, False) for child in reversed(links))
    return ordered


def validate_world(world):
    fields(world, "id title source entities rules assets", "world")
    ident(world.get("id"))
    for k in ("title", "source"):
        text(world.get(k), k)
    entities = indexed(world.get("entities"), "entities")
    require(entities, "世界の項目を1件以上登録してください")
    for key, entry in entities.items():
        fields(entry, "id kind name source description status knowledge era", key)
        require(entry.get("kind") in sorted(ENTITIES), f"{key}: 項目種別を確認してください")
        for k in ("name", "source", "description"):
            text(entry.get(k), key + "." + k)
        if "era" in entry:
            text(entry["era"], key + ".era")
        require(entry.get("status") in ("confirmed", "open", "hypothesis"), f"{key}: 確定状態を確認してください")
        for known in strings(entry.get("knowledge", []), key + ".knowledge"):
            require(known in entities, f"{key}: 参照する知識が未登録です {known}")

    rules = indexed(world.get("rules"), "rules")
    constraints = {}
    for key, rule in rules.items():
        fields(rule, "id subject era field op value source", key)
        subject = ident(rule.get("subject"))
        require(
            subject in entities and entities[subject]["status"] == "confirmed",
            f"{key}: 対象は確定項目にしてください",
        )
        era = text(rule.get("era"), key + ".era")
        field = ident(rule.get("field"))
        text(rule.get("source"), key + ".source")
        require(rule.get("op") in ("is", "not"), f"{key}: opはisまたはnot")
        attributes({subject: {field: rule.get("value")}}, entities, key)
        peers = constraints.setdefault((subject, field), [])
        for other in peers:
            if era == other["era"] or "*" in (era, other["era"]):
                same = digest(rule["value"]) == digest(other["value"])
                both = rule["op"], other["op"]
                conflict = (both == ("is", "is") and not same) or (both[0] != both[1] and same)
                require(not conflict, f"規則が矛盾しています: {key}, {other['id']}")
        peers.append(rule)

    assets = indexed(world.get("assets"), "assets")
    for key, asset in assets.items():
        fields(asset, "id kind path source subjects eras features verified depends sha256 depictions media", key)
        require(asset.get("kind") in sorted(ASSETS), f"{key}: 素材種別を確認してください")
        text(asset.get("path"), key + ".path")
        text(asset.get("source"), key + ".source")
        subjects = strings(asset.get("subjects"), key + ".subjects")
        require(set(subjects) <= entities.keys(), f"{key}: 対象が未登録です")
        require(strings(asset.get("eras"), key + ".eras"), f"{key}: 有効時期を指定してください")
        require(type(asset.get("verified")) is bool, f"{key}: 特徴の確認状態を指定してください")
        attributes(asset.get("features", {}), subjects, key)
        strings(asset.get("depends", []), key + ".depends")
        if "media" in asset:
            clips.validate_media(asset, key)
    depictions.validate(assets)
    closure(assets, list(assets), proofs=True)


def _measure(root, asset, known, requested):
    """Attach or re-verify measured frame counts. A known fingerprint needs no second decode."""
    if asset["kind"] != "clip" or not clips.is_video(asset["path"]):
        require("media" not in asset, f"{asset['id']}: media は動画ファイル専用です")
        return
    given, recorded = asset.get("media"), known.get(asset["sha256"])
    if recorded is not None:
        require(given in (None, recorded), f"{asset['id']}: 動画の計測値が台帳の記録と異なります")
        asset["media"] = recorded
    elif requested or given is not None:
        actual = clips.measure(blob_path(root, asset), asset["id"])
        require(given in (None, actual), f"{asset['id']}: 動画の計測値が実際のファイルと異なります")
        asset["media"] = actual


def _store(root, base, asset):
    path = safe_path(base, asset["path"])
    require(path.is_file() and path.stat().st_size, f"素材が空または存在しません: {path}")
    if asset["kind"] in ("image", "depth", "normal", "mask", "plate"):
        try:
            with Image.open(path) as image:
                require(
                    image.format == IMAGE_TYPES.get(path.suffix.lower()), f"画像の形式を確認してください: {path}"
                )
                image.load()
        except (OSError, Image.DecompressionBombError) as e:
            raise PipelineError(f"画像を読めません: {path}") from e
    h = sha256(path)
    require(asset.get("sha256", h) == h, f"入力の素材指紋が異なります: {asset['id']}")
    blob = safe_path(root, f"objects/{h}")
    if not blob.exists():
        blob.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=blob.parent) as temp:
            copy = Path(temp) / "blob"
            shutil.copyfile(path, copy)
            require(sha256(copy) == h, f"保管中に素材が変わりました: {path.name}")
            os.replace(copy, blob)
    require(sha256(blob) == h, f"保管済み素材の破損: {h}")
    asset["sha256"] = h
    ext = PurePosixPath(asset["path"]).suffix.lower()
    require(not ext or (len(ext) <= 24 and ext[1:].isalnum()), f"拡張子を確認してください: {asset['id']}")
    asset["path"] = f"assets/{h}{ext}"


def blob_path(root, asset):
    path = safe_path(root, "objects/" + asset["sha256"])
    require(path.is_file() and sha256(path) == asset["sha256"], f"保管素材が不一致です: {asset['id']}")
    return path


def changes(before, after):
    def flat(world):
        data = {k: world.get(k) for k in ("id", "title", "source")}
        for k in ("entities", "assets", "rules"):
            data.update({f"{k}/{item['id']}": item for item in world.get(k, [])})
        return data

    a, b = flat(before), flat(after)
    return [
        {"key": k, "before": a.get(k), "after": b.get(k)}
        for k in sorted(a.keys() | b.keys())
        if digest(a.get(k)) != digest(b.get(k))
    ]


class Ledger:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.entries = []
        self.revisions = {}
        self.pending = {}
        self.head = 0
        log = safe_path(self.root, "events")
        for path in sorted(log.glob("*.json")):
            entry = load(path)
            no = len(self.entries) + 1
            require(
                path.name == f"{no:09d}.json"
                and entry.get("event") == no
                and intact(entry)
                and entry.get("parent") == self.last_digest,
                f"台帳の履歴が不連続です: {path.name}",
            )
            self._apply(entry)

    @property
    def last_digest(self):
        return self.entries[-1]["digest"] if self.entries else None

    def _apply(self, entry):
        kind = entry["action"]
        if kind == "propose":
            self.pending[entry["event"]] = entry
        elif kind in ("accept", "reject"):
            proposal = self.pending.pop(entry["proposal"])
            if kind == "accept":
                self.head += 1
                self.revisions[self.head] = proposal["world"]
        elif kind == "restore":
            self.head += 1
            self.revisions[self.head] = self.revisions[entry["from_revision"]]
        self.entries.append(entry)

    def world(self, revision=None):
        number = self.head if revision is None else integer(revision, "revision", 1)
        require(number in self.revisions, f"採用された世界設定の版がありません: {number}")
        return self.revisions[number]

    def pin(self, revision=None):
        w = self.world(revision)
        return {"id": w["id"], "revision": revision or self.head, "sha256": digest(w)}

    def snapshot(self, pin):
        require(
            isinstance(pin, dict) and "revision" in pin and self.pin(pin["revision"]) == pin,
            "台帳の版と計画の参照が異なります",
        )
        return self.world(pin["revision"])

    def append(self, action, note, **data):
        entry = seal(
            {
                "event": len(self.entries) + 1,
                "time": now(),
                "action": action,
                "parent": self.last_digest,
                "base": self.head,
                "note": text(note, "変更理由"),
                **data,
            }
        )
        path = safe_path(self.root, f"events/{entry['event']:09d}.json")
        require(not path.exists(), "台帳を読み直してください")
        atomic_json(path, entry)
        self._apply(entry)
        return {
            "event": entry["event"],
            "action": action,
            "digest": entry["digest"],
            "head": self.pin() if self.head else None,
        }


def propose(root, source, note, *, measure_clips=False):
    source = Path(source)
    w = load(source)
    validate_world(w)
    with project_lock(root):
        ledger = Ledger(root)
        before = ledger.world() if ledger.head else {}
        require(not before or before["id"] == w["id"], "異なる世界のIDは別の台帳へ登録してください")
        known = {a["sha256"]: a["media"] for a in before.get("assets", []) if "media" in a}
        for item in w["assets"]:
            _store(ledger.root, source.parent, item)
            _measure(ledger.root, item, known, measure_clips)
        depictions.validate(indexed(w["assets"], "assets"), lambda asset: blob_path(ledger.root, asset))
        delta = changes(before, w)
        require(delta, "設定・素材に変更がありません")
        receipt = ledger.append("propose", note, world=w)
    return {**receipt, "changes": [v["key"] for v in delta]}


def decide(root, event, action, note):
    require(action in ("accept", "reject"), "accept または reject が必要です")
    with project_lock(root):
        ledger = Ledger(root)
        require(event in ledger.pending, f"未決の提案がありません: {event}")
        row = ledger.pending[event]
        if action == "accept":
            require(
                row["base"] == ledger.head, "提案後に台帳が更新されました。最新の版に対して提案し直してください"
            )
            for item in row["world"]["assets"]:
                blob_path(root, item)
        return ledger.append(action, note, proposal=event)


def restore(root, revision, note):
    with project_lock(root):
        ledger = Ledger(root)
        for item in ledger.world(revision)["assets"]:
            blob_path(root, item)
        return ledger.append("restore", note, from_revision=revision)


def export_world(root, revision, out):
    ledger = Ledger(root)
    world = ledger.world(revision)
    with new_directory(out) as tmp:
        for asset in world["assets"]:
            dest = safe_path(tmp, asset["path"])
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                shutil.copyfile(blob_path(root, asset), dest)
                require(sha256(dest) == asset["sha256"], "書き出した素材の指紋が一致しません")
        atomic_json(tmp / "world.json", world)
        atomic_json(tmp / "revision.json", ledger.pin(revision))
    return {"world": ledger.pin(revision), "directory": str(out)}
