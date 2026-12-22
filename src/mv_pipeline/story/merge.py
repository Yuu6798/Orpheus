"""Three-way merge of world settings. Only non-overlapping edits combine; a person picks the rest."""

from ..io import PipelineError
from ..runner import project_lock
from ..validate import require
from . import depictions
from .common import digest, fields, indexed, integer, load, write_new
from .compact import CompactLedger
from .world import Ledger, blob_path, changes, validate_world

SCHEMA = "story-merge/0.1"
SECTIONS = ("entities", "rules", "assets")
# A verified trait describes one exact file. Never keep it beside a different fingerprint.
CONTENT = ("kind", "path", "sha256", "media", "features", "verified", "depictions")
MISSING = object()


def _units(section, item):
    """1 件を、別々に合わせてよい欄の組へ分ける。"""
    if item is MISSING:
        return {}
    if section == "rules":
        return {"": item}
    if section == "assets":
        content = {k: item[k] for k in CONTENT if k in item}
        return {"content": content, **{k: v for k, v in item.items() if k not in CONTENT and k != "id"}}
    return {k: v for k, v in item.items() if k != "id"}


def _join(section, key, units):
    if section == "rules":
        return units[""]
    item = {"id": key}
    for name, value in units.items():
        item.update(value if name == "content" else {name: value})
    return item


def _same(a, b):
    if a is MISSING or b is MISSING:
        return a is b
    return digest(a) == digest(b)


class _Merge:
    def __init__(self, base, ours, theirs, choices):
        self.id = digest([digest(base), digest(ours), digest(theirs)])
        self.choices = dict(choices)
        self.conflicts, self.merged = [], []
        self.used = set()

    def pick(self, key, base, ours, theirs):
        if _same(ours, theirs):
            return ours
        changed = [not _same(base, ours), not _same(base, theirs)]
        if key in self.choices:
            self.used.add(key)
            choice = self.choices[key]
            if isinstance(choice, dict):
                fields(choice, "value", key)
                require("value" in choice, f"{key}: ours / theirs / value のどれかを選んでください")
                return choice["value"]
            require(choice in ("ours", "theirs"), f"{key}: ours / theirs / value のどれかを選んでください")
            return ours if choice == "ours" else theirs
        if all(changed):
            show = {k: v for k, v in (("base", base), ("ours", ours), ("theirs", theirs)) if v is not MISSING}
            self.conflicts.append({"key": key, **show})
            return ours
        if changed[1]:
            self.merged.append(key)
        return theirs if changed[1] else ours

    def item(self, section, key, base, ours, theirs):
        path = f"{section}/{key}"
        # Adding or removing a whole item is one decision. A choice for the item also wins over its fields.
        if ours is MISSING or theirs is MISSING or base is MISSING or path in self.choices:
            return self.pick(path, base, ours, theirs)
        rows = [_units(section, item) for item in (base, ours, theirs)]
        names = list(dict.fromkeys(name for row in (rows[1], rows[2], rows[0]) for name in row))
        units = {}
        for name in names:
            value = self.pick(f"{path}/{name}" if name else path, *(row.get(name, MISSING) for row in rows))
            if value is not MISSING:
                units[name] = value
        return _join(section, key, units)


def combine(base, ours, theirs, choices=None):
    """(合わせた世界設定, 衝突, 相手側から取り込んだ欄, 照合用の指紋)。衝突が残る間の世界設定は ours の値。"""
    merge = _Merge(base, ours, theirs, choices or {})
    result = {"id": ours["id"]}
    for name in ("title", "source"):
        result[name] = merge.pick(name, base.get(name, MISSING), ours[name], theirs[name])
    for section in SECTIONS:
        rows = [indexed(w.get(section, []), section) for w in (base, ours, theirs)]
        items = []
        for key in dict.fromkeys((*rows[1], *rows[2])):
            item = merge.item(section, key, *(row.get(key, MISSING) for row in rows))
            if item is not MISSING:
                items.append(item)
        result[section] = items
    unknown = set(merge.choices) - merge.used
    require(not unknown, f"差のない欄が選ばれています: {', '.join(sorted(unknown))}")
    return result, merge.conflicts, merge.merged, merge.id


def _choices(path, expected):
    if path is None:
        return {}
    data = load(path)
    fields(data, "schema merge choices conflicts", "choices")
    require(data.get("merge") == expected, "別の組み合わせの選択です。mv story merge で衝突の一覧を作り直してください")
    rows = data.get("choices")
    require(isinstance(rows, dict), "choices は欄ごとに指定してください")
    return {k: v for k, v in rows.items() if v is not None}


def merge(root, note, *, branch=None, proposal=None, into="main", choices=None, out=None):
    """共通の祖先からの両側の変更を合わせ、衝突がなくなったときだけ新しい提案として台帳に足す。"""
    require((branch is None) != (proposal is None), "--branch と --proposal のどちらか一方を指定してください")
    with project_lock(root):
        ledger = Ledger(root)
        head = ledger.branch_head(into)
        require(head, "合わせる先に採用版がありません")
        ours = ledger.world(head)
        if proposal is not None:
            require(integer(proposal, "--proposal", 1) in ledger.pending, f"未決の提案がありません: {proposal}")
            row = ledger.proposal(proposal)
            require(row.get("branch", "main") == into, "提案と合わせる先の分岐が違います")
            require(row["base"] != head, "この提案は最新の版に対するものです。そのまま review できます")
            origin, theirs, source = row["base"], row["world"], {"proposal": proposal}
        else:
            require(branch != into, "同じ分岐は合わせられません")
            revision = ledger.branch_head(branch)
            if not isinstance(ledger, CompactLedger):
                raise PipelineError(ledger._no_branch(branch))
            origin, theirs = ledger.ancestor(head, revision), ledger.world(revision)
            require(origin != revision, "取り込む変更がありません")
            source = {"branch": branch, "revision": revision}
        base = ledger.world(origin) if origin else {}
        _, _, _, identity = combine(base, ours, theirs)
        picked = _choices(choices, identity)
        world, conflicts, merged, _ = combine(base, ours, theirs, picked)
        view = {"base": origin, "ours": head, "theirs": source, "merged": merged, "conflicts": conflicts}
        if conflicts:
            if out is not None:
                write_new(out, {"schema": SCHEMA, "merge": identity, "conflicts": conflicts,
                                "choices": {**picked, **{row["key"]: None for row in conflicts}}})
            return {**view, "event": None, **({"choices": str(out)} if out is not None else {})}
        # Two valid worlds can still contradict each other, such as one rule per side.
        validate_world(world)
        depictions.validate(indexed(world["assets"], "assets"), lambda asset: blob_path(ledger.root, asset))
        for asset in world["assets"]:
            blob_path(ledger.root, asset)
        delta = changes(ours, world)
        require(delta, "合わせた結果に変更がありません")
        record = {"base": origin, **source, "choices": picked}
        receipt = ledger.append("propose", note, world=world, merge=record, **({"branch": into} if into != "main" else {}))
        return {**receipt, **view, "changes": [row["key"] for row in delta]}
