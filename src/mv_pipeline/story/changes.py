"""Small local edit views for an agent. Reconstruct only the projected cut list, not acceptance evidence."""

from ..format_id import format_name
from ..validate import require
from .common import digest, indexed, intact, integer, seal

SCHEMA = "story-shot-changes/1"
COLUMNS = ("id", "panel", "start", "end", "asset", "move", "fx", "status", "take")


def projection(board):
    return [{k: shot[k] for k in COLUMNS} for shot in board["shots"]]


def excerpt(board, report, start, end):
    require(integer(start, "start") < integer(end, "end") <= board["music"]["frames"], "表示範囲が不正です")
    shots = [row for row in projection(board) if row["start"] < end and start < row["end"]]
    keys = {r["id"] for r in shots}
    panels = {r["panel"] for r in shots}
    issues = [
        r
        for r in report["findings"]
        if r["status"] != "match"
        and ("shot" not in r or r["shot"] in keys)
        and ("panel" not in r or r["panel"] in panels)
    ]
    directions = {k: v for k, v in report.get("directions", {}).items() if k in keys}
    return {"window": [start, end], "fps": board["music"]["fps"], "cuts": shots, "issues": issues,
            **({"directions": directions} if directions else {})}


def restore(base, patch):
    require(
        format_name(patch) == SCHEMA and intact(patch) and patch.get("base") == digest(base),
        "差分の形式・親または指紋が異なります",
    )
    keyed = indexed(base, "base")
    removed = patch.get("remove")
    require(
        isinstance(removed, list) and all(isinstance(k, str) and k in keyed for k in removed),
        "削除元が見つかりません",
    )
    for k in set(removed):
        keyed.pop(k)
    keyed.update(indexed(patch.get("write"), "write"))
    require(
        all(set(r) == set(COLUMNS) and type(r["start"]) is int and type(r["end"]) is int for r in keyed.values()),
        "差分に不正なカットがあります",
    )
    rows = sorted(keyed.values(), key=lambda r: r["start"])
    require(
        rows
        and rows[0]["start"] == 0
        and rows[-1]["end"] == base[-1]["end"]
        and all(a["end"] == b["start"] for a, b in zip(rows, rows[1:]))
        and all(r["end"] > r["start"] for r in rows)
        and digest(rows) == patch.get("target"),
        "復元したカット列や時計が一致しません",
    )
    return rows


def delta(before, after):
    require(
        intact(before)
        and intact(after)
        and after["parent"] == before["digest"]
        and before["music"]["digest"] == after["music"]["digest"]
        and before["world"] == after["world"],
        "同じ台帳・原音の親子版を指定してください",
    )
    a, b = projection(before), projection(after)
    src, dst = indexed(a, "before"), indexed(b, "after")
    remove = sorted(src.keys() - dst.keys())
    write = [row for row in b if row != src.get(row["id"])]
    changed = {r["id"] for r in write}
    context = [
        row
        for i, row in enumerate(b)
        if row["id"] not in changed
        and ((i > 0 and b[i - 1]["id"] in changed) or (i + 1 < len(b) and b[i + 1]["id"] in changed))
    ]
    patch = seal(
        {
            "schema": SCHEMA,
            "parent": before["digest"],
            "child": after["digest"],
            "fps": after["music"]["fps"],
            "base": digest(a),
            "target": digest(b),
            "remove": remove,
            "write": write,
            "context": context,
        }
    )
    require(restore(a, patch) == b, "カット差分を復元できません")
    return patch
