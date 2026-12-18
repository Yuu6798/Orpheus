"""Compare optional grids without selecting one or changing story records."""

from itertools import combinations

from ..validate import require
from . import boards, music, pulse
from .common import digest, seal


def overlap(left, right, tolerance):
    """Maximum number of ordered one-to-one matches for a common tolerance."""
    i = j = hits = 0
    while i < len(left) and j < len(right):
        diff = left[i] - right[j]
        if abs(diff) <= tolerance + 1e-9:
            hits += 1
            i += 1
            j += 1
        elif diff < 0:
            i += 1
        else:
            j += 1
    count = len(left) + len(right)
    return {
        "left": len(left),
        "right": len(right),
        "hits": hits,
        "tolerance_s": tolerance,
        "f1": 2 * hits / count if count else None,
    }


def pair(left, right):
    """Describe disagreement, not accuracy. A comparison has no ground truth."""
    tempo = right["bpm"] / left["bpm"]
    beats = overlap(left["beats_s"], right["beats_s"], 0.080)
    bars = overlap(left["bars_s"], right["bars_s"], 0.080)
    cuts = overlap(left["cuts_s"], right["cuts_s"], 0.250)
    flags = []
    if not 0.90 <= tempo <= 1.10:
        flags.append("tempo")
    elif beats["f1"] is not None and beats["f1"] < 0.5:
        flags.append("beats")
    if left["beats_per_bar"] != right["beats_per_bar"]:
        flags.append("metre")
    elif not flags and bars["f1"] is not None and bars["f1"] < 0.5:
        flags.append("bars")
    return {
        "left": left["id"],
        "right": right["id"],
        "bpm_ratio": tempo,
        "beats": beats,
        "bars": bars,
        "cuts": cuts,
        "check": flags,
    }


def _alternatives(evidence, bpm):
    choices = evidence.get("candidates", [])
    require(isinstance(choices, list), "拍の候補一覧を確認してください")
    for row in choices:
        require(
            isinstance(row, dict)
            and type(row.get("bpm")) in (int, float)
            and type(row.get("score")) in (int, float)
            and row["bpm"] > 0,
            "拍の候補の速さと評価値を確認してください",
        )
    if not choices:
        return []
    top = max(choices, key=lambda r: r["score"])
    return [
        row
        for row in choices
        if top["score"] - row["score"] <= 0.01 + 1e-9 and not 0.90 <= row["bpm"] / bpm <= 1.10
    ]


def describe(label, board, review):
    analysis = board["music"]
    grid = analysis["grid"]
    source = "original" if label == "original" else grid["fit"]["source"]
    evidence = {} if source == "original" else grid["fit"]["evidence"]
    require(isinstance(evidence, dict), "拍の記録の根拠を確認してください")
    beats, down = music._beats(grid, analysis["audio_sha256"], analysis["samples"] / analysis["rate"])
    bpm = 60 * (len(beats) - 1) / (beats[-1] - beats[0])
    return {
        "id": label,
        "source": source,
        "analysis": analysis["digest"],
        "grid": digest(grid),
        "board": board["digest"],
        "beats_per_bar": grid.get("beats_per_bar"),
        "bpm": bpm,
        "nearby_scores": _alternatives(evidence, bpm),
        "evidence": evidence,
        "beats_s": beats,
        "bars_s": down,
        "scenes_s": [p["start"] / analysis["fps"] for p in board["panels"][1:]],
        "cuts_s": [s["start_sample"] / analysis["rate"] for s in board["shots"][1:]],
        "shots": len(board["shots"]),
        "errors": review["errors"],
        "unknown": review["unknown"],
    }


def compare(ledger, brief, base, proposals, profile="balanced"):
    """Freeze the source revision and one shot budget before comparing the clocks."""
    require(brief.get("pacing") in ("adaptive", "cuts"), "pacing に adaptive または cuts を指定してください")
    pulse._original(base)
    require(base["beat_source"] == "estimated", "元の推定拍がある解析が必要です")
    require(proposals and all(isinstance(p, dict) for p in proposals), "拍の候補が必要です")
    alternatives = [pulse.apply(base, r) for r in proposals]
    require(len({a["digest"] for a in alternatives}) == len(proposals), "同一の候補が重複しています")
    baseline = boards.prepare(ledger, brief, base, profile=profile)
    outputs = {}
    rows = []
    count = len(baseline["shots"])
    for i, track in enumerate([base, *alternatives]):
        if not i:
            board = baseline
            label = "original"
        else:
            board = boards.prepare(
                ledger,
                dict(brief, shot_count=count),
                track,
                profile=profile,
                revision=baseline["world"]["revision"],
            )
            label = f"grid{i}"
        require(
            board["world"] == baseline["world"] and len(board["shots"]) == count,
            "台帳の版またはカット数が異なります",
        )
        review = boards.check(ledger, board)
        require(not review["errors"], f"{label}: 検査エラーのある候補は比較できません")
        outputs[label] = board
        rows.append(describe(label, board, review))
    return seal(
        {
            "schema": "story-pulse-review/1",
            "world": baseline["world"],
            "audio": base["audio_sha256"],
            "brief": digest(brief),
            "profile": profile,
            "shots": count,
            "candidates": rows,
            "pairs": [pair(a, b) for a, b in combinations(rows, 2)],
        }
    ), outputs
