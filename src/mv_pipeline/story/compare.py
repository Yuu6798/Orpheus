"""Rank alternative boards without access to an edited reference video or its cut table."""

from html import escape
from statistics import fmean

from ..io import PipelineError, atomic_json
from . import boards, pacing
from .common import digest, new_directory, seal

NAMES = {"balanced": "標準", "linger": "余韻", "pulse": "律動"}


def content(board):
    """Exclude profiling metadata so identical instructions really are ties."""
    return digest(
        [[s[k] for k in ("start", "end", "panel", "asset", "move", "fx", "take", "status")] for s in board["shots"]]
    )


def metrics(board):
    shots = board["shots"]
    analysis = board["music"]
    frames = analysis["frames"]
    cadence = analysis["fps"] * board["brief"].get("cadence_s", 4)
    rows = [s for s in shots if s["start"] and s["basis"] == "music"]
    sync = []
    pace = []
    for s in rows:
        cue = s["cues"]
        sync.append(
            min(
                1.0,
                0.52 * cue["beat"]
                + 0.22 * cue["downbeat"]
                + 0.58 * cue["lyric"]
                + 0.28 * cue["onset"]
                + 0.55 * cue.get("change", 0),
            )
        )
        duration = s["end"] - s["start"]
        pace.append(min(duration / cadence, cadence / duration))
    continuity = []
    for a, b in zip(shots, shots[1:]):
        if a["panel"] != b["panel"] or b["basis"] != "music":
            continue
        reverse = {a["move"], b["move"]} == {"push_in", "pull_out"}
        double = a["fx"] == b["fx"] == "accent"
        continuity.append(1 - 0.65 * reverse - 0.35 * double)
    deviation = sum(abs(p["end"] - p["start"] - p["allocation"]["ideal_frames"]) for p in board["panels"])
    axes = {
        "sync": fmean(sync) if sync else None,
        "duration": max(0, 1 - deviation / (2 * frames)),
        "pace": fmean(pace) if pace else None,
        "continuity": fmean(continuity) if continuity else None,
    }
    weights = {"sync": 0.40, "duration": 0.25, "pace": 0.20, "continuity": 0.15}
    score = sum(weights[k] * (v if v is not None else 0.5) for k, v in axes.items())
    return {
        "score": round(score, 6),
        "music_cuts": len(rows),
        **{k: None if v is None else round(v, 5) for k, v in axes.items()},
    }


def _row(profile, board, report):
    unknown = {
        tuple(item.get(k) for k in ("panel", "code", "asset", "subject", "field", "tag", "rule"))
        for item in report["findings"]
        if item["status"] == "unknown"
    }
    return {
        "profile": profile,
        "digest": board["digest"],
        "content": content(board),
        "shots": len(board["shots"]),
        "errors": report["errors"],
        "unknown": report["unknown"],
        "unresolved_groups": len(unknown),
        "panels": [[p["id"], p["start"], p["end"]] for p in board["panels"]],
        **metrics(board),
    }


def _page(summary):
    def value(x):
        return "—" if x is None else f"{x * 100:.1f}"

    sections = []
    for row in summary["candidates"]:
        name = NAMES[row["profile"]]
        if "failure" in row:
            sections.append(f"<section><h2>{name}　作成不可</h2><p>{escape(row['failure'])}</p></section>")
            continue
        tag = "仮推薦" if row["profile"] == summary["recommended"] else "比較候補"
        if row["errors"]:
            tag = "検査不合格"
        elif row.get("duplicate_of"):
            tag = NAMES[row["duplicate_of"]] + " と同一"
        tiles = "".join(
            f"<div><small>{k}</small><b>{value(row[v])}</b></div>"
            for k, v in (
                ("総合", "score"),
                ("音楽", "sync"),
                ("場面尺", "duration"),
                ("間合い", "pace"),
                ("連続性", "continuity"),
            )
        )
        bars = "".join(
            f'<span title="{escape(pid)}　f{a}–{b}" style="flex:{b - a}">{escape(pid)}</span>'
            for pid, a, b in row["panels"]
        )
        sections.append(f"""<section><header><h2>{name}　<em>{tag}</em></h2>
        <a href="{row["profile"]}/index.html">絵コンテを見る →</a></header>
        <p>{row["shots"]} カット　矛盾 {row["errors"]}　未確認 {row["unknown"]} 件 / {row["unresolved_groups"]} 組</p>
        <div class="bar">{bars}</div><div class="scores">{tiles}</div></section>""")
    return (
        """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>演出を比較 | Orpheus</title><style>
    body{max-width:880px;margin:auto;background:#f4f2ea;color:#143b41;font:16px/1.7 system-ui;padding:4vw}
    h1{font-family:serif;margin:8px 0}h2{font-size:22px;margin:0}em{font:600 13px system-ui;color:#795333}
    section{background:white;border:1px solid #c8cec8;padding:2.6%;margin:20px 0;border-radius:13px}
    header,.scores,.bar{display:flex;justify-content:space-between;align-items:center;gap:3px;flex-wrap:wrap}
    .bar{flex-wrap:nowrap;margin:20px 0}.bar span{background:#18605f;color:white;text-align:center;
    white-space:nowrap;min-width:0;overflow:hidden;font-size:12px;padding:5px 0}.bar span:nth-child(even){background:#935731}
    b,small{display:block}b{font-size:clamp(16px,3vw,23px);font-variant-numeric:tabular-nums}
    p,small{color:#476066}a{color:#076768;text-underline-offset:5px}footer{font-size:14px}
    </style><main><small>ORPHEUS　/　STORY</small><h1>演出を比較</h1>
    <p>共通の原音と指示から、場面の長さ、切替、カメラと効果を比較します。帯の幅が場面の長さです。</p>"""
        + "".join(sections)
        + """
    <footer>矛盾のある案を除き、未確認の対象が少ない案を優先します。総合の配点は音楽40、場面尺25、間合い20、連続性15。
    算出できない軸は「—」とし、配点の半分を加えます。各軸は計画上の目安です。自由文の解釈と実際の画面は人が確認してください。自動採用はしません。</footer></main></html>"""
    )


def compare(ledger, data, analysis, out, revision=None, keep=None, *, advice=None):
    candidates: list[dict] = []
    seen = {}
    thumbnails = {}
    with new_directory(out) as tmp:
        for profile in pacing.PROFILES:
            try:
                board = boards.prepare(ledger, data, analysis, revision, keep, profile=profile, advice=advice)
                report = boards.check(ledger, board)
            except PipelineError as exc:
                candidates.append({"profile": profile, "failure": str(exc)})
                continue
            boards._store(ledger, board, report, tmp / profile, thumbnails)
            row = _row(profile, board, report)
            if not row["errors"]:
                previous = seen.setdefault(row["content"], profile)
                if previous != profile:
                    row["duplicate_of"] = previous
            candidates.append(row)
        ok = [r for r in candidates if "failure" not in r and not r["errors"] and "duplicate_of" not in r]
        ok.sort(key=lambda r: (r["unresolved_groups"], -r["score"]))
        result = seal(
            {
                "schema": "story-comparison/1",
                "brief": digest(data),
                "music": analysis.get("digest"),
                "recommended": ok[0]["profile"] if ok else None,
                "accepted": False,
                "unique_valid": len(ok),
                "candidates": candidates,
            }
        )
        atomic_json(tmp / "comparison.json", result)
        (tmp / "index.html").write_text(_page(result), encoding="utf-8", newline="\n")
    return {
        "directory": str(out),
        "recommended": result["recommended"],
        "unique_valid": len(ok),
        "candidates": [
            {k: v for k, v in row.items() if k not in ("panels", "content", "digest")} for row in candidates
        ],
    }
