"""視聴維持率を区間に重ねる（mv retention。docs/retention.md）。

YouTube Analytics API の視聴維持の表（elapsedVideoTimeRatio・audienceWatchRatio・relativeRetentionPerformance）を、
曲の区間・歌詞の行・任意の区間の表に重ねて、区間ごとの入りと出の維持率と、区間の中での落ちを出す。
作品の良し悪し・採否・好みは判定しない。何も送らない（API から値を取るのは人。docs/retention.md）。

約束（推定ではない）:
- 区間の境目の維持率は、表の点を直線でつないだ値（表の最初より前は最初の値、最後より後は最後の値）。
- 落ち = 入り − 出（維持率の差。正なら減った）。10 秒あたりの落ち = 落ち ÷ 区間の長さ × 10。
- 表の刻み（長さ ÷ 点の数）の 2 倍より短い区間は、境目の値がほぼ補間なので warnings に書く。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from .io import PipelineError

RETENTION_SCHEMA = "mv-retention/0.1"
RATIO, WATCH, RELATIVE = "elapsedvideotimeratio", "audiencewatchratio", "relativeretentionperformance"
TOP = 3


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _to_number(value: Any, where: str) -> float:
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError as error:
            raise PipelineError(f"数として読めません（{where}）: {value!r}") from error
    if not _finite(value):
        raise PipelineError(f"数として読めません（{where}）: {value!r}")
    return float(value)


def _rows_from_api(data: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    headers = data.get("columnHeaders")
    rows = data.get("rows")
    if not isinstance(headers, list) or not isinstance(rows, list):
        raise PipelineError(f"YouTube Analytics API の表（columnHeaders と rows）ではありません: {path}")
    names = [str((header or {}).get("name", "")).lower() for header in headers]
    return [dict(zip(names, row)) for row in rows if isinstance(row, list)]


def _rows_from_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise PipelineError(f"CSV に見出しの行がありません: {path}")
        return [{(key or "").strip().lower(): value for key, value in row.items()} for row in reader]


def load_curve(path: Path) -> list[tuple[float, float, float | None]]:
    """(経過の割合, 維持率, 相対の値か None) を割合の順に。API の応答の JSON か、同じ列名の CSV。"""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        rows = _rows_from_csv(path)
    else:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise PipelineError(f"JSON として読めません: {path}（{error}）") from error
        rows = _rows_from_api(data if isinstance(data, dict) else {}, path)
    if not rows or RATIO not in rows[0] or WATCH not in rows[0]:
        raise PipelineError(f"列 elapsedVideoTimeRatio と audienceWatchRatio が要ります: {path}")
    points: list[tuple[float, float, float | None]] = []
    for number, row in enumerate(rows, 1):
        ratio = _to_number(row.get(RATIO), f"{number} 行目の elapsedVideoTimeRatio")
        watch = _to_number(row.get(WATCH), f"{number} 行目の audienceWatchRatio")
        relative = row.get(RELATIVE)
        relative = None if relative in (None, "") else _to_number(relative, f"{number} 行目の relativeRetentionPerformance")
        if not 0 <= ratio <= 1 or watch < 0 or (relative is not None and not 0 <= relative <= 1):
            raise PipelineError(f"{number} 行目の値が範囲の外です（割合と相対の値は 0〜1、維持率は 0 以上）: {row}")
        points.append((ratio, watch, relative))
    points.sort()
    if len(points) < 2:
        raise PipelineError(f"維持率の点が 2 つ以上要ります: {path}")
    if any(a[0] == b[0] for a, b in zip(points, points[1:])):
        raise PipelineError(f"同じ経過の割合の行が 2 つあります: {path}")
    return points


def _label(item: dict[str, Any], fallback: str) -> str:
    for key in ("label", "text", "id"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            text = value.strip().replace("\n", " ")
            return text if len(text) <= 24 else text[:23] + "…"
    return fallback


def _span(item: dict[str, Any], where: str) -> tuple[float | None, float | None]:
    start = item.get("start_s", item.get("start"))
    end = item.get("end_s", item.get("end"))
    if start is None or end is None:
        return None, None
    return _to_number(start, f"{where} の start"), _to_number(end, f"{where} の end")


def load_sections(path: Path | None = None, analysis: Path | None = None, by: str = "sections") -> tuple[list[dict[str, Any]], float | None, int]:
    """区間の一覧と、分かれば曲の長さ（analysis.json の audio）と、時刻が無くて飛ばした数。"""
    duration = None
    if analysis is not None:
        try:
            data = json.loads(Path(analysis).read_text(encoding="utf-8"))
        except ValueError as error:
            raise PipelineError(f"JSON として読めません: {analysis}（{error}）") from error
        if by not in {"sections", "lyrics"}:
            raise PipelineError(f"--by は sections か lyrics にしてください: {by}")
        items = data.get(by) if isinstance(data, dict) else None
        audio = data.get("audio") if isinstance(data, dict) else None
        if isinstance(audio, dict) and _finite(audio.get("duration_s")) and audio["duration_s"] > 0:
            duration = float(audio["duration_s"])
        name = f"{Path(analysis).name} の {by}"
    else:
        source = Path(path)
        if source.suffix.lower() == ".csv":
            items = _rows_from_csv(source)
        else:
            try:
                data = json.loads(source.read_text(encoding="utf-8"))
            except ValueError as error:
                raise PipelineError(f"JSON として読めません: {source}（{error}）") from error
            items = data.get("sections") if isinstance(data, dict) else data
        name = source.name
    if not isinstance(items, list) or not items:
        raise PipelineError(f"区間がありません: {name}")
    sections, skipped = [], 0
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise PipelineError(f"{name} の {number} 番目がオブジェクトではありません")
        start, end = _span(item, f"{name} の {number} 番目")
        if start is None:
            skipped += 1                              # 時刻の無い歌詞の行など（推測で埋めない）
            continue
        if not 0 <= start < end:
            raise PipelineError(f"{name} の {number} 番目は 0 ≤ start < end にしてください: {start}〜{end}")
        sections.append({"label": _label(item, f"#{number}"), "start_s": start, "end_s": end})
    if not sections:
        raise PipelineError(f"時刻のある区間がありません: {name}")
    sections.sort(key=lambda section: (section["start_s"], section["end_s"]))
    return sections, duration, skipped


def _watch_at(points: list[tuple[float, float, float | None]], ratio: float) -> float:
    if ratio <= points[0][0]:
        return points[0][1]
    if ratio >= points[-1][0]:
        return points[-1][1]
    for (r0, w0, _), (r1, w1, _) in zip(points, points[1:]):
        if r0 <= ratio <= r1:
            return w0 + (w1 - w0) * (ratio - r0) / (r1 - r0)
    return points[-1][1]


def _relative_mean(points: list[tuple[float, float, float | None]], lo: float, hi: float) -> float | None:
    inside = [relative for ratio, _, relative in points if lo <= ratio <= hi and relative is not None]
    if inside:
        return sum(inside) / len(inside)
    nearest = min(points, key=lambda point: abs(point[0] - (lo + hi) / 2))   # 区間が刻みより短いとき
    return nearest[2]


def overlay(points: list[tuple[float, float, float | None]], sections: list[dict[str, Any]], duration: float) -> dict[str, Any]:
    if not _finite(duration) or duration <= 0:
        raise PipelineError(f"動画の長さ（秒）が要ります: {duration!r}")
    step = duration / len(points)
    warnings: list[str] = []
    rows = []
    for section in sections:
        start, end = section["start_s"], min(section["end_s"], duration)
        if start >= duration:
            warnings.append(f"「{section['label']}」は動画の長さ（{duration:g} 秒）より後なので数えません")
            continue
        if section["end_s"] > duration:
            warnings.append(f"「{section['label']}」の終わり {section['end_s']:g} 秒を動画の長さ {duration:g} 秒で切りました")
        watch_in, watch_out = _watch_at(points, start / duration), _watch_at(points, end / duration)
        length = end - start
        relative = _relative_mean(points, start / duration, end / duration)
        row = {"label": section["label"], "start_s": round(start, 3), "end_s": round(end, 3),
               "watch_in": round(watch_in, 4), "watch_out": round(watch_out, 4), "drop": round(watch_in - watch_out, 4),
               "drop_per_10s": round((watch_in - watch_out) / length * 10, 4),
               "relative_mean": None if relative is None else round(relative, 3),
               "points": sum(1 for ratio, _, _ in points if start / duration <= ratio <= end / duration)}
        if length < 2 * step:
            row["note"] = "区間が表の刻みの 2 倍より短い（境目はほぼ補間）"
            warnings.append(f"「{section['label']}」は {length:.2f} 秒で、表の刻み {step:.2f} 秒の 2 倍より短い")
        rows.append(row)
    drops = sorted((row for row in rows if row["drop_per_10s"] > 0), key=lambda row: -row["drop_per_10s"])[:TOP]
    rises = sorted((row for row in rows if row["drop_per_10s"] < 0), key=lambda row: row["drop_per_10s"])[:TOP]
    relatives = [relative for _, _, relative in points if relative is not None]
    return {
        "schema_version": RETENTION_SCHEMA, "duration_s": duration,
        "curve": {"points": len(points), "step_s": round(step, 3), "first": points[0][1], "last": points[-1][1],
                  "relative_mean": round(sum(relatives) / len(relatives), 3) if relatives else None},
        "sections": rows,
        "steepest_drops": [{"label": row["label"], "start_s": row["start_s"], "drop_per_10s": row["drop_per_10s"]} for row in drops],
        "rises": [{"label": row["label"], "start_s": row["start_s"], "drop_per_10s": row["drop_per_10s"]} for row in rises],
        "warnings": warnings,
        "note": "維持率は API の audienceWatchRatio（見直しがあると 1 を超える）。区間の良し悪しは判定しない",
    }


def run(curve: Path, sections: Path | None = None, analysis: Path | None = None, by: str = "sections",
        duration: float | None = None) -> dict[str, Any]:
    if (sections is None) == (analysis is None):
        raise PipelineError("区間は --sections か --analysis のどちらか 1 つで渡してください")
    points = load_curve(curve)
    items, analysis_duration, skipped = load_sections(sections, analysis, by)
    if duration is None:
        duration = analysis_duration or max(item["end_s"] for item in items)
        source = "analysis.json の audio.duration_s" if analysis_duration else "区間のいちばん遅い終わり"
    else:
        source = "--duration"
    result = overlay(points, items, float(duration))
    result["duration_source"] = source
    if skipped:
        result["warnings"].append(f"時刻の無い区間 {skipped} 個を飛ばしました")
    return result


def table(result: dict[str, Any]) -> str:
    """Markdown の表（人が読む用）。"""
    lines = ["| 区間 | 秒 | 入り | 出 | 落ち | 10 秒あたり | 相対 |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in result["sections"]:
        relative = "—" if row["relative_mean"] is None else f"{row['relative_mean']:.2f}"
        lines.append(f"| {row['label']} | {row['start_s']:g}〜{row['end_s']:g} | {row['watch_in']:.2f} | {row['watch_out']:.2f} | "
                     f"{row['drop']:+.2f} | {row['drop_per_10s']:+.3f} | {relative} |")
    if result["steepest_drops"]:
        lines.append("")
        lines.append("落ちの大きい区間（10 秒あたり）: " + "、".join(f"{row['label']} {row['drop_per_10s']:+.3f}"
                                                         for row in result["steepest_drops"]))
    for warning in result["warnings"]:
        lines.append(f"- 注意: {warning}")
    return "\n".join(lines)


def brief(result: dict[str, Any]) -> str:
    curve = result["curve"]
    head = f"維持率 {curve['first']:.2f} → {curve['last']:.2f}（{len(result['sections'])} 区間・刻み {curve['step_s']:g} 秒）"
    if result["steepest_drops"]:
        top = result["steepest_drops"][0]
        head += f"。いちばん落ちる区間は「{top['label']}」（{top['start_s']:g} 秒から、10 秒あたり {top['drop_per_10s']:+.3f}）"
    return head
