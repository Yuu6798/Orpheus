"""検品の見落としを数える（mv inspect recall。docs/inspect.md「見落としを数える」）。

人が時刻付きで指摘した傷（または `mv inspect demo` で入れた異常）を、検品の報告（inspect_report.json）の出来事と
照らして、報告が拾っていた割合を出す。検品の測り方は変えず、報告も書き換えない。合否・採否・好みは判定しない。
cv2 は使わない（fx extra なしで動く）。

当て方（決め方の約束）:
- 指摘の区間（time_s は秒の閉区間、frames はコマの半開区間 [開始, 終了)）を前後 tolerance_s 秒ずつ広げ、
  出来事のコマ区間 [f0, f1) を秒にした区間と重なれば「拾っていた」（frames の窓の終わりは含まない）。
- 出来事は根拠に measured を含むものだけ（VLM だけの推定は除く。--include-estimated で含める）。
- あわせて、演出の時刻（cues）と重ならない出来事だけで当てた値と、指摘の種類（expect か category）も合う値を出す。
- 報告の作られた時刻が指摘を記録した時刻より前なら「先に拾っていた」。
"""
from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from . import REPORT_SCHEMA

POINTERS_SCHEMA = "inspect-pointers/0.1"
RECALL_SCHEMA = "inspect-recall/0.1"
DEFAULT_TOLERANCE_S = 0.5
Z95 = 1.959963984540054

# 指摘の種類 → 当たりと数える信号（docs/inspect.md「測るものと分類」の check）
EXPECT_CHECKS = {
    "flicker": frozenset({"flicker"}),
    "freeze": frozenset({"freeze", "duplicate_cadence"}),
    "jump": frozenset({"jump", "glitch", "motion_spike", "teleport", "jitter"}),
    "shape": frozenset({"silhouette_pop", "area_pop", "fragment", "glitch"}),
    "costume": frozenset({"costume_pop", "costume_drift", "reference_missing", "reference_extra", "flicker"}),
    "vanish": frozenset({"vanish", "fragment"}),
}
EXPECT_KINDS = frozenset({*EXPECT_CHECKS, "other"})
VERDICTS = frozenset({"match", "no_match", "unclear"})   # 二段目（目視などの厳密な照合）の判定。人か別の担当が書く
CATEGORIES = frozenset({"continuity", "shape", "costume", "motion", "other"})


class RecallError(ValueError):
    """指摘や報告の形の誤り（推測で直さない）。"""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise RecallError(f"読めません: {path}（{error}）") from error
    except ValueError as error:
        raise RecallError(f"JSON として読めません: {path}（{error}）") from error


def load_report(path: Path) -> tuple[Path, dict[str, Any]]:
    """報告のファイルか、それを持つ出力フォルダ（inspect_report/）。"""
    path = Path(path)
    if path.is_dir():
        path = path / "inspect_report.json"
    data = _read_json(path)
    if not isinstance(data, dict) or data.get("schema_version") != REPORT_SCHEMA:
        raise RecallError(f"{REPORT_SCHEMA} の報告ではありません: {path}")
    if not isinstance(data.get("events"), list) or not isinstance(data.get("clips"), list):
        raise RecallError(f"報告に events か clips がありません: {path}")
    return path, data


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _interval(value: Any, name: str, ident: str, *, integer: bool) -> list[float]:
    if (not isinstance(value, list) or len(value) != 2 or not all(_number(v) for v in value)
            or (integer and not all(float(v).is_integer() for v in value)) or value[0] < 0 or value[1] < value[0]):
        kind = "0 以上の整数" if integer else "0 以上の数"
        raise RecallError(f"指摘 {ident} の {name} は [始め, 終わり]（{kind}、始め ≤ 終わり）にしてください: {value!r}")
    return [float(value[0]), float(value[1])]


def _check_pointer(pointer: Any, position: int, seen: set[str]) -> dict[str, Any]:
    if not isinstance(pointer, dict):
        raise RecallError(f"指摘の {position + 1} 番目がオブジェクトではありません")
    ident = pointer.get("id")
    if not isinstance(ident, str) or not ident:
        raise RecallError(f"指摘の {position + 1} 番目に id（文字列）がありません")
    if ident in seen:
        raise RecallError(f"指摘の id が重なっています: {ident}")
    seen.add(ident)
    scope = pointer.get("scope", "in")
    if scope not in {"in", "out"}:
        raise RecallError(f"指摘 {ident} の scope は in か out にしてください: {scope!r}")
    has_time, has_frames = "time_s" in pointer, "frames" in pointer
    if has_time and has_frames:
        raise RecallError(f"指摘 {ident} は time_s と frames のどちらか 1 つにしてください")
    if scope == "in" and not (has_time or has_frames):
        raise RecallError(f"対象の指摘 {ident} に time_s も frames もありません（時刻の無い指摘は scope: out）")
    if has_time:
        _interval(pointer["time_s"], "time_s", ident, integer=False)
    if has_frames:
        _interval(pointer["frames"], "frames", ident, integer=True)
    expect = pointer.get("expect")
    if expect is not None and expect not in EXPECT_KINDS:
        raise RecallError(f"指摘 {ident} の expect は {sorted(EXPECT_KINDS)} のどれかにしてください: {expect!r}")
    category = pointer.get("category")
    if category is not None and category not in CATEGORIES:
        raise RecallError(f"指摘 {ident} の category は {sorted(CATEGORIES)} のどれかにしてください: {category!r}")
    verified = pointer.get("verified")
    if verified is not None and verified not in VERDICTS:
        raise RecallError(f"指摘 {ident} の verified は {sorted(VERDICTS)} のどれかにしてください: {verified!r}")
    return pointer


def load_pointers(path: Path) -> dict[str, Any]:
    """inspect-pointers/0.1 か、mv inspect demo の expected.json（anomalies。分類で照らす）。"""
    data = _read_json(path)
    if isinstance(data, dict) and "anomalies" in data and "schema_version" not in data:
        anomalies = data["anomalies"] if isinstance(data["anomalies"], list) else None
        if anomalies is None or not all(isinstance(a, dict) for a in anomalies):
            raise RecallError(f"expected.json の anomalies が一覧ではありません: {path}")
        pointers = [{"id": str(a.get("name") or f"A{i + 1:02d}"), "frames": a.get("frames"), "category": a.get("category"),
                     "by": "demo", "scope": "in"} for i, a in enumerate(anomalies)]
        data = {"schema_version": POINTERS_SCHEMA, "video": {"fps": data.get("fps")}, "pointers": pointers}
    if not isinstance(data, dict) or data.get("schema_version") != POINTERS_SCHEMA:
        raise RecallError(f"{POINTERS_SCHEMA} の指摘ではありません（mv inspect demo の expected.json も読めます）: {path}")
    pointers = data.get("pointers")
    if not isinstance(pointers, list):
        raise RecallError(f"指摘の一覧（pointers）がありません: {path}")
    seen: set[str] = set()
    data["pointers"] = [_check_pointer(pointer, i, seen) for i, pointer in enumerate(pointers)]
    return data


def wilson(hits: int, n: int) -> list[float] | None:
    """二項の割合の 95% Wilson 区間（小数 3 桁）。n = 0 なら None。"""
    if n <= 0:
        return None
    p = hits / n
    denominator = 1 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / denominator
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / denominator
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 3) if n else None


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _before(earlier: datetime | None, later: datetime | None) -> bool | None:
    """earlier < later。どちらかが無いか、片方だけ時差が無ければ None（推測しない）。"""
    if earlier is None or later is None or (earlier.tzinfo is None) != (later.tzinfo is None):
        return None
    return earlier < later


def _fps_for(pointer: dict[str, Any], clips: dict[str, float | None], file_fps: Any) -> float | None:
    if pointer.get("clip") is not None:
        return clips.get(pointer["clip"])
    if _number(file_fps) and file_fps > 0:
        return float(file_fps)
    rates = {fps for fps in clips.values() if fps}
    return rates.pop() if len(rates) == 1 else None


def _window(pointer: dict[str, Any], fps: float | None, tolerance: float, ident: str) -> tuple[list[float], bool]:
    """指摘の窓 [始め, 終わり] と、終わりを含むか。time_s は閉区間、frames は報告と同じ半開区間（終わりのコマは含まない）。"""
    if "time_s" in pointer:
        start, end = (float(v) for v in pointer["time_s"])
        closed = True
    else:
        if not fps:
            raise RecallError(f"指摘 {ident} は frames なので、コマの速さ（clip か video.fps）が要ります")
        first, last = (int(v) for v in pointer["frames"])
        start, end = first / fps, max(last, first + 1) / fps
        closed = False
    return [start - tolerance, end + tolerance], closed          # 比べるときは丸めない（表示だけ丸める）


def _kind_matches(pointer: dict[str, Any], event: dict[str, Any]) -> bool | None:
    expect = pointer.get("expect")
    if expect in EXPECT_CHECKS:
        return any(signal.get("check") in EXPECT_CHECKS[expect] for signal in event.get("signals", []))
    category = pointer.get("category")
    if category is not None:
        return event.get("category") == category or category in event.get("categories", [])
    return None


def _union(spans: list[tuple[float, float]]) -> float:
    length, current = 0.0, None
    for start, end in sorted(spans):
        if current is None or start > current[1]:
            length += (current[1] - current[0]) if current else 0.0
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    return length + ((current[1] - current[0]) if current else 0.0)


def _coverage(report: dict[str, Any], eligible: list[tuple[int, dict[str, Any]]], tolerance: float) -> dict[str, Any]:
    """偶然の基準: 出来事の区間を前後 tolerance 秒広げた和が、クリップの長さのどれだけを覆うか（でたらめな時刻の指摘が当たる割合）。"""
    clips: dict[str, dict[str, float | None]] = {}
    total = covered = covered_no_cues = 0.0
    for clip in report["clips"]:
        fps, frames = clip.get("fps"), clip.get("frames_total")
        if not (_number(fps) and fps > 0 and _number(frames) and frames > 0):
            continue                                  # 静止画は時刻で照らせない
        duration = frames / fps
        def spans(cue_free: bool, fps=fps, duration=duration, clip=clip) -> list[tuple[float, float]]:
            return [(max(0.0, event["frames"][0] / fps - tolerance), min(duration, event["frames"][1] / fps + tolerance))
                    for _, event in eligible if event.get("clip") == clip.get("id") and not (cue_free and event.get("cues"))]
        every, no_cues = _union(spans(False)), _union(spans(True))
        clips[clip.get("id")] = {"rate": _rate_s(every, duration), "rate_without_cues": _rate_s(no_cues, duration)}
        total, covered, covered_no_cues = total + duration, covered + every, covered_no_cues + no_cues
    return {"duration_s": round(total, 3), "rate": _rate_s(covered, total), "rate_without_cues": _rate_s(covered_no_cues, total),
            "clips": clips}


def _kind_coverage(report: dict[str, Any], eligible: list[tuple[int, dict[str, Any]]], tolerance: float,
                   pointer: dict[str, Any]) -> float | None:
    """種類も合う当たりの偶然の基準: 種類の対応する出来事だけで覆う割合（種類の書かれていない指摘は None）。"""
    if not (pointer.get("expect") in EXPECT_CHECKS or pointer.get("category") is not None):
        return None
    total = covered = 0.0
    for clip in report["clips"]:
        if pointer.get("clip") is not None and clip.get("id") != pointer["clip"]:
            continue
        fps, frames = clip.get("fps"), clip.get("frames_total")
        if not (_number(fps) and fps > 0 and _number(frames) and frames > 0):
            continue
        duration = frames / fps
        total += duration
        covered += _union([(max(0.0, event["frames"][0] / fps - tolerance), min(duration, event["frames"][1] / fps + tolerance))
                           for _, event in eligible
                           if event.get("clip") == clip.get("id") and _kind_matches(pointer, event)])
    return _rate_s(covered, total)


def _score_file(pointer_path: Path, report_path: Path | None, tolerance: float, include_estimated: bool) -> dict[str, Any]:
    pointers = load_pointers(pointer_path)
    if report_path is None:
        if not pointers.get("report"):
            raise RecallError(f"指摘に report（報告のパス）が無いので --report で渡してください: {pointer_path}")
        report_path = Path(pointer_path).parent / pointers["report"]
    report_file, report = load_report(report_path)
    clips = {clip.get("id"): clip.get("fps") if _number(clip.get("fps")) and clip.get("fps") > 0 else None
             for clip in report["clips"]}
    eligible = [(index, event) for index, event in enumerate(report["events"])
                if include_estimated or "measured" in str(event.get("evidence", ""))]
    coverage = _coverage(report, eligible, tolerance)
    report_created = _parse_time(pointers.get("report_created")) or _parse_time((report.get("run") or {}).get("finished_at"))
    file_fps = (pointers.get("video") or {}).get("fps")
    rows: list[dict[str, Any]] = []
    matched_events: set[int] = set()
    for pointer in pointers["pointers"]:
        ident = pointer["id"]
        row: dict[str, Any] = {"id": ident, "scope": pointer.get("scope", "in"), "kind": pointer.get("kind"),
                               "expect": pointer.get("expect"), "category": pointer.get("category")}
        if row["scope"] == "out":
            rows.append({**row, "out_reason": pointer.get("out_reason")})
            continue
        if pointer.get("clip") is not None and pointer["clip"] not in clips:
            raise RecallError(f"指摘 {ident} の clip が報告にありません: {pointer['clip']}")
        window, closed = _window(pointer, _fps_for(pointer, clips, file_fps), tolerance, ident)
        hits = []
        for index, event in eligible:
            if pointer.get("clip") is not None and event.get("clip") != pointer["clip"]:
                continue
            fps = clips.get(event.get("clip"))
            if not fps:
                continue                              # 静止画の出来事は時刻で照らせない
            first, last = event["frames"]
            start, end = first / fps, last / fps
            if (start <= window[1] if closed else start < window[1]) and end > window[0]:
                matched_events.add(index)
                hits.append({"index": index, "clip": event.get("clip"), "frames": [first, last],
                             "seconds": [round(start, 3), round(end, 3)], "category": event.get("category"),
                             "checks": sorted({s.get("check") for s in event.get("signals", []) if s.get("check")}),
                             "evidence": event.get("evidence"), "cues": bool(event.get("cues")),
                             "kind_matches": _kind_matches(pointer, event)})
        chance = coverage["clips"].get(pointer["clip"], {}) if pointer.get("clip") is not None else coverage
        kind_chance = _kind_coverage(report, eligible, tolerance, pointer)
        has_kind = pointer.get("expect") in EXPECT_CHECKS or pointer.get("category") is not None
        report_first = _before(report_created, _parse_time(pointer.get("recorded_at")))
        verdict = pointer.get("verified")
        # 一段目（この当て方）で当たらなかった指摘は、判定が一致・不明でも二段目は不一致に数える（幅を狭めて当て直したときなど）
        counted = "no_match" if verdict in ("match", "unclear") and not hits else verdict
        rows.append({**row, "window_s": [round(edge, 6) for edge in window], "caught": bool(hits),
                     "caught_without_cues": any(not hit["cues"] for hit in hits),
                     "caught_matching_kind": any(hit["kind_matches"] for hit in hits) if has_kind else None,
                     "recorded_at": pointer.get("recorded_at"), "report_before_pointer": report_first,
                     "caught_first": None if report_first is None else bool(hits) and report_first,
                     "chance": chance.get("rate"), "chance_without_cues": chance.get("rate_without_cues"),
                     "chance_matching_kind": kind_chance, "verified": verdict, "verified_counted": counted,
                     "verified_note": pointer.get("verified_note"), "events": hits})
    return {"pointers_file": str(pointer_path), "report": str(report_file),
            "report_created": report_created.isoformat() if report_created else None,
            "video": pointers.get("video"), "events_eligible": len(eligible), "events_matched": len(matched_events),
            "coverage": {key: coverage[key] for key in ("duration_s", "rate", "rate_without_cues")}, "rows": rows}


def _rate_s(part: float, whole: float) -> float | None:
    return round(part / whole, 3) if whole else None


def _summary(files: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for file in files for row in file["rows"]]
    inside = [row for row in rows if row["scope"] == "in"]
    caught = sum(row["caught"] for row in inside)
    no_cues = sum(row["caught_without_cues"] for row in inside)
    with_kind = [row for row in inside if row["caught_matching_kind"] is not None]
    kind_hits = sum(bool(row["caught_matching_kind"]) for row in with_kind)
    timed = [row for row in inside if row["caught_first"] is not None]   # 報告と指摘の前後が分かる指摘
    by_expect: dict[str, dict[str, int]] = {}
    for row in inside:
        key = row.get("expect") or row.get("category") or "unspecified"
        entry = by_expect.setdefault(key, {"n": 0, "caught": 0})
        entry["n"] += 1
        entry["caught"] += int(row["caught"])
    return {
        "pointers": len(rows), "in_scope": len(inside), "out_of_scope": len(rows) - len(inside),
        "out_reasons": dict(Counter(row.get("out_reason") or "unspecified" for row in rows if row["scope"] == "out")),
        "caught": caught, "recall": _rate(caught, len(inside)), "recall_ci95": wilson(caught, len(inside)),
        "caught_without_cues": no_cues, "recall_without_cues": _rate(no_cues, len(inside)),
        "recall_without_cues_ci95": wilson(no_cues, len(inside)),
        "with_kind": len(with_kind), "caught_matching_kind": kind_hits, "recall_matching_kind": _rate(kind_hits, len(with_kind)),
        "first_known": len(timed), "caught_first": sum(bool(row["caught_first"]) for row in timed),
        "rate_caught_first": _rate(sum(bool(row["caught_first"]) for row in timed), len(timed)),
        "by_kind": by_expect,
        "events_eligible": sum(file["events_eligible"] for file in files),
        "events_matched": sum(file["events_matched"] for file in files),
        # 偶然の基準（指摘のあるファイルの動画の長さで重みづけ）。再現率は、これと比べて読む
        "chance": _chance(inside),
        "verified": _verified(inside),
    }


def _verified(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """二段目の判定の数。再現率は「一致」÷ 対象の指摘（判定の無い指摘・不明・不一致は一致に入れない）。

    数えるのは `verified_counted`（一段目で当たらなかった指摘の一致・不明は不一致）。そう数え直した数が `demoted`。
    """
    counts = Counter(row.get("verified_counted") or "none" for row in rows)
    match = counts.get("match", 0)
    demoted = sum(row.get("verified") != row.get("verified_counted") for row in rows)
    return {"match": match, "no_match": counts.get("no_match", 0), "unclear": counts.get("unclear", 0),
            "without_verdict": counts.get("none", 0), "demoted": demoted,
            "recall": _rate(match, len(rows)), "recall_ci95": wilson(match, len(rows))}


def _chance(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """指摘ごとの偶然の当たり率（その指摘のクリップか動画の被覆率）の平均。同じ動画のでたらめな時刻なら、これくらい当たる。"""
    def mean(key: str) -> float | None:
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(sum(values) / len(values), 3) if values else None
    return {"rate": mean("chance"), "rate_without_cues": mean("chance_without_cues"), "rate_matching_kind": mean("chance_matching_kind")}


def recall(pointer_paths: list[Path], report: Path | None = None, *, tolerance_s: float = DEFAULT_TOLERANCE_S,
           include_estimated: bool = False) -> dict[str, Any]:
    """指摘のファイル（いくつでも）を、それぞれの報告と照らす。report を渡すのは指摘のファイルが 1 つのときだけ。"""
    if not pointer_paths:
        raise RecallError("指摘のファイルを 1 つ以上渡してください")
    if report is not None and len(pointer_paths) != 1:
        raise RecallError("--report は指摘のファイルが 1 つのときだけ使えます（ほかは指摘の report に書く）")
    if not _number(tolerance_s) or tolerance_s < 0:
        raise RecallError(f"--tolerance-s は 0 以上の数にしてください: {tolerance_s!r}")
    files = [_score_file(Path(path), report, float(tolerance_s), include_estimated) for path in pointer_paths]
    return {"schema_version": RECALL_SCHEMA, "tolerance_s": float(tolerance_s), "include_estimated": include_estimated,
            "summary": _summary(files), "files": files}


def brief(result: dict[str, Any]) -> str:
    """1〜2 行の要約。"""
    s = result["summary"]
    if not s["in_scope"]:
        return f"対象の指摘がありません（対象外 {s['out_of_scope']} 件）"
    ci = s["recall_ci95"]
    chance = s["chance"]
    by_chance = f"。偶然の基準 {chance['rate']:.2f}" if chance["rate"] is not None else ""
    by_chance_no_cues = f"（偶然 {chance['rate_without_cues']:.2f}）" if chance["rate_without_cues"] is not None else ""
    parts = [f"拾っていた {s['caught']}/{s['in_scope']}（{s['recall']:.2f}、95% {ci[0]:.2f}〜{ci[1]:.2f}{by_chance}）",
             f"演出の時刻と重ならない出来事だけで {s['caught_without_cues']}/{s['in_scope']}{by_chance_no_cues}"]
    if s["with_kind"]:
        kind_chance = f"（偶然 {chance['rate_matching_kind']:.2f}）" if chance.get("rate_matching_kind") is not None else ""
        parts.append(f"種類も合う {s['caught_matching_kind']}/{s['with_kind']}{kind_chance}")
    verified = s["verified"]
    if verified["match"] or verified["no_match"] or verified["unclear"]:
        demoted = f"。うち一段目で当たらず不一致にした判定 {verified['demoted']}" if verified["demoted"] else ""
        parts.append(f"二段目で一致 {verified['match']}/{s['in_scope']}（不一致 {verified['no_match']}・不明 {verified['unclear']}{demoted}）")
    if s["first_known"]:
        parts.append(f"先に拾っていた {s['caught_first']}/{s['first_known']}")
    if s["out_of_scope"]:
        parts.append(f"対象外 {s['out_of_scope']} 件")
    return "・".join(parts)
