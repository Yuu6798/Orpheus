"""検品報告の出来事を比較する。測り直しを省略せず、出来事の採否も決めない。"""
import math

from ..io import PipelineError
from . import recall

# ID は追加・削除で振り直される。入力・証拠画像のハッシュは版が変われば変わりうる。
FIELDS = ("category", "categories", "peak", "region", "evidence", "signals", "cue_context")


def _span(value):
    return (isinstance(value, list) and len(value) == 2 and all(type(i) is int for i in value)
            and 0 <= value[0] < value[1])


def _index(report):
    clips, groups, seen = {}, {}, set()
    for clip in report["clips"]:
        ident = clip.get("id") if isinstance(clip, dict) else None
        if not isinstance(ident, str) or not ident or ident in clips or not _span(clip.get("inspected")):
            raise PipelineError("検品報告の clip ID または検査範囲が不正です")
        fps = clip.get("fps")
        if not (fps is None and clip.get("kind") == "image" or
                type(fps) in (int, float) and math.isfinite(fps) and fps > 0):
            raise PipelineError(f"検品報告の fps が不正です: {ident}")
        clips[ident] = (fps, clip["inspected"])
    for event in report["events"]:
        ident = event.get("id") if isinstance(event, dict) else None
        if (not isinstance(ident, str) or not ident or ident in seen or not isinstance(event.get("clip"), str)
                or event["clip"] not in clips or not _span(event.get("frames")) or not isinstance(event.get("category"), str)
                or not isinstance(event.get("signals"), list) or not event["signals"]
                or not all(isinstance(s, dict) and isinstance(s.get("check"), str) for s in event["signals"])):
            raise PipelineError("検品報告の出来事の ID・クリップ・区間・信号を確認してください")
        seen.add(ident)
        groups.setdefault((event["clip"], *event["frames"]), []).append(event)
    return clips, groups


def load(path):
    try:
        _, previous = recall.load_report(path)
    except recall.RecallError as error:
        raise PipelineError(f"--previous-report: {error}") from error
    run = previous.get("run") or {}
    run_id = run.get("id") if isinstance(run, dict) else None
    clips, groups = _index(previous)
    return run_id, clips, groups


def compare(previous, current):
    run_id, old_clips, old = previous
    clips, new = _index(current)
    if not clips or clips != old_clips:
        raise PipelineError("--previous-report と clip ID・fps・検査範囲が一致しません。同じ区間に同じ ID を使ってください")
    added, changed, unchanged, missing = [], [], [], []
    for span in sorted(old.keys() | new.keys()):
        before, after = list(old.get(span, [])), []
        for row in new.get(span, []):
            match = next((e for e in before if all(e.get(k) == row.get(k) for k in FIELDS)), None)
            if match is None:
                after.append(row)
                continue
            unchanged.append({"previous": match["id"], "current": row["id"]})
            before.remove(match)
        # 同区間に複数の出来事が残ったときは、連番や記載順で変更先を推測しない。
        if len(before) == len(after) == 1:
            changed.append({"previous": before[0]["id"], "current": after[0]["id"],
                            "fields": [k for k in FIELDS if before[0].get(k) != after[0].get(k)]})
        else:
            added.extend(e["id"] for e in after)
            missing.extend(e["id"] for e in before)
    groups = {"added": added, "changed": changed, "unchanged": unchanged, "no_longer_reported": missing}
    return {"previous_run_id": run_id, "counts": {name: len(rows) for name, rows in groups.items()}, **groups}
