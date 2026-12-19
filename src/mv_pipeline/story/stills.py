"""Keep camera holds separate from explicit freezes of the entire draft frame."""

import math
from fractions import Fraction

from ..validate import require


def _span(line, fps, frames):
    start, end = (Fraction(str(line[key])) * fps for key in ("start_s", "end_s"))
    return math.ceil(start), min(frames, math.ceil(end))


def _display_second(frame, fps):
    # A slightly high float advances ceil() to the next frame. Keep the frame exact.
    value = frame / fps
    if Fraction(str(value)) * fps > frame:
        value = math.nextafter(value, 0)
    return value


def prepare(board, freeze_ids=()):
    data, music = board["brief"], board["music"]
    fps, frames = music["fps"], music["frames"]
    lines = [dict(line) for line in data["lyrics"]]
    ranges = {r["id"]: r for r in data.get("ranges", []) if r["kind"] == "still"}
    requested = set(freeze_ids)
    require(requested <= ranges.keys(), "--freeze-frame には指定済みの still 範囲の ID が必要です")
    frozen, windows, offsets = set(), [], []
    for line in lines:
        position = Fraction(str(line["start_s"])) * fps
        if round(position) != math.ceil(position):
            offsets.append({"line": line["id"], "nearest": round(position), "display": math.ceil(position)})
    for key, row in sorted(ranges.items(), key=lambda item: item[1]["start"]):
        start, end = row["start"], row["end"]
        enabled = key in requested
        if enabled:
            shot = next((s for s in board["shots"] if s["start"] == start and s["end"] == end), None)
            require(shot and shot["move"] == "hold", f"{key}: 1 カット全体を静止にしてください")
            assert shot is not None
            frozen.add(shot["id"])
        hits = []
        for line in lines:
            lo, hi = _span(line, fps, frames)
            if lo >= end or hi <= start:
                continue
            hit = {"line": line["id"], "overlap_frames": min(end, hi) - max(start, lo), "span": [lo, hi]}
            hits.append(hit)
            if not enabled:
                hit["action"] = "camera_only"
            elif lo <= start and hi >= end:
                hit["action"] = "steady_caption"
            else:
                require(lo < start or hi > end, f"{key}: {line['id']} の字幕全体が消えるため静止できません")
                if lo < start:
                    line["end_s"] = _display_second(start, fps)
                    want = (lo, start)
                else:
                    line["start_s"] = _display_second(end, fps)
                    want = (end, hi)
                after = _span(line, fps, frames)
                require(after == want and after[1] - after[0] >= 2, f"{key}: {line['id']} の表示区間が足りません")
                hit.update(action="trim_display", display_span=list(after))
        windows.append({"id": key, "start": start, "end": end, "freeze_frame": enabled, "captions": hits})
    notes = {"stills": windows, "rounding_offsets": offsets}
    if requested:
        notes["original_lyrics"] = data["lyrics"]
    return lines, frozen, notes
