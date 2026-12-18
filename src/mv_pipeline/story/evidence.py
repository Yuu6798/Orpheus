"""Connect actual video measurements without inferring a character's appearance or artistic intent."""

from contextlib import closing

import numpy as np

from ..fx import probe
from ..inspection import video
from ..io import sha256
from ..validate import require
from .audit import check
from .common import write_new


def measure(ledger, board, path, out, scope):
    require(scope in ("reference", "render"), "参照版かこの計画の描画かを明示してください")
    require(not check(ledger, board)["errors"], "対応する絵コンテを確認してください")
    path = path.resolve()
    h = sha256(path)
    info = video.describe(path)
    decoded = probe.decode(path, "v")
    music = board["music"]
    require(decoded["ok"], f"全コマを復号できません: {decoded['error']}")
    require(
        info["fps"] == music["fps"] and decoded["frames"] == music["frames"],
        f"映像のfpsまたは総コマ数が計画と異なります: {info['fps']} / {decoded['frames']}",
    )
    windows = [r for r in board["brief"].get("ranges", []) if r["kind"] == "still"]
    selected = {f for r in windows for f in range(r["start"], r["end"])}
    stats = {}
    prev = None
    with closing(video.selected_frames(path, selected, info, decoded["frames"])) as reader:
        for frame, rgb in reader:
            diff = None
            if prev is not None and frame - 1 in stats:
                diff = round(float(np.abs(rgb.astype(np.int16) - prev).mean()), 6)
            stats[frame] = {"frame": frame, "mean_rgb": round(float(rgb.mean()), 6), "delta": diff}
            prev = rgb
    measurements = []
    for span in windows:
        first, last = span["start"], span["end"]
        rows = [dict(stats[f]) for f in range(first, last)]
        rows[0]["delta"] = None
        peak = max(rows[1:], key=lambda r: float(r["delta"] or 0), default=None)
        measurements.append(
            {
                "id": span["id"],
                "intent": span["intent"],
                "start": first,
                "end": last,
                "adjacent_pairs": len(rows) - 1,
                "max_mean_absolute_delta": peak["delta"] if peak else None,
                "peak_frame": peak["frame"] if peak else None,
                "frames": rows,
            }
        )
    require(sha256(path) == h, "検査中に動画が変わりました")
    report = {
        "schema": "story-evidence/0.1",
        "scope": scope,
        "board": board["digest"],
        "video_sha256": h,
        "info": info,
        "decoded": decoded,
        "stills": measurements,
        "method": "full resolution RGB8, adjacent frames, decode order",
        "manual_review": ["identity", "appearance", "narrative", "synchronization", "variable frame rate"],
        "notice": "参照版。新しい計画の描画結果ではありません"
        if scope == "reference"
        else "対応は申告。内容の採否は要目視",
    }
    write_new(out, report)
    return {"report": str(out), "scope": scope, "decoded_frames": decoded["frames"], "stills": len(measurements)}
