"""Validated optional timing exchange. No production or network calls."""

import bisect
import re
from collections import defaultdict
from fractions import Fraction

from ..format_id import format_name
from ..validate import require
from .common import digest, intact, integer, seal, text

SCHEMA = "story-ticks/1"


def source(quote, audio_sha256, fps=24):
    """Keep the timing and storyboard. Never store a live quote ID or provider settings."""
    require(isinstance(quote, dict), "プレビュー応答は JSON オブジェクトで渡してください")
    return {
        "schema": "mondo-preview-timing/0.1",
        "audio_sha256": audio_sha256,
        "fps": fps,
        "segments": quote.get("segments"),
        "storyboard": quote.get("storyboard"),
    }


def unpack(record):
    return _unpack(record)


def _unpack(record, *, gaps=()):
    """Check the used (trimmed) clock, not generation padding or display seconds."""
    require(isinstance(record, dict), "プレビュー記録は JSON オブジェクトで渡してください")
    require(record.get("schema") == "mondo-preview-timing/0.1", "プレビュー記録の形式が異なります")
    checksum = record.get("audio_sha256")
    require(isinstance(checksum, str) and re.fullmatch("[0-9a-f]{64}", checksum), "原音のSHA-256を確認してください")
    fps = integer(record.get("fps"), "fps", 1)
    require(fps <= 120, "fps の範囲を確認してください")
    board = record.get("storyboard")
    require(isinstance(board, dict), "絵コンテ付きのプレビューが必要です")
    panels = board.get("panels")
    passages = board.get("passages")
    segments = record.get("segments")
    require(
        isinstance(panels, list) and panels and all(isinstance(p, dict) for p in panels), "パネルを確認してください"
    )
    require(
        isinstance(segments, list) and segments and isinstance(passages, dict) and len(passages) == len(segments),
        "生成区間が不一致です",
    )
    lines = [text(p.get("direction"), "direction") for p in panels]
    cursor = 0
    rows = []
    last_panel = 0
    for i, seg in enumerate(segments):
        key = f"seg{i:03d}"
        require(isinstance(seg, dict) and integer(seg.get("index"), "index") == i, key)
        start = integer(seg.get("song_start_frame"), "song_start_frame")
        length = integer(seg.get("trim_frames"), "trim_frames", 1)
        if [cursor, start] in gaps:
            cursor = start
        require(
            start == cursor and integer(seg.get("gen_frames"), "gen_frames", 1) >= length,
            f"{key}: 使用区間の隙間・重複・長さを確認",
        )
        shots = seg.get("shots")
        pairs = passages.get(key)
        require(
            isinstance(shots, list) and shots and isinstance(pairs, list) and len(shots) == len(pairs),
            f"{key}: 絵コンテ件数が異なります",
        )
        for j, (s, p) in enumerate(zip(shots, pairs, strict=True), 1):
            require(isinstance(s, dict) and isinstance(p, dict), key)
            require(
                integer(s.get("n"), "n", 1) == integer(p.get("shot"), "shot", 1) == j,
                f"{key}: ショット順が異なります",
            )
            f = start + integer(s.get("start_frame"), "start_frame")
            hi = f + integer(s.get("frames"), "frames", 1)
            require(f == cursor and hi <= start + length, f"{key}: ショットの隙間・重複")
            panel = integer(p.get("panel"), "panel", 1)
            require(panel in (last_panel, last_panel + 1) and panel <= len(panels), f"{key}: パネル順が異なります")
            require(p.get("direction") == lines[panel - 1], f"{key}: 演出の原文が不一致です")
            if "start_seconds" in p:
                require(
                    type(p["start_seconds"]) in (float, int) and abs(f / fps - p["start_seconds"]) <= 0.000501,
                    f"{key}: 表示時刻が異なります",
                )
            rows.append({"id": f"{key}.{j}", "panel": panel, "start": f, "end": hi, "camera": s.get("camera")})
            cursor = hi
            last_panel = panel
        require(cursor == start + length, f"{key}: 区間の末尾が不一致です")
    require(last_panel == len(panels), "未使用のパネルがあります")
    return lines, rows


def compact(record):
    """Validate before discarding provider fields. Each run stores (panel, used frames) in order."""
    lines, rows = unpack(record)
    runs = []
    for r in rows:
        if r["id"].endswith(".1"):
            runs.append([])
        runs[-1].append([r["panel"], r["end"] - r["start"]])
    return seal(
        {
            "schema": SCHEMA,
            "audio_sha256": record["audio_sha256"],
            "fps": record["fps"],
            "source_sha256": digest(record),
            "directions_sha256": digest(lines),
            "count": len(lines),
            "runs": runs,
        }
    )


def validate(packet):
    require(
        isinstance(packet, dict) and format_name(packet) == SCHEMA and intact(packet),
        "時刻記録の形式・指紋が異なります",
    )
    for key in ("audio_sha256", "source_sha256", "directions_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", text(packet.get(key), key)), f"{key} の形式が不正です")
    require(integer(packet.get("fps"), "fps", 1) <= 120, "外部の fps を確認してください")
    count = integer(packet.get("count"), "count", 1)
    runs = packet.get("runs")
    require(isinstance(runs, list) and runs, "外部の区間がありません")
    last, cursor = 0, 0
    for segment in runs:
        require(isinstance(segment, list) and segment, "外部の区間に空行があります")
        for item in segment:
            require(isinstance(item, list) and len(item) == 2, "外部の区間形式を確認してください")
            panel = integer(item[0], "panel", 1)
            require(last <= panel <= last + 1 and panel <= count, "パネル順が異なります")
            last = panel
            cursor += integer(item[1], "frames", 1)
    require(last == count, "未使用のパネルがあります")
    if "clock_repair" in packet:
        from . import clock_repair

        clock_repair.verify(packet, cursor)
    return cursor


class Advice:
    def __init__(self, record, gain=0.23):
        require(type(gain) in (float, int) and 0 <= gain <= 0.46, "加点は0から0.46までです")
        require(isinstance(record, dict), "プレビュー記録を確認してください")
        if record.get("schema") == "story-preview-cache/1":
            require(intact(record), "キャッシュの指紋を確認してください")
            record = record.get("timing")
            validate(record)
        self.recording = record
        self.gain = gain

    def bind(self, data, music):
        self.events = []
        self.lookup = defaultdict(lambda: defaultdict(list))
        q = self.recording
        if format_name(q) != SCHEMA:
            q = compact(q)
        cursor = validate(q)
        require(q["audio_sha256"] == music["audio_sha256"], "原音のSHA-256が異なります")
        panels = data["panels"]
        require(
            q["count"] == len(panels) and q["directions_sha256"] == digest([p["intent"] for p in panels]),
            "パネルの数・順序・演出原文が異なります",
        )
        self.fps, self.rate = music["fps"], q["fps"]
        require(
            cursor == round(Fraction(music["samples"] * self.rate, music["rate"])),
            "原音とプレビューの尺が異なります",
        )
        self.source_hash = q["source_sha256"]
        self.repair = q.get("clock_repair")
        start = 0
        for i, group in enumerate(q["runs"]):
            for j, (panel, length) in enumerate(group, 1):
                mapped = round(Fraction(start * self.fps, self.rate))
                if 0 < mapped < music["frames"]:
                    key = panels[panel - 1]["id"]
                    self.lookup[key][mapped].append((start, f"seg{i:03d}.{j}"))
                start += length
        self.ordered = {p: list(frames) for p, frames in self.lookup.items()}

    def near(self, panel, native, window):
        # Check both clocks. A rounding tie cannot admit a farther cut.
        output = {}
        points = self.ordered.get(panel, ())
        radius = self.fps // 4
        lo = bisect.bisect_left(points, native - radius)
        hi = bisect.bisect_right(points, native + radius)
        for f in points[lo:hi]:
            if f not in window:
                continue
            for start, key in self.lookup[panel][f]:
                if abs(start * self.fps - native * self.rate) * 4 <= self.rate * self.fps:
                    output.setdefault(f, []).append(key)
        return output

    def record(self, panel, target, native, chosen, offers):
        self.events.append(
            {
                "panel": panel,
                "target": target,
                "native_here": native,
                "selected": chosen,
                "candidates": [{"frame": f, "ids": ids} for f, ids in offers.items()],
                "matching_ids": offers.get(chosen, []),
                "moved": native != chosen,
            }
        )

    def receipt(self):
        return {
            "schema": "story-advice/0.1",
            "source_sha256": self.source_hash,
            "source_fps": self.rate,
            "fps": self.fps,
            "gain": self.gain,
            "radius_seconds": 0.25,
            "events": list(self.events),
            **({"clock_repair": self.repair} if self.repair else {}),
        }
