"""Retry incomplete 24 fps local previews with section starts only.

There is no frame insertion or time scaling here. The provider must itself
supply a complete, ordered set of shots, checked on the original sample clock.
"""

import re
from fractions import Fraction

from ..validate import require
from . import timing
from .common import digest, fields, integer, seal, text

FPS = 24
POLICY = "local-section-retry/1"
TAIL_PAIR = "local-section-retry/two-part-tail/1"
LABELS = ("low", "mid", "high", "peak")


def frame(t):
    require(type(t) in (int, float) and 0 <= t <= 36000, "区間の秒数を確認してください")
    return round(t * FPS)


def check_edits(edits):
    require(isinstance(edits, dict) and set(edits) == {"sections"}, "区間以外の補正はできません")
    rows = edits["sections"]
    require(isinstance(rows, list) and 1 <= len(rows) <= 64, "区間は1〜64件です")
    last = -FPS
    for i, row in enumerate(rows):
        require(
            isinstance(row, dict) and set(row) == {"start", "label"} and row["label"] in LABELS,
            "区間の指定を確認してください",
        )
        f = frame(row["start"])
        require((i or f == 0) and f - last >= FPS, "0秒から始めて1秒以上の間隔が必要です")
        last = f


def _tail_pair(quote, start, end):
    """Two adjacent short omissions can leave a larger hole, only at the end.

    Mondo does not return the discarded edges. Record a witness on its own
    beat grid, never infer a replacement shot or change a clock locally.
    """
    require(FPS <= end - start <= 2 * (FPS - 1), "末尾の欠落が補正範囲外です")
    score, detected = quote["score"], quote["detected"]
    rows = detected.get("sections")
    require(
        isinstance(rows, list)
        and rows
        and rows == score.get("sections")
        and isinstance(rows[-1], dict)
        and frame(rows[-1].get("end")) == start,
        "末尾の区間表が一致しません",
    )

    def beat_frames(part):
        beats = part.get("beats")
        require(isinstance(beats, list) and all(isinstance(x, dict) for x in beats), "末尾の拍を確認できません")
        points = [frame(x.get("time")) for x in beats]
        require(points and points == sorted(set(points)) and points[-1] < end, "末尾の拍順を確認してください")
        return points

    points = beat_frames(detected)
    require(points == beat_frames(score) and start in points, "末尾の拍と区間表が一致しません")
    split = [t for t in points if 0 < t - start < FPS and 0 < end - t < FPS]
    require(len(split) == 1, "末尾の2区間を一意に確認できません")
    return split[0]


def gaps(quote, length, *, paired=False):
    """Check for positive holes. Overlaps and wrong source clocks fail closed."""
    require(
        isinstance(quote, dict) and not quote.get("paid") and "prompts" not in quote, "ローカルの試算が必要です"
    )
    score, detected = quote.get("score"), quote.get("detected")
    require(isinstance(score, dict) and isinstance(detected, dict), "解析情報が必要です")
    require(
        score.get("offset") == 0
        and score.get("duration") is None
        and frame(quote.get("seconds"))
        == frame(detected.get("duration"))
        == frame(score.get("song_end"))
        == length,
        "全曲と同じ時計のプレビューが必要です",
    )
    result = []
    cursor = 0
    rows = quote.get("segments")
    require(isinstance(rows, list) and rows, "区間がありません")
    for i, seg in enumerate(rows):
        require(isinstance(seg, dict) and integer(seg.get("index"), "index") == i, "区間の順序を確認してください")
        start = integer(seg.get("song_start_frame"), "start")
        size = integer(seg.get("trim_frames"), "length", 1)
        require(
            0 <= start - cursor < FPS
            and (i or start == 0)
            and size <= integer(seg.get("gen_frames"), "generated", 1),
            "重複・大きな欠落・不正な区間は補正できません",
        )
        if start > cursor:
            result.append([cursor, start])
        cursor = start + size
    if paired and length - cursor >= FPS:
        _tail_pair(quote, cursor, length)
    else:
        require(0 <= length - cursor < FPS, "原音と終端が一致しません")
    if cursor < length:
        result.append([cursor, length])
    return result


def _next(quote, holes, length, split=None):
    # In 1.12.6 the analyzer omits sub-second sections and the planner skips
    # phrase suffixes under 12 frames. Preserve detected starts in the former
    # case; move the following section to the uncovered downbeat in the latter.
    sections = quote["score"].get("sections")
    require(
        isinstance(sections, list) and 1 <= len(sections) <= 64 and all(isinstance(r, dict) for r in sections),
        "解析区間が不足しています",
    )
    rows = []
    previous = 0
    for row in sections:
        start, end = frame(row.get("start")), frame(row.get("end"))
        require(previous <= start <= end <= length and start - previous < FPS, "解析区間が不連続です")
        pos = next((a for a, b in holes if b == start == previous and b - a < FPS // 2), start)
        rows.append({"start": pos / FPS, "label": row.get("label")})
        previous = end
    require(
        (length - previous < FPS or (split is not None and previous == holes[-1][0]))
        and length - frame(rows[-1]["start"]) >= FPS,
        "末尾の区間が不正です",
    )
    # A recovered tail can itself end in a discarded phrase (under half a second).
    # Isolate only the last bar with the same label; never pad the returned spans.
    if holes[-1][1] == length == previous and length - holes[-1][0] < FPS // 2:
        beats = quote["detected"].get("beats")
        require(isinstance(beats, list), "小節頭を確認できません")
        candidates = [frame(b.get("time")) for b in beats if isinstance(b, dict) and b.get("downbeat") is True]
        available = [t for t in candidates if frame(rows[-1]["start"]) + FPS <= t <= length - FPS]
        require(available, "区間を保ったまま終端を補正できません")
        rows.append({"start": max(available) / FPS, "label": rows[-1]["label"]})
    edits = {"sections": rows}
    check_edits(edits)
    return edits


def verify(packet, length, request=None):
    """A retry record must describe exactly one final continuous response."""
    proof = packet.get("clock_repair")
    fields(proof, "policy frames attempts", "clock_repair")
    paired = proof.get("policy") == TAIL_PAIR
    require(
        (paired or proof.get("policy") == POLICY)
        and packet["fps"] == FPS
        and integer(proof.get("frames"), "frames") == length,
        "再照会の方針か時刻が異なります",
    )
    rows = proof.get("attempts")
    require(isinstance(rows, list) and len(rows) in (2, 3), "再照会の回数が不正です")
    seen = set()
    for i, row in enumerate(rows):
        fields(
            row,
            "request_sha256 preview_sha256 gaps sections" + (" terminal_split" if paired and not i else ""),
            "attempt",
        )
        for key in ("request_sha256", "preview_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", text(row.get(key), key)), "再照会の指紋が不正です")
        require(row["request_sha256"] not in seen, "再照会する条件が変わっていません")
        seen.add(row["request_sha256"])
        edits = {"sections": row.get("sections")}
        if i:
            check_edits(edits)
            require(frame(edits["sections"][-1]["start"]) <= length - FPS, "再照会の末尾区間が短すぎます")
        else:
            require(edits["sections"] == [], "初回の区間編集が不正です")
        if request is not None:
            expected = request if not i else {**request, "score_edits": edits}
            require(digest(expected) == row["request_sha256"], "再照会の入力が異なります")
        holes = row.get("gaps")
        require(isinstance(holes, list) and bool(holes) == (i < len(rows) - 1), "再照会記録の欠落状態が不正です")
        last = 0
        for pair in holes:
            require(isinstance(pair, list) and len(pair) == 2, "再照会の欠落形式が不正です")
            a, b = (integer(x, "gap", 1) for x in pair)
            if paired and not i and b == length:
                split = integer(row.get("terminal_split"), "terminal_split", 1)
                require(b - a >= FPS and 0 < split - a < FPS and 0 < b - split < FPS, "再照会の末尾2区間が不正です")
            else:
                require(b - a < FPS, "補正できない大きさの欠落です")
            require(last < a < b <= length, "欠落の重複または逆転です")
            last = b
        require(not paired or i or last == length, "末尾の欠落を確認できません")


class Trial:
    """Identical state machine in the live worker and an offline replay."""

    def __init__(self, request, audio_sha256, samples, rate):
        require(isinstance(request, dict) and "score_edits" not in request, "指定済みの区間を変更できません")
        board = request.get("storyboard")
        require(
            isinstance(board, dict)
            and isinstance(board.get("panels"), list)
            and all(isinstance(p, dict) for p in board["panels"]),
            "絵コンテが必要です",
        )
        self.lines = [text(p.get("direction"), "direction") for p in board["panels"]]
        self.length = round(Fraction(integer(samples, "samples", 1) * FPS, integer(rate, "rate", 1)))
        self.audio = audio_sha256
        self.request = request
        self.current = request
        self.attempts = []
        self.complete = False
        self._detected = None

    def step(self, quote):
        require(not self.complete and len(self.attempts) < 3, "再照会は2回までです")
        holes = gaps(quote, self.length, paired=not self.attempts)
        # Section edits are allowed to change the score, never the original analysis.
        signature = digest(quote["detected"])
        if self._detected is None:
            self._detected = signature
        require(self._detected == signature, "再照会で元の解析結果が変わりました")
        split = None
        if holes and holes[-1][1] - holes[-1][0] >= FPS:
            split = _tail_pair(quote, *holes[-1])
        source = timing.source(quote, self.audio)
        edits = self.current.get("score_edits")
        if holes:
            # Only already-audited holes between segments are admissible.
            # Within each segment the shot clock must still be exact.
            lines, _ = timing._unpack(source, gaps=holes)
            require(lines == self.lines, "再照会前の絵コンテが異なります")
        self.attempts.append(
            {
                "request_sha256": digest(self.current),
                "preview_sha256": digest(quote),
                "gaps": holes,
                **({"terminal_split": split} if split is not None else {}),
                "sections": edits["sections"] if edits else [],
            }
        )
        if not holes:
            packet = timing.compact(source)
            require(
                timing.validate(packet) == self.length and digest(self.lines) == packet["directions_sha256"],
                "補正後の尺・演出が一致しません",
            )
            self.complete = True
            if not edits:
                return packet
            packet.pop("digest")
            policy = TAIL_PAIR if "terminal_split" in self.attempts[0] else POLICY
            proof = {"policy": policy, "frames": self.length, "attempts": self.attempts}
            packet = seal({**packet, "clock_repair": proof})
            verify(packet, self.length, self.request)
            return packet
        require(len(self.attempts) < 3, "プレビューを再取得しても全尺を確認できません")
        revised = _next(quote, holes, self.length, split)
        self.current = {**self.request, "score_edits": revised}
        require(
            all(digest(self.current) != r["request_sha256"] for r in self.attempts),
            "同じ区間指定では補正できません",
        )
        return None


def preview(request, fetch, audio_sha256, samples, rate):
    """Ask for a complete score, trying at most two different section maps."""
    trial = Trial(request, audio_sha256, samples, rate)
    while True:
        packet = trial.step(fetch(trial.current))
        if packet is not None:
            return packet
