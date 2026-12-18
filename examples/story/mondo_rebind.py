"""Experimental Mondo v1.12.6-only reassignment of text to a validated shot plan.

Use inside the local worker. It calls the installed Mondo implementation.
No generated media, provider quote or generation request can be obtained here.
"""

import hashlib
import json
from types import SimpleNamespace

from mv_pipeline.story import timing
from mv_pipeline.story.common import digest, seal
from mv_pipeline.validate import require

COMMIT = "936e5a0da04205f8736eb259719f8a056da212d5"
FIELDS = frozenset(
    (
        "kind",
        "title",
        "song",
        "direction",
        "seed",
        "render_seed",
        "backend",
        "aspect",
        "beats_per_bar",
        "bars_per_phrase",
        "analysis_driver",
        "vocab_selection",
        "style_id",
        "storyboard",
    )
)


def _bytes(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )


def eligible(request):
    if not isinstance(request, dict) or set(request) != FIELDS:
        return False
    if not all(
        request[k] == v
        for k, v in {
            "kind": "video",
            "direction": "",
            "seed": 0,
            "render_seed": 0,
            "backend": "local_h3",
            "analysis_driver": "mix",
            "vocab_selection": "legacy",
            "song": "song.wav",
        }.items()
    ):
        return False
    board = request.get("storyboard")
    if not isinstance(board, dict) or set(board) != {"enabled", "mode", "panels"}:
        return False
    rows = board["panels"]
    return (
        board["enabled"] is True
        and board["mode"] == "narrative"
        and isinstance(rows, list)
        and 1 <= len(rows) <= 24
        and all(
            isinstance(p, dict)
            and set(p) == {"direction"}
            and isinstance(p["direction"], str)
            and p["direction"].strip()
            and len(p["direction"]) <= 1200
            for p in rows
        )
    )


def dependencies(request, engine, audio):
    return digest([engine, audio, {k: v for k, v in request.items() if k != "storyboard"}])


def normalize(request):
    from webapp.mondo_web import ProductionRequest, request_dict

    prepared = request_dict(ProductionRequest(**request))
    require(
        not prepared.get("strict_director_mode")
        and not prepared.get("actors")
        and not prepared.get("custom_vocabulary")
        and prepared.get("vocab_selection", "legacy") == "legacy",
        "既存ショットの再利用条件を満たしません",
    )
    return prepared


class Rebind:
    """Session-local, never persisted. Recheck the first input against the real preview."""

    def __init__(self, request, quote, engine, audio):
        require(
            engine["commit"] == COMMIT and engine["version"] == "1.12.6" and eligible(request),
            "Mondo の対応版と全入力条件を確認してください",
        )
        self.key = dependencies(request, engine, audio)
        self.audio = audio
        self.prepared = dependencies(normalize(request), engine, audio)
        record = timing.source(quote, audio)
        self.initial = timing.compact(record)
        self.segments = [
            SimpleNamespace(
                segment_id=f"seg{i:03d}",
                song_start_frame=seg["song_start_frame"],
                shots=[SimpleNamespace(n=shot["n"], start_frame=shot["start_frame"]) for shot in seg["shots"]],
            )
            for i, seg in enumerate(record["segments"])
        ]
        # The canonical JSON sorts storyboard last. Cache the common prefix of the actual SHA-256 input.
        common = {k: v for k, v in record.items() if k != "storyboard"}
        self.prefix = hashlib.sha256(_bytes(common)[:-1] + b',"storyboard":')
        require(
            self.reassign(request, engine, audio) == self.initial,
            "既存のプレビューと再割付の時刻・出典が異なります",
        )

    def can_apply(self, request, engine, audio):
        return bool(eligible(request) and self.key == dependencies(request, engine, audio))

    def reassign(self, request, engine, audio):
        from mmv import storyboard

        require(self.can_apply(request, engine, audio), "再割付の前提が変更されています")
        prepared = normalize(request)
        require(dependencies(prepared, engine, audio) == self.prepared, "既定値か正規化後の入力が変わりました")
        board = storyboard.align(prepared["storyboard"], self.segments, 24, "video")
        require(board and len(board["passages"]) == len(self.segments), "割付区間の件数を確認してください")
        h = self.prefix.copy()
        h.update(_bytes(board) + b"}")
        directions = [r["direction"] for r in request["storyboard"]["panels"]]
        runs = []
        for seg, old in zip(self.segments, self.initial["runs"], strict=True):
            assigned = board["passages"][seg.segment_id]
            part = []
            for shot, p, (_, length) in zip(seg.shots, assigned, old, strict=True):
                require(
                    shot.n == p["shot"]
                    and 1 <= p["panel"] <= len(directions)
                    and p["direction"] == directions[p["panel"] - 1]
                    and p["start_seconds"] == round((seg.song_start_frame + shot.start_frame) / 24, 3),
                    "割付の時刻か原文が一致しません",
                )
                part.append([p["panel"], length])
            runs.append(part)
        packet = seal(
            {
                "schema": timing.SCHEMA,
                "audio_sha256": self.audio,
                "fps": 24,
                "source_sha256": h.hexdigest(),
                "directions_sha256": digest(directions),
                "count": len(directions),
                "runs": runs,
            }
        )
        timing.validate(packet)
        return packet


def direction_delta(before, after):
    """Return a sequence-checked minimal text edit. Replace the panel array on a size change."""
    require(
        eligible(before)
        and eligible(after)
        and dependencies(before, None, None) == dependencies(after, None, None),
        "差分は演出文だけに使えます",
    )
    left, right = (r["storyboard"]["panels"] for r in (before, after))
    return {
        "base": digest(before),
        "target": digest(after),
        "n": len(right),
        "change": [[i, r["direction"]] for i, r in enumerate(right) if i >= len(left) or left[i] != r],
    }


def apply_delta(before, patch):
    require(
        digest(before) == patch["base"] and type(patch["n"]) is int and 1 <= patch["n"] <= 24,
        "差分の親または枚数が異なります",
    )
    size = patch["n"]
    panel = before["storyboard"]["panels"][:size]
    panel.extend([None] * (size - len(panel)))
    for i, value in patch["change"]:
        require(type(i) is int and 0 <= i < size, "差分の位置が不正です")
        panel[i] = {"direction": value}
    request = {**before, "storyboard": {**before["storyboard"], "panels": panel}}
    require(eligible(request) and digest(request) == patch["target"], "差分の復元結果が一致しません")
    return request
