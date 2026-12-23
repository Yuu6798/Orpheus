"""Optional local preview integration, independent of a provider installation.

A cache entry is a timing observation, never permission to generate, bill, or
reuse a live quote. The caller supplies a pinned environment and a local
preview function. Cache contents are for single-user, trusted local storage.
"""

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..format_id import format_name
from ..io import PipelineError, atomic_json
from ..runner import project_lock
from ..validate import require
from . import boards, clock_repair, timing
from .common import digest, intact, integer, load, seal, text

CACHE = "story-preview-cache/1"
_LOCKS = [threading.Lock() for _ in range(32)]


class Potential:
    """Overestimate possible changes before a request. Only an empty set proves no effect."""

    gain = 0

    def __init__(self, bonus):
        self.bonus = timing.Advice({}, bonus).gain

    def bind(self, data, music):
        self.radius = music["fps"] // 4
        self.windows = self.possible = 0

    def observe(self, native, window, score):
        self.windows += 1
        best = score(native)
        # Assume any nearby destination could earn the full bonus, even if a
        # provider's frame rate would make that impossible. Include tie breaks.
        for f in range(max(window.start, native - self.radius), min(window.stop, native + self.radius + 1)):
            if f == native:
                continue
            value, distance, order = score(f)
            if (value + self.bonus, distance, order) > best:
                self.possible += 1
                return


def identity(audio_sha256, request, engine, fps=24):
    """Bind all planning inputs, including the actual model and settings fingerprint."""
    require(re.fullmatch("[0-9a-f]{64}", text(audio_sha256, "audio")), "音源の指紋を確認してください")
    require(
        isinstance(engine, dict) and engine.get("version") and engine.get("commit"),
        "接続先の版とコミットが必要です",
    )
    for k in ("settings_sha256", "models_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", text(engine.get(k), k)), f"{k} の指紋が必要です")
    require(isinstance(request, dict) and request, "要求がありません")
    require(integer(fps, "fps", 1) <= 120, "接続先の fps を確認してください")
    return digest([CACHE, timing.SCHEMA, audio_sha256, request, engine, fps])


def _verify(packet, audio_sha256, fps, directions):
    timing.validate(packet)
    require(
        packet["audio_sha256"] == audio_sha256 and packet["fps"] == fps, "時刻記録の音源または fps が異なります"
    )
    require(
        packet["directions_sha256"] == digest(directions) and packet["count"] == len(directions),
        "時刻記録の場面が一致しません",
    )


def obtain(cache, audio_sha256, request, engine, preview, *, fps=24, refresh=False):
    """Coalesce identical in-process requests. Another writer never observes a partial result."""
    key = identity(audio_sha256, request, engine, fps)
    storyboard = request.get("storyboard")
    require(isinstance(storyboard, dict) and isinstance(storyboard.get("panels"), list), "絵コンテの要求が必要です")
    directions = [text(r.get("direction"), "direction") for r in storyboard["panels"] if isinstance(r, dict)]
    require(directions and len(directions) == len(storyboard["panels"]), "要求の場面を確認してください")
    home = Path(cache) / key
    path = home / "timing.json"

    def verify(packet):
        _verify(packet, audio_sha256, fps, directions)
        if "clock_repair" in packet:
            require(engine.get("clock_policy") == clock_repair.POLICY, "再照会の設定がキャッシュ条件と一致しません")
            clock_repair.verify(packet, timing.validate(packet), request)

    def hit():
        row = load(path)
        require(
            row.get("schema") == CACHE and intact(row) and row.get("key") == key,
            "キャッシュが壊れています。明示的な再取得が必要です",
        )
        packet = row.get("timing")
        verify(packet)
        return packet, {"key": key, "status": "hit", "calls": 0}

    if path.exists() and not refresh:
        return hit()
    with _LOCKS[int(key[:2], 16) % len(_LOCKS)], project_lock(home):
        if path.exists() and not refresh:
            return hit()
        require(callable(preview), "照合できるキャッシュがなく、プレビューも利用できません")
        raw = preview(request)
        require(key == identity(audio_sha256, request, engine, fps), "照会中に要求が変わりました")
        require(
            isinstance(raw, dict) and not raw.get("paid") and "prompts" not in raw, "ローカルの試算のみ利用できます"
        )
        # A local MCP worker may reduce its verified response before IPC.
        packet = (
            raw if format_name(raw) == timing.SCHEMA else timing.compact(timing.source(raw, audio_sha256, fps))
        )
        verify(packet)
        atomic_json(path, seal({"schema": CACHE, "key": key, "timing": packet}))
        calls = len(packet["clock_repair"]["attempts"]) if "clock_repair" in packet else 1
        return packet, {"key": key, "status": "refresh" if refresh else "miss", "calls": calls}


def connect(
    ledger,
    data,
    analysis,
    out,
    *,
    cache,
    audio_sha256,
    request,
    engine,
    preview,
    profile="balanced",
    gain=0.23,
    revision=None,
    keep=None,
    fps=24,
    parallel=True,
    probe=False,
    refresh=False,
    fallback=False,
    thumbnails=None,
):
    """Prepare one checked artifact. Pass an analysis or a function producing it.

    parallel overlaps independent analyses. probe instead proves whether the
    remote preview could influence the already prepared native board.
    """
    proof = Potential(gain)
    native = None
    receipt = {"calls": 0, "status": "disabled"}

    def music():
        result = analysis() if callable(analysis) else analysis
        require(result["audio_sha256"] == audio_sha256, "解析と原音のSHA-256が異なります")
        return result

    def fetch():
        try:
            return obtain(
                cache,
                audio_sha256,
                request,
                engine() if callable(engine) else engine,
                preview,
                fps=fps,
                refresh=refresh,
            )
        except (PipelineError, OSError, RuntimeError, ValueError) as e:
            if not fallback:
                raise
            return None, {"status": "fallback", "error": type(e).__name__, "calls": None}

    def solo(record, advice=None):
        return boards.prepare(ledger, data, record, revision, keep, advice=advice, profile=profile)

    packet = None
    if not gain:
        record = music()
    elif probe:
        record = music()
        native = solo(record, proof)
        if proof.possible:
            packet, receipt = fetch()
        else:
            receipt["status"] = "proven_no_change"
        receipt.update(windows=proof.windows, possible=proof.possible)
    elif parallel and callable(analysis):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(fetch)
            record = music()
            packet, receipt = pending.result()
    else:
        record = music()
        packet, receipt = fetch()
    if packet is not None:
        hints = timing.Advice(packet, gain)
        try:
            hints.bind(data, record)
        except PipelineError:
            if not fallback:
                raise
            receipt.update(status="fallback", error="binding")
        else:
            native = solo(record, hints)
            receipt.update(windows=len(hints.events), moved=sum(e["moved"] for e in hints.events))
    if native is None:
        native = solo(record)
    report = boards.check(ledger, native)
    return {**boards._store(ledger, native, report, out, thumbnails), "connection": receipt}
