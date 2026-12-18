"""Synthetic clocks, private offline fixtures, and optional advisory tempo comparisons."""

import importlib.util
import wave
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_story import detailed, reseal, scene
from test_story import ledger as ledger
from test_story_retry import quote, replay

from mv_pipeline.audio import grid
from mv_pipeline.io import PipelineError, sha256
from mv_pipeline.story import boards, music, pulse, pulse_review, pulse_wire
from mv_pipeline.story.common import digest, intact, load, write_new


def _example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / "story" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _preview():
    q = quote()
    beats = [dict(time=i / 2, downbeat=(i % 4 == 1)) for i in range(16)]
    for key in ("score", "detected"):
        q[key].update(beats=deepcopy(beats), beats_per_bar=4)
    packet = replay([q])
    session = dict(audio="a" * 64, runs=0, ticks=digest(packet), preview=digest(q))
    return q, packet, session


def _compact():
    return pulse_wire.pack(*_preview(), "a" * 64, 192)


def _wave(tmp_path, quiet=False):
    rate = 8000
    x = np.zeros(16 * rate)
    t = np.arange(800) / rate
    if not quiet:
        for i in range(32):
            offset = 2000 + i * 4000
            sound = np.sin(2 * np.pi * 100 * t) + 0.3 * np.sin(2 * np.pi * 1200 * t)
            x[offset : offset + len(t)] = sound * np.exp(-40 * t) * (0.7 if i % 4 == 0 else 0.35)
    path = tmp_path / ("quiet.wav" if quiet else "pulse.wav")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((x * 32000).astype("<i2").tobytes())
    analysis = tmp_path / ("quiet.json" if quiet else "analysis.json")
    music.analyze(path, analysis, structure=True)
    return path, analysis


def test_clock_is_optional_and_reusable(tmp_path):
    path, src = _wave(tmp_path)
    original = load(src)
    h = sha256(src)
    record = pulse.local(original, path, bpm_hint=120)
    assert record is not None and intact(record) and abs(record["bpm"] - 120) < 1
    assert len(record["beats_s"]) >= 30
    assert pulse.local(original, path, bpm_hint=51) is None
    cue = record["beats_s"][6] + 0.03
    marked = pulse.local(original, path, bpm_hint=120, downbeat_s=cue)
    assert marked["beats_s"] == record["beats_s"]
    assert marked["downbeat_phase"] == 2 and marked["downbeats"] == marked["beats_s"][2::4]
    assert marked["fit"]["evidence"]["bar_mark"]["beat_index"] == 6
    assert pulse.local(original, path, bpm_hint=120, downbeat_s=cue + 0.2) is None
    result = pulse.apply(original, marked)
    assert result["beat_source"] == "grid" and intact(result)
    assert pulse.apply(original, None) == original == load(src) and h == sha256(src)
    args = [str(path), str(src), str(tmp_path / "output"), "--bpm", "120", "--downbeat", str(cue)]
    cli = _example("pulse_grid")
    assert cli.main(args) == 0
    folder = tmp_path / "output"
    assert (
        load(folder / "summary.json")["matched"]
        and load(folder / "music.json")["beat_frames"] == result["beat_frames"]
    )
    assert cli.main(args) == 1
    ref = tmp_path / "reference.json"
    music.analyze(path, ref, grid_path=folder / "grid.json", structure=True)
    assert load(ref) == load(folder / "music.json")
    with pytest.raises(PipelineError, match="置き換え"):
        pulse.local(result, path)
    with pytest.raises(PipelineError, match="置き換え"):
        pulse.apply(result, marked)
    raw = original["grid"]
    broken = dict(raw, estimated=False)
    with pytest.raises(PipelineError, match="推定済み"):
        pulse.local(reseal(original, grid=broken), path)
    with pytest.raises(PipelineError):
        pulse.local(reseal(original, grid=dict(raw, bpm=127)), path)
    with pytest.raises(PipelineError, match="異なります"):
        pulse.local(reseal(original, beat_frames=[], downbeat_frames=[]), path)
    for patch in (
        {"beats_per_bar": True},
        {"beats_per_bar": 13},
        {"bpm_hint": float("nan")},
        {"bpm_hint": True},
        {"downbeat_s": True},
        {"downbeat_s": 16},
        {"downbeat_s": -1},
    ):
        with pytest.raises(PipelineError):
            pulse.local(original, path, **patch)
    path.write_bytes(b"changed")
    with pytest.raises(PipelineError, match="一致しません"):
        pulse.local(original, path)


def test_unavailable_audio_yields_no_proposal(tmp_path):
    path, src = _wave(tmp_path, True)
    assert pulse.local(load(src), path) is None
    out = tmp_path / "unchanged"
    assert _example("pulse_grid").main([str(path), str(src), str(out), "--downbeat", "1"]) == 0
    assert load(out / "music.json") == load(src) and not (out / "grid.json").exists()
    assert not load(out / "summary.json")["matched"]


def test_mark_tolerance_is_bounded_by_both_neighbours():
    values = [0.25, 0.75, 1.05, 1.55]
    assert pulse._bar_mark(values, 0.81, 4)[0] == 1
    assert pulse._bar_mark(values, 0.811, 4) is None
    assert pulse._bar_mark(values, 0.17, 4)[0] == 0
    assert pulse._bar_mark(values, 0.169, 4) is None
    assert pulse._bar_mark(values, 1.62, 3)[0] == 0


def test_verified_beats_agree_and_preserve_source(ledger):
    q, packet, session = _preview()
    base = detailed()
    before = deepcopy(base)
    sealed = pulse.mondo(base, q, packet, session)
    assert sealed == pulse.received(base, _compact())
    assert sealed["beats_s"] == [i / 2 for i in range(16)] and sealed["downbeats"] == [0.5, 2.5, 4.5, 6.5]
    updated = pulse.apply(base, sealed)
    assert updated["downbeat_frames"] == [15, 75, 135, 195] and base == before
    b = boards.prepare(ledger, dict(scene(), pacing="adaptive"), updated, profile="balanced")
    assert not boards.check(ledger, b)["errors"]
    assert [p["start"] for p in b["panels"]] == [0, 120]
    altered = reseal(base, channels=2)
    for record in (
        dict(sealed, bpm=122),
        reseal(sealed, downbeat_phase=0),
        reseal(sealed, downbeats=[0.5]),
        reseal(sealed, period_s=1.25),
        reseal(sealed, fit=dict(sealed["fit"], analysis=altered["digest"])),
    ):
        with pytest.raises(PipelineError):
            pulse.apply(base, record)
    with pytest.raises(PipelineError):
        pulse.received(reseal(base, audio_sha256="b" * 64), _compact())


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "ticks",
        "runs",
        "audio",
        "order",
        "subframe",
        "missing",
        "flag",
        "misplaced",
        "size",
        "score",
        "empty",
        "end",
        "raw",
    ],
)
def test_reject_wrong_preview_even_when_digests_are_recomputed(fault):
    q, packet, session = _preview()
    beats = q["detected"]["beats"]
    if fault == "order":
        beats[1]["time"] = 0
    if fault == "subframe":
        beats[1]["time"] = 0.501
    if fault == "missing":
        beats[1].pop("time")
    if fault == "flag":
        beats[1]["downbeat"] = 1
    if fault == "misplaced":
        beats[6]["downbeat"] = True
    if fault == "size":
        q["score"]["beats_per_bar"] = 3
    if fault == "score":
        q["score"]["beats"][2]["time"] = 1.25
    if fault == "empty":
        for b in beats:
            b["downbeat"] = False
    if fault == "end":
        beats[-1]["time"] = 8
    if fault == "raw":
        q["paid"] = True
    session["preview"] = digest(q)
    if fault == "source":
        session["preview"] = "0" * 64
    if fault == "ticks":
        session["ticks"] = "1" * 64
    if fault == "runs":
        session["runs"] = 1
    if fault == "audio":
        session["audio"] = "2" * 64
    with pytest.raises(PipelineError):
        pulse.mondo(detailed(), q, packet, session)


@pytest.mark.parametrize(
    "patch",
    [
        {"phase": 4},
        {"size": True},
        {"steps": [0, 12, 12, 0]},
        {"steps": [-1, 12, 12, 12]},
        {"steps": [0, 12, 12, 168]},
        {"length": 193},
        {"schema": "other"},
        {"steps": [0, 1, True, 1]},
        {"preview": "z" * 64},
        {"packet": "short"},
        {"extra": 1},
        {"audio": "b" * 64},
    ],
)
def test_invalid_compact_beats_are_rejected(patch):
    with pytest.raises(PipelineError):
        pulse_wire.unpack(reseal(_compact(), **patch), "a" * 64, 192)


def test_inconsistent_preview_chain_is_not_used(tmp_path):
    module = _example("pulse_grid")
    q, packet, session = _preview()
    request = {"storyboard": {"panels": q["storyboard"]["panels"]}, "seed": 0}
    session["input"] = digest(request)
    for key, data in (("preview", q), ("verified", packet), ("session", session)):
        write_new(tmp_path / f"{key}.json", data)
    assert module.from_disk(tmp_path, request, detailed()) == pulse.received(detailed(), _compact())
    with pytest.raises(PipelineError):
        module.from_disk(tmp_path, {**request, "seed": 1}, detailed())
    (tmp_path / "preview.json").write_text('{"paid":true}', encoding="utf8")
    with pytest.raises(PipelineError):
        module.from_disk(tmp_path, request, detailed())


def _raw_analysis():
    times = [i / 2 for i in range(16)]
    g = {
        "schema_version": grid.SCHEMA,
        "estimated": True,
        "beats_s": times,
        "downbeats": times[::4],
        "audio": {"sha256": "a" * 64},
        "bpm": 120,
        "period_s": 0.5,
        "phase_s": 0,
        "beats_per_bar": 4,
    }
    return reseal(
        detailed(),
        beat_source="estimated",
        grid=g,
        beat_frames=[i * 15 for i in range(16)],
        downbeat_frames=[0, 60, 120, 180],
    )


def test_advisory_comparison_pins_budget_and_rejects_foreign_grids(ledger, tmp_path):
    d = _raw_analysis()
    row = pulse.received(d, _compact())
    slow = pulse._make(
        d,
        [float(i) for i in range(8)],
        0,
        4,
        "local",
        {"candidates": [{"score": 0.7, "bpm": 60}, {"score": 0.69, "bpm": 119}]},
    )
    data = dict(scene(), pacing="adaptive")
    original = deepcopy(data)
    result, outputs = pulse_review.compare(ledger, data, d, [row, slow])
    assert data == original and intact(result)
    counts = {len(b["shots"]) for b in outputs.values()}
    assert counts == {result["shots"]} and all(b["world"] == ledger.pin() for b in outputs.values())
    assert [p["check"] for p in result["pairs"]] == [["bars"], ["tempo"], ["tempo"]]
    assert result["candidates"][2]["nearby_scores"] == [{"score": 0.69, "bpm": 119}]
    assert all([p["start"] for p in b["panels"]] == [0, 120] for b in outputs.values())
    for proposal in [[None], [row, row], [reseal(row, bpm=110)], []]:
        with pytest.raises(PipelineError):
            pulse_review.compare(ledger, data, d, proposal)
    with pytest.raises(PipelineError):
        pulse_review.compare(ledger, scene(), d, [row])
    for label, z in (("grid", row), ("slow", slow), ("analysis", d), ("brief", data)):
        write_new(tmp_path / f"{label}.json", z)
    out = tmp_path / "compare"
    args = [
        str(ledger.root),
        str(tmp_path / "brief.json"),
        str(tmp_path / "analysis.json"),
        str(out),
        "--grid",
        str(tmp_path / "grid.json"),
        "--grid",
        str(tmp_path / "slow.json"),
    ]
    cli = _example("pulse_compare")
    assert cli.main(args) == 0
    assert result == load(out / "report.json")
    assert load(out / "grid2.json") == outputs["grid2"]
    assert "<script>bad()" not in (out / "index.html").read_text("utf8")
    assert (out / "times.csv").read_text("utf-8-sig").startswith("種類,順番,original,grid1,grid2")
    assert cli.main(args) == 1 and result == load(out / "report.json")


def test_overlap_is_ordered_one_to_one_with_inclusive_tolerance():
    s = pulse_review.overlap([1, 1.03, 1.08], [1.08], 0.08)
    assert s["hits"] == 1 and s["f1"] == 0.5
    assert pulse_review.overlap([0.4, 1.2], [0.48, 1.28], 0.08)["hits"] == 2
    assert pulse_review.overlap([], [], 0.08)["f1"] is None
    base = dict(id="x", bpm=120, beats_s=[0, 0.5, 1], bars_s=[0], cuts_s=[0.5], beats_per_bar=4)
    assert not pulse_review.pair(base, base)["check"]
    assert pulse_review.pair(base, dict(base, bpm=132))["check"] == []
    assert pulse_review.pair(base, dict(base, bpm=132.1))["check"] == ["tempo"]
    assert pulse_review.pair(base, dict(base, beats_per_bar=3))["check"] == ["metre"]
    assert pulse_review.pair(base, dict(base, beats_s=[0.2, 0.7, 1.2]))["check"] == ["beats"]
