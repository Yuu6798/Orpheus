"""Offline integration tests for examples/story/cut_beat.py."""

import json
import sys
from copy import deepcopy

import pytest
from test_story import detailed, reseal, scene, unlocked
from test_story import ledger as ledger
from test_story_pulse import _example, _raw_analysis

from mv_pipeline.io import PipelineError
from mv_pipeline.story import boards, changes

cut_beat = _example("cut_beat")


def make(ledger, beat_count=4, offset=0, *, free=True, number=5, pacing="adaptive"):
    t = _raw_analysis()
    grid = dict(
        t["grid"],
        downbeat_phase=offset,
        beats_per_bar=beat_count,
        downbeats=t["grid"]["beats_s"][offset::beat_count],
    )
    audio = reseal(t, beat_source="grid", grid=grid, downbeat_frames=t["beat_frames"][offset::beat_count])
    base = unlocked() if free else scene()
    data = dict(base, pacing=pacing, shot_count=number)
    return boards.prepare(ledger, data, audio, profile="balanced")


@pytest.mark.parametrize("count,offset", [(2, 0), (3, 1), (4, 0), (4, 3), (5, 0), (6, 1)])
@pytest.mark.parametrize("mode", ["cuts", "adaptive"])
def test_all(ledger, count, offset, mode):
    draft = make(ledger, count, offset, pacing=mode)
    frozen = deepcopy(draft)
    for num in range(1, count + 1):
        alt, r, patch = cut_beat.propose(ledger, draft, num)
        assert not r["errors"]
        assert (
            draft == frozen
            and alt["panels"] == draft["panels"]
            and alt["brief"] == draft["brief"]
            and alt["music"] == draft["music"]
        )
        assert [s["asset"] for s in alt["shots"]] == [s["asset"] for s in draft["shots"]]
        if num == 1:
            assert alt == draft and patch is None
        if patch is not None:
            assert changes.restore(changes.projection(draft), patch) == changes.projection(alt)
            assert alt["change"]["beat_number"] == num
        assert cut_beat.propose(ledger, draft, num) == (alt, r, patch)


@pytest.mark.parametrize("number", [0, 5, True, False, 2.5, "2", None, -1])
def test_invalid(ledger, number):
    with pytest.raises(PipelineError):
        cut_beat.propose(ledger, make(ledger), number)


def test_instructions(ledger):
    b = make(ledger, free=False, number=9)
    c, r, _ = cut_beat.propose(ledger, b, 3)
    assert not r["errors"] and len(c["shots"]) == 9
    assert all(s in c["shots"] for s in b["shots"] if s["anchors"] or s["ranges"])
    assert c["brief"]["lyrics"] == b["brief"]["lyrics"]


@pytest.mark.parametrize(
    "name,value",
    [
        ("status", "accepted"),
        ("note", "test"),
        ("take", "v1"),
        ("direction_basis", "manual"),
        ("effect_reason", "manual"),
        ("camera_reason", "manual"),
    ],
)
def test_protection(ledger, name, value):
    d = make(ledger, number=10)
    d["shots"][2][name] = value
    arr, idx, _, _ = cut_beat.targets(d, 3)
    assert 2 in idx and [arr[2], arr[3]] == [d["shots"][2]["start"], d["shots"][2]["end"]]


def test_bad_source(ledger):
    b = make(ledger)
    b["shots"][0]["asset"] = "now"
    with pytest.raises(PipelineError):
        cut_beat.propose(ledger, b, 3)
    b = boards.prepare(ledger, dict(unlocked(), pacing="adaptive"), detailed(), profile="balanced")
    with pytest.raises(PipelineError):
        cut_beat.propose(ledger, b, 3)


def test_cli(ledger, tmp_path, monkeypatch):
    b = make(ledger)
    src = tmp_path / "input.json"
    src.write_text(json.dumps(b), encoding="utf-8")
    dest = tmp_path / "beat"
    monkeypatch.setattr(sys, "argv", ["cut_beat", str(ledger.root), str(src), str(dest), "--beat", "3"])
    cut_beat.main()
    assert boards.read_board(dest) == cut_beat.propose(ledger, b, 3)[0]
    with pytest.raises(PipelineError):
        cut_beat.main()
    assert boards.read_board(src) == b
    assert json.loads((dest / "review.json").read_text(encoding="utf8"))["beat"] == 3


@pytest.mark.parametrize("offset", [0, 1, 2, 3])
def test_known_time(ledger, offset):
    plan = make(ledger, offset=offset)
    for i in range(1, 15):
        found = cut_beat.from_bar(plan, i / 2 + 0.08)
        assert found and found["beat"] == (i - offset) % 4 + 1
        assert cut_beat.from_bar(plan, i / 2 + 0.081) is None


@pytest.mark.parametrize("bad", [False, None, 8, 9, -0.1, float("nan"), float("inf")])
def test_invalid_bar(ledger, bad):
    with pytest.raises(PipelineError):
        cut_beat.from_bar(make(ledger), bad)


def test_cli_bar(ledger, tmp_path, monkeypatch):
    b = make(ledger)
    src = tmp_path / "board.json"
    src.write_text(json.dumps(b), encoding="utf8")
    dest = tmp_path / "result"
    args = ["cut_beat", str(ledger.root), str(src), str(dest), "--bar-at"]
    monkeypatch.setattr(sys, "argv", [*args, "1.25"])
    with pytest.raises(SystemExit):
        cut_beat.main()
    assert not dest.exists()
    monkeypatch.setattr(sys, "argv", [*args, "1.01"])
    cut_beat.main()
    assert boards.read_board(dest) == cut_beat.propose(ledger, b, 3)[0]
    assert json.loads((dest / "review.json").read_text(encoding="utf8"))["cue"]["beat"] == 3


def test_consistency(ledger):
    original = make(ledger)
    assert cut_beat.from_bars(original, [1, 3.02, 5])["beat"] == 3
    assert cut_beat.from_bars(original, [1, 3.5]) is None
    assert cut_beat.from_bars(original, [1, 3.2]) is None
    assert cut_beat.from_bars(original, [1, 1.02]) is None
    with pytest.raises(PipelineError):
        cut_beat.from_bars(original, [])


def test_conflicting_cli(ledger, tmp_path, monkeypatch):
    b = make(ledger)
    src = tmp_path / "board.json"
    src.write_text(json.dumps(b), encoding="utf8")
    dest = tmp_path / "proposed"
    args = ["cut_beat", str(ledger.root), str(src), str(dest), "--bar-at", "0.5", "--bar-at", "4.0"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        cut_beat.main()
    assert not dest.exists()
