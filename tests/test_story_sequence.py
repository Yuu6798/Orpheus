"""Offline integration tests for examples/story/sequence.py."""

import json
import sys
from copy import deepcopy

import pytest
from test_story import detailed, scene
from test_story import ledger as ledger
from test_story_pulse import _example

from mv_pipeline.io import PipelineError
from mv_pipeline.story import boards, changes

sequence = _example("sequence")


def make(ledger, at=17, **extras):
    d = scene()
    d.update(pacing="adaptive", **extras)
    d["panels"][0]["assets"] = ["past", "crop", "untested"]
    d["anchors"].append(dict(id="three", frame=at, panel="A", intent="third", asset="untested"))
    return boards.prepare(ledger, d, detailed(), profile="balanced")


ARGS = ("A", "past", "untested")


@pytest.mark.parametrize("frame", [4, 5, 16, 17, 18, 23])
@pytest.mark.parametrize("same", [True, False])
def test_insert(ledger, frame, same):
    b = make(ledger, frame, **({"shot_count": 5} if same else {}))
    orig = deepcopy(b)
    c, r, p = sequence.propose(ledger, b, *ARGS, same, allow_motion=same)
    assert b == orig and c["panels"] == b["panels"]
    assert len(c["shots"]) == len(b["shots"]) + int(not same)
    assert [(s["asset"], s["start"]) for s in c["shots"][:3]] == [
        ("past", 0),
        ("crop", (frame + 1) // 2),
        ("untested", frame),
    ]
    assert not r["ready"] and r["unknown"] and not r["errors"]
    assert changes.restore(changes.projection(b), p) == changes.projection(c)
    assert sequence.propose(ledger, b, *ARGS, same, allow_motion=same) == (c, r, p)
    with pytest.raises(PipelineError):
        sequence.propose(ledger, c, *ARGS, same)


@pytest.mark.parametrize(
    "prop,val",
    [
        ("take", "take"),
        ("note", "stop"),
        ("ranges", ["hold"]),
        ("status", "accepted"),
        ("direction_basis", "manual"),
        ("camera_reason", "manual"),
        ("effect_reason", "manual"),
    ],
)
def test_hold(ledger, prop, val):
    b = make(ledger)
    b["shots"][0][prop] = val
    with pytest.raises(PipelineError):
        sequence.split(b, *ARGS)


@pytest.mark.parametrize("span", [2, 3])
def test_insufficient(ledger, span):
    b = make(ledger, span)
    with pytest.raises(PipelineError):
        sequence.propose(ledger, b, *ARGS)


def test_same_count_only_and_no_removal(ledger):
    b = make(ledger, shot_count=4)
    with pytest.raises(PipelineError):
        sequence.propose(ledger, b, *ARGS)
    with pytest.raises(PipelineError):
        sequence.propose(ledger, b, *ARGS, True, allow_motion=True)


def test_more_than_one(ledger):
    b = make(ledger)
    b["brief"]["panels"][0]["assets"].insert(1, "extra")
    _, ranges = sequence.split(b, *ARGS)
    assert [x["end"] - x["start"] for x in ranges] == [6, 6, 5]
    assert [x["asset"] for x in ranges] == ["past", "extra", "crop"]


def test_cli(ledger, tmp_path, monkeypatch):
    b = make(ledger)
    orig = tmp_path / "input.json"
    out = tmp_path / "proposed"
    orig.write_text(json.dumps(b), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["sequence", str(ledger.root), str(orig), *ARGS, str(out)])
    sequence.main()
    assert boards.read_board(orig) == b
    child = boards.read_board(out)
    assert child == sequence.propose(ledger, b, *ARGS)[0]
    with pytest.raises(PipelineError):
        sequence.main()
    assert boards.read_board(out) == child
    assert boards.read_board(orig) == b


def test_independent_windows(ledger):
    b = make(ledger, shot_count=5)
    c, r, _ = sequence.propose(ledger, b, *ARGS, True, allow_motion=True)
    assert "windows" in c["change"] and not r["errors"]
    assert c["change"]["outside"] == len(b["shots"]) - 3
    merges = c["change"]["merged"]
    assert len(merges) == 2 and merges[0]["asset"] == merges[1]["asset"]
    assert all(s in c["shots"] for s in b["shots"] if s["id"] in c["change"]["retained"])


def test_exclude_shifted_image_first_appearance(ledger):
    b = make(ledger)
    shots = b["shots"]
    shots[-2]["asset"] = "other"
    # Even when the final image recurs after a cut, its onset may not be delayed.
    shots.append(dict(shots[-1], start=240, end=260, anchors=["extra"]))
    assert not sequence.candidates(shots, 0, True)
    assert not sequence.candidates(shots, 0)


def test_lowest_side_effect(ledger):
    b = make(ledger)
    template = b["shots"][-1]
    shots = [dict(template, start=k * 10, end=k * 10 + 10, move="hold", fx="none") for k in range(6)]
    shots[1]["move"] = "push_in"
    shots[2]["fx"] = "accent"
    assert sequence.candidates(shots, 5)[0][1] == 4
    shots[4]["take"] = "manual"
    shots[2]["status"] = "accepted"
    assert not sequence.candidates(shots, 5)
    assert [v[1] for v in sequence.candidates(shots, 5, True)] == [1]


@pytest.mark.parametrize("kind", ["anchors", "ranges", "note", "take", "camera_reason", "effect_reason", "status"])
def test_protect_merge(ledger, kind):
    b = make(ledger)
    s = b["shots"][-1]
    s[kind] = {"anchors": ["a"], "ranges": ["b"], "status": "accepted"}.get(kind, "manual")
    assert not sequence.candidates(b["shots"], 0, True)


@pytest.mark.parametrize("field,value", [("move", "push_in"), ("fx", "accent")])
def test_motion_off_by_default(ledger, field, value):
    b = make(ledger)
    for s in b["shots"][-2:]:
        s["move"] = "hold"
        s["fx"] = "none"
    assert len(sequence.candidates(b["shots"], 0)) == 1
    b["shots"][-1][field] = value
    assert not sequence.candidates(b["shots"], 0)
    assert len(sequence.candidates(b["shots"], 0, True)) == 1


@pytest.mark.parametrize("same,allow", [(False, True), (1, True), (True, "False")])
def test_wrong_permission(ledger, same, allow):
    b = make(ledger)
    with pytest.raises(PipelineError):
        sequence.propose(ledger, b, *ARGS, same, allow_motion=allow)
