"""Small, unrelated counterexamples for the optional suggestion pass."""

from copy import deepcopy

import pytest

from mv_pipeline.io import PipelineError
from mv_pipeline.story import continuity, intent, refine


def shot(i, asset="a", move="hold", **kw):
    return dict(
        id=f"s{i}",
        start=30 * i,
        end=30 * (i + 1),
        panel="p",
        status="proposed",
        asset=asset,
        move=move,
        ranges=[],
        anchors=[],
        **kw,
    )


def image(key, subjects=("t",), *, flag=None, verified=True):
    return {
        "sha256": key,
        "id": key,
        "features": {} if flag is None else {"t": {"wings": flag}},
        "verified": verified,
        "subjects": list(subjects),
    }


def directions(script, assets, *, second=False, hints=None, gate=None):
    people = {
        "t": {"id": "t", "name": "トキ", "kind": "character"},
        "n": {"id": "n", "name": "ナギ", "kind": "character"},
    }
    panel = {"id": "p", "intent": script, "subjects": ["t", "n"], "assets": list(assets)}
    lines = [{"id": "x", "text": "白い夜", "start_s": 1, "end_s": 2}]
    if second:
        lines.append({"id": "y", "text": "白い夜さえ", "start_s": 2, "end_s": 3})
    data = {"lyrics": lines, "panels": [panel]}
    hints = hints or {}
    links = intent.evidence(data, {"fps": 30, "frames": 90}, hints)
    return list(
        intent.requests(
            panel,
            {"start": 0, "end": 90},
            people,
            hints.get("labels", {}),
            assets if gate is None else gate,
            links[0],
            90,
        )
    )


def test_role_order_and_evidence_required():
    art = {"a": image("a"), "b": image("b", ["n", "t"]), "c": image("c", ["n"])}
    intent_text = "「白い夜」で二人を同じ画面へ。"
    (request,) = directions(intent_text, art)
    assert request["assets"] == ["b"] and request["frame"] == 30
    assert "defer" in directions(intent_text, art, gate={"a": art["a"]})[0]
    assert "defer" in directions(intent_text, {**art, "other": image("d", ["t", "n"])})[0]
    assert "defer" in directions(intent_text, art, second=True)[0]
    link = {"panel": "p", "quote": "白い夜", "line": "y"}
    (chosen,) = directions(intent_text, art, second=True, hints={"links": [link]})
    assert chosen["hint"] and chosen["frame"] == 60
    with pytest.raises(PipelineError):
        directions(intent_text, art, second=True, hints={"links": [{**link, "line": "z"}]})
    with pytest.raises(PipelineError):
        directions(intent_text, art, hints={"labels": {"z": ["森"]}})


@pytest.mark.parametrize(
    "clause",
    [
        "で足を止める",
        "で静止しない",
        "でカメラを止める？",
        "で固定するなら",
        "のあとに寄る",
        "で二人を映さない",
        "で寄る、または引く",
        "で音が止まる",
    ],
)
def test_no_guesses_for_negation_ambiguity_and_actor_movement(clause):
    assert "defer" in directions("「白い夜」" + clause, {"a": image("a")})[0]


def test_unique_tag_and_reveal_refuse_unproved_or_reverse_order():
    assets = {"a": image("a", flag=False), "b": image("b", flag=True)}
    cue = "「白い夜」で翼を見せる"
    assert directions(cue, assets)[0]["assets"] == ["a", "b"]
    assert "defer" in directions(cue, dict(reversed(list(assets.items()))))[0]
    labels = {"a": ["草原"]}
    tag = directions("「白い夜」で草原に寄る", assets, hints={"labels": labels})[0]
    assert tag["assets"] == ["a"] and tag["move"] == "push_in"
    assert "defer" in directions("「白い夜」で草原に寄る", assets, hints={"labels": labels}, gate={})[0]
    assert "defer" in directions("「白い夜」で草原を映す", assets, hints={"labels": {**labels, "b": ["草原"]}})[0]
    assert directions("「白い夜」の語尾で動きを止める", assets)[0]["frame"] == 59


def test_no_guess_on_interior_word_or_unrelated_feature_compound():
    art = {"a": image("a", flag=False), "b": image("b", flag=True)}
    assert "defer" in directions("「い夜」で翼を見せる", art)[0]
    assert "defer" in directions("「白い」の語尾で止める", art)[0]
    assert "defer" in directions("「白い夜」で両翼を見せる", art)[0]


def test_locked_boundaries_and_conflicting_requests():
    art = {"a": image("a"), "b": image("b")}
    panel = {"id": "p", "intent": "場面", "assets": ["a", "b"]}
    rows = [shot(i) for i in range(3)]
    before = deepcopy(rows)
    first = {"frame": 30, "assets": ["b"], "move": "push_in"}
    second = {"frame": 33, "assets": [], "move": "hold"}
    refine._scene(panel, rows, art, art, [first, second], (0, 90), False)
    assert rows == before and "defer" in first and "defer" in second
    for key, value in [
        ("status", "accepted"),
        ("anchors", ["a"]),
        ("ranges", ["b"]),
        ("take", "r"),
        ("note", "確認"),
        ("direction_basis", "manual"),
        ("camera_reason", "manual"),
        ("effect_reason", "manual"),
    ]:
        row = shot(1)
        row[key] = value
        assert continuity.protected(row, (0, 90))
    assert continuity.protected(shot(1), (31, 60))
    req = {"assets": ["a", "b"], "frame": 31}
    assert "defer" in refine._target(req, rows, (0, 90), None)[1]


def test_equal_hash_different_ids_and_avoid_repetitive_zoom():
    assets = {"a": image("one"), "b": image("one")}
    for n in (2, 3, 6):
        rows = [shot(i, "a" if i % 2 else "b") for i in range(n)]
        assert continuity.counts(rows, assets)["static"] == n - 1
        continuity.join(rows, assets, lambda s: True, 30)
        assert continuity.counts(rows, assets) == {"repeats": n - 1, "static": max(n - 3, 0), "zoom_jumps": 0}
        assert sum(r["move"] != "hold" for r in rows) <= 2
        prior = deepcopy(rows)
        continuity.join(rows, assets, lambda s: True, 30)
        assert prior == rows
    rows = [shot(0), shot(1)]
    continuity.join(rows, assets, lambda s: False, 30)
    continuity.join(rows, assets, lambda s: True, 60)
    assert rows == [shot(0), shot(1)]
    continuity.join(rows, assets, lambda s: s["id"] == "s1", 30)
    assert [r["move"] for r in rows] == ["hold", "push_in"]


@pytest.mark.parametrize("b", [image("b", flag=True), image("b", verified=False), image("b", ["n"])])
def test_alternates_must_match_cast_and_state(b):
    rows = [shot(0), shot(1)]
    assets = {"a": image("a"), "b": b}
    assert continuity.align(rows, list(assets), assets, {}, lambda *_: True, continuity=True) == ["a", "a"]
