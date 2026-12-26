"""Optional scene timing and fixed-count subdivision, with synthetic clocks only."""

import itertools
import random
from copy import deepcopy

import numpy as np
import pytest
from test_story import detailed, preview_for_scene, reseal, scene, timing, unlocked
from test_story import ledger as ledger

from mv_pipeline.io import PipelineError
from mv_pipeline.story import boards, connector, lyric_evidence, planner, replan, scene_time, structure
from mv_pipeline.story import timing as external
from mv_pipeline.story.metre import Metre
from mv_pipeline.story.shot_timing import _place


def _plan(ledger, data, m=None, **kwargs):
    return boards.prepare(ledger, data, m or detailed(), profile="balanced", **kwargs)


@pytest.mark.parametrize("mode", ["adaptive", "cuts", "scenes"])
def test_optional_clock_cannot_change_locks_and_fixed_instructions(ledger, mode):
    original = scene()
    analysis = detailed()
    old = _plan(ledger, original, analysis)
    data = dict(original, pacing=mode)
    proposed = _plan(ledger, data, analysis)
    assert not boards.check(ledger, proposed)["errors"]
    assert proposed == _plan(ledger, data, analysis)
    assert [p["start"] for p in proposed["panels"]] == [0, 120]
    assert [(s["start"], s["end"], s["move"]) for s in proposed["shots"] if s["ranges"]] == [(90, 120, "hold")]
    if mode != "scenes":
        assert len(proposed["shots"]) == len(old["shots"])
    if mode == "cuts":
        assert proposed["panels"] == old["panels"]
    assert _plan(ledger, original, analysis) == old


@pytest.mark.parametrize(
    "change",
    [
        {"pacing": None},
        {"pacing": True},
        {"pacing": "fast"},
        {"shot_count": 2},
        {"pacing": "scenes", "shot_count": 3},
        {"pacing": "cuts", "importance_mode": "accent"},
        {"pacing": "adaptive", "shot_count": 0},
        {"pacing": "adaptive", "shot_count": True},
        {"pacing": "adaptive", "shot_count": 1},
        {"pacing": "adaptive", "shot_count": 150},
        {"pacing": "adaptive", "shot_count": 2.5},
    ],
)
def test_bad_or_unavailable_count_fails(ledger, change):
    with pytest.raises(PipelineError):
        _plan(ledger, {**scene(), **change})


def test_profile_required_and_full_take_is_explicit(ledger):
    data = unlocked()
    data.update(panels=data["panels"][:1], pacing="adaptive", shot_count=1)
    with pytest.raises(PipelineError, match="profile"):
        boards.prepare(ledger, data, detailed())
    with pytest.raises(PipelineError, match="structure"):
        _plan(ledger, data, timing())
    single = _plan(ledger, data)
    assert len(single["shots"]) == 1
    assert single["shots"][0]["end"] == 240
    assert len(_plan(ledger, {**data, "shot_count": 8})["shots"]) == 8
    data.pop("shot_count")
    assert len(_plan(ledger, data)["shots"]) > 1
    data["ranges"] = [dict(id="stay", kind="still", start=0, end=240, intent="固定")]
    assert len(_plan(ledger, data)["shots"]) == 1
    with pytest.raises(PipelineError, match="shot_count"):
        _plan(ledger, dict(data, shot_count=2))


def test_budget_and_importance_have_distinct_effects(ledger):
    data: dict = dict(scene(), pacing="adaptive", importance_mode="accent", shot_count=18)
    data.pop("ranges")

    def compute(a, b):
        data["panels"][0]["importance"] = a
        data["panels"][1]["importance"] = b
        plan = _plan(ledger, deepcopy(data))
        assert [p["end"] for p in plan["panels"]] == [120, 240] and len(plan["shots"]) == 18
        return sum(s["panel"] == "A" for s in plan["shots"])

    assert compute(5, 1) > compute(3, 3) > compute(1, 5)
    data["panels"][0].update(weight=2)
    assert scene_time.priority(data, 0) == {"source": "weight", "units": 200}
    data["importance_mode"] = "ratio"
    assert scene_time.priority(data, 1)["units"] == 500
    data["importance_mode"] = "soft"
    assert scene_time.priority(data, 1)["units"] == 360


def test_form_is_an_explicit_heading_and_not_an_arbitrary_word(ledger):
    a, b = unlocked()["panels"]
    a["intent"] = "風の中のサビ色の小箱"
    b["intent"] = "旅の始まり\n楽節　Intro／A1／B1／ラスサビ"
    data = dict(unlocked(), pacing="scenes", panels=[a, b])
    p = _plan(ledger, data)["panels"]
    assert not p[0]["allocation"]["form"]
    assert p[1]["allocation"]["form"] == ["intro", "verse", "pre", "chorus"]
    assert p[0]["end"] < 120
    b["intent"] = "合図\n楽節　ブレイク"
    assert _plan(ledger, data)["panels"][0]["end"] > 120


@pytest.mark.parametrize("pacing", [None, "adaptive"])
def test_last_lyric_uses_the_rendered_end_even_if_audio_extends_past_it(ledger, tmp_path, pacing):
    # 8.01 seconds at 30 fps rounds to 240 frames. The exclusive lyric end would be 241.
    clock = reseal(timing(samples=64080, rate=8000), structure=detailed()["structure"])
    data = scene()
    data.update(link_lyrics=True, lyrics=[dict(id="tail", text="月明かり", start_s=7.95, end_s=8.01)])
    data["panels"][-1]["intent"] = "「月明かり」を待つ"
    if pacing:
        data["pacing"] = pacing
    board = _plan(ledger, data, clock)
    (link,) = board["panels"][-1]["lyric_links"]
    assert (link["start"], link["end"], link["status"]) == (239, 240, "covered")
    check = boards.check(ledger, board)
    assert not check["unknown"] and not check["errors"]
    ops = [dict(id=s["id"], status="accepted", take="ok") for s in board["shots"]]
    result = boards.revise(ledger, board, dict(base=board["digest"], changes=ops), tmp_path / "ok", "合成例")
    assert result["ready"] and not result["deferred"]
    for start, end in ((8, 8.01), (7.95, 8.02)):
        data["lyrics"][0].update(start_s=start, end_s=end)
        with pytest.raises(PipelineError, match="表示コマ"):
            _plan(ledger, data, clock)


def test_quote_repetition_requires_unique_ordered_evidence():
    def try_lines(words, panels):
        data = dict(
            link_lyrics=True,
            lyrics=[dict(id=str(i), text=t, start_s=i, end_s=i + 0.8) for i, t in enumerate(words)],
            panels=[dict(intent=f"「{s}」") for s in panels],
        )
        assert lyric_evidence.collect(data, 30)[1][0]["status"] == "ambiguous"
        return lyric_evidence.collect(dict(data, pacing="adaptive"), 30)[1][0]

    panels = ["東風", "月夜", "夕星"]
    row = try_lines(["月夜", "東風", "月夜", "夕星"], panels)
    assert row["via"] == "ordered" and row["line_ids"] == ["2"] and row["alternatives"] == ["0", "2"]
    assert try_lines(["東風", "月夜", "月夜", "夕星"], panels)["status"] == "ambiguous"
    assert try_lines(["月夜", "夕星", "月夜", "東風"], panels)["status"] == "ambiguous"
    assert try_lines(["月夜", "東風", "月夜", "夕星"], panels[:2])["status"] == "ambiguous"
    assert try_lines(["月夜", "東風", "月夜", "夕星"], [*panels, "月夜"])["status"] == "ambiguous"


@pytest.mark.parametrize("source", ["grid", "estimated", "unavailable"])
def test_evidence_is_separate_from_sealed_beat_grid(source):
    m = detailed()
    beats = list(range(1, 240, 12)) if source != "unavailable" else []
    a = reseal(
        m,
        beat_source=source,
        grid={"beats_per_bar": 3},
        beat_frames=beats,
        downbeat_frames=beats[::3],
        onset=[float(i % 12 == 5) for i in range(240)],
    )
    saved = deepcopy(a)
    x = Metre(a)
    assert saved == a
    if source != "estimated":
        assert x.source == "original"
        assert list(np.flatnonzero(x.beat)) == beats and list(np.flatnonzero(x.bar)) == beats[::3]
    else:
        assert x.source == "tracked" and np.mean([x.beat[f] for f in range(5, 240, 12)]) > 0.9
    assert np.all((0 <= x.pair) & (x.pair <= 1))


def test_local_changes_keep_the_rest_and_accepted_shots(ledger, tmp_path):
    data = dict(unlocked(), pacing="adaptive", shot_count=12)
    board = _plan(ledger, data)
    protected = board["shots"][0]
    destination = tmp_path / "accepted"
    boards.revise(
        ledger,
        board,
        dict(base=board["digest"], changes=[dict(id=protected["id"], status="accepted", take="one")]),
        destination,
        "fixture",
    )
    previous = boards.read_board(destination / "board.json")
    kept = _plan(ledger, data, keep=destination / "board.json")
    assert previous["shots"][0]["status"] == "accepted" and kept["shots"][0] == previous["shots"][0]
    cut = previous["shots"][5]
    f = (cut["start"] + cut["end"]) // 2
    addition = dict(data, anchors=[dict(id="fixed", frame=f, intent="入口")])
    changed, report = replan.prepare(ledger, previous, addition, cut["start"], previous["shots"][7]["end"], "hold")
    assert len(changed["shots"]) == 12 and f in {s["start"] for s in changed["shots"]}
    assert changed["shots"][:5] == previous["shots"][:5] and changed["shots"][8:] == previous["shots"][8:]
    assert not report["errors"] and report == boards.check(ledger, changed)


def test_local_offers_are_optional_and_do_not_cascade(ledger):
    m = detailed()
    req = external.source(preview_for_scene(), m["audio_sha256"])
    for total in (4, 9, 11, 28, 99):
        data = dict(scene(), pacing="adaptive", shot_count=total)
        base = _plan(ledger, data, m)
        proof = connector.Potential(0.46)
        assert _plan(ledger, data, m, advice=proof) == base
        assert _plan(ledger, data, m, advice=external.Advice(req, 0)) == base
        advice = external.Advice(req, 0.46)
        other = _plan(ledger, data, m, advice=advice)
        assert len(other["shots"]) == total and not boards.check(ledger, other)["errors"]
        assert other["panels"] == base["panels"]
        for a, b in zip(base["shots"], other["shots"], strict=True):
            assert a["panel"] == b["panel"] and 4 * abs(a["start"] - b["start"]) <= 30
            if a["basis"] != "music" or not proof.possible:
                assert a["start"] == b["start"]
        assert all(e["selected"] in {s["start"] for s in other["shots"]} for e in advice.events)


def test_pruned_paths_and_hard_slots_against_exhaustive_search():
    rng = random.Random(8321)
    for _ in range(100):
        n = rng.randrange(4, 17)
        count = rng.randrange(2, min(n, 5) + 1)
        p = [dict(id=str(i), intent="明け方", importance=rng.randint(1, 5)) for i in range(count)]
        l = rng.randrange(n - 1)
        r = rng.randint(l + 1, n)
        k = rng.randrange(count)
        anchors = [dict(frame=rng.randrange(n), panel=str(rng.randrange(count))) for _ in range(2)]
        data = dict(
            pacing="adaptive", panels=p, anchors=anchors, ranges=[dict(panel=str(k), kind="lock", start=l, end=r)]
        )

        def valid(path, k=k, l=l, r=r, anchors=anchors):
            return (
                path[k] <= l
                and path[k + 1] >= r
                and all(path[int(a["panel"])] <= a["frame"] < path[int(a["panel"]) + 1] for a in anchors)
            )

        possible = any(valid([0, *m, n]) for m in itertools.combinations(range(1, n), count - 1))
        analysis = reseal(timing(n * 1600), structure=structure.measure(np.zeros(n * 1600), 48000, 30, n))
        rhythm = planner.Rhythm(data, analysis, "balanced")
        if possible:
            assert valid([row["start"] for row in planner.panel_spans(data, rhythm)] + [n])
        else:
            with pytest.raises(PipelineError):
                planner.panel_spans(data, rhythm)
    for size in (6, 97, 2001):
        for total in (2, size // 2):
            points = _place(0, size, total, np.zeros(size), 2)
            assert len(points) == total + 1 and min(np.diff(points)) >= 2 and points[-1] == size
