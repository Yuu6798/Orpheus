"""Explicit music form cues are soft, unambiguous and optional."""

import pytest
from test_story import detailed, scene, unlocked
from test_story import ledger as ledger

from mv_pipeline.io import PipelineError
from mv_pipeline.story import boards, section_cues


def _matches(panels, labels):
    data = {
        "panels": [dict(intent="その場に立つ\n楽節　" + part) for part in panels],
        "lyrics": [dict(id=f"line{i}", section=label) for i, label in enumerate(labels)],
    }
    return {k: v["line"] for k, v in section_cues.match(data, [i * 9 for i in range(len(labels))]).items()}


@pytest.mark.parametrize(
    "panel,lyric",
    [
        ("A1", "Verse 1"),
        ("Ａメロ２", "v2"),
        ("Bメロ1", "Pre-Chorus 1"),
        ("B2", "pre2"),
        ("サビ1", "Chorus 1"),
        ("ラスサビ", "FinalChorus"),
        ("Last Chorus＋タグ", "大サビ"),
        ("Cメロ", "Bridge"),
    ],
)
def test_cross_language_exact_cues_only(panel, lyric):
    assert _matches(["Intro", panel], ["unknown", lyric, lyric]) == {1: "line1"}


@pytest.mark.parametrize(
    "panels,lyrics",
    [
        (["Intro", "A1"], ["verse 1", "chorus", "verse 1"]),
        (["Intro", "A1", "A1"], ["Verse1"]),
        (["A1", "サビ1"], ["Chorus1", "A1"]),
        (["Intro", "A1", "B1"], ["Pre1", "Verse1"]),
        (["Intro", "ブリッジ／サビ1"], ["Chorus1"]),
        (["Intro", "A1 後半"], ["Verse1"]),
        (["Intro", "A1"], ["Verse2"]),
        (["Intro", "B2"], ["Pre-Chorus"]),
        (["Intro", "サビ"], ["サビ1"]),
        (["Intro", "ラスサビ"], ["Chorus"]),
        (["Intro", "間奏"], ["間奏"]),
        (["A1／B1", "A1"], ["A1", "B1"]),
        (["Intro", "Verse 1 outside"], ["Verse1"]),
        (["Intro", "A1"], [""]),
    ],
)
def test_duplicates_unknown_numbers_inversions_and_partial_labels_abstain(panels, lyrics):
    assert not _matches(panels, lyrics)


def test_only_pairs_involved_in_inversion_are_excluded():
    assert _matches(["Intro", "A1", "B1", "サビ1", "ラスサビ"], ["Verse1", "Chorus1", "Pre1", "Final Chorus"]) == {
        1: "line0",
        4: "line3",
    }


def _scene():
    data = scene()
    data["panels"][0]["intent"] = "Form: Verse 1"
    data["panels"][1]["intent"] = "曲構成：サビ1"
    data["lyrics"][0]["section"] = "A1"
    data["lyrics"][1].update(start_s=3.4, section="Chorus 1")
    return dict(data, pacing="adaptive", section_cues=True)


def test_cue_cannot_override_a_hard_start_or_still(ledger):
    data = _scene()
    b = boards.prepare(ledger, data, detailed(), profile="balanced")
    assert not boards.check(ledger, b)["errors"]
    right = b["panels"][1]
    assert right["allocation"]["section_cue"] == {"line": "second", "frame": 102, "section": "Chorus 1"}
    assert right["start"] == 120
    assert [(s["start"], s["end"]) for s in b["shots"] if s["ranges"]] == [(90, 120)]
    data["panels"][1].pop("start")
    data.pop("anchors")
    data["ranges"][0].pop("panel")
    c = boards.prepare(ledger, data, detailed(), profile="balanced")
    assert all(not 90 < s["start"] < 120 for s in c["shots"])
    assert not boards.check(ledger, c)["errors"]


def test_form_label_is_opt_in_and_cut_reward_is_independent(ledger):
    data = _scene()
    data.pop("ranges")
    data.pop("anchors")
    data["panels"][1].pop("start")
    labels = dict(data, section_cues=False)
    control = {k: v for k, v in labels.items() if k != "section_cues"}

    def plan(b):
        return boards.prepare(ledger, b, detailed(), profile="balanced")

    assert plan(control)["panels"] == plan(labels)["panels"]
    assert "section_cue" not in plan(labels)["panels"][1]["allocation"]
    a = plan(data)
    other = plan(dict(data, lyric_cuts=False))
    assert a["panels"] == other["panels"]
    assert len(a["shots"]) == len(other["shots"])
    assert other["brief"]["lyrics"] == data["lyrics"]
    assert not boards.check(ledger, other)["errors"]


@pytest.mark.parametrize(
    "change",
    [
        dict(pacing="cuts"),
        dict(section_cues=1),
        dict(section_cues="yes"),
        dict(lyrics=[]),
        dict(pacing="scenes", lyric_cuts=True),
        dict(lyric_cuts=None),
        dict(lyric_cuts=1),
    ],
)
def test_bad_switches_fail(ledger, change):
    with pytest.raises(PipelineError):
        boards.prepare(ledger, dict(_scene(), **change), detailed(), profile="balanced")


@pytest.mark.parametrize("bad", [False, None, {}, "", " " * 8, "A" * 81])
def test_section_must_be_a_short_label_when_used(ledger, bad):
    data = _scene()
    data["lyrics"][1]["section"] = bad
    with pytest.raises(PipelineError):
        boards.prepare(ledger, data, detailed(), profile="balanced")


def test_no_timed_lines_cannot_enable_the_switches(ledger):
    for name in ("section_cues", "lyric_cuts"):
        with pytest.raises(PipelineError):
            boards.prepare(
                ledger, dict(unlocked(), pacing="adaptive", **{name: True}), detailed(), profile="balanced"
            )
