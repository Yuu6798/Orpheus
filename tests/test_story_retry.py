"""Synthetic partial previews. All enabled recovery is explicit and audited."""

from copy import deepcopy

import pytest
from test_story import params, preview_for_scene, reseal

from mv_pipeline.io import PipelineError
from mv_pipeline.story import clock_repair, connector, timing


def quote(kind="full"):
    q = preview_for_scene()
    sections: list[dict] = [dict(start=0, end=4, label="low"), dict(start=4, end=8, label="high")]
    q.update(
        seconds=8,
        paid=False,
        detected=dict(duration=8, beats=[dict(time=6, downbeat=True)]),
        score=dict(offset=0, duration=None, song_end=8, sections=sections),
    )
    if kind in ("hole", "tail", "omitted"):
        i = 0 if kind == "hole" else 1
        delta = 18 if kind == "omitted" else 10
        seg = q["segments"][i]
        seg["trim_frames"] -= delta
        seg["shots"][-1]["frames"] -= delta
        if kind == "omitted":
            sections[-1]["end"] = 8 - delta / 24
    return q


def replay(rows):
    request = {"storyboard": {"panels": quote()["storyboard"]["panels"]}, "seed": 0}
    return clock_repair.preview(request, lambda _: rows.pop(0), "a" * 64, 48000 * 8, 48000)


@pytest.mark.parametrize("kind", ["hole", "tail", "omitted"])
def test_only_a_complete_response_survives(kind):
    raw = quote(kind)
    packet = replay([raw, quote()])
    assert packet["runs"] == replay([quote()])["runs"]
    assert "clock_repair" not in replay([quote()])
    assert timing.validate(packet) == 192
    rows = packet["clock_repair"]["attempts"]
    assert len(rows) == 2 and rows[0]["gaps"] and not rows[1]["gaps"]
    assert rows[1]["sections"][-1]["start"] == {"hole": 86 / 24, "tail": 6, "omitted": 4}[kind]
    if kind == "hole":
        with pytest.raises(PipelineError):
            timing.compact(timing.source(raw, "a" * 64))


@pytest.mark.parametrize(
    "bad",
    [
        "text",
        "shot",
        "boundary",
        "missing",
        "clock",
        "paid",
        "prompt",
        "offset",
        "label",
        "start",
        "overlap",
        "tail",
    ],
)
def test_even_incomplete_intermediate_results_are_checked_before_requery(bad):
    first = quote("hole")
    if bad == "text":
        first["storyboard"]["panels"][0]["direction"] = "different"
        for p in first["storyboard"]["passages"]["seg000"]:
            p["direction"] = "different"
    elif bad == "shot":
        first["segments"][0]["shots"][0]["n"] = 3
    elif bad == "boundary":
        first["segments"][0]["shots"][-1]["frames"] -= 1
    elif bad == "missing":
        first["segments"][0]["trim_frames"] -= 14
    elif bad == "clock":
        first["seconds"] = 7.5
    elif bad == "paid":
        first["paid"] = True
    elif bad == "prompt":
        first["prompts"] = []
    elif bad == "offset":
        first["score"]["offset"] = 1
    elif bad == "label":
        first["score"]["sections"][0]["label"] = "arbitrary"
    elif bad == "start":
        first["segments"][0]["song_start_frame"] = 1
    elif bad == "overlap":
        first["segments"][1]["song_start_frame"] = 84
    else:
        first = quote("tail")
        first["detected"]["beats"] = []
    rows = [first, quote()]
    with pytest.raises(PipelineError):
        replay(rows)
    assert len(rows) == 1


def test_retry_limit_and_no_repeating_sections():
    assert len(replay([quote("omitted"), quote("tail"), quote()])["clock_repair"]["attempts"]) == 3
    for rows in (
        [quote("omitted"), quote("omitted"), quote()],
        [quote("omitted"), quote("tail"), quote("hole"), quote()],
    ):
        with pytest.raises(PipelineError):
            replay(rows)
        assert len(rows) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"sections": [dict(start=0, label="low", path="unrelated")]},
        {"sections": [dict(start=0, label="low"), dict(start=0.99 / 2, label="high")]},
        {"sections": [dict(start=0, label="low")], "request": {}},
        {"sections": [dict(start=-0.1, label="low")]},
        {"sections": []},
    ],
)
def test_only_section_edits_are_allowed(change):
    with pytest.raises(PipelineError):
        clock_repair.check_edits(change)
    with pytest.raises(PipelineError):
        clock_repair.preview({"score_edits": change}, lambda _: None, "a" * 64, 48000, 48000)


def test_retry_cache_separation_and_binding(tmp_path):
    args = params(tmp_path)
    packet = replay([quote("hole"), quote()])
    args["preview"] = lambda req: packet
    with pytest.raises(PipelineError):
        connector.obtain(**args)
    args["engine"]["clock_policy"] = clock_repair.POLICY
    p, first = connector.obtain(**args)
    assert first["calls"] == 2 and p == packet
    p, again = connector.obtain(**args)
    assert again["calls"] == 0 and p == packet
    args["request"]["seed"] = 2
    with pytest.raises(PipelineError):
        connector.obtain(**args)


@pytest.mark.parametrize("key", ["frames", "policy", "gaps", "last", "hash", "sections", "count"])
def test_invalid_receipts_do_not_get_read_back_even_if_resealed(key):
    original = replay([quote("tail"), quote()])
    proof = deepcopy(original["clock_repair"])
    rows = proof["attempts"]
    if key == "frames":
        proof["frames"] += 1
    elif key == "policy":
        proof["policy"] = "wrong"
    elif key == "last":
        rows[-1]["gaps"] = [[190, 192]]
    elif key == "gaps":
        rows[0]["gaps"] = [[40, 64]]
    elif key == "hash":
        rows[0]["preview_sha256"] = ""
    elif key == "sections":
        rows[1]["sections"][0]["label"] = "unknown"
    else:
        proof["attempts"] = []
    with pytest.raises(PipelineError):
        timing.validate(reseal(original, clock_repair=proof))


def paired():
    d = quote()
    last = d["segments"][-1]
    # Leave enough material in the last shot, independent of the fixture's partition.
    length = last["trim_frames"] - 45
    last["trim_frames"] = length
    last["shots"] = [dict(last["shots"][0], start_frame=0, frames=length)]
    d["storyboard"]["passages"]["seg001"] = [d["storyboard"]["passages"]["seg001"][0]]
    sections = d["score"]["sections"]
    sections[-1]["end"] = 147 / 24
    d["detected"]["sections"] = deepcopy(sections)
    beat = [{"time": t / 24, "downbeat": t == 170} for t in [0, 147, 160, 170, 181]]
    d["detected"]["beats"] = beat
    d["score"]["beats"] = deepcopy(beat)
    return d


def test_two_discarded_slices_do_not_authorize_padding():
    raw = paired()
    with pytest.raises(PipelineError):
        clock_repair.gaps(raw, 192)
    with pytest.raises(PipelineError, match="元の解析"):
        replay([raw, quote()])
    complete = quote()
    complete["detected"] = deepcopy(raw["detected"])
    packet = replay([raw, complete])
    proof = packet["clock_repair"]
    assert proof["policy"] == clock_repair.TAIL_PAIR
    assert proof["attempts"][0]["gaps"] == [[147, 192]]
    assert proof["attempts"][0]["terminal_split"] == 170
    assert packet["runs"] == replay([quote()])["runs"]
    assert timing.validate(packet) == 192
    for split in [169 - 1, True, 171, 0, 191]:
        broken = deepcopy(packet)
        broken["clock_repair"]["attempts"][0]["terminal_split"] = split
        with pytest.raises(PipelineError):
            clock_repair.verify(broken, 192)
    with pytest.raises(PipelineError):
        replay([quote("omitted"), raw, quote()])


@pytest.mark.parametrize(
    "bad", ["extra", "missing", "different", "start", "score", "long", "repeat", "unsorted", "earlier"]
)
def test_no_relaxation_for_arbitrary_gaps(bad):
    d = paired()
    if bad == "different":
        d["score"]["beats"][1]["time"] += 1 / 24
    if bad == "score":
        d["score"]["sections"][-1]["label"] = "mid"
    if bad == "long":
        d["segments"][-1]["trim_frames"] -= 2
    if bad == "earlier":
        d["segments"][-1]["song_start_frame"] += 25
    for row in ("score", "detected"):
        beats = d[row]["beats"]
        if bad == "extra":
            beats.insert(3, {"time": 169 / 24})
        if bad == "missing":
            beats.pop(3)
        if bad == "start":
            beats.pop(1)
        if bad == "repeat":
            beats.append(beats[-1])
        if bad == "unsorted":
            beats.reverse()
    with pytest.raises(PipelineError):
        replay([d, quote()])


@pytest.mark.parametrize("field", ["beats", "tempo", "sections"])
def test_retry_does_not_assume_cached_analysis_is_the_same(field):
    first = quote("hole")
    next_quote = quote()
    if field == "beats":
        next_quote["detected"]["beats"][0]["time"] += 1 / 24
    elif field == "tempo":
        first["detected"]["tempo"] = 120
        next_quote["detected"]["tempo"] = 121
    else:
        next_quote["detected"]["sections"] = []
    with pytest.raises(PipelineError, match="元の解析"):
        replay([first, next_quote])
    ordered = quote()
    ordered["detected"] = dict(reversed(list(first["detected"].items())))
    assert timing.validate(replay([first, ordered])) == 192
