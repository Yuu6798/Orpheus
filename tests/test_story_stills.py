import copy

import pytest

from mv_pipeline.io import PipelineError
from mv_pipeline.story import stills


def _board(*intervals):
    return {
        "brief": {
            "ranges": [{"id": "fixed", "kind": "still", "start": 20, "end": 40}],
            "lyrics": [{"id": str(i), "start_s": l, "end_s": r, "text": "g"} for i, (l, r) in enumerate(intervals)],
        },
        "music": {"fps": 30, "frames": 90},
        "shots": [{"id": "a", "start": 20, "end": 40, "move": "hold"}],
    }


def test_frame_hold_keeps_lyrics_and_records_only_draft_display_edits():
    b = _board((0, 0.8), (1.1, 2))
    before = copy.deepcopy(b)
    lines, shots, record = stills.prepare(b)
    assert not shots and lines == b["brief"]["lyrics"]
    assert [r["overlap_frames"] for r in record["stills"][0]["captions"]] == [4, 7]
    lines, shots, record = stills.prepare(b, ["fixed"])
    assert shots == {"a"} and b == before and record["original_lyrics"] == b["brief"]["lyrics"]
    assert [stills._span(line, 30, 90) for line in lines] == [(0, 20), (40, 60)]


def test_refuse_unknown_or_disappearing_line_and_do_not_move_full_line():
    with pytest.raises(PipelineError, match="ID"):
        stills.prepare(_board((0.1, 1)), ["missing"])
    with pytest.raises(PipelineError, match="消える"):
        stills.prepare(_board((0.8, 1)), ["fixed"])
    b = _board((0.001, 2))
    lines, _, info = stills.prepare(b, ["fixed"])
    assert info["rounding_offsets"] == [{"line": "0", "nearest": 0, "display": 1}]
    assert lines == b["brief"]["lyrics"] and info["stills"][0]["captions"][0]["action"] == "steady_caption"
