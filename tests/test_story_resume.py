"""Offline checks of the optional restart example. No Mondo installation or live service."""

import runpy
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from mv_pipeline.io import PipelineError
from mv_pipeline.story.common import digest, seal


@pytest.fixture
def resume_example(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    env = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/story/resume/bridge.py"))
    engine = dict(version="1.12.6", commit=env["COMMIT"], models_sha256="1" * 64, settings_sha256="2" * 64)
    panel = {"direction": "窓の光を残す"}
    request = dict(
        kind="video",
        title="試験",
        song="song.wav",
        direction="",
        seed=0,
        render_seed=0,
        backend="local_h3",
        aspect="16:9",
        beats_per_bar=4,
        bars_per_phrase=8,
        analysis_driver="mix",
        vocab_selection="legacy",
        style_id="daylight",
        storyboard={"enabled": True, "mode": "narrative", "panels": [panel.copy()]},
    )
    quote = dict(
        paid=False,
        estimate_usd=0,
        analysis={"private": True},
        segments=[
            dict(
                index=0,
                song_start_frame=0,
                trim_frames=96,
                gen_frames=104,
                shots=[dict(n=1, start_frame=0, frames=96)],
            )
        ],
        storyboard=dict(
            panels=[panel.copy()],
            passages={"seg000": [dict(shot=1, panel=1, direction=panel["direction"], start_seconds=0.0)]},
        ),
    )
    return env, request, engine, quote, digest("audio")


def test_resume_exact_parent_clock_and_input_scope(resume_example):
    tool, req, engine, quote, h = resume_example
    parent = tool["capture"](req, engine, quote, h)
    assert set(parent["record"]) == {"schema", "audio_sha256", "fps", "segments", "storyboard"}
    assert "analysis" not in parent["record"] and "estimate_usd" not in parent
    assert tool["match"](parent, req, h) == ""
    edit = deepcopy(req)
    edit["storyboard"]["panels"][0]["direction"] = "窓の光から離れる"
    assert tool["match"](parent, edit, h) == ""
    assert tool["match"](parent, req, digest("different")) == "changed_recording"
    assert tool["match"](parent, dict(req, aspect="1:1"), h) == "changed_conditions"
    assert tool["match"](parent, dict(req, direction="全体を変更"), h) == "changed_conditions"
    assert tool["match"](parent, dict(req, style_id="night"), h) == "changed_conditions"
    assert tool["match"](parent, dict(req, unknown="future"), h) == "changed_conditions"
    assert (
        tool["match"](parent, dict(req, storyboard=dict(req["storyboard"], panels=[{"direction": "a"}] * 25)), h)
        == "changed_conditions"
    )
    parent.pop("digest")
    parent["adapter"] = digest("older")
    assert tool["match"](seal(parent), req, h) == "changed_adapter"


@pytest.mark.parametrize(
    "change", ["digest", "length", "direction", "model", "version", "source", "count", "clock"]
)
def test_resume_no_silent_repair(resume_example, change):
    tool, req, engine, quote, h = resume_example
    p = tool["capture"](req, engine, quote, h)
    if change == "digest":
        p["digest"] = "a" * 64
    else:
        if change == "length":
            p["ticks"]["runs"][0][0][1] += 1
        if change == "direction":
            p["request"]["storyboard"]["panels"][0]["direction"] = "月明かり"
        if change == "model":
            p["engine"]["models_sha256"] = "3" * 64
        if change == "version":
            p["engine"]["version"] = "1.12.7"
        if change == "source":
            p["record"]["segments"][0]["shots"][0]["camera"] = "different"
        if change == "count":
            p["record"]["storyboard"]["passages"]["seg000"] = []
        if change == "clock":
            p["record"]["fps"] = 25
        p.pop("digest")
        p = seal(p)
    with pytest.raises(PipelineError):
        tool["verify"](p)


@pytest.mark.parametrize("flag", [{"paid": True}, {"id": "not-a-preview"}, {"prompts": []}, {"paid": None}])
def test_resume_reject_untrusted_response_shapes(resume_example, flag):
    tool, req, engine, quote, h = resume_example
    with pytest.raises(PipelineError):
        tool["capture"](req, engine, {**quote, **flag}, h)
