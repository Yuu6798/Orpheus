"""Exercise the tool boundary without importing either independent package."""

import json
import sys

import numpy as np
import pytest

pytest.importorskip("cv2")

from mv_pipeline.decompile import recast, sway
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256


def ledger(root):
    folder = root / "ledger"
    folder.mkdir()
    anchor = folder / "key_anchors.npz"
    anchor.write_bytes(b"sealed sparse anchors")
    src = dict(category="self_rendered", creator_signature="local regression", source_sha256="a" * 64, fps=24)
    table = dict(
        schema_version="orpheus-video-ledger/0.1", accepted=False, anchors_sha256=sha256(anchor),
        source_provenance=src, shots=[dict(shot_id=1, frame_range=[0, 9])],
    )
    atomic_json(folder / "video_ledger.json", table)
    track = root / "track.json"
    atomic_json(track, dict(schema_version="terpsichore-sway-track/1.0", source_sha256="a" * 64,
                            shot_id=1, limit_m=.2, observations=[[0, 1, 0], [8, 1, .002]]))
    return folder, track


def fake_engines(folder, track, case):
    calls = []
    wall = {"links": [4, 7], "lower_m": [[0, -.05], [100, -.04]]} if case in ("wall", "missed-wall") else None
    residual = .010 if case in ("failed", "missed-pin") else 0.
    common = dict(schema_version="daedalus-sway-score/1.0", frames=100, pins=[[90, 3, residual]],
                  wall=wall, pin_tolerance_mm=8.)

    def tool(binary, command, *args, **flags):
        calls.append(command)
        if command == "sway":
            assert binary == "terpsichore" and args[:2] == (folder, track)
            dest = args[2]
            dest.mkdir()
            atomic_json(dest / "plan.json", dict(
                **common, observed_frames=95, check=[] if case == "empty" else [[40, 1, .001], [97, -1, .002]],
            ))
            return dict(
                accepted=False, shot_id=1, frame_range=[0, 9], fps=[24, 1], frames=98 if case == "rate" else 100,
                track_sha256=sha256(track), ledger_sha256=sha256(folder / "video_ledger.json"),
                source_sha256="a" * 64, anchors_sha256=sha256(folder / "key_anchors.npz"),
                plan_sha256="f"*64 if case=="plan" else sha256(dest / "plan.json"),
            )
        assert binary == "daedalus" and command == "score" and flags == {"score_diagnostics": True}
        path, dest, flag, workers = args
        replay = len(calls) > 2
        assert flag == "--jobs" and workers == ("1" if replay else "2")
        dest.mkdir()
        if replay and case == "track":
            atomic_json(track, {})
        if replay and case == "changed-preview":
            (path.parent / "preview.npz").write_bytes(b"changed")
        if replay and case == "changed-report":
            atomic_json(path.parent / "report.json", {"accepted": True})
        if case == "branch-fallback":
            atomic_json(dest / "score.json", dict(common, drive_m=[0.0] * 100, settled_until_s=0.0, settled_until_tick=0))
        else:
            atomic_json(dest / "score.json", dict(common, coefficients={}))
        terminal = np.zeros(16)
        if wall:
            terminal[7] = -.042
        if case == "replay" and replay:
            terminal[0] = .01
        drive = np.zeros(100)
        position, velocity, control = np.zeros((3, 100, 8))
        if case == "bad-velocity":
            velocity[2, 6] = np.nan
        if case == "short-control":
            control = control[:-1]
        if case == "lost-control":
            np.savez(dest / "preview.npz", drive_m=drive, position_m=position, terminal=terminal, velocity_m_s=velocity)
        else:
            np.savez(dest / "preview.npz", drive_m=drive, position_m=position, terminal=terminal,
                     velocity_m_s=velocity, control_m_s2=control)
        if case == "corrupt-preview":
            (dest / "preview.npz").write_bytes(b"invalid archive")
        passed = case not in ("failed", "wall")
        files = {n: sha256(dest/n) for n in ("score.json", "preview.npz")}
        check = dict(count=1, rmse_mm=1., max_mm=1., linear_rmse_mm=2., pchip_rmse_mm=3., beats_both=True)
        future = dict(count=1, rmse_mm=2., max_mm=2.)
        if case=="loss":
            check.update(pchip_rmse_mm=.9, beats_both=False)
        if case == "bad-count":
            check["count"] = True
        if case == "bad-error":
            future["rmse_mm"] = 1.
        if case == "bad-baseline":
            check["linear_rmse_mm"] = True
            check["beats_both"] = False
        if case=="lying":
            check.update(pchip_rmse_mm=.9)
        if case == "empty":
            future = dict(count=0, rmse_mm=None, max_mm=None)
            check = dict(future, linear_rmse_mm=None, pchip_rmse_mm=None, beats_both=False)
        if case=="extra":
            (dest / "untracked").write_bytes(b"unexpected")
        replay_mode = "drive" if case == "branch-fallback" else "replay"
        report = dict(
            schema_version="daedalus-sway-score-report/1.0", input_sha256=sha256(path), files=files,
            accepted=False, technical_pass=passed, frames=100, mode=replay_mode if replay else "fit",
            terms=0, check=check, future_check=future, pins=dict(count=1, max_mm=residual*1000, rmse_mm=residual*1000),
            failures=[] if passed else ["wall_penetration" if wall else "pin_residual"],
            wall_tested=bool(wall), max_penetration_mm=2. if wall else None, contacts_tested=False,
            **({"settled_until_s": 0.0, "settled_until_tick": 0, "out_of_dictionary": True, "solver_mode": "branch_fallback:R_slow"} if case == "branch-fallback" else {}),
        )
        if case=="stale":
            report["input_sha256"]="e"*64
        if case=="stale-files":
            files["score.json"]="e"*64
        if case=="accepted":
            report["accepted"]=True
        if case=="false-pass":
            report["failures"]=["wall_penetration"]
        atomic_json(dest/"report.json", report)
        return dict(technical_pass=passed, ok=passed, accepted=False)
    return tool, calls


def invoke(ledger, track, out):
    return sway.compile_score(ledger, track, out, terpsichore="terpsichore", daedalus="daedalus", jobs=2)


@pytest.mark.parametrize("case", ["match", "loss", "empty", "failed", "wall", "branch-fallback"])
def test_preserve_source_and_replay_entire_clip_before_publishing(tmp_path, monkeypatch, case):
    folder, track = ledger(tmp_path)
    signature = sha256(folder / "video_ledger.json")
    tool, calls = fake_engines(folder, track, case)
    monkeypatch.setattr(sway, "run", tool)
    dest = tmp_path / "new"
    summary = invoke(folder, track, dest)
    assert sha256(folder / "video_ledger.json") == signature
    assert calls == ["sway", "score", "score"]
    assert summary["technical_pass"] == (case not in ("failed", "wall"))
    assert summary["accepted"] is False and summary["replay_verified"] and not summary["contacts_tested"]
    assert summary["recommendation"] == ("review_candidate" if case in ("match", "branch-fallback") else "keep_source")
    if case == "branch-fallback":
        assert summary["settled_until_s"] == 0.0 and summary["out_of_dictionary"] is True
        assert summary["solver_mode"] == "branch_fallback:R_slow"
    record = read_json(dest / "score_ledger.json")
    assert record["provenance"]["track_sha256"] == sha256(track)
    assert record["frames"] == 100 and record["fps"] == [24,1]
    actual = {p.relative_to(dest).as_posix():sha256(p) for p in dest.rglob("*") if p.is_file()}
    assert actual.pop("score_ledger.json") and actual == record["files"] and len(actual) == 4
    with pytest.raises(PipelineError):
        invoke(folder, track, dest)


@pytest.mark.parametrize("case", [
    "wrong-source", "tampered-anchors", "rate", "plan", "track", "changed-preview", "changed-report",
    "replay", "extra", "stale", "stale-files", "accepted", "false-pass", "lying",
    "missed-pin", "missed-wall", "bad-count", "bad-error", "bad-baseline",
    "lost-control", "bad-velocity", "short-control", "corrupt-preview",
])
def test_mismatched_input_or_replay_leaves_no_partial_output(tmp_path, monkeypatch, case):
    folder, track = ledger(tmp_path)
    if case=="wrong-source":
        atomic_json(track, {**read_json(track), "source_sha256":"b"*64})
    if case=="tampered-anchors":
        (folder / "key_anchors.npz").write_bytes(b"old cache")
    tool, calls = fake_engines(folder, track, case)
    monkeypatch.setattr(sway,"run",tool)
    with pytest.raises(PipelineError):
        invoke(folder, track, tmp_path / "new")
    assert not (tmp_path / "new").exists() and not list(tmp_path.glob(".ledger-*"))
    if case in ("wrong-source", "tampered-anchors"):
        assert not calls


def test_diagnostic_exception_only_applies_to_an_explicit_score_failure(monkeypatch):
    monkeypatch.setattr(recast, "run_captured", lambda *args, **kw: type("Result", (), dict(
        stdout=json.dumps(dict(ok=False, technical_pass=False, accepted=False, command="score")),
        stderr="", returncode=1)))
    assert recast.run(sys.executable, "score", score_diagnostics=True)["technical_pass"] is False
    for op in ("recast", "sway", "score"):
        with pytest.raises(PipelineError):
            recast.run(sys.executable, op, score_diagnostics=op!="score")
