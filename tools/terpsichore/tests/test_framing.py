"""Fixed-pose suggestions use the trimmed take and preserve motion, calibration and replay."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_wrist_alignment import arm_bind

from terpsichore.camera import Camera
from terpsichore.clock import variable
from terpsichore.framing import _fit, advise, validate
from terpsichore.jobs import JOB, Job, read, write
from terpsichore.motion import DIGITS, SIDES
from terpsichore.pipeline import freeze, replay, run, verify

VIEW = Camera(100, 0, 49.5, 49.5, 1, (100, 100))


def _options():
    return dict(offset_frames=1, shots=[dict(id="A", frames=1), dict(id="B", frames=2)],
                margin_px=4, threshold_px=1)


def _target():
    arm = ["Hand", "Forearm", "UpperArm", *(f"{d}{i}" for d in DIGITS for i in (1, 2))]
    names = [f"{joint}.{s}" for joint in arm for s in SIDES]
    points = np.zeros((5, len(names), 3))
    points[[0, 4], :, 1] = -1  # discard these impossible frames outside the edit
    points[2, names.index("Little2.L"), 0] = 0.48
    return dict(points=points, names=np.array(names))


def test_safe_margin_triggers_on_near_miss_only_in_affected_cut():
    options = _options()
    validate(options, VIEW)
    target = _target()
    result = advise(options, VIEW, target)
    assert result["take_frames"] == [1, 4] and not result["applied"]
    assert result["shots"] == [dict(id="B", **result["whole_edit"])]
    b = result["shots"][0]
    assert b["outside_frames"] == 0 and b["max_overflow_px"] == 0
    assert b["unsafe_frames"] == 1 and b["max_excess_px"] == 2
    assert b["zoom_out"]["focal_px"] == pytest.approx(100 * 46 / 48)
    assert b["move_back"]["distance_m"] == pytest.approx(48 / 46)
    for patch in (dict(margin_px=0), dict(threshold_px=2)):
        assert not advise({**options, **patch}, VIEW, target)["shots"]
    target["points"][1, 0, 1] = -1
    rows = advise(options, VIEW, target)["shots"]
    assert rows[0] == {"id": "A", "unavailable": "projection_plane"}
    assert rows[1] == b


def test_tilt_and_different_depths_both_suggestions_fit_on_reprojection():
    camera = replace(VIEW, center=31, horizon=64)
    pts = np.array([[[-0.31, -0.25, 0.5], [0.42, -0.7, 0.05]], [[0.8, 0, -0.6], [0.4, 0.2, 1.2]]])
    row = _fit(pts, camera, 5, 0)
    zoom = row["zoom_out"]
    wider = replace(camera, focal=zoom["focal_px"], horizon=zoom["horizon_px"])
    farther = replace(camera, distance=row["move_back"]["distance_m"])
    assert (wider.horizon - 49.5) / wider.focal == pytest.approx((camera.horizon - 49.5) / camera.focal)
    for suggestion in (wider, farther):
        xy = suggestion.project(pts)
        assert (xy >= 4.5).all() and (xy < 94.5).all()
        assert min(xy.min() - 4.5, 94.5 - xy.max()) < 0.001


def test_half_open_pixels_and_unsupported_optical_centre():
    pts = np.array([[[-0.5, 0, 0]], [[0.5, 0, 0]]])
    row = _fit(pts, VIEW, 0, 0)
    assert row["outside_frames"] == 1 and row["max_overflow_px"] == 0
    assert row["move_back"]["distance_m"] > 1
    failed = _fit(pts, replace(VIEW, center=-8), 0, 0)
    assert failed["unavailable"] == "recenter" and "zoom_out" not in failed


@pytest.mark.parametrize("invalid", [
    {"offset_frames": True}, {"margin_px": 50}, {"threshold_px": -2}, {"margin_px": float("nan")},
    {"shots": []}, {"shots": [{"id": "bad", "frames": False}]}, {"extra": True},
    {"shots": [dict(id="a", frames=1)] * 2}, {"shots": [dict(id="a", frames=36000)]},
])
def test_reject_incompatible_job_units(invalid):
    with pytest.raises(ValueError):
        validate({**_options(), **invalid}, VIEW)


def test_trim_cannot_exceed_actual_take():
    with pytest.raises(ValueError, match="exceed"):
        advise(dict(_options(), offset_frames=3), VIEW, _target())


def test_story_compiler_golden_runs_in_the_standalone_environment(tmp_path):
    # The producer checks this same file against the output of mv story compile.
    path = tmp_path / "job.json"
    path.write_bytes((Path(__file__).parent / "data/story_job.json").read_bytes())
    target = tmp_path / "target"
    target.mkdir()
    np.savez(target / "bind.npz", **arm_bind())
    write(target / "profile.json", dict(wrist_alignment="camera", clavicle_limit_deg=9))
    job = Job(path)
    assert job.camera is not None
    assert job.camera.parameters.tolist() == [300, 1, 89.5, 159.5, 2.8]
    take = tmp_path / "take"
    run(job, take)
    assert verify(take)["state_sha256"] == read(take / "run.json")["state_sha256"]
    assert read(take / "run.json")["frames"] == 300
    advice = read(take / "report.json")["retarget"]["wrist_alignment"]["framing"]["advice"]
    assert advice["take_frames"] == [52, 292] and advice["margin_px"] == 8
    assert [shot["id"] for shot in advice["shots"]] == ["s00000000", "s00000197"]


def test_story_measured_beats_run_on_the_written_seconds(tmp_path):
    path = tmp_path / "job.json"
    path.write_bytes((Path(__file__).parent / "data/story_job_measured.json").read_bytes())
    spec = read(path)
    take = tmp_path / "take"
    run(Job(path), take)
    times = np.array(spec["score"]["beat_times"])
    fps = spec["fps"][0]
    assert verify(take)["state_sha256"] and read(take / "run.json")["frames"] == round(times[-1] * fps)
    # The beat curve the dancer follows passes every written second (0.02 beats: linear reading between frames).
    beat = variable([Fraction(str(t)) for t in spec["score"]["beat_times"]], len(times) - 1, Fraction(fps)).beat
    reached = np.interp(times[:-1], np.arange(len(beat)) / fps, beat)
    np.testing.assert_allclose(reached, np.arange(len(times) - 1), atol=0.02)


def test_framing_is_fixed_pose_read_only_and_replayable(tmp_path):
    np.savez(tmp_path / "rig.npz", **arm_bind())
    write(tmp_path / "profile.json", dict(wrist_alignment="camera", clavicle_limit_deg=10))
    spec = dict(schema_version=JOB, mode="generate", fps=[24, 1], score=dict(beats=4, bpm=120),
                camera=[1700, 0.85, 319, 179.5, 2], pixels=[360, 640],
                inputs=dict(bind="rig.npz", profile="profile.json"))
    path = tmp_path / "job.json"
    write(path, spec)
    before = run(Job(path), tmp_path / "before")
    path = tmp_path / "hint.json"
    write(path, {**spec, "framing": dict(_options(), shots=[dict(id="chorus", frames=46)])})
    job = Job(path)
    take = tmp_path / "take"
    run(job, take)
    assert verify(take)["state_sha256"] == before["state_sha256"]
    assert read(path)["camera"] == spec["camera"]
    advice = read(take / "report.json")["retarget"]["wrist_alignment"]["framing"]["advice"]
    assert advice["shots"][0]["id"] == "chorus"
    assert advice["whole_edit"]["outside_frames"] <= 46 and advice["take_frames"] == [1, 47]
    assert replay(job, take, tmp_path / "replayed")["state_sha256"] == before["state_sha256"]
    assert read(tmp_path / "replayed/report.json") == read(take / "report.json")
    portable = freeze(job, take, tmp_path / "portable")
    assert run(portable, tmp_path / "moved")["state_sha256"] == before["state_sha256"]
    path = tmp_path / "null.json"
    write(path, {**spec, "framing": None})
    with pytest.raises(ValueError, match="framing"):
        Job(path)
    path = tmp_path / "old.json"
    write(path, {**spec, "schema_version": "terpsichore-job/0.2", "framing": _options()})
    with pytest.raises(ValueError, match="framing"):
        Job(path)
