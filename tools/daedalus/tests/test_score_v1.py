"""A deterministic 8 Hz inverse problem with a missing interval and a hidden future."""

import json
import math

import numpy as np
import pytest

from daedalus.cli import main
from daedalus.contract import digest, read, write
from daedalus.performance.inference import _bounded
from daedalus.performance.score import score
from daedalus.performance.score_v1 import VERSION
from daedalus.physics.controlled import controlled

COMMON = dict(schema_version=VERSION, rate=240, units="m", limit_m=0.25, frames=3360)
WALL = dict(links=[4, 5, 6, 7], lower_m=-0.22)
TERMS = {
    "sin(1.15Hz)": 0.024,
    "cos(2.35Hz)": 0.014,
    "sin(0.55Hz)": 0.010,
    "phrase4s(phase=2.60s)": -0.052,
    "accent(t=7.40s)": -0.055,
}
GLITCHES = {8: 0.115, 55: -0.130, 112: 0.108, 158: -0.122}


def save(path, **items):
    write(path, COMMON | items)
    return path


def example(novel):
    t = np.arange(3360) / 240
    u = (
        0.024 * np.sin(2 * np.pi * 1.15 * t)
        + 0.014 * np.cos(2 * np.pi * 2.35 * t)
        + 0.010 * np.sin(2 * np.pi * 0.55 * t)
        - 0.052 * np.exp(-((((t - 2.6 + 2) % 4 - 2) / 0.16) ** 2))
        - 0.055 * np.exp(-(((t - 7.4) / 0.16) ** 2))
    )
    if novel:
        u -= 0.058 * np.exp(-(((t - 12.4) / 0.16) ** 2))
    return controlled(u, links=(4, 5, 6, 7), lower=np.full(3361, -0.22), margin=0.002).state


def observations(gt):
    ticks = [k for k in range(36, 2376, 30) if not 960 <= k <= 1440]
    rows = []
    for i, k in enumerate(ticks, 1):
        for j, link in enumerate((1, 4, 7), 1):
            noise = 0.0005 * math.sin(17.3 * i + 31.7 * j) + GLITCHES.get(len(rows), 0.0)
            rows.append([k, link, float(gt[k, link]) + noise])
    assert len(rows) == 186
    return rows


def test_recover_contact_law_and_use_three_future_anchors_for_a_novel_accent(tmp_path):
    past = example(False)
    future = example(True)
    train = observations(past)
    gap = [[k, 7, float(past[k, 7])] for k in range(960, 1441)]
    future_rows = [[k, 7, float(future[k, 7])] for k in range(2400, 3360)]
    base = dict(wall=WALL, observations=train, observed_frames=2400)
    path = save(tmp_path / "plan.json", **base, check=gap + future_rows)
    fit = tmp_path / "inferred"
    result = score(path, fit, jobs=2)
    assert result["technical_pass"] and result["accepted"] is False
    report = read(fit / "report.json")
    assert report["outlier_rows"] == list(GLITCHES)
    assert report["seed_points"] == 62 and len(report["terms_per_step"]) == 4
    assert report["dictionary"] == 147 and report["terms"] == 5
    assert report["check"]["rmse_mm"] < 1.5 and report["check"]["beats_both"]
    assert 55 < report["future_check"]["rmse_mm"] < 70
    assert report["wall_tested"] and not report["contacts_tested"]
    assert report["max_penetration_mm"] == 0 and report["control_rms_m_s2"] > 0
    assert read(fit / "score.json")["coefficients"] == pytest.approx(TERMS, abs=0.0015)
    with np.load(fit / "preview.npz", allow_pickle=False) as out:
        error = out["position_m"][2400:, 7] - past[2400:, 7]
        assert np.mean(error**2) ** 0.5 < 0.0015
    # Only the author supplies evidence for the unknown, nonperiodic future.
    pin_ticks = (2952, 2988, 3024)
    pins = [[k, link, float(future[k, link])] for k in pin_ticks for link in (1, 4, 7)]
    revised = tmp_path / "edited"
    save(path, **base, pins=pins, check=gap + [r for r in future_rows if r[0] not in pin_ticks])
    score(path, revised)
    report = read(revised / "report.json")
    assert report["dictionary"] == 167 and report["terms"] == 6
    assert report["future_check"]["rmse_mm"] < 1.5 and report["pins"]["max_mm"] < 1.0
    assert report["outlier_rows"] == list(GLITCHES)
    assert report["technical_pass"] and report["max_penetration_mm"] == 0
    expected = TERMS | {"accent(t=12.40s)": -0.058}
    assert read(revised / "score.json")["coefficients"] == pytest.approx(expected, abs=0.0015)
    replay = tmp_path / "replay"
    score(revised / "score.json", replay, jobs=2)
    assert read(replay / "report.json")["files"] == report["files"]


def test_without_wall_or_held_out_win_no_claim_and_held_out_values_never_fit(tmp_path):
    train = [[0, -1, 0.0], [35, -1, 0.01], [80, -1, -0.003]]
    for i in range(2):
        path = save(
            tmp_path / "test.json",
            frames=96,
            observations=train,
            observed_frames=85,
            check=[[40, -1, 0.1 * i], [86, 7, 0.001 + i]],
        )
        root = tmp_path / str(i)
        score(path, root)
        r = read(root / "report.json")
        assert r["input_sha256"] == digest(path)
        assert r["check"]["count"] == 1 and r["future_check"]["count"] == 1
        assert r["max_penetration_mm"] is None and not r["wall_tested"]
    other = read(tmp_path / "0/report.json")
    assert other["files"] == r["files"] and other["future_check"] != r["future_check"]
    blank = save(tmp_path / "empty.json", frames=2, observations=[], pins=[[0, -1, 0], [1, -1, 0]])
    reply = score(blank, tmp_path / "empty")
    assert not reply["check"]["beats_both"] and reply["check"]["rmse_mm"] is None


@pytest.mark.parametrize("periodic", [False, True])
def test_loop_pin_checks_cover_every_lap_and_periodic_does_not_rewarm(tmp_path, periodic):
    path = save(
        tmp_path / "input.json",
        frames=180,
        coefficients={"cos(1.15Hz)": 0.04},
        laps=3,
        boundary="periodic" if periodic else "rest",
        pins=[[0, 0, 0]],
        pin_tolerance_mm=1.0,
    )
    target = tmp_path / "loop"
    result = score(path, target)
    assert result["pins"]["count"] == 3 and result["failures"] == ["pin_residual"]
    with np.load(target / "preview.npz", allow_pickle=False) as z:
        position = z["position_m"]
        assert position.shape == (540, 8)
        assert result["pins"]["max_mm"] == pytest.approx(max(abs(position[::180, 0])) * 1000)
        assert np.array_equal(position[:180], position[180:360]) == periodic
        if periodic:
            np.testing.assert_allclose(z["terminal"][:8], position[0], atol=1e-10, rtol=0)
        else:
            assert position[0, 0] == 0 and position[180, 0] != 0


def test_diagnostics_fail_the_cli_but_leave_replayable_evidence(tmp_path, capsys):
    path = save(
        tmp_path / "plan.json",
        frames=32,
        drive_m=[0.0] * 32,
        pins=[[3, -1, 0.1]],
        wall={"links": [7], "lower_m": [[0, 0.004], [16, -0.020], [32, -0.020]]},
    )
    target = tmp_path / "bad"
    assert main(["score", str(path), str(target), "--jobs", "2"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert not out["ok"] and not out["technical_pass"] and out["accepted"] is False
    assert set(out["failures"]) == {"pin_residual", "wall_penetration"}
    assert out["max_penetration_mm"] == pytest.approx(4.0)
    assert read(target / "report.json")["files"]["score.json"] == digest(target / "score.json")


@pytest.mark.parametrize("robust", [False, True])
def test_constrain_combined_drive_without_clipping_replay(robust):
    waves = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([0.07, 0.07])
    weights, active = _bounded(waves, y, np.eye(2), y, 0.1, robust=robust)
    assert active and np.max(abs(waves @ weights)) <= 0.1
    np.testing.assert_allclose(weights, [0.05, 0.05], atol=1e-8)


@pytest.mark.parametrize(
    "override",
    [
        dict(frames=True),
        dict(frames=1),
        dict(frames=14401),
        dict(laps=0),
        dict(laps=100000),
        dict(pins=[[16, 0, 0.0]]),
        dict(wall=dict(links=[2, 2], lower_m=-1)),
        dict(wall=dict(links=[True], lower_m=-1)),
        dict(wall=dict(links=[7], lower_m=[[0, -1], [15, -1]])),
        dict(wall=dict(links=[7], lower_m=[[0, -1], [3, 0], [3, 0], [16, 1]])),
        dict(wall=dict(links=[7], lower_m=[[0, -1], [16, -2]]), boundary="periodic"),
        dict(drive_m=[0.0] * 16),
        dict(observations=[]),
        dict(accepted=True),
        dict(profile="unknown"),
        dict(coefficients={"cos(1.15Hz)": 0.2, "cos(0.55Hz)": 0.2}),
        dict(coefficients={"accent(t=0.25s)": 0}),
        dict(observed_frames=15),
    ],
)
def test_reject_invalid_replay_and_never_publish(tmp_path, override):
    plan = save(tmp_path / "plan.json", **(dict(frames=16, coefficients={}) | override))
    with pytest.raises(ValueError):
        score(plan, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "override",
    [
        dict(pins=[[0, -1, 0]]),
        dict(check=[[0, 3, 0]]),
        dict(check=[[1, 3, 0]]),
        dict(observed_frames=14),
        dict(boundary="periodic"),
        dict(laps=2),
        dict(profile="sway"),
        dict(observations=[[1, 0, 0.1]]),
    ],
)
def test_no_future_leakage_or_invalid_fit_combinations(tmp_path, override):
    plan = save(tmp_path / "plan.json", **(dict(frames=16, observations=[[0, -1, 0.0], [14, -1, 0.0]]) | override))
    with pytest.raises(ValueError):
        score(plan, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("jobs", [True, 0, 9])
def test_worker_bounds(tmp_path, jobs):
    path = save(tmp_path / "plan.json", frames=2, coefficients={})
    with pytest.raises(ValueError, match="jobs"):
        score(path, tmp_path / "out", jobs=jobs)
