"""The motion score is an editable candidate. It never publishes a finished pose track."""

import json
import subprocess
import sys

import numpy as np
import pytest

from daedalus.cli import main
from daedalus.contract import digest, read, write
from daedalus.performance.score import VERSION, score
from daedalus.physics.shooting import response, shoot


def serial(drive, drag=0.6):
    """Independent recurrence without the matrix form or any shooting boundaries."""
    omega = np.linspace(3.4, 1.8, 8) * 2 * np.pi
    spring = omega**2
    x, v = np.zeros(8), np.zeros(8)
    states = np.empty((len(drive) + 1, 16))
    states[0] = 0
    for i, u in enumerate(drive):
        a = spring * (np.r_[u, x[:-1]] - x) - 0.36 * omega * v
        a[:-1] += 0.2 * spring[1:] * (x[1:] - x[:-1])
        v += a / 240
        v /= 1 + drag * abs(v) / 240
        x += v / 240
        states[i + 1, :8], states[i + 1, 8:] = x, v
    return states


@pytest.mark.parametrize("length", [1, 479, 480, 481, 959, 960, 961, 1037, 2400, 14400])
def test_shooting_matches_serial_through_the_last_update(length):
    k = np.arange(length)
    drive = 0.031 * np.cos(0.042 * k) - 0.07 * np.exp(-(((k - 478) / 12) ** 2))
    result = shoot(drive)
    expected = serial(drive)
    np.testing.assert_allclose(result.state, expected[:-1], atol=1e-9, rtol=0)
    np.testing.assert_allclose(result.terminal, expected[-1], atol=1e-9, rtol=0)
    assert result.position_jump_mm <= 1e-7 and result.velocity_jump_mm_s <= 1e-7
    assert (result.passes > 1) == (length > 480)


def test_fixed_start_and_free_end_need_no_outer_tangents(monkeypatch):
    from daedalus.physics import shooting

    def unexpected(*args):
        pytest.fail("computed an unused tangent")

    # Two windows have one seam and no interior transition. A converged
    # first pass has no Newton update at all, even with many windows.
    monkeypatch.setattr(shooting.np, "tile", unexpected)
    assert shoot(np.full(960, 0.02)).passes == 2
    assert shoot(np.zeros(2400)).passes == 1


def test_forward_stitch_matches_weighted_equations_with_a_closed_prefix():
    from daedalus.physics.shooting import DT, LINKS, STEP, _stitch

    n, d = 4, 2 * LINKS
    gaps = np.sin(np.arange(n * d)).reshape(n, d) / 100
    gaps[0] = 0
    divisors = np.linspace(1, 1.01, 3 * (n - 1) * LINKS).reshape(3, n - 1, LINKS)
    # Independent dense reference for three ticks, four seams, non-uniform weights.
    system = np.eye(n * d)
    for i in range(n - 1):
        transition = np.eye(d)
        for step in divisors[:, i]:
            velocity = STEP / step[:, None] ** 2
            linear = np.vstack([np.eye(d)[:LINKS] + DT * velocity, velocity])
            transition = linear @ transition
        system[(i + 1) * d : (i + 2) * d, i * d : (i + 1) * d] = -transition
    weight = np.diag(np.linspace(0.5, 2, n * d))
    weighted = system.T @ weight
    expected = np.linalg.solve(weighted @ system, weighted @ gaps.ravel())
    starts = np.zeros((n + 1, d))
    _stitch(starts, gaps, divisors)
    np.testing.assert_array_equal(starts[:2], 0)
    np.testing.assert_allclose(starts[1:].ravel(), expected, atol=1e-12, rtol=0)


def test_dictionary_response_samples_different_links_before_each_tick():
    ticks = np.array([10, 0, 10, 1, 0, 25, 479, 480])
    links = np.array([2, 0, -1, 0, -1, 4, 7, 7])
    basis = np.column_stack([np.sin(0.052 * np.arange(481)), np.ones(481)])
    actual = response(basis, ticks, links)
    for column, drive in zip(actual.T, basis.T, strict=True):
        path = serial(drive, drag=0)
        expected = [drive[k] if link == -1 else path[k, link] for k, link in zip(ticks, links, strict=True)]
        np.testing.assert_allclose(column, expected, atol=1e-12, rtol=0)


def plan(**fields):
    return dict(schema_version=VERSION, units="m", rate=240, limit_m=0.25, **fields)


def test_recovers_known_atoms_and_checks_only_held_out_frames(tmp_path):
    t = np.arange(2347) / 240
    phase = (t - 2.6 + 2) % 4 - 2
    drive = (
        0.024 * np.sin(2 * np.pi * 1.15 * t)
        + 0.014 * np.cos(2 * np.pi * 2.35 * t)
        + 0.010 * np.sin(2 * np.pi * 0.55 * t)
        - 0.052 * np.exp(-((phase / 0.16) ** 2))
        - 0.055 * np.exp(-(((t - 7.4) / 0.16) ** 2))
    )
    x = serial(drive)[:-1, 1]
    known = [k for k in range(36, len(t), 30) if not 960 <= k <= 1440]
    obs = [[k, 1, x[k] + 0.0005 * np.sin(17.3 * (i + 1) + 31.7)] for i, k in enumerate(known)]
    check = [[k, 1, x[k]] for k in range(960, 1441)]
    path = tmp_path / "plan.json"
    write(path, plan(observations=obs, check=check))
    result = score(path, tmp_path / "fit")
    assert result["frames"] == len(t) == known[-1] + 1
    assert result["check"]["count"] == 481
    assert result["check"]["rmse_mm"] < 0.2
    assert min(result["check"]["linear_rmse_mm"], result["check"]["pchip_rmse_mm"]) > 30
    report = read(tmp_path / "fit/report.json")
    assert report["dictionary"] == 147 and report["observations"]["count"] == 62
    assert not report["accepted"] and not report["contacts_tested"]
    assert report["input_sha256"] == digest(path)
    coefficients = read(tmp_path / "fit/score.json")["coefficients"]
    assert coefficients == pytest.approx(
        {
            "sin(1.15Hz)": 0.024,
            "cos(2.35Hz)": 0.014,
            "sin(0.55Hz)": 0.010,
            "phrase4s(phase=2.60s)": -0.052,
            "accent(t=7.40s)": -0.055,
        },
        abs=0.001,
    )
    # Alter every held-out value and reverse the input. Neither can change the fit.
    write(path, plan(observations=obs[::-1], check=[[k, i, y + 1] for k, i, y in check]))
    changed = score(path, tmp_path / "changed")
    assert changed["check"]["rmse_mm"] > 990
    for name in ("preview.npz", "score.json"):
        assert digest(tmp_path / "changed" / name) == digest(tmp_path / "fit" / name) == report["files"][name]


def test_pins_are_saved_and_reported_but_never_refitted_on_replay(tmp_path, capsys):
    obs = [[k, -1, 0.04 * np.cos(2 * np.pi * 1.27 * k / 240)] for k in range(0, 1441, 6)]
    obs[49][2] += 0.15
    pins = [[97, 7, 0.18]]
    path = tmp_path / "plan.json"
    write(path, plan(frequencies_hz=[1.27], observations=obs, pins=pins))
    assert main(["score", str(path), str(tmp_path / "fit")]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["mode"] == "fit" and not first["accepted"]
    assert first["check"]["rmse_mm"] is None
    original = tmp_path / "fit/score.json"
    entry = read(original)
    assert entry["pins"] == pins
    assert entry["coefficients"]["cos(1.27Hz)"] == pytest.approx(0.04, abs=0.001)
    with np.load(tmp_path / "fit/preview.npz", allow_pickle=False) as preview:
        residual = abs(preview["position_m"][97, 7] - 0.18) * 1000
        assert first["pins"]["max_mm"] == pytest.approx(residual)
        assert residual > 100  # a free preview must disclose the deviation from the authored key
    assert main(["score", str(original), str(tmp_path / "copy")]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["mode"] == "replay" and replay["pins"] == first["pins"]
    for name in ("preview.npz", "score.json"):
        assert digest(tmp_path / "fit" / name) == digest(tmp_path / "copy" / name)
    entry["coefficients"] = {"cos(1.27Hz)": 0.01}
    write(path, entry)
    score(path, tmp_path / "edited")
    with np.load(tmp_path / "edited/preview.npz", allow_pickle=False) as preview:
        assert preview["drive_m"][0] == 0.01
    assert read(tmp_path / "edited/score.json")["pins"] == pins
    with pytest.raises(ValueError, match="new or empty"):
        score(path, tmp_path / "fit")
    assert digest(original) == digest(tmp_path / "copy/score.json")


def test_drag_sensitivity_matches_perturbations_across_a_seam():
    k = np.arange(721)
    drive = 0.025 * np.cos(k * 0.055) - 0.04 * np.sin(k * 0.03)
    directions = np.column_stack([np.cos(k * 0.04), np.sin(k * 0.027)])
    ticks = np.array([720, 0, 1, 479, 480, 481, 719])
    links = np.array([7, 1, 0, 7, 3, 5, 0])
    jac = response(directions, ticks, links, shoot(drive))
    eps = 1e-7
    for column, direction in zip(jac.T, directions.T, strict=True):
        before = serial(drive - eps * direction)[ticks, links]
        after = serial(drive + eps * direction)[ticks, links]
        np.testing.assert_allclose(column, (after - before) / (2 * eps), rtol=1e-6, atol=1e-7)


def test_tip_drag_does_not_add_spurious_terms_to_a_long_score(tmp_path):
    t = np.arange(60 * 240) / 240
    drive = 0.020 * np.cos(2 * np.pi * 1.55 * t) - 0.012 * np.sin(2 * np.pi * 2.15 * t)
    tip = serial(drive)[:-1, 7]
    path = tmp_path / "tip.json"
    write(path, plan(observations=[[k, 7, y] for k, y in enumerate(tip)]))
    target = tmp_path / "fit"
    # Set the BLAS thread budget in a fresh interpreter, just like the installed CLI.
    subprocess.run([sys.executable, "-m", "daedalus", "score", str(path), str(target)], check=True)
    assert read(target / "score.json")["coefficients"] == pytest.approx(
        {"cos(1.55Hz)": 0.020, "sin(2.15Hz)": -0.012}, abs=1e-8
    )
    with np.load(target / "preview.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(z["position_m"][:, 7], tip, atol=1e-7, rtol=0)


def test_empty_model_does_not_invent_an_event(tmp_path):
    path = tmp_path / "plan.json"
    write(path, plan(observations=[[0, 7, 0], [960, 7, 0]], check=[[555, 7, -0.12]]))
    result = score(path, tmp_path / "still")
    assert result["terms"] == 0 and result["check"]["rmse_mm"] == 120
    assert result["check"]["linear_rmse_mm"] == result["check"]["pchip_rmse_mm"] == 120
    with np.load(tmp_path / "still/preview.npz", allow_pickle=False) as z:
        assert not any(z[name].any() for name in z.files)


@pytest.mark.parametrize(
    "fields",
    [
        {"units": "cm"},
        {"rate": 30},
        {"limit_m": 0},
        {"limit_m": True},
        {"ghost": 1},
        {"frequencies_hz": [0]},
        {"frequencies_hz": [120]},
        {"frequencies_hz": [1, 1.0]},
        {"frequencies_hz": [1.102]},
        {"frequencies_hz": []},
        {"observations": [[0, 0, 0]]},
        {"observations": [[True, 0, 0], [2, 0, 0]]},
        {"observations": [[0, -2, 0], [1, 8, 0]]},
        {"observations": [[0, 1, 0], [14400, 1, 0]]},
        {"observations": [[0, -1, False], [1, 0, 0]]},
        {"observations": [[0, 0], [1, 0, 0]]},
        {"pins": [[0, 0, 0]]},
        {"check": [[4, 1, 0]]},
        {"check": [[5, 0, 0]]},
        {"check": [[3, 1, 0]]},
        {"coefficients": {}},
        {"frames": 40},
    ],
)
def test_rejects_invalid_observations_and_holdout_leaks(tmp_path, fields):
    path = tmp_path / "plan.json"
    write(path, plan(observations=[[0, 0, 0], [4, 0, 0]]) | fields)
    with pytest.raises(ValueError):
        score(path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "fields",
    [
        {"coefficients": {"sin(6.00Hz)": 0.01}},
        {"coefficients": {"sin(0.25Hz)": 1}},
        {"coefficients": {"cos(0.25Hz)": 0.15, "cos(0.35Hz)": 0.15}},
        {"coefficients": {"sin(0.25Hz)": True}},
        {"frames": 14401},
        {"frames": 1},
        {"pins": [[20, 0, 0]]},
        {"check": []},
        {"coefficients": []},
    ],
)
def test_replay_does_not_bypass_amplitude_or_format_checks(tmp_path, fields, capsys):
    path = tmp_path / "score.json"
    write(path, plan(frames=20, coefficients={}) | fields)
    assert main(["score", str(path), str(tmp_path / "bad")]) == 2
    assert not json.loads(capsys.readouterr().err)["ok"]
    assert not (tmp_path / "bad").exists()


def test_an_authored_point_keeps_its_full_weight_when_it_looks_like_a_glitch(tmp_path):
    ordinary = [[k, -1, 0] for k in range(0, 720, 12) if k != 240]
    spike = [240, -1, 0.12]
    path = tmp_path / "plan.json"
    write(path, plan(observations=[*ordinary, spike]))
    assert score(path, tmp_path / "glitch")["terms"] == 0
    write(path, plan(observations=ordinary, pins=[spike]))
    summary = score(path, tmp_path / "authored")
    assert summary["terms"] > 0 and summary["pins"]["max_mm"] < 60
    assert read(tmp_path / "authored/score.json")["pins"] == [spike]
