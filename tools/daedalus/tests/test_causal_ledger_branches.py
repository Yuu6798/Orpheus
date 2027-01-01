"""Tests for unified Laplace v1.1 Module 3: causal forward shooting, settled_until, and 3-branch fallback."""

from __future__ import annotations

import math

import numpy as np
import pytest

from daedalus.contract import read, write
from daedalus.performance.branches import (
    BRANCH_SPECS,
    _dual_basis,
    compute_settled_until,
    green_impulse,
    root_impulse,
    settled_until_tick,
)
from daedalus.performance.score import score
from daedalus.performance.score_v1 import VERSION
from daedalus.physics.controlled import forward_controlled
from daedalus.physics.shooting import DT, RATE, WINDOW

COMMON = dict(schema_version=VERSION, rate=RATE, units="m", limit_m=0.25, frames=3360)
WALL = dict(links=[4, 5, 6, 7], lower_m=-0.22)
GLITCHES = {8: 0.115, 55: -0.130, 112: 0.108, 158: -0.122}


def _base_drive(n: int = 3360) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / RATE
    return (
        0.024 * np.sin(2.0 * np.pi * 1.15 * t)
        + 0.014 * np.cos(2.0 * np.pi * 2.35 * t)
        + 0.010 * np.sin(2.0 * np.pi * 0.55 * t)
        - 0.052 * np.exp(-((((t - 2.6 + 2.0) % 4.0 - 2.0) / 0.16) ** 2))
        - 0.055 * np.exp(-(((t - 7.4) / 0.16) ** 2))
    )


def _observations(gt_state: np.ndarray) -> list[list[float]]:
    ticks = [k for k in range(36, 2376, 30) if not 960 <= k <= 1440]
    rows: list[list[float]] = []
    for i, k in enumerate(ticks, 1):
        for j, link in enumerate((1, 4, 7), 1):
            noise = 0.0005 * math.sin(17.3 * i + 31.7 * j) + GLITCHES.get(len(rows), 0.0)
            rows.append([k, link, float(gt_state[k, link]) + noise])
    return rows


def test_settled_until_horizon_alignment_and_validation():
    assert compute_settled_until(12.30, lookahead_s=1.0, segment_s=2.0) == 10.0
    assert compute_settled_until(0.5, lookahead_s=1.0, segment_s=2.0) == 0.0
    assert settled_until_tick(2952, lookahead_s=1.0) == (2400, 10.0)
    assert settled_until_tick(2400, lookahead_s=0.0) == (2400, 10.0)
    with pytest.raises(ValueError):
        compute_settled_until(5.0, lookahead_s=-0.1)
    with pytest.raises(ValueError):
        compute_settled_until(5.0, segment_s=0.0)
    with pytest.raises(ValueError):
        settled_until_tick(-1)


def test_forward_controlled_freezes_past_bits_and_matches_prefix_tail():
    u_base = _base_drive()
    wall = np.full(len(u_base) + 1, -0.22, dtype=np.float64)
    t = np.arange(len(u_base), dtype=np.float64) / RATE
    cut_seg = 5
    cut_tick = cut_seg * WINDOW  # 10.0 s

    base_motion, z_states = forward_controlled(
        u_base, links=(4, 5, 6, 7), lower=wall, margin=0.002, return_states=True
    )
    assert base_motion.position_jump_mm == 0.0
    assert base_motion.velocity_jump_mm_s == 0.0
    assert base_motion.penetration_mm == 0.0

    # Mutate drive strictly for t >= 10.0s with strong wall-hitting impulses.
    u_future = u_base.copy()
    u_future[cut_tick:] -= 0.09 * np.exp(-(((t[cut_tick:] - 12.2) / 0.14) ** 2))
    full_future = forward_controlled(u_future, links=(4, 5, 6, 7), lower=wall, margin=0.002)
    tail_future = forward_controlled(
        u_future,
        links=(4, 5, 6, 7),
        lower=wall,
        margin=0.002,
        start_seg=cut_seg,
        z_start=z_states[cut_seg],
        prefix=(base_motion.state[:cut_tick], base_motion.acceleration[:cut_tick]),
    )

    # 100% IEEE-754 bit identity on all ticks < settled_until (10.0s).
    np.testing.assert_array_equal(full_future.state[:cut_tick], base_motion.state[:cut_tick])
    np.testing.assert_array_equal(full_future.acceleration[:cut_tick], base_motion.acceleration[:cut_tick])
    # Tail shortcut matches full forward shooting bit-for-bit across the entire clip.
    np.testing.assert_array_equal(tail_future.state, full_future.state)
    np.testing.assert_array_equal(tail_future.acceleration, full_future.acceleration)
    np.testing.assert_array_equal(tail_future.terminal, full_future.terminal)


def test_dual_basis_matches_dense_green_matrix_and_is_strictly_causal():
    n_total = 480
    start_tick = 240
    nf = n_total - start_tick
    spec = BRANCH_SPECS[0]
    g = green_impulse(nf, dt=DT, omega=spec.omega, zeta=spec.zeta, k_spring=spec.k_spring)
    dense_B = np.zeros((n_total, nf), dtype=np.float64)
    for j in range(nf):
        dense_B[start_tick + j :, j] = g[: nf - j]

    h_resp = root_impulse(n_total)
    pin_ticks = np.array([300, 300, 360, 420], dtype=np.int64)
    pin_links = np.array([1, 7, 4, -1], dtype=np.int64)

    W_fast, K_fast = _dual_basis(n_total, start_tick, g, h_resp, pin_ticks, pin_links)
    P_dense = np.zeros((len(pin_ticks), nf), dtype=np.float64)
    for row, (tk, lk) in enumerate(zip(pin_ticks, pin_links, strict=True)):
        if lk == -1:
            P_dense[row] = dense_B[tk]
        else:
            P_dense[row] = h_resp[tk - 1 :: -1, lk] @ dense_B[:tk, :]
    W_dense = dense_B @ P_dense.T
    K_dense = P_dense @ P_dense.T

    assert not W_fast[:start_tick].any()
    np.testing.assert_allclose(W_fast, W_dense, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(K_fast, K_dense, atol=1e-13, rtol=1e-12)


def test_score_v1_unified_in_dict_and_out_of_dictionary_branches(tmp_path):
    u_base = _base_drive()
    t = np.arange(len(u_base), dtype=np.float64) / RATE
    wall_arr = np.full(len(u_base) + 1, -0.22, dtype=np.float64)
    past_motion = forward_controlled(u_base, links=(4, 5, 6, 7), lower=wall_arr, margin=0.002)
    obs = _observations(past_motion.state)

    # First run past-only baseline to obtain reference past arrays below settled_until (10.0s).
    past_plan = tmp_path / "past.json"
    write(past_plan, COMMON | dict(wall=WALL, observations=obs, observed_frames=2400))
    past_dir = tmp_path / "past_out"
    score(past_plan, past_dir)
    with np.load(past_dir / "preview.npz", allow_pickle=False) as z:
        past_pos = z["position_m"][:2400].copy()
        past_vel = z["velocity_m_s"][:2400].copy()
        past_ctrl = z["control_m_s2"][:2400].copy()

    cases = [
        ("in_dict", lambda: -0.058 * np.exp(-(((t - 12.40) / 0.16) ** 2)), False, 0, "mdl_dictionary", 2.0),
        ("slow_2x", lambda: -0.058 * np.exp(-(((t - 12.40) / 0.32) ** 2)), True, 1, "branch_fallback:R_slow", 12.0),
        (
            "shift_01s",
            lambda: -0.058 * np.exp(-(((t - 12.50) / 0.16) ** 2)),
            True,
            1,
            "branch_fallback:R_fast",
            30.0,
        ),
        (
            "move_hold",
            lambda: -0.058 * 0.5 * (1.0 + np.tanh((t - 12.40) / 0.10)),
            True,
            0,
            "branch_fallback:S_hold",
            10.0,
        ),
    ]
    base_pin_ticks = [int(round(s * RATE)) for s in (12.30, 12.45, 12.60)]

    for name, fn_w, expect_ood, min_huber_discards, expect_mode, max_rmse_mm in cases:
        sur = forward_controlled(u_base + fn_w(), links=(4, 5, 6, 7), lower=wall_arr, margin=0.002).state
        pins3 = [[tk, lk, float(sur[tk, lk])] for tk in base_pin_ticks for lk in (1, 4, 7)]
        future_check = [[k, 7, float(sur[k, 7])] for k in range(2400, 3360) if k not in base_pin_ticks]

        # Step A: 3 pins with branch_fallback=True discovers OOD + query_tick.
        plan3 = tmp_path / f"{name}_3.json"
        write(
            plan3,
            COMMON
            | dict(
                wall=WALL,
                observations=obs,
                observed_frames=2400,
                pins=pins3,
                check=future_check,
                branch_fallback=True,
                ood_threshold_mm=5.0,
            ),
        )
        out3 = tmp_path / f"{name}_out3"
        score(plan3, out3)
        rep3 = read(out3 / "report.json")
        assert rep3["accepted"] is False
        assert rep3["settled_until_s"] == 10.0
        assert rep3["settled_until_tick"] == 2400
        assert rep3["out_of_dictionary"] is expect_ood
        assert rep3["max_penetration_mm"] == 0.0

        if not expect_ood:
            assert rep3["solver_mode"] == expect_mode
            assert rep3["future_check"]["rmse_mm"] < max_rmse_mm
            assert "branch_fallback" not in rep3
            # Replay must match 1-bit.
            rep_dir = tmp_path / f"{name}_replay"
            score(out3 / "score.json", rep_dir)
            assert read(rep_dir / "report.json")["files"] == rep3["files"]
            continue

        # Step B: OOD case queries 4th pin at max-spread tick and switches to deterministic branch.
        assert rep3["raw_huber_would_discard_pins"] >= min_huber_discards
        query_tick = rep3["branch_fallback"]["query_tick"]
        assert query_tick is not None and query_tick > base_pin_ticks[-1]
        pins4 = pins3 + [[query_tick, lk, float(sur[query_tick, lk])] for lk in (1, 4, 7)]
        future_check4 = [row for row in future_check if row[0] != query_tick]

        plan4 = tmp_path / f"{name}_4.json"
        write(
            plan4,
            COMMON
            | dict(
                wall=WALL,
                observations=obs,
                observed_frames=2400,
                pins=pins4,
                check=future_check4,
                branch_fallback=True,
                ood_threshold_mm=5.0,
            ),
        )
        out4 = tmp_path / f"{name}_out4"
        score(plan4, out4)
        rep4 = read(out4 / "report.json")
        assert rep4["out_of_dictionary"] is True
        assert rep4["solver_mode"] == expect_mode
        assert rep4["max_penetration_mm"] == 0.0
        assert rep4["future_check"]["rmse_mm"] < max_rmse_mm
        assert rep4["branch_fallback"]["past_below_settled_byte_identical"] is True
        assert rep4["branch_fallback"]["accepted"] is False

        # Independent check against the past-only run: 100% IEEE-754 byte identity below 10.0s!
        with np.load(out4 / "preview.npz", allow_pickle=False) as z4:
            np.testing.assert_array_equal(z4["position_m"][:2400], past_pos)
            np.testing.assert_array_equal(z4["velocity_m_s"][:2400], past_vel)
            np.testing.assert_array_equal(z4["control_m_s2"][:2400], past_ctrl)

        # Replay of saved drive_m score.json must match 1-bit.
        rep_dir = tmp_path / f"{name}_replay4"
        score(out4 / "score.json", rep_dir)
        assert read(rep_dir / "report.json")["files"] == rep4["files"]

        # Default (branch_fallback=False) still flags out_of_dictionary without altering solver_mode.
        if name == "slow_2x":
            plan_default = tmp_path / "slow_default.json"
            write(
                plan_default,
                COMMON | dict(wall=WALL, observations=obs, observed_frames=2400, pins=pins3),
            )
            out_default = tmp_path / "slow_default_out"
            score(plan_default, out_default)
            rep_def = read(out_default / "report.json")
            assert rep_def["out_of_dictionary"] is True
            assert rep_def["solver_mode"] == "mdl_dictionary"
            assert "coefficients" in read(out_default / "score.json")


@pytest.mark.parametrize(
    "override",
    [
        dict(branch_fallback="yes"),
        dict(ood_threshold_mm=-1.0),
        dict(lookahead_s=-0.5),
        dict(settled_until_s=-1.0),
        dict(settled_until_tick=999),
        dict(settled_until_tick=True),
    ],
)
def test_reject_invalid_unified_score_options(tmp_path, override):
    plan = tmp_path / "bad.json"
    write(plan, COMMON | dict(frames=32, coefficients={}) | override)
    with pytest.raises(ValueError):
        score(plan, tmp_path / "out")
    assert not (tmp_path / "out").exists()
