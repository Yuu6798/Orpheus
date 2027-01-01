"""Causal horizon (settled_until) and deterministic 3-branch out-of-dictionary fallback.

Implements the Module 3 specification (v1.1 / r2):
  1. compute_settled_until / settled_until_tick: conservative causal horizon aligned down to
     the 2-second shooting segment boundary so all ticks below settled_until stay 100%
     IEEE-754 bit-identical under future edits.
  2. Three deterministic causal Green-function branches (R_fast, R_slow, S_hold) whose impulse
     support is strictly zero for all ticks < start_tick.
  3. Minimum-L2-force regularized Picard + deterministic finite-difference Gauss-Newton solver
     in the exact causal dual basis (no rank-1 Broyden instability or BLAS non-determinism),
     used strictly as a fallback when protected author pins flag out_of_dictionary.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ..physics.shooting import DT, LINKS, RATE, ROOT, STEP, WINDOW, sample

DEFAULT_OOD_THRESHOLD_MM = 5.0
DEFAULT_LOOKAHEAD_S = 1.0
BRANCH_ORDER = ("R_fast", "R_slow", "S_hold")


@dataclass(frozen=True)
class BranchSpec:
    name: str
    omega: float
    zeta: float
    k_spring: float


BRANCH_SPECS: tuple[BranchSpec, ...] = (
    BranchSpec("R_fast", 10.5, 0.58, 10.5 * 10.5),
    BranchSpec("R_slow", 5.25, 0.58, 5.25 * 5.25),
    BranchSpec("S_hold", 10.5, 0.58, 0.0),
)


def compute_settled_until(
    t_new_event_s: float,
    lookahead_s: float = DEFAULT_LOOKAHEAD_S,
    segment_s: float = WINDOW / RATE,
) -> float:
    """Return conservative causal horizon settled_until (seconds) aligned down to segment boundary."""
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in (t_new_event_s, lookahead_s, segment_s)
    ):
        raise ValueError("horizon parameters must be finite numbers")
    if segment_s <= 0.0 or lookahead_s < 0.0:
        raise ValueError("invalid horizon parameters")
    raw = max(0.0, float(t_new_event_s) - float(lookahead_s))
    return float(math.floor(raw / segment_s + 1e-12) * segment_s)


def settled_until_tick(
    first_future_tick: int,
    *,
    lookahead_s: float = DEFAULT_LOOKAHEAD_S,
    segment_ticks: int = WINDOW,
    rate: int = RATE,
) -> tuple[int, float]:
    """Return (settled_tick, settled_seconds) aligned to an integer shooting segment boundary."""
    if type(first_future_tick) is not int or first_future_tick < 0:
        raise ValueError("first_future_tick must be a non-negative integer")
    if type(segment_ticks) is not int or segment_ticks <= 0 or type(rate) is not int or rate <= 0:
        raise ValueError("segment_ticks and rate must be positive integers")
    sec = compute_settled_until(first_future_tick / rate, lookahead_s=lookahead_s, segment_s=segment_ticks / rate)
    tick = int(round(sec * rate))
    return tick, sec


@lru_cache(maxsize=8)
def root_impulse(length: int) -> np.ndarray:
    """Linearized pre-tick root impulse response H_resp[lag, link] for the whip chain.

    H_resp[0] is the position 1 tick after a unit root displacement at tick 0.
    """
    if length < 1:
        return np.zeros((0, LINKS), dtype=np.float64)
    out = np.empty((length, LINKS), dtype=np.float64)
    z = np.zeros(2 * LINKS, dtype=np.float64)
    z[LINKS] = ROOT
    z[:LINKS] = DT * z[LINKS:]
    for lag in range(length):
        out[lag] = z[:LINKS]
        z[LINKS:] = STEP @ z
        z[:LINKS] += DT * z[LINKS:]
    return out


def green_impulse(
    nf: int, *, dt: float = DT, omega: float = 10.5, zeta: float = 0.58, k_spring: float | None = None
) -> np.ndarray:
    """Causal 1D Green impulse vector g[0..nf-1] for a second-order extension filter."""
    if nf <= 0:
        return np.zeros(0, dtype=np.float64)
    k_val = omega * omega if k_spring is None else float(k_spring)
    g = np.zeros(nf, dtype=np.float64)
    x = 0.0
    v = 0.0
    f = 1.0
    damp = 2.0 * zeta * omega
    for n in range(nf):
        v += dt * (f - damp * v - k_val * x)
        x += dt * v
        g[n] = x
        f = 0.0
    return g


def _dual_basis(
    n_total: int,
    start_tick: int,
    g: np.ndarray,
    h_resp: np.ndarray,
    pin_ticks: np.ndarray,
    pin_links: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal dual columns W_cols (N, m) and Gram matrix K = P @ P.T without an NxN matrix."""
    nf = n_total - start_tick
    m_dim = len(pin_ticks)
    P = np.zeros((m_dim, nf), dtype=np.float64)
    W_cols = np.zeros((n_total, m_dim), dtype=np.float64)
    for row, (tk, lk) in enumerate(zip(pin_ticks, pin_links, strict=True)):
        tk_i = int(tk)
        lk_i = int(lk)
        if lk_i == -1:
            span = tk_i - start_tick + 1
            if span > 0:
                P[row, :span] = g[span - 1 :: -1]
        else:
            span = tk_i - start_tick
            if span > 0:
                # h_tail[j] = H_resp[tk - 1 - (start_tick + j), lk] = H_resp[span - 1 - j, lk]
                h_rev = h_resp[:span, lk_i]
                # P[row, j] = sum_{s=j}^{span-1} h_rev[span-1-s] * g[s-j]
                #           = sum_{d=0}^{span-1-j} h_rev[span-1-j-d] * g[d]
                conv = np.convolve(h_rev, g[:span])[:span]
                P[row, :span] = conv[::-1]
        W_cols[start_tick:, row] = np.convolve(P[row], g)[:nf]
    return W_cols, P @ P.T


def _scale_to_limit(base_u: np.ndarray, delta_u: np.ndarray, limit_m: float | None) -> float:
    """Return largest factor in [0, 1] such that |base_u + factor * delta_u| <= limit_m."""
    if limit_m is None:
        return 1.0
    cand = base_u + delta_u
    peak = float(np.max(np.abs(cand)))
    if peak <= limit_m:
        return 1.0
    # Bound every tick where delta_u moves toward exceeding limit_m.
    safe = (1.0 - 1e-12) * limit_m
    scale = 1.0
    over = np.flatnonzero(np.abs(cand) > safe)
    for idx in over:
        d = float(delta_u[idx])
        if d == 0.0:
            continue
        b = float(base_u[idx])
        room = (safe - b) if d > 0.0 else (-safe - b)
        scale = min(scale, max(0.0, room / d))
    return scale


def deterministic_branch_solve(
    simulate_fn: Callable[[np.ndarray], Any],
    u_law: np.ndarray,
    start_tick: int,
    spec: BranchSpec,
    pin_ticks: np.ndarray,
    pin_links: np.ndarray,
    y_target: np.ndarray,
    *,
    limit_m: float | None = None,
    picard_iters: int = 6,
    gn_iters: int = 4,
) -> tuple[Any, float, np.ndarray]:
    """Minimum-L2-force Picard + deterministic Gauss-Newton solver in exact causal dual basis.

    Strictly guarantees cand_u[:start_tick] == u_law[:start_tick] bit-for-bit.
    """
    n_total = len(u_law)
    nf = n_total - start_tick
    if nf <= 0 or not len(pin_ticks):
        motion = simulate_fn(u_law.copy())
        return motion, 0.0, u_law.copy()

    g = green_impulse(nf, dt=DT, omega=spec.omega, zeta=spec.zeta, k_spring=spec.k_spring)
    h_resp = root_impulse(n_total)
    W_cols, K = _dual_basis(n_total, start_tick, g, h_resp, pin_ticks, pin_links)
    m_dim = len(pin_ticks)
    k_scale = max(1e-12, float(np.trace(K)) / m_dim)
    K_reg = K + 1e-6 * k_scale * np.eye(m_dim, dtype=np.float64)

    def compose(lam_vec: np.ndarray) -> np.ndarray:
        delta = W_cols @ lam_vec
        delta[:start_tick] = 0.0
        factor = _scale_to_limit(u_law, delta, limit_m)
        u = u_law.copy()
        u[start_tick:] = u_law[start_tick:] + factor * delta[start_tick:]
        return u

    def evaluate(lam_vec: np.ndarray) -> tuple[Any, np.ndarray, float, np.ndarray]:
        cand_u = compose(lam_vec)
        motion = simulate_fn(cand_u)
        pred = sample(cand_u, motion, pin_ticks, pin_links)
        res = pred - y_target
        miss_mm = float(np.max(np.abs(res)) * 1000.0)
        return motion, res, miss_mm, cand_u

    lam = np.zeros(m_dim, dtype=np.float64)
    best_miss = float("inf")
    best_motion = None
    best_u = u_law.copy()

    for _ in range(picard_iters):
        motion, r, cur_miss, cand_u = evaluate(lam)
        if cur_miss < best_miss:
            best_miss, best_motion, best_u = cur_miss, motion, cand_u.copy()
        if cur_miss < 0.15:
            return best_motion, best_miss, best_u
        lam = lam - 0.85 * np.linalg.solve(K_reg, r)

    motion, r, cur_miss, cand_u = evaluate(lam)
    if cur_miss < best_miss:
        best_miss, best_motion, best_u = cur_miss, motion, cand_u.copy()

    mu = 1e-4 / k_scale
    for _ in range(gn_iters):
        if best_miss < 0.25:
            break
        J_fd = np.empty((m_dim, m_dim), dtype=np.float64)
        base_u = cand_u
        base_pred = sample(base_u, motion, pin_ticks, pin_links)
        for col in range(m_dim):
            c_norm = max(1e-8, float(np.linalg.norm(W_cols[:, col], ord=np.inf)))
            eps_c = 5e-4 / c_norm
            pert_u = base_u.copy()
            pert_u[start_tick:] = base_u[start_tick:] + eps_c * W_cols[start_tick:, col]
            if limit_m is not None and float(np.max(np.abs(pert_u))) > limit_m:
                eps_c = -eps_c
                pert_u[start_tick:] = base_u[start_tick:] + eps_c * W_cols[start_tick:, col]
            motion_p = simulate_fn(pert_u)
            pred_p = sample(pert_u, motion_p, pin_ticks, pin_links)
            J_fd[:, col] = (pred_p - base_pred) / eps_c
        lhs = J_fd.T @ J_fd + mu * K_reg
        rhs = -(J_fd.T @ r + mu * (K_reg @ lam))
        dlam = np.linalg.solve(lhs, rhs)
        obj_cur = 0.5 * float(np.dot(r, r)) + 0.5 * mu * float(lam @ (K_reg @ lam))
        accepted_step = False
        for alpha in (1.0, 0.5, 0.25):
            cand_lam = lam + alpha * dlam
            m_c, r_c, cm, cu = evaluate(cand_lam)
            obj_c = 0.5 * float(np.dot(r_c, r_c)) + 0.5 * mu * float(cand_lam @ (K_reg @ cand_lam))
            if obj_c < obj_cur:
                lam, motion, r, cand_u = cand_lam, m_c, r_c, cu
                if cm < best_miss:
                    best_miss, best_motion, best_u = cm, motion, cand_u.copy()
                accepted_step = True
                break
        if not accepted_step:
            break

    assert best_motion is not None
    return best_motion, best_miss, best_u


def suggest_query_tick(
    branch_motions: dict[str, Any],
    after_tick: int,
    *,
    tip_link: int = LINKS - 1,
) -> tuple[int | None, float | None, float]:
    """Return (tick, seconds, max_spread_mm) where the 3 branches diverge most after after_tick."""
    names = [name for name in BRANCH_ORDER if name in branch_motions]
    if len(names) < 2:
        return None, None, 0.0
    n_total = len(branch_motions[names[0]].state)
    start = after_tick + 1
    if start >= n_total:
        return None, None, 0.0
    tips = {name: branch_motions[name].state[:, tip_link] for name in names}
    diffs = [np.abs(tips[names[i]] - tips[names[j]]) for i in range(len(names)) for j in range(i + 1, len(names))]
    spread = np.max(diffs, axis=0)
    spread[:start] = 0.0
    best_tick = int(np.argmax(spread))
    max_mm = float(spread[best_tick] * 1000.0)
    return best_tick, round(best_tick / RATE, 3), round(max_mm, 3)


def solve_branch_fallback(
    simulate_fn: Callable[[np.ndarray], Any],
    u_law: np.ndarray,
    start_tick: int,
    future_pins: list[list[float]],
    *,
    limit_m: float | None = None,
) -> dict[str, Any]:
    """Run the 3-branch deterministic fallback on future pins, preserving u_law[:start_tick].

    When >3 distinct future pin times are present, uses the first 3 distinct times to score
    all 3 branches against the remaining verification pins, picks the closest branch, and
    refits that branch on all future pins.
    """
    ordered_pins = sorted(future_pins)
    distinct_times = sorted({int(row[0]) for row in ordered_pins})
    if not distinct_times:
        raise ValueError("branch fallback requires at least one future pin")

    def split_rows(rows: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
        return arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64), arr[:, 2]

    if len(distinct_times) > 3:
        seed_set = set(distinct_times[:3])
        seed_rows = [r for r in ordered_pins if int(r[0]) in seed_set]
        eval_rows = [r for r in ordered_pins if int(r[0]) not in seed_set]
        last_seed_tick = distinct_times[2]
    else:
        seed_rows = ordered_pins
        eval_rows = []
        last_seed_tick = distinct_times[-1]

    seed_tk, seed_lk, seed_y = split_rows(seed_rows)
    seed_results: dict[str, tuple[Any, float, np.ndarray]] = {}
    for spec in BRANCH_SPECS:
        seed_results[spec.name] = deterministic_branch_solve(
            simulate_fn, u_law, start_tick, spec, seed_tk, seed_lk, seed_y, limit_m=limit_m
        )

    query_tick, query_s, max_spread_mm = suggest_query_tick(
        {name: res[0] for name, res in seed_results.items()}, last_seed_tick
    )

    branch_scores_mm: dict[str, float] = {}
    if eval_rows:
        eval_tk, eval_lk, eval_y = split_rows(eval_rows)
        for name in BRANCH_ORDER:
            m_seed, _, u_seed = seed_results[name]
            pred = sample(u_seed, m_seed, eval_tk, eval_lk)
            branch_scores_mm[name] = round(float(np.max(np.abs(pred - eval_y)) * 1000.0), 3)
        picked_name = min(BRANCH_ORDER, key=lambda n: (branch_scores_mm[n], BRANCH_ORDER.index(n)))
        all_tk, all_lk, all_y = split_rows(ordered_pins)
        picked_spec = next(s for s in BRANCH_SPECS if s.name == picked_name)
        final_motion, final_miss_mm, final_u = deterministic_branch_solve(
            simulate_fn, u_law, start_tick, picked_spec, all_tk, all_lk, all_y, limit_m=limit_m
        )
    else:
        for name in BRANCH_ORDER:
            branch_scores_mm[name] = round(seed_results[name][1], 3)
        picked_name = min(BRANCH_ORDER, key=lambda n: (branch_scores_mm[n], BRANCH_ORDER.index(n)))
        final_motion, final_miss_mm, final_u = seed_results[picked_name]

    return {
        "picked_branch": picked_name,
        "drive": final_u,
        "motion": final_motion,
        "max_pin_miss_mm": round(float(final_miss_mm), 3),
        "branch_scores_mm": branch_scores_mm,
        "query_tick": query_tick,
        "query_s": query_s,
        "max_branch_spread_mm": max_spread_mm,
        "settled_until_tick": start_tick,
        "settled_until_s": round(start_tick / RATE, 6),
        "seed_pin_times": distinct_times[:3],
        "extra_pin_times": distinct_times[3:],
    }
