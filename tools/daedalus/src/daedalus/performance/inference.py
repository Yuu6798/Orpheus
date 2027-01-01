"""Sparse inverse dynamics with a robust data term and feedback from local action."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, lsq_linear, minimize

from ..physics.shooting import response, sample
from .primitives import SIGMA, _choose, _loss, drive_from, mdl_cost


@dataclass(frozen=True)
class Estimate:
    weights: np.ndarray
    outliers: np.ndarray
    model_bits: float
    seed_points: int
    terms_per_step: list[int]
    constrained_steps: int
    raw_huber_would_discard_pins: int = 0


def _bounded(basis, amplitudes, design, target, limit, *, robust):
    """Refit the same terms if their superposition would violate the drive bound.

    Preserve one editable coefficient per term. Clipping the resulting signal
    instead would change the dynamics and make the saved score unreplayable.
    """
    peak = np.max(abs(basis @ amplitudes))
    if peak <= limit:
        return amplitudes, False
    quadratic = np.full(len(target), not robust, dtype=bool)

    def cost(x):
        loss, slope = _loss(design @ x - target, quadratic)
        return loss, design.T @ slope

    # Only a handful of the time samples normally bind. Generate constraints
    # at the worst violating tick, checking the entire drive after each solve.
    start = amplitudes * (limit / peak)
    result = amplitudes
    active = []
    for _ in range(32):
        row = int(np.argmax(abs(basis @ result)))
        active.append(row)
        solution = minimize(
            cost,
            start,
            method="SLSQP",
            jac=True,
            bounds=[(-limit, limit)] * len(start),
            constraints=LinearConstraint(basis[active], -limit, limit),
            options={"ftol": 1e-13, "maxiter": 200},
        )
        if not solution.success or not np.isfinite(solution.x).all():
            raise ValueError("combined drive refit failed")
        result = solution.x
        peak = float(np.max(abs(basis @ result)))
        if peak <= limit * (1 + 1e-10):
            # Leave room for roundoff when reordering the active columns.
            return result * min(1.0, (1 - 1e-12) * limit / peak) if peak else result, True
    raise ValueError("combined drive refit did not converge")


def infer(basis, ticks, links, values, pinned, limit, contact_links, simulate):
    """Estimate on training rows only. Human pins are never removed as outliers."""
    matrix = response(basis, ticks, links)
    size = matrix.shape[1]
    seed = ~np.isin(links, contact_links)
    if len(np.unique(ticks[seed])) < 2:
        seed = np.ones(len(values), dtype=bool)
    weights = np.zeros(size)
    steps = []
    constrained = 0

    def identify(mask, corrected):
        nonlocal constrained
        penalty = SIGMA**2 * np.log(2) * mdl_cost(size, mask.sum())
        # Use Huber for *all* rows during pursuit. Full quadratic leverage
        # of a future pin can erase an unrelated, valid earlier accent.
        # Authored rows are protected in the subsequent least-squares refit.
        robust = np.zeros(int(mask.sum()), dtype=bool)
        fit = _choose(matrix[mask], corrected[mask], robust, limit, penalty, grow=True)
        weights.fill(0)
        indices = list(fit.support)
        weights[indices], limited = _bounded(
            basis[:, indices], fit.amplitudes, matrix[mask][:, indices], corrected[mask], limit, robust=True
        )
        constrained += int(limited)
        steps.append(len(fit.support))
        return indices, matrix @ weights - corrected

    def remove_defect():
        drive = drive_from(basis, weights, limit)
        actual = sample(drive, simulate(drive), ticks, links)
        return values - (actual - matrix @ weights)

    # Start with the links outside the action set. Resist interpreting
    # physical recoil or drag as a new choreographic accent.
    identify(seed, values)
    for _ in range(3):
        support, residual = identify(np.ones(len(values), dtype=bool), remove_defect())

    error = abs(residual)
    scatter = max(0.0008, 1.4826 * float(np.median(error)))
    raw_outliers = error > max(0.018, 6.5 * scatter)
    raw_discarded_pins = int(np.count_nonzero(raw_outliers & pinned))
    outliers = raw_outliers & ~pinned
    keep = ~outliers
    if support:
        design = matrix[keep][:, support]
        if np.linalg.matrix_rank(design) != len(support) or np.min(np.linalg.norm(design, axis=0)) <= 0.02:
            raise ValueError("observations cannot identify the surviving motion terms")
        for _ in range(2):
            target = remove_defect()[keep]
            solution = lsq_linear(design, target, bounds=(-limit, limit))
            if not solution.success or not np.isfinite(solution.x).all():
                raise ValueError("bounded amplitude refit failed")
            weights[support], limited = _bounded(basis[:, support], solution.x, design, target, limit, robust=False)
            constrained += int(limited)
    return Estimate(
        weights,
        outliers,
        len(support) * mdl_cost(size, len(values)),
        int(seed.sum()),
        steps,
        constrained,
        raw_discarded_pins,
    )
