"""Sparse motion candidates from a finite dictionary. Amplitudes are metres."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..physics.shooting import RATE, response, sample, shoot

# The likelihood scale and robust threshold are those of the 240 Hz chain experiment.
DELTA = 0.008
SIGMA = 0.0065
MAX_TERMS = 9
FREQUENCIES = [i / 100 for i in range(25, 420, 10)]


def dictionary(frames, frequencies, *, accent_stop=None):
    t = np.arange(frames) / RATE
    waves = {}
    for frequency in frequencies:
        angle = 2 * np.pi * frequency * t
        waves[f"sin({frequency:.2f}Hz)"] = np.sin(angle)
        waves[f"cos({frequency:.2f}Hz)"] = np.cos(angle)
    for i in range(20):
        phase = i / 5
        distance = (t - phase + 2) % 4 - 2
        waves[f"phrase4s(phase={phase:.2f}s)"] = np.exp(-((distance / 0.16) ** 2))
    for tick in range(2 * RATE // 5, frames if accent_stop is None else accent_stop, RATE // 5):
        centre = tick / RATE
        waves[f"accent(t={centre:.2f}s)"] = np.exp(-(((t - centre) / 0.16) ** 2))
    return list(waves), np.column_stack(list(waves.values()))


def _loss(residual, pinned):
    """Use the full quadratic loss on authored keys, even for large residuals."""
    slope = np.clip(residual, -DELTA, DELTA)
    slope[pinned] = residual[pinned]
    return float(slope @ (residual - 0.5 * slope)), slope


def _fit(matrix, values, pinned, limit):
    def cost(c):
        loss, gradient = _loss(matrix @ c - values, pinned)
        return loss / SIGMA**2, matrix.T @ gradient / SIGMA**2

    fit = minimize(
        cost,
        np.zeros(matrix.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-limit, limit)] * matrix.shape[1],
        options={"ftol": 1e-12, "maxls": 50},
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"score fit failed: {fit.message}")
    return fit.x


@dataclass(frozen=True)
class _Fit:
    loss: float
    support: tuple[int, ...]
    amplitudes: np.ndarray
    residual: np.ndarray


def _choose(matrix, values, pinned, limit, penalty, *, grow):
    """Huber pursuit and backward pruning, or just prune a corrected support."""
    count, size = matrix.shape

    def trial(indices):
        block = matrix[:, indices]
        coeff = _fit(block, values, pinned, limit)
        residual = block @ coeff - values
        loss = _loss(residual, pinned)[0] + len(indices) * penalty
        return _Fit(loss, indices, coeff, residual)

    best = _Fit(_loss(-values, pinned)[0], (), np.zeros(0), -values)
    if grow:
        norms = np.linalg.norm(matrix, axis=0)
        # Ignore atoms with negligible response on the actual observation grid.
        usable = norms > 0.02
        current = best
        for _ in range(min(MAX_TERMS, count, int(usable.sum()))):
            grad = _loss(current.residual, pinned)[1]
            scores = np.divide(abs(matrix.T @ grad), norms, out=np.zeros(size), where=usable)
            index = int(scores.argmax())
            if scores[index] == 0:
                break
            usable[index] = False
            current = trial(current.support + (index,))
            if current.loss < best.loss:
                best = current
    else:
        current = trial(tuple(range(size)))
        if current.loss < best.loss:
            best = current

    # Start pruning at the end of the full path. A later pair can replace
    # an atom chosen early, even when a prefix has a lower score.
    while len(current.support) > 1:
        active = current.support
        options = (trial(active[:i] + active[i + 1 :]) for i in range(len(active)))
        reduced = min(options, key=lambda item: item.loss)
        if reduced.loss >= current.loss:
            break
        current = reduced
        if current.loss < best.loss:
            best = current
    return best


def drive_from(basis, weights, limit):
    drive = basis @ weights
    if not np.isfinite(drive).all() or np.max(abs(drive)) > limit:
        raise ValueError("combined drive exceeds limit_m")
    return drive


def mdl_cost(size, count):
    return float(np.log2(size) + 1.25 * np.log2(count))


def discover(basis, ticks, links, values, pinned, limit):
    # Two-part MDL in the same units as the robust data loss. Always charge
    # for identifying an atom in the original dictionary, even while pruning.
    size = basis.shape[1]
    penalty = float(SIGMA**2 * np.log(2) * mdl_cost(size, len(values)))
    matrix = response(basis, ticks, links)
    selected = _choose(matrix, values, pinned, limit, penalty, grow=True)
    support = list(selected.support)
    weights = np.zeros(size)
    weights[support] = selected.amplitudes
    if not support or (links == -1).all():
        return weights

    # Re-evaluate each proposal with nonlinear drag, including the empty
    # alternative. Held-out observations never enter selection or correction.
    best = np.zeros(size)
    best_loss = _loss(-values, pinned)[0]
    previous = np.inf
    for step in range(5):
        drive = drive_from(basis, weights, limit)
        motion = shoot(drive)
        prediction = sample(drive, motion, ticks, links)
        measured = _loss(prediction - values, pinned)[0] + len(support) * penalty
        if measured >= previous:
            break
        if measured < best_loss:
            best, best_loss = weights.copy(), measured
        if step == 4:
            break
        previous = measured

        # Gauss-Newton on the selected columns only. Correct amplitudes once
        # before deciding whether drag explained an apparent extra harmonic.
        jac = response(basis[:, support], ticks, links, motion)
        target = values - prediction + jac @ weights[support]
        if step == 0:
            weights[support] = _fit(jac, target, pinned, limit)
        else:
            reduced = _choose(jac, target, pinned, limit, penalty, grow=False)
            if not reduced.support:
                break
            support = [support[i] for i in reduced.support]
            weights.fill(0)
            weights[support] = reduced.amplitudes
    return best
