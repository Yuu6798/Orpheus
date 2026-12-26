"""Damped least squares over an entire take, with local, velocity and curvature terms."""

import numpy as np
from scipy.linalg import solveh_banded

from .motion import mv


def columns(*tracks):
    return np.concatenate([t.reshape(len(t), -1) for t in tracks], axis=1)


def residuals(values, velocity, curvature):
    a, b, c = values
    return a, (b[1:] - b[:-1]) * velocity, (c[:-2] - 2 * c[1:-1] + c[2:]) * curvature


def objective(values, velocity, curvature):
    return sum(np.sum(term * term) for term in residuals(values, velocity, curvature))


def normal(values, jacobian, velocity, curvature):
    """Accumulate just the diagonal and first two lower block diagonals of J.T @ J."""
    n, _, d = jacobian[0].shape
    matrix = np.zeros((3, n, d, d))
    rhs = np.zeros((n, d))
    for r, j, weights, coefficients in zip(
        values, jacobian, (1.0, velocity, curvature), ((1,), (-1, 1), (1, -2, 1)), strict=True
    ):
        length = n + 1 - len(coefficients)
        delta = sum(c * r[i : i + length] for i, c in enumerate(coefficients)) * weights**2
        for i, a in enumerate(coefficients):
            transpose = j[i : i + length].swapaxes(-1, -2)
            rhs[i : i + length] += a * mv(transpose, delta)
            if not np.isscalar(weights):
                transpose = transpose * np.square(weights)[:, None, :]
            for v in range(i + 1):
                matrix[i - v, v : v + length] += a * coefficients[v] * (transpose @ j[v : v + length])
    return matrix, rhs


def lower_band(matrix):
    _, n, d, _ = matrix.shape
    band = np.zeros((3 * d, n * d))
    for shift in range(3):
        rows, cols = np.mgrid[:d, :d].reshape(2, -1)
        keep = rows + shift * d >= cols
        rows, cols = rows[keep], cols[keep]
        band.reshape(3 * d, n, d)[shift * d + rows - cols, :, cols] = matrix[shift][:, rows, cols].T
    return band


def differences(x, terms, values, epsilon):
    n, d = x.shape
    jacobian = [np.empty((n, t.shape[1], d)) for t in values]
    for j in range(d):
        perturbed = x.copy()
        perturbed[:, j] += epsilon
        for derivative, test, base in zip(jacobian, terms(perturbed), values, strict=True):
            derivative[:, :, j] = (test - base) / epsilon
    return jacobian


def optimize(initial, terms, steps, limits, *, velocity=1.0, curvature=1.0, derivatives=None):
    """Differentiate frame-local terms by column and account for time in the band solve."""
    x = initial.copy().astype(float)
    n, d = x.shape
    values = terms(x)
    loss = objective(values, velocity, curvature)
    if not np.isfinite(loss):
        raise ValueError("invalid initial solve")
    history = [float(loss / n)]
    damping = 0.003
    epsilon = 0.00001
    for _ in range(steps):
        if loss == 0:
            break
        jacobian = differences(x, terms, values, epsilon) if derivatives is None else derivatives(x, values, epsilon)
        matrix, rhs = normal(values, jacobian, velocity, curvature)
        band = lower_band(matrix)
        diagonal = band[0].copy()
        change = 0
        for _ in range(7):
            band[0] = (
                diagonal + damping * np.maximum(1, np.diagonal(matrix[0], axis1=1, axis2=2).reshape(-1)) + 1.0e-6
            )
            step = solveh_banded(band, -rhs.ravel(), lower=True).reshape(n, d)
            step = step / np.maximum(1.0, np.max(np.abs(step) / limits, axis=1, keepdims=True))
            trial = terms(x + step)
            candidate = objective(trial, velocity, curvature)
            if candidate < loss:
                change = 1 - candidate / loss
                loss = candidate
                x += step
                values = trial
                history.append(float(loss / n))
                damping = max(1.0e-7, damping * 0.38)
                break
            damping *= 5
        if change < 1.0e-5:
            break
    return x, history
