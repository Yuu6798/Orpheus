"""Curved ink and highlights on the UV grids of hair locks."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..lighting import unit
from .binding import dot, position, smooth, stack


def _strand(P, N, u0, ti, aw):
    def samp(data, u):
        ix = np.clip(np.searchsorted(u0, u) - 1, 0, len(u0) - 2)
        ax = (u - u0[ix]) / (u0[ix + 1] - u0[ix])

        def pair(it):
            return data[it, ix] * (1 - ax[:, None]) + data[it, ix + 1] * ax[:, None]

        return pair(ti) * (1 - aw[:, None]) + pair(ti + 1) * aw[:, None]

    def track(u, height):
        mid = samp(P, u)
        normal = unit(samp(N, u))
        tang = unit(samp(P, u + 0.03) - samp(P, u - 0.03))
        return mid + height * normal, normal, tang

    return track


def groups(model, partname):
    ids = np.flatnonzero(model["part"] == list(model["part_names"]).index(partname))
    faces = model["faces"]
    faces = faces[model["part"][faces[:, 0]] == list(model["part_names"]).index(partname)]
    tri = np.searchsorted(ids, faces)
    graph = csr_matrix(
        (np.ones(tri.size), (tri.ravel(), np.roll(tri, 1, axis=1).ravel())), shape=(len(ids), len(ids))
    )
    n, c = connected_components(graph, directed=False)
    for j in range(n):
        yield ids[c == j]


def fibres(binding, mat, cam):
    """Follow the original painted lock grid. Scales are in metres, not pixels."""
    model = binding.model
    parts = []
    counts = {}

    def stroke(points, color, radius, alpha):
        d = np.gradient(points, axis=0)
        v = unit(d)
        along = np.maximum(radius, 0.78 * np.linalg.norm(d, axis=1))
        cov = (
            radius[:, None, None] ** 2 * np.eye(3)[None]
            + (along**2 - radius**2)[:, None, None] * v[:, None] * v[:, :, None]
        )
        parts.append((points, cov, np.broadcast_to(color, points.shape), np.clip(alpha, 0.0, 1.0)))

    for name in binding.parts("bangs", "temple", "thin"):
        parts0 = len(parts)
        nr = 0
        for index, h in enumerate(groups(model, name)):
            uv = model["uv"][h]
            columns = np.unique(uv[:, 0])
            rows = np.unique(uv[:, 1])[::-1]
            if len(columns) < 5 or len(columns) * len(rows) != len(h) or len(rows) < 20:
                continue
            if model["vertices"][h, 2].max() < binding.anchors.lock_z / 1000:
                continue
            ids = h[np.lexsort((uv[:, 0], -uv[:, 1]))]
            if np.any(model["uv"][ids, 0].reshape(len(rows), len(columns)) != columns):
                continue
            P, N = position(model, ids, mat)
            P = P.reshape(len(rows), len(columns), 3)
            N = N.reshape(P.shape)
            span = np.linalg.norm(P[:, 0] - P[:, -1], axis=1)
            c = P.mean(1)
            ar = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            if ar[-1] < 0.012 or span.max() < 0.0005:
                continue
            nr += 1
            ar = ar / ar[-1]
            u0 = (columns - columns.min()) / (columns.max() - columns.min())
            npoints = int(np.clip(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)) / 0.00021, 130, 1900))
            t = np.linspace(0.017, 0.999, npoints)
            ti = np.clip(np.searchsorted(ar, t) - 1, 0, len(ar) - 2)
            aw = (t - ar[ti]) / np.maximum(1.0e-9, ar[ti + 1] - ar[ti])

            track = _strand(P, N, u0, ti, aw)
            phase = index * 1.79
            is_front = binding.labels[name] == "bangs"
            is_wisp = binding.labels[name] == "thin"
            cap = smooth((t - 0.08) / 0.23) * smooth((1.0 - t) / 0.14)
            span1 = np.interp(t, ar, span)
            thick = np.clip(span1 / 0.005, 0.34, 1.0)
            # Inky edges and two finer separated tips per front lock.
            for step, hand in enumerate((-1.0, 1.0)):
                u = 0.5 + hand * (0.44 + 0.022 * np.sin(phase + 5.5 * t))
                x, n, tan = track(u, 0.00054)
                fork = smooth((t - (0.66 + 0.055 * np.cos(phase + step))) / 0.36)
                amount = (
                    (0.0018 + 0.0011 * np.sin(phase + step) ** 2) if is_front else (0.00045 if is_wisp else 0.0012)
                )
                r = (0.00017 if is_wisp else 0.000227) * (0.35 + 0.65 * thick) * smooth(
                    (1.0 - t) / 0.085
                ) + 0.000035
                stroke(
                    x + tan * (hand * amount * fork[:, None]),
                    np.array([0.066, 0.029, 0.070]),
                    r,
                    0.8 * smooth(t / 0.18) * smooth((1.0 - t) / 0.06),
                )
                if is_front:
                    p = x + tan * (hand * (amount * 0.6) * fork[:, None]) + n * 0.00022
                    stroke(
                        p,
                        np.array([0.274, 0.163, 0.269]),
                        r * 0.52,
                        0.8 * smooth((t - 0.53) / 0.23) * smooth((1.0 - t) / 0.08),
                    )
            for lane in range(1 if is_wisp else 3):
                u = 0.18 + 0.302 * lane + 0.055 * np.sin(t * 6.2 + phase + 0.7 * lane)
                x, n, tan = track(u, 0.00079)
                view = unit(cam.position - x)
                facing = abs(dot(view, n))
                meter = 0.34 + 0.085 * np.cos(phase) + lane * 0.035
                band = np.exp(-0.5 * ((t - meter) / (0.034 + 0.018 * (lane % 2))) ** 2)
                secondary = np.exp(-0.5 * ((t - 0.745 - 0.032 * np.sin(phase)) / 0.081) ** 2)
                color = (
                    np.array([0.413, 0.291, 0.435])
                    + band[:, None] * np.array([0.29, 0.30, 0.31])
                    + secondary[:, None] * np.array([0.14, 0.10, 0.14])
                )
                width = 0.000045 + 0.000155 * thick + band * 0.000105
                streak = 0.45 + 0.55 * (0.5 + 0.5 * np.cos(t * 11 + phase + lane * 2.2)) ** 2
                glow = (0.120 * streak + 0.316 * band + 0.12 * secondary) * (0.50 + 0.5 * facing)
                stroke(x, color, width, glow * cap)
        counts[name] = dict(sheets=nr, strands=len(parts) - parts0)
    return stack(parts), counts
