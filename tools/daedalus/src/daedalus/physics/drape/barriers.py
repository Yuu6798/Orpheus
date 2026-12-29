"""Inertial response and constrained link motion."""

import math

import numpy as np


def collision(specialize):
    """Enforce length, bar, relief and wall constraints without moving the roots."""

    @specialize
    def relief(m, info, atlas, x, y, z):
        i = int(info[0])
        u = (x * m[0, 0] + y * m[0, 1] + z * m[0, 2] + m[0, 3] - info[1]) * info[3]
        v = x * m[1, 0] + y * m[1, 1] + z * m[1, 2] + m[1, 3]
        t = (info[2] - x * m[2, 0] - y * m[2, 1] - z * m[2, 2] - m[2, 3]) * info[3]
        a = max(0.0, min(u, atlas.shape[2] - 1.000001))
        c = max(0.0, min(t, atlas.shape[1] - 1.000001))
        j = int(a)
        k = int(c)
        a -= j
        c -= k
        h = 0.0
        sx = 0.0
        sz = 0.0
        for channel in range(3):
            f = (1.0 - c) * ((1.0 - a) * atlas[i, k, j, channel] + a * atlas[i, k, j + 1, channel]) + c * (
                (1.0 - a) * atlas[i, k + 1, j, channel] + a * atlas[i, k + 1, j + 1, channel]
            )
            if channel == 0:
                h = f
            elif channel == 1:
                sz = f
            else:
                sx = -f
        q = info[4] / math.sqrt(sx * sx + sz * sz + 1)
        # Bound by the actual half-width + 1 cell. Floor and crown stay guarded
        # by the original hip, skull and neck capsules throughout the solve.
        width = (1.0 - c) * atlas[i, k, 0, 3] + c * atlas[i, k + 1, 0, 3]
        px = u / info[3] + info[1]
        side = abs(px) - width
        # Away from the neck, keep a continuous guide past the shoulders so that
        # hair does not slip sideways behind a forearm. Restrict only in the
        # narrow neck band above the shoulder crest.
        if width < 0.100 and side > (v - h) * q:
            sig = 1.0 if px >= 0 else -1.0
            return side, m[0, 0] * sig, m[0, 1] * sig, m[0, 2] * sig
        return (
            (v - h) * q,
            (sx * m[0, 0] + m[1, 0] + sz * m[2, 0]) * q,
            (sx * m[0, 1] + m[1, 1] + sz * m[2, 1]) * q,
            (sx * m[0, 2] + m[1, 2] + sz * m[2, 2]) * q,
        )

    @specialize
    def capsule(bar, x, y, z, off):
        a = x - bar[0]
        b = y - bar[1]
        c = z - bar[2]
        t = max(0.0, min(1.0, (a * bar[3] + b * bar[4] + c * bar[5]) * bar[6]))
        a -= t * bar[3]
        b -= t * bar[4]
        c -= t * bar[5]
        r = bar[7] + t * bar[8] + off
        ln = math.sqrt(max(1.0e-28, a * a + b * b + c * c))
        return r - ln, a / ln, b / ln, c / ln

    @specialize
    def push(d, length, first, last, alpha, nx, ny, nz, step):
        """Retract each perturbed direction on its sphere. Gradient of the contact includes upstream links."""
        den = 0.0
        for i in range(first, last + 1):
            size = length[i]
            a = alpha if i == last else 1.0
            dot = (d[i, 0] * nx + d[i, 1] * ny + d[i, 2] * nz) / size
            den += a * a * max(0.0, 1.0 - dot * dot) * size * size
        ds = min(0.018, step) / max(den, 1.0e-12)
        for i in range(first, last + 1):
            size = length[i]
            k = min(0.28 * size, ds * size * size * (alpha if i == last else 1.0))
            x = d[i, 0]
            y = d[i, 1]
            z = d[i, 2]
            q = (x * nx + y * ny + z * nz) / (size * size)
            x += (nx - q * x) * k
            y += (ny - q * y) * k
            z += (nz - q * z) * k
            a = size / math.sqrt(x * x + y * y + z * z)
            d[i, 0] = a * x
            d[i, 1] = a * y
            d[i, 2] = a * z

    @specialize
    def wall(d, L, w):
        """Signed angular halfspace in the head frame, applied independently per link."""
        x, y, z = d[0], d[1], d[2]
        a, b, c = w[0], w[1], w[2]
        old = x * a + y * b + z * c
        if old >= w[3]:
            return
        req = w[3]
        k = math.sqrt(max(0.0, L * L - req * req) / max(1e-22, L * L - old * old))
        d[0] = k * (x - a * old) + req * a
        d[1] = k * (y - b * old) + req * b
        d[2] = k * (z - c * old) + req * c

    @specialize
    def project_chain(d, root, L, a, b, t, field, rounds, guard):
        bars, fields, info, atlas, rows, offs, w = field
        for it in range(rounds + 1):
            hi = 0.0
            where = -1
            for i in range(a, b):
                if it < rounds:
                    wall(d[i], L[i], w[t, i])
                for q in range(offs[i], offs[i + 1]):
                    k = int(rows[q, 0])
                    s = rows[q, 1]
                    off = rows[q, 2]
                    x = root[a, 0] + s * d[i, 0]
                    y = root[a, 1] + s * d[i, 1]
                    z = root[a, 2] + s * d[i, 2]
                    for u in range(a, i):
                        x += d[u, 0]
                        y += d[u, 1]
                        z += d[u, 2]
                    if k >= 0:
                        pen, nx, ny, nz = capsule(bars[t, k], x, y, z, off)
                    else:
                        gap, nx, ny, nz = relief(fields[t, -1 - k], info[-1 - k], atlas, x, y, z)
                        pen = off - gap
                    if pen > hi:
                        hi = pen
                        where = q
                    if it < rounds and pen + guard > 1.0e-6:
                        push(d, L, a, i, s, nx, ny, nz, 1.04 * (pen + guard))
            if it == rounds or (hi < 1.0e-6 and guard <= 0.0):
                break
        return hi, where

    @specialize
    def project_all(d, root, L, limits, field, active, rounds, guard):
        h = np.zeros((len(d), len(limits) - 1))
        idx = np.full(h.shape, -1)
        for t in range(len(d)):
            for s in range(len(limits) - 1):
                if active[t, s]:
                    h[t, s], idx[t, s] = project_chain(
                        d[t], root[t], L, limits[s], limits[s + 1], t, field, rounds, guard
                    )
        return h, idx

    return project_chain, project_all


def response(specialize, project_chain):
    """Score change, temporal smoothness and collision depth in a local trial."""

    @specialize
    def cost(d, free, a, b, first, stop, length, field, root):
        mx = 0.0
        sq = 0.0
        projected = 0.0
        slide = 0.0
        change = 0.0
        consistency = 0.0
        for t in range(first, stop):
            h, _ = project_chain(d[t], root[t], length, a, b, t, field, 0, 0.0)
            sq += h * h * 1e6
            h, _ = project_chain(d[t], root[t], length, a, b, t, field, 5, 0.0)
            mx = max(mx, h * 1e3)
            projected += h * h * 1e6
            for i in range(a, b):
                for k in range(3):
                    change += ((d[t, i, k] - free[t, i, k]) * 1000) ** 2
                    if i > a:
                        dif = (d[t, i, k] - free[t, i, k]) - (d[t, i - 1, k] - free[t, i - 1, k])
                        consistency += (1000.0 * dif) ** 2
                    if t > first:
                        dv = (d[t, i, k] - free[t, i, k]) - (d[t - 1, i, k] - free[t - 1, i, k])
                        slide += (1000.0 * dv) ** 2
        n = stop - first
        return mx, 400.0 * mx**2 + (
            64.0 * projected + sq * 0.13 + (0.018 * change + 0.012 * consistency + 0.1 * slide) / (b - a)
        ) / n

    return cost


def inertia(specialize):
    """Advance only the active links at the solver tick rate."""

    @specialize
    def trial(
        ticks,
        a,
        b,
        lo,
        stop,
        rec,
        warm,
        acc,
        pull,
        damp,
        lag,
        radius,
        drive,
        rest,
        normal,
        length,
        rate,
        grip,
        bias,
        out,
    ):
        """Replay only [a,b) in a window. State in metres and metres/tick, 240 Hz.
        Acceleration of a moving guide provides inertia. Smooth saturation bounds
        relative displacement through spins without freezing the secondary motion.
        """
        ticks_visited = 0
        for i in range(a, b):
            x = 0.0
            y = 0.0
            z = 0.0
            dx = 0.0
            dy = 0.0
            dz = 0.0
            spring = min(0.94, pull[i] * rate * rate)
            friction = damp[i] ** (rate * grip)
            r = radius[i]
            for k in range(lo * ticks - warm, (stop - 1) * ticks + 1):
                ticks_visited += 1
                s = max(0, k)
                if k > 0:
                    ax = acc[s, i, 0]
                    ay = acc[s, i, 1]
                    az = acc[s, i, 2]
                else:
                    ax = 0.0
                    ay = 0.0
                    az = 0.0
                k0 = lag[i]
                dx = friction * dx - spring * x - k0 * ax
                dy = friction * dy - spring * y - k0 * ay
                dz = friction * dz - spring * z - k0 * az
                x += dx
                y += dy
                z += dz
                if k < rec * ticks or k % ticks:
                    continue
                t = k // ticks
                h = r / math.sqrt(r * r + x * x + y * y + z * z)
                g = bias * drive[t, i]
                tx = h * x + g * normal[t, i, 0]
                ty = h * y + g * normal[t, i, 1]
                tz = h * z + g * normal[t, i, 2]
                # Subtract each parent displacement in a backwards sweep below.
                # Store here the absolute free displacement, then convert backwards.
                out[t, i, 0] = tx
                out[t, i, 1] = ty
                out[t, i, 2] = tz
        for t in range(rec, stop):
            for i in range(b - 1, a - 1, -1):
                x = rest[t, i, 0] + out[t, i, 0]
                y = rest[t, i, 1] + out[t, i, 1]
                z = rest[t, i, 2] + out[t, i, 2]
                if i > a:
                    x -= out[t, i - 1, 0]
                    y -= out[t, i - 1, 1]
                    z -= out[t, i - 1, 2]
                fac = length[i] / math.sqrt(max(1e-25, x * x + y * y + z * z))
                out[t, i, 0] = x * fac
                out[t, i, 1] = y * fac
                out[t, i, 2] = z * fac
        return ticks_visited

    return trial
