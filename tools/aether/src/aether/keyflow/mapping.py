"""Two-sided subpixel transport and depth ordering in a fixed camera."""

import numpy as np


def bind(points, z16, rgb, bg, near, far, part):
    """Pick at most four moving anchors for each visible texel of one key."""
    h, w = z16.shape
    cell = 3
    nx = (w + cell - 1) // cell + 6
    ny = (h + cell - 1) // cell + 6
    top = np.full((ny, nx), -1, np.int32)
    link = np.full(len(points), -1, np.int32)
    for i in range(len(points)):
        u = int(np.floor(np.float64(points[i, 0]) / cell)) + 3
        v = int(np.floor(np.float64(points[i, 1]) / cell)) + 3
        if 0 <= v < ny and 0 <= u < nx:
            link[i] = top[v, u]
            top[v, u] = i
    out = np.empty((w * h, 4), np.int32)
    weight = np.empty((w * h, 4), np.float32)
    info = np.empty((w * h, 5), np.float32)
    distances = np.empty(4, np.float64)
    k = 0
    for y in range(h):
        for x in range(w):
            hit = z16[y, x]
            fade = 1.0
            if hit == 0:
                contrast = 0
                for c in range(3):
                    contrast = max(contrast, abs(np.int32(rgb[y, x, c]) - np.int32(bg[c])))
                if contrast < 6:
                    continue
                # The antialiased fringe has no half-opacity hit. Borrow
                # motion at the closest keyed foreground sample only.
                r2 = 12
                for yy in range(max(0, y - 3), min(h, y + 4)):
                    for xx in range(max(0, x - 3), min(w, x + 4)):
                        d2 = (xx - x) ** 2 + (yy - y) ** 2
                        if d2 < r2 and z16[yy, xx] != 0:
                            hit = z16[yy, xx]
                            r2 = d2
                if hit == 0:
                    continue
                fade = 0.35
            depth = far - np.float64(hit) * ((far - near) / 65535.0)
            u = x // cell + 3
            v = y // cell + 3
            for j in range(4):
                distances[j] = 1e10
                out[k, j] = -1
            for ring in range(1, 4):
                for b in range(v - ring, v + ring + 1):
                    for a in range(u - ring, u + ring + 1):
                        if ring > 1 and max(abs(b - v), abs(a - u)) != ring:
                            continue
                        i = top[b, a]
                        while i != -1:
                            dz = (points[i, 2] - depth) * 183.0
                            ds = (
                                (np.float64(points[i, 0]) - x - 0.5) ** 2
                                + (np.float64(points[i, 1]) - y - 0.5) ** 2
                                + dz * dz
                            )
                            if ds < distances[3]:
                                j = 3
                                while j > 0 and ds < distances[j - 1]:
                                    distances[j] = distances[j - 1]
                                    out[k, j] = out[k, j - 1]
                                    j -= 1
                                distances[j] = ds
                                out[k, j] = i
                            i = link[i]
                if distances[0] < (ring * cell) ** 2:
                    break
            if out[k, 0] < 0:
                continue
            mass = 0.0
            for j in range(4):
                a = out[k, j]
                if a < 0:
                    out[k, j] = out[k, 0]
                    wt = 0.0
                else:
                    wt = 1.0 / (0.95 + distances[j]) ** 2
                    if part[a] != part[out[k, 0]]:
                        wt *= 0.04
                weight[k, j] = wt
                mass += wt
            for j in range(4):
                weight[k, j] = np.float64(weight[k, j]) / mass
            info[k, 0] = x
            info[k, 1] = y
            info[k, 2] = depth
            info[k, 3] = fade / (1.0 + distances[0] * 0.03125)
            info[k, 4] = fade
            k += 1
    return out[:k].copy(), weight[:k].copy(), info[:k].copy()


def transport(rgb, ix, weight, info, guard, delta, rigid):
    """Forward optical flow with subpixel footprint and separate key visibility."""
    h, w = rgb.shape[:2]
    # Channels: R,G,B, weight, nearest transported depth, occupancy.
    buf = np.zeros((h, w, 6), np.float32)
    a, b, c, d = rigid
    for k in range(len(ix)):
        x = int(info[k, 0])
        y = int(info[k, 1])
        # Products are float32. Accumulate in double in both interpreters.
        dx = np.float64(0)
        dy = np.float64(0)
        dz = np.float64(0)
        for j in range(4):
            i = ix[k, j]
            wt = weight[k, j]
            dx += delta[i, 0] * wt
            dy += delta[i, 1] * wt
            dz += delta[i, 2] * wt
        q = np.float64(guard[k])
        if q > 0.0:
            dx = dx * (1.0 - q) + q * (a * (x + 0.5) - b * (y + 0.5) + c)
            dy = dy * (1.0 - q) + q * (b * (x + 0.5) + a * (y + 0.5) + d)
        u = x + dx
        v = y + dy
        z = info[k, 2] + dz
        # A slightly larger footprint limits holes where a key is stretched.
        for yy in range(max(0, int(np.ceil(v - 1.14))), min(h, int(np.floor(v + 1.14)) + 1)):
            for xx in range(max(0, int(np.ceil(u - 1.14))), min(w, int(np.floor(u + 1.14)) + 1)):
                shape = (1.14 - abs(v - yy)) * (1.14 - abs(u - xx))
                if shape < 0.006:
                    continue
                row = buf[yy, xx]
                wt = info[k, 3] * shape
                if row[3] > 0:
                    diff = z - row[4]
                    if diff > 0.014 and np.float64(row[3]) > 0.1:
                        continue
                    if diff < -0.014 and wt < 0.04:
                        continue
                    if abs(diff) > 0.014:
                        for m in range(6):
                            row[m] = 0.0
                if row[3] == 0 or z < row[4]:
                    row[4] = z
                for m in range(3):
                    row[m] += wt * rgb[y, x, m]
                row[3] += wt
                row[5] += shape * info[k, 4]
    return buf


def displacement(rgb, ix, weight, info, guard, delta, rigid):
    """Per-pixel maximum warp displacement magnitude (px) using the exact transport motion."""
    h, w = rgb.shape[:2]
    disp = np.zeros((h, w), np.float32)
    a, b, c, d = rigid
    for k in range(len(ix)):
        x = int(info[k, 0])
        y = int(info[k, 1])
        dx = np.float64(0)
        dy = np.float64(0)
        for j in range(4):
            i = ix[k, j]
            wt = weight[k, j]
            dx += delta[i, 0] * wt
            dy += delta[i, 1] * wt
        q = np.float64(guard[k])
        if q > 0.0:
            dx = dx * (1.0 - q) + q * (a * (x + 0.5) - b * (y + 0.5) + c)
            dy = dy * (1.0 - q) + q * (b * (x + 0.5) + a * (y + 0.5) + d)
        mag = np.float32(np.hypot(dx, dy))
        u = x + dx
        v = y + dy
        for yy in range(max(0, int(np.ceil(v - 1.14))), min(h, int(np.floor(v + 1.14)) + 1)):
            for xx in range(max(0, int(np.ceil(u - 1.14))), min(w, int(np.floor(u + 1.14)) + 1)):
                shape = (1.14 - abs(v - yy)) * (1.14 - abs(u - xx))
                if shape < 0.006:
                    continue
                if mag > disp[yy, xx]:
                    disp[yy, xx] = mag
    return disp


def blend(left, right, t, bg):
    h, w = left.shape[:2]
    result = np.empty((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            u = left[y, x]
            v = right[y, x]
            a = u[3]
            b = v[3]
            if np.float64(max(u[5], v[5])) < 0.06 or np.float64(max(a, b)) < 0.005:
                for c in range(3):
                    result[y, x, c] = bg[c]
                continue
            mask[y, x] = 1
            wa = min(np.float64(a), 1.35) * (1.0 - t)
            wb = min(np.float64(b), 1.35) * t
            if a > 0.0 and b > 0.0:
                dz = np.float64(v[4] - u[4])
                if dz > 0.018 and np.float64(u[5]) > 0.18:
                    wb *= 0.015
                elif dz < -0.018 and np.float64(v[5]) > 0.18:
                    wa *= 0.015
                else:
                    dev = max(
                        abs(u[0] / a - v[0] / b),
                        abs(u[1] / a - v[1] / b),
                        abs(u[2] / a - v[2] / b),
                    )
                    if dev > 42:
                        if wa >= wb:
                            wb *= 0.16
                        else:
                            wa *= 0.16
            s = wa + wb
            scalea = wa / (max(a, 1.0e-10) * s)
            scaleb = wb / (max(b, 1.0e-10) * s)
            for c in range(3):
                result[y, x, c] = min(255, max(0, int(np.rint(u[c] * scalea + v[c] * scaleb))))
    return result, mask


def occupancy(points, h, w):
    """2-D control-point support. Depth, colour and topology are not used."""
    result = np.zeros((h, w), np.uint8)
    for i in range(len(points)):
        x = int(points[i, 0])
        y = int(points[i, 1])
        if 0 <= x < w and 0 <= y < h:
            result[y, x] = 1
    return result


def propagate(picture, mask, gaps, left, right):
    """Inpaint disocclusions from neighbouring transported colour. Prefer the layer
    behind an occluder when an extra part boundary cuts through the hole.
    The ranking depths are from the two KEY flows, not a rendered target."""
    h, w = mask.shape
    yy, xx = np.nonzero(gaps)
    depth = np.zeros_like(mask, dtype=np.float32)
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                a, b = left[y, x], right[y, x]
                if np.float64(a[3]) > 0.08 and np.float64(b[3]) > 0.08:
                    depth[y, x] = min(a[4], b[4])
                elif a[3] > b[3]:
                    depth[y, x] = a[4]
                else:
                    depth[y, x] = b[4]
    for _ in range(22):
        pending = []
        for i in range(len(yy)):
            y, x = yy[i], xx[i]
            if mask[y, x] or x < 1 or y < 1 or x >= w - 1 or y >= h - 1:
                continue
            d = 0.0
            n = 0
            for j in range(y - 1, y + 2):
                for k in range(x - 1, x + 2):
                    if mask[j, k]:
                        d = max(d, np.float64(depth[j, k]))
                        n += 1
            if n < 2:
                continue
            r = g = b = t = 0.0
            for j in range(y - 1, y + 2):
                for k in range(x - 1, x + 2):
                    if mask[j, k]:
                        a = 1.0 / (1.0 + ((depth[j, k] - d) * 25.0) ** 2)
                        r += a * picture[j, k, 0]
                        g += a * picture[j, k, 1]
                        b += a * picture[j, k, 2]
                        t += a
            picture[y, x, 0] = round(r / t)
            picture[y, x, 1] = round(g / t)
            picture[y, x, 2] = round(b / t)
            depth[y, x] = d
            pending.append((y, x))
        if not len(pending):
            break
        for y, x in pending:
            mask[y, x] = 1
    return picture
