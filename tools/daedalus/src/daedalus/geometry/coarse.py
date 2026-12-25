"""A lighter mesh for things that move: fewer triangles over the same points.

Points are never moved, only skipped, so the light mesh bends with the same shares as the full one. An edge is closed by
pulling one of its points onto the other. That is allowed while the squared distance to the faces around (weighted by
their areas) stays below `near`, no face turns over, and no edge grows longer than `long`. The limit on the length is
there because a straight lock of hair does not stay straight when it swings.
"""

import numpy as np
from scipy.spatial import KDTree

NEAR, LONG = 0.00022, 0.022  # metres, for a body of about 1.6 m


def _areas(points, faces):
    a, b, c = (points[faces[:, k]] for k in range(3))
    return np.cross(b - a, c - a)


def _square(normal, away, weight):
    """Rows of the sum of weight * (normal . p + away) ** 2, as ten numbers, and the weight."""
    x, y, z = normal.T
    rows = (x * x, y * y, z * z, x * y, x * z, y * z, x * away, y * away, z * away, away * away, np.ones(len(x)))
    return np.stack(rows, axis=1) * weight[:, None]


def _distance(q, p):
    x, y, z = p.T
    e = q[:, 0] * x * x + q[:, 1] * y * y + q[:, 2] * z * z + q[:, 9]
    e += 2 * (q[:, 3] * x * y + q[:, 4] * x * z + q[:, 5] * y * z + q[:, 6] * x + q[:, 7] * y + q[:, 8] * z)
    return np.maximum(e, 0) / np.maximum(q[:, 10], 1e-30)


def _edges(faces, n):
    """Edges with the smaller point first, how many faces use each, and the kind of each point.

    Kinds: 0 inside, 1 on a rim, 2 never to be moved (a corner of several rims, or of folded faces).
    """
    pairs = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys, uses = np.unique(pairs[:, 0] * n + pairs[:, 1], return_counts=True)
    edges = np.stack([keys // n, keys % n], axis=1)
    rims = np.bincount(edges[uses == 1].ravel(), minlength=n)
    kind = np.where(rims == 0, 0, np.where(rims == 2, 1, 2))
    kind[edges[uses > 2].ravel()] = 2
    return edges, uses, kind


def _clean(faces):
    return faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]


def coarse(points, faces, near=NEAR, long=LONG, rounds=60):
    """Faces over the same points, at most about `near` away from the given ones."""
    points, faces = np.asarray(points, float), _clean(np.asarray(faces, np.int64))
    n = len(points)
    normal = _areas(points, faces)
    area = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(area, 1e-20)[:, None]
    rows = _square(normal, -(normal * points[faces[:, 0]]).sum(1), area)
    q = np.stack([np.bincount(faces.ravel(), np.repeat(r, 3), n) for r in rows.T], axis=1)
    # A rim keeps its line: count the distance from an upright wall along each of its edges, too
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    keys = np.sort(sides, axis=1) @ [n, 1]
    _, at, uses = np.unique(keys, return_index=True, return_counts=True)
    rim = at[uses == 1]
    along = points[sides[rim, 1]] - points[sides[rim, 0]]
    wall = np.cross(along, normal[rim // 3])
    wall /= np.maximum(np.linalg.norm(wall, axis=1), 1e-20)[:, None]
    rows = _square(wall, -(wall * points[sides[rim, 0]]).sum(1), 4 * (along**2).sum(1))
    for k in range(2):
        np.add.at(q, sides[rim, k], rows)

    banned = np.zeros(0, np.int64)
    dice = np.random.default_rng(0)
    for _ in range(rounds):
        edges, uses, kind = _edges(faces, n)
        a, b = edges.T
        length = ((points[a] - points[b]) ** 2).sum(1)
        both = q[a] + q[b]
        price = np.full((2, len(edges)), np.inf)
        for k, (gone, kept) in enumerate(((a, b), (b, a))):
            free = (kind[gone] == 0) | ((kind[gone] == 1) & (uses == 1))
            price[k] = np.where(free, _distance(both, points[kept]) + 1e-7 * length, np.inf)
        way = price.argmin(axis=0)
        cost = price.min(axis=0)
        keys = a * n + b
        good = np.flatnonzero((cost <= near**2) & (length <= long**2) & ~np.isin(keys, banned))
        if not len(good):
            break
        # On a flat place all edges cost the same. Without the dice they would wait for each other, row after row
        rank = np.full(len(edges), len(edges))
        rank[good[np.argsort(cost[good] * (1 + dice.random(len(good))), kind="stable")]] = np.arange(len(good))
        first = np.full(n, len(edges))  # the cheapest edge at each point, then around each point
        np.minimum.at(first, edges.ravel(), np.repeat(rank, 2))
        around = first.copy()
        np.minimum.at(around, a, first[b])
        np.minimum.at(around, b, first[a])
        pick = good[rank[good] == np.minimum(around[a[good]], around[b[good]])]  # no two of them share a face
        gone = np.where(way[pick] == 0, a[pick], b[pick])
        kept = np.where(way[pick] == 0, b[pick], a[pick])
        # The faces around the point that goes: none may turn over or grow too long
        owner = np.full(n, -1)
        owner[gone] = np.arange(len(pick))
        t, corner = np.nonzero(owner[faces] >= 0)
        who = owner[faces[t, corner]]
        c, d = faces[t, (corner + 1) % 3], faces[t, (corner + 2) % 3]
        stays = (c != kept[who]) & (d != kept[who])
        t, who, c, d = t[stays], who[stays], c[stays], d[stays]
        old = np.cross(points[c] - points[gone[who]], points[d] - points[gone[who]])
        x, y = points[c] - points[kept[who]], points[d] - points[kept[who]]
        new = np.cross(x, y)
        turned = (old * new).sum(1) < 0.35 * np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1)
        turned |= np.maximum((x**2).sum(1), (y**2).sum(1)) > long**2
        bad = np.bincount(who[turned], minlength=len(pick)) > 0
        # Points next to both ends belong to the faces of the edge. One more would fold the surface onto itself
        near_gone = np.unique(np.concatenate([who * n + c, who * n + d]))
        beside = np.full(n, -1)
        beside[kept] = np.arange(len(pick))
        t, corner = np.nonzero(beside[faces] >= 0)
        other = beside[faces[t, corner]]
        ring = np.concatenate([other * n + faces[t, (corner + k) % 3] for k in (1, 2)])
        ring = np.unique(ring[(ring % n) != gone[ring // n]])
        shared = np.intersect1d(near_gone, ring, assume_unique=True)
        bad |= np.bincount(shared // n, minlength=len(pick)) != uses[pick]
        banned = np.concatenate([banned, keys[pick[bad]]])
        pick, gone, kept = pick[~bad], gone[~bad], kept[~bad]
        if not len(pick):
            continue
        to = np.arange(n)
        to[gone] = kept
        q[kept] += q[gone]
        faces = _clean(to[faces])
        if len(pick) < 0.002 * len(edges):
            break
    return faces


def _near(p, a, b, c):
    """Distance from points to triangles, row by row."""
    best = np.full(len(p), np.inf)
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    inside = np.ones(len(p), bool)
    for u, v in ((a, b), (b, c), (c, a)):
        s = v - u
        k = np.clip(((p - u) * s).sum(1) / np.maximum((s * s).sum(1), 1e-30), 0, 1)[:, None]
        best = np.minimum(best, np.linalg.norm(p - u - k * s, axis=1))
        inside &= (np.cross(s, p - u) * n).sum(1) >= 0
    return np.where(inside, np.minimum(np.abs(((p - a) * n).sum(1)), best), best)


def gap(points, faces, light, step=0.003, most=6000):
    """How far the points of `faces` lie from the light mesh: (99 of 100 are nearer than, the largest), in metres."""
    if not len(light):
        return np.inf, np.inf
    corners = points[light]
    wide = np.linalg.norm(corners[:, [1, 2, 0]] - corners, axis=2).max(1)
    dots, owner = [], []
    parts = np.maximum(np.ceil(wide / step).astype(int), 1)
    for k in np.unique(parts):
        i, j = np.nonzero(np.add.outer(np.arange(k + 1), np.arange(k + 1)) <= k)
        share = np.stack([k - i - j, i, j], axis=1) / k
        dots.append(np.einsum("gk,tkd->gtd", share, corners[parts == k]).reshape(-1, 3))
        owner.append(np.tile(np.flatnonzero(parts == k), len(share)))
    dots, owner = np.concatenate(dots), np.concatenate(owner)
    used = np.unique(faces)
    p = points[used[:: max(1, len(used) // most)]]
    _, at = KDTree(dots).query(p, k=min(10, len(dots)))
    at = owner[at.reshape(len(p), -1)]
    away = np.min([_near(p, *corners[at[:, k]].transpose(1, 0, 2)) for k in range(at.shape[1])], axis=0)
    return float(np.percentile(away, 99)), float(away.max())


def lighter(points, faces, size=1.0):
    """The light mesh of one part, or the faces themselves where a light one would show. size is the height / 1.6 m."""
    for share in (1, 0.6, 0.35, 0.2):
        light = coarse(points, faces, NEAR * size * share, LONG * size)
        usual, most = gap(points, faces, light, 0.003 * size)
        if usual <= 0.00055 * size and most <= 0.0016 * size:
            return light if len(light) < 0.8 * len(faces) else faces
    return faces
