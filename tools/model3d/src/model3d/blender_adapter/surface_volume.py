"""面の集まりの中と外（numpy だけ。surface_pairs と check.contacts・check.penetration が使う）。

面どうしの交わりだけでは、まるごと中に入った物と、どれだけ深く入ったかが分からない。ここは、つながり（殻）ごとに、相手の殻の中にある
点（頂点と面の中心）と、その点から相手の面までの距離を出す。

- 中を持つのは閉じた殻だけ。面を分けたときに切れた継ぎ目（同じ位置に分かれた頂点）は、つないでから閉じているかを見る。二重の面は 1 枚と数える。
- 閉じていない殻の箱の中に、相手の殻がまるごと収まっているときは、中かどうかを決められない。面の向きがそろい、その点を囲む割合（立体角）が
  4 分の 1 以下なら外とする。それ以外は「調べられない」として返す（合格の根拠にしない）。
- 深さは点での値。いちばん深い所が点の間にあると、少し小さく出る。
"""
import numpy as np

WELD = 1e-6                                               # 継ぎ目の頂点を同じとみなす近さ（全体の大きさに対する割合）
RAYS = np.array([[0.7071, 0.2633, 0.6563], [0.4636, 0.8585, -0.2192], [-0.1815, 0.5836, 0.7915]])
OUTSIDE = 0.25                                            # 開いた殻が点を囲む割合が、これ以下なら外とする


def _connected(faces, count):
    """面が分け合う頂点でつながる組の、いちばん小さい頂点の番号（頂点ごと）。"""
    parent = np.arange(count)
    while True:
        new = parent.copy()
        np.minimum.at(new, faces.ravel(), np.repeat(parent[faces].min(axis=1), 3))
        new = new[new]
        if np.array_equal(new, parent):
            return parent
        parent = new


def _odd_edges(faces):
    """奇数枚の面が使う辺（つぶれた面と、同じ 3 点の二重の面は数えない）。"""
    row = np.sort(faces, axis=1)
    row = np.unique(row[(row[:, 0] != row[:, 1]) & (row[:, 1] != row[:, 2])], axis=0)
    edges, times = np.unique(np.concatenate((row[:, :2], row[:, 1:], row[:, ::2])), axis=0, return_counts=True)
    return edges[times % 2 == 1]


def _weld(chosen, points):
    """chosen の頂点のうち、同じ位置にあるものを 1 つの番号へまとめた、頂点ごとの番号。"""
    index = np.arange(len(points))
    step = WELD * max(float(np.ptp(points[chosen], axis=0).max()), 1e-12)
    names = np.arange(len(chosen))
    for shift in (0.0, 0.5):                             # 目の境目で分かれた組も、半分ずらした目でまとめる
        _, group = np.unique(np.round(points[chosen] / step + shift), axis=0, return_inverse=True)
        lowest = np.full(len(chosen), len(chosen))
        np.minimum.at(lowest, group.ravel(), names)
        names = lowest[group.ravel()]
    index[chosen] = chosen[names]
    return index


class Shells:
    """面のつながりごとの番号 label（面ごと）と、閉じているか closed（つながりごと）。位置 points は継ぎ目を探すためだけに使う。"""

    def __init__(self, faces, points):
        parent = _connected(faces, len(points))
        odd = _odd_edges(faces)
        if len(odd):
            welded = _weld(np.unique(odd), points)[faces]
            parent, faces = _connected(welded, len(points)), welded
            odd = _odd_edges(faces)
        roots, self.label = np.unique(parent[faces[:, 0]], return_inverse=True)
        self.closed = ~np.isin(roots, parent[odd.ravel()])
        row = np.sort(faces, axis=1)
        single = np.zeros(len(faces), dtype=bool)
        single[np.unique(row, axis=0, return_index=True)[1]] = True
        self.single = single & (row[:, 0] != row[:, 1]) & (row[:, 1] != row[:, 2])
        directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))[np.tile(self.single, 3)]
        owner = np.tile(self.label, 3)[np.tile(self.single, 3)]
        _, first, times = np.unique(directed, axis=0, return_index=True, return_counts=True)
        self.oriented = np.ones(len(roots), dtype=bool)   # 隣り合う面の向きがそろっているか
        self.oriented[owner[first[times > 1]]] = False


def layers(lo, hi):
    levels = [(lo, hi)]
    while len(lo) > 1:
        cuts = np.arange(0, len(lo), 2)
        lo, hi = np.minimum.reduceat(lo, cuts, axis=0), np.maximum.reduceat(hi, cuts, axis=0)
        levels.append((lo, hi))
    return levels


def _descend(levels, count, keep):
    """count 個の点を箱の木の上から下ろし、最後の段に残った組 (点, 三角形)。keep(段, 点, 箱) で残す組を選ぶ。"""
    p, node = np.arange(count), np.zeros(count, dtype=np.int64)
    for level in range(len(levels) - 1, -1, -1):
        if level < len(levels) - 1:
            p, node = np.tile(p, 2), np.concatenate((2 * node, 2 * node + 1))
            real = node < len(levels[level][0])
            p, node = p[real], node[real]
        chosen = keep(level, p, node)
        p, node = p[chosen], node[chosen]
    return p, node


def _crossed(points, tri, direction):
    """点から direction へ伸ばした線が通る三角形の組 (点, 三角形)。"""
    side = np.cross(direction, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    frame = np.stack((side, np.cross(direction, side), direction), axis=1)
    p, t = points @ frame, tri @ frame
    levels = layers(t.min(axis=1), t.max(axis=1))
    rows = []
    for start in range(0, len(p), 4096):
        q = p[start:start + 4096]

        def reach(level, i, node, q=q):
            lo, hi = levels[level]
            return (q[i, 0] >= lo[node, 0]) & (q[i, 1] >= lo[node, 1]) & (q[i] <= hi[node]).all(axis=1)
        i, k = _descend(levels, len(q), reach)
        a, b, c = (t[k, n] for n in range(3))
        x = q[i]
        area = [(m[:, 0] - n[:, 0]) * (x[:, 1] - n[:, 1]) - (m[:, 1] - n[:, 1]) * (x[:, 0] - n[:, 0]) for n, m in ((b, c), (c, a), (a, b))]
        total = area[0] + area[1] + area[2]
        inside = ((area[0] >= 0) & (area[1] >= 0) & (area[2] >= 0)) | ((area[0] <= 0) & (area[1] <= 0) & (area[2] <= 0))
        height = sum(w * v[:, 2] for w, v in zip(area, (a, b, c), strict=True)) / np.where(total != 0, total, 1.0)
        hit = inside & (total != 0) & (height > x[:, 2])
        rows.append((i[hit] + start, k[hit]))
    return np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])


def inside(points, tri, shell, count):
    """点が中にある殻の組 (点, 殻)。tri は閉じた殻の三角形、shell はその殻の番号（count 未満）。3 本の線の多数決。"""
    votes = []
    for direction in RAYS / np.linalg.norm(RAYS, axis=1)[:, None]:
        p, k = _crossed(points, tri, direction)
        key, times = np.unique(p * count + shell[k], return_counts=True)
        votes.append(key[times % 2 == 1])
    key, times = np.unique(np.concatenate(votes), return_counts=True)
    key = key[times >= 2]
    return key // count, key % count


def nearest(points, tri, distance):
    """点ごとの、いちばん近い三角形までの (距離, 三角形の番号)。distance(点, 三角形) は組ごとの距離。"""
    levels = layers(tri.min(axis=1), tri.max(axis=1))
    out, which = np.empty(len(points)), np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), 1024):
        q = points[start:start + 1024]
        bound = np.full(len(q), np.inf)

        def close(level, i, node, q=q, bound=bound):
            lo, hi = levels[level]
            low, high = q[i] - lo[node], q[i] - hi[node]
            np.minimum.at(bound, i, (np.maximum(np.abs(low), np.abs(high)) ** 2).sum(axis=1))
            return (np.maximum(np.maximum(-low, high), 0.0) ** 2).sum(axis=1) <= bound[i] * (1 + 1e-9)
        i, k = _descend(levels, len(q), close)
        d = np.concatenate([distance(q[i[n:n + 50000]], tri[k[n:n + 50000]]) for n in range(0, len(i), 50000)])
        order = np.lexsort((k, d, i))
        first = order[np.unique(i[order], return_index=True)[1]]
        out[start:start + 1024], which[start:start + 1024] = d[first], k[first]
    return out, which


def winding(points, tri):
    """三角形の集まりが点を囲む割合（閉じた殻の中なら ±1、外なら 0）。"""
    total = np.zeros(len(points))
    for n, point in enumerate(points):
        a, b, c = (tri[:, k] - point for k in range(3))
        la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        det = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
        total[n] = np.arctan2(det, den).sum() / (2 * np.pi)
    return total
