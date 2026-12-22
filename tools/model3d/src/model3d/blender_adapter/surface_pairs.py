"""三角形の面どうしの交わり・距離・包み込み（numpy だけ。Blender の中でも外でも使う）。

頂点が相手の中にあるかだけを見る検査（check.penetration の vertices）は、頂点がどれも外にあるまま面が突き抜ける失敗（脚が布を
通り抜ける、細い棒が薄い板を貫く）を拾えない。ここは三角形の組を、分離軸（2 つの法線・辺どうしの外積 9 本・面の中の向き 6 本）で調べる。

- 深さ: 分離軸ごとの「離すのに要る移動」のいちばん小さい値。2 枚の三角形を離すのに要る距離で、物体の全体を抜くのに要る距離ではない。
- 深さが tolerance 以下の組は「触れているだけ」（touch）。くっつけて置いた面・同じ平面の面は、交わりに数えない。
- 候補は、面を並べ替えて作る箱の木で絞る。箱は姿勢ごとに作り直すので、木の形は速さにしか効かない。
"""
import numpy as np

EPS = 1e-12
TOLERANCE = 1e-6                                          # これ以下の深さは触れているだけとみなす（m）
RAYS = np.array([[0.7071, 0.2633, 0.6563], [0.4636, 0.8585, -0.2192], [-0.1815, 0.5836, 0.7915]])


def pair_depth(a, b):
    """三角形の組 a, b（どちらも (N,3,3)）を離すのに要る距離 (N,)。離れていれば 0 以下（その軸でのすき間）。"""
    u, v = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    p, q = np.cross(u[:, 0], u[:, 1]), np.cross(v[:, 0], v[:, 1])
    axes = np.concatenate((p[:, None], q[:, None], np.cross(u[:, :, None], v[:, None, :]).reshape(-1, 9, 3),
                           np.cross(u, p[:, None]), np.cross(v, q[:, None])), axis=1)
    length = np.linalg.norm(axes, axis=-1)
    scale = np.maximum(np.abs(u).max(axis=(1, 2)), np.abs(v).max(axis=(1, 2)))[:, None]
    # 平行な辺どうしの外積（長さがほぼ 0）は軸にならない。面の中の向きは長さの 3 乗の大きさなので、軸ごとに比べる
    power = np.concatenate((np.full(11, 2.0), np.full(6, 3.0)))
    usable = length > 1e-7 * scale ** power
    unit = axes / np.where(usable, length, 1.0)[..., None]
    x = np.einsum("nij,nkj->nik", unit, a - a[:, :1])     # 原点の近くで計算する（舞台の遠くでも桁を落とさない）
    y = np.einsum("nij,nkj->nik", unit, b - a[:, :1])
    apart = np.minimum(x.max(-1) - y.min(-1), y.max(-1) - x.min(-1))
    return np.where(usable, apart, np.inf).min(axis=1)


def _segment_distance(p, d, q, e):
    """線分 p + s d と q + t e（どちらも 0〜1）の距離 (N,)。"""
    r = p - q
    a, b, c = (d * d).sum(-1), (d * e).sum(-1), (e * e).sum(-1)
    f, g = (d * r).sum(-1), (e * r).sum(-1)
    det = a * c - b * b
    s = np.where(det > EPS * np.maximum(a * c, EPS), np.clip((b * g - c * f) / np.where(det > 0, det, 1.0), 0, 1), 0.0)
    t = np.clip((b * s + g) / np.where(c > EPS, c, 1.0), 0, 1)
    s = np.clip((b * t - f) / np.where(a > EPS, a, 1.0), 0, 1)
    return np.linalg.norm(r + s[..., None] * d - t[..., None] * e, axis=-1)


def _point_face_distance(p, tri):
    """点 p (N,3) を三角形 tri (N,3,3) の面へまっすぐ下ろせるときの距離。三角形の外へ落ちるなら inf（辺の距離が答えになる）。"""
    a = tri[:, 0]
    u, v, w = tri[:, 1] - a, tri[:, 2] - a, p - a
    uu, uv, vv = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1)
    wu, wv = (w * u).sum(-1), (w * v).sum(-1)
    det = uu * vv - uv * uv
    ok = det > EPS * np.maximum(uu * vv, EPS)
    den = np.where(ok, det, 1.0)
    s, t = (vv * wu - uv * wv) / den, (uu * wv - uv * wu) / den
    n = np.cross(u, v)
    height = np.abs((w * n).sum(-1)) / np.maximum(np.linalg.norm(n, axis=-1), EPS)
    return np.where(ok & (s >= 0) & (t >= 0) & (s + t <= 1), height, np.inf)


def pair_distance(a, b):
    """交わっていない三角形の組の距離 (N,)（頂点と面 6 通り、辺と辺 9 通りのいちばん近いもの）。"""
    best = np.full(len(a), np.inf)
    for k in range(3):
        best = np.minimum(best, _point_face_distance(a[:, k], b))
        best = np.minimum(best, _point_face_distance(b[:, k], a))
        for j in range(3):
            best = np.minimum(best, _segment_distance(a[:, k], a[:, (k + 1) % 3] - a[:, k], b[:, j], b[:, (j + 1) % 3] - b[:, j]))
    return best


def _order(centres, ids):
    if len(ids) <= 32:
        return ids
    axis = np.ptp(centres[ids], axis=0).argmax()
    mid = len(ids) // 2
    ids = ids[np.argpartition(centres[ids, axis], mid)]
    return np.concatenate((_order(centres, ids[:mid]), _order(centres, ids[mid:])))


class Surface:
    """三角形の面の集まり。faces は頂点の番号 (T,3)。place(points) で今の姿勢の位置を入れてから使う。"""

    def __init__(self, faces, points):
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        points = np.asarray(points, dtype=np.float64)
        if not len(self.faces):
            raise ValueError("面がありません")
        self.order = _order(points[self.faces].mean(axis=1), np.arange(len(self.faces)))
        self.sorted_faces = self.faces[self.order]
        self.parts = None
        self.place(points)

    def place(self, points):
        self.points = np.asarray(points, dtype=np.float64)
        self.tri = self.points[self.sorted_faces]
        lo, hi = self.tri.min(axis=1), self.tri.max(axis=1)
        self.levels = [(lo, hi)]
        while len(lo) > 1:
            cuts = np.arange(0, len(lo), 2)
            lo, hi = np.minimum.reduceat(lo, cuts, axis=0), np.maximum.reduceat(hi, cuts, axis=0)
            self.levels.append((lo, hi))
        return self

    @property
    def bounds(self):
        lo, hi = self.levels[-1]
        return lo[0], hi[0]

    def shells(self):
        """つながりごとの (面, 閉じているか)。面のつなぎ方は姿勢で変わらないので、1 回だけ調べる。"""
        if self.parts is None:
            self.parts = shells(self.faces, len(self.points))
        return self.parts


def shells(faces, vertex_count):
    """面のつながり（頂点を分け合う）ごとの (面の配列, 閉じているか)。"""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    parent = np.arange(vertex_count)
    while True:                                          # いちばん小さい番号へ寄せる（変わらなくなるまで）
        low = parent[faces].min(axis=1)
        new = parent.copy()
        np.minimum.at(new, faces.ravel(), np.repeat(low, 3))
        new = new[new]
        if np.array_equal(new, parent):
            break
        parent = new
    label = parent[faces[:, 0]]
    out = []
    for k in np.unique(label):
        part = faces[label == k]
        edges = np.sort(np.concatenate((part[:, [0, 1]], part[:, [1, 2]], part[:, [2, 0]])), axis=1)
        out.append((part, bool((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())))
    return out


def candidates(a, b, margin=0.0):
    """箱が（margin まで広げて）重なる三角形の組を、少しずつ返す（並べ替えた後の番号）。"""
    todo = [(len(a.levels) - 1, len(b.levels) - 1, np.array([0]), np.array([0]))]
    while todo:
        i, j, p, q = todo.pop()
        lo, hi = a.levels[i]
        low, high = b.levels[j]
        valid = (p < len(lo)) & (q < len(low))
        p, q = p[valid], q[valid]
        keep = ((lo[p] <= high[q] + margin) & (low[q] <= hi[p] + margin)).all(axis=1)
        p, q = p[keep], q[keep]
        if not len(p):
            continue
        if not i and not j:
            yield p, q
            continue
        for start in range(0, len(p), 4096):
            s, t = p[start:start + 4096], q[start:start + 4096]
            if i >= j:
                todo.append((i - 1, j, np.concatenate((2 * s, 2 * s + 1)), np.tile(t, 2)))
            else:
                todo.append((i, j - 1, np.tile(s, 2), np.concatenate((2 * t, 2 * t + 1))))


def _collect(a, b, margin, same, measure):
    rows = []
    for p, q in candidates(a, b, margin):
        if same:                                         # 自分どうし: 組は 1 回だけ、頂点を分け合う隣の面は除く
            keep = p < q
            p, q = p[keep], q[keep]
            if len(p):
                shared = (a.sorted_faces[p][:, :, None] == a.sorted_faces[q][:, None, :]).any(axis=(1, 2))
                p, q = p[~shared], q[~shared]
        for start in range(0, len(p), 20000):
            s, t = p[start:start + 20000], q[start:start + 20000]
            keep, value = measure(a.tri[s], b.tri[t])
            if keep.any():
                rows.append((a.order[s[keep]], b.order[t[keep]], value[keep]))
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    left, right, value = (np.concatenate(part) for part in zip(*rows))
    order = np.lexsort((right, left))
    return left[order], right[order], value[order]


def crossings(a, b=None, tolerance=TOLERANCE):
    """突き抜けている三角形の組 (a の面の番号, b の面の番号, 深さ)。b を省くと自分どうし（頂点を分け合う面は除く）。"""
    def measure(x, y):
        depth = pair_depth(x, y)
        return depth > tolerance, depth
    return _collect(a, a if b is None else b, 0.0, b is None, measure)


def near_pairs(a, b, distance, tolerance=TOLERANCE):
    """distance より近い三角形の組 (a の面, b の面, 距離)。交わっている組の距離は 0。"""
    def measure(x, y):
        gap = np.where(pair_depth(x, y) > tolerance, 0.0, pair_distance(x, y))
        return gap < distance, gap
    return _collect(a, b, distance, False, measure)


def inside_shell(points, triangles):
    """閉じた殻 triangles（(T,3,3)）の中にある点 (N,)。3 本の光線の多数決。"""
    votes = np.zeros(len(points), dtype=int)
    a = triangles[:, 0]
    e, f = triangles[:, 1] - a, triangles[:, 2] - a
    for direction in RAYS:
        h = np.cross(direction, f)
        det = (e * h).sum(-1)
        ok = np.abs(det) > 1e-18
        den = np.where(ok, det, 1.0)
        for n, point in enumerate(points):
            s = point - a
            q = np.cross(s, e)
            u, v, t = (s * h).sum(-1) / den, (q @ direction) / den, (f * q).sum(-1) / den
            votes[n] += int((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)).sum() % 2)
    return votes >= 2


def contained(a, b):
    """交わりの無い a と b で、一方のつながりがまるごと他方の閉じた殻の中にあるか。戻り: "a"（a が b の中）・"b"・None。"""
    for name, inner, outer in (("a", a, b), ("b", b, a)):
        seeds = np.array([inner.points[part[0, 0]] for part, _ in inner.shells()])
        for shell, closed in outer.shells():
            if not closed:                               # 開いた面は中を持たない
                continue
            tri = outer.points[shell]
            lo, hi = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
            some = seeds[((seeds >= lo) & (seeds <= hi)).all(axis=1)]
            if len(some) and inside_shell(some, tri).any():
                return name
    return None


def contact(a, b, near=0.0, tolerance=TOLERANCE):
    """2 つの面の集まりの、いまの姿勢での状態。state は cross（突き抜け）・contained（まるごと中）・touch（near 以内）・apart。"""
    left, right, depth = crossings(a, b, tolerance)
    if len(left):
        k = int(depth.argmax())
        return {"state": "cross", "pairs": int(len(left)), "faces_a": int(len(np.unique(left))), "faces_b": int(len(np.unique(right))),
                "depth": float(depth[k]), "worst": [int(left[k]), int(right[k])],
                "at": [float(x) for x in (a.points[a.faces[left[k]]].mean(axis=0) + b.points[b.faces[right[k]]].mean(axis=0)) / 2]}
    inner = contained(a, b)
    if inner:
        return {"state": "contained", "inner": inner}
    if near > 0:
        left, right, gap = near_pairs(a, b, near, tolerance)
        if len(left):
            k = int(gap.argmin())
            return {"state": "touch", "pairs": int(len(left)), "gap": float(gap[k]), "worst": [int(left[k]), int(right[k])],
                    "at": [float(x) for x in (a.points[a.faces[left[k]]].mean(axis=0) + b.points[b.faces[right[k]]].mean(axis=0)) / 2]}
    return {"state": "apart"}
