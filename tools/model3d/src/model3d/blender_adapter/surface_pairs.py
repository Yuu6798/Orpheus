"""三角形の面どうしの交わり・距離・包み込み（numpy だけ。Blender の中でも外でも使う）。

頂点が相手の中にあるかだけを見る検査（check.penetration の vertices）は、頂点がどれも外にあるまま面が突き抜ける失敗（脚が布を
通り抜ける、細い棒が薄い板を貫く）を拾えない。ここは三角形の組を、分離軸（2 つの法線・辺どうしの外積 9 本・面の中の向き 6 本）で調べる。

- pair_depth は、交わった 2 枚の三角形を離すのに要る距離。面の細かさで上限が決まり（細かい面ほど小さい）、沈んだ深さではない。
- 沈んだ深さは、相手の閉じた殻の中にある点（頂点と面の中心）から、相手の面までの距離（enclosures。中と外は surface_volume.py）。
- 深さが tolerance 以下の組は「触れているだけ」（touch）。くっつけて置いた面・同じ平面の面は、交わりに数えない。
- 交わりがあっても、まるごと中に入った部分（contained）は必ず別に調べる。相手の殻が開いていて決められないときは doubt に出す。
- 候補は、面を並べ替えて作る箱の木で絞る。箱は姿勢ごとに作り直すので、木の形は速さにしか効かない。
"""
import os
import sys

import numpy as np

try:   # パッケージとして読むとき
    from . import surface_volume
except ImportError:   # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import surface_volume

EPS = 1e-12
TOLERANCE = 1e-6                                          # これ以下の深さは触れているだけとみなす（m）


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


def point_distance(points, tri):
    """点と三角形の組の距離 (N,)。"""
    best = _point_face_distance(points, tri)
    for k in range(3):
        edge = tri[:, (k + 1) % 3] - tri[:, k]
        along = np.clip(((points - tri[:, k]) * edge).sum(-1) / np.maximum((edge * edge).sum(-1), EPS * EPS), 0, 1)
        best = np.minimum(best, np.linalg.norm(points - tri[:, k] - along[:, None] * edge, axis=-1))
    return best


class Surface:
    """三角形の面の集まり。faces は頂点の番号 (T,3)。place(points) で今の姿勢の位置を入れてから使う。

    active は調べる面（真偽 (T,)。省くと全部）。外した面は突き抜けに数えないが、殻が閉じているかと、中にある物を調べるときには使う。
    面の番号は、いつも faces の並びの番号。"""

    def __init__(self, faces, points, active=None):
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        points = np.asarray(points, dtype=np.float64)
        self.active = np.ones(len(self.faces), dtype=bool) if active is None else np.asarray(active, dtype=bool)
        if not self.active.any():
            raise ValueError("面がありません")
        self.near = _order(points[self.faces].mean(axis=1), np.arange(len(self.faces)))        # 近い面が続く並び
        self.order = self.near[self.active[self.near]]
        self.sorted_faces = self.faces[self.order]
        self.shells = surface_volume.Shells(self.faces, points)
        self.place(points)

    def place(self, points):
        self.points = np.asarray(points, dtype=np.float64)
        self.tri = self.points[self.sorted_faces]
        self.levels = surface_volume.layers(self.tri.min(axis=1), self.tri.max(axis=1))
        return self

    @property
    def bounds(self):
        lo, hi = self.levels[-1]
        return lo[0], hi[0]

    def shell_bounds(self, chosen):
        """殻ごとの箱 (下, 上)。chosen の面だけで測る（その面の無い殻は、下が inf・上が -inf）。"""
        count = len(self.shells.closed)
        lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
        tri, label = self.points[self.faces[chosen]], self.shells.label[chosen]
        np.minimum.at(lo, label, tri.min(axis=1))
        np.maximum.at(hi, label, tri.max(axis=1))
        return lo, hi

    def samples(self):
        """調べる面の頂点と中心: (点, 面の番号)。頂点は、使う面のうち 1 枚の番号を付ける。"""
        chosen = np.flatnonzero(self.active)
        used, first = np.unique(self.faces[chosen].ravel(), return_index=True)
        return (np.concatenate((self.points[used], self.points[self.faces[chosen]].mean(axis=1))),
                np.concatenate((chosen[first // 3], chosen)))

    def touched(self, chosen):
        """samples の点の番号 chosen を使う、調べる面の番号。"""
        active = np.flatnonzero(self.active)
        used = np.unique(self.faces[active].ravel())
        marked = np.zeros(len(self.points), dtype=bool)
        marked[used[chosen[chosen < len(used)]]] = True
        hit = marked[self.faces[active]].any(axis=1)
        hit[chosen[chosen >= len(used)] - len(used)] = True
        return active[hit]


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
    left, right, value = (np.concatenate(part) for part in zip(*rows, strict=True))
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


def _pairs_in_boxes(lo, hi, low, high):
    """箱 (lo, hi) が箱 (low, high) に収まる組 (内, 外)。"""
    rows = [np.flatnonzero(((lo >= a) & (hi <= b)).all(axis=1) & (lo <= hi).all(axis=1)) for a, b in zip(low, high, strict=True)]
    return [(int(i), k) for k, row in enumerate(rows) for i in row]


def _coincident(inner, outer, shell, other, tolerance):
    """inner の閉じた殻 shell の表面が全部 outer の殻 other の面の上にあるとき、体積も重なっているか（面のすぐ内側の点で確かめる）。"""
    own, held = inner.shells, outer.shells
    tri = inner.points[inner.faces[(own.label == shell) & own.single]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(normal, axis=1)
    big = np.argsort(-size)[:8]
    big = big[size[big] > 0]
    step = np.maximum(np.sqrt(size[big]) * 1e-3, 4 * tolerance)[:, None] * normal[big] / size[big, None]
    probes = np.concatenate((tri[big].mean(axis=1) - step, tri[big].mean(axis=1) + step))
    within = [np.isin(np.arange(len(probes)), surface_volume.inside(probes, t, np.zeros(len(t), dtype=np.int64), 1)[0])
              for t in (tri, outer.points[outer.faces[(held.label == other) & held.single]])]
    return bool((within[0] & within[1]).any())


def enclosures(inner, outer, tolerance=TOLERANCE):
    """inner の点（頂点と面の中心）が、outer の閉じた殻の中にある所。戻り: (見つけた所の並び, 調べられなかった組の並び)。

    見つけた所は殻の組ごとに 1 つ: whole（inner の殻がまるごと中）・depth（いちばん深い点から面までの距離。面がぴったり重なった殻は None）・
    faces と depths（中にある点ごとの、inner の面の番号と深さ）・all_faces（その点を使う面の全部）・
    face と other（いちばん深い点の、両側の面の番号）・at・outer_faces（外の殻の面）。
    調べられなかった組は、inner の殻が、閉じていない outer の殻の箱に収まり、囲まれているかを決められないもの。"""
    own, held = inner.shells, outer.shells
    used = np.unique(held.label[outer.active])            # 面を 1 枚も見ない殻は、相手にしない
    points, faces = inner.samples()
    shell = own.label[faces]
    lo, hi = inner.shell_bounds(inner.active)
    low, high = outer.shell_bounds(np.ones(len(outer.faces), dtype=bool))
    skip = ~np.isin(np.arange(len(held.closed)), used)
    low[skip], high[skip] = np.inf, -np.inf
    nested = _pairs_in_boxes(lo, hi, low - tolerance, high + tolerance)
    found, seen = [], set()
    near_first = outer.near[held.single[outer.near]]
    solid = near_first[(held.closed & ~skip)[held.label[near_first]]]
    if len(solid):
        tri, label = outer.points[outer.faces[solid]], held.label[solid]
        near = np.flatnonzero(((points >= tri.min(axis=(0, 1))) & (points <= tri.max(axis=(0, 1)))).all(axis=1))
        which, where = surface_volume.inside(points[near], tri, label, len(held.closed)) if len(near) else (near, near)
        which = near[which]
        for k in np.unique(where):
            chosen = solid[label == k]
            shape = outer.points[outer.faces[chosen]]
            held_points = which[where == k]
            depth, other = surface_volume.nearest(points[held_points], shape, point_distance)
            for i in np.unique(shell[held_points]):
                mine = (shell[held_points] == i) & (depth > tolerance)
                if not mine.any():
                    continue
                seen.add((int(i), int(k)))
                rest = np.setdiff1d(np.flatnonzero(shell == i), held_points)
                far = ((points[rest] < low[k] - tolerance) | (points[rest] > high[k] + tolerance)).any(axis=1).any()
                whole = not far and (not len(rest) or bool((surface_volume.nearest(points[rest], shape, point_distance)[0] <= tolerance).all()))
                best = np.flatnonzero(mine)[depth[mine].argmax()]
                found.append({"whole": whole, "depth": float(depth[best]), "faces": faces[held_points[mine]], "depths": depth[mine],
                              "all_faces": inner.touched(held_points[mine]), "face": int(faces[held_points[best]]), "other": int(chosen[other[best]]), "at": points[held_points[best]],
                              "outer_faces": np.flatnonzero(held.label == k), "shells": (int(i), int(k))})
    doubt = []
    for i, k in nested:
        if (i, k) in seen:
            continue
        mine = shell == i
        shape = near_first[held.label[near_first] == k]
        if held.closed[k]:                               # 中の点が無い: 面がぴったり重なっているかだけを見る
            if own.closed[i] and (surface_volume.nearest(points[mine], outer.points[outer.faces[shape]], point_distance)[0] <= tolerance).all() \
                    and _coincident(inner, outer, i, k, tolerance):
                found.append({"whole": True, "depth": None, "faces": np.unique(faces[mine]), "depths": np.zeros(0),
                              "all_faces": np.unique(faces[mine]), "face": int(faces[mine][0]), "other": int(shape[0]), "at": points[mine].mean(axis=0), "outer_faces": np.flatnonzero(held.label == k), "shells": (i, k)})
            continue
        some = points[mine][np.linspace(0, mine.sum() - 1, 8).astype(int)]
        if held.oriented[k] and np.abs(surface_volume.winding(some, outer.points[outer.faces[shape]])).min() <= surface_volume.OUTSIDE:
            continue
        doubt.append({"face": int(faces[mine][0]), "other": int(shape[0]), "shells": (i, k)})
    return found, doubt


def contact(a, b, near=0.0, tolerance=TOLERANCE):
    """2 つの面の集まりの、いまの姿勢での状態。戻り: {"found": [結果, …], "doubt": [調べられなかった組, …]}。

    結果の state は cross（突き抜け・一部が中に沈んだ所。全部で 1 つ）、contained（まるごと中に入った殻。殻ごとに 1 つ）、
    touch（どちらも無く near 以内）。cross と contained は、どちらかがあっても、もう一方を必ず調べる。"""
    left, right, depth = crossings(a, b, tolerance)
    inside, doubt = [], []
    for name, inner, outer in (("a", a, b), ("b", b, a)):
        rows, unsure = enclosures(inner, outer, tolerance)
        inside += [{**row, "inner": name} for row in rows]
        doubt += [{**row, "inner": name} for row in unsure]
    sides = lambda row: [row["face"], row["other"]] if row["inner"] == "a" else [row["other"], row["face"]]     # noqa: E731
    middle = lambda i, j: [float(x) for x in (a.points[a.faces[i]].mean(axis=0) + b.points[b.faces[j]].mean(axis=0)) / 2]     # noqa: E731
    found, partial = [], [row for row in inside if not row["whole"]]
    if len(left) or partial:
        row = {"state": "cross", "pairs": int(len(left)), "faces_a": int(len(np.unique(left))), "faces_b": int(len(np.unique(right))),
               "depth": 0.0, "depth_known": bool((a.shells.closed[a.shells.label[left]] | b.shells.closed[b.shells.label[right]]).all())}
        if len(left):
            k = int(depth.argmax())
            row.update({"depth": float(depth[k]), "worst": [int(left[k]), int(right[k])], "at": middle(left[k], right[k])})
        deepest = max(partial, key=lambda item: item["depth"], default=None)
        if deepest is not None and deepest["depth"] > row["depth"]:
            row.update({"depth": deepest["depth"], "worst": sides(deepest), "at": [float(x) for x in deepest["at"]]})
        found.append(row)
    found += [{"state": "contained", "inner": row["inner"], "depth": row["depth"], "worst": sides(row), "at": [float(x) for x in row["at"]]}
              for row in inside if row["whole"]]
    if not found and near > 0:
        left, right, gap = near_pairs(a, b, near, tolerance)
        if len(left):
            k = int(gap.argmin())
            found.append({"state": "touch", "pairs": int(len(left)), "gap": float(gap[k]), "worst": [int(left[k]), int(right[k])],
                          "at": middle(left[k], right[k])})
    return {"found": found, "doubt": [{"inner": row["inner"], "worst": sides(row)} for row in doubt]}
