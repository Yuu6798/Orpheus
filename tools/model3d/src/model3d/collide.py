"""閉じたメッシュに対する点の内外判定と、中の点を外へ出す補正。

- 内外は**複数方向の光線と面の交わりの回数の奇偶**で決める（多数決）。最も近い面の向きで決める方法
  （Blender の Shrinkwrap の Outside など）は、口の開いた筒やふさいだ口のふちで読み違えた（2026-11-02 の記録）。
  辺や頂点を共有する三角形を同じ距離で通る交点は 1 回と数える（四角形の対角線をちょうど通る光線で奇偶が反転しないため）。
- 補正は、中の点を最も近い面の上へ出し、面の外向き法線の方向に余裕（clearance）だけ離す。外にあっても余裕より
  近い点は、面から点へ向かう方向に余裕まで離す（pad_outside）。
- 速さに入れない: ここは位置だけを直す。押し出し量を速度に混ぜると弾んで裏返る（同じ記録）。
- 速い探し方（search="grid"、既定）: 光線の向きに垂直な面に三角形を写し、その面の格子の目ごとに、写した三角形の範囲が掛かる
  三角形を並べておく。点は、写した位置の目の三角形とだけ交わりを調べる。光線が通る三角形は、写すと必ず点を含むので、候補から
  漏れない（範囲は少し広げてある）。交わりの式と同じ距離の畳み方は総当たり（search="all"）と同じで、答えも同じになる。
"""
import numpy as np

from . import spatial
from .io import ToolError

DIRECTIONS = np.array([[0.3137, 0.7121, 0.6273], [-0.6071, 0.3463, -0.7152], [0.5205, -0.8101, 0.2697]])
DIRECTIONS = DIRECTIONS / np.linalg.norm(DIRECTIONS, axis=1)[:, None]
BUDGET = 1_500_000  # 1 回の計算で扱う 点 × 三角形 の数（メモリの上限）
SEARCHES = ("grid", "all")   # 内外の判定の候補の探し方（格子で絞る・総当たり）
GRID_CELLS = 4096            # 格子の目の数の上限（三角形の数より多くしない）
GRID_PAIRS = 2_000_000       # 1 回の計算で扱う（点, 候補の三角形）の組の数（メモリの上限）


def _triangles(mesh):
    points = mesh.triangle_points()
    if not len(points):
        raise ToolError("衝突相手に面がありません")
    return points


def _triangles_and_verts(mesh):
    """三角形座標 (T,3,3) と、三角形に実際に参照される頂点座標だけを返す（未参照頂点による誤った上界を防ぐ）。"""
    if hasattr(mesh, "triangles") and hasattr(mesh, "vertices"):
        tri_idx, _ = mesh.triangles()
        if not len(tri_idx):
            raise ToolError("衝突相手に面がありません")
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        used = np.unique(tri_idx)
        return verts[tri_idx], verts[used]
    return _triangles(mesh), None


def directions_of(directions):
    """内外判定に使う方向。None なら既定の 3 本。[[x, y, z], …] で 1 本以上・有限・長さ 0 でないことを確かめて正規化する。
    偶数本だと同数（引き分け）を外と数えるので、奇数本を勧める。"""
    if directions is None:
        return DIRECTIONS
    dirs = np.asarray(directions, dtype=np.float64)
    if dirs.ndim != 2 or dirs.shape[1] != 3 or len(dirs) == 0:
        raise ToolError("directions は [[x, y, z], …]（1 本以上）にしてください")
    if not np.isfinite(dirs).all():
        raise ToolError("directions に非有限の値があります")
    norms = np.linalg.norm(dirs, axis=1)
    if (norms <= 0).any():
        raise ToolError("directions に長さ 0 のベクトルがあります")
    return dirs / norms[:, None]


def _chunks(count, per_item):
    size = max(1, BUDGET // max(per_item, 1))
    for start in range(0, count, size):
        yield start, min(count, start + size)


def ray_hits(origins, direction, tri, eps=1e-12):
    """各点から direction へ飛ばした光線が三角形と交わる回数（Möller–Trumbore）。同じ距離の交点は 1 回と数える。"""
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(direction, dtype=np.float64)
    tolerance = 1e-9 * max(1.0, float(np.abs(tri).max()), float(np.abs(origins).max()) if len(origins) else 1.0)
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d[None, :], e2)                      # (T,3)
    a = np.einsum("ij,ij->i", e1, h)                  # (T,)
    parallel = np.abs(a) < eps
    f = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, a))
    counts = np.zeros(len(origins), dtype=np.int64)
    for start, end in _chunks(len(origins), len(tri)):
        s = origins[start:end, None, :] - v0[None, :, :]          # (P,T,3)
        u = f[None, :] * np.einsum("ptj,tj->pt", s, h)
        q = np.cross(s, e1[None, :, :])                            # (P,T,3)
        v = f[None, :] * np.einsum("ptj,j->pt", q, d)
        t = f[None, :] * np.einsum("ptj,tj->pt", q, e2)
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > eps) & ~parallel[None, :]
        distances = np.where(hit, t, np.inf)
        distances.sort(axis=1)
        finite = np.isfinite(distances)
        with np.errstate(invalid="ignore"):   # 当たらない列は inf で、inf - inf の警告は無視してよい
            distinct = finite[:, 1:] & (np.diff(distances, axis=1) > tolerance)   # 辺・頂点を共有する三角形の重複を畳む
        counts[start:end] = finite[:, 0].astype(np.int64) + distinct.sum(axis=1)
    return counts


def _plane(d):
    """向き d に垂直な面の、直交する 2 本の向き（3, 2）。"""
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(d, helper)
    first /= np.linalg.norm(first)
    return np.stack([first, np.cross(d, first)], axis=1)


def _pair_chunks(counts, budget):
    """点の並びを、（点, 候補の三角形）の組の数が budget ほどの区切りに分ける（点 1 つの候補が多ければ、その点だけで 1 区切り）。"""
    begin, total = 0, 0
    for index, count in enumerate(counts.tolist()):
        if total and total + count > budget:
            yield begin, index
            begin, total = index, 0
        total += count
    yield begin, len(counts)


def _build_ray_grid(direction, tri, eps=1e-12):
    d = np.asarray(direction, dtype=np.float64)
    tri_abs_max = float(np.abs(tri).max())
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    parallel = np.abs(a) < eps
    f = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, a))
    plane = _plane(d)
    projected = tri @ plane                                       # (T, 3, 2)
    margin = 1e-7 * max(1.0, float(np.abs(projected).max()))      # 写した範囲を少し広げる（丸めで候補から漏らさない）
    low, high = projected.min(axis=1) - margin, projected.max(axis=1) + margin
    area_low, area_high = low.min(axis=0), high.max(axis=0)
    cells = int(max(1, min(GRID_CELLS, len(tri))) ** 0.5)
    size = np.maximum((area_high - area_low) / cells, 1e-300)
    first = np.clip(np.floor((low - area_low) / size).astype(np.int64), 0, cells - 1)
    last = np.clip(np.floor((high - area_low) / size).astype(np.int64), 0, cells - 1)
    width = last[:, 0] - first[:, 0] + 1
    spans = width * (last[:, 1] - first[:, 1] + 1)
    owner = np.repeat(np.arange(len(tri)), spans)                 # 三角形ごとに、掛かる目の数だけ並べる
    local = np.arange(len(owner)) - np.repeat(np.cumsum(spans) - spans, spans)
    cell = (first[owner, 1] + local // width[owner]) * cells + first[owner, 0] + local % width[owner]
    members = owner[np.argsort(cell, kind="stable")]              # 目の順に並べた三角形
    per_cell = np.bincount(cell, minlength=cells * cells)
    starts = np.cumsum(per_cell) - per_cell
    return (d, tri_abs_max, v0, e1, e2, h, parallel, f, plane, area_low, area_high, cells, size, members, per_cell, starts, eps)


def _ray_hits_with_grid(origins, grid):
    d, tri_abs_max, v0, e1, e2, h, parallel, f, plane, area_low, area_high, cells, size, members, per_cell, starts, eps = grid
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    counts = np.zeros(len(origins), dtype=np.int64)
    if not len(origins):
        return counts
    tolerance = 1e-9 * max(1.0, tri_abs_max, float(np.abs(origins).max()))
    flat = origins @ plane
    within = np.all((flat >= area_low) & (flat <= area_high), axis=1)
    at = np.clip(np.floor((flat - area_low) / size).astype(np.int64), 0, cells - 1)
    point_cell = at[:, 1] * cells + at[:, 0]
    candidates = np.where(within, per_cell[point_cell], 0)
    for begin, end in _pair_chunks(candidates, GRID_PAIRS):
        chunk = np.arange(begin, end)
        n = candidates[chunk]
        if not n.sum():
            continue
        pair_point = np.repeat(chunk, n)
        offset = np.arange(len(pair_point)) - np.repeat(np.cumsum(n) - n, n)
        pair_tri = members[np.repeat(starts[point_cell[chunk]], n) + offset]
        s = origins[pair_point] - v0[pair_tri]                    # 交わりの式は ray_hits と同じ（Möller–Trumbore）
        u = f[pair_tri] * np.einsum("kj,kj->k", s, h[pair_tri])
        keep = ~parallel[pair_tri] & (u >= 0.0) & (u <= 1.0)
        if not keep.any():
            continue
        kp, kt, ks, ku = pair_point[keep], pair_tri[keep], s[keep], u[keep]
        fk = f[kt]
        q = np.cross(ks, e1[kt])
        v = fk * np.einsum("kj,j->k", q, d)
        hit_uv = (v >= 0.0) & (ku + v <= 1.0)
        if not hit_uv.any():
            continue
        kp, kt, qk, fk = kp[hit_uv], kt[hit_uv], q[hit_uv], fk[hit_uv]
        t = fk * np.einsum("kj,kj->k", qk, e2[kt])
        hit_t_mask = t > eps
        if not hit_t_mask.any():
            continue
        hit_point, hit_t = kp[hit_t_mask], t[hit_t_mask]
        order = np.lexsort((hit_t, hit_point))                    # 点ごとに、近い順
        hit_point, hit_t = hit_point[order], hit_t[order]
        first_of_point = np.r_[True, hit_point[1:] != hit_point[:-1]]
        distinct = first_of_point | np.r_[False, np.diff(hit_t) > tolerance]   # 辺・頂点を共有する三角形の重複を畳む
        counts += np.bincount(hit_point[distinct], minlength=len(origins))
    return counts


def ray_hits_grid(origins, direction, tri, eps=1e-12):
    """ray_hits と同じ数（各点から direction へ飛ばした光線が三角形と交わる回数。同じ距離の交点は 1 回）を、光線の向きに垂直な面の
    格子で候補の三角形を絞って数える。"""
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    if not len(origins):
        return np.zeros(0, dtype=np.int64)
    return _ray_hits_with_grid(origins, _build_ray_grid(direction, tri, eps=eps))


def _inside_with_grids(points, lo, hi, grids):
    result = np.zeros(len(points), dtype=bool)
    if not len(points):
        return result
    candidate = np.all((points >= lo) & (points <= hi), axis=1)
    if not candidate.any():
        return result
    cand_pts = points[candidate]
    votes = np.zeros(len(cand_pts), dtype=np.int64)
    for grid in grids:
        votes += _ray_hits_with_grid(cand_pts, grid) % 2
    result[candidate] = votes * 2 > len(grids)
    return result


def inside(points, mesh, directions=None, search="grid"):
    """閉じたメッシュ mesh の中にある点の真偽 (P,)。bounding box の外は見ずに外とする。search は候補の三角形の探し方
    （grid: 光線の向きに垂直な面の格子で絞る。all: 総当たり）。どちらも同じ答え。"""
    if search not in SEARCHES:
        raise ToolError(f"search は {' か '.join(SEARCHES)} にしてください: {search!r}")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tri = _triangles(mesh)
    dirs = directions_of(directions)
    result = np.zeros(len(points), dtype=bool)
    if not len(points):
        return result
    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    if search == "grid":
        grids = [_build_ray_grid(d, tri) for d in dirs]
        return _inside_with_grids(points, lo, hi, grids)
    candidate = np.all((points >= lo) & (points <= hi), axis=1)
    if not candidate.any():
        return result
    votes = np.zeros(int(candidate.sum()), dtype=np.int64)
    for d in dirs:
        votes += ray_hits(points[candidate], d, tri) % 2
    result[candidate] = votes * 2 > len(dirs)
    return result


def _closest_on_triangles_pairs(p, a, b, c, ab, ac):
    """(K, 3) の組ごとに点 p に最も近い三角形 abc の上の点（Ericson 5.1.5、活性マスクのみ評価＋退化三角形保護）。"""
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    result = np.empty_like(p)
    done = np.zeros(len(p), dtype=bool)

    m = (d1 <= 0.0) & (d2 <= 0.0)
    if m.any():
        result[m] = a[m]; done[m] = True
    m = (~done) & (d3 >= 0.0) & (d4 <= d3)
    if m.any():
        result[m] = b[m]; done[m] = True
    m = (~done) & (d6 >= 0.0) & (d5 <= d6)
    if m.any():
        result[m] = c[m]; done[m] = True

    rem = ~done
    if rem.any():
        vc = d1[rem] * d4[rem] - d3[rem] * d2[rem]
        vb = d5[rem] * d2[rem] - d1[rem] * d6[rem]
        va = d3[rem] * d6[rem] - d5[rem] * d4[rem]
        rem_idx = np.flatnonzero(rem)
        with np.errstate(divide="ignore", invalid="ignore"):
            m_ab = (vc <= 0.0) & (d1[rem] >= 0.0) & (d3[rem] <= 0.0)
            if m_ab.any():
                ii = rem_idx[m_ab]
                denom = d1[ii] - d3[ii]
                v = np.where(denom != 0.0, d1[ii] / np.where(denom != 0.0, denom, 1.0), 0.0)
                result[ii] = a[ii] + v[:, None] * ab[ii]
                done[ii] = True
            m_ac = (~done[rem_idx]) & (vb <= 0.0) & (d2[rem] >= 0.0) & (d6[rem] <= 0.0)
            if m_ac.any():
                ii = rem_idx[m_ac]
                denom = d2[ii] - d6[ii]
                w = np.where(denom != 0.0, d2[ii] / np.where(denom != 0.0, denom, 1.0), 0.0)
                result[ii] = a[ii] + w[:, None] * ac[ii]
                done[ii] = True
            m_bc = (~done[rem_idx]) & (va <= 0.0) & ((d4[rem] - d3[rem]) >= 0.0) & ((d5[rem] - d6[rem]) >= 0.0)
            if m_bc.any():
                ii = rem_idx[m_bc]
                num = d4[ii] - d3[ii]
                denom = num + (d5[ii] - d6[ii])
                w2 = np.where(denom != 0.0, num / np.where(denom != 0.0, denom, 1.0), 0.0)
                result[ii] = b[ii] + w2[:, None] * (c[ii] - b[ii])
                done[ii] = True
            m_face = ~done[rem_idx]
            if m_face.any():
                ii = rem_idx[m_face]
                s_v = va[m_face] + vb[m_face] + vc[m_face]
                good = np.abs(s_v) > 1e-30
                denom = np.where(good, 1.0 / np.where(good, s_v, 1.0), 0.0)
                v3 = vb[m_face] * denom
                w3 = vc[m_face] * denom
                pt = a[ii] + ab[ii] * v3[:, None] + ac[ii] * w3[:, None]
                # Guard degenerate zero-area triangles with nearest corner vertex
                if not good.all():
                    bad = ~good
                    bi = ii[bad]
                    da = ((p[bi] - a[bi]) ** 2).sum(axis=1)
                    db = ((p[bi] - b[bi]) ** 2).sum(axis=1)
                    dc = ((p[bi] - c[bi]) ** 2).sum(axis=1)
                    pt_bad = np.where((da <= db)[:, None] & (da <= dc)[:, None], a[bi],
                                      np.where((db <= dc)[:, None], b[bi], c[bi]))
                    pt[bad] = pt_bad
                result[ii] = pt
    return result


def _reduce_closest_pairs(points, pair_p, pair_t, a, b, c, ab, ac, best_point, best_dist, best_index):
    """評価対象の (点, 三角形) 組を一括評価し、最小距離（同距離は三角形番号最小）で best_* を更新する。"""
    if not len(pair_p):
        return
    for start in range(0, len(pair_p), GRID_PAIRS):
        pp = pair_p[start:start + GRID_PAIRS]
        pt = pair_t[start:start + GRID_PAIRS]
        cand = _closest_on_triangles_pairs(points[pp], a[pt], b[pt], c[pt], ab[pt], ac[pt])
        dist = np.linalg.norm(cand - points[pp], axis=1)
        cur = best_dist[pp]
        better = (dist < cur) | ((dist == cur) & (pt < best_index[pp]))
        if not better.any():
            continue
        bp, bt, bd, bcand = pp[better], pt[better], dist[better], cand[better]
        if len(bp) > 1:
            perm = np.lexsort((bt, bd, bp))
            bp, bt, bd, bcand = bp[perm], bt[perm], bd[perm], bcand[perm]
            first = np.empty(len(bp), dtype=bool)
            first[0] = True
            first[1:] = bp[1:] != bp[:-1]
            bp, bt, bd, bcand = bp[first], bt[first], bd[first], bcand[first]
        best_point[bp] = bcand
        best_dist[bp] = bd
        best_index[bp] = bt


def _closest_points_tri(points, tri, verts=None):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n_pts = len(points)
    n_tri = len(tri)
    best_point = np.zeros_like(points)
    best_dist = np.full(n_pts, np.inf)
    best_index = np.full(n_pts, n_tri, dtype=np.int64)
    if not n_pts:
        return best_point, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a

    # Small mesh or tiny query batch: direct chunked vectorized pairs
    if n_tri <= 128 or n_pts * n_tri <= 60_000:
        for start, end in _chunks(n_pts, n_tri):
            m = end - start
            pp = np.repeat(np.arange(start, end, dtype=np.int64), n_tri)
            pt = np.tile(np.arange(n_tri, dtype=np.int64), m)
            _reduce_closest_pairs(points, pp, pt, a, b, c, ab, ac, best_point, best_dist, best_index)
        return best_point, best_dist, best_index

    # 1) Guaranteed tight upper bound: nearest vertex (unique vertices if provided, else tri[:, 0])
    #    Every vertex lies on the mesh, so distance to nearest vertex is an exact upper bound on closest triangle distance!
    if verts is not None and len(verts):
        _, v_dist, _ = spatial.nearest(verts, points)
        ub_d2 = v_dist * v_dist
    else:
        v_idx, v_dist, _ = spatial.nearest(a, points)
        _reduce_closest_pairs(points, np.arange(n_pts, dtype=np.int64), v_idx, a, b, c, ab, ac, best_point, best_dist, best_index)
        ub_d2 = best_dist * best_dist

    # 2) Build compact 2-level spatial index: partition triangles into non-empty 3D grid cells by centroid,
    #    then store each non-empty cell's exact tight triangle AABB [cell_lo, cell_hi] (every triangle belongs to EXACTLY 1 cell!).
    t_lo = tri.min(axis=1)
    t_hi = tri.max(axis=1)
    g_lo = t_lo.min(axis=0)
    g_hi = t_hi.max(axis=0)
    span = np.maximum(g_hi - g_lo, 1e-12)
    centroids = (a + b + c) * (1.0 / 3.0)
    # Target ~16 triangles per non-empty cell (~500 cells for an 8k-tri surface mesh)
    target_cells = max(16, min(4096, n_tri // 4))
    scale = (target_cells / float(np.prod(span))) ** (1.0 / 3.0)
    dims = np.maximum(1, np.minimum(24, np.round(span * scale).astype(np.int64)))
    cell_size = span / dims
    tc = np.clip(np.floor((centroids - g_lo) / cell_size).astype(np.int64), 0, dims - 1)
    flat_c = (tc[:, 0] * int(dims[1]) + tc[:, 1]) * int(dims[2]) + tc[:, 2]
    order = np.argsort(flat_c, kind="stable")
    sorted_c = flat_c[order]
    _, starts, counts = np.unique(sorted_c, return_index=True, return_counts=True)
    n_cells = len(starts)
    # Exact tight AABB of all triangles belonging to each non-empty cell (zero duplicates!)
    cell_lo = np.minimum.reduceat(t_lo[order], starts, axis=0)
    cell_hi = np.maximum.reduceat(t_hi[order], starts, axis=0)

    # 3) Unified 2-level prune for ALL queries (near and far):
    #    Level 1: compare query against ~n_cells non-empty cell AABBs -> typically 1-6 surviving cells per point!
    #    Level 2: expand surviving cells' triangles -> triangle AABB prune -> exact Voronoi!
    cell_chunk = max(1, 2_000_000 // max(n_cells, 1))
    for s0 in range(0, n_pts, cell_chunk):
        s1 = min(n_pts, s0 + cell_chunk)
        sub_p = np.arange(s0, s1, dtype=np.int64)
        pq = points[sub_p, None, :]                                           # (M, 1, 3)
        dx = np.maximum(0.0, np.maximum(cell_lo[None, :, 0] - pq[:, :, 0], pq[:, :, 0] - cell_hi[None, :, 0]))
        dy = np.maximum(0.0, np.maximum(cell_lo[None, :, 1] - pq[:, :, 1], pq[:, :, 1] - cell_hi[None, :, 1]))
        dz = np.maximum(0.0, np.maximum(cell_lo[None, :, 2] - pq[:, :, 2], pq[:, :, 2] - cell_hi[None, :, 2]))
        cell_d2 = dx * dx + dy * dy + dz * dz
        tol_ub = ub_d2[sub_p, None] * (1.0 + 1e-11) + 1e-24
        hit_local_p, hit_c = np.nonzero(cell_d2 <= tol_ub)
        if not len(hit_local_p):
            continue
        hit_p = sub_p[hit_local_p]
        hit_counts = counts[hit_c]
        for b0, b1 in _pair_chunks(hit_counts, GRID_PAIRS):
            bn = hit_counts[b0:b1]
            if not bn.sum():
                continue
            pair_p = np.repeat(hit_p[b0:b1], bn)
            off = np.arange(len(pair_p), dtype=np.int64) - np.repeat(np.cumsum(bn) - bn, bn)
            pair_t = order[np.repeat(starts[hit_c[b0:b1]], bn) + off]
            pq_pair = points[pair_p]
            tx = np.maximum(0.0, np.maximum(t_lo[pair_t, 0] - pq_pair[:, 0], pq_pair[:, 0] - t_hi[pair_t, 0]))
            ty = np.maximum(0.0, np.maximum(t_lo[pair_t, 1] - pq_pair[:, 1], pq_pair[:, 1] - t_hi[pair_t, 1]))
            tz = np.maximum(0.0, np.maximum(t_lo[pair_t, 2] - pq_pair[:, 2], pq_pair[:, 2] - t_hi[pair_t, 2]))
            t_box_d2 = tx * tx + ty * ty + tz * tz
            cur_lim = np.minimum(best_dist[pair_p] * best_dist[pair_p], ub_d2[pair_p]) * (1.0 + 1e-11) + 1e-24
            keep = t_box_d2 <= cur_lim
            if keep.any():
                _reduce_closest_pairs(points, pair_p[keep], pair_t[keep], a, b, c, ab, ac, best_point, best_dist, best_index)

    return best_point, best_dist, best_index


def closest_points(points, mesh):
    """各点に最も近い面の上の点 (P,3)、距離 (P,)、三角形の番号 (P,)。"""
    tri, used_verts = _triangles_and_verts(mesh)
    return _closest_points_tri(points, tri, verts=used_verts)


def _closest_on_triangles(p, a, b, c, ab, ac):
    """点 p に最も近い三角形 abc の上の点（後方互換ラッパー）。"""
    shape = np.broadcast(p, a).shape
    n = int(np.prod(shape[:-1]))
    p_b = np.broadcast_to(p, shape).reshape(n, 3)
    a_b = np.broadcast_to(a, shape).reshape(n, 3)
    b_b = np.broadcast_to(b, shape).reshape(n, 3)
    c_b = np.broadcast_to(c, shape).reshape(n, 3)
    ab_b = np.broadcast_to(ab, shape).reshape(n, 3)
    ac_b = np.broadcast_to(ac, shape).reshape(n, 3)
    return _closest_on_triangles_pairs(p_b, a_b, b_b, c_b, ab_b, ac_b).reshape(shape)


def push_out(points, mesh, clearance, directions=None, pad_outside=True):
    """中の点（と、余裕より近い外の点）を面から clearance だけ離した位置へ動かす。動かした後の点と報告を返す。"""
    if isinstance(clearance, bool) or not isinstance(clearance, (int, float)) or not np.isfinite(clearance) or clearance < 0:
        raise ToolError(f"clearance は 0 以上の有限の数にしてください: {clearance!r}")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    directions = directions_of(directions)
    tri, used_verts = _triangles_and_verts(mesh)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norms = np.linalg.norm(cross, axis=1)
    normals = np.where(norms[:, None] > 0.0, cross / np.where(norms[:, None] > 0.0, norms[:, None], 1.0), 0.0)
    signed_vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    if signed_vol < 0:   # 内向きに張られたメッシュでも外向きの法線を使う
        normals = -normals
    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    grids = [_build_ray_grid(d, tri) for d in directions]
    is_inside = _inside_with_grids(points, lo, hi, grids)

    moved = points.copy()
    padded = np.zeros(len(points), dtype=bool)
    depth = np.zeros(len(points), dtype=np.float64)
    if pad_outside and clearance > 0:
        need_cp = is_inside | np.all((points >= lo - clearance) & (points <= hi + clearance), axis=1)
    else:
        need_cp = is_inside
    if need_cp.any():
        need_idx = np.flatnonzero(need_cp)
        cp_sub, dist_sub, idx_sub = _closest_points_tri(points[need_idx], tri, verts=used_verts)
        sub_in = is_inside[need_idx]
        if sub_in.any():
            in_idx = need_idx[sub_in]
            moved[in_idx] = cp_sub[sub_in] + normals[idx_sub[sub_in]] * clearance
            depth[in_idx] = dist_sub[sub_in]
        if pad_outside and clearance > 0:
            sub_pad = (~sub_in) & (dist_sub < clearance)
            if sub_pad.any():
                pad_idx = need_idx[sub_pad]
                padded[pad_idx] = True
                direction = points[pad_idx] - cp_sub[sub_pad]
                length = np.linalg.norm(direction, axis=1)
                direction = np.where(length[:, None] > 0, direction / np.where(length[:, None] > 0, length[:, None], 1.0),
                                     normals[idx_sub[sub_pad]])
                moved[pad_idx] = cp_sub[sub_pad] + direction * clearance
    active = is_inside | padded
    residual = int(_inside_with_grids(moved[active], lo, hi, grids).sum()) if active.any() else 0
    report = {"points": int(len(points)), "inside": int(is_inside.sum()), "padded": int(padded.sum()),
              "moved": int(active.sum()), "max_depth": float(depth.max()) if len(points) else 0.0,
              "mean_depth": float(depth[is_inside].mean()) if is_inside.any() else 0.0, "clearance": float(clearance),
              "residual_inside": residual, "directions": directions.tolist()}
    return moved, report


SETTLE_ROUNDS = 40       # 角に挟まれた点を、面から順に離す回数の上限
EXIT_CANDIDATES = 48     # 出口の候補にする、近い順の面の数


def _crosses(p, ends, tri):
    """点 p から ends (K,3) への線分が、三角形のどれかを横切るか (K,)。"""
    a, e, f = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    s = p - a
    q = np.cross(s, e)
    out = np.zeros(len(ends), dtype=bool)
    for k, d in enumerate(np.asarray(ends) - p):
        h = np.cross(d, f)
        det = (e * h).sum(-1)
        ok = np.abs(det) > 1e-18
        den = np.where(ok, det, 1.0)
        u, v, t = (s * h).sum(-1) / den, (q @ d) / den, (f * q).sum(-1) / den
        out[k] = bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9) & (t < 1 - 1e-9)).any())
    return out


def push_out_concave(points, mesh, clearance, directions=None, pad_outside=True):
    """凹んだ相手にも使う push_out。1 回の補正の後、まだ中にある点と、余裕の足りない点だけを、出口を探して置き直す。

    出口の候補は、元の点から近い順の面の上の点（EXIT_CANDIDATES 個）を外へ余裕だけ離した位置。2 枚・3 枚の面の角に挟まれるので、
    候補ごとに、いちばん近い面から余裕まで離すことを繰り返して落ち着かせる。外に出て余裕を満たした候補のうち、元の点に近いものを
    選ぶ。どの候補も余裕を満たせない（すき間が余裕の 2 倍より狭い）ときは、外に出た中でいちばん面から遠いものにして tight に数える。
    もとから外にある点は、壁を越える候補を選ばない。凹みの無い相手では push_out と同じ答え。戻り: (動かした後の点, 報告)。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    moved, report = push_out(points, mesh, clearance, directions, pad_outside)
    dirs = directions_of(directions)
    tri, verts = _triangles_and_verts(mesh)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-300)[:, None]
    if float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) < 0:
        normals = -normals
    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    grids = [_build_ray_grid(d, tri) for d in dirs]
    slack = 1e-6 * max(clearance, float(np.max(hi - lo)) * 1e-6)

    def state(p):
        near, dist, index = _closest_points_tri(p, tri, verts=verts)
        return near, dist, index, _inside_with_grids(p, lo, hi, grids)

    active = np.flatnonzero(np.linalg.norm(moved - points, axis=1) > 0)
    _, dist, _, bad = state(moved[active])
    redo = active[bad | (dist < clearance - slack)]
    was_inside = _inside_with_grids(points, lo, hi, grids)
    tight = 0
    for n in redo.tolist():
        p = points[n]
        near = _closest_on_triangles_pairs(np.broadcast_to(p, tri[:, 0].shape), tri[:, 0], tri[:, 1], tri[:, 2],
                                           tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        pick = np.argsort(np.linalg.norm(near - p, axis=1), kind="stable")[:EXIT_CANDIDATES]
        q = near[pick] + normals[pick] * max(clearance, slack)
        q = np.concatenate((moved[n][None], q))
        for _ in range(SETTLE_ROUNDS):
            close, d, index, within = state(q)
            short = within | (d < clearance - slack)
            if not short.any():
                break
            away = np.where(within[:, None], close - q, q - close)
            length = np.linalg.norm(away, axis=1)
            unit = np.where(length[:, None] > slack * 1e-3, away / np.maximum(length, 1e-300)[:, None], normals[index])
            q = np.where(short[:, None], close + unit * clearance, q)
        close, d, index, within = state(q)
        good, free = ~within & (d >= clearance * (1 - 1e-3) - slack), ~within
        if not was_inside[n]:                            # もとから外の点は、壁の向こうへは移さない
            same_side = ~_crosses(p, q, tri)
            good, free = good & same_side, free & same_side
        if good.any():
            options = np.flatnonzero(good)
            moved[n] = q[options[np.argmin(np.linalg.norm(q[options] - p, axis=1))]]
        elif free.any():
            options = np.flatnonzero(free)
            moved[n], tight = q[options[np.argmax(d[options])]], tight + 1
    left = int(_inside_with_grids(moved[active], lo, hi, grids).sum()) if len(active) else 0
    return moved, {**report, "residual_inside": left, "concave": {"retried": int(len(redo)), "tight": tight}}
