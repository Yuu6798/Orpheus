"""点の最近傍を numpy だけで探す（model3d は scipy に頼らない）。

格子に点を分け、問いの点の升目とその周りの升目だけを比べる。見つけた点より近い点が、探した升目の外にあり得る問いは、升目を
1 周ずつ広げて探し直し、それでも残れば全部の点と比べる。距離は float64 で測り、同じ距離なら番号の小さい点を選ぶ。"""
from functools import lru_cache
import itertools

import numpy as np

from .io import ToolError

_CELL_DTYPE = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
_MAX_FLAT_KEYS = 1 << 62


@lru_cache(maxsize=16)
def _shell(radius):
    """チェビシェフ距離がちょうど radius の升目のずれ（radius 0 は中心だけ）。"""
    span = range(-radius, radius + 1)
    return np.array([d for d in itertools.product(span, span, span) if max(abs(v) for v in d) == radius], dtype=np.int64)


def _use_flat_keys(dims):
    return int(dims[0]) * int(dims[1]) * int(dims[2]) < _MAX_FLAT_KEYS


def _pack_keys(cells, dims, flat):
    if flat:
        return (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    return np.ascontiguousarray(cells, dtype=np.int64).view(_CELL_DTYPE).ravel()


def default_cell(points, occupancy=3.0, rounds=4):
    """升目の大きさの既定: 点の入った升目に、平均で occupancy 個ほど入る大きさ。広がりの体積からの見積もりから始め、
    点の入った升目の平均の数を数えて縮める（面の上の点は、1 升目の数が升目の大きさの 2 乗に比例するとして直す）。
    見積もりには、升目より厚い軸だけを使う（平らな面は面積、線は長さから。厚み 0 の軸まで体積に入れると、升目が点の間隔より
    ずっと小さくなり、ほとんどの問いが全部の点と比べることになる）。3 軸とも升目より厚い点は、体積からの見積もりのまま。"""
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    lo = points.min(axis=0)
    extent = points.max(axis=0) - lo
    keep = extent > 0
    while keep.any():
        cell = float(2.0 * (np.prod(extent[keep]) / max(n, 1)) ** (1 / int(keep.sum()))) or 1.0
        thin = keep & (extent < cell)
        if not thin.any():
            break
        keep &= ~thin                                      # 升目より薄い軸を外して、残りの軸で見積もり直す
    else:
        cell = 1.0                                         # 全部の点が同じ位置（どの大きさでも同じ）
    for _ in range(rounds):
        cells = np.floor((points - lo) / cell).astype(np.int64)
        dims = cells.max(axis=0) + 1
        filled = len(np.unique(_pack_keys(cells, dims, _use_flat_keys(dims))))
        mean = n / max(filled, 1)
        if mean <= occupancy * 1.5:
            break
        cell *= (occupancy / mean) ** 0.5
    return cell


def _apply_pairs(Q, P, best, index, q_ids, first, many, order, pair_budget):
    """展開した (問い, 候補点) の組を chunk 単位で一括距離計算し、同距離は番号最小で更新する。"""
    if not len(q_ids):
        return
    # Split q_ids so total expanded pairs per batch stays within pair_budget
    cum = np.cumsum(many, dtype=np.int64)
    total = int(cum[-1])
    if total <= pair_budget:
        slices = [(0, len(q_ids))]
    else:
        slices = []
        start_i = 0
        base = 0
        while start_i < len(q_ids):
            end_i = int(np.searchsorted(cum, base + pair_budget, side="right"))
            if end_i <= start_i:
                end_i = start_i + 1
            slices.append((start_i, end_i))
            base = int(cum[end_i - 1])
            start_i = end_i
    for s0, s1 in slices:
        qs = q_ids[s0:s1]
        fs = first[s0:s1]
        ms = many[s0:s1]
        starts = np.cumsum(ms, dtype=np.int64) - ms
        pair_q = np.repeat(qs, ms)
        offset = np.arange(len(pair_q), dtype=np.int64) - np.repeat(starts, ms)
        cand = order[np.repeat(fs, ms) + offset]
        d2 = ((Q[pair_q] - P[cand]) ** 2).sum(axis=1)
        # Keep only pairs that can improve current best (strictly smaller d2, or equal d2 with smaller index)
        cur_best = best[pair_q]
        better = (d2 < cur_best) | ((d2 == cur_best) & (cand < index[pair_q]))
        if not better.any():
            continue
        bq, bd2, bcand = pair_q[better], d2[better], cand[better]
        if len(bq) > 1:
            # Lexsort by (bq, bd2, bcand) so first occurrence of each bq is exact minimum (d2, cand)
            perm = np.lexsort((bcand, bd2, bq))
            bq, bd2, bcand = bq[perm], bd2[perm], bcand[perm]
            first_mask = np.empty(len(bq), dtype=bool)
            first_mask[0] = True
            first_mask[1:] = bq[1:] != bq[:-1]
            bq, bd2, bcand = bq[first_mask], bd2[first_mask], bcand[first_mask]
        best[bq] = bd2
        index[bq] = bcand


def nearest(points, queries, cell=None, max_radius=4, chunk=200_000):
    """queries の点ごとに、points の中でいちばん近い点の番号と距離（float64）。戻り: (番号 (Q,), 距離 (Q,), 報告)。"""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    Q = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
    if not len(P):
        raise ToolError("最近傍を探す点がありません")
    if not np.isfinite(P).all() or not np.isfinite(Q).all():
        raise ToolError("最近傍を探す点に非有限の値があります")
    cell = float(cell) if cell else default_cell(P)
    if not cell > 0:
        raise ToolError(f"升目の大きさは正の数にしてください: {cell!r}")
    origin = P.min(axis=0)
    p_cells = np.floor((P - origin) / cell).astype(np.int64)
    dims = p_cells.max(axis=0) + 1
    flat = _use_flat_keys(dims)
    key = _pack_keys(p_cells, dims, flat)
    order = np.argsort(key, kind="stable")
    keys, start, count = np.unique(key[order], return_index=True, return_counts=True)
    q_scaled = (Q - origin) / cell
    q_cells = np.floor(q_scaled).astype(np.int64)
    # Distance from each query to the nearest face of its own cell (exact lower bound to any point in neighboring cells)
    q_frac = q_scaled - q_cells
    q_wall = np.maximum(0.0, np.minimum(q_frac, 1.0 - q_frac).min(axis=1)) * cell
    best = np.full(len(Q), np.inf)
    index = np.full(len(Q), -1, dtype=np.int64)
    pending = np.arange(len(Q), dtype=np.int64)
    passes, brute = 0, 0
    pair_budget = max(chunk * 4, 800_000)
    for radius in range(0, max_radius + 1):
        if not len(pending):
            break
        passes += 1
        for offset in _shell(radius):
            for lo in range(0, len(pending), chunk):
                q = pending[lo:lo + chunk]
                c = q_cells[q] + offset
                inside = ((c >= 0) & (c < dims)).all(axis=1)
                if not inside.any():
                    continue
                q, c = q[inside], c[inside]
                k = _pack_keys(c, dims, flat)
                pos = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
                found = keys[pos] == k
                if not found.any():
                    continue
                _apply_pairs(Q, P, best, index, q[found], start[pos[found]], count[pos[found]], order, pair_budget)
        # Any point outside Chebyshev radius is at least (radius * cell + q_wall) away; shrink slightly for exact tie safety
        safe_reach = (radius * cell + q_wall[pending]) * (1.0 - 1e-12)
        pending = pending[~(best[pending] < safe_reach * safe_reach)]
    if len(pending):                                       # 升目を広げても決まらない点（離れた点）は、全部の点と比べる
        brute = len(pending)
        rows = max(1, 16_000_000 // len(P))               # 一度に作る距離の表を 1600 万要素までにする
        for lo in range(0, len(pending), rows):
            q = pending[lo:lo + rows]
            d2 = ((Q[q, None, :] - P[None, :, :]) ** 2).sum(axis=2)
            pick = d2.argmin(axis=1)                       # 同じ距離なら番号の小さい点（argmin は最初の最小）
            chosen = d2[np.arange(len(q)), pick]
            better = (chosen < best[q]) | ((chosen == best[q]) & (pick < index[q]))
            best[q[better]], index[q[better]] = chosen[better], pick[better]
    return index, np.sqrt(best), {"cell": cell, "passes": passes, "brute_force": int(brute)}


def _corridor_metrics(points, camera_pos, target_pos, xy_only=False):
    """点群から「カメラ→注視点」線分への軸方向射影と直交距離を計算する（numpy のみ）。"""
    pts = np.asarray(points, dtype=np.float64)
    cam = np.asarray(camera_pos, dtype=np.float64).reshape(-1)
    tgt = np.asarray(target_pos, dtype=np.float64).reshape(-1)
    if xy_only:
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ToolError(f"points の形は (N, 2) または (N, 3) にしてください: {pts.shape}")
        if len(cam) not in (2, 3) or len(tgt) not in (2, 3):
            raise ToolError("camera_pos と target_pos は 2 要素または 3 要素にしてください")
        pts = pts[:, :2]
        cam = cam[:2]
        tgt = tgt[:2]
    else:
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ToolError(f"points の形は (N, 3) にしてください: {pts.shape}")
        if len(cam) != 3 or len(tgt) != 3:
            raise ToolError("camera_pos と target_pos は 3 要素にしてください")
    if not (np.isfinite(pts).all() and np.isfinite(cam).all() and np.isfinite(tgt).all()):
        raise ToolError("視線コリドーの入力に非有限の値があります")
    axis = cam - tgt
    seg_len = float(np.linalg.norm(axis))
    if seg_len <= 1e-9:
        raise ToolError("camera_pos と target_pos が同じ位置のため視線コリドーを定義できません")
    direction = axis / seg_len
    rel = pts - tgt[None, :]
    proj = rel @ direction
    perp_vec = rel - proj[:, None] * direction[None, :]
    perp = np.linalg.norm(perp_vec, axis=1)
    return proj, perp, seg_len


def camera_corridor_mask(points, camera_pos, target_pos, radius, pad_camera=0.0, pad_target=0.0, xy_only=False):
    """注視点〜カメラを結ぶ円柱コリドー内に侵入している点の真偽マスク `(N,)` を返す。

    浮遊タイルや破片オブジェクトがカメラと主役の視線を遮る事故を防ぐための判定部品。
    軸方向は `[pad_target, dist + pad_camera]` の範囲をコリドーとみなす（既定は注視点からカメラまで）。
    """
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0.0:
        raise ToolError(f"radius は 0 以上の有限値にしてください: {radius!r}")
    if not (np.isfinite(pad_camera) and np.isfinite(pad_target)):
        raise ToolError("pad_camera / pad_target は有限値にしてください")
    proj, perp, seg_len = _corridor_metrics(points, camera_pos, target_pos, xy_only=xy_only)
    in_axial = (proj >= float(pad_target)) & (proj <= seg_len + float(pad_camera))
    return in_axial & (perp <= radius)


def camera_corridor_attenuation(
    points,
    camera_pos,
    target_pos,
    inner_radius,
    outer_radius,
    pad_camera=0.0,
    pad_target=0.0,
    xy_only=False,
):
    """視線コリドー内の演出強度（浮遊量など）を滑らかに 0→1 へ減衰させる係数 `(N,)` を返す。

    - コリドー内かつ直交距離 <= `inner_radius`: `0.0`（完全に回避）
    - コリドー内かつ `inner_radius` < 直交距離 < `outer_radius`: smoothstep で `0.0..1.0`
    - それ以外: `1.0`（元の演出量を維持）
    """
    inner = float(inner_radius)
    outer = float(outer_radius)
    if not (np.isfinite(inner) and np.isfinite(outer)) or inner < 0.0 or outer < inner:
        raise ToolError(f"0 <= inner_radius <= outer_radius にしてください: {inner!r}, {outer!r}")
    if not (np.isfinite(pad_camera) and np.isfinite(pad_target)):
        raise ToolError("pad_camera / pad_target は有限値にしてください")
    proj, perp, seg_len = _corridor_metrics(points, camera_pos, target_pos, xy_only=xy_only)
    in_axial = (proj >= float(pad_target)) & (proj <= seg_len + float(pad_camera))
    att = np.ones(len(proj), dtype=np.float64)
    if not in_axial.any():
        return att
    if outer == inner:
        att[in_axial & (perp <= inner)] = 0.0
        return att
    t = np.clip((perp[in_axial] - inner) / (outer - inner), 0.0, 1.0)
    att[in_axial] = t * t * (3.0 - 2.0 * t)
    return att
