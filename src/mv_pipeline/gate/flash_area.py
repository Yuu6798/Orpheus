"""画面の一部だけの明滅・赤の明滅・暗い側の明るさの条件（`mv gate flashes --area`。実験的）。

全画面の平均では、画面の一部だけの光は薄まって見えない。ここでは、コマを細かいます目（最大 CELLS × CELLS）に分けてます目ごとに変化を取り、
画面の 1/3 × 1/3 の枠を 1 ますずつ動かして、枠の中で同じ向きの変化が同時に起きた面積が 25% を超えたときだけ 1 つの変化と数える。

数値は W3C の WCAG 2.2 の「general flash and red flash thresholds」の定義から取った（2026-12-22 に公式の文書で確認）:
- 明るさの明滅: 相対輝度の 0.10 以上の、向きが逆の変化の組で、暗い側が 0.80 より低いもの。
- 赤の明滅: どちらかの状態が R/(R+G+B) ≥ 0.8 で、2 つの状態の u'v'（CIE 1976）の差が 0.2 を超える、向きが逆の変化の組。
- 面積: 視野 10 度の 25%（0.006 ステラジアン）。1024 × 768 の画面の 341 × 256 画素を視野 10 度の目安とする → 縦横とも画面の 1/3。
- 1 秒に 3 回まで。

**定義の数値を使った簡略な測定で、WCAG への適合の判定でも、見る人への安全の保証でもない。** 画面の大きさ・見る距離・明るさは分からないので
「枠は画面の 1/3」と置く。ます目の平均で見るので、ます目より細かい模様の点滅は薄まる。動く明るい物も、面積と回数が足りれば明滅に数える。

ここで決めた約束（定義には無い）:
- 同時 = CONCURRENT_S 秒の間に起きた同じ向きの変化。枠の変化を 1 つ数えたら、それまでのますの変化は使い終わったものとし、続く同じ向きの変化は
  その続きとみなす（1 コマだけの点滅の上がりと下がりを、高い fps で何度も数えない）。
- ます目の変化は、直前の極値から数えるしきい値つきのジグザグ（flashes.find_changes と同じ考え方）。
- R・G・B は線形に戻した値。R+G+B が NEUTRAL_SUM より小さい、ほとんど黒のますは、色を持たない（赤ではない・白と同じ色度）とみなす。
"""
import numpy as np

CELLS = 36                       # 3 の倍数。1 辺の 1/3 の枠が 12 ますになる
FIELD_PARTS = 3                  # 枠は画面の縦横の 1/3
AREA_SHARE = 0.25                # 枠の中で同時に変化した面積がこれを超えたら 1 つの変化
CONCURRENT_S = 1 / 15
RED_SHARE, RED_DISTANCE = 0.8, 0.2
NEUTRAL_SUM = 0.01
TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
LUMA = np.array([0.2126, 0.7152, 0.0722])
WHITE_UV = (0.19783, 0.46833)    # D65
EPS = 1e-6
NOTE = ("WCAG 2.2 の定義の数値を使った簡略な測定です。適合の判定でも、見る人への安全の保証でもありません"
        "（視野は画面の 1/3 と仮定し、ます目の平均で見ています）。")


def _divisions(length):
    count = max(FIELD_PARTS, min(CELLS, length - length % FIELD_PARTS))
    return np.unique(np.linspace(0, length, count + 1).astype(int)[:-1]), count


class Cells:
    """線形のコマ (h, w, 3) を受け取り、ます目の平均をためる。"""

    def __init__(self):
        self.rows, self.edges = [], None

    def add(self, linear):
        if self.edges is None:
            height, width = linear.shape[:2]
            (ys, ny), (xs, nx) = _divisions(height), _divisions(width)
            areas = np.diff(np.append(ys, height))[:, None] * np.diff(np.append(xs, width))[None, :]
            self.edges = ys, xs, areas[..., None].astype(np.float32)
            if len(ys) != ny or len(xs) != nx:       # 3 画素より小さい画面
                raise ValueError("画面が小さすぎます")
        ys, xs, areas = self.edges
        self.rows.append(np.add.reduceat(np.add.reduceat(linear, ys, axis=0), xs, axis=1) / areas)


def brightness_steps(values, delta, dark):
    """ます目ごとの明るさの変化 (T, 高さ, 幅) の 上がり・下がり。暗い側が dark 以上の変化は数えない。"""
    direction = np.zeros(values.shape[1:], np.int8)
    low, high = values[0].copy(), values[0].copy()          # 追っている谷と山（向きが決まるまでは両方）
    up, down = np.zeros(values.shape, bool), np.zeros(values.shape, bool)
    for t in range(1, len(values)):
        v = values[t]
        low, high = np.minimum(low, v), np.maximum(high, v)
        rise = (direction <= 0) & (v - low >= delta - EPS) & (low < dark)
        fall = (direction >= 0) & ~rise & (high - v >= delta - EPS) & (v < dark)
        up[t], down[t] = rise, fall
        turned = rise | fall
        direction = np.where(rise, 1, np.where(fall, -1, direction)).astype(np.int8)
        low, high = np.where(turned, v, low), np.where(turned, v, high)
    return up, down


def chromaticity(cells):
    """線形 RGB (…, 3) → (赤の割合, u', v')。ほとんど黒は、赤ではない・白と同じ色度。"""
    total = cells.sum(axis=-1)
    lit = total >= NEUTRAL_SUM
    share = np.where(lit, cells[..., 0] / np.maximum(total, NEUTRAL_SUM), 0.0)
    xyz = cells @ TO_XYZ.T
    weight = np.maximum(xyz[..., 0] + 15 * xyz[..., 1] + 3 * xyz[..., 2], 1e-9)
    return share, np.where(lit, 4 * xyz[..., 0] / weight, WHITE_UV[0]), np.where(lit, 9 * xyz[..., 1] / weight, WHITE_UV[1])


def red_steps(cells):
    """ます目ごとの、飽和した赤への変化と、赤からの変化 (T, 高さ, 幅)。"""
    share, u, v = chromaticity(cells)
    red = share[0] >= RED_SHARE
    ref = share[0].copy(), u[0].copy(), v[0].copy()         # 赤でない間はいちばん赤くない状態、赤の間はいちばん赤い状態
    into, out = np.zeros(share.shape, bool), np.zeros(share.shape, bool)
    for t in range(1, len(share)):
        far = np.hypot(u[t] - ref[1], v[t] - ref[2]) > RED_DISTANCE
        into[t] = ~red & far & (share[t] >= RED_SHARE)
        out[t] = red & far
        turned = into[t] | out[t]
        better = np.where(red, share[t] > ref[0], share[t] < ref[0]) | turned
        red = np.where(into[t], True, np.where(out[t], False, red))
        ref = tuple(np.where(better, new[t], old) for new, old in zip((share, u, v), ref))
    return into, out


def _field_share(mask, size):
    """枠の位置ごとの、変化したますの割合 (T, 位置, 位置)。"""
    total = np.zeros((mask.shape[0], mask.shape[1] + 1, mask.shape[2] + 1), np.int32)
    total[:, 1:, 1:] = mask.cumsum(axis=1, dtype=np.int32).cumsum(axis=2)
    h, w = size
    return (total[:, h:, w:] - total[:, :-h, w:] - total[:, h:, :-w] + total[:, :-h, :-w]) / (h * w)


def _recent(mask, frames):
    """直前の frames コマの間に変化したます。"""
    out = mask.copy()
    for shift in range(1, frames):
        out[shift:] |= mask[:-shift]
    return out


def count(first, second, fps, limit):
    """2 つの向きの変化から、枠ごとに交互の変化を組にして、どの 1 秒でも最大何回か。"""
    ny, nx = first.shape[1:]
    size = ny // FIELD_PARTS, nx // FIELD_PARTS
    concurrent = max(1, int(round(fps * CONCURRENT_S)))
    # hits[向き][n - 1]: 直前の n コマに変化したますの面積が足りるか。前に数えた変化より後のコマだけを見るために、n ごとに作る
    hits, peak = ([], []), 0.0
    for kept, mask in zip(hits, (first, second), strict=True):
        for frames in range(1, concurrent + 1):
            share = _field_share(_recent(mask, frames), size)
            kept.append(share > AREA_SHARE)
        peak = max(peak, float(share.max()))
    span = fps                                               # 1 秒のコマ数
    best = {"flashes": 0, "start_frame": None, "box": None, "pairs": []}
    over = 0
    for y, x in zip(*np.nonzero(hits[0][-1].any(axis=0) & hits[1][-1].any(axis=0)), strict=True):
        events, last = [], None
        for t in np.nonzero(hits[0][-1][:, y, x] | hits[1][-1][:, y, x])[0]:
            back = min(concurrent, t - events[-1]) if events else concurrent
            kind = next((k for k in (1, 2) if k != last and hits[k - 1][back - 1][t, y, x]), None)
            if kind is not None:
                events.append(int(t))
                last = kind
        top, at, stop = 0, 0, 0
        for start in range(len(events)):
            stop = max(stop, start)
            while stop < len(events) and events[stop] - events[start] < span - EPS:
                stop += 1
            if (stop - start) // 2 > top:
                top, at = (stop - start) // 2, start
        over += top > limit
        if top > best["flashes"]:
            frames = events[at:at + 2 * top]
            best = {"flashes": top, "start_frame": frames[0],
                    "box": [round(x / nx, 4), round(y / ny, 4), round((x + size[1]) / nx, 4), round((y + size[0]) / ny, 4)],
                    "pairs": [[frames[i], frames[i + 1]] for i in range(0, len(frames), 2)]}
    if best["start_frame"] is not None:
        best["start_t"] = round(best["start_frame"] / fps, 4)
    return {"max_per_window": best["flashes"], "busiest": best if best["flashes"] else None, "fields_over_limit": int(over),
            "largest_share": round(peak, 4), "status": "fail" if best["flashes"] > limit else "pass"}


def measure(cells, fps, delta, dark, limit):
    """ためたます目から、報告の `area` の欄を作る。"""
    values = np.stack(cells.rows).astype(np.float64)
    general = count(*brightness_steps(values @ LUMA, delta, dark), fps, limit)
    red = count(*red_steps(values), fps, limit)
    return {"status": "fail" if "fail" in (general["status"], red["status"]) else "pass", "brightness": general, "red": red,
            "method": {"cells": [values.shape[2], values.shape[1]], "field": "1/3 x 1/3 of the picture (assumed)", "area_share": AREA_SHARE,
                       "concurrent_s": round(CONCURRENT_S, 4), "dark_below": dark, "red_share": RED_SHARE, "red_distance_uv": RED_DISTANCE,
                       "definition": "WCAG 2.2 general flash and red flash thresholds (values only)"},
            "note": NOTE}
