"""設定画との頭身と輪郭の比べ（任意の検査 extras: ["reference_shape"]）。配色だけでは分からない体の比率を数で並べる。

- 頭身: 切り抜きの幅が頭の下でくびれる所（首）までの高さを、全身の高さで割る。長い髪・襟・帽子で首が見えなければ「測れない」にする。
- 輪郭: 囲みにそろえた輪郭の重なり（IoU。左右を反転した方も比べる）。姿勢が違えば小さくなるので、いちばん似たコマの値も出す。

姿勢・向き・髪の揺れでも変わる値なので、出来事にも合否にもしない。設定画と見比べるときの材料として報告に書くだけ。
"""
import math

import cv2
import numpy as np

SHAPE = 32
NECK = (0.08, 0.40)        # 首を探す高さの範囲（全身の割合）
NARROW = 0.80              # 首の幅は、その上のいちばん広い所のこの割合以下


def _trim(mask):
    rows, cols = np.nonzero(mask)
    return mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1] if len(rows) else None


def outline(mask):
    """囲みにそろえた (SHAPE, SHAPE) の輪郭と、横 / 縦 の比。人物が無ければ (None, nan)。"""
    crop = _trim(mask)
    if crop is None:
        return None, math.nan
    return cv2.resize(crop.astype(np.uint8) * 255, (SHAPE, SHAPE), interpolation=cv2.INTER_AREA) > 127, crop.shape[1] / crop.shape[0]


def head_share(mask):
    """頭（囲みの上から首のくびれまで）の高さ / 全身の高さ。くびれが無ければ nan。"""
    crop = _trim(mask)
    if crop is None or crop.shape[0] < 24:
        return math.nan
    height = crop.shape[0]
    width = np.zeros(height)
    for y, row in enumerate(crop):                 # その行でいちばん長いひと続きの幅（広げた手を数えない）
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        width[y] = max((edges[1::2] - edges[::2]).tolist(), default=0)
    smooth = np.convolve(np.pad(width, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    low, high = int(NECK[0] * height), int(NECK[1] * height)
    best = None
    for y in range(max(2, low), high):
        above, below = smooth[:y].max(), smooth[y + 1:min(height, y + max(3, int(0.2 * height)))].max(initial=0)
        if smooth[y] <= NARROW * above and smooth[y] <= NARROW * below and (best is None or smooth[y] < smooth[best]):
            best = y
    return math.nan if best is None else best / height


def compare(features, palettes):
    """→ {"references": [{"label", "head_share", "aspect"}], "frames", "head_share", "similarity"}。"""
    sheets = []
    for palette in palettes:
        shape, aspect = outline(palette["mask"])
        share = head_share(palette["mask"])
        sheets.append({"label": palette["label"], "shape": shape, "aspect": aspect, "head_share": share})
    shares, similar = [], []
    for i in np.flatnonzero(features.present):
        share = head_share(features.masks[i])
        if math.isfinite(share):
            shares.append(share)
        frame = features.shape[i]
        for number, sheet in enumerate(sheets):
            if sheet["shape"] is None:
                continue
            value = max(float(np.logical_and(frame, s).sum() / max(1, np.logical_or(frame, s).sum())) for s in (sheet["shape"], sheet["shape"][:, ::-1]))
            similar.append((value, features.frame(i), number))
    present = int(features.present.sum())
    out = {"frames": present, "note": "姿勢・向き・髪でも変わる値で、違いの判定ではない",
           "references": [{"label": s["label"], "head_share": None if math.isnan(s["head_share"]) else round(s["head_share"], 3), "aspect": round(s["aspect"], 3)}
                          for s in sheets]}
    out["head_share"] = ({"median": round(float(np.median(shares)), 3), "p10": round(float(np.percentile(shares, 10)), 3),
                          "p90": round(float(np.percentile(shares, 90)), 3), "frames": len(shares)}
                         if len(shares) >= max(3, 0.2 * present) else {"median": None, "frames": len(shares), "reason": "首のくびれが見えるコマが足りません"})
    if similar:
        best = max(similar)
        by_frame = {}
        for value, frame, _ in similar:
            by_frame[frame] = max(value, by_frame.get(frame, 0.0))
        out["outline_iou"] = {"best": round(best[0], 3), "best_frame": best[1], "best_reference": sheets[best[2]]["label"],
                              "median": round(float(np.median(list(by_frame.values()))), 3)}
    return out


def text(record):
    """報告に書く行。"""
    head = record["head_share"]
    sheet = "・".join(f"{r['label']} {r['head_share']:.0%}" if r["head_share"] else f"{r['label']} 測れない" for r in record["references"])
    seen = f"{head['median']:.0%}（{head['p10']:.0%}〜{head['p90']:.0%}、{head['frames']} コマ）" if head.get("median") else f"測れない（{head['reason']}）"
    iou = record.get("outline_iou")
    return (f"頭の高さ / 全身: 設定画 {sheet}、動画の中央値 {seen}。"
            + (f"輪郭の重なり: 中央値 {iou['median']:.2f}、いちばん似たコマ {iou['best_frame']}（{iou['best_reference']}）で {iou['best']:.2f}。" if iou else "")
            + record["note"])
