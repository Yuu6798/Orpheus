"""前後の文脈から切り替わりの候補を出す（`mv inspect cuts --method context`。cv2 は使わない）。

隣のコマとの差だけを固定の値と比べる方式（difference）は、色の近い切り替えと重なりのある切り替えを落とし、感度を上げると
画面の移動や光で余計な候補が出る。ここでは縮めた画（幅 THUMB）で次の 3 つを見る。

- cut: 構造の差が前後のコマの差よりずっと大きく、直後に元の画へ戻らない所。明るさだけの変化は構造の差に入らない。
  すぐ戻るもの（1〜FLASH_FRAMES コマの別の画、少しずつ戻る光）は候補にしない。
- crossfade: 区間の途中のコマが、両端のコマの線形の混合で説明でき、混ぜる割合が端から端へ進む所。位置は割合が半分を超えたコマ。
- fade: 平らな画（黒や白）をはさんで別の画に替わる所。位置は平らな区間の中央。

どの値も合成の正解付き素材（cut_demo）で決めた仮の値。候補は編集の意図を示すものではなく、目で確かめて使う。
"""
import numpy as np
from PIL import Image

THUMB = 48
CUT_MIN = 0.22          # cut: 構造の差の下限
CUT_RATIO = 2.5         # cut: 周りの差の何倍か
PART_MIN = 0.07         # cut: 画の一部だけが替わる切り替え（分割画面・同じ背景）の、明るさと濃さの違いを除いた差の下限
PART_RATIO = 7.0        # cut: その場合に求める、周りの差の何倍か
WINDOW = 6              # cut: 周りを取る前後のコマ数
FLASH_FRAMES = 3        # この長さ以内に元の画へ戻るものは光・乱れとみなす
RECOVER_S = 0.75        # 少しずつ元の画へ戻る光を見る長さ（秒）
RETURN = 0.35           # 短い間に戻ったとみなす差（切り替わりの差の何倍以下か）
RECOVER = 0.5           # 少しずつ戻ったとみなす差（その間に画が動く分だけゆるい）
FADE_MIN = 0.45         # crossfade: 両端の画の差の下限
FADE_RESIDUAL = 0.36    # crossfade: 線形の混合で説明できない残り（両端の差に対する割合）の上限
FADE_ALPHA = 0.20       # crossfade: 混ぜる割合の、等速の進み方からのずれの上限
FADE_QUIET = 0.5        # crossfade: 区間の外の動きが、区間の中の 1 コマの変化の何倍以下か
FLAT = 0.02             # 平らな画とみなす画素の散らばり（0..1）
EPS = 2e-4
CHUNK = 256


def thumbnail(rgb):
    """幅 THUMB に面積平均で縮めた uint8 RGB。"""
    height, width = rgb.shape[:2]
    w = min(THUMB, width)
    h = max(2, int(round(height * w / width)))
    return np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BOX))


class Thumbs:
    """縮めたコマの列。distance は構造の差（平らどうしは色の平均の差）、blend は線形の混合の当てはめ。"""

    def __init__(self, images):
        data = np.stack(images)
        self.count = len(data)
        self.pixels = data.reshape(self.count, -1, 3)
        self.mean = self.pixels.mean(axis=1, dtype=np.float32) / 255.0
        self.spread = np.array([float((p.astype(np.float32) / 255.0 - m).std()) for p, m in zip(self.pixels, self.mean)], np.float32)

    def _centered(self, index):
        return self.pixels[index].astype(np.float32) / 255.0 - self.mean[index][:, None, :]

    def distance(self, a, b):
        """番号の列 a と b の画の差（0 = 同じ、1 前後 = 別の画）。"""
        a, b = np.atleast_1d(a), np.atleast_1d(b)
        out = np.empty(len(a), np.float32)
        for start in range(0, len(a), CHUNK):
            i, j = a[start:start + CHUNK], b[start:start + CHUNK]
            x, y = self._centered(i), self._centered(j)
            power = np.mean(x * x, axis=(1, 2)) + np.mean(y * y, axis=(1, 2))
            structure = np.mean((x - y) ** 2, axis=(1, 2)) / (power + EPS)
            flat = (self.spread[i] < FLAT) & (self.spread[j] < FLAT)
            level = np.minimum(1.0, np.abs(self.mean[i] - self.mean[j]).mean(axis=1) / 0.1)
            out[start:start + CHUNK] = np.where(flat, level, structure)
        return out

    def unlike(self, a, b):
        """1 − 相関（明るさと濃さの違いだけなら 0 に近い）。平らな画との間は 0。"""
        x, y = self._centered(np.atleast_1d(a)), self._centered(np.atleast_1d(b))
        power = np.sqrt(np.mean(x * x, axis=(1, 2)) * np.mean(y * y, axis=(1, 2)))
        return np.where(power < FLAT * FLAT, 0.0, 1.0 - np.mean(x * y, axis=(1, 2)) / (power + EPS))

    def blend(self, a, b, middle):
        """middle のコマを (1−α)A + αB に当てはめた (α, 残り ÷ |B−A|)。"""
        alpha, rest = np.empty(len(a), np.float32), np.empty(len(a), np.float32)
        for start in range(0, len(a), CHUNK):
            cut = slice(start, start + CHUNK)
            x, y, m = (self.pixels[i[cut]].astype(np.float32) for i in (a, b, middle))
            step, moved = y - x, m - x
            power = np.sum(step * step, axis=(1, 2)) + 1e-3
            alpha[cut] = np.sum(step * moved, axis=(1, 2)) / power
            rest[cut] = np.sqrt(np.sum((moved - alpha[cut][:, None, None] * step) ** 2, axis=(1, 2)) / power)
        return alpha, rest


def _returns(thumbs, steps, i, value, fps):
    """コマ i の変化が、光か短い乱れの入り（後で元の画へ戻る）か、その終わり（前の画へ戻った）か。"""
    reach = max(FLASH_FRAMES, int(round(RECOVER_S * fps)))
    after = np.arange(i + 1, min(thumbs.count - 1, i + reach) + 1)
    before = np.arange(i - 2, max(0, i - 1 - reach) - 1, -1)
    for others, fixed in ((after, i - 1), (before, i)):
        if not len(others):
            continue
        for j, gap in zip(others, thumbs.distance(np.full(len(others), fixed), others)):
            if gap > RECOVER * value:
                continue
            if gap <= RETURN * value and abs(j - i) <= FLASH_FRAMES + (fixed == i):
                return True
            # 途中にもう 1 回の切り替わりがあれば、短いショットをはさんで戻った編集
            between = steps[i + 1:j + 1] if fixed < i else steps[j + 1:i]
            if between.max(initial=0.0) >= 0.5 * value:
                if abs(j - i) > FLASH_FRAMES:
                    break
            elif abs(j - i) >= 2:
                return True
    return False


def hard_cuts(thumbs, fps):
    """([(コマ, 差, 周りの何倍か, 画の一部だけの切り替えか)], 前のコマとの構造の差)。"""
    n = thumbs.count
    steps = np.zeros(n, np.float32)
    if n > 1:
        steps[1:] = thumbs.distance(np.arange(n - 1), np.arange(1, n))
    out = []
    for i in np.flatnonzero(steps >= PART_MIN):
        i, value = int(i), float(steps[i])
        around = np.concatenate([steps[max(1, i - WINDOW):i], steps[i + 1:i + 1 + WINDOW]])
        usual = float(np.median(around)) if len(around) else 0.0
        near = max((float(steps[k]) for k in (i - 1, i + 1) if 1 <= k < n), default=0.0)
        ratio = value / max(usual, 0.6 * near, 0.02)
        if thumbs.spread[i - 1:i + 1].min() >= FLAT and float(thumbs.unlike(i - 1, i)[0]) < 0.8 * PART_MIN:
            continue                                                # 明るさや濃さだけの変化（照明・フェードの途中）
        found = value >= CUT_MIN and ratio >= CUT_RATIO
        # 隣も大きく変わるが、その外は静かで差がはっきり大きいもの（短い乱れの隣の切り替わり）
        found |= value >= 2 * CUT_MIN and near < 0.7 * value and usual < 0.3 * value and ratio >= 0.6 * CUT_RATIO
        part = False
        if not found and value < CUT_MIN and thumbs.spread[i - 1:i + 1].min() >= 2 * FLAT and value >= PART_RATIO * max(usual, 0.35 * near, 0.008):
            later = np.arange(i, min(n, i + 6))                  # 替わったまま落ち着くものだけ
            found = part = float(thumbs.unlike(np.full(len(later), i - 1), later).min()) >= PART_MIN
        if found and not _returns(thumbs, steps, i, value, fps):
            out.append((i, value, ratio, part))
    return out, steps


def _lengths(longest):
    out, value = [], 1
    while value <= longest:
        out.append(value)
        value = max(value + 1, int(round(value * 1.3)))
    return out


def crossfades(thumbs, steps, taken, fps, longest):
    """[(開始, 終了, 位置, 両端の差, 残り)]。[開始, 終了) は混ざっているコマ。taken は cut のコマ（またぐ区間は見ない）。"""
    n = thumbs.count
    barrier = np.zeros(n + 1, np.int32)
    for i in taken:
        barrier[i + 1:] += 1
    total = np.concatenate([[0.0], np.cumsum(steps, dtype=np.float64)])
    found = []
    for length in _lengths(longest):
        first = np.arange(0, n - length - 1)            # A = first、混ざるコマ = first+1..first+length、B = first+length+1
        if not len(first):
            break
        last = first + length + 1
        clear = barrier[last + 1] == barrier[first + 1]
        first, last = first[clear], last[clear]
        if not len(first):
            continue
        ends = thumbs.distance(first, last)
        keep = ends >= FADE_MIN
        first, last, ends = first[keep], last[keep], ends[keep]
        if not len(first):
            continue
        spread = np.minimum(thumbs.spread[first], thumbs.spread[last]) >= FLAT       # 平らな画との間は fade で見る
        first, last, ends = first[spread], last[spread], ends[spread]
        worst, late, ok = np.zeros(len(first)), np.zeros(len(first)), np.ones(len(first), bool)
        for k in np.unique(np.linspace(1, length, min(length, 7)).round().astype(int)):
            alpha, rest = thumbs.blend(first, last, first + k)
            even = k / (length + 1)
            ease = even * even * (3 - 2 * even)
            worst = np.maximum(worst, rest)
            late = np.maximum(late, np.minimum(np.abs(alpha - even), np.abs(alpha - ease)))
            ok &= (rest <= min(FADE_RESIDUAL, 0.08 + 0.015 * length)) & (alpha > 0.02) & (alpha < 0.98)
        ok &= late <= FADE_ALPHA
        inside = (total[last + 1] - total[first + 1]) / (length + 1)
        margin = min(6, max(2, length))
        for index in np.flatnonzero(ok):
            a, b = int(first[index]), int(last[index])
            # 動き続けるカメラの一部は、区間の両側も同じだけ動いている
            sides = [float(np.median(part)) for part in (steps[max(1, a - margin + 1):a + 1], steps[b + 1:b + 1 + margin]) if len(part)]
            if sides and min(sides) > FADE_QUIET * inside[index] and worst[index] > 0.5 * FADE_RESIDUAL:
                continue
            beside = max([float(steps[k]) for k in (a, b + 1) if 1 <= k < n], default=0.0)
            if length <= 12 and beside > 0.8 * inside[index]:            # 速い画面移動の数コマは、すぐ外も動いている
                continue
            found.append((float(worst[index]) + float(late[index]) - 0.25 * float(ends[index]), a + 1, b, float(ends[index]), float(worst[index])))
    out = []
    for _, a, b, value, rest in sorted(found):
        if any(a < q and p < b for p, q, *_ in out) or any(abs(b - p) <= 1 or abs(a - q) <= 1 for p, q, *_ in out):
            continue
        middle = np.arange(a, b)
        alpha, _ = thumbs.blend(np.full(len(middle), a - 1), np.full(len(middle), b), middle)
        past = np.flatnonzero(alpha >= 0.5)
        out.append((a, b, int(middle[past[0]]) if len(past) else b, value, rest))
    return sorted(out)


def fades(thumbs, steps, fps):
    """平らな画をはさむ切り替わり [(開始, 終了, 位置, 前後の画の差)]。前後が同じ画（全面の光や瞬きの黒）は出さない。"""
    flat = thumbs.spread < FLAT
    out, i, n = [], 0, thumbs.count
    longest = int(round(2.0 * fps))
    while i < n:
        if not flat[i]:
            i += 1
            continue
        j = i
        while j < n and flat[j]:
            j += 1
        if i > 0 and j < n and j - i <= longest:
            a, b = i, j                               # 平らな区間の外側の、暗く（明るく）なっていく所まで広げる
            while a > 1 and i - a < longest and thumbs.spread[a - 1] < thumbs.spread[a - 2] - 1e-3:
                a -= 1
            while b < n - 1 and b - j < longest and thumbs.spread[b] < thumbs.spread[b + 1] - 1e-3:
                b += 1
            value = float(thumbs.distance(a - 1, b)[0])
            soft = a < i or b > j                     # 片側でも少しずつ変わるものだけ。両側とも急なら cut が 2 つ
            if value >= FADE_MIN and soft:
                out.append((a, b, (i + j) // 2, value))
        i = j
    return out


def find(images, fps, max_fade_s=2.0):
    """縮めたコマの列 → 切り替わりの候補 [{"frame", "difference", "kind", …}]（コマの順）。"""
    thumbs = Thumbs(images)
    if thumbs.count < 2:
        return []
    cuts, steps = hard_cuts(thumbs, fps)
    dips = fades(thumbs, steps, fps)
    inside = lambda i: any(a <= i <= b for a, b, *_ in dips)  # noqa: E731
    cuts = [c for c in cuts if not inside(c[0])]
    blends = crossfades(thumbs, steps, [c[0] for c in cuts] + [a for a, *_ in dips] + [min(b, thumbs.count - 1) for _, b, *_ in dips],
                        fps, max(1, int(round(max_fade_s * fps))))
    out = [{"frame": i, "difference": value, "kind": "cut", "context_ratio": ratio, **({"part": True} if part else {})}
           for i, value, ratio, part in cuts]
    out += [{"frame": at, "difference": value, "kind": "fade", "span": [a, b]} for a, b, at, value in dips]
    out += [{"frame": at, "difference": value, "kind": "crossfade", "span": [a, b], "residual": rest} for a, b, at, value, rest in blends]
    return sorted(out, key=lambda item: item["frame"])
