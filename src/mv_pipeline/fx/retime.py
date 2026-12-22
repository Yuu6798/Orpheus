"""動画のコマとコマの間の画の作り方（blend・nearest・flow）。"""
import cv2
import numpy as np


def pick(count, pos, get, mode):
    """位置 pos（小数のコマ番号）の uint8 RGB。get(index) がコマを返す。nearest は端数を四捨五入し、flow は between で作る。"""
    pos = min(max(pos, 0), count - 1)
    first = int(pos)
    weight = pos - first
    if mode == "nearest":
        return get(min(int(pos + 0.5), count - 1))
    if weight < 1e-3 or first + 1 >= count:
        return get(first)
    return between(get(first), get(first + 1), weight)


def between(a, b, weight):
    """a と b（uint8 RGB）の間 weight（0..1）の画。両方向のオプティカルフロー（DIS）で a と b を寄せてから混ぜる。

    動きの推定なので、隠れた所・速い動き・似た模様では崩れることがある。前後の推定が食い違う画素は、寄せずに混ぜた画へ戻す。
    """
    gray_a, gray_b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
    flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    height, width = gray_a.shape
    ahead = flow.calc(gray_a, gray_b, np.zeros((height, width, 2), np.float32))
    back = flow.calc(gray_b, gray_a, np.zeros((height, width, 2), np.float32))
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))

    def pull(image, field, amount):
        return cv2.remap(image, xs - field[..., 0] * np.float32(amount), ys - field[..., 1] * np.float32(amount), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    from_a, from_b = pull(a, ahead, weight).astype(np.float32), pull(b, back, 1 - weight).astype(np.float32)
    moved = from_a * np.float32(1 - weight) + from_b * np.float32(weight)
    plain = a.astype(np.float32) * np.float32(1 - weight) + b.astype(np.float32) * np.float32(weight)
    returned = cv2.remap(back, xs + ahead[..., 0], ys + ahead[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wrong = np.linalg.norm(ahead + returned, axis=2)                       # 行って戻ったときのずれ（画素）
    trust = np.clip(2.0 - wrong / 1.5, 0, 1)
    trust = cv2.GaussianBlur(trust.astype(np.float32), (0, 0), 2.0)[..., None]
    return np.clip(plain + (moved - plain) * trust + np.float32(0.5), 0, 255).astype(np.uint8)
