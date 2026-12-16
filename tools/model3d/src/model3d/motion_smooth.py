"""MHR70 の振付を区間ごとに整える。決めと支持脚は等式制約、時刻は変えない。"""
import math

import numpy as np

from .motion import LEGS, N_POINTS, SIDES
from .motion_edit import HANDS


def _solve(band, rhs):
    """対称正定値の帯行列を LDLᵀ 分解して解く。band[d, i] は A[i+d, i]。両引数を作業領域に使う。"""
    n = len(rhs)
    for i in range(n):
        width = min(len(band) - 1, n - i - 1)
        col = band[1:width + 1, i]
        for j in range(width):
            band[:width - j, i + j + 1] -= (col[j] / band[0, i]) * col[j:]
        col /= band[0, i]
        rhs[i + 1:i + 1 + width] -= col[:, None] * rhs[i]
    rhs /= band[0, :, None]
    for i in range(n - 2, -1, -1):
        width = min(len(band) - 1, n - i - 1)
        rhs[i] -= band[1:width + 1, i] @ rhs[i + 1:i + 1 + width]
    return rhs


def fair_path(x, fixed, acceleration, jerk):
    """各列に対し、原軌道との差・2階差分・3階差分の二乗和を最小にする。固定コマの変位は厳密に0。"""
    n = len(x)
    band = np.zeros((4, n))
    band[0] = 1
    rhs = np.zeros_like(x, dtype=float)
    # y = x + u。D を差分とすると (I + Σ λ DᵀD) u = −Σ λ DᵀDx。
    for weight, stencil in ((acceleration, (1, -2, 1)), (jerk, (-1, 3, -3, 1))):
        count = n - len(stencil) + 1
        if not weight or count <= 0:
            continue
        delta = np.diff(x, n=len(stencil) - 1, axis=0)
        for j, coeff in enumerate(stencil):
            rhs[j:j + count] -= weight * coeff * delta
            for d, other in enumerate(stencil[j:]):
                band[d, j:j + count] += weight * coeff * other
    # 制約の行と列を消す。コマ数×コマ数の配列や、巨大な重みでの近似は不要。
    band[0, fixed] = 1
    rhs[fixed] = 0
    for d in range(1, len(band)):
        band[d, :-d][fixed[:-d] | fixed[d:]] = 0
    return x + _solve(band, rhs)


def _fit(root, middle, end, hint, target, leg, limit):
    """手首 / 足首を届く範囲に置き、元の2本の長さを保つ円上で肘 / 膝を解く。特異点は原形を保つ。"""
    norm = np.linalg.norm
    upper, lower = norm(middle - root), norm(end - middle)
    if min(upper, lower, norm(end - root)) < 1e-8:
        return None

    # 脚では足の高さを変えず、到達球と水平面の交わる円内に足首を置く。
    offset = target - root
    radius = offset[:2] if leg else offset
    height = end[2] - root[2] if leg else 0.0
    near = math.sqrt(max(0, (upper - lower)**2 - height**2))
    far = math.sqrt(max(0, (upper + lower)**2 - height**2))
    distance = norm(radius)
    if distance < near and distance < 1e-9:
        return None
    if not near <= distance <= far:
        radius *= np.clip(distance, near, far) / distance
    if leg:
        offset[2] = height
    length = norm(offset)
    if length < 1e-8:
        return None
    axis = offset / length
    along = (upper**2 - lower**2 + length**2) / (2 * length)
    centre = root + axis * along
    bend = math.sqrt(max(0, upper**2 - along**2))
    pole = hint - root
    pole -= axis * (axis @ pole)
    # 反対側に肘・膝を折り返さない。元の曲げ方向が未定義なら勝手に決めない。
    original = end - root
    original /= norm(original)
    old_pole = middle - root
    old_pole -= original * (original @ old_pole)
    if bend > 1e-8 and (norm(old_pole) < 1e-8 or norm(pole) < 1e-8 or pole @ old_pole <= 0):
        return None
    joint = centre + pole * (bend / max(norm(pole), 1e-12))
    shift = root + offset - end
    if leg:
        shift[2] = 0
    if max(norm(joint - middle), norm(shift)) > limit:
        return None
    return joint, shift


def _adjust(chain, goal, lock, leg, limit):
    """自由に動かせる連続区間ごとに一つの倍率を使う。コマごとの制限で新たな跳ねを作らない。"""
    delta = goal - chain[:, 1:]
    if leg:
        delta[:, 1, 2] = 0
    edges = np.flatnonzero(np.diff(np.r_[False, ~lock, False]))
    for start, stop in edges.reshape(-1, 2):
        # 一度解いた関節を補間すると骨が縮む。目標のほうを弱めてから毎回解く。
        for _ in range(10):
            fits = []
            for i in range(start, stop):
                if np.max(np.abs(delta[i])) < 1e-12:
                    continue
                fit = _fit(*chain[i], *(chain[i, 1:] + delta[i]), leg, limit)
                if fit is None:
                    break
                fits.append((i, *fit))
            else:
                yield from fits
                break
            delta[start:stop] *= 0.5


def _mask(n, frames, anchors, protect):
    start, end = frames
    if not 0 <= start < end <= n:
        raise ValueError(f"frames は全{n}コマ内の [開始, 終了) で指定してください")
    fixed = np.zeros(end - start, dtype=bool)
    fixed[[0, -1]] = True
    for frame in anchors:
        if not start <= frame < end:
            raise ValueError(f"anchors は frames の中で指定してください: {frame}")
        fixed[frame - start] = True
    for a, b in protect:
        if not start <= a < b <= end:
            raise ValueError(f"protect は frames の中の [開始, 終了) で指定してください: {[a, b]}")
        fixed[a - start:b - start] = True
    return fixed


def _limb(part):
    side, kind = part.split("_")
    if kind == "leg":
        return LEGS[SIDES.index(side)]
    hand = HANDS[side]
    return hand["shoulder"], hand["elbow"], hand["wrist"], tuple(range(hand["fingers"]["thumb"], hand["wrist"] + 1))


def _jerk(path):
    if len(path) < 4:
        return None
    diff = np.diff(path, 3, axis=0)
    return float(1000 * np.sqrt(np.mean(np.sum(diff**2, axis=-1))))


def smooth(points, stance, *, parts, frames, anchors=(), protect=(), acceleration=1, jerk=1, max_shift_mm=20):
    """frames 内の指定した腕・脚だけを処理し、元と同じ精度で返す。各部は互いに独立。"""
    if (points.ndim != 3 or points.shape[1:] != (N_POINTS, 3) or points.dtype.kind != "f"
            or points.dtype.itemsize not in (4, 8) or not np.isfinite(points).all()):
        raise ValueError("points は有限の float32 / float64 の (コマ, 70, 3) にしてください")
    if (stance.shape != (len(points), 2) or stance.dtype.kind not in "biuf" or not np.isfinite(stance).all()
            or np.any((stance < 0) | (stance > 1))):
        raise ValueError("stance は左・右の順の (コマ, 2)、0〜1 の有限な数にしてください")
    fixed = _mask(len(points), frames, anchors, protect)
    span = slice(*frames)
    before = points[span].astype(float)
    out = points.copy()
    edited = out[span]
    report = {"frames": list(frames), "fixed_frames": int(fixed.sum()), "parts": {}}
    for part in parts:
        root, middle, end, group = _limb(part)
        leg = part.endswith("_leg")
        lock = fixed.copy()
        if leg:
            # 接地の両隣も残す。直前→着地、離地→直後の速度は2コマで決まる。
            contact = stance[span, SIDES.index(part.split("_")[0])] > 0
            lock |= contact
            lock[1:] |= contact[:-1]
            lock[:-1] |= contact[1:]
        chain = before[:, [root, middle, end]]
        # 完全に伸びた肘・膝は曲げる向きが定まらないので、そのコマだけ固定する。
        cross = np.cross(chain[:, 1] - chain[:, 0], chain[:, 2] - chain[:, 0])
        lock |= np.linalg.norm(cross, axis=1) < 1e-8
        path = chain[:, 1:].reshape(len(chain), 6)
        goal = fair_path(path, lock, acceleration, jerk).reshape(-1, 2, 3)
        for i, joint, shift in _adjust(chain, goal, lock, leg, max_shift_mm / 1000):
            edited[i, middle] = joint
            edited[i, group] = before[i, group] + shift
        after = edited[:, [root, middle, end]].astype(float)
        movement = np.linalg.norm(after - chain, axis=2)
        lengths = np.linalg.norm(np.diff(chain, axis=1), axis=2)
        new_lengths = np.linalg.norm(np.diff(after, axis=1), axis=2)
        report["parts"][part] = {
            "fixed_frames": int(lock.sum()), "changed_frames": int(np.any(movement > 0, axis=1).sum()),
            "max_shift_mm": float(1000 * movement.max()),
            "max_length_error_mm": float(1000 * np.max(np.abs(new_lengths - lengths))),
            "end_d3_rms_mm_per_frame3": {"before": _jerk(chain[:, 2]), "after": _jerk(after[:, 2])},
        }
    return out, report
