"""人が印を付けた口の位置を、顔の模様の動き（オプティカルフロー）で次の印まで追う。顔は探さず、見失ったら描かない区間にする。"""
import math

import numpy as np

from .mouth_track import MouthTrack
from .validate import require

MIN_POINTS = 8          # これより少ない点では動きを決めない
MAX_BACK_ERROR = 1.0    # 行って戻った位置のずれ（画素）
MIN_INLIERS = 0.5       # 同じ動き（移動・拡縮・回転）に合う点の割合
LARGE_DRIFT = 0.25      # 次の印とのずれを確認する目安（口幅の比）
CUT_LEVEL = 0.18        # 縮めた画面の明るさの平均の差（0〜1）。これを超えたらカットとみなす


def _step(cv2, before, after, pose):
    """顔のまわりの点から 1 コマ分の移動・拡縮・回転を求める。決められなければ理由の文字列。"""
    x, y, width, angle = pose
    height, wide = before.shape
    mask = np.zeros_like(before)
    # 口から上に長く、横は口幅の 2 倍まで。開閉する口そのものは動きの手掛かりから外す。
    cv2.ellipse(mask, ((x, y - 0.6 * width), (3.6 * width, 3.6 * width), -angle), 255, -1)
    cv2.ellipse(mask, ((x, y + 0.1 * width), (1.3 * width, 0.9 * width), -angle), 0, -1)
    points = cv2.goodFeaturesToTrack(before, 200, 0.01, max(3, width * 0.08), mask=mask)
    if points is None or len(points) < MIN_POINTS:
        return "few_points"
    options = {"winSize": (21, 21), "maxLevel": 3}
    moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **options)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **options)
    error = np.linalg.norm((points - back).reshape(-1, 2), axis=1)
    keep = (found.ravel() == 1) & (returned.ravel() == 1) & (error <= MAX_BACK_ERROR)
    if keep.sum() < MIN_POINTS or keep.mean() < MIN_INLIERS:
        return "lost"
    matrix, inliers = cv2.estimateAffinePartial2D(points[keep], moved[keep], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if matrix is None or inliers.mean() < MIN_INLIERS:
        return "lost"
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    if not 0.8 < scale < 1.25:
        return "lost"
    nx, ny = matrix @ (x, y, 1)
    pose = (float(nx), float(ny), width * scale, angle - math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
    if not (0 <= nx < wide and 0 <= ny < height and 4 <= pose[2] <= max(before.shape)):
        return "outside"
    return pose


def follow(frames, keys, *, size, fps, count, cuts=()):
    """frames は RGB の配列を順に返す。keys は {コマ番号: (x, y, 幅, 角度)}。（track, 記録）を返す。"""
    import cv2

    require(keys and all(0 <= frame < count for frame in keys), f"印のコマ番号は 0〜{count - 1} です")
    poses, lost, drift, segments = {}, [], [], []
    current, before, small, origin = None, None, None, None
    for index, frame in enumerate(frames):
        gray = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
        tiny = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(float) / 255
        if current is not None:
            if index in cuts or float(np.abs(tiny - small).mean()) > CUT_LEVEL:
                step = "cut"
            else:
                step = _step(cv2, before, gray, current)
            if isinstance(step, str):
                if index not in keys:
                    lost.append({"frame": index, "reason": step})
                segments.append((origin, index - 1, None))
                current = None
            else:
                current = step
        if index in keys:
            marked = tuple(map(float, keys[index]))
            if current is not None:
                error = (marked[0] - current[0], marked[1] - current[1], marked[2] - current[2], math.remainder(marked[3] - current[3], 360))
                drift.append({"frame": index, "px": round(math.hypot(*error[:2]), 2), "width_px": round(error[2], 2), "degrees": round(error[3], 2)})
                segments.append((origin, index, error))
            current, origin = marked, index
        if current is not None:
            poses[index] = current
        before, small = gray, tiny
    # 次の印とのずれは、その区間に時間の比で配る（印のコマは印の値そのもの）。
    for first, last, error in segments:
        if error:
            for index in range(first + 1, last):
                part = (index - first) / (last - first)
                poses[index] = tuple(v + part * e for v, e in zip(poses[index], error))
    rows, gaps = [], []
    for index in range(count):
        pose = poses.get(index)
        if pose and 0 <= pose[0] < size[0] and 0 <= pose[1] < size[1] and 4 <= pose[2] <= max(size):
            rows.append([index, *(round(v, 3) for v in pose[:3]), round(math.remainder(pose[3], 360), 3)])
        elif gaps and gaps[-1][1] == index - 1:
            gaps[-1][1] = index
        else:
            gaps.append([index, index])
    track = {"size": list(size), "fps": fps, "keys": rows, **({"gaps": gaps} if gaps else {}),
             "source": "optical_flow_estimate", "marked_frames": sorted(keys)}
    MouthTrack(track, fps=fps, frames=count)
    # 印とのずれが口幅の LARGE_DRIFT を超えた区間は、時間の比で配っても途中の位置が合うとは限らない
    far = [row["frame"] for row in drift if max(row["px"], abs(row["width_px"])) > LARGE_DRIFT * keys[row["frame"]][2]]
    return track, {"tracked": len(rows), "marked": len(keys), "gaps": gaps, "lost": lost, "drift": drift,
                   **({"large_drift": far} if far else {})}
