"""Colab での SAM 3D Body の抽出（sam3d_colab.py のノートブック）の、手前の動画の検査と、受け取った点の検査。numpy だけを使う。

手前: ノートブックは 固定カメラ・固定フレームレート・主役 1 人 を前提にし、無地の背景なら前景の枠を取る。その枠の取り方をここでも同じに
計算し、枠が取れないコマ・前景が 2 つに分かれるコマ・画面の端で切れるコマ・切り替わりを、GPU を使う前に見つける。
後: npz の形と、コマ・時刻・元の動画との対応、点の跳び・左右の入れ替わり・枠の外に出た点を数える。推定の正しさは、点を重ねた絵を人が見て決める。
"""
import hashlib
import json
import re
import subprocess
import threading

import numpy as np

from .io import ToolError

SHAPES = {"pred_keypoints_3d": (70, 3), "pred_cam_t": (3,)}
OPTIONAL = {"pred_keypoints_2d": (70, 2), "bbox": (4,), "used_full_image_box": (), "valid": (), "focal_length": (), "t": (), "frame_index": ()}
PAIRS = ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (62, 41))      # 左・右の 肩・ひじ・股関節・ひざ・足首・手首
BONES = ((5, 6), (9, 10), (5, 7), (6, 8), (9, 11), (10, 12), (11, 13), (12, 14))
LINES = (*BONES, (7, 62), (8, 41), (5, 9), (6, 10), (0, 69))


def scan(ffmpeg, path, width=160, timeout=600):
    """動画を最後まで復号し、縮めた白黒のコマ (N, H, W) と、コマごとの時刻（秒）を返す。"""
    argv = [str(ffmpeg), "-hide_banner", "-nostats", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
            "-vf", f"scale={width}:-2:flags=area,showinfo", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    timer = threading.Timer(timeout, process.kill)
    timer.start()
    try:
        data, log = process.communicate()
    finally:
        timer.cancel()
    text = log.decode("utf-8", "replace")
    times = [float(t) for t in re.findall(r"Parsed_showinfo.* n: *\d+ .*pts_time: *([-\d.]+)", text)]
    if process.returncode or not times:
        raise ToolError(f"動画を最後まで読めません（終了コード {process.returncode}）: {text[-800:]}")
    height = int(re.search(r"Parsed_showinfo.* s:\d+x(\d+)", text).group(1))
    frames = np.frombuffer(data, np.uint8)
    return frames[:len(times) * width * height].reshape(len(times), height, width), np.array(times)


def _spread(mask, size, grow):
    """size 四方の窓の 最大（grow）か最小。画面の外は無いものとして扱う（cv2 の既定と同じ）。"""
    pad = size // 2
    out = np.pad(mask, pad, constant_values=not grow)
    for axis in (0, 1):
        windows = np.lib.stride_tricks.sliding_window_view(out, size, axis)
        out = windows.any(-1) if grow else windows.all(-1)
    return out


def foreground_box(rgb):
    """ノートブックの plain_background と同じ枠 (x0, y0, x1, y1)。取れなければ None。前景の真偽も返す。"""
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    distance = np.linalg.norm(rgb.astype(np.float32) - np.median(border, axis=0), axis=2)
    mask = _spread(_spread(distance > 18, 5, False), 5, True)
    ys, xs = np.nonzero(mask)
    if len(xs) < max(16, h * w * .001):
        return None, mask
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    dx, dy = (x1 - x0) * .08, (y1 - y0) * .06
    return [float(v) for v in (max(0, x0 - dx), max(0, y0 - dy), min(w, x1 + dx), min(h, y1 + dy))], mask


def islands(mask, limit=200):
    """前景のつながり（上下左右）ごとの画素数を、多い順に。大きい絵は limit 以下まで間引いて数える。"""
    step = max(1, int(np.ceil(max(mask.shape) / limit)))
    small = mask[::step, ::step]
    label = np.where(small, np.arange(1, small.size + 1).reshape(small.shape), 0)
    while True:
        around = np.pad(label, 1)
        best = np.where(small, np.max([label, around[:-2, 1:-1], around[2:, 1:-1], around[1:-1, :-2], around[1:-1, 2:]], axis=0), 0)
        if (best == label).all():
            break
        label = best
    counts = np.unique(label[small], return_counts=True)[1]
    return sorted((int(n) * step * step for n in counts), reverse=True)


def timing(times):
    """フレームレートと、間隔のむら。固定なら、全部の間隔が中央値の ±20% に入る（時刻の丸めの分）。"""
    if len(times) < 2:
        raise ToolError("動画のコマが 1 枚しかありません")
    gaps = np.diff(times)
    middle = float(np.median(gaps))
    return {"frames": len(times), "fps": round(float((len(times) - 1) / max(times[-1] - times[0], 1e-9)), 4), "seconds": round(float(times[-1] - times[0] + middle), 4),
            "gap_range": [round(float(gaps.min()), 6), round(float(gaps.max()), 6)], "constant": bool(middle > 0 and (np.abs(gaps - middle) <= .2 * middle + 1e-6).all())}


def cuts(gray, ratio=6.0, least=20.0):
    """前のコマとの差（0〜255 の平均）が、まわりの差（前後 12 コマの中央値）の ratio 倍と least の両方を超えるコマの番号。"""
    change = np.array([np.abs(a.astype(np.int16) - b).mean() for a, b in zip(gray[1:], gray[:-1], strict=True)])
    found = []
    for i, value in enumerate(change):
        near = np.delete(change[max(0, i - 12):i + 13], min(i, 12))
        if value > least and value > ratio * (np.median(near) if len(near) else 0):
            found.append(i + 1)
    return found


def border_shift(gray, picks):
    """画面のふち（1 割）の明るさが、最初のコマからどれだけ変わるか（コマごとの平均の差の最大）。カメラが動くと大きくなる。"""
    h, w = gray.shape[1:]
    edge = np.ones((h, w), bool)
    edge[h // 10:h - h // 10, w // 10:w - w // 10] = False
    return round(max(float(np.median(np.abs(gray[i][edge].astype(np.int16) - gray[0][edge]))) for i in picks), 3)


def examine(rgb):
    """1 コマの枠と、気になる所。"""
    h, w = rgb.shape[:2]
    box, mask = foreground_box(rgb)
    if box is None:
        return {"box": None, "second_share": 0.0, "touches": []}
    sizes = islands(mask)
    ys, xs = np.nonzero(mask)
    touches = [name for name, hit in (("左", xs.min() == 0), ("右", xs.max() == w - 1), ("上", ys.min() == 0), ("下", ys.max() == h - 1)) if hit]
    return {"box": [round(v, 1) for v in box], "second_share": round(sizes[1] / sizes[0], 3) if len(sizes) > 1 else 0.0, "touches": touches}


def load(path):
    """npz の配列。pickle は読まない。"""
    try:
        with np.load(path, allow_pickle=False) as stored:
            return {name: stored[name] for name in stored.files}
    except (OSError, ValueError, EOFError) as error:
        raise ToolError(f"点の npz を読めません: {path}（{error}）") from error


def structure(arrays):
    """形・コマ数・有限か・時刻の食い違いの一覧（空ならよい）と、コマ数。"""
    problems = [f"{name} がありません" for name in SHAPES if name not in arrays]
    if problems:
        return problems, 0
    frames = len(arrays["pred_keypoints_3d"]) if arrays["pred_keypoints_3d"].ndim else 0
    if frames < 1:
        return ["コマがありません"], 0
    for name, shape in {**SHAPES, **OPTIONAL}.items():
        if name in arrays and arrays[name].shape != (frames, *shape):
            problems.append(f"{name} の形が {arrays[name].shape} です（{(frames, *shape)} のはず）")
        elif name in arrays and not np.isfinite(arrays[name].astype(float)).all():
            bad = np.flatnonzero(~np.isfinite(arrays[name].astype(float)).reshape(frames, -1).all(1))
            problems.append(f"{name} に非有限の値があるコマ: {bad[:10].tolist()}（{len(bad)} コマ）")
    fps = float(arrays["fps"]) if "fps" in arrays and arrays["fps"].size == 1 else None
    if fps is None or not np.isfinite(fps) or fps <= 0:
        problems.append("fps がないか、正の数ではありません")
    if problems:
        return problems, frames
    size = np.ptp(arrays["pred_keypoints_3d"].astype(float), axis=1).max(axis=1)
    flat = np.flatnonzero(size < 1e-6)
    if 2 * len(flat) >= frames:                          # 半分に満たなければ、体の大きさの揺れとして measure が挙げる
        problems.append(f"70 点が全部同じ位置のコマが {len(flat)} / {frames} コマあります（推定が入っていない）")
    if "frame_index" in arrays and not np.array_equal(arrays["frame_index"], np.arange(frames)):
        problems.append("frame_index が 0 からの連番ではありません（抜けか重なりがある）")
    if "t" in arrays and not np.allclose(np.diff(arrays["t"]), 1 / fps, atol=.02 / fps):
        problems.append("t の間隔が 1/fps と合いません")
    return problems, frames


def provenance(source, video_sha=None, folder=None, arrays=None):
    """source.json（ノートブックの設定の控え）と、手元の動画・点の対応の食い違い。folder は npz のあったフォルダー名。"""
    problems = []
    if not isinstance(source, dict) or not isinstance(source.get("video"), str):
        return ["source.json の形が違います（video の sha256 がありません）"]
    if video_sha and source["video"] != video_sha:
        problems.append("この点は、渡された動画から作ったものではありません（動画の sha256 が違う）")
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    if folder and re.fullmatch(r"[0-9a-f]{64}", folder) and folder != key:
        problems.append("source.json とフォルダー名（設定の sha256）が合いません（別の実行のファイルが混ざっている）")
    if arrays is not None:
        if source.get("frames") != len(arrays["pred_keypoints_3d"]):
            problems.append(f"source.json のコマ数 {source.get('frames')} と点のコマ数 {len(arrays['pred_keypoints_3d'])} が違います")
        if "cam_int_fixed" in arrays and "matrix" in source and not np.allclose(arrays["cam_int_fixed"], source["matrix"], rtol=1e-5):
            problems.append("source.json のカメラの行列と、点の cam_int_fixed が違います")
    return problems


def swaps(points):
    """左右を入れ替えた方が前のコマに近い（6 組のうち 4 組以上で、動きの合計が半分以下になる）コマの番号。"""
    left, right = (points[:, [pair[k] for pair in PAIRS]] for k in (0, 1))
    same = np.linalg.norm(left[1:] - left[:-1], axis=2) + np.linalg.norm(right[1:] - right[:-1], axis=2)
    cross = np.linalg.norm(left[1:] - right[:-1], axis=2) + np.linalg.norm(right[1:] - left[:-1], axis=2)
    return (np.flatnonzero(((cross < same).sum(1) >= 4) & (cross.sum(1) < .5 * same.sum(1))) + 1).tolist()


def measure(arrays, max_step=.5):
    """点の動きと長さ・枠・投影の数値。max_step は、腰の真ん中が 1 コマで動いてよい距離（m）。"""
    points = arrays["pred_keypoints_3d"].astype(float) + arrays["pred_cam_t"][:, None].astype(float)
    frames = len(points)
    root = points[:, [9, 10]].mean(1)
    step = np.linalg.norm(np.diff(root, axis=0), axis=1) if frames > 1 else np.zeros(0)
    lengths = np.stack([np.linalg.norm(points[:, a] - points[:, b], axis=1) for a, b in BONES], 1)
    scale = lengths.sum(1) / np.median(lengths.sum(1))
    out = {"frames": frames, "invalid_frames": int((~arrays["valid"].astype(bool)).sum()) if "valid" in arrays else None,
           "full_image_box_frames": int(arrays["used_full_image_box"].astype(bool).sum()) if "used_full_image_box" in arrays else None,
           "root_step_max": round(float(step.max()), 4) if len(step) else 0.0, "root_jumps": (np.flatnonzero(step > max_step) + 1).tolist(),
           "body_scale_range": [round(float(scale.min()), 4), round(float(scale.max()), 4)], "left_right_swaps": swaps(points)}
    if "pred_keypoints_2d" in arrays:
        flat = arrays["pred_keypoints_2d"].astype(float)
        if "bbox" in arrays:
            box = arrays["bbox"].astype(float)
            margin = .1 * (box[:, 2:] - box[:, :2])
            outside = ((flat < (box[:, :2] - margin)[:, None]) | (flat > (box[:, 2:] + margin)[:, None])).any(2).mean(1)
            out["outside_box_share_max"] = round(float(outside.max()), 4)
            out["outside_box_frames"] = np.flatnonzero(outside > .1).tolist()
        if "cam_int_fixed" in arrays and (points[..., 2] > 0).all():
            seen = points @ arrays["cam_int_fixed"].reshape(3, 3).astype(float).T
            gap = np.linalg.norm(seen[..., :2] / seen[..., 2:] - flat, axis=2)
            out["reprojection_px"] = {"median": round(float(np.median(gap)), 2), "p95": round(float(np.percentile(gap, 95)), 2)}
    return out


def draw(frames, boxes, points=None, width=360):
    """コマを横に並べた確認の絵（枠と点）。frames は {番号: RGB}、boxes・points は {番号: …}。"""
    from PIL import Image, ImageDraw
    tiles = []
    for index, rgb in sorted(frames.items()):
        scale = width / rgb.shape[1]
        tile = Image.fromarray(rgb).resize((width, max(1, round(rgb.shape[0] * scale))), Image.Resampling.BILINEAR)
        pen = ImageDraw.Draw(tile)
        if boxes.get(index) is not None:
            pen.rectangle([v * scale for v in boxes[index]], outline=(50, 255, 150), width=2)
        if points is not None:
            at = np.asarray(points[index], float) * scale
            for a, b in LINES:
                pen.line([*at[a], *at[b]], fill=(80, 170, 255), width=2)
            for a, b in PAIRS:
                for joint, color in ((a, (255, 90, 90)), (b, (255, 220, 60))):       # 左は赤、右は黄
                    pen.ellipse([*(at[joint] - 3), *(at[joint] + 3)], fill=color)
        pen.text((6, 4), str(index), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        tiles.append(tile)
    columns = min(6, len(tiles))
    height = tiles[0].height
    sheet = Image.new("RGB", (width * columns, height * -(-len(tiles) // columns)))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, (width * (k % columns), height * (k // columns)))
    return sheet
