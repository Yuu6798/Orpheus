"""手の返しの観測。動きのコマ f で点を引き、出力コマ T の順で表裏の変化をたどる。"""
import math
from typing import Any

import numpy as np

from .io import ToolError
from .motion_amount import columns


def _unit(v):
    length = math.hypot(*v)
    return v / length if length else None


def _angle(a, b):
    """単位ベクトルのなす角。軸を決められないときに 0 度としない。"""
    if a is None or b is None:
        return None
    return math.degrees(math.atan2(math.hypot(*np.cross(a, b)), float(a @ b)))


def _sample(side, points, camera, edge):
    wrist, index, little = (points[k] for k in ("wrist", "index_base", "little_base"))
    forward = points.get("forward", (index + little) / 2)
    bend = _angle(_unit(wrist - points["elbow"]), _unit(forward - wrist))

    # 手首から見た人差し指と小指の順序は左右で逆。指先を使うと指を曲げただけで表裏が変わる。
    a, b = _unit(index - wrist), _unit(little - wrist)
    normal = None
    if a is not None and b is not None:
        cross = np.cross(a, b)
        if math.hypot(*cross) > 1e-6:  # ほぼ一直線の標本では丸めだけで符号が変わる
            normal = _unit(cross if side == "right" else -cross)

    # 透視投影なので、画面の端でもカメラの光軸ではなく三角形からレンズへ向かう。
    ray = camera[:3, 3] - (wrist + index + little) / 3
    facing = None
    if normal is None:
        view = "undefined"
    elif ray @ camera[:3, 2] <= 0:  # カメラの手前方向はローカルの -Z
        view = "behind"
    else:
        ray = _unit(ray)
        facing = float(np.clip(normal @ ray, -1, 1))
        view = "edge" if abs(facing) <= edge else ("palm" if facing > 0 else "back")
    return {"bend_deg": bend, "palm_dot": facing, "view": view}, normal, ray


def _load_points(path, hands, gaps):
    frames = path["frames"]
    lookup = {f: i for i, f in enumerate(frames)}
    if len(lookup) != len(frames) or not all(math.isfinite(f) for f in frames):
        raise ToolError("check.hand_turn: path の frames には重ならない有限の動きのコマを指定してください")
    names = {name for spec in hands.values() for name in spec.values()}
    names.update(name for pair in gaps.values() for name in pair)
    source, points = columns(path), {}
    for name in sorted(names):
        if name not in source:
            raise ToolError(f"check.hand_turn: path に点 {name} がありません。motion.bone_path の bones か points を確認してください")
        values = np.asarray(source[name], dtype=float)
        if len(values) != len(frames) or not np.isfinite(values).all():
            raise ToolError(f"check.hand_turn: 点 {name} には path の frames と同じ数の有限な座標が必要です")
        points[name] = values
    return lookup, points


def _advance(previous, view, normal, ray, row):
    """真横を通っても、直前にはっきり見分けられた面から数える。測れない区間を飛び越さない。"""
    if view == "edge":
        return previous, None
    if view not in ("palm", "back"):
        return None, None
    current = (row["T"], row["f"], view, normal, ray)
    if previous is None or previous[2] == view:
        return current, None
    t, f, old_view, old_normal, old_ray = previous
    return current, {"from_T": t, "to_T": row["T"], "from_f": f, "to_f": row["f"],
                     "from_view": old_view, "to_view": view, "normal_change_deg": _angle(old_normal, normal),
                     "ray_change_deg": _angle(old_ray, ray)}


def measure(path, cameras, settings):
    """同じ f を再利用した別カットも 1 つずつ記録する。コマの丸め・補間はここでは行わない。"""
    hands, gaps = settings["hands"], settings.get("gaps", {})
    edge_deg = settings.get("edge_deg", 10)
    edge = math.sin(math.radians(edge_deg))
    cuts = set(settings.get("cuts", []))
    lookup, points = _load_points(path, hands, gaps)
    frames = sorted(cameras["frames"], key=lambda r: r["T"])
    numbers = {r["T"] for r in frames}
    if len(numbers) != len(frames):
        raise ToolError("check.hand_turn: cameras の出力コマ T が重複しています")
    if cuts - numbers:
        raise ToolError(f"check.hand_turn: cuts に cameras に無い T があります: {sorted(cuts - numbers)[:10]}")

    stats: dict[str, dict[str, Any]] = {
        side: {"views": dict.fromkeys(("palm", "back", "edge", "undefined", "behind"), 0),
               "peak_bend": None, "missing_bend": 0, "turns": 0}
        for side in hands
    }
    rows, turns, previous = [], [], {}
    for frame in frames:
        T, f = frame["T"], frame.get("f")
        if f not in lookup:
            raise ToolError(f"check.hand_turn: T={T} の f={f} に対応する点がありません。"
                            "カメラと同じ track で motion.bone_path を実行してください")
        camera = np.asarray(frame["matrix"], dtype=float)
        if (not np.isfinite(camera).all() or not np.allclose(camera[3], [0, 0, 0, 1])
                or np.linalg.matrix_rank(camera[:3, :3]) < 3):
            raise ToolError(f"check.hand_turn: T={T} のカメラの位置・向きを確認してください")
        if T in cuts or (rows and T != rows[-1]["T"] + 1):
            previous.clear()
        i = lookup[f]
        row = {"T": T, "f": f, "hands": {},
               "gaps_m": {k: math.dist(points[a][i], points[b][i]) for k, (a, b) in gaps.items()}}
        for side, spec in hands.items():
            pose = {role: points[name][i] for role, name in spec.items()}
            sample, normal, ray = _sample(side, pose, camera, edge)
            row["hands"][side] = sample
            summary = stats[side]
            summary["views"][sample["view"]] += 1
            angle = sample["bend_deg"]
            if angle is None:
                summary["missing_bend"] += 1
            elif summary["peak_bend"] is None or angle > summary["peak_bend"]["deg"]:
                summary["peak_bend"] = {"T": T, "f": f, "deg": angle}
            previous[side], event = _advance(previous.get(side), sample["view"], normal, ray, row)
            if event:
                summary["turns"] += 1
                turns.append({"hand": side, **event})
        rows.append(row)
    return {"schema_version": "model3d-hand-turn/0.1", "frames": len(rows), "edge_deg": edge_deg,
            "output_fps": cameras.get("fps"), "motion_fps": path.get("fps"),
            "cuts": sorted(cuts), "hands": stats, "turns": turns, "rows": rows, "pass": None,
            "reason": "点の位置から向きと距離を測定。動きの自然さ、遮蔽や皮膚の接触は映像で確認してください"}
