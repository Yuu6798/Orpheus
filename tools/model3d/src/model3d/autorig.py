"""人の形のメッシュに骨を入れるための、関節の位置（目印）と骨の並び（model.auto_rig）。

目印は人が決めた位置を正とする。estimate は、立って腕を広げた（T か A の姿勢の）人の形だけを、水平と垂直の断面から大まかに見積もる。
服・髪・長い裾・指の曲がりは見分けないので、見積もりは必ず見て直す前提。上 +Z・正面 -Y、+X がキャラの左。
"""
import numpy as np

from .io import ToolError

SIDES = ("shoulder", "elbow", "wrist", "hand_tip", "hip", "knee", "ankle", "toe")
LANDMARKS = ("hips", "neck", "head", "head_top", *(f"{name}_{side}" for name in SIDES for side in "lr"))
# 骨の名前、親、付け根の目印、先の目印（数は 2 つの目印の間の割合）
TORSO = (("Hips", None, ("hips", "neck", 0), ("hips", "neck", .2)), ("Spine", "Hips", ("hips", "neck", .2), ("hips", "neck", .42)),
         ("Spine1", "Spine", ("hips", "neck", .42), ("hips", "neck", .66)), ("Spine2", "Spine1", ("hips", "neck", .66), ("hips", "neck", 1)),
         ("Neck", "Spine2", ("neck", "head", 0), ("neck", "head", 1)), ("Head", "Neck", ("head", "head_top", 0), ("head", "head_top", 1)))
LIMBS = (("Shoulder", "Spine2", None, "shoulder"), ("Arm", "Shoulder", "shoulder", "elbow"), ("ForeArm", "Arm", "elbow", "wrist"),
         ("Hand", "ForeArm", "wrist", "hand_tip"), ("UpLeg", "Hips", "hip", "knee"), ("Leg", "UpLeg", "knee", "ankle"),
         ("Foot", "Leg", "ankle", "toe"))


def completed(landmarks, mirror=True):
    """目印の表を確かめて、足りない右（左）側を左右対称に補う。head を省くと、首と頭の上の間の 4 分の 1 に置く。"""
    if not isinstance(landmarks, dict) or set(landmarks) - set(LANDMARKS):
        raise ToolError(f"目印の名前は {', '.join(LANDMARKS)} から選んでください: {sorted(set(landmarks) - set(LANDMARKS)) if isinstance(landmarks, dict) else landmarks!r}")
    points = {name: np.asarray(value, dtype=float) for name, value in landmarks.items()}
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in points.values()):
        raise ToolError("目印は [x, y, z] の有限の数にしてください")
    if "hips" in points and mirror:
        for name in SIDES:
            for here, there in (("l", "r"), ("r", "l")):
                if f"{name}_{here}" not in points and f"{name}_{there}" in points:
                    p = points[f"{name}_{there}"]
                    points[f"{name}_{here}"] = np.array([2 * points["hips"][0] - p[0], p[1], p[2]])
    if "head" not in points and {"neck", "head_top"} <= set(points):
        points["head"] = points["neck"] + .25 * (points["head_top"] - points["neck"])
    missing = [name for name in LANDMARKS if name not in points]
    if missing:
        raise ToolError(f"目印が足りません: {missing}")
    wrong = [name for name in SIDES if points[f"{name}_l"][0] <= points[f"{name}_r"][0]]
    if wrong:
        raise ToolError(f"左右が入れ替わっています（_l はキャラの左、+X の側）: {wrong}")
    return points


def humanoid(points, prefix="mixamorig:"):
    """目印から、人の形の骨 22 本（名前は Mixamo 式）。つま先の骨は、足首からつま先までの先の 3 割。"""
    def at(spec):
        a, b, share = spec
        return points[a] + share * (points[b] - points[a])
    rows = [(name, parent, at(head), at(tail)) for name, parent, head, tail in TORSO]
    chest = points["hips"] + .9 * (points["neck"] - points["hips"])
    for side, word in (("l", "Left"), ("r", "Right")):
        for name, parent, head, tail in LIMBS:
            start = chest + .15 * (points[f"shoulder_{side}"] - chest) if head is None else points[f"{head}_{side}"]
            end = points[f"{tail}_{side}"]
            if name == "Foot":
                ball = start + .7 * (end - start)
                rows += [(word + "Foot", word + "Leg", start, ball), (word + "ToeBase", word + "Foot", ball, end)]
            else:
                rows.append((word + name, parent if parent in ("Spine2", "Hips") else word + parent, start, end))
    short = [name for name, _, head, tail in rows if np.linalg.norm(tail - head) < 1e-6]
    if short:
        raise ToolError(f"長さの無い骨ができます（目印が重なっています）: {short}")
    return [{"name": prefix + name, "parent": prefix + parent if parent else None, "head": head.tolist(), "tail": tail.tolist()} for name, parent, head, tail in rows]


def section(points, triangles, axis, value):
    """平面（axis の座標 = value）とメッシュの切り口の線分 (K,2,3)。"""
    corners = points[triangles]
    side = corners[:, :, axis] - value
    side = np.where(side == 0, 1e-12, side)
    cut = corners[(side.min(1) < 0) & (side.max(1) > 0)]
    side = side[(side.min(1) < 0) & (side.max(1) > 0)]
    if not len(cut):
        return np.zeros((0, 2, 3))
    alone = np.where((np.sign(side).sum(1) > 0)[:, None], side < 0, side > 0).argmax(1)      # 1 つだけ反対側にある角
    k = np.arange(len(cut))
    ends = []
    for step in (1, 2):
        other = (alone + step) % 3
        t = side[k, alone] / (side[k, alone] - side[k, other])
        ends.append(cut[k, alone] + t[:, None] * (cut[k, other] - cut[k, alone]))
    return np.stack(ends, 1)


def spans(segments, axis):
    """切り口を axis に写した区間の、つながりごとの [小さい端, 大きい端, その区間の線分]。"""
    if not len(segments):
        return []
    low, high = segments[:, :, axis].min(1), segments[:, :, axis].max(1)
    order = np.argsort(low, kind="stable")
    out, members, reach = [], [], -np.inf
    for i in order:
        if members and low[i] > reach + 1e-6:
            out.append((low[members].min(), reach, segments[members]))
            members, reach = [], -np.inf
        members.append(i)
        reach = max(reach, high[i])
    out.append((low[members].min(), reach, segments[members]))
    return out


def _middle(segments):
    return (segments.min((0, 1)) + segments.max((0, 1))) / 2


def estimate(points, triangles):
    """立って腕を広げた人の形の、関節の目印の見積もり。左側だけを測り、右は左右対称とみなす。測れない形なら止める。"""
    low, high = points.min(0), points.max(0)
    tall, middle = high[2] - low[2], (low[0] + high[0]) / 2
    if high[0] - low[0] < .45 * tall:
        raise ToolError("腕を広げた姿勢に見えません（幅が身長の 0.45 倍より狭い）。landmarks を渡してください")

    def leg(z):
        rows = [row for row in spans(section(points, triangles, 2, z), 0) if row[1] > middle and row[0] < middle + .2 * tall]
        return rows[0] if rows and rows[0][0] > middle else None
    crotch = None
    for z in np.linspace(low[2] + .2 * tall, low[2] + .6 * tall, 81):
        if leg(z) is None:
            break
        crotch = z
    if crotch is None:
        raise ToolError("脚の分かれ目が見つかりません（裾や、そろえた脚など）。landmarks を渡してください")
    out = {}
    hip = leg(crotch - .02 * tall)
    out["hip_l"] = np.append(_middle(hip[2])[:2], crotch + .045 * tall)
    for name, share in (("knee_l", .56), ("ankle_l", .1)):
        z = low[2] + share * (crotch - low[2])
        out[name] = np.append(_middle(leg(z)[2])[:2], z)
    near = points[(points[:, 2] < out["ankle_l"][2]) & (points[:, 0] > middle)]
    tip = near[near[:, 1].argmin()]
    out["toe_l"] = np.array([tip[0], tip[1], tip[2]])

    tip = points[points[:, 0].argmax()]
    steps = np.linspace(tip[0] - .01 * tall, middle, 140)
    path, thick, last = [], [], tip
    for x in steps:
        rows = [row for row in spans(section(points, triangles, 0, x), 2) if row[0] - .03 * tall <= last[2] <= row[1] + .03 * tall]
        if not rows:
            break
        row = min(rows, key=lambda r: abs((r[0] + r[1]) / 2 - last[2]))
        size = row[1] - row[0]
        if len(thick) > 20 and size > 1.9 * np.median(thick):
            break
        last = _middle(row[2])
        path.append(last)
        thick.append(size)
    path = np.array([tip, *path])
    walked = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    if walked[-1] < .2 * tall:
        raise ToolError("腕をたどれません（体につながって太い、または短い）。landmarks を渡してください")

    def along(length):
        return np.array([np.interp(length, walked, path[:, k]) for k in range(3)])
    out["hand_tip_l"] = tip.copy()
    out["shoulder_l"] = path[-1] + (path[-1] - along(walked[-1] - .06 * tall)) * .15     # 太くなり始めた所（わき）より、少し体の中
    out["wrist_l"] = along(.105 * tall)
    out["elbow_l"] = along(.105 * tall + (walked[-1] - .105 * tall) * .49)

    heights = np.linspace(out["shoulder_l"][2] + .01 * tall, high[2] - .06 * tall, 40)
    widths = []
    for z in heights:
        rows = [row for row in spans(section(points, triangles, 2, z), 0) if row[0] <= middle <= row[1]]
        widths.append(rows[0][1] - rows[0][0] if rows else np.inf)
    k = int(np.argmin(widths))
    if not np.isfinite(widths[k]):
        raise ToolError("首が見つかりません。landmarks を渡してください")
    out["neck"] = np.array([middle, _middle(section(points, triangles, 2, heights[k]))[1], heights[k]])
    out["head_top"] = np.array([middle, out["neck"][1], high[2]])
    out["hips"] = np.array([middle, out["hip_l"][1], out["hip_l"][2] + .015 * tall])
    return {name: value.tolist() for name, value in out.items()}


def spread(weights, points, limit=4, fill=True):
    """自動のウェイトの後始末: 重い limit 本を残して合計 1 にし、ウェイトの付かなかった頂点へ、いちばん近い付いた頂点の値を写す
    （fill が False なら 0 のまま）。返り値は (N, 骨) と、付かなかった頂点の数。"""
    from .spatial import nearest
    weights = np.maximum(weights, 0)
    if weights.shape[1] > limit:
        smallest = np.partition(weights, -limit, axis=1)[:, -limit][:, None]
        weights = np.where(weights >= smallest, weights, 0)
        extra = (weights > 0).sum(1) > limit                # 同じ重さが並んだとき: 骨の番号の小さい方を残す
        for i in np.flatnonzero(extra):
            keep = np.argsort(-weights[i], kind="stable")[:limit]
            row = np.zeros(weights.shape[1])
            row[keep] = weights[i, keep]
            weights[i] = row
    total = weights.sum(1)
    bare = total < 1e-6
    out = np.divide(weights, total[:, None], out=np.zeros_like(weights), where=~bare[:, None])
    if fill and bare.any() and not bare.all():
        given = np.flatnonzero(~bare)
        out[bare] = out[given[nearest(points[given], points[bare])[0]]]
    return out, int(bare.sum())
