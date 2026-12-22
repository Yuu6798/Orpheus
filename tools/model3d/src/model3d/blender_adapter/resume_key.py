"""途中のコマから計算し直すとき（vrm.bake_springs と motion.spring_bones・motion.ribbon_bones の state・resume）の、同じ条件かの確かめ。

状態のファイルに、揺れの計算に効く設定（JSON）と、コマごとの体の骨の行列を一緒に残し、続きから始める前に、始めるコマまでを比べる。
始めるコマより後ろの動きは違ってよい（そこを直して計算し直すための仕組みなので）。"""
import json
import math

import numpy as np

MOTION_TOLERANCE = 1e-5                                  # 骨の行列の差（m と、向きの成分）。同じ .blend を読み直すと 0


def entries(conditions, names, motion):
    """状態の npz に足す分。motion は（コマ, 骨, 4, 4）の世界の行列。"""
    return {"conditions": json.dumps(conditions, ensure_ascii=False, sort_keys=True), "body_names": np.array(list(names), dtype=str),
            "body": np.asarray(motion, dtype=np.float32).reshape(len(motion), len(names), 4, 4)}


def up_to(conditions, frame):
    """コマの並びの設定（cuts・carry）を frame までに絞る。その間に使っていない設定は、違っていてもよい。"""
    out = {**conditions, **{key: [value for value in conditions[key] if value <= frame] for key in ("cuts", "carry") if key in conditions}}
    for key, users in (("cuts", ("cut_settle_s",)), ("carry", ("carry_bone", "carry_skip"))):
        if key in out and not out[key]:
            out.update({name: None for name in users if name in out})
    return out


def same(before, now):
    """設定の値が同じか。数は MOTION_TOLERANCE まで（当たりの位置は今の姿勢から計算し直すので、下の桁が揺れる）。"""
    if isinstance(before, dict) and isinstance(now, dict):
        return before.keys() == now.keys() and all(same(before[key], now[key]) for key in before)
    if isinstance(before, list) and isinstance(now, list):
        return len(before) == len(now) and all(same(a, b) for a, b in zip(before, now, strict=True))
    if type(before) in (int, float) and type(now) in (int, float):
        return before == now or abs(before - now) <= MOTION_TOLERANCE
    return type(before) is type(now) and before == now


def differs(data, conditions, names, motion, frame=math.inf):
    """残した状態 data が、今の設定と、始めるコマまでの動き motion（コマ, 骨, 4, 4）と違うなら、その説明。同じなら ""。
    frame は始めるコマの番号（それより後ろの切り替え・運ぶ区間は比べない）。"""
    if "conditions" not in data or "body" not in data:
        return "体の動きと設定の記録がありません（前の版の状態です。最初から計算して state を作り直してください）"
    before, now = up_to(json.loads(str(data["conditions"])), frame), up_to(json.loads(json.dumps(conditions)), frame)
    changed = sorted(key for key in before.keys() | now.keys() if not same(before.get(key), now.get(key)))
    if changed:
        return f"揺れの設定（{', '.join(changed)}）が違います"
    if [str(name) for name in data["body_names"]] != list(names):
        return "体の骨が違います（別のキャラの状態です）"
    motion = np.asarray(motion, dtype=np.float32).reshape(len(motion), len(names), 4, 4)
    gap = np.abs(data["body"][:len(motion)] - motion).max(axis=(1, 2, 3)) if len(names) else np.zeros(len(motion))
    moved = np.flatnonzero(~(gap <= MOTION_TOLERANCE))
    return f"始めるコマより前の体の動きが違います（{moved[0] + 1} コマ目から。最大 {float(gap.max()):.6f}）" if len(moved) else ""
