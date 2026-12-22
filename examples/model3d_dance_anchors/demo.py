"""外部素材を使わず、交互に足を上げる合成例を作る。点列の比較用で、キャラクターや音源は含まない。"""
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from model3d.motion import LEGS, SIDES, leg_ik
from model3d.motion_edit import HANDS

COUNT = 120
SETTINGS = {
    "parts": ["left_arm", "right_arm", "left_leg", "right_leg"],
    "frames": [4, 116], "protect": [[28, 58], [107, 116]], "anchors": [19, 81, 95],
    "acceleration": 1, "jerk": 2, "max_shift_mm": 15,
}


def synthetic():
    """手が肘より遅れる動きと、遊脚の水平移動に細かい揺れを足す。接地中の靴は動かさない。"""
    points = np.zeros((COUNT, 70, 3))
    stance = np.zeros((COUNT, 2))
    time = np.arange(COUNT)
    phase = 2 * np.pi * time / 40
    noise = np.where(time % 2, 1., -1.)
    # 鼻・両目・両耳。後段の転写で、耳を結ぶ線と鼻先から頭の向きを取れる配置にする。
    points[:, :5] = [[0., -.10, 1.6], [.03, -.085, 1.63], [-.03, -.085, 1.63],
                     [.075, 0., 1.6], [-.075, 0., 1.6]]
    for j, side in enumerate(SIDES):
        sign = 1 - 2*j
        swing = np.maximum(0., sign * np.sin(phase))
        stance[:, j] = swing < 1e-8
        hip, knee, ankle, foot = LEGS[j]
        points[:, hip] = [sign * .1, 0, .90]
        points[:, ankle, 0] = sign * (.12 + .16 * swing**2) + .004 * noise * swing
        points[:, ankle, 1] = -.08 * swing**2
        points[:, ankle, 2] = .08 + .13 * swing**2
        points[:, foot[1:]] = points[:, ankle, None] + [
            [-sign * .03, -.13, -.08], [sign * .03, -.13, -.08], [0, .06, -.08]
        ]
        for frame in points:
            frame[knee] = leg_ik(frame[hip], frame[ankle], .45, .43, np.array([0., -1., 0.]))

        hand: dict[str, Any] = HANDS[side]
        shoulder, elbow, wrist = (hand[k] for k in ("shoulder", "elbow", "wrist"))
        points[:, shoulder] = [sign * .17, 0., 1.4]
        a = .42 * np.sin(phase) + noise * .008
        b = .6 * np.sin(phase - .45) + noise * .014
        points[:, elbow] = points[:, shoulder] + .29 * np.column_stack((sign*np.cos(a), np.zeros(COUNT), np.sin(a)))
        points[:, wrist] = points[:, elbow] + .25 * np.column_stack((sign*np.sin(b), -np.cos(b), np.zeros(COUNT)))
        for finger, first in enumerate(hand["fingers"].values()):
            points[:, first:first + 4] = points[:, wrist, None] + [
                [sign * (finger - 2) * .018, -.15 + k * .027, .008 * k] for k in range(4)
            ]
    return points.astype(np.float32), stance.astype(np.float32)


def build(out):
    points, stance = synthetic()
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "original.npz", points=points, stance=stance, focal=np.nan)

    def check(name, source):
        return {"id": name, "operation": "check.motion", "inputs": {"points": source},
                "parameters": {"fps": 30, "report_only": True}, "outputs": {"report": name + ".json"}}

    recipe = {
        "schema_version": "model3d-recipe/0.1", "name": "dance-anchors",
        "inputs": {"points": {"path": "original.npz"}},
        "steps": [
            check("before", "$inputs.points"),
            {"id": "smooth", "operation": "motion.smooth_keypoints",
             "inputs": {"points": "$inputs.points"}, "parameters": SETTINGS,
             "outputs": {"points": "adjusted.npz", "report": "changes.json"}},
            check("after", "$steps.smooth.points"),
        ],
    }
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
