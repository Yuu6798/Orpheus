"""正面の X・Z を保ち、鼻と頬を別々に直す例。入力なしなら合成した楕円体を使う。"""
import argparse
import json
from pathlib import Path

import numpy as np

# 合成例の単位は mm。各行は (中心 XYZ、半径 XYZ、手前へ動かす量)。
DEMO = {
    "brushes": [
        [[0, -76, 0], [16, 24, 25], -3],
        [[-32, -60, -7], [20, 27, 21], 2],
        [[32, -60, -7], [20, 27, 21], 2],
    ],
    "heights_mm": [15, 0, -7, -21, -34], "x_mm": [-32, 0, 32],
}


def synthetic():
    """後頭部まである楕円断面の帯。前方に鼻を足す。"""
    theta = np.arange(96) * (2 * np.pi / 96)
    z = np.linspace(-56, 56, 29)[:, None]
    r = np.sqrt(1 - (z / 82) ** 2)
    x, y = 60 * r * np.sin(theta), -70 * r * np.cos(theta)
    y -= (y < 0) * 9 * np.exp(-(x / 9) ** 2 - (z / 16) ** 2)
    ids = np.arange(x.size).reshape(x.shape)
    left, right = ids[:-1].ravel(), np.roll(ids, -1, axis=1)[:-1].ravel()
    n = len(theta)
    tris = np.vstack((np.column_stack((left, right, left + n)), np.column_stack((right, right + n, left + n))))
    co = np.stack(np.broadcast_arrays(x, y, z), axis=-1).reshape(-1, 3) / 1000
    return co, tris


def sculpt(co, brushes):
    """楕円体の縁で変位と傾きがゼロになる。基準形状からの差を合計する。"""
    delta = np.zeros_like(co, dtype=float)
    for center, radius, forward in brushes:
        if (np.shape(center) != (3,) or np.shape(radius) != (3,) or min(radius) <= 0
                or not np.isfinite([*center, *radius, forward]).all()):
            raise ValueError("中心と正の半径を XYZ で、手前への移動量を有限の mm で指定してください")
        ratio = ((co * 1000 - center) / radius) ** 2
        delta[:, 1] -= forward / 1000 * np.maximum(0, 1 - ratio.sum(axis=1)) ** 3
    return delta


def build(out, co, tris, settings):
    delta = sculpt(co, settings["brushes"])
    if not delta.any():
        raise ValueError("動く点がありません。原点と縮尺、中心、半径を確認してください")
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "before.npz", co=co, tris=tris)
    np.savez(out / "after.npz", co=co + delta, tris=tris)
    np.savez(out / "shapes.npz", ProfileStudy=delta)
    recipe = {
        "schema_version": "model3d-recipe/0.1", "name": "profile-study",
        "inputs": {k: {"path": k + ".npz"} for k in ("before", "after")},
        "steps": [{
            "id": "sections", "operation": "check.face_sections",
            "inputs": {"before": "$inputs.before", "after": "$inputs.after"},
            "parameters": {"heights_mm": settings["heights_mm"], "x_mm": settings["x_mm"], "report_only": True},
            "outputs": {"report": "sections.json", "sheet": "sections.png"},
        }],
    }
    for name, data in (("recipe", recipe), ("settings", settings)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path, help="新しい出力フォルダー")
    ap.add_argument("--mesh", type=Path, help="model.export_mesh が書いた顔の npz")
    ap.add_argument("--settings", type=Path, help="自分のモデルで決めた位置と変位の JSON")
    args = ap.parse_args()
    if bool(args.mesh) != bool(args.settings):
        ap.error("--mesh と --settings は両方指定してください")
    if args.mesh:
        with np.load(args.mesh, allow_pickle=False) as mesh:
            build(args.out, mesh["co"], mesh["tris"], json.loads(args.settings.read_text(encoding="utf-8-sig")))
    else:
        build(args.out, *synthetic(), DEMO)
