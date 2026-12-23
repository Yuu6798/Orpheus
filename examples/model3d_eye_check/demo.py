"""合成の頭で、今の目の構造を調べる工程表を作る（`check.eyes`。Blender は要らない）。

    uv run --no-sync python examples/model3d_eye_check/demo.py projects/eye-example
    uv run --no-sync model3d run projects/eye-example/recipe.json

自分の頭で始めるときは、`model.export_mesh` が書いた npz を head.npz と入れ替え、`recipe.json` の範囲（m）を直す。
骨・形状キー・視線・一覧の工程は .blend と Blender が要るので、ここには入れていない（docs/model3d/eyes.md）。
"""
import argparse
import json
from pathlib import Path

import numpy as np

EYES, HEIGHT = (-0.035, 0.035), 1.30
WINDOW = {"x": [-0.07, 0.07], "z": [1.27, 1.33], "y": 0.02}


def head():
    """穴の開いた肌の板と、目ごとの奥の白目（扇）・肌の少し前に浮いた瞳。"""
    points, faces, links, grid = [], [], [], {}

    def add(x, y, z):
        points.append((x, y, z))
        return len(points) - 1

    def corner(i, j):                                                     # 使う格子の点だけを、1 回ずつ作る
        if (i, j) not in grid:
            grid[i, j] = add(xs[i], 0.0, zs[j])
        return grid[i, j]

    xs, zs = np.linspace(-0.09, 0.09, 19), np.linspace(1.25, 1.40, 16)
    for i, j in np.ndindex(len(xs) - 1, len(zs) - 1):
        x, z = xs[i:i + 2].mean(), zs[j:j + 2].mean()
        if min(np.hypot(x - eye, z - HEIGHT) for eye in EYES) < 0.018:
            continue
        a, b, c, d = corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)
        faces += [(a, b, c), (a, c, d)]
    skin = list(grid.values())
    for eye in EYES:
        for depth, radius, count in ((0.012, 0.015, 16), (-0.004, 0.006, 12)):
            rim_y = 0.0 if depth > 0 else depth
            centre = add(eye, depth, HEIGHT)
            angle = 2 * np.pi * np.arange(count) / count
            rim = [add(eye + radius * np.cos(t), rim_y, HEIGHT + radius * np.sin(t)) for t in angle]
            faces += [(centre, rim[k], rim[(k + 1) % count]) for k in range(count)]
            if depth > 0:                                                 # 白目の輪は、近い肌の頂点と辺でつながる
                links += [(k, min(skin, key=lambda s: np.linalg.norm(np.subtract(points[s], points[k])))) for k in rim]
    faces = np.array(faces, dtype=np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], np.array(links)])
    return {"co": np.array(points, dtype=float), "tris": faces, "edges": np.unique(np.sort(edges, axis=1), axis=0)}


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "head.npz", **head())
    parameters = {"resolution": 0.0005, "section_pixel": 0.0002, "top_pixel": 0.001, "margin": 0.005, "front_y": 0.03, "window": WINDOW,
                  "eyes": {"find": {"x": [0.01, 0.068], "z": [1.28, 1.32], "front_y": 0.02}}}
    recipe = {"schema_version": "model3d-recipe/0.1", "name": "eye-check", "inputs": {"head": {"path": "head.npz"}},
              "steps": [{"id": "eyes", "operation": "check.eyes", "inputs": {"mesh": "$inputs.head"}, "parameters": parameters,
                         "outputs": {"report": "eyes.json", "front": "front.png", "parts": "parts.png"}}]}
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="新しい出力フォルダー")
    build(parser.parse_args().out)
