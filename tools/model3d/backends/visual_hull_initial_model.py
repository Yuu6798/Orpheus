"""何枚かの視点の輪郭から、升目を削って初期モデルを作る（視体積交差）。学習モデルも重みも使わない。numpy と Pillow だけで動く。

    python visual_hull_initial_model.py VIEWS.json OUT_DIR [--resolution 128] [--seed 0] [--threshold 0]

どの視点の輪郭からも出ない、いちばん大きい形になる。輪郭に出ないへこみ（目のくぼみなど）は作れず、正面と横だけなら断面は角ばる。
面は升目の階段なので、滑らかにするなら mesh.remesh の voxel で包み直す。色は、面をいちばんまっすぐ見ている視点の絵から取る。
座標は背の高さを 1 にした空間（上 +Z・正面 -Y）。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def carve(views, side, height, resolution):
    """視点ごとの輪郭 [(azimuth, RGBA)] を全部満たす升目 (X, Y, Z) の真偽と、升目の真ん中の座標（横、縦。背の高さ 1）。"""
    steps = (np.arange(resolution) + .5) / resolution
    level, plane = steps - .5, (steps - .5) * side / height
    keep = np.ones((resolution,) * 3, bool)
    x, y = np.meshgrid(plane, plane, indexing="ij")
    row = pixel_row(level, side, height)
    for azimuth, pixels in views:
        column = pixel_column(x, y, azimuth, side, height)
        inside = (column >= 0) & (column < side)
        solid = pixels[:, :, 3] >= 128
        keep &= solid[row][:, np.clip(column, 0, side - 1)].transpose(1, 2, 0) & inside[..., None]
    return keep, plane, level


def pixel_row(z, side, height):
    return np.clip(((.5 - z) * height + (side - height) / 2).astype(int), 0, side - 1)


def pixel_column(x, y, azimuth, side, height):
    turn = np.radians(azimuth)
    return np.floor((x * np.cos(turn) + y * np.sin(turn)) * height + side / 2).astype(int)


def surface(keep, plane, level):
    """升目の外側の四角形: 頂点・面（外向き）・面の向き。"""
    n = keep.shape[0]
    padded = np.pad(keep, 1)
    edges = [np.r_[c - (c[1] - c[0]) / 2, c[-1] + (c[1] - c[0]) / 2] for c in (plane, plane, level)]
    faces, normals = [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3            # u × v = axis の向き
        for sign in (1, -1):
            cells = np.argwhere(keep & ~np.roll(padded, -sign, axis)[1:-1, 1:-1, 1:-1])
            quad = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))[::sign]:
                corner = cells.copy()
                corner[:, axis] += sign > 0
                corner[:, u] += a
                corner[:, v] += b
                quad.append(corner @ [(n + 1) ** 2, n + 1, 1])
            faces.append(np.stack(quad, 1))
            normals.append(np.tile(np.eye(3)[axis] * sign, (len(cells), 1)))
    used, faces = np.unique(np.concatenate(faces), return_inverse=True)
    index = np.stack([used // (n + 1) ** 2, used // (n + 1) % (n + 1), used % (n + 1)], 1)
    return np.stack([edges[k][index[:, k]] for k in range(3)], 1), faces.reshape(-1, 4), np.concatenate(normals)


def paint(points, faces, normals, views, side, height):
    """頂点の色: 集まる面の向きの平均を、いちばんまっすぐ見ている視点の絵から取る（輪郭の外なら、同じ行のいちばん近い前景の色）。"""
    mean = np.zeros_like(points)
    for k in range(4):
        np.add.at(mean, faces[:, k], normals)
    facing = [(np.sin(np.radians(azimuth)), -np.cos(np.radians(azimuth)), 0) for azimuth, _ in views]
    best, color = (mean @ np.array(facing).T).argmax(1), np.zeros((len(points), 3))
    for k, (azimuth, pixels) in enumerate(views):
        mine = np.flatnonzero(best == k)
        solid = pixels[:, :, 3] >= 128
        rows = np.flatnonzero(solid.any(1))
        row = np.clip(pixel_row(points[mine, 2], side, height), rows[0], rows[-1])     # 上下の端の頂点は、輪郭のすぐ外の行に当たる
        row = rows[np.searchsorted(rows, row)]
        column = np.clip(pixel_column(points[mine, 0], points[mine, 1], azimuth, side, height), 0, side - 1)
        for r in np.unique(row):
            line, here = np.flatnonzero(solid[r]), row == r
            column[here] = line[np.abs(line[:, None] - column[here]).argmin(0)]
        color[mine] = pixels[row, column, :3] / 255
    return color


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("views", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.0, help="使わない（ほかの生成器と引数をそろえるため）")
    parser.add_argument("--seed", type=int, default=0, help="使わない（結果は乱数によらない）")
    args = parser.parse_args(argv)
    if not 8 <= args.resolution <= 320:
        print("resolution は 8〜320 にしてください", file=sys.stderr)
        return 2
    manifest = json.loads(args.views.read_text(encoding="utf-8"))
    views = [(row["azimuth"], np.asarray(Image.open(row["path"]).convert("RGBA"))) for row in manifest["views"]]
    side, height = manifest["side"], manifest["foreground_height"]
    keep, plane, level = carve(views, side, height, args.resolution)
    if not keep.any():
        print("どの視点の輪郭にも入る升目がありません（視点の向きか絵が食い違っています）", file=sys.stderr)
        return 3
    points, faces, normals = surface(keep, plane, level)
    color = paint(points, faces, normals, views, side, height)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    obj = args.out_dir / "initial_model.obj"
    lines = ["# visual hull from silhouettes (no neural network)"]
    lines.extend(f"v {x:.7g} {y:.7g} {z:.7g} {r:.4f} {g:.4f} {b:.4f}" for (x, y, z), (r, g, b) in zip(points.tolist(), color.tolist(), strict=True))
    lines.extend("f " + " ".join(str(i + 1) for i in face) for face in faces.tolist())
    obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = {"backend": "visual hull (no neural network)", "single_view_only": False, "views": [row["name"] for row in manifest["views"]],
              "resolution": args.resolution, "voxels": int(keep.sum()), "vertices": len(points), "faces": len(faces),
              "obj_sha256": hashlib.sha256(obj.read_bytes()).hexdigest()}
    (args.out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"obj": str(obj), "vertices": len(points), "faces": len(faces)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
