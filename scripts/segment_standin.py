"""`mv inspect check --segmenter` の代役（テストと手元の確かめ用）。モデルを使わず、ネットワークにも出ない。

依頼（request.json。inspect-mask-request/0.1）のコマごとに、指定した色から遠い画素を人物（白）とした PNG を書く。Pillow と NumPy だけで動く。

    python scripts/segment_standin.py --request REQ --output DIR [--background R,G,B] [--distance 90] [--drop N]

- --background: 背景とみなす色（省けば、コマの縁の色の中央値）。模様のある背景は切り抜けない。
- --drop: N 枚目（0 から）のマスクを書かない（足りないマスクの扱いの確かめ）。

設定（--segmenter に渡す JSON）の例:
    {"tool": "segment-standin", "version": "0.1", "sends_data": false,
     "argv": ["/abs/python", "/abs/Orpheus/scripts/segment_standin.py", "--request", "{request}", "--output", "{output}"]}
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--background")
    parser.add_argument("--distance", type=float, default=90.0)
    parser.add_argument("--drop", type=int)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    for number, item in enumerate(request["frames"]):
        if number == args.drop:
            continue
        with Image.open(args.request.parent / item["file"]) as image:
            rgb = np.asarray(image.convert("RGB"), np.float32)
        edge = np.concatenate([rgb[:2].reshape(-1, 3), rgb[-2:].reshape(-1, 3), rgb[:, :2].reshape(-1, 3), rgb[:, -2:].reshape(-1, 3)])
        color = np.array([float(v) for v in args.background.split(",")]) if args.background else np.median(edge, axis=0)
        person = np.linalg.norm(rgb - color, axis=2) > args.distance
        Image.fromarray(person.astype(np.uint8) * 255).save(args.output / item["mask"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
