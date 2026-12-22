"""`mv inspect repair --program` の代役（テストと手元の確かめ用）。モデルを使わず、ネットワークにも出ない。Pillow だけで動く。

依頼（request.json。inspect-repair-request/0.1）の前後のコマ（before・after）を混ぜて、区間の枚数だけ PNG を書く。動きは作らないので、制作には使わない。
本物の補間や生成のプログラムも、同じ依頼を読み、同じ枚数の PNG の連番（か 1 本の動画）を {output} のフォルダーに書けばよい。

    python scripts/repair_standin.py --request REQ --output DIR [--ends]

設定（--program に渡す JSON）の例:
    {"tool": "repair-standin", "version": "0.1", "sends_data": false,
     "argv": ["/abs/python", "/abs/Orpheus/scripts/repair_standin.py", "--request", "{request}", "--output", "{output}"]}
"""
import argparse
import json
from pathlib import Path

from PIL import Image


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ends", action="store_true", help="始点と終点のコマも書く（始点と終点を含めて返す生成器の形の確かめ。前後の両方があるときだけ）")
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    first, last = request["before"] or request["after"], request["after"] or request["before"]
    if first is None:
        parser.error("前後のコマがどちらもありません")
    images = [Image.open(args.request.parent / name).convert("RGB") for name in (first, last)]
    count = request["count"]
    steps = range(count + 2) if args.ends else range(1, count + 1)
    for number, step in enumerate(steps):
        Image.blend(*images, step / (count + 1)).save(args.output / f"{number:04d}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
