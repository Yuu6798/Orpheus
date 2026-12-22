"""`mv inspect check --segmenter` から rembg（別に入れる切り抜きの道具）を呼ぶ見本。Orpheus の依存には含めない。

rembg を入れた別の Python で動かす。コマは外へ送らないが、**初めて使うモデルは rembg が自分でダウンロードする**ので、先に手元で済ませておく。
モデルの利用条件はモデルごとに違う（使う前に各モデルの配布元で確かめる）。

    python scripts/segment_rembg.py --request REQ --output DIR [--model isnet-anime]

設定（--segmenter に渡す JSON）の例:
    {"tool": "rembg", "version": "<入れた版>", "sends_data": false, "timeout_s": 3600,
     "argv": ["/abs/rembg-venv/python", "/abs/Orpheus/scripts/segment_rembg.py", "--request", "{request}", "--output", "{output}"]}

既定の isnet-anime はアニメ調の人物向け。実写の人物なら u2net_human_seg など。前後のコマは見ないので、コマごとの縁の揺れは残る。
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="isnet-anime")
    args = parser.parse_args(argv)
    try:
        from PIL import Image
        from rembg import new_session, remove
    except ImportError as error:
        print(f"rembg がこの Python に入っていません（{error}）。別の環境に入れ、設定の argv[0] をその Python にしてください", file=sys.stderr)
        return 2
    request = json.loads(args.request.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    session = new_session(args.model)
    for number, item in enumerate(request["frames"], 1):
        with Image.open(args.request.parent / item["file"]) as image:
            mask = remove(image.convert("RGB"), session=session, only_mask=True)
        mask.convert("L").save(args.output / item["mask"])
        if number % 25 == 0:
            print(f"[segment] {number}/{len(request['frames'])}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
