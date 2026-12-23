"""設定画から人形を書き下ろす輪を、合成の設定画で通す例（docs/recipes/sheet-to-model.md）。

読み違えた表から始め、cycle.py で重ねて測り、離れた所を差の半分だけ直す、をくり返す。最後に、表のファイルだけから作り直した物が同じかを照らす。
実際の制作では、どこをどう直すかは、番号の付いた絵を見て決める。ここでは、その代わりに、決まった規則（revise）で表を直す。
--blender を付けると、直し終えた人形に、線・影・塗りを付けて描く。
"""
import argparse
import copy
import json
from pathlib import Path

import cycle
import doll
import numpy as np
import sheet
from model3d.io import ToolError
from PIL import Image

STEP, SPREAD, FACE_LIMIT = 0.5, 18.0, 0.7        # 1 回に直す割合、上下へなだらかにつなぐ幅（行）、横顔を 1 回に動かす上限（画素。目から顎の 2%）


def revise(table, fix):
    """離れた所を、差の半分だけ直した新しい表。その行でいちばん外に出ている部品を直し、周りの行へなだらかにつなぐ。"""
    new, moves = copy.deepcopy(table), {}
    for spot in fix:
        if spot.get("view") not in ("front", "left"):
            continue                                                   # 後ろの絵では直さない。ほかの向きの直しで崩れないかを見る
        row, across = spot["row"], spot["across"]
        key, side = ("half", 1) if spot["view"] == "front" else ("front", 1) if across < 0 else ("back", -1)
        reach = {part: side * float(doll.curve(row, table[part]["row"], table[part][key])) for part in ("hair", "dress")
                 if table[part]["row"][0] <= row <= table[part]["row"][-1] and not (key == "front" and part == "hair")}      # 顔の前は、横顔の目印で直す
        part = max(reach, key=lambda name: reach[name], default=None)
        # 外の輪郭の離れだけを直す（髪と服の間の細いすき間は、設定画では輪郭の線で埋まって見える）
        if part and np.sign(spot["outward"]) * (abs(across) - reach[part]) > -4:
            moves.setdefault((part, key), []).append((row, side * STEP * spot["outward"]))
    for (part, key), spots in moves.items():
        at, amount = np.array(spots).T
        rows = np.array(table[part]["row"])
        near = np.exp(-0.5 * ((rows - at[:, None]) / SPREAD) ** 2) * (rows > rows[0])
        new[part][key] = (np.array(table[part][key]) + amount @ near / np.maximum(near.sum(axis=0), 1)).round(4).tolist()
    at, amount = np.array(sorted((spot["row"], np.clip(STEP * spot["forward"], -FACE_LIMIT, FACE_LIMIT)) for spot in fix if "mark" in spot)).T
    move = np.interp(table["head"]["row"], [at[0] - 8, *at, at[-1] + 3], [0, *amount, 0])
    new["head"]["front"] = (np.array(table["head"]["front"]) + move).round(4).tolist()
    return new


def board(first, last, path):
    """[設定画 | 最初に重ねた絵 | 最後に重ねた絵] を、正面・左・横顔の順に並べる。輪郭は、設定画が青、人形が赤。"""
    cells, high = [], 560
    for name in ("front", "left", "face"):
        for k, source in enumerate((first, first, last)):              # overlay は [設定画 | 描いた絵 | 重ねた絵]
            image = Image.open(source / f"{name}_over.png").convert("RGB")
            wide = (image.width - 16) // 3
            cell = image.crop((0, 0, wide, image.height) if k == 0 else (image.width - wide, 0, image.width, image.height))
            cells.append(cell.resize((round(wide * high / image.height), high), Image.Resampling.LANCZOS))
    out, x = Image.new("RGB", (sum(cell.width for cell in cells), high)), 0
    for cell in cells:
        out.paste(cell, (x, 0))
        x += cell.width
    out.save(path)


def rebuilt_the_same(out, last):
    """最後の表のファイルだけから、もう一度作り、形と塗りが同じかを照らす。"""
    cycle.write(out / "again", json.loads((out / last / "table.json").read_text(encoding="utf-8")))
    kept = {"folder": last, "groups": {"表": ["table.json"], "形": ["doll.npz"], "塗り": ["colours.png"]}}
    cycle.write_json(out / "rebuild.json", {"schema_version": "model3d-recipe/0.1", "name": "rebuild", "inputs": {}, "steps": [
        {"id": "keep", "operation": "check.rebuild", "parameters": kept, "outputs": {"ledger": "ledger.json", "report": "keep.json"}},
        {"id": "again", "operation": "check.rebuild", "inputs": {"ledger": "$steps.keep.ledger"}, "parameters": {"folder": "again", "strict": True},
         "outputs": {"report": "again.json"}}]})
    return json.loads(Path(cycle.run(out / "rebuild.json")["again"]["report"]).read_text(encoding="utf-8"))["pass"]


def demo(out, cycles, blender=None):
    out.mkdir(parents=True, exist_ok=False)
    sheet.draw_sheets(out / "sheet.png", out / "head.png")
    table, log = sheet.first_reading(), []
    for k in range(cycles + 1):
        result = cycle.cycle(table, out / f"cycle{k}")
        if "face_not_read" in result:
            raise ToolError(f"人形の横顔が測れません: {result['face_not_read']}")
        log.append({"cycle": k, **result["summary"]})
        table = revise(table, result["fix"])
    board(out / "cycle0", out / f"cycle{cycles}", out / "cycles.png")
    result = {"cycles": log, "rebuilt_the_same": rebuilt_the_same(out, f"cycle{cycles}")}
    cycle.write_json(out / "cycles.json", result)
    if blender:
        import look
        look.look(out / f"cycle{cycles}", blender, out / "look.png", cycle.run)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="新しい出力フォルダー")
    parser.add_argument("--cycles", type=int, default=4, help="直す回数（既定 4）")
    parser.add_argument("--blender", type=Path, help="Blender 5.2 の実行ファイル。渡すと、線・影・塗りを付けて look.png を描く")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles は 1 以上にしてください")
    try:
        result = demo(args.out.resolve(), args.cycles, args.blender)
    except (ToolError, OSError) as error:
        parser.error(str(error))
    for row in (result["cycles"][0], result["cycles"][-1]):
        print(json.dumps(row, ensure_ascii=False))
    print(json.dumps({"rebuilt_the_same": result["rebuilt_the_same"], "pictures": [p.name for p in sorted(args.out.glob("*.png"))]}))


if __name__ == "__main__":
    main()
