"""1 サイクル: 寸法の表から作り、設定画と同じ向きから描いて重ね、離れた所を測る。どのキャラでも、このまま使う。

    python cycle.py 表.json 新しい出力フォルダー

設定画の置き方と読み方は sheet.py、形と塗りの作り方は doll.py が持つ。出力は、重ねた絵（*_over.png）と、直す所の一覧（notes.json）。
一覧の行と量は、寸法の表と同じ単位（設定画の画素）。どこをどう直すかは、番号の付いた絵を見て決め、表を書き直して、もう一度まわす。
"""
import argparse
import json
from pathlib import Path

import doll
import numpy as np
import sheet
from model3d import executor
from model3d.io import ToolError
from model3d.mesh import Mesh
from PIL import Image

SIDES = {"front": "-Y", "left": "+X", "back": "+Y"}           # 設定画の向きと、カメラを置く側（前が -Y、キャラの左が +X）
FINE, FACE_FINE = 1.5, 3                                      # 設定画の 1 画素を何画素で描くか（全身、横顔）
GREEN = [0, 255, 0]                                           # 描く絵の背景。白い髪や服と見分けるため、キャラに無い色にする
DRAW = {"operation": "texture.render_view", "inputs": {"mesh": "$inputs.doll", "texture": "$inputs.colours"}}


def body():
    """全身を、設定画と同じ 3 つの向きから描き、重ねて測る工程。"""
    steps, high = [], sheet.SIZE[1]
    middle = (sheet.TOP + doll.FLOOR - high / 2) * doll.PX
    for view, side in SIDES.items():
        cx = sheet.CENTERS[view]
        steps += [
            {"id": f"draw_{view}", **DRAW, "outputs": {"image": f"{view}.png"},
             "parameters": {"view": {"from": side, "center": [0, middle], "span": high * doll.PX, "size": [round(sheet.WIDE * FINE), round(high * FINE)]},
                            "background": GREEN}},
            {"id": view, "operation": "check.sheet_match", "inputs": {"sheet": "$inputs.sheet", "render": f"$steps.draw_{view}.image"},
             "parameters": {"paper": sheet.PAPER, "at": {"center": [cx, high / 2], "height": high}, "rows": list(sheet.ROWS),
                            "guide_lines": sheet.GUIDES, "report_only": True,
                            "places": {name: [cx + left, sheet.TOP + top, cx + right, sheet.TOP + low] for name, (left, top, right, low) in sheet.PLACES.items()}},
             "outputs": {"report": f"{view}.json", "overlay": f"{view}_over.png"}}]
    return steps


def face():
    """頭を真横から描き、横顔の目印を測る工程。モデルの目や鼻は、設定画と同じ所にあるとは限らないので、描いた絵では、瞳を探す枠を四方へ 1 つぶん、
    輪郭を読む枠を絵の前の端まで広げる。"""
    forward, row = sheet.HEAD_AT
    span, ratio = sheet.HEAD_SIZE / sheet.HEAD_SCALE, FACE_FINE / sheet.HEAD_SCALE
    size, (left, top, right, low) = round(span * FACE_FINE), sheet.EYE_BOX
    wide = [2 * left - right, 2 * top - low, 2 * right - left, 2 * low - top]

    def profile(eye, box, scale, end):
        return {"eye": {"box": [min(max(round(v * scale), 0), end) for v in eye], "rule": sheet.IRIS}, "box": [round(v * scale) for v in box]}

    return [
        {"id": "draw_face", **DRAW, "outputs": {"image": "face.png"},
         "parameters": {"view": {"from": "+X", "center": [-forward * doll.PX, (doll.FLOOR - row) * doll.PX], "span": span * doll.PX, "size": [size, size]},
                        "background": GREEN}},
        {"id": "face", "operation": "check.face_profile", "inputs": {"sheet": "$inputs.head", "render": "$steps.draw_face.image"},
         "parameters": {"paper": sheet.PAPER, "facing": "left", "report_only": True, "sheet": profile(sheet.EYE_BOX, sheet.PROFILE_BOX, 1, sheet.HEAD_SIZE),
                        "render": profile(wide, [0, *sheet.PROFILE_BOX[1:]], ratio, size)},
         "outputs": {"report": "face.json", "overlay": "face_over.png"}}]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def write(folder, table):
    """表と、表から作った形・塗りを書く。"""
    folder.mkdir(parents=True)
    write_json(folder / "table.json", table)
    made = doll.build(table)
    parts = made.pop("parts")
    np.savez_compressed(folder / "doll.npz", **made, **{f"part_{name}": ids for name, ids in parts.items()})
    Mesh(made["vertices"], made["faces"].tolist(), made["uv"], name="doll", parts={name: ids.tolist() for name, ids in parts.items()}).save(folder / "doll.obj")
    Image.fromarray(doll.paint(table)).save(folder / "colours.png")


def run(path, tools=None):
    """レシピを動かし、工程 → 成果物の場所を返す。"""
    result = executor.run_recipe(path, path.parent / "model3d_runs", tools=tools)
    if result["status"] != "succeeded":
        raise ToolError(f"{path.name}: {result['error']}。記録: {result['run_dir']}")
    return {name: step["artifacts"] for name, step in result["steps"].items()}


def measure(folder, name, picture, steps):
    """folder に置いた設定画 picture・形・塗りで、工程を動かす。戻り: 工程 → 測った報告。見る絵は folder の直下に置く。"""
    write_json(folder / f"{name}_recipe.json", {"schema_version": "model3d-recipe/0.1", "name": name, "steps": steps, "inputs": {
        picture: {"path": f"{picture}.png"}, "doll": {"path": "doll.obj"}, "colours": {"path": "colours.png"}}})
    made = {step: files for step, files in run(folder / f"{name}_recipe.json").items() if "report" in files}
    for step, files in made.items():
        (folder / f"{step}_over.png").write_bytes(Path(files["overlay"]).read_bytes())
    return {step: json.loads(Path(files["report"]).read_text(encoding="utf-8")) for step, files in made.items()}


def notes(found):
    """直す所の一覧。outward は輪郭を外へ、forward は横顔を前へ動かす量（設定画の画素。負なら逆）。across は中心からの横の位置（左の図は、負が前）。"""
    rows = []
    for view in SIDES:
        for spot in found[view]["worst"]:
            sign = 1 if spot["outer"] == "sheet" else -1
            rows.append({"view": view, "row": round(spot["at"][1] - sheet.TOP, 1), "across": round(spot["at"][0] - sheet.CENTERS[view], 1),
                         "outward": round(sign * spot["distance_px"], 2)})
    if "face" in found:
        drawn = found["face"]["render"]
        for name, mark in found["face"]["landmarks"].items():
            row = sheet.HEAD_AT[1] - sheet.HEAD_SIZE / sheet.HEAD_SCALE / 2 + (drawn["eye_px"][1] + mark["render"][1] / drawn["units_per_px"]) / FACE_FINE
            if name != "menton":                                      # 顎の下の角は上下の目印なので、前後には使わない
                rows.append({"mark": name, "row": round(row, 1), "forward": round(-mark["forward"] / drawn["units_per_px"] / FACE_FINE, 2)})
    return rows


def summary(found):
    rows = {view: {"overlap": found[view]["overlap"], **{key: found[view]["distance"][key] for key in ("mean_percent", "max_percent")}} for view in SIDES}
    if "face" in found:
        rows["face_forward"] = {name: mark["forward"] for name, mark in found["face"]["landmarks"].items() if name != "menton"}
    return rows


def cycle(table, folder):
    """1 回まわす。戻り: まとめの数と、直す所の一覧。横顔が読めないとき（最初の粗い形では起きる）は、全身だけを測り、理由を face_not_read に書く。"""
    write(folder, table)
    sheet.draw_sheets(folder / "sheet.png", folder / "head.png")
    found, trouble = measure(folder, "body", "sheet", body()), {}
    try:
        found |= measure(folder, "face", "head", face())
    except ToolError as error:
        trouble = {"face_not_read": str(error)}
    result = {"summary": summary(found), "fix": notes(found), **trouble}
    write_json(folder / "notes.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", type=Path, help="寸法の表（JSON）")
    parser.add_argument("out", type=Path, help="新しい出力フォルダー")
    args = parser.parse_args()
    try:
        result = cycle(json.loads(args.table.read_text(encoding="utf-8-sig")), args.out.resolve())
    except (ToolError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result["summary"], ensure_ascii=False))
    for row in result["fix"]:
        print(json.dumps(row, ensure_ascii=False))
    if "face_not_read" in result:
        print("横顔は測れませんでした:", result["face_not_read"])


if __name__ == "__main__":
    main()
