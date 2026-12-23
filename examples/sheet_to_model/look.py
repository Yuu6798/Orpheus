"""直し終えた人形に、輪郭の線・影・塗りを付けて描く（Blender 5.2 が要る）。demo.py の --blender から呼ばれる。"""
import json
import math
from pathlib import Path

import doll
from PIL import Image

SIZE, LENS = (400, 600), 85.0                    # 1 枚の大きさ（画素）と、レンズ（mm。受光の縦 36 mm）
VIEWS = {"front": (0, 0.62, 3.3), "quarter": (35, 0.62, 3.3), "side": (90, 0.62, 3.3), "back": (180, 0.62, 3.3), "face": (28, 1.02, 1.15)}
SHADE = {"hair": [0.52, 0.42, 0.56], "cloth": [0.55, 0.50, 0.68]}      # 影の所に掛ける色（線形）。絵の色が、光の所の色になる


def cameras():
    """体のまわりを回る透視のカメラ。値は、横の角度（度。正でキャラの左）・狙う高さ（m）・離れ（m）。"""
    rows = []
    for k, (yaw, high, far) in enumerate(VIEWS.values(), 1):
        a = math.radians(yaw)
        right, up, away = (math.cos(a), math.sin(a), 0.0), (0.0, 0.0, 1.0), (math.sin(a), -math.cos(a), 0.0)
        place = (away[0] * far, away[1] * far, high)
        rows.append({"T": k, "f": k, "matrix": [[right[i], up[i], away[i], place[i]] for i in range(3)] + [[0, 0, 0, 1]],
                     "focal_px": LENS / 36 * SIZE[1], "principal_px": [SIZE[0] / 2, SIZE[1] / 2], "lens_mm": LENS})
    return {"schema_version": "model3d-cameras/0.1", "unit": "m", "resolution": list(SIZE), "fps": 24, "sensor_height_mm": 36.0, "frames": rows}


def look(folder, blender, out, run):
    """folder の doll.npz と colours.png から描き、正面・斜め・横・後ろ・顔を並べた絵を out に書く。run は、レシピを動かす関数。"""
    Image.fromarray(doll.gold()).save(folder / "gold.png")
    (folder / "to_blend.py").write_bytes(Path(__file__).with_name("to_blend.py").read_bytes())
    (folder / "cameras.json").write_text(json.dumps(cameras()), encoding="utf-8", newline="\n")
    lined = ["head", "hair", "bangs", "neck", "dress", "clasp"]
    steps = [
        {"id": "scene", "operation": "blender.run_script",
         "inputs": {"script": "$inputs.script", "made": "$inputs.made", "colours": "$inputs.colours", "gold": "$inputs.gold"},
         "parameters": {"script": "to_blend.py", "args": ["{made}", "{colours}", "{gold}", "{blend}"]}, "outputs": {"blend": "doll.blend"}},
        # 線は塗りより先に付ける（線の色を、元の材質の絵から作るため）。太さは部品ごとの mm と、頂点ごとの割合（毛先は細く）
        {"id": "line", "operation": "look.toon", "inputs": {"blend": "$steps.scene.blend"},
         "parameters": {"meshes": [], "outline": {"meshes": lined, "widths": {"head": 1.6, "neck": 1.6, "hair": 2.2, "bangs": 1.8, "dress": 2.4, "clasp": 1.6},
                                                  "width_attribute": "line"}}, "outputs": {"blend": "line.blend", "report": "line.json"}},
        # 絵の色はそのまま出し、影の所だけを暗くする。光は部品の組ごとに置き、顔には前髪の影だけを落とす
        {"id": "look", "operation": "look.lit", "inputs": {"blend": "$steps.line.blend"},
         "parameters": {"meshes": [*lined, "brow"], "skin": {"skin": {"light": "face_sun"}}, "matcap": ["gold"], "unlit": {"brow": 1},
                        "painted": {"hair": {"shade": SHADE["hair"], "shadow_only": "hair_sun"}, "cloth": {"shade": SHADE["cloth"]}},
                        "shadow_lights": {"face_sun": {"from": [-12, 38], "receivers": ["head", "neck"], "blockers": ["bangs", "head"], "angle_deg": 1.5},
                                          "hair_sun": {"from": [-20, 48], "receivers": ["hair", "bangs"]},
                                          "body_sun": {"from": [-28, 42], "receivers": ["dress"]}},
                        "over": {"brow": {"alpha": 0.55}}}, "outputs": {"blend": "look.blend", "report": "look.json"}},
        {"id": "show", "operation": "render.show", "inputs": {"blend": "$steps.look.blend", "cameras": "$inputs.cameras"},
         "parameters": {"samples": 16, "resolution": list(SIZE), "cuts": list(range(2, len(VIEWS) + 1)), "shadow": {"pool_size": 512}, "world": [0.72, 0.74, 0.78]},
         "outputs": {"frames": "frames.json", "report": "show.json"}}]
    path = folder / "look_recipe.json"
    path.write_text(json.dumps({"schema_version": "model3d-recipe/0.1", "name": "look", "steps": steps, "inputs": {
        "script": {"path": "to_blend.py"}, "made": {"path": "doll.npz"}, "colours": {"path": "colours.png"}, "gold": {"path": "gold.png"},
        "cameras": {"path": "cameras.json"}}}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    frames = sorted((Path(run(path, {"blender": str(blender)})["show"]["report"]).parent / "frames").glob("*.png"))
    board = Image.new("RGB", (SIZE[0] * len(frames), SIZE[1]))
    for k, frame in enumerate(frames):
        board.paste(Image.open(frame).convert("RGB"), (SIZE[0] * k, 0))
    board.save(out)
