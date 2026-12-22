"""VLM に動きを見せるための、続きのコマを 1 枚に並べた画像（設定の vlm.layout: "strip"）。

1 枚ずつの静止画では、動きの飛び・点滅・形の一瞬の変化は見えない。選んだコマの前後を gap_s 秒おきに並べ、左上から右下へ時刻の順に見せる。
返答の場所（box）は並べた画像の割合で来るので、どの区画（コマ）の、画のどこかに直してから取り込む。
"""
import numpy as np
from PIL import Image, ImageDraw

GAP = 4                    # 区画の間の幅（画素）
NOTE = {"ja": "この依頼の画像は、frame_id のコマの前後を時刻の順（左上から右へ、次の段へ）に並べたものです。各区画の左上にコマ番号があります。"
              "区画どうしを見比べて、動きの飛び・点滅・一瞬だけの形や衣装の変化も見てください。box は、異常が見える区画の中だけを、並べた画像全体の割合で囲んでください。",
        "en": "Each image is a contact strip: consecutive frames around frame_id in time order (left to right, then the next row), with frame numbers at the top left "
              "of each panel. Compare the panels to find jumps, flicker and momentary changes in shape or costume. "
              "Give box inside the one panel where the anomaly is visible, normalized to the whole strip image."}


def frames_for(item, clip, settings):
    """並べるコマの番号（検査した範囲の中。端では片側だけ増やす）。"""
    count = settings["strip_frames"]
    step = max(1, int(round(settings["strip_gap_s"] * clip["fps"]))) if clip["fps"] else 1
    first, last = clip["inspected"]
    start = item["frame"] - step * (count // 2)
    while start < first:
        start += step
    while start + step * (count - 1) >= last and start - step >= first:
        start -= step
    return [n for n in range(start, start + step * count, step) if n < last]


def columns(count, width, height):
    """並べた画像がいちばん正方形に近くなる列の数。"""
    def lean(cols):
        rows = -(-count // cols)
        return abs(np.log(cols * width / (rows * height)))
    return min(range(1, count + 1), key=lean)


def compose(images, max_side):
    """[(コマ番号, 画像)] → (並べた画像, [{"frame", "box"}])。box は並べた画像の割合。"""
    height, width = images[0][1].shape[:2]
    cols = columns(len(images), width, height)
    rows = -(-len(images) // cols)
    scale = min(1.0, (max_side - GAP * (cols - 1)) / (cols * width), (max_side - GAP * (rows - 1)) / (rows * height))
    w, h = max(1, int(width * scale)), max(1, int(height * scale))
    canvas = Image.new("RGB", (cols * w + GAP * (cols - 1), rows * h + GAP * (rows - 1)), (255, 255, 255))
    draw, panels = ImageDraw.Draw(canvas), []
    for index, (frame, image) in enumerate(images):
        x, y = (index % cols) * (w + GAP), (index // cols) * (h + GAP)
        canvas.paste(Image.fromarray(image).resize((w, h), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 3, y + 2), str(frame), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        panels.append({"frame": frame, "box": [round(v, 5) for v in (x / canvas.width, y / canvas.height, (x + w) / canvas.width, (y + h) / canvas.height)]})
    return canvas, panels


def locate(item, box):
    """返答の box → (コマ番号, その画の中の box)。box が無ければ選んだコマ。区画をまたぐ box は、いちばん重なる区画の中だけを使う。"""
    if not item.get("panels") or not box:
        return item["frame"], None if item.get("panels") else box
    best, share = None, 0.0
    for panel in item["panels"]:
        x0, y0, x1, y1 = panel["box"]
        cut = [max(box[0], x0), max(box[1], y0), min(box[2], x1), min(box[3], y1)]
        area = max(0.0, cut[2] - cut[0]) * max(0.0, cut[3] - cut[1])
        if area > share:
            best, share = (panel["frame"], [round(v, 4) for v in ((cut[0] - x0) / (x1 - x0), (cut[1] - y0) / (y1 - y0), (cut[2] - x0) / (x1 - x0), (cut[3] - y0) / (y1 - y0))]), area
    return best or (item["frame"], None)
