"""元解像度から切り出す証拠と、未実施の検査を人が見るためのシート。検出・合否は変更しない。

元のコマは一つずつ受け取り、証拠と anchors をすぐ書く。原寸画像を出来事の数だけ保持しない。
crop は最大長辺1280、全画面は640。小さな元の領域を拡大せず、元の画素数と縮小率を記録する。
"""
import hashlib
import math
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from .. import sheet
from ..io import atomic_image, atomic_json, sha256
from . import report, video

CROP_EDGE = 1280
FULL_EDGE = 640
MARGIN_SHARE = 0.10
MARGIN_MIN = 8
SAMPLE_COUNT = 6
MOTION_COUNT = 2


def bounded(image, edge):
    """長辺だけを上限に縮小する。小さい画像は元の画素のまま。"""
    height, width = image.shape[:2]
    scale = min(1.0, edge / max(width, height))
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    if size == (width, height):
        return image
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))


def sample_frames(found, fps):
    """実際に見た区間の等分6コマと、離れた動きの大きい2コマ。異常の判定ではない。"""
    selected = {}
    rate = fps or 1.0
    for _, index, _, _ in sheet.spaced_times(rate, found.count, count=SAMPLE_COUNT):
        selected.setdefault(found.frame(index), {"frame": found.frame(index), "reasons": []})["reasons"].append("spaced")
    candidates = [i for i, value in enumerate(found.flow) if math.isfinite(float(value)) and value > 0]
    candidates.sort(key=lambda i: (-float(found.flow[i]), i))
    peaks, separation = [], max(1, int(round(rate / 2)))
    for index in candidates:
        if any(abs(index - earlier) < separation for earlier in peaks):
            continue
        peaks.append(index)
        frame = found.frame(index)
        row = selected.setdefault(frame, {"frame": frame, "reasons": []})
        row["reasons"].append("motion_peak")
        row["flow_p95"] = float(found.flow[index])
        if len(peaks) == MOTION_COUNT:
            break
    return [selected[key] for key in sorted(selected)]


def crop_geometry(region, analysis_size, source_size):
    """解析画像の正規化 bbox → 解析画素 → 元画素。余白は各軸10%（最低8px）。"""
    aw, ah = analysis_size
    width, height = source_size
    valid = (isinstance(region, (list, tuple)) and len(region) == 4
             and all(isinstance(v, (float, int)) and math.isfinite(v) for v in region)
             and 0 <= region[0] < region[2] <= 1 and 0 <= region[1] < region[3] <= 1)
    normalized = list(region) if valid else [0.0, 0.0, 1.0, 1.0]
    analysis = [normalized[0] * aw, normalized[1] * ah, normalized[2] * aw, normalized[3] * ah]
    original = [analysis[0] * width / aw, analysis[1] * height / ah, analysis[2] * width / aw, analysis[3] * height / ah]
    mx, my = max(MARGIN_MIN, (original[2] - original[0]) * MARGIN_SHARE), max(MARGIN_MIN, (original[3] - original[1]) * MARGIN_SHARE)
    box = [max(0, math.floor(original[0] - mx)), max(0, math.floor(original[1] - my)),
           min(width, math.ceil(original[2] + mx)), min(height, math.ceil(original[3] + my))]
    return {"region_kind": "signal" if valid else "full_frame_no_region", "region_norm": normalized,
            "analysis_size": list(analysis_size), "analysis_box_px": analysis, "source_box_px": box,
            "margin_px": [mx, my]}


def _region(event, frame):
    """複合した信号の別の場所も切り落とさない。VLMの箱は指摘したコマにだけ用いる。"""
    regions = [s.get("region") for s in event["signals"] if s["check"] != "vlm" or s["peak"] == frame]
    if not event["signals"]:
        regions.append(event.get("region"))
    regions = [r for r in regions if r is not None and len(r) == 4]
    if not regions:
        return None
    return [min(r[0] for r in regions), min(r[1] for r in regions), max(r[2] for r in regions), max(r[3] for r in regions)]


def _image(out, relative, image):
    path = Path(out) / relative
    atomic_image(path, image)
    return {"path": relative, "sha256": sha256(path), "size": [image.shape[1], image.shape[0]]}


def _crop(out, clip, event, frame, image, full, source_hash):
    source_size = [image.shape[1], image.shape[0]]
    geometry = crop_geometry(_region(event, frame), clip["analysis_size"], source_size)
    x0, y0, x1, y1 = geometry["source_box_px"]
    original = image[y0:y1, x0:x1]
    cropped = bounded(original, CROP_EDGE)
    saved = _image(out, f"evidence/{event['id']}_f{frame:06d}_crop.png", cropped)
    saved.update(geometry, source_size=source_size, source_crop_size=[x1 - x0, y1 - y0],
                 source_pixels=(x1 - x0) * (y1 - y0), output_pixels=cropped.shape[0] * cropped.shape[1],
                 scale=[cropped.shape[1] / (x1 - x0), cropped.shape[0] / (y1 - y0)], upscaled=False)
    return {"frame": frame, "t": video.seconds(frame, clip["fps"], clip.get("times")) if clip["fps"] else None,
            "source_frame_sha256": source_hash, "full": full, "crop": saved}


def write(out, clips, events, plan, samples, skipped):
    """証拠・anchors・目視シートを書き、シートの一覧を返す。素材は読取りのみ。"""
    manual = []
    event_frames = report.still_frames(events)
    anchor_frames = report.anchor_frames(plan["segments"])
    for clip in clips:
        clip_events = [e for e in events if e["clip"] == clip["id"]]
        by_frame = {}
        for event in clip_events:
            event["evidence_frames"] = []
            for frame in report.still_frames([event])[clip["id"]]:
                if 0 <= frame < clip["frames_total"]:
                    by_frame.setdefault(frame, []).append(event)
        sample_rows = {row["frame"]: row for row in samples.get(clip["id"], [])}
        anchors = anchor_frames.get(clip["id"], set())
        wanted = event_frames.get(clip["id"], set()) | anchors | set(sample_rows)
        cells, records = [], []
        with closing(video.selected_frames(clip["path"], wanted, clip["info"], total=clip["frames_total"])) as frames:
            for frame, image in frames:
                if frame in anchors:
                    report.write_anchors(out, plan, {clip["id"]: {frame: image}})
                if frame not in by_frame and frame not in sample_rows:
                    continue
                small = bounded(image, FULL_EDGE)
                full = _image(out, f"evidence/{clip['id']}_f{frame:06d}_full.jpg", small)
                source_hash = hashlib.sha256(image.tobytes()).hexdigest()
                for event in by_frame.get(frame, []):
                    event["evidence_frames"].append(_crop(out, clip, event, frame, image, full, source_hash))
                if frame in sample_rows:
                    row = sample_rows[frame]
                    t = video.seconds(frame, clip["fps"], clip.get("times")) if clip["fps"] else None
                    label = f"f{frame} " + "+".join("S" if reason == "spaced" else "M" for reason in row["reasons"])
                    cells.append(sheet.cell(small, min(320, small.shape[1]), label, keep_picture=True))
                    records.append({**row, "t": t, "source_frame_sha256": source_hash, "full": full})
        if cells:
            image = sheet._grid(cells, min(4, len(cells)))
            saved = _image(out, f"manual/{clip['id']}.jpg", image)
            record = {"clip": clip["id"], "source": clip["rel"], "source_sha256": clip["sha256"],
                      "source_size": [clip["info"]["width"], clip["info"]["height"]], "analysis_size": clip["analysis_size"],
                      "inspected": clip["inspected"], "skipped": [s for s in skipped if s["clip"] == clip["id"]],
                      "frames": records, "sheet": saved, "purpose": "manual_review_only"}
            json_path = f"manual/{clip['id']}.json"
            atomic_json(Path(out) / json_path, record)
            manual.append({"clip": clip["id"], **saved, "record": json_path, "record_sha256": sha256(Path(out) / json_path),
                           "frames": len(records), "skipped": [s["check"] for s in record["skipped"]]})
    return manual
