"""Automatic person/face protection boxes. Estimates only; never a human confirmation."""
from __future__ import annotations

import cv2
import numpy as np

# Conservative padding so a caption is less likely to sit on hair or shoulders.
_PAD = 0.04
_MIN_AREA = 0.015
_MAX_AREA = 0.72


def _clip_box(left, top, right, bottom):
    left, top = max(0.0, float(left)), max(0.0, float(top))
    right, bottom = min(1.0, float(right)), min(1.0, float(bottom))
    if right - left < 0.02 or bottom - top < 0.02:
        return None
    return (round(left, 6), round(top, 6), round(right, 6), round(bottom, 6))


def _pad_box(box, pad=_PAD):
    left, top, right, bottom = box
    return _clip_box(left - pad, top - pad, right + pad, bottom + pad)


def _components(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = mask.shape
    area = float(height * width)
    found = []
    for index in range(1, count):
        x, y, w, h, pixels = stats[index]
        ratio = pixels / area
        if ratio < _MIN_AREA or ratio > _MAX_AREA:
            continue
        found.append((ratio, (x / width, y / height, (x + w) / width, (y + h) / height)))
    found.sort(reverse=True)
    return [box for _, box in found]


def _skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)


def _subject_mask(rgb: np.ndarray) -> np.ndarray:
    """Fallback when skin is unreliable: keep the strongest central gradient blob."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    grad = cv2.magnitude(cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1))
    thresh = float(np.percentile(grad, 82))
    mask = np.where(grad >= max(thresh, 8.0), np.uint8(255), np.uint8(0))
    height, width = mask.shape
    yy, xx = np.ogrid[:height, :width]
    cy, cx = (height - 1) / 2, (width - 1) / 2
    center = ((yy - cy) / max(cy, 1)) ** 2 + ((xx - cx) / max(cx, 1)) ** 2 <= 0.92
    mask = np.where(center, mask, np.uint8(0))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def estimate_frame(rgb: np.ndarray) -> dict:
    """Return 0..1 boxes for one RGB plate. Empty when no stable blob is found."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8:
        return {"boxes": [], "method": None}
    skin_boxes = _components(_skin_mask(rgb))
    if skin_boxes:
        person = _pad_box(skin_boxes[0], 0.06)
        face_src = skin_boxes[0]
        face = _pad_box((
            face_src[0],
            face_src[1],
            face_src[2],
            face_src[1] + 0.45 * (face_src[3] - face_src[1]),
        ), 0.03)
        boxes = [box for box in (person, face) if box]
        return {"boxes": list(dict.fromkeys(boxes)), "method": "skin_blob"}
    subject = _components(_subject_mask(rgb))
    if subject:
        person = _pad_box(subject[0], 0.05)
        return {"boxes": [person] if person else [], "method": "center_gradient"}
    return {"boxes": [], "method": None}


def union_boxes(groups):
    boxes = [box for group in groups for box in group]
    if not boxes:
        return []
    left = min(b[0] for b in boxes)
    top = min(b[1] for b in boxes)
    right = max(b[2] for b in boxes)
    bottom = max(b[3] for b in boxes)
    merged = _clip_box(left, top, right, bottom)
    return [merged] if merged else []


def estimate_cut(frames: list[np.ndarray]) -> dict:
    """Sample one or more plates from a cut and union the automatic boxes."""
    reports = [estimate_frame(frame) for frame in frames]
    methods = [row["method"] for row in reports if row["method"]]
    boxes = union_boxes(row["boxes"] for row in reports)
    method = methods[0] if methods and all(m == methods[0] for m in methods) else (
        "mixed" if methods else None
    )
    return {
        "boxes": boxes,
        "method": method,
        "kind": "automatic_estimate",
        "confirmed": False,
        "samples": len(frames),
    }
