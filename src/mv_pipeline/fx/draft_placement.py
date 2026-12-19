"""Opt-in placement from protected pixels and sampled contrast, without scene recognition."""

import math
import os
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

from ..io import PipelineError, atomic_json
from ..validate import require
from .draft_captions import _ink_color, effective_avoid_boxes, positions, typesetter
from .draft_input import _layout, camera_matrix
from .draft_map import options
from .draft_pages import POSITIONS

LAYOUT = "auto-layout.json"
REPORT = "placement.json"

# W3C relative luminance. Linearize each pixel before averaging the caption region.
_SRGB = np.arange(256) / 255
_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4)


def _luminance(rgb):
    return sum(c * _LINEAR[rgb[..., i]].mean() for i, c in enumerate((0.2126, 0.7152, 0.0722)))


def _alpha(path):
    try:
        with Image.open(path) as image:
            if "A" not in image.getbands() and "transparency" not in image.info:
                return None
            alpha = ImageOps.exif_transpose(image).convert("RGBA").getchannel("A")
            lo, hi = alpha.getextrema()
            if lo != 0 or not hi:
                return None  # A flat or fully opaque plate tells us nothing about foreground location.
            return np.where(np.asarray(alpha) > 0, np.uint8(255), np.uint8(0))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise PipelineError(f"前景アルファを読めません: {path}") from exc


def _sweep(mask, size, cut, p0, p1, box):
    """Inverse-map the whole caption rectangle through a linear pan/zoom, including bilinear taps."""
    x, y, r, b = box
    h, w = mask.shape
    a, ax, ay = camera_matrix((w, h), size, cut.move, p0)
    z, zx, zy = camera_matrix((w, h), size, cut.move, p1)
    left = math.floor(min((x - ax) / a, (x - zx) / z))
    top = math.floor(min((y - ay) / a, (y - zy) / z))
    right = math.ceil(max((r - 1 - ax) / a, (r - 1 - zx) / z))
    bottom = math.ceil(max((b - 1 - ay) / a, (b - 1 - zy) / z))
    return bool(mask[max(0, top) : bottom + 1, max(0, left) : right + 1].any())


def _samples(cut, line):
    start = max(cut.start, line.start)
    stop = min(cut.end, line.end)
    split = min(stop, max(start, cut.start + cut.fade))
    # Always test both sides of a blend and both ends of each visible cut.
    for a, b in ((start, split), (split, stop)):
        if b <= a:
            continue
        if a >= split and cut.move == "hold":
            yield a
        else:
            yield from sorted({a, (a + b - 1) // 2, b - 1})


def _intersections(plan, line):
    first = bisect_right(plan.cuts, line.start, key=lambda c: c.end)
    for i in range(first, len(plan.cuts)):
        if plan.cuts[i].start >= line.end:
            break
        yield i


def _measure(plan, line, cuts, glyph, alpha, background, threshold):
    from .draft import _anchor, _camera

    defaults = [_anchor(v["placement"]) for _, v in positions(line, glyph(line), plan)]
    base = {"id": line.id, "first": defaults[0], "last": defaults[-1]}
    if cuts is None:
        return {**base, "status": "manual"}
    choices = options(line, plan, glyph, ())
    w, h = plan.size
    stats: dict[str, dict] = {
        p: {"box": box, "max_overlap": 0.0, "min_contrast": 21.0, "swept_overlap": False}
        for p, box in choices["boxes_px"].items()
        if 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
    }
    fg = float(_luminance(_ink_color(line)))
    missing, samples = set(), []
    for i in cuts:
        cut = plan.cuts[i]
        prev = plan.cuts[i - 1] if cut.fade and line.start < cut.start + cut.fade else None
        # The outgoing frame is visible under a crossfade in both lyric motion modes.
        active, outgoing = effective_avoid_boxes(replace(plan, motion="flow"), i, line)
        length = max(1, cut.end - cut.start - 1)
        p0 = max(0, line.start - cut.start) / length
        p1 = (min(cut.end, line.end) - cut.start - 1) / length
        layers = [(cut, active, p0, p1)] + ([(prev, outgoing, 1.0, 1.0)] if prev else [])
        masks = []
        for item, boxes, start, end in layers:
            mask = alpha(item.image)
            if mask is None and not (item.avoid or item.source_avoid):
                missing.add(item.id)
            if mask is not None:
                for row in stats.values():
                    if _sweep(mask, plan.size, item, start, end, row["box"]):
                        row["swept_overlap"] = True
            rects = [
                (math.floor(x * w), math.floor(y * h), math.ceil(r * w), math.ceil(b * h)) for x, y, r, b in boxes
            ]
            masks.append((item, rects, mask))
        for frame in _samples(cut, line):
            pixels = background(i, frame)
            samples.append(frame)
            occupied = np.zeros((h, w), dtype=np.uint8)
            for item, rects, mask in masks:
                if item is not cut and frame >= cut.start + cut.fade:
                    continue
                for x, y, r, b in rects:
                    occupied[y:b, x:r] = 255
                if mask is not None:
                    progress = (frame - cut.start) / length if item is cut else 1.0
                    occupied |= _camera(mask, plan.size, item.move, progress)
            for row in stats.values():
                x, y, r, b = row["box"]
                region = occupied[y:b, x:r]
                bg = float(_luminance(pixels[y:b, x:r]))
                ratio = (max(fg, bg) + 0.05) / (min(fg, bg) + 0.05)
                row["min_contrast"] = min(row["min_contrast"], ratio)
                row["max_overlap"] = max(row["max_overlap"], np.count_nonzero(region) / region.size)
    eligible = [
        p
        for p in POSITIONS
        if p in stats
        and stats[p]["max_overlap"] == 0
        and not stats[p]["swept_overlap"]
        and stats[p]["min_contrast"] >= threshold
    ]
    chosen = eligible[0] if not missing and eligible else None
    return {
        **base,
        "eligible": eligible if not missing else [],
        "status": "selected" if chosen else "review",
        "placement": chosen,
        "samples": samples,
        "reason": "missing_geometry" if missing else None if chosen else "no_candidate",
        "missing": sorted(missing),
        "candidates": stats,
        "unavailable": choices["unavailable"],
    }


def _rows(plan, threshold):
    """Overlap decoding with measurement, keeping font, mask and motion caches sequential."""
    from .draft import _background_at, _plate

    glyph = typesetter(plan)
    alpha = lru_cache(maxsize=2)(_alpha)
    plates, work, order = {}, [], []
    for line in plan.lines:
        indices = list(_intersections(plan, line))
        if line.placement or any(plan.cuts[i].placement for i in indices):
            work.append((line, None))
            continue
        work.append((line, indices))
        for i in indices:
            if not order or plan.cuts[i].image != plan.cuts[order[-1]].image:
                order.append(i)

    # Source dimensions are already known for registered rectangles. Avoid
    # speculative decoding of unknown or large inputs, including unmarked art.
    workers = min(3, os.cpu_count() or 1, len(order))
    if any(not 0 < math.prod(plan.cuts[i].source_size) <= 2048**2 for i in order):
        workers = 0
    queue = iter(order)
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:

        def prime():
            i = next(queue, None)
            if pool is not None and i is not None:
                cut = plan.cuts[i]
                pending[i] = pool.submit(_plate, cut, plan.inputs[cut.image])

        for _ in range(workers):
            prime()

        def background(i, frame):
            if i in pending:
                plates[plan.cuts[i].image] = pending.pop(i).result()
                prime()
            return _background_at(plan, i, frame, plates)

        return [_measure(plan, line, cuts, glyph, alpha, background, threshold) for line, cuts in work]


def _join(rows):
    """Minimize position changes among strictly eligible options. Fixed rows keep both edges."""
    previous = {None: (0, 0)}
    links = []
    for row in rows:
        choices = [(p, p) for p in row.get("eligible", [])] or [(row["first"], row["last"])]
        current, back = {}, {}
        for start, end in choices:
            step, prior = min(
                (
                    ((changes + int(key is not None and key != start), rank), key)
                    for key, (changes, rank) in previous.items()
                ),
                key=lambda item: item[0],
            )
            current[end] = (step[0], step[1] + POSITIONS.index(start))
            back[end] = prior
        links.append(back)
        previous = current
    key = min(previous, key=lambda k: previous[k])
    for row, back in zip(reversed(rows), reversed(links), strict=True):
        if row["status"] == "selected":
            row["placement"] = key
        key = back[key]


def apply(plan, out, *, layout=None, threshold=4.5):
    """Write an ordinary editable --layout; do not override a line or cut chosen by the author."""
    require(type(threshold) in (float, int) and 1 <= threshold <= 21, "コントラスト比は 1〜21 で指定してください")
    rows = _rows(plan, threshold)
    _join(rows)
    chosen = {row["id"]: row["placement"] for row in rows if row["status"] == "selected"}
    lines = [replace(line, placement=chosen[line.id]) if line.id in chosen else line for line in plan.lines]
    cuts, _, avoid, source = _layout(layout)
    pos = {line.id: line.placement for line in lines if line.placement}
    data = {"line_placements": pos, "placements": cuts, "avoid": avoid, "source_avoid": source}
    atomic_json(out / LAYOUT, data)
    counts = {key: sum(r["status"] == key for r in rows) for key in ("selected", "manual", "review")}
    atomic_json(out / REPORT, {"threshold": threshold, "counts": counts, "order": list(POSITIONS), "lines": rows})
    review_ids = [r["id"] for r in rows if r["status"] == "review"]
    return replace(plan, lines=lines), {"layout": LAYOUT, "report": REPORT, **counts, "review_ids": review_ids[:36]}
