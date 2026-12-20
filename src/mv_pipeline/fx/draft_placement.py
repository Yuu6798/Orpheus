"""Opt-in placement from protected pixels and sampled contrast, without scene recognition."""

import math
import os
from bisect import bisect_right
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..io import PipelineError, atomic_json
from ..validate import require
from .draft_captions import _ink_color, _panel, _shade, effective_avoid_boxes, positions, typesetter
from .draft_input import PAIR_RIGHT, PAIRS, _image_size, _layout, _seconds, camera_matrix, check_placement
from .draft_input import POSITIONS as HORIZONTAL
from .draft_map import options
from .draft_pages import POSITIONS

LAYOUT = "auto-layout.json"
REPORT = "placement.json"
CORNERS = HORIZONTAL[2:]
ORDER = (*POSITIONS, *CORNERS, *PAIRS)

# W3C relative luminance. Linearize each pixel before averaging the caption region.
_SRGB = np.arange(256) / 255
_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4)


def _luminance(rgb):
    return sum(c * _LINEAR[rgb[..., i]].mean() for i, c in enumerate((0.2126, 0.7152, 0.0722)))


def _contrast(rgb, fg, threshold):
    # Per-channel counts are exact up to the largest allowed plate (4096²).
    # Avoid materializing three dense float64 arrays for every rectangle.
    if rgb.size >= 3 * 16384:
        bg = sum(
            c * (cv2.calcHist([rgb], [i], None, [256], [0, 256]).ravel() @ _LINEAR)
            for i, c in enumerate((0.2126, 0.7152, 0.0722))
        ) / (rgb.shape[0] * rgb.shape[1])
        ratio = float((max(fg, bg) + 0.05) / (min(fg, bg) + 0.05))
        if abs(ratio - threshold) > 1e-10:
            return ratio
    # Preserve the decision at a floating-point tie with the original pixel sum.
    bg = float(_luminance(rgb))
    return (max(fg, bg) + 0.05) / (min(fg, bg) + 0.05)


def _alpha(path):
    from .draft_media import is_video

    if is_video(path):
        return None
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
        if a >= split and cut.move == "hold" and getattr(cut, "kind", "image") != "video":
            yield a
        else:
            yield from sorted({a, (a + b - 1) // 2, b - 1})


def _intersections(plan, line):
    first = bisect_right(plan.cuts, line.start, key=lambda c: c.end)
    for i in range(first, len(plan.cuts)):
        if plan.cuts[i].start >= line.end:
            break
        yield i


def _available(stats, order, threshold):
    return [
        p
        for p in order
        if p in stats
        and stats[p]["max_overlap"] == 0
        and not stats[p]["swept_overlap"]
        and stats[p]["min_contrast"] >= threshold
    ]


def _panel_floor(line, motion):
    # A white source and the darkest ink in the entire sweep bound every measured frame.
    brightest = _panel(np.full((1, 1, 3), 255, np.uint8))
    ink = _shade(line) if motion == "flow" else _ink_color(line)
    return float((_luminance(ink) + 0.05) / (_luminance(brightest) + 0.05))


def _bounds(line, plan, glyph, regions, extended, *, allow_unavailable=False, pairs_only=False):
    extra = CORNERS if extended else ()
    if pairs_only:
        extra = PAIRS if len(line.text.split()) == 3 else PAIR_RIGHT
    elif line.style == "portrait" and len(line.text.split()) == 2:
        extra += PAIR_RIGHT
    choices = options(line, plan, glyph, extra, allow_unavailable=allow_unavailable,
                      horizontal_only=line.style == "third", pairs_only=pairs_only)
    boxes = {p: [rect] for p, rect in choices["boxes_px"].items()}
    w, h = plan.size
    boxes.update(choices.get("pair_boxes_px", {}))
    stats = {}
    for p, parts in boxes.items():
        if all(0 <= x < r <= w and 0 <= y < b <= h for x, y, r, b in parts):
            stats[p] = [
                regions.setdefault(
                    tuple(rect), {"box": rect, "max_overlap": 0.0, "min_contrast": 21.0, "swept_overlap": False}
                )
                for rect in parts
            ]
    return stats, choices["unavailable"]


def _combine(parts):
    if len(parts) == 1:
        return parts[0]
    return {
        "columns": parts,
        "max_overlap": max(c["max_overlap"] for c in parts),
        "min_contrast": min(c["min_contrast"] for c in parts),
        "swept_overlap": any(c["swept_overlap"] for c in parts),
    }


def _fallbacks(line, size):
    if len(line.text.splitlines()) != 1:
        return
    w, h = size
    phrases = len(line.text.split())
    if w >= h and phrases == 2:
        yield "third"
    # Squares already used the short edge for the regular size. On tall
    # frames try three phrases only after the regular and compact options fail.
    if (w == h and phrases == 2) or (w <= h and phrases == 3):
        yield "portrait"


def _measure(plan, line, cuts, glyph, alpha, background, threshold, rescue):
    from .draft import _anchor

    fit = cuts is not None and rescue in ("fit", "fit-panel") and plan.size[1] > plan.size[0]
    regions: dict[tuple, dict] = {}
    trials = {}
    preview = None
    if cuts is not None:
        trials[None] = _bounds(line, plan, glyph, regions, bool(rescue), allow_unavailable=fit)
    # Save the ordinary glyph before measuring the smaller alternatives evicts
    # it from the typesetter's two-orientation cache.
    ordinary = glyph(line) if not fit or "bottom" in trials[None][0] else None
    if fit:
        compact = replace(line, style="portrait")
        trials["portrait"] = _bounds(compact, plan, glyph, regions, True, allow_unavailable=True)
    if ordinary is None:
        # Long lines that only fit rotated or smaller still need a reviewable
        # preview if none of those alternatives pass the protection checks.
        for style, (stats, _) in trials.items():
            if stats:
                preview = {"placement": next(iter(stats)), "style": style}
                break
        if preview is None:
            raise PipelineError(f"{line.id} の字幕が画面に収まりません。改行するか歌詞を分けてください")
        anchors = [_anchor(preview["placement"])]
    else:
        anchors = [_anchor(v["placement"]) for _, v in positions(line, ordinary, plan)]
    base = {"id": line.id, "first": anchors[0], "last": anchors[-1]}
    if cuts is None:
        return {**base, "status": "manual"}
    samples, missing, where = _inspect(plan, line, cuts, regions, alpha, background, threshold)
    result = _select(base, trials, samples, missing, threshold, rescue, line, plan.motion)
    # Do not re-rank a placement that already passes or re-read a cut with no geometry.
    if result["status"] == "review" and not missing and rescue in ("fit", "fit-panel"):
        for style in _fallbacks(line, plan.size):
            narrow = {}
            extra, unavailable = _bounds(replace(line, style=style), plan, glyph, narrow, True,
                                         allow_unavailable=True, pairs_only=style == "portrait")
            previous, failures = trials.get(style, ({}, []))
            trials[style] = ({**previous, **extra}, [*failures, *unavailable])
            if narrow:
                _, extra_missing, extra_where = _inspect(plan, line, cuts, narrow, alpha, background, threshold)
                regions.update(narrow)
                missing.update(extra_missing)
                where.update(extra_where)
            result = _select(base, trials, samples, missing, threshold, rescue, line, plan.motion)
            if result["status"] == "selected" or missing:
                break
    if result["status"] == "review":
        if preview:
            result["preview"] = preview
        for rect, causes in where.items():
            regions[rect]["review_at"] = causes
    return result


def _inspect(plan, line, cuts, regions, alpha, background, threshold):
    from .draft import _camera

    w, h = plan.size
    # Keep the worst sample for each distinct box, even across repeated
    # frames of a long line. Only unresolved lines need these diagnostics.
    where: dict[tuple, dict] = {}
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
                for rect, row in regions.items():
                    if not row["swept_overlap"] and _sweep(mask, plan.size, item, start, end, row["box"]):
                        row["swept_overlap"] = True
                        where.setdefault(rect, {})["sweep"] = {"cut": cut.id, "source": item.id}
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
            for rect, region in regions.items():
                x, y, r, b = rect
                patch = occupied[y:b, x:r]
                ratio = _contrast(pixels[y:b, x:r], fg, threshold)
                overlap = np.count_nonzero(patch) / patch.size
                if ratio < region["min_contrast"]:
                    region["min_contrast"] = ratio
                    if ratio < threshold:
                        where.setdefault(rect, {})["contrast"] = {"cut": cut.id, "frame": frame}
                if overlap > region["max_overlap"]:
                    region["max_overlap"] = overlap
                    where.setdefault(rect, {})["overlap"] = {"cut": cut.id, "frame": frame}
    return samples, missing, where


def _add_panel(row, floor):
    style = row.get("style")
    row.update(style=f"{style}-panel" if style else "panel", panel_contrast_floor=floor)


def _select(base, trials, samples, missing, threshold, rescue, line, motion):
    measured = {style: {p: _combine(cols) for p, cols in bounds.items()} for style, (bounds, _) in trials.items()}
    result = {
        **base,
        "samples": samples,
        "missing": sorted(missing),
        "candidates": measured[None],
        "unavailable": trials[None][1],
    }
    if not missing:
        floors = [None]
        if rescue in ("panel", "fit-panel"):
            floor = _panel_floor(line, motion)
            if floor >= threshold:
                floors.append(floor)
        for panel in floors:
            for style, stats in measured.items():
                for order in (POSITIONS, CORNERS, PAIRS):
                    eligible = _available(stats, order, threshold if panel is None else 1)
                    if not eligible:
                        continue
                    if style:
                        result.update(style=style, standard_candidates=measured[None],
                                      candidates=stats, unavailable=trials[style][1])
                    if panel is not None:
                        _add_panel(result, panel)
                    return dict(result, eligible=eligible, placement=eligible[0], status="selected", reason=None)
    for style in ("portrait", "third"):
        if style in measured:
            result[f"{style}_candidates"] = measured[style]
            if trials[style][1]:
                result[f"{style}_unavailable"] = trials[style][1]
    return dict(result, eligible=[], status="review", placement=None,
                reason="missing_geometry" if missing else "no_candidate")


def _estimate_missing(plan):
    """Fill empty protection with automatic estimates. Human boxes stay untouched."""
    from .draft_media import MediaBank
    from .draft_protect import estimate_cut

    estimates = {cut.id: cut.estimate_record() for cut in plan.cuts if cut.estimated_boxes}
    cuts = []
    bank = MediaBank(plan)
    try:
        for cut in plan.cuts:
            bank.retain({cut.image})
            if cut.avoid or cut.source_avoid or _alpha(cut.image) is not None:
                cuts.append(cut)
                continue
            samples = [cut.start]
            if cut.end - cut.start > 2:
                samples.extend(((cut.start + cut.end - 1) // 2, cut.end - 1))
            elif cut.end - cut.start > 1:
                samples.append(cut.end - 1)
            frames = [bank.frame(cut, index) for index in dict.fromkeys(samples)]
            report = estimate_cut(frames)
            if report["boxes"]:
                boxes = tuple(tuple(box) for box in report["boxes"])
                cut = replace(cut, source_avoid=boxes, estimated_boxes=boxes,
                              source_size=cut.source_size if cut.source_size != (0, 0) else (frames[0].shape[1], frames[0].shape[0]))
                estimates[cut.id] = {
                    **report,
                    "boxes": [list(box) for box in boxes],
                    "frames": list(dict.fromkeys(samples)),
                    "origin": "automatic_estimate",
                }
            cuts.append(cut)
    finally:
        bank.close()
    return replace(plan, cuts=cuts), estimates


def _rows(plan, threshold, rescue):
    """Overlap decoding with measurement, keeping font, mask and motion caches sequential."""
    from .draft import _background_at
    from .draft_media import MediaBank

    glyph = typesetter(plan)
    alpha = lru_cache(maxsize=2)(_alpha)
    work, order = [], []
    for line in plan.lines:
        indices = list(_intersections(plan, line))
        if line.placement or any(plan.cuts[i].placement for i in indices):
            work.append((line, None))
            continue
        work.append((line, indices))
        for i in indices:
            if not order or plan.cuts[i].image != plan.cuts[order[-1]].image:
                order.append(i)

    # Bound outstanding decodes. A screen-space protection box does not imply a
    # known image size, so inspect its header before launching workers.
    workers = min(3, os.cpu_count() or 1, len(order))
    if any(plan.cuts[i].kind == "video" for i in order):
        workers = 0
    if workers > 1:
        for i in order:
            item = plan.cuts[i]
            size = item.source_size
            if size == (0, 0) and item.avoid:
                size = _image_size(item.image, item.id, oriented=False)
            if not 0 < math.prod(size) <= 2048**2:
                workers = 0
                break
    bank = MediaBank(plan)
    try:
        def background(i, frame):
            return _background_at(plan, i, frame, bank)

        return [_measure(plan, line, cuts, glyph, alpha, background, threshold, rescue) for line, cuts in work]
    finally:
        bank.close()


def _join(rows):
    """Minimize reported direction changes, then exact moves, then candidate rank."""
    from .draft import _anchor

    # The layout review groups horizontal corners with the same top or bottom edge.
    anchors = {p: _anchor(p) for p in ORDER}
    previous = {None: (0, 0, 0)}
    links = []
    for row in rows:
        choices = [(p, p) for p in row.get("eligible", [])] or [(row["first"], row["last"])]
        current, back = {}, {}
        for start, end in choices:
            step, prior = min(
                (
                    ((
                        changes + int(key is not None and anchors[key] != anchors[start]),
                        moves + int(key is not None and key != start),
                        rank + ORDER.index(start),
                    ), key)
                    for key, (changes, moves, rank) in previous.items()
                ),
                key=lambda item: item[0],
            )
            current[end] = step
            back[end] = prior
        links.append(back)
        previous = current
    key = min(previous, key=lambda k: previous[k])
    for row, back in zip(reversed(rows), reversed(links), strict=True):
        if row["status"] == "selected":
            row["placement"] = key
        key = back[key]


def _unify_panels(plan, rows, threshold, gap_s):
    """Spread only the backing, never the placement or the glyph geometry."""
    stats = {"groups": 0, "added": 0, "unlabelled": 0, "low_contrast": 0}
    max_gap = None if gap_s is None else _seconds(gap_s, "--panel-gap-s") * plan.fps

    run = []

    def finish():
        source = next((row["id"] for row, _ in run if "panel_contrast_floor" in row), None)
        if source is not None:
            extra = [item for item in run if "panel_contrast_floor" not in item[0]]
            if extra:
                stats["groups"] += 1
                stats["added"] += len(extra)
                for row, floor in extra:
                    _add_panel(row, floor)
                    row["panel_from"] = source
        run.clear()

    previous = None
    for line, row in zip(plan.lines, rows, strict=True):
        if previous is not None:
            gap = line.start - previous.end
            if line.section != previous.section or (max_gap is not None and gap > max_gap):
                finish()
        previous = line
        if row["status"] != "selected":
            finish()
            continue
        if max_gap is None and not line.section:
            row["panel_skip"] = "unlabelled"
        else:
            floor = _panel_floor(line, plan.motion)
            if floor >= threshold:
                run.append((row, floor))
                continue
            row["panel_skip"] = "low_contrast"
        stats[row["panel_skip"]] += 1
        finish()
    finish()
    if gap_s is None:
        return {"mode": "section", **stats}
    return {"mode": "gap", "gap_s": gap_s, **stats}


def apply(plan, out, *, layout=None, threshold=4.5, rescue=None, panel_section=False, panel_gap_s=None):
    """Write an ordinary editable --layout; do not override a line or cut chosen by the author."""
    require(type(threshold) in (float, int) and 1 <= threshold <= 21, "コントラスト比は 1〜21 で指定してください")
    check_placement(True, threshold, rescue, panel_section, panel_gap_s)
    plan, estimates = _estimate_missing(plan)
    rows = _rows(plan, threshold, rescue)
    _join(rows)
    grouping = {}
    if panel_section or panel_gap_s is not None:
        grouping["panel_grouping"] = _unify_panels(plan, rows, threshold, panel_gap_s)
    lines = []
    for line, row in zip(plan.lines, rows, strict=True):
        if row["status"] == "selected":
            line = replace(line, placement=row["placement"], style=row.get("style"))
        elif "preview" in row:
            line = replace(line, **row["preview"])
        lines.append(line)
    cuts, _, avoid, source, _, _ = _layout(layout)
    source = dict(source)
    for cut_id, report in estimates.items():
        if not source.get(cut_id):
            source[cut_id] = report["boxes"]
    pos = {line.id: line.placement for line in lines if line.placement}
    data = {"line_placements": pos, "placements": cuts, "avoid": avoid, "source_avoid": source}
    if estimates:
        data["estimated_source_avoid"] = {cut.id: cut.estimate_record() for cut in plan.cuts if cut.estimated_boxes}
    styles = {line.id: line.style for line in lines if line.style}
    if styles:
        data["line_styles"] = styles
    atomic_json(out / LAYOUT, data)
    counts = {key: sum(r["status"] == key for r in rows) for key in ("selected", "manual", "review")}
    extra = {"rescue": rescue} if rescue else {}
    if estimates:
        extra["estimated_source_avoid"] = estimates
        extra["estimated_source_avoid_note"] = (
            "自動推定の保護枠です。人の確認前の推定であり、手で確定した枠とは区別します。"
        )
    atomic_json(out / REPORT, {
        "threshold": threshold, "counts": counts, "order": list(ORDER if rescue else POSITIONS),
        "lines": rows, **extra, **grouping,
    })
    review_ids = [r["id"] for r in rows if r["status"] == "review"]
    summary = {"layout": LAYOUT, "report": REPORT, **counts, "review_ids": review_ids[:36], **grouping}
    if estimates:
        summary["estimated_cuts"] = sorted(estimates)
        summary["estimated_source_avoid"] = estimates
    return replace(plan, lines=lines), summary
