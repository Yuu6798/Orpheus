"""Reading a sheet by eye: a box of it enlarged under its own pixel numbers, the read lines drawn back over it, the
views brought to one size, and a render put beside the same box.

    python -m daedalus.craft.reading front.png eye.png 190 230 260 280 --zoom 12 --step 5
    python -m daedalus.craft.reading front.png check.png 190 230 260 280 --zoom 12 --lines read.json
    python -m daedalus.craft.reading front.png beside.png 100 0 420 400 --render take/portrait.png

The numbers count from the outer edge of the first pixel, so the middle of pixel 7 is 7.5. `read.json` holds
`{"lash.top": [[x, y], ...]}`, or `{"lash.top": {"points": [[x, y], ...], ...}}` with notes beside the points. The
drawn lines that no read line follows yet come out pink. With `{}` that is everything there is to read.
"""

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .curves import tidy
from .pieces import Frame

MARGIN = 36  # pixels kept free above and left of the enlarged box for the numbers
TOWARD = {"front": 1, "back": -1, "left": 1, "right": -1}  # do columns grow with across (front, back) or back
INKS = ("#0082c8", "#d2720b", "#3c8c1e", "#911eb4", "#00807a", "#7a4b1e")
PINK = (255, 0, 200)  # what is still unread


def _ticks(low: float, high: float, step: int) -> list[int]:
    return list(range(math.ceil(low / step) * step, math.floor(high) + 1, step))


def magnify(picture: Image.Image, box: Sequence[float], zoom: float = 8, step: int = 10) -> Image.Image:
    """Enlarge the box (left, top, right, bottom) with a line every `step` pixels of the picture; 0 draws none.

    Every fifth line is stronger and carries its number, so a point is read in the pixels of the picture itself.
    """
    left, top, right, bottom = (float(v) for v in box)
    if not (0 <= left < right <= picture.width and 0 <= top < bottom <= picture.height):
        raise ValueError(f"box {tuple(box)} does not fit in a picture of {picture.width} x {picture.height}")
    size = (round((right - left) * zoom), round((bottom - top) * zoom))
    big = picture.convert("RGBA").resize(size, Image.Resampling.BICUBIC, box=(left, top, right, bottom))
    sheet = Image.new("RGBA", (size[0] + MARGIN, size[1] + MARGIN), "white")
    sheet.alpha_composite(big, (MARGIN, MARGIN))
    if step:
        lines = Image.new("RGBA", sheet.size)
        pen, words, font = ImageDraw.Draw(lines), ImageDraw.Draw(sheet), ImageFont.load_default(12)
        for x in _ticks(left, right, step):
            strong, at = x % (5 * step) == 0, MARGIN + (x - left) * zoom
            pen.line((at, MARGIN, at, sheet.height), fill=(230, 40, 30, 150 if strong else 60))
            if strong:
                words.text((at, MARGIN - 8), str(x), fill="#b01810", font=font, anchor="ms")
        for y in _ticks(top, bottom, step):
            strong, at = y % (5 * step) == 0, MARGIN + (y - top) * zoom
            pen.line((MARGIN, at, sheet.width, at), fill=(230, 40, 30, 150 if strong else 60))
            if strong:
                words.text((MARGIN - 6, at), str(y), fill="#b01810", font=font, anchor="rm")
        sheet.alpha_composite(lines)
    return sheet.convert("RGB")


def _curve(line: Any) -> np.ndarray:
    """The smooth stroke that the parts make of the read points."""
    return tidy(line["points"] if isinstance(line, Mapping) else line, 200)


def drawn(picture: Image.Image, wide: float = 3.5, dark: float = 14, small: float = 12) -> np.ndarray:
    """The dark lines of a drawing as a mask: darker by `dark` (of 255) than what lies `wide` pixels to both sides.

    Edges between two paints without a line do not count, nor do specks of fewer than `small` pixels.
    """
    flat = Image.new("RGBA", picture.size, "white")
    flat.alpha_composite(picture.convert("RGBA"))
    grey, r = np.asarray(flat.convert("L"), float), math.ceil(wide)
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    line = ndimage.grey_closing(grey, footprint=x**2 + y**2 <= wide**2) - grey > dark
    name, _ = ndimage.label(line, np.ones((3, 3)))
    size = np.bincount(name.ravel())
    return line & (size >= small)[name]


def unread(picture: Image.Image, lines: Mapping[str, Any], near: float = 3, **drawing: float) -> np.ndarray:
    """The part of `drawn` that is more than `near` pixels away from every read line."""
    free = Image.new("1", picture.size, 1)
    pen = ImageDraw.Draw(free)
    for line in lines.values():
        pen.line([(x, y) for x, y in _curve(line)], fill=0)
    away = ndimage.distance_transform_edt(np.asarray(free)) > near if lines else True
    return drawn(picture, **drawing) & away


def _touching(a, b):
    """Whether two boxes (left, top, right, bottom) share any room."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def overlay(
    picture: Image.Image,
    box: Sequence[float],
    lines: Mapping[str, Any],
    zoom: float = 8,
    step: int = 0,
    rest: bool = True,
) -> Image.Image:
    """The same enlarged box with the read lines on it: a dot on each point, and the name beside the first that is free.

    The drawn lines that are still `unread` are pink. Look at them and read on, until only the short strands inside
    the locks are left. rest=False leaves them as they are, where only a few lines are wanted.
    """
    sheet = magnify(picture, box, zoom, step)
    size = (sheet.width - MARGIN, sheet.height - MARGIN)
    area = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if rest:
        missed = Image.fromarray(unread(picture, lines).astype(np.uint8) * 200)
        sheet.paste(PINK, (MARGIN, MARGIN), missed.resize(size, Image.Resampling.BILINEAR, box=area))
    inked, font, names = sheet.copy(), ImageFont.load_default(12), []
    pen = ImageDraw.Draw(inked)
    for k, (name, line) in enumerate(lines.items()):
        points = line["points"] if isinstance(line, Mapping) else line
        at, curve = (
            [(MARGIN + (x - box[0]) * zoom, MARGIN + (y - box[1]) * zoom) for x, y in some]
            for some in (points, _curve(line))
        )
        ink = INKS[k % len(INKS)]
        pen.line(curve, fill=ink, width=2)
        for x, y in at:
            pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill="white", outline=ink, width=2)
        seen = [(x + 6, y - 6) for x, y in at if MARGIN <= x < sheet.width and MARGIN + 12 <= y < sheet.height]
        if seen:
            sizes = [pen.textbbox(place, name, font=font, anchor="ls", stroke_width=2) for place in seen]
            free = [i for i, a in enumerate(sizes) if not any(_touching(a, b) for b in names)]
            i = free[0] if free else 0
            names.append(sizes[i])
            pen.text(seen[i], name, fill=ink, font=font, anchor="ls", stroke_width=2, stroke_fill="white")
    sheet.paste(inked.crop((MARGIN, MARGIN, sheet.width, sheet.height)), (MARGIN, MARGIN))
    return sheet


class Drawing:
    """One view of the sheet: its pixels turned into the pixels of the tables, and back.

    Sheets draw the head at another size in every view, so every view gets its own. view is front, back, left or
    right (the side of the character that is seen). axis is the column of the middle of the face, in a profile the
    column where back is 0. rows are (row here, row in the tables) pairs of what both views show: top of the hair,
    eyes, tip of the nose, chin. Their best straight line gives `scale`, which columns use too, and `off` tells how
    far each pair lies from it, in table pixels. Between the pairs a row follows the pairs.
    """

    def __init__(self, view: str, axis: float, rows: Sequence[tuple[float, float]]):
        here, there = np.array(sorted(rows), float).T
        if len(here) < 2 or np.diff(here).min() <= 0 or np.diff(there).min() <= 0:
            raise ValueError("rows needs two or more pairs that grow in both drawings")
        self.toward, self.across, self.axis = TOWARD[view], view in ("front", "back"), axis
        self.here, self.there = here, there
        self.scale, self.start = (float(v) for v in np.polyfit(here, there, 1))
        self.off = there - self.start - self.scale * here

    def read(self, points):
        """(column, row) of the drawing to (across, row) of the tables, or (back, row) in a profile."""
        x, y = np.moveaxis(np.asarray(points, float), -1, 0)
        ends = np.minimum(y - self.here[0], 0) + np.maximum(y - self.here[-1], 0)
        row = np.interp(y, self.here, self.there) + ends * self.scale
        return np.stack([(x - self.axis) * self.scale * self.toward, row], axis=-1)

    def place(self, points):
        """The way back, to lay a finished table over the drawing with `overlay`."""
        x, y = np.moveaxis(np.asarray(points, float), -1, 0)
        ends = np.minimum(y - self.there[0], 0) + np.maximum(y - self.there[-1], 0)
        row = np.interp(y, self.there, self.here) + ends / self.scale
        return np.stack([x / self.scale * self.toward + self.axis, row], axis=-1)

    def camera(self, box: Sequence[float], zoom: float, frame: Frame) -> dict:
        """The entry for `views` that renders exactly this box of the drawing, enlarged. Compare with `beside`.

        frame is where the table pixels sit on the body sheet.
        """
        left, top, right, bottom = box
        k = 0 if self.across else 1
        scale = zoom / (self.scale * frame.scale)
        x = self.toward * (frame.at[k] - frame.origin[k] * frame.scale)
        y = (self.start - frame.origin[2]) * frame.scale + frame.at[2]
        return {
            "size": [round((right - left) * zoom), round((bottom - top) * zoom)],
            "origin": [round((self.axis - left) * zoom - scale * x, 3), round(-top * zoom - scale * y, 3)],
            "scale": round(scale, 5),
        }


def beside(picture: Image.Image, box: Sequence[float], render: Image.Image) -> Image.Image:
    """The box of the sheet, both laid over each other, and the render made with `Drawing.camera` for that box."""
    left, top, right, bottom = (float(v) for v in box)
    if abs(render.width * (bottom - top) / (right - left) - render.height) > 1:
        raise ValueError(f"a render of {render.width} x {render.height} does not show the box {tuple(box)}")
    sheet, made = (Image.new("RGBA", render.size, "white") for _ in range(2))
    crop = (left, top, right, bottom)
    sheet.alpha_composite(picture.convert("RGBA").resize(render.size, Image.Resampling.BICUBIC, box=crop))
    made.alpha_composite(render.convert("RGBA"))
    row = Image.new("RGB", (3 * render.width + 16, render.height), "#808080")
    for k, part in enumerate((sheet, Image.blend(sheet, made, 0.5), made)):
        row.paste(part.convert("RGB"), (k * (render.width + 8), 0))
    return row


def silhouette_diff(
    truth: Image.Image,
    render: Image.Image,
    box: Sequence[int] | None = None,
    *,
    side: str = "left",
    step: int = 12,
    threshold: int = 128,
    parts: tuple[np.ndarray, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], Image.Image]:
    """Compare two same-size RGBA images (truth vs render) on IoU, overlap RGB MAE, luma, and per-row edge error.

    Designed for auditing oblique far-cheek fullness and side-profile nose/lip/chin contours at pixel accuracy.
    Returns (report, board) where board shows [Truth | Render | Cyan/Magenta Silhouette Diff] (Cyan = truth only,
    Magenta = render protrudes outside truth). parts: (the number of the part in every pixel of the render, their
    names). With them the report also names the parts at both kinds of places, see `misfits`.
    """
    if side not in ("left", "right") or step < 1:
        raise ValueError("side must be 'left' or 'right' and step >= 1")
    a = np.asarray(truth.convert("RGBA"))
    b = np.asarray(render.convert("RGBA"))
    if a.shape != b.shape:
        raise ValueError(f"silhouette_diff requires matching image sizes, got {a.shape[:2]} vs {b.shape[:2]}")
    for name, picture in (("truth", a), ("render", b)):
        if (picture[..., 3] >= threshold).all():
            raise ValueError(f"silhouette_diff reads outlines from transparency, and the {name} has none")
    if box is not None:
        x0, y0, x1, y1 = (int(v) for v in box)
        if not (0 <= x0 < x1 <= a.shape[1] and 0 <= y0 < y1 <= a.shape[0]):
            raise ValueError(f"box {tuple(box)} outside image bounds")
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    else:
        x0, y0 = 0, 0

    ma, mb = a[..., 3] >= threshold, b[..., 3] >= threshold
    union = int((ma | mb).sum())
    inter = int((ma & mb).sum())
    if union == 0:
        raise ValueError("silhouette_diff requires visible foreground pixels")
    iou = inter / union
    shared = ma & mb
    rgb_mae = (
        float(np.abs(a[shared, :3].astype(float) - b[shared, :3].astype(float)).mean()) if shared.any() else None
    )

    def _luma(arr: np.ndarray, mask: np.ndarray) -> float | None:
        if not mask.any():
            return None
        rgb = arr[mask, :3].astype(float)
        return float((0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]).mean())

    rows_out = []
    h, w = ma.shape
    for dy in range(0, h, step):
        if not (ma[dy].any() and mb[dy].any()):
            continue
        if side == "left":
            xa, xb = int(np.argmax(ma[dy])), int(np.argmax(mb[dy]))
        else:
            xa, xb = int(w - 1 - np.argmax(ma[dy, ::-1])), int(w - 1 - np.argmax(mb[dy, ::-1]))
        rows_out.append({"y": y0 + dy, "truth_x": x0 + xa, "render_x": x0 + xb, "diff_px": xb - xa})

    ya, yb = np.nonzero(ma.any(axis=1))[0], np.nonzero(mb.any(axis=1))[0]
    top_diff = int(yb[0] - ya[0]) if len(ya) and len(yb) else None
    bot_diff = int(yb[-1] - ya[-1]) if len(ya) and len(yb) else None

    bg = np.array([40.0, 46.0, 58.0])

    def _flat(arr: np.ndarray) -> np.ndarray:
        al = arr[..., 3:4].astype(float) / 255.0
        return np.clip(np.rint(arr[..., :3].astype(float) * al + bg * (1.0 - al)), 0, 255).astype(np.uint8)

    ov = np.empty((h, w, 3), np.uint8)
    ov[:] = [40, 46, 58]
    ov[shared] = [210, 215, 222]
    ov[ma & ~mb] = [50, 225, 240]
    ov[~ma & mb] = [250, 75, 195]
    board = Image.fromarray(np.concatenate([_flat(a), _flat(b), ov], axis=1), "RGB")
    report = {
        "iou": round(float(iou), 4),
        "rgb_mae": None if rgb_mae is None else round(rgb_mae, 2),
        "luma_truth": None if (lt := _luma(a, ma)) is None else round(lt, 1),
        "luma_render": None if (lr := _luma(b, mb)) is None else round(lr, 1),
        "top_diff_px": top_diff,
        "bot_diff_px": bot_diff,
        "max_abs_edge_px": max((abs(r["diff_px"]) for r in rows_out), default=0),
        "rows": rows_out,
    }
    if parts is not None:
        report.update(misfits(truth, *parts, box, threshold=threshold))
    return report, board


def misfits(
    truth: Image.Image,
    which: np.ndarray,
    names: Sequence[str],
    box: Sequence[int] | None = None,
    *,
    threshold: int = 128,
    most: int = 12,
) -> dict[str, Any]:
    """Where a figure leaves its drawing, and the names of the parts that are there. Places and pixels, no verdict.

    truth: the drawing on transparency. which: the number of the part in every pixel of a picture of the same size, -1
    where there is none, as `Viewing.which` and `daedalus look` give it. names: of the parts, in their order.

    spill: the figure stands where the drawing is empty. parts: what shows in these pixels.
    gap:   the figure is missing where the drawing is not. parts: the nearest ones, counted once for every pixel.
    Both give all pixels, all parts from the one with the most pixels on, and the `most` largest places: box, middle,
    and how far the place reaches past the outline of the other one.
    """
    a, which = np.asarray(truth.convert("RGBA"))[..., 3] >= threshold, np.asarray(which)
    if a.shape != which.shape:
        raise ValueError(f"misfits needs pictures of the same size, got {a.shape} and {which.shape}")
    if a.all():
        raise ValueError("misfits reads the outline from transparency, and the drawing has none")
    x0, y0, x1, y1 = (int(v) for v in box or (0, 0, a.shape[1], a.shape[0]))
    if not (0 <= x0 < x1 <= a.shape[1] and 0 <= y0 < y1 <= a.shape[0]):
        raise ValueError(f"box {tuple(box or ())} outside image bounds")
    b, inside = which >= 0, np.zeros_like(a)
    if not (a.any() and b.any()):
        raise ValueError("misfits needs a drawing and a figure that can be seen")
    inside[y0:y1, x0:x1] = True

    def told(numbers):
        found, counts = np.unique(numbers, return_counts=True)
        order = np.argsort(-counts, kind="stable")
        return [dict(part=str(names[i]), pixels=int(n)) for i, n in zip(found[order], counts[order], strict=True)]

    out = {}
    for key, area, other in (("spill", b & ~a & inside, a), ("gap", a & ~b & inside, b)):
        far, nearest = ndimage.distance_transform_edt(~other, return_indices=True)
        part = which if key == "spill" else which[tuple(nearest)]
        label, count = ndimage.label(area, np.ones((3, 3)))
        sizes = np.bincount(label.ravel(), minlength=count + 1)
        spots = ndimage.find_objects(label)
        places = []
        for i in sorted(range(1, count + 1), key=lambda i: (-sizes[i], i))[:most]:
            y, x = spots[i - 1]
            own = label[y, x] == i
            rows, columns = np.nonzero(own)
            places.append(
                dict(
                    pixels=int(sizes[i]),
                    box=[x.start, y.start, x.stop, y.stop],
                    middle=[round(float(v.mean() + s.start + 0.5), 1) for v, s in ((columns, x), (rows, y))],
                    reach_px=round(float(far[y, x][own].max()), 2),
                    parts=told(part[y, x][own]),
                )
            )
        out[key] = dict(pixels=int(area.sum()), parts=told(part[area]), places=places)
    return out


def _foreground_mask(image: Image.Image, threshold: int = 128, bg_tol: float = 18.0) -> np.ndarray:
    """Boolean foreground mask from an RGBA transparency channel or corner-sampled background colour."""
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[..., 3]
    if (alpha < 245).mean() > 0.05 or (alpha < threshold).any():  # also a layer that fills its crop
        return alpha >= threshold
    rgb = rgba[..., :3].astype(float)
    n = min(16, rgb.shape[1])
    corners = np.vstack([rgb[0, :n], rgb[0, -n:], rgb[-1, :n], rgb[-1, -n:]])
    bg = np.median(corners, axis=0)
    return np.linalg.norm(rgb - bg[None, None, :], axis=-1) > bg_tol


def ortho_sections(
    front: Image.Image,
    left: Image.Image,
    back: Image.Image | None = None,
    *,
    rows: int = 48,
    threshold: int = 128,
    bg_tol: float = 18.0,
    front_axis: float | None = None,
    left_axis: float | None = None,
) -> dict[str, Any]:
    """Extract aligned per-row silhouette sections from orthographic front, left, and optional back sheets.

    Aligns vertical foreground spans across views and returns two tables of the same rows, each in the columns that
    its reader takes.

    sections       `[row, half_width, front, back, cheek, centre]` for `tables.Sections`, + is forward. A silhouette does
                   not tell where the cheek is, so it starts as deep as the front.
    craft_outline  `[row, half_width, front, back, front_power, back_power]` for `shell.Outline`, + is backward. The
                   powers are 2, an ellipse. An outline stands on the axis: it has no centre, and always reaches the axis.
    """
    if rows < 3:
        raise ValueError("ortho_sections requires rows >= 3")
    mf = _foreground_mask(front, threshold, bg_tol)
    ml = _foreground_mask(left, threshold, bg_tol)
    mb = _foreground_mask(back, threshold, bg_tol) if back is not None else None
    for name, m in (("front", mf), ("left", ml), *([("back", mb)] if mb is not None else [])):
        if not m.any():
            raise ValueError(f"ortho_sections found no foreground pixels in {name}")

    def _span(m: np.ndarray) -> tuple[int, int]:
        ys = np.nonzero(m.any(axis=1))[0]
        return int(ys[0]), int(ys[-1])

    def _row_lr(m: np.ndarray, y: float) -> tuple[float, float] | None:
        yi = int(np.clip(round(y), 0, m.shape[0] - 1))
        xs = np.nonzero(m[yi])[0]
        if len(xs) == 0:
            return None
        return float(xs[0]), float(xs[-1])

    fy0, fy1 = _span(mf)
    ly0, ly1 = _span(ml)
    by0, by1 = _span(mb) if mb is not None else (fy0, fy1)
    f_h = max(1, fy1 - fy0)
    l_h = max(1, ly1 - ly0)
    b_h = max(1, by1 - by0)

    if front_axis is None:
        mids = [0.5 * (lr[0] + lr[1]) for y in range(fy0, fy1 + 1) if (lr := _row_lr(mf, y)) is not None]
        front_axis = float(np.median(mids))
    if left_axis is None:
        mids = [0.5 * (lr[0] + lr[1]) for y in range(ly0, ly1 + 1) if (lr := _row_lr(ml, y)) is not None]
        left_axis = float(np.median(mids))
    l_scale = f_h / l_h
    b_scale = f_h / b_h

    ys = np.linspace(fy0, fy1, rows)
    sections_out: list[list[float]] = []
    craft_out: list[list[float]] = []
    back_hw: list[float] = []
    for y in ys:
        t = (y - fy0) / f_h
        flr = _row_lr(mf, y)
        llr = _row_lr(ml, ly0 + t * l_h)
        if flr is None or llr is None:
            continue
        hw = max(0.5, 0.5 * (flr[1] - flr[0]))
        cx = 0.5 * (flr[0] + flr[1]) - front_axis
        # On a left profile sheet (facing left), left edge is front (+fwd) and right edge is back (-fwd)
        fwd_front = (left_axis - llr[0]) * l_scale
        fwd_back = (left_axis - llr[1]) * l_scale
        if fwd_front - fwd_back < 1.0:  # a tip one pixel wide still has a front and a back
            fwd_front, fwd_back = (0.5 * (fwd_front + fwd_back) + d for d in (0.5, -0.5))
        row, front_out, back_out = round(float(y), 2), round(fwd_front, 2), round(fwd_back, 2)
        sections_out.append([row, round(hw, 2), front_out, back_out, front_out, round(cx, 2)])
        craft_out.append([row, round(hw, 2), min(-front_out, -0.5), max(-back_out, 0.5), 2.0, 2.0])
        if mb is not None:
            blr = _row_lr(mb, by0 + t * b_h)
            back_hw.append(
                round(max(0.5, 0.5 * (blr[1] - blr[0]) * b_scale), 2) if blr is not None else round(hw, 2)
            )

    return {
        "bounds": {
            "top": fy0,
            "bottom": fy1,
            "height": f_h,
            "front_axis": round(front_axis, 2),
            "left_axis": round(left_axis, 2),
        },
        "sections": sections_out,
        "craft_outline": craft_out,
        "back_half_widths": back_hw if mb is not None else None,
    }


def mask_contour(
    mask: Image.Image | np.ndarray,
    *,
    max_points: int = 96,
    threshold: int = 128,
    bg_tol: float = 18.0,
) -> dict[str, Any]:
    """Extract bounding box, edge curves (upper/lower/left/right), and connected components from a layer mask.

    Works on RGBA layer decomposition PNGs or 2D boolean/uint8 arrays. `lower_edge` gives the bottom boundary
    `[[x, y], ...]` across columns (ideal for forehead hair windows or lash rims); `components` splits multi-part
    masks (such as left/right shoulder ornaments) sorted largest-first.
    """
    if max_points < 4:
        raise ValueError("mask_contour requires max_points >= 4")
    if isinstance(mask, Image.Image):
        m = _foreground_mask(mask, threshold, bg_tol)
    else:
        arr = np.asarray(mask)
        m = arr.astype(bool) if arr.dtype == bool else arr >= threshold
    if not m.any():
        raise ValueError("mask_contour found no foreground pixels")

    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    def _sample_cols(cols: np.ndarray, pick_bottom: bool) -> list[list[float]]:
        pts = []
        for x in cols:
            col_y = np.nonzero(m[y0 : y1 + 1, int(x)])[0]
            if len(col_y):
                pts.append([round(float(x), 2), round(float(y0 + (col_y[-1] if pick_bottom else col_y[0])), 2)])
        return pts

    def _sample_rows(rows_i: np.ndarray, pick_right: bool) -> list[list[float]]:
        pts = []
        for y in rows_i:
            row_x = np.nonzero(m[int(y), x0 : x1 + 1])[0]
            if len(row_x):
                pts.append([round(float(x0 + (row_x[-1] if pick_right else row_x[0])), 2), round(float(y), 2)])
        return pts

    n_col = min(max_points, max(2, x1 - x0 + 1))
    n_row = min(max_points, max(2, y1 - y0 + 1))
    cols = np.unique(np.round(np.linspace(x0, x1, n_col)).astype(int))
    rows_i = np.unique(np.round(np.linspace(y0, y1, n_row)).astype(int))

    labels, n_comp = ndimage.label(m)
    comps: list[dict[str, Any]] = []
    for k in range(1, n_comp + 1):
        cy_i, cx_i = np.nonzero(labels == k)
        area_k = int(len(cy_i))
        if area_k < 4:
            continue
        comps.append(
            {
                "bounds": [int(cx_i.min()), int(cy_i.min()), int(cx_i.max()), int(cy_i.max())],
                "area": area_k,
                "centroid": [round(float(cx_i.mean()), 2), round(float(cy_i.mean()), 2)],
            }
        )
    comps.sort(key=lambda d: d["area"], reverse=True)

    return {
        "bounds": [x0, y0, x1, y1],
        "area": int(m.sum()),
        "centroid": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
        "upper_edge": _sample_cols(cols, pick_bottom=False),
        "lower_edge": _sample_cols(cols, pick_bottom=True),
        "left_edge": _sample_rows(rows_i, pick_right=False),
        "right_edge": _sample_rows(rows_i, pick_right=True),
        "components": comps,
    }


def mask_spine(
    mask: Image.Image | np.ndarray,
    *,
    samples: int = 12,
    axis: str = "auto",
    threshold: int = 128,
    bg_tol: float = 18.0,
) -> list[list[float]]:
    """Extract centerline spine and local half-widths `[[x, y, half_width], ...]` from an elongated layer mask.

    axis='y' slices horizontally from top to bottom; axis='x' slices vertically from left to right;
    axis='auto' picks the longer bounding dimension. Ideal for horns, sleeves, hair locks, and limbs.
    """
    if samples < 3 or axis not in ("auto", "x", "y"):
        raise ValueError("mask_spine requires samples >= 3 and axis in ('auto', 'x', 'y')")
    if isinstance(mask, Image.Image):
        m = _foreground_mask(mask, threshold, bg_tol)
    else:
        arr = np.asarray(mask)
        m = arr.astype(bool) if arr.dtype == bool else arr >= threshold
    if not m.any():
        raise ValueError("mask_spine found no foreground pixels")
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    use_y = (y1 - y0 >= x1 - x0) if axis == "auto" else (axis == "y")

    out: list[list[float]] = []
    if use_y:
        for y in np.linspace(y0, y1, samples):
            yi = int(np.clip(round(y), y0, y1))
            rx = np.nonzero(m[yi, x0 : x1 + 1])[0]
            if len(rx):
                cx = x0 + 0.5 * (rx[0] + rx[-1])
                hw = max(0.5, 0.5 * (rx[-1] - rx[0]))
                out.append([round(float(cx), 2), round(float(y), 2), round(float(hw), 2)])
    else:
        for x in np.linspace(x0, x1, samples):
            xi = int(np.clip(round(x), x0, x1))
            cy = np.nonzero(m[y0 : y1 + 1, xi])[0]
            if len(cy):
                mid_y = y0 + 0.5 * (cy[0] + cy[-1])
                hw = max(0.5, 0.5 * (cy[-1] - cy[0]))
                out.append([round(float(x), 2), round(float(mid_y), 2), round(float(hw), 2)])
    return out


def ortho_spine(
    front_mask: Image.Image | np.ndarray,
    side_mask: Image.Image | np.ndarray,
    front_axis: float,
    side_axis: float,
    *,
    samples: int = 12,
    threshold: int = 128,
    bg_tol: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct a 3D craft spine `(across, back, row)` and orthogonal radii `(rx, r_back)` from 2 masks.

    front_mask  front-view mask of a SINGLE elongated part (e.g. one horn component or one sleeve)
    side_mask   left-profile mask of the same part (facing left, so back grows to the right of `side_axis`)
    Returns `(spine, radii)` ordered from bottom (base) to top (tip), ready for `trims.plated_cone`.
    """
    sp_f = np.asarray(mask_spine(front_mask, samples=samples, axis="y", threshold=threshold, bg_tol=bg_tol), float)
    sp_s = np.asarray(mask_spine(side_mask, samples=samples, axis="y", threshold=threshold, bg_tol=bg_tol), float)
    if len(sp_f) < 3 or len(sp_s) < 3:
        raise ValueError("ortho_spine requires at least 3 valid slices in both masks")
    # Align vertically from bottom (base) to top (tip)
    tf = np.linspace(0.0, 1.0, len(sp_f))
    ts = np.linspace(0.0, 1.0, len(sp_s))
    tq = np.linspace(1.0, 0.0, samples)  # 1.0 = bottom/base -> 0.0 = top/tip
    fx = np.interp(tq, tf, sp_f[:, 0])
    fy = np.interp(tq, tf, sp_f[:, 1])
    rx = np.maximum(0.5, np.interp(tq, tf, sp_f[:, 2]))
    s_scale = max(1e-6, (sp_f[-1, 1] - sp_f[0, 1]) / max(sp_s[-1, 1] - sp_s[0, 1], 1e-6))
    sb = (np.interp(tq, ts, sp_s[:, 0]) - float(side_axis)) * s_scale
    rb = np.maximum(0.5, np.interp(tq, ts, sp_s[:, 2]) * s_scale)
    spine = np.column_stack([fx - float(front_axis), sb, fy])
    radii = np.column_stack([rx, rb])
    return spine, radii


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m daedalus.craft.reading", description=(__doc__ or "").split("\n")[0]
    )
    parser.add_argument("picture", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--zoom", type=float, default=8)
    parser.add_argument("--step", type=int, help="pixels between the grid lines (10, or none under --lines)")
    parser.add_argument("--lines", type=Path, help="JSON with the read points, to draw over the picture")
    parser.add_argument("--render", type=Path, help="a render of the same box, to put beside it")
    args = parser.parse_args(argv)
    with Image.open(args.picture) as picture:
        if args.render:
            with Image.open(args.render) as render:
                sheet = beside(picture, args.box, render)
        elif args.lines:
            lines = json.loads(args.lines.read_text(encoding="utf-8"))
            sheet = overlay(picture, args.box, lines, args.zoom, args.step or 0)
        else:
            sheet = magnify(picture, args.box, args.zoom, 10 if args.step is None else args.step)
    sheet.save(args.out)


if __name__ == "__main__":
    main()
