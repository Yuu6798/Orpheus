"""VLM diagnostic dashboard (`agent_sheet.png` + `agent_sheet.json`) for Daedalus `look`.

Renders top-down (`top`, tilt=90°) and bird's-eye (`oblique_top`, turn=35°, tilt=30°) spatial views
alongside height-% calibrated rulers and XOR spill/gap silhouette comparison maps against registered
reference sheets, reporting purely factual coordinates, pixel counts, and part names without judging quality.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .contract import Design, write
from .craft.viewing import PAINTS, ROOM, colours, shot
from .measure import reference
from .render import render

AGENT_SHEET_SCHEMA = "daedalus-agent-sheet/0.1"
BG_RGB = (247, 248, 250)
OVERLAP_RGB = (152, 158, 168)
SPILL_RGB = (232, 46, 46)
GAP_RGB = (36, 118, 242)
HEADER_H = 38
MARGIN = 34
RULER_PCTS = (0, 25, 50, 75, 85, 100)


def _turned_mesh(mesh: Mapping[str, Any], coords, turn_deg: float, tilt_deg: float, height_px: int = 360):
    tall = coords.floor_row
    scale = height_px / (ROOM * tall)
    centre = np.array([0.0, 0.0, 0.5 * tall * coords.px_to_m])
    a, b = np.radians(turn_deg), np.radians(tilt_deg)
    around = np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    over = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
    rot = over @ around
    verts = (mesh["vertices"] - centre) @ rot.T + centre
    norms = mesh["normals"] @ rot.T
    origin = [height_px / 2.0, height_px / 2.0 + (0.5 * tall * scale if abs(tilt_deg) < 75 else 0.0)]
    if abs(tilt_deg) >= 75:
        # Center the top-down projection around X=0, Y=0
        pts_px = coords.from_xyz(verts)
        u_mid = float((pts_px[0].min() + pts_px[0].max()) / 2.0) if len(verts) else 0.0
        r_mid = float((pts_px[2].min() + pts_px[2].max()) / 2.0) if len(verts) else 0.0
        origin = [height_px / 2.0 - u_mid * scale, height_px / 2.0 - r_mid * scale]
    placed = dict(mesh, vertices=verts, normals=norms)
    return placed, {"size": [height_px, height_px], "origin": origin, "scale": scale}


def _part_coloured(mesh: Mapping[str, Any], paint, coords, cam: Mapping[str, Any], palette: np.ndarray) -> Image.Image:
    assert "parts" in PAINTS
    w, h = cam["size"]
    face = np.empty((h, w), int)
    clay = np.asarray(render(mesh, paint, coords, "front", **cam, clay={}, which=face))
    which = np.where(face < 0, -1, mesh["part"][mesh["faces"][face, 0]])
    shade = clay[..., :1] / 241.0
    rgb = np.full((h, w, 3), BG_RGB, dtype=np.uint8)
    hit = which >= 0
    if hit.any():
        shaded = np.rint(np.clip(palette[which[hit]] * (0.35 + 0.65 * shade[hit]), 0, 255)).astype(np.uint8)
        rgb[hit] = shaded
    return Image.fromarray(rgb)


def _decorate_panel(
    panel: Image.Image,
    title: str,
    subtitle: str,
    *,
    kind: str,
    floor_y: float | None = None,
    crown_y: float | None = None,
    center_x: float | None = None,
) -> Image.Image:
    pw, ph = panel.size
    tw, th = pw + MARGIN + 10, ph + HEADER_H + 18
    tile = Image.new("RGB", (tw, th), (255, 255, 255))
    draw = ImageDraw.Draw(tile)
    f_title = ImageFont.load_default(13)
    f_small = ImageFont.load_default(11)

    draw.rectangle([0, 0, tw - 1, HEADER_H - 1], fill=(38, 44, 54))
    draw.text((8, 4), title[:46], fill=(255, 255, 255), font=f_title)
    draw.text((8, 21), subtitle[:54], fill=(196, 208, 224), font=f_small)

    ox, oy = MARGIN, HEADER_H + 6
    base = Image.new("RGBA", panel.size, (*BG_RGB, 255))
    base.alpha_composite(panel.convert("RGBA"))
    tile.paste(base.convert("RGB"), (ox, oy))
    draw.rectangle([ox - 1, oy - 1, ox + pw, oy + ph], outline=(190, 196, 206), width=1)

    if kind in ("ortho", "xor") and floor_y is not None and crown_y is not None and floor_y > crown_y:
        for pct in RULER_PCTS:
            y = round(oy + floor_y - (pct / 100.0) * (floor_y - crown_y))
            if oy <= y <= oy + ph:
                strong = pct in (0, 50, 100)
                col = (120, 130, 148) if strong else (200, 206, 216)
                for xs in range(ox, ox + pw, 8 if strong else 12):
                    draw.line([(xs, y), (min(xs + 4, ox + pw), y)], fill=col, width=1)
                draw.text((3, y - 6), f"{pct}%", fill=(70, 78, 92), font=f_small)
        cx = round(ox + (center_x if center_x is not None else pw / 2.0))
        if ox <= cx <= ox + pw:
            for ys in range(oy, oy + ph, 10):
                draw.line([(cx, ys), (cx, min(ys + 4, oy + ph))], fill=(185, 192, 204), width=1)
    elif kind == "top":
        cx, cy = ox + pw // 2, oy + ph // 2
        draw.line([(cx, oy + 4), (cx, oy + ph - 4)], fill=(175, 184, 198), width=1)
        draw.line([(ox + 4, cy), (ox + pw - 4, cy)], fill=(175, 184, 198), width=1)
        draw.text((cx - 28, oy + ph - 15), "FRONT (-Y)", fill=(185, 38, 38), font=f_small)
        draw.text((cx - 24, oy + 3), "BACK (+Y)", fill=(70, 82, 98), font=f_small)
        draw.text((ox + pw - 26, cy + 3), "+X", fill=(70, 82, 98), font=f_small)
        draw.text((ox + 4, cy + 3), "-X", fill=(70, 82, 98), font=f_small)
    return tile


def write_daedalus_agent_sheet(
    design: Design,
    doll,
    folder: Path,
    pictures: Sequence[Mapping[str, Any]],
    *,
    tile_height: int = 340,
) -> dict[str, Any]:
    """Write `agent_sheet.png` and `agent_sheet.json` inside `folder` without altering `board.png` or `look.json`."""
    coords = doll.assembly.coords
    mesh = doll.mesh
    names = mesh["part_names"].tolist()
    palette = colours(len(names))
    frames = coords.cameras(design.data)

    verts = mesh["vertices"]
    low, high = verts.min(axis=0), verts.max(axis=0)
    span = np.maximum(high - low, 1e-9)
    z_crown = low[2] + 0.85 * span[2]
    crown_pts = verts[verts[:, 2] >= z_crown]
    crown_span = np.maximum(crown_pts.max(axis=0) - crown_pts.min(axis=0), 1e-9) if len(crown_pts) >= 3 else span

    panels: list[Image.Image] = []
    xor_summaries: list[dict[str, Any]] = []

    # 1. Top-down (+Z -> -Z) & Oblique bird's-eye spatial panels (part-colored so hair locks are distinguishable)
    top_mesh, top_cam = _turned_mesh(mesh, coords, turn_deg=0.0, tilt_deg=90.0, height_px=tile_height)
    top_img = _part_coloured(top_mesh, doll.paint, coords, top_cam, palette)
    panels.append(
        _decorate_panel(
            top_img,
            "TOP (+Z -> -Z Crown Part Map)",
            f"Crown D/W={(crown_span[1] / crown_span[0]):.3f} (All D/W={(span[1] / span[0]):.3f})",
            kind="top",
        )
    )

    ob_mesh, ob_cam = _turned_mesh(mesh, coords, turn_deg=35.0, tilt_deg=30.0, height_px=tile_height)
    ob_img = _part_coloured(ob_mesh, doll.paint, coords, ob_cam, palette)
    panels.append(
        _decorate_panel(
            ob_img,
            "OBLIQUE-TOP (turn 35°, tilt 30°)",
            f"Parts={len(names)} Height={span[2]:.3f}m",
            kind="oblique",
        )
    )

    # 2. Rest views + XOR Spill/Gap diff tiles against registered sheets
    for told in pictures:
        if told.get("pose") != "rest":
            continue
        view = str(told["view"])
        pic_path = folder / str(told["file"])
        if not pic_path.is_file():
            continue
        size, origin, scale, _shift = shot(
            coords, design.data, view, doll.skeleton.names, doll.skeleton.rest, None, False, tile_height
        )
        with Image.open(pic_path) as raw_im:
            rendered_rgba = raw_im.convert("RGBA")
        # Scale down uniformly to tile_height for compact single-board VLM reading
        ratio = tile_height / max(rendered_rgba.height, 1)
        scaled_w = max(1, round(rendered_rgba.width * ratio))
        resized = rendered_rgba.resize((scaled_w, tile_height), Image.Resampling.BILINEAR)
        floor_y = (origin[1] + coords.floor_row * scale) * ratio
        crown_y = origin[1] * ratio
        center_x = origin[0] * ratio
        panels.append(
            _decorate_panel(
                resized,
                f"REST: {view}",
                f"visible parts={len(told.get('parts', {}))}",
                kind="ortho",
                floor_y=floor_y,
                crown_y=crown_y,
                center_x=center_x,
            )
        )

        if view in frames and "sheet" in frames[view]:
            ref_im = reference(design, frames[view]).convert("RGBA")
            if ref_im.getextrema()[3][0] < 128 and ref_im.size == rendered_rgba.size:
                ref_alpha = np.asarray(ref_im)[:, :, 3] >= 128
                ren_alpha = np.asarray(rendered_rgba)[:, :, 3] >= 128
                both = ren_alpha & ref_alpha
                spill = ren_alpha & ~ref_alpha
                gap = ref_alpha & ~ren_alpha
                union_px = int((ren_alpha | ref_alpha).sum())
                iou = round(float(both.sum() / max(union_px, 1)), 4)

                xor_rgb = np.full((*ren_alpha.shape, 3), BG_RGB, dtype=np.uint8)
                xor_rgb[both] = OVERLAP_RGB
                xor_rgb[spill] = SPILL_RGB
                xor_rgb[gap] = GAP_RGB
                xor_im = Image.fromarray(xor_rgb).resize((scaled_w, tile_height), Image.Resampling.NEAREST)

                spill_parts = [
                    str(p["part"] if isinstance(p, Mapping) else p[0])
                    for p in (told.get("spill") or {}).get("parts", ())[:3]
                ]
                gap_parts = [
                    str(p["part"] if isinstance(p, Mapping) else p[0])
                    for p in (told.get("gap") or {}).get("parts", ())[:3]
                ]
                sub = f"Spill({int(spill.sum())}):{','.join(spill_parts) or '-'} | Gap({int(gap.sum())}):{','.join(gap_parts) or '-'}"
                panels.append(
                    _decorate_panel(
                        xor_im,
                        f"XOR DIFF: {view} (IoU {iou:.3f})",
                        sub,
                        kind="xor",
                        floor_y=floor_y,
                        crown_y=crown_y,
                        center_x=center_x,
                    )
                )
                xor_summaries.append(
                    {
                        "view": view,
                        "iou": iou,
                        "spill_px": int(spill.sum()),
                        "gap_px": int(gap.sum()),
                        "top_spill_parts": spill_parts,
                        "top_gap_parts": gap_parts,
                    }
                )

    cols = 3
    rows_count = (len(panels) + cols - 1) // cols
    col_w = max(p.width for p in panels)
    row_h = max(p.height for p in panels)
    banner_h = 34
    board = Image.new("RGB", (cols * col_w, banner_h + rows_count * row_h), (234, 237, 242))
    bdraw = ImageDraw.Draw(board)
    bdraw.rectangle([0, 0, board.width - 1, banner_h - 1], fill=(24, 29, 38))
    bdraw.text(
        (10, 9),
        "DAEDALUS VLM AGENT SHEET  |  TOP + OBLIQUE-TOP + RULER + XOR DIFF (Red=Spill, Blue=Gap, Gray=Match)",
        fill=(235, 240, 248),
        font=ImageFont.load_default(12),
    )
    for idx, panel in enumerate(panels):
        r, c = divmod(idx, cols)
        board.paste(panel, (c * col_w, banner_h + r * row_h))

    png_path = folder / "agent_sheet.png"
    json_path = folder / "agent_sheet.json"
    board.save(png_path, format="PNG")
    report = {
        "schema_version": AGENT_SHEET_SCHEMA,
        "sheet": "agent_sheet.png",
        "image_size": [board.width, board.height],
        "bounds_m": {
            "span": [round(float(v), 5) for v in span],
            "depth_over_width": round(float(span[1] / span[0]), 4),
            "crown_depth_over_width": round(float(crown_span[1] / crown_span[0]), 4),
        },
        "xor_diffs": xor_summaries,
    }
    write(json_path, report)
    return report
