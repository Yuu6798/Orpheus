"""VLM 向け計器盤つき 3D 診断コンタクトシート（上面図・斜め俯瞰・XOR シルエット差分・身長比目盛り）。

数と視覚プロキシ（目盛り・重なり・はみ出し赤／不足青）を出すだけで、合否や好みは一切判定しない。
"""
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import multiview, texture
from .io import ToolError, atomic_json
from .mesh import DEFAULT_AXES, Mesh, transform

AGENT_SHEET_SCHEMA = "model3d-agent-sheet/0.1"
BG_COLOR = (247, 248, 250)
OVERLAP_COLOR = (152, 158, 168)
SPILL_COLOR = (232, 46, 46)   # Red: render outside reference (はみ出し)
GAP_COLOR = (36, 118, 242)    # Blue: reference missing in render (不足)
HEADER_H = 38
MARGIN = 34
RULER_PCTS = (0, 25, 50, 75, 85, 100)


def _orient_vertices(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ToolError("診断シートを描くには頂点と面を持つメッシュが必要です")
    oriented = mesh if mesh.axes == DEFAULT_AXES else transform(mesh, to_axes=DEFAULT_AXES)
    triangles = oriented.triangles()[0]
    if len(triangles) == 0:
        raise ToolError("三角形に分割できる面がありません")
    return oriented.vertices, triangles


def _project_view(
    points: np.ndarray,
    view: str,
    bounds: tuple[np.ndarray, np.ndarray],
    inner_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Z-up, -Y-forward 3D vertices to (x_px, y_px) and depth (+depth = closer to camera)."""
    low, high = bounds
    center = (low + high) / 2.0
    span_xyz = np.maximum(high - low, 1e-9)
    p = points - center

    if view == "front":
        u, v, depth = p[:, 0], -p[:, 2], -p[:, 1]
        span = max(span_xyz[0], span_xyz[2])
    elif view == "back":
        u, v, depth = -p[:, 0], -p[:, 2], p[:, 1]
        span = max(span_xyz[0], span_xyz[2])
    elif view == "left":
        u, v, depth = p[:, 1], -p[:, 2], p[:, 0]
        span = max(span_xyz[1], span_xyz[2])
    elif view == "right":
        u, v, depth = -p[:, 1], -p[:, 2], -p[:, 0]
        span = max(span_xyz[1], span_xyz[2])
    elif view == "top":
        # +X right (character left), -Y down (character front/nose at bottom of tile)
        u, v, depth = p[:, 0], -p[:, 1], p[:, 2]
        span = max(span_xyz[0], span_xyz[1])
    elif view == "oblique-top":
        az, el = np.radians(35.0), np.radians(30.0)
        ca, sa = np.cos(az), np.sin(az)
        ce, se = np.cos(el), np.sin(el)
        x1 = ca * p[:, 0] + sa * p[:, 1]
        y1 = -sa * p[:, 0] + ca * p[:, 1]
        u = x1
        v = -(se * y1 + ce * p[:, 2])
        depth = -ce * y1 + se * p[:, 2]
        u = u - (u.max() + u.min()) / 2
        v = v - (v.max() + v.min()) / 2
        span = max(float(np.ptp(u)), float(np.ptp(v)), 1e-9)
    else:
        raise ToolError(f"未対応の診断視点です: {view}")

    scale = (inner_size * 0.85) / max(float(span), 1e-9)
    xy = np.column_stack([u * scale + inner_size / 2.0, v * scale + inner_size / 2.0])
    # Use the same scale for all three axes when computing face normals.
    return xy, depth * scale


def _render_shaded_view(
    points: np.ndarray,
    triangles: np.ndarray,
    view: str,
    bounds: tuple[np.ndarray, np.ndarray],
    inner_size: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rasterize depth-buffered normal-shaded silhouette & surface for a given view."""
    xy, depth = _project_view(points, view, bounds, inner_size)
    tri_xy = xy[triangles]
    tri_idx, px_x, px_y, bary = texture.rasterize(tri_xy, inner_size, inner_size)

    canvas = np.full((inner_size, inner_size, 3), BG_COLOR, dtype=np.uint8)
    mask = np.zeros((inner_size, inner_size), dtype=bool)
    if len(tri_idx) == 0:
        return canvas, mask, 0.0

    # Per-fragment depth test (+depth is nearer)
    tri_depths = depth[triangles[tri_idx]]
    frag_z = (tri_depths * bary).sum(axis=1)
    flat_idx = px_y.astype(np.int64) * inner_size + px_x.astype(np.int64)

    order = np.argsort(frag_z)  # ascending so last write in flat array wins (nearest)
    sorted_flat = flat_idx[order]
    sorted_tri = tri_idx[order]
    sorted_z = frag_z[order]

    # Compute screen-space face normals for crisp clay shading
    v0 = np.column_stack([tri_xy[:, 0], depth[triangles[:, 0]]])
    v1 = np.column_stack([tri_xy[:, 1], depth[triangles[:, 1]]])
    v2 = np.column_stack([tri_xy[:, 2], depth[triangles[:, 2]]])
    normals = np.cross(v1 - v0, v2 - v0)
    n_len = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    normals = normals / n_len
    normals[normals[:, 2] < 0] *= -1  # two-sided clay lighting

    light_dir = np.array([-0.32, -0.45, 0.83])
    light_dir /= np.linalg.norm(light_dir)
    lambert = np.clip(normals @ light_dir, 0.0, 1.0)

    win_tri = np.full(inner_size * inner_size, -1, dtype=np.int64)
    win_z = np.full(inner_size * inner_size, -np.inf, dtype=np.float64)
    win_tri[sorted_flat] = sorted_tri
    win_z[sorted_flat] = sorted_z

    hit = win_tri >= 0
    mask = hit.reshape(inner_size, inner_size)
    z_valid = win_z[hit]
    z_span = max(float(z_valid.max() - z_valid.min()), 1e-9)
    depth_cue = (z_valid - z_valid.min()) / z_span

    shade = 0.28 + 0.54 * lambert[win_tri[hit]] + 0.18 * depth_cue
    rgb = np.column_stack([
        np.clip(np.rint(78 + 150 * shade), 0, 255),
        np.clip(np.rint(88 + 152 * shade), 0, 255),
        np.clip(np.rint(104 + 148 * shade), 0, 255),
    ]).astype(np.uint8)
    canvas.reshape(-1, 3)[hit] = rgb

    # Crisp dark silhouette outline for VLM edge legibility
    eroded = (
        mask
        & np.roll(mask, 1, 0)
        & np.roll(mask, -1, 0)
        & np.roll(mask, 1, 1)
        & np.roll(mask, -1, 1)
    )
    edge = mask & ~eroded
    canvas[edge] = (34, 40, 52)
    fill_share = round(float(mask.mean()), 4)
    return canvas, mask, fill_share


def _decorate_tile(
    inner_rgb: np.ndarray,
    title: str,
    subtitle: str,
    *,
    view: str,
    bounds: tuple[np.ndarray, np.ndarray],
    foreground_height: float | None = None,
) -> Image.Image:
    inner_h, inner_w = inner_rgb.shape[:2]
    tile_w = inner_w + MARGIN + 10
    tile_h = inner_h + HEADER_H + 22
    tile = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
    draw = ImageDraw.Draw(tile)
    font_title = ImageFont.load_default(13)
    font_small = ImageFont.load_default(11)

    draw.rectangle([0, 0, tile_w - 1, HEADER_H - 1], fill=(38, 44, 54))
    draw.text((8, 4), title, fill=(255, 255, 255), font=font_title)
    draw.text((8, 21), subtitle, fill=(196, 208, 224), font=font_small)

    ox, oy = MARGIN, HEADER_H + 6
    tile.paste(Image.fromarray(inner_rgb), (ox, oy))
    draw.rectangle([ox - 1, oy - 1, ox + inner_w, oy + inner_h], outline=(190, 196, 206), width=1)

    low, high = bounds
    span_xyz = np.maximum(high - low, 1e-9)

    if view in ("front", "back", "left", "right", "xor"):
        # Height 0%..100% horizontal ruler lines matched to 0.85 foreground framing
        span_2d = max(span_xyz[0 if view in ("front", "back", "xor") else 1], span_xyz[2])
        scale = (inner_h * 0.85) / float(span_2d)
        z_half = (foreground_height if foreground_height is not None else span_xyz[2] * scale) / 2.0
        y_top = oy + inner_h / 2.0 - z_half
        y_bot = oy + inner_h / 2.0 + z_half
        for pct in RULER_PCTS:
            y = round(y_bot - (pct / 100.0) * (y_bot - y_top))
            if oy <= y <= oy + inner_h:
                strong = pct in (0, 50, 100)
                color = (120, 130, 148) if strong else (204, 210, 220)
                for x_seg in range(ox, ox + inner_w, 8 if strong else 12):
                    draw.line([(x_seg, y), (min(x_seg + 4, ox + inner_w), y)], fill=color, width=1)
                draw.text((3, y - 6), f"{pct}%", fill=(70, 78, 92), font=font_small)
        cx = ox + inner_w // 2
        for y_seg in range(oy, oy + inner_h, 10):
            draw.line([(cx, y_seg), (cx, min(y_seg + 4, oy + inner_h))], fill=(185, 192, 204), width=1)
    elif view == "top":
        cx, cy = ox + inner_w // 2, oy + inner_h // 2
        draw.line([(cx, oy + 4), (cx, oy + inner_h - 4)], fill=(175, 184, 198), width=1)
        draw.line([(ox + 4, cy), (ox + inner_w - 4, cy)], fill=(175, 184, 198), width=1)
        draw.text((cx - 26, oy + inner_h - 15), "FRONT (-Y)", fill=(185, 38, 38), font=font_small)
        draw.text((cx - 24, oy + 3), "BACK (+Y)", fill=(70, 82, 98), font=font_small)
        draw.text((ox + inner_w - 26, cy + 3), "+X", fill=(70, 82, 98), font=font_small)
        draw.text((ox + 4, cy + 3), "-X", fill=(70, 82, 98), font=font_small)

    return tile


def _build_xor_tile(
    points: np.ndarray,
    triangles: np.ndarray,
    view: str,
    ref_rgba: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    inner_size: int,
) -> tuple[Image.Image, dict[str, Any]]:
    squares, size_meta = multiview.prepare({view: ref_rgba}, ratio=0.85)
    ref_sq = squares[view]
    # Wide references have less than 85% foreground height. Fit the wider of the two
    # silhouettes and apply the same physical height to the projection and the ruler.
    span = bounds[1] - bounds[0]
    width = float(span[0 if view in ("front", "back") else 1])
    model_ratio = width / max(float(span[2]), 1e-9)
    frame = max(1, min(inner_size, round(inner_size * 0.85 * size_meta["side"] /
                                      max(model_ratio * size_meta["foreground_height"], 1e-9))))
    side = Image.fromarray(ref_sq, "RGBA").resize((frame, frame), Image.Resampling.NEAREST)
    canvas_ref = Image.new("RGBA", (inner_size, inner_size))
    pad = (inner_size - frame) // 2
    canvas_ref.paste(side, (pad, pad))
    ref_sq = np.asarray(canvas_ref)
    height = max(1, round(frame * size_meta["foreground_height"] / size_meta["side"]))
    scaled_meta = {"side": inner_size, "foreground_height": height}
    az = multiview.AZIMUTHS[view]
    render_mask = multiview.silhouette(points, triangles, az, scaled_meta)
    ref_mask = ref_sq[:, :, 3] >= 128

    both = render_mask & ref_mask
    spill = render_mask & ~ref_mask
    gap = ref_mask & ~render_mask
    union_px = int((render_mask | ref_mask).sum())
    iou = round(float(both.sum() / union_px), 4) if union_px else 0.0
    spill_px = int(spill.sum())
    gap_px = int(gap.sum())

    canvas = np.full((inner_size, inner_size, 3), BG_COLOR, dtype=np.uint8)
    canvas[both] = OVERLAP_COLOR
    canvas[spill] = SPILL_COLOR
    canvas[gap] = GAP_COLOR

    metrics = {
        "view": view,
        "iou": iou,
        "overlap_px": int(both.sum()),
        "spill_px": spill_px,
        "gap_px": gap_px,
        "spill_share": round(spill_px / max(union_px, 1), 4),
        "gap_share": round(gap_px / max(union_px, 1), 4),
        "original_side_px": size_meta["side"],
    }
    tile = _decorate_tile(
        canvas,
        f"XOR DIFF: {view} (IoU {iou:.3f})",
        f"Red=Spill({spill_px}px) Blue=Gap({gap_px}px)",
        view="xor",
        bounds=bounds,
        foreground_height=height,
    )
    return tile, metrics


def render_agent_sheet(
    mesh: Mesh,
    out_path: str | Path,
    *,
    references: Mapping[str, str | Path] | None = None,
    tile_size: int = 320,
) -> dict[str, Any]:
    """Render a multi-view + top/oblique-top + height-ruler + XOR diff diagnostic sheet for VLM inspection."""
    if tile_size < 128 or tile_size > 1024:
        raise ToolError("tile_size は 128〜1024 の範囲にしてください")
    out = Path(out_path)
    if out.suffix.lower() != ".png":
        raise ToolError("--agent-sheet の出力先は .png を指定してください")

    points, triangles = _orient_vertices(mesh)
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(high - low, 1e-9)

    # Measure top 15% crown slice (85%..100% height) explicitly to surface top-of-head geometry
    z_crown = low[2] + 0.85 * span[2]
    crown_pts = points[points[:, 2] >= z_crown]
    if len(crown_pts) >= 3:
        crown_span = np.maximum(crown_pts.max(axis=0) - crown_pts.min(axis=0), 1e-9)
        crown_metrics = {
            "z_min": round(float(z_crown), 5),
            "width_x": round(float(crown_span[0]), 5),
            "depth_y": round(float(crown_span[1]), 5),
            "depth_over_width": round(float(crown_span[1] / crown_span[0]), 4),
        }
    else:
        crown_metrics = None

    crown_ratio = f"{crown_metrics['depth_over_width']:.3f}" if crown_metrics else "n/a"
    view_specs = [
        ("front", "FRONT (az 0°)", f"W={span[0]:.3g} H={span[2]:.3g}"),
        ("left", "LEFT (az 90°)", f"D={span[1]:.3g} H={span[2]:.3g}"),
        ("back", "BACK (az 180°)", f"W={span[0]:.3g} H={span[2]:.3g}"),
        ("right", "RIGHT (az 270°)", f"D={span[1]:.3g} H={span[2]:.3g}"),
        ("top", "TOP (+Z -> -Z Crown)", f"Crown D/W={crown_ratio} (All D/W={span[1] / span[0]:.3f})"),
        ("oblique-top", "OBLIQUE-TOP (az 35°, el 30°)", "3D crown & volume check"),
    ]

    tiles_list: list[Image.Image] = []
    view_reports: dict[str, Any] = {}
    for view_id, title, sub in view_specs:
        rgb, _mask, fill_share = _render_shaded_view(points, triangles, view_id, (low, high), tile_size)
        tiles_list.append(_decorate_tile(rgb, title, sub, view=view_id, bounds=(low, high)))
        view_reports[view_id] = {"fill_share": fill_share}

    xor_tiles: list[Image.Image] = []
    xor_reports: list[dict[str, Any]] = []
    for view_name, ref_path in (references or {}).items():
        if view_name not in multiview.AZIMUTHS:
            raise ToolError(f"--reference の向きは {', '.join(multiview.AZIMUTHS)} から選んでください: {view_name}")
        p = Path(ref_path)
        if not p.is_file():
            raise ToolError(f"参照画像が見つかりません: {p}")
        with Image.open(p) as im:
            rgba = np.asarray(im.convert("RGBA"))
        xor_tile, xor_meta = _build_xor_tile(points, triangles, view_name, rgba, (low, high), tile_size)
        xor_tiles.append(xor_tile)
        xor_reports.append(xor_meta)

    cols = 3
    all_tiles = [*tiles_list, *xor_tiles]
    rows_count = (len(all_tiles) + cols - 1) // cols
    tw, th = all_tiles[0].size
    banner_h = 34
    board = Image.new("RGB", (cols * tw, banner_h + rows_count * th), (234, 237, 242))
    bdraw = ImageDraw.Draw(board)
    bdraw.rectangle([0, 0, board.width - 1, banner_h - 1], fill=(24, 29, 38))
    bdraw.text(
        (10, 9),
        f"ORPHEUS 3D AGENT SHEET  |  verts={len(points)} tris={len(triangles)}  |  axes=+Z up, -Y front  |  XOR: Red=Spill, Blue=Gap, Gray=Match",
        fill=(235, 240, 248),
        font=ImageFont.load_default(12),
    )

    for idx, tile in enumerate(all_tiles):
        r, c = divmod(idx, cols)
        board.paste(tile, (c * tw, banner_h + r * th))

    out.parent.mkdir(parents=True, exist_ok=True)
    temp_png = out.with_name(f".{out.name}.tmp")
    board.save(temp_png, format="PNG")
    temp_png.replace(out)

    meta_path = out.with_suffix(".json")
    summary: dict[str, Any] = {
        "schema_version": AGENT_SHEET_SCHEMA,
        "sheet": str(out.resolve()),
        "meta": str(meta_path.resolve()),
        "image_size": [board.width, board.height],
        "axes": dict(DEFAULT_AXES),
        "bounds": {
            "min": [round(float(v), 5) for v in low],
            "max": [round(float(v), 5) for v in high],
            "span": [round(float(v), 5) for v in span],
            "depth_over_width": round(float(span[1] / span[0]), 4),
        },
        "crown_top_15pct": crown_metrics,
        "views": view_reports,
        "xor_diffs": xor_reports,
    }
    atomic_json(meta_path, summary)
    return summary
