"""Bounded text views of the draft command. The full JSON evidence stays on disk."""
from pathlib import Path

from ..caption_layout import gap_note
from .draft_input import PAN_TRAVEL, ZOOM_DELTA


def _text(value, limit=64):
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _ids(values, limit=8):
    return ",".join(_text(v, 20) for v in values[:limit]) + ("…" if len(values) > limit else "")


def _warnings(row):
    total = row.get("warning_count", len(row["warnings"]))
    notes = [f"注意 {total} 件: {_text(w, 144)}" for w in row["warnings"][:4]]
    if total > len(notes):
        notes.append(f"ほか {total - len(notes)} 件。詳細は通常出力または記録を確認してください。")
    changes = row["review_points"]
    if changes:
        points = ", ".join(f"{_text(p['line'], 20)}@{p['at_s']:g}s" for p in changes[:6])
        notes.append(f"位置変更 {row.get('review_point_count', len(changes))} 件: {points}")
    return notes


def _geometry(result):
    w, h = result["size"]
    return f"{w}x{h} {result['fps']:g}fps {result['frames']}f"


def _framing(moves):
    text = "全面・縦横比維持"
    if "push_in" in moves or "pull_out" in moves:
        text += f" / 寄引 {ZOOM_DELTA:.0%}"
    if any(move.startswith("pan_") for move in moves):
        text += f" / パン 元画像辺の {PAN_TRAVEL:.0%}"
    return text


def _camera(cuts, fades, moves):
    return f"{cuts} cuts / {fades} xfade | " + _framing(moves)


_POSITIONS = {
    "bottom": "下中央", "top": "上中央", "bottom-left": "左下", "bottom-right": "右下",
    "top-left": "左上", "top-right": "右上", "vertical-left": "左縦", "vertical-right": "右縦",
    "top-pair": "左右分割・上", "bottom-pair": "左右分割・下",
    "top-pair-left": "左二列・上", "bottom-pair-left": "左二列・下",
}


def _placement_run(rows):
    # Use row numbers in time order. Do not copy private captions or file names into the report.
    parts = []
    first = 1
    positions = [tuple(dict.fromkeys(c["placement"] for c in row["cuts"].values())) for row in rows]
    for i, group in enumerate(positions, 1):
        if i != len(positions) and group == positions[i]:
            continue
        span = str(first) if first == i else f"{first}〜{i}"
        parts.append(f"{span}行目 " + "・".join(_POSITIONS[p] for p in group))
        first = i + 1
    return "時刻順に " + "、".join(parts[:8]) + (f"、ほか{len(parts) - 8}区間" if len(parts) > 8 else "")


def _height_text(heights):
    parts = [f"{label} {heights[key]}px" for key, label in (("normal", "通常"), ("chorus", "サビ"))
             if heights[key] is not None]
    return " / ".join(parts)


def _measurement(value):
    return str(value) if value is not None else "算出不可"


def _fade_text(fades):
    if not fades:
        return "クロスフェードなし"
    length = f"各{min(fades)}コマ" if min(fades) == max(fades) else f"{min(fades)}〜{max(fades)}コマ"
    return f"クロスフェード{len(fades)}箇所（{length}）"


def review_notes(plan, check, drawn, review, bitrate):
    video, audio = check["video"], review["audio"]
    fades = [cut.fade for cut in plan.cuts if cut.fade]
    moves = {cut.move for cut in plan.cuts}
    camera = _framing(moves)
    total = sum(row["drawn_frames"] for row in drawn.values())
    motion = "移動と明るさの変化" if plan.motion == "flow" else "上下移動"
    return [
        f"{video['width']}×{video['height']}、{video['fps']} fps、H.264 yuv420p BT.709。"
        f"全{check['frames']}コマとAAC 48 kHzステレオ（{bitrate}指定）を復号しました。",
        f"原音を先頭から{plan.samples / plan.rate:.6f}秒使用。音量調整・フェードなし。"
        f"48 kHzの共通区間、左右各{audio['compared_samples_per_channel']}サンプルで"
        f"同時刻の波形相関は{_measurement(audio['zero_lag_correlation'])}、"
        f"実効値比は{_measurement(audio['rms_ratio'])}です。",
        f"全{len(plan.cuts)}カットを指定に最も近いコマから描画。{_fade_text(fades)}。{camera}。",
        f"全{len(plan.lines)}行（計{total}コマ）の描画区間が開始以上、終了未満の指定と一致。"
        f"縁を除く最小実高は{_height_text(review['min_ink_height_px'])}。"
        f"縁取りと{motion}を指定しました（{plan.motion}）。",
        f"配置は{_placement_run(drawn.values())}。"
        f"MP4からカット一覧と{len(review['lyric_samples'])}行の開始・中央・最終コマを抜粋。採否は未決です。",
    ]


def preview(result):
    tiles = len(result["sample_frames"])
    if "motion_samples" in result:
        count = len(result["motion_samples"])
        lines = [f"圧縮前 {result['sheet']} / 開始・中央・最後 {count} 行（{tiles} コマ） / "
                 f"全{result['checked_lines']}行の配置を確認。動画・音声は未検査"]
    else:
        lines = [f"配置のみ {result['sheet']} / 抜粋 {tiles} 枠 / 確認対象 {result['checked_lines']} 行"]
    if note := gap_note(result.get("font_review")):
        lines.append(note)
    lines.extend(result.get("cue_list", ()))
    selection = set(result.get("show_lines", ()))
    if selection:
        lines.append(f"画像の対象 {_ids(result['show_lines'])} / 全行の配置と警告は確認済み")
    missing = [key for key in result["unsampled_lines"] if not selection or key in selection]
    if missing:
        lines.append(f"一覧にない行 {len(missing)}: {_ids(missing)}（--show-lines 行ID で抜粋）")
    if "placement_map" in result:
        lines.append("水色＝横書き（上下） / 黄＝縦書き（左右） / 太枠＝現在位置。縁と動きを含む候補範囲。")
        for pos, label in (("bottom", "横書き"), ("vertical-right", "縦書き")):
            unavailable = [key for key, item in result["placement_map"].items() if pos not in item["boxes_px"]]
            if unavailable:
                lines.append(f"{label}不可 {len(unavailable)}行: {_ids(unavailable)}（理由は通常出力）")
    if result.get("placement_pages"):
        lines.append("実際の配置例（下・上・右縦・左縦） !＝保護枠と重なる / N/A＝描画不可")
        if any("selected_column" in row for page in result["placement_pages"] for row in page["rows"]):
            lines.append("四隅・左右分割を使ったページは5列目に現在の配置を表示。")
        for page in result["placement_pages"]:
            ids = list(dict.fromkeys(r["line"] for r in page["rows"]))
            lines.append(f"{page['file']}  {_ids(ids)}")
    if result.get("compared"):
        for i, candidate in enumerate(result["candidates"], start=1):
            lines.append(f"{i} {_text(candidate['candidate'])}  枠と重なる区間 {candidate['avoid_overlap_count']} / "
                         f"行内移動 {candidate['within_line_count']} / 行間移動 {candidate['between_lines_count']}")
            lines.extend(_warnings(candidate))
        return "\n".join(lines)
    lines.extend([_geometry(result) + " / " + _camera(result["cuts"], result["xfades"], result["moves"]),
                  f"{result['lyric_motion']} | 行 [開始,終了) カット 位置 字高px 縁・移動込み範囲px(左,上,右,下)"])
    rows = [row for row in result["line_layouts"] if not selection or row["id"] in selection]
    for row in rows[:36]:
        spans = " ".join(f"{key} {row['ink_height_px']} {','.join(map(str, box))}"
                         for key, box in row["motion_boxes_px"].items())
        if "motion_regions_px" in row:
            spans = f"{row['placement']} {row['ink_height_px']} " + " / ".join(
                ",".join(map(str, box)) for box in row["motion_regions_px"]
            )
        start, end = row["frames"]
        msg = f"{_text(row['id'], 24)} [{start},{end}) {_ids(row['cuts'])} {spans}"
        if row.get("style"):
            msg += f" {row['style']}"
        if row["overlaps_avoid"]:
            msg += " ! 保護枠 / 回避候補 " + (_ids(row.get("safe_placements", [])) or "なし")
        lines.append(msg)
    if len(rows) > 36:
        lines.append("行別の表示は先頭36行まで。全行は --brief を外して確認。")
    lines.extend(_warnings(result))
    lines.append("顔は自動判定しません。行単位の変更例: --place-lines vertical-right 行ID …")
    return "\n".join(lines)


def delivery(result):
    check = result["verification"]
    vid, aud = check["video"], check["audio"]
    cuts, lyrics = result["cuts"], result["lyrics"]
    samples = result["audio_source_samples"]
    rate = result["audio_source_rate"]
    overlaps = sum(loc["overlaps_avoid"] for row in lyrics for loc in row["cuts"].values())
    lines = [
        f"全編復号済み {result['video']} / {Path(result['report']).name} / 採否未決",
        f"{_geometry(result)} {vid['codec']} {vid['pix_fmt']} {vid['matrix']}/{vid['range']} "
        f"{result['encode_preset']} CRF {result['crf']} / {aud['codec']} {aud['sample_rate']}Hz {aud['channels']}ch {result['audio_bitrate']}指定",
        f"音源 {samples}/{rate}={samples / rate:.6f}s → 復号 {aud['decoded_s']}s / 先頭0秒・音量変更とフェードなし",
        _camera(len(cuts), sum(c["xfade_frames"] > 0 for c in cuts), {c["move"] for c in cuts}),
        f"全{len(lyrics)}行 描画区間一致 [ceil(開始×fps),ceil(終了×fps)) / {result['lyric_motion']} / "
        f"保護枠と重なる区間 {overlaps} / 顔・同期は要確認",
    ]
    if note := gap_note(result.get("font_review")):
        lines.append(note)
    if "review" in result:
        data = result["review"]
        audio, heights = data["audio"], data["min_ink_height_px"]
        lines.extend([
            f"{_placement_run(lyrics)} / 字幕計 {sum(row['drawn_frames'] for row in lyrics)} コマ",
            f"縁を除く実高 {_height_text(heights)} / 同時刻の波形相関 "
            f"{_measurement(audio['zero_lag_correlation'])} / 実効値比 {_measurement(audio['rms_ratio'])}",
            f"MP4抜粋 {Path(result['sheet']).name} {len(result['sample_frames'])}枠 / {data['lyrics_sheet']} "
            f"開始・中央・最後 {len(data['lyric_samples'])}行（省略{len(data['unsampled_lines'])}行）",
            f"入力{len(result['inputs'])}件のハッシュ再照合済み。配置・動き・実高・音声の測定値は report.json に記録。",
        ])
        if "cut_sheet" in data:
            lines.append(f"切り替え {data['cut_sheet']} / カットの先頭・末尾とフェード {len(data['cut_samples'])}コマ"
                         f"（省略{data['unsampled_cuts']}カット）")
    else:
        lines.append(f"圧縮前の抜粋 {Path(result['sheet']).name}")
    lines.extend(_warnings(result))
    lines.append(f"詳細 {Path(result['evidence']).name}")
    return "\n".join(lines)
