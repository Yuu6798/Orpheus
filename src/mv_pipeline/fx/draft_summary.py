"""Bounded text views of the draft command. The full JSON evidence stays on disk."""
from pathlib import Path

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


def _camera(cuts, fades, moves):
    text = f"{cuts} cuts / {fades} xfade | 全面・縦横比維持"
    if "push_in" in moves or "pull_out" in moves:
        text += f" / 寄引 {ZOOM_DELTA:.0%}"
    if any(move.startswith("pan_") for move in moves):
        text += f" / パン 元画像辺の {PAN_TRAVEL:.0%}"
    return text


def preview(result):
    tiles = len(result["sample_frames"])
    lines = [f"配置のみ {result['sheet']} / 抜粋 {tiles} 枠 / 確認対象 {result['checked_lines']} 行"]
    selection = set(result.get("show_lines", ()))
    if selection:
        lines.append(f"画像の対象 {_ids(result['show_lines'])} / 全行の配置と警告は確認済み")
    missing = [key for key in result["unsampled_lines"] if not selection or key in selection]
    if missing:
        lines.append(f"一覧にない行 {len(missing)}: {_ids(missing)}（--show-lines 行ID で抜粋）")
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
        start, end = row["frames"]
        msg = f"{_text(row['id'], 24)} [{start},{end}) {_ids(row['cuts'])} {spans}"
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
        f"CRF {result['crf']} / {aud['codec']} {aud['sample_rate']}Hz {aud['channels']}ch {result['audio_bitrate']}指定",
        f"音源 {samples}/{rate}={samples / rate:.6f}s → 復号 {aud['decoded_s']}s / 先頭0秒・音量変更とフェードなし",
        _camera(len(cuts), sum(c["xfade_frames"] > 0 for c in cuts), {c["move"] for c in cuts}),
        f"全{len(lyrics)}行 描画区間一致 [ceil(開始×fps),ceil(終了×fps)) / {result['lyric_motion']} / "
        f"保護枠と重なる区間 {overlaps} / 顔・同期は要確認",
    ]
    if "review" in result:
        data = result["review"]
        audio, heights = data["audio"], data["min_ink_height_px"]
        lines.extend([
            f"実高px 通常 {heights['normal']} / サビ {heights['chorus']} / 同時刻の波形相関 "
            f"{audio['zero_lag_correlation']} / 実効値比 {audio['rms_ratio']}",
            f"MP4抜粋 {Path(result['sheet']).name} {len(result['sample_frames'])}枠 / {data['lyrics_sheet']} "
            f"開始・中央・最後 {len(data['lyric_samples'])}行（省略{len(data['unsampled_lines'])}行）",
        ])
    else:
        lines.append(f"圧縮前の抜粋 {Path(result['sheet']).name}")
    lines.extend(_warnings(result))
    lines.append(f"詳細 {Path(result['evidence']).name}")
    return "\n".join(lines)
