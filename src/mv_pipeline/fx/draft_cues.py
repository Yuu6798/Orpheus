"""Compact input notes, only for an explicitly requested local preview."""
import json

from .draft_input import Plan

_LIMIT = 36


def _quote(value, limit=64):
    # Treat source text as quoted data. Do not emit terminal controls or bidi overrides.
    if len(value) > limit:
        value = value[:limit - 1] + "…"
    literal = json.dumps(value, ensure_ascii=False)
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in literal)


def _seconds(value: float) -> str:
    # Use Python's round-trippable spelling, including very short intervals.
    return str(value).removesuffix(".0")


def cue_list(plan: Plan, show_lines=None):
    """Use the same rounded spans as the renderer. Do not re-open source files."""
    selected = set(show_lines or ())
    lines = [line for line in plan.lines if not selected or line.id in selected]
    cuts = plan.cuts
    if selected:
        cuts = []
        first = 0
        for cut in plan.cuts:
            while first < len(lines) and lines[first].end <= cut.start:
                first += 1
            if first < len(lines) and lines[first].start < cut.end:
                cuts.append(cut)
    rows = ["素材から抜粋（focus の自動回避なし） / [開始,終了) コマ"]
    if not selected:
        rows.extend(f"{source}.notes {_quote(text, 96)}" for source, text in plan.cue_notes)
    rows.append("カット 動き xfadeコマ 画像 focus 開始秒 切替秒")
    for cut in cuts[:_LIMIT]:
        image = cut.image.relative_to(plan.material).as_posix()
        focus = _quote(cut.focus) if cut.focus else "-"
        seconds = " ".join(map(_seconds, cut.source_seconds)) if cut.source_seconds is not None else "- -"
        rows.append(f"{_quote(cut.id, 24)} [{cut.start},{cut.end}) {cut.move} {cut.fade} "
                    f"{_quote(image, 48)} {focus} {seconds}")
    rows.append("歌詞 ＊サビ [開始,終了)秒")
    for line in lines[:_LIMIT]:
        mark = "＊" if line.chorus else ""
        rows.append(f"{_quote(line.id, 24)} [{line.start},{line.end}) {mark}{_quote(line.text)} "
                    f"[{_seconds(line.start_s)},{_seconds(line.end_s)})")
    if len(cuts) > _LIMIT or len(lines) > _LIMIT:
        rows.append(f"対象{len(cuts)}カット・{len(lines)}行。各先頭{_LIMIT}件を表示。"
                    "省略分は素材を参照。行を絞るには --show-lines 行ID。")
    return rows
