"""報告の書き出し: 出来事の静止画（前・山・後のコマ）、修正計画の前後のコマ、コマごとの数値（CSV）、報告（JSON と Markdown）。

静止画の文字は ASCII だけ（Pillow の既定の字体。日本語の字体を持ち込まない）。日本語の説明は Markdown と JSON に書く。
"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..fx.compare import label_patch, save_png_atomic, stamp
from . import CATEGORY_LABELS, cues, reference, video
from .config import THRESHOLDS

STILL_WIDTH = 320
GAP = 6
BACKGROUND = 24
RED, YELLOW = (255, 60, 60), (255, 220, 40)
SKIP_LABELS = {**CATEGORY_LABELS, "motion.position": "動作（位置の飛び・揺れ）", "continuity.vanish": "連続性（人物の消失）",
               "reference": "設定画との照合", "vlm": "VLM（選択コマの未確認）",
               "ghost": "二重写し", "parts": "部位の拡大", "reference_shape": "設定画との頭身・輪郭"}
EVIDENCE = {"measured": "実測", "estimated": "推定（VLM）", "measured+estimated": "実測＋推定（VLM）"}
OVERALL = {"review": "要確認あり", "clean": "検出なし", "clean_with_skips": "検出なし（見ていない検査あり）"}
REVIEW_FIRST_LIMIT = 30


def _panel(image, width):
    height = max(2, int(round(image.shape[0] * width / image.shape[1])))
    return np.array(Image.fromarray(image).resize((width, height), Image.Resampling.BOX)) if image.shape[1] != width else image.copy()


def _box(panel, box, color):
    if not box:
        return
    height, width = panel.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in (box[0] * width, box[1] * height, box[2] * width, box[3] * height))
    cv2.rectangle(panel, (max(0, x0), max(0, y0)), (min(width - 1, max(x0, x1 - 1)), min(height - 1, max(y0, y1 - 1))), color, 2)


MAX_VLM_PANELS = 4


def _vlm_frames(event):
    """VLM の指摘のコマ（指摘の順。山・前・後のコマと重なってもよい）。"""
    return list(dict.fromkeys(s["peak"] for s in event["signals"] if s["check"] == "vlm"))


def contact_sheet(event, frames, palettes):
    """コマの順に [前のコマ | 山のコマ | VLM の指摘のコマ… | 後のコマ]（設定画の信号があれば設定画も）。

    赤い箱 = 数値の場所（山のコマ）、黄色の箱 = VLM の場所（その指摘のコマにだけ描く）。"""
    a, b = event["frames"]
    named = {a - 1: "", b: ""}
    for number in _vlm_frames(event)[:MAX_VLM_PANELS]:
        named[number] = " VLM"
    named[event["peak"]] = " PEAK"
    panels = []
    width = min(STILL_WIDTH, next(iter(frames.values())).shape[1])
    for number in sorted(named):
        image = frames.get(number)
        if image is None:
            continue
        panel = _panel(image, width)
        if number == event["peak"]:
            _box(panel, event["region"], RED)
        for signal in event["signals"]:
            if signal["check"] == "vlm" and signal["peak"] == number:
                _box(panel, signal["region"], YELLOW)
        stamp(panel, label_patch(f"f{number}{named[number]}", panel.shape[0]), 0, 0)
        panels.append(panel)
    used = {s.get("reference") for s in event["signals"] if s["check"].startswith("reference_")}
    for number, palette in enumerate(palettes):
        if palette["label"] in used:
            thumb = palette["thumb"]
            height = panels[0].shape[0]
            scaled = np.array(Image.fromarray(thumb).resize((max(2, int(round(thumb.shape[1] * height / thumb.shape[0]))), height), Image.Resampling.BOX))
            stamp(scaled, label_patch(reference_tag(palette, number), height), 0, 0)
            panels.append(scaled)
    height = max(p.shape[0] for p in panels)
    canvas = np.full((height, sum(p.shape[1] for p in panels) + GAP * (len(panels) - 1), 3), BACKGROUND, np.uint8)
    x = 0
    for panel in panels:
        canvas[:panel.shape[0], x:x + panel.shape[1]] = panel
        x += panel.shape[1] + GAP
    return canvas


def reference_tag(palette, number):
    """静止画に書く設定画の名前（ASCII だけ）。向き（view）が ASCII ならそれを、ほかは番号（1 始まり）を書く。"""
    view = palette.get("view") or ""
    return f"REF {view}" if view and view.isascii() and view.isprintable() and len(view) <= 16 else f"REF {number + 1}"


def write_references(out, palettes):
    """設定画ごとに [切り出した設定画 | 色を取った画素（市松模様 = 背景として除いた所）] を references/NN.png に書く。→ パスの一覧。"""
    names = []
    for number, palette in enumerate(palettes):
        thumb, cutout = palette["thumb"], palette["cutout"]
        canvas = np.full((thumb.shape[0], thumb.shape[1] * 2 + GAP, 3), BACKGROUND, np.uint8)
        canvas[:, :thumb.shape[1]] = thumb
        canvas[:, thumb.shape[1] + GAP:] = cutout
        stamp(canvas, label_patch(reference_tag(palette, number), canvas.shape[0]), 0, 0)
        name = f"references/{number:02d}.png"
        save_png_atomic(canvas, Path(out) / name)
        names.append(name)
    return names


def needed_frames(events, plan_segments):
    """{クリップ: {コマ番号, …}}。出来事の前・山・後・VLM の指摘のコマと、修正計画の前後のコマ。"""
    wanted = still_frames(events)
    for clip, frames in anchor_frames(plan_segments).items():
        wanted.setdefault(clip, set()).update(frames)
    return wanted


def still_frames(events):
    """静止画に要るコマ {クリップ: {コマ番号, …}}（出来事の前・山・後・VLM の指摘のコマ）。STILL_WIDTH の幅で足りる。"""
    wanted = {}
    for event in events:
        a, b = event["frames"]
        wanted.setdefault(event["clip"], set()).update({a - 1, event["peak"], b, *_vlm_frames(event)[:MAX_VLM_PANELS]})
    return wanted


def anchor_frames(plan_segments):
    """修正計画の前後のコマ {クリップ: {コマ番号, …}}。生成し直すときの始点・終点の画なので元の大きさで要る。"""
    wanted = {}
    for segment in plan_segments:
        for side in ("before", "after"):
            if segment["anchors"][side]:
                wanted.setdefault(segment["clip"], set()).add(segment["anchors"][side]["frame"])
    return wanted


def write_stills(out, events, grabbed, palettes):
    folder = Path(out) / "stills"
    for event in events:
        frames = grabbed.get(event["clip"], {})
        if event["peak"] not in frames:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        name = f"stills/{event['id']}.jpg"
        Image.fromarray(contact_sheet(event, frames, palettes)).save(Path(out) / name, format="JPEG", quality=88)
        event["still"] = name


def write_anchors(out, plan, grabbed):
    for segment in plan["segments"]:
        for side in ("before", "after"):
            anchor = segment["anchors"][side]
            if not anchor:
                continue
            image = grabbed.get(segment["clip"], {}).get(anchor["frame"])
            if image is None:
                continue
            name = f"anchors/{segment['clip']}_f{anchor['frame']:06d}.png"
            save_png_atomic(image, Path(out) / name)
            anchor["image"] = name


def _num(value, digits=5):
    return "" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def write_metrics(path, features, fps, palettes=(), thresholds=None, times=None):
    """コマごとの数値（しきい値を自作に合わせて直すときの材料）。差の列は前のコマとの比較。

    設定画の列: reference_overlap はいちばん重なる設定画との重なり。reference_missing はそのコマをいちばんよく説明する設定画で欠けた
    主な色の数、reference_extra は設定画に無い色の割合（どちらも reference.explaining で選んだ設定画。欠けと余りの検査と同じ値）。"""
    overlap = reference.overlap_series(features) if features.ref else [math.nan] * features.count
    explained = [reference.explaining(stats, palettes, thresholds) for stats in features.ref] if features.ref and palettes else []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "t", "luma", "frame_diff", "structure_diff", "present", "area", "cx", "cy", "body", "components",
                         "shape_change", "area_change", "centroid_change", "palette_change", "flow_p95", "reference_overlap",
                         "reference_missing", "reference_extra"])
        for i in range(features.count):
            structure = features.diffs(i - 1, i)[1] if i else math.nan
            pick = (lambda f, i=i: f(i - 1, i)) if i else (lambda f: math.nan)
            writer.writerow([features.frame(i), _num(video.seconds(features.frame(i), fps, times) if fps else math.nan, 4), _num(features.luma[i]),
                             _num(features.fdiff[i]), _num(structure), int(bool(features.present[i])), _num(features.area[i]),
                             _num(features.centroid[i, 0]), _num(features.centroid[i, 1]), _num(features.body[i]), int(features.components[i]),
                             _num(pick(features.shape_change)), _num(pick(features.area_change)), _num(pick(features.centroid_change)),
                             _num(pick(features.palette_change)), _num(features.flow[i]), _num(overlap[i]),
                             len(explained[i][1]) if i < len(explained) and explained[i] else "",
                             _num(features.ref[i][explained[i][2]]["extra"]) if i < len(explained) and explained[i] else ""])


def _frames_text(frames):
    a, b = frames
    return f"{a}" if b - a == 1 else f"{a}〜{b - 1}"


def _seconds_text(t):
    return "" if not t else f"{t[0]:.3f}〜{t[1]:.3f}"


def _where(event):
    target = event["target"]
    base = f"`{target['path']}` のコマ {_frames_text(target['source_frames'])}"
    if target["kind"] != "dance_clip":
        return base
    uses = [f"`{u['pointer']}`（出力 " + "・".join(f"{t[0]:.2f}〜{t[1]:.2f} 秒" for t in u["shot_t"]) + "）" for u in target["uses"]]
    return base + "。" + "、".join(uses)


def _cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def review_priority(event, thresholds=None, everything=False):
    """閲覧順の目安。freeze は差の小ささではなく、止まった長さと検出下限の比を使う。"""
    pending = set(range(len(event["signals"])))
    if not everything:
        pending = set(event.get("cue_context", {}).get("unexplained_signals", pending))
    scores = []
    for index, signal in enumerate(event["signals"]):
        if index not in pending:
            continue
        if signal["check"] == "freeze":
            minimum = (thresholds or {}).get("freeze_frames", THRESHOLDS["freeze_frames"])
            # frames may include the following catch-up jump; only held_frames is the actual hold.
            held = signal.get("held_frames", signal["frames"][1] - signal["frames"][0])
            score = held / minimum
        else:
            value, threshold = signal.get("value"), signal.get("threshold")
            valid = (isinstance(value, (float, int)) and isinstance(threshold, (float, int)) and threshold)
            if signal["check"] == "reference_missing" and valid:
                # Lower remaining coverage is the stronger deficit, including a complete absence (value=0).
                score = 1.0 + max(0.0, 1.0 - value / threshold)
            else:
                score = abs(value / threshold) if valid else 1.0
        scores.append(score if math.isfinite(score) else 1.0)
    return max(scores, default=1.0)


def review_first(events, limit=REVIEW_FIRST_LIMIT, thresholds=None):
    pending = [e for e in events if e.get("cue_context", {}).get("status") != "expected"]
    return sorted(pending, key=lambda e: (-review_priority(e, thresholds), e["clip"], e["frames"][0], e["id"]))[:limit]


def cued(events, thresholds=None):
    """演出と重なる出来事。気になる点のあるものを先に、信号の強い順。"""
    return sorted((e for e in events if e.get("cues")),
                  key=lambda e: (not e["cue_context"].get("concerns"), -review_priority(e, thresholds, everything=True), e["clip"], e["frames"][0]))


def _cued_section(report):
    """演出と重なる出来事の別欄。先に見る一覧から外れたものを、隠さずに並べる。"""
    rows = cued(report["events"], report.get("thresholds"))
    if not rows:
        return []
    concerned = sum(1 for e in rows if e["cue_context"].get("concerns"))
    lines = ["", "## 演出と重なる出来事（別欄）", "",
             f"演出の時刻と重なる {len(rows)} 件。重なっても正常とは決めていません。うち {concerned} 件には、演出だけでは説明しきれない点があります"
             + (f"（先頭の {REVIEW_FIRST_LIMIT} 件。残りは下の全件表）" if len(rows) > REVIEW_FIRST_LIMIT else "") + "。", "",
             "| ID | クリップ | コマ | 重なる演出 | 信号 | 気になる点 | 証拠 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for event in rows[:REVIEW_FIRST_LIMIT]:
        labels = "・".join(dict.fromkeys(s["label"] for s in event["signals"]))
        lines.append(f"| {event['id']} | {event['clip']} | {_frames_text(event['frames'])} | {_cell(cues.text(event['cues']))} | {labels} | "
                     f"{_cell('。'.join(event['cue_context'].get('concerns', [])) or '—')} | {_evidence_links(event)} |")
    return lines


def _unexplained(event):
    indices = event.get("cue_context", {}).get("unexplained_signals", range(len(event["signals"])))
    return "・".join(dict.fromkeys(event["signals"][i]["check"] for i in indices)) or "なし（要確認は維持）"


def _evidence_links(event, all_frames=False):
    rows = event.get("evidence_frames", [])
    chosen = rows if all_frames else [row for row in rows if row["frame"] == event["peak"]]
    links = []
    for row in chosen:
        crop = row["crop"]
        width, height = crop["size"]
        links.append(f"f{row['frame']} [全画面]({row['full']['path']})・[crop {width}×{height}]({crop['path']})")
    if event.get("still"):
        links.append(f"[前後一覧]({event['still']})")
    return " / ".join(links)


def comparison_text(comparison):
    n = comparison["counts"]
    return (f"前回の検品との差分　追加 {n['added']} 件・変更 {n['changed']} 件・同じ {n['unchanged']} 件・"
            f"今回未検出 {n['no_longer_reported']} 件")


def _md_event_row(event):
    others = [CATEGORY_LABELS[c] for c in event["categories"] if c != event["category"]]
    kind = CATEGORY_LABELS[event["category"]] + (f"（ほかに {'・'.join(others)}）" if others else "")
    remarks = list(dict.fromkeys(s["detail"] for s in event["signals"] if s["check"] == "vlm" and s["detail"] != event["summary"]))
    colored = {}                     # 色を書く信号（設定画の色の欠け・設定画に無い色）は、ほかの信号でも色と比べた設定画を出す
    for signal in event["signals"]:
        if signal.get("color") and signal["detail"] != event["summary"]:
            found = colored.setdefault(signal["label"], {"colors": {}, "references": {}})
            found["colors"][signal["color"]] = True
            if signal.get("reference"):
                found["references"][signal["reference"]] = True
    colors = "".join(f"（{'同じ検査のほかの色' if label == event['label'] else label}: {'・'.join(found['colors'])}"
                     + (f"。{'・'.join(found['references'])} と照合" if found["references"] else "") + "）"
                     for label, found in colored.items())
    checks = sorted({s["label"] for s in event["signals"] if not (remarks and s["check"] == "vlm")} - {event["label"]} - set(colored))
    detail = (f"{event['label']}: {event['summary']}" + colors
              + (f"（ほかの信号: {'・'.join(checks)}）" if checks else "") + "".join(f"（VLM の指摘: {remark}）" for remark in remarks))
    if event.get("cues"):                  # 演出の時刻と重なる（出来事は消さない。同じ時の崩れもありうる）
        detail += f"（演出の時刻と重なる: {cues.text(event['cues'])}）"
    if event.get("cue_context"):
        detail += f"（未説明の信号: {_unexplained(event)}）"
    return (f"| {event['id']} | {_frames_text(event['frames'])} | {_seconds_text(event['t'])} | {kind} | {_cell(detail)} | "
            f"{EVIDENCE[event['evidence']]} | {_cell(_where(event))} | {_evidence_links(event, all_frames=True)} |")


def _md_clips_and_events(report):
    lines = ["", "## 検査の範囲", "",
             "| クリップ | 見た範囲 | 連続性 | 動作 | 形状 | 衣装 | その他 | 設定画との重なり（中央値・最小） | 見ていない検査 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for clip in report["clips"]:
        counts = clip["by_category"]
        ref = clip.get("reference") or {}
        overlap = f"{ref['overlap_median']:.2f}・{ref['overlap_min']:.2f}（コマ {ref['overlap_min_frame']}）" if ref.get("frames") else "—"
        skipped = "、".join(SKIP_LABELS.get(s["check"], s["check"]) for s in report["skipped"] if s["clip"] == clip["id"]) or "—"
        lines.append(f"| {clip['id']} | {_frames_text(clip['inspected'])}（{clip['inspected'][1] - clip['inspected'][0]} コマ） | "
                     + " | ".join(str(counts.get(c, 0)) for c in ("continuity", "motion", "shape", "costume", "other")) + f" | {overlap} | {skipped} |")
    for clip in report["clips"]:
        events = [e for e in report["events"] if e["clip"] == clip["id"]]
        rate = f"{clip['frames_total']} コマ・{clip['fps']:g} fps" if clip["fps"] else "静止画"
        lines += ["", f"## {clip['id']}（`{clip['path']}`・{rate}）", ""]
        if not clip["decode"]["ok"]:
            lines += [f"- **復号のエラー**: {clip['decode']['error']}", ""]
        if not events:
            lines.append("見つけた所はありません（見た検査の範囲で）。")
            continue
        lines += ["| ID | コマ | 秒 | 分類 | 内容 | 根拠 | 直す場所 | 証拠 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        lines.extend(_md_event_row(event) for event in events)
    return lines


def _md_vlm_section(vlm):
    lines = ["", "## VLM", "", f"- 状態: {vlm['status']}"]
    if vlm.get("coverage"):
        coverage = vlm["coverage"]
        lines.append(f"- 選択コマの確認状況: 依頼 {coverage['requested']}・確認 {coverage['reviewed']}・未確認 {coverage['unreviewed']}"
                     f"（{coverage['basis']}）。確認数は応答契約上の申告で、全動画の確認や指摘の正しさを保証しません。")
        lines += [f"- 未確認 `{item['frame_id']}`: {item['reason']}" for item in coverage["unreviewed_frames"]]
    if vlm.get("frames"):
        frames = vlm["frames"]
        lines.append(f"- 見せたコマ: {frames['frames']}（出来事の山 {frames['event_peaks']}・見本 {frames['samples']}）")
        for clip in frames.get("clips", []):
            span = f"{clip['span_t'][0]:g}〜{clip['span_t'][1]:g} 秒" if clip.get("span_t") else "なし"
            lines.append(f"  - {clip['clip']}: {clip['frames']} コマ（{span}）・出来事 {clip['events']} 件のうち山を見せたもの {clip['events_sent']} 件")
        if frames.get("events_unsent"):
            shown = "、".join(item["id"] for item in frames["unsent"][:20]) + ("…" if len(frames["unsent"]) > 20 else "")
            lines.append(f"- **VLM に見せなかった出来事 {frames['events_unsent']} 件**（{shown}）。`vlm.max_frames` の枠を超えたため。"
                         "VLM が見ていないことは、異常が無いことではありません（数値の出来事としては残っています）")
    if vlm.get("tool"):
        model = f"・モデル {vlm['model']}" if vlm.get("model") else ""
        lines.append(f"- 道具: {vlm['tool']}{model}（外部へ送る設定: {'はい' if vlm.get('sends_data') else 'いいえ'}）・指摘 {vlm.get('findings', 0)} 件")
    if vlm.get("usage"):
        usage = vlm["usage"]
        lines.append(f"- トークン: 入力 {usage.get('input_tokens', 0):,}・キャッシュの書き込み {usage.get('cache_creation_input_tokens', 0):,}"
                     f"・キャッシュの読み出し {usage.get('cache_read_input_tokens', 0):,}・出力 {usage.get('output_tokens', 0):,}"
                     "（料金はモデルの料金表で計算する）")
    lines += [f"- 注意: {w}" for w in vlm.get("warnings", [])]
    return lines


def _md_references_section(report):
    if not report["references"]:
        return []
    lines = ["", "## 設定画", "",
             "色を取った画素は `references/` の画像で確かめてください（左が切り出した設定画、右が色を取った画素。市松模様は背景として除いた所）。"
             "設定画が複数なら、欠けと余りはコマごとにいちばんよく説明する 1 枚と比べます。", ""]
    for ref in report["references"]:
        colors = "・".join(f"{c['hex']}（{c['share']:.0%}）" for c in ref["colors"])
        note = "（縁の色から切り抜いた推定）" if ref["estimated"] else ""
        image = f"・`{ref['cutout']}`" if ref.get("cutout") else ""
        lines.append(f"- {ref['label']}{note}{image}: 人物として使った画素 {ref['foreground_share']:.0%}。主な色 {colors}")
    for clip in report["clips"]:
        if (clip.get("extras") or {}).get("reference_shape"):
            from .reference_shape import text as shape_text
            lines.append(f"- {clip['id']} の形: {shape_text(clip['extras']['reference_shape'])}")
    return lines


def markdown(report, plan):
    lines = [f"# 生成動画の検品: {OVERALL[report['overall']]}（要確認 {report['summary']['events']} 件）", "",
             f"- 設定: `{report['config']}`（sha256 {report['config_sha256'][:12]}…）",
             *([f"- 実行: `{report['run']['id']}`（{report['run']['started_at']} 〜 {report['run']['finished_at']}。入力の sha256 は "
                "`inspect_report.json` の `run.inputs`、実行ごとの記録は `inspect_runs.json`）"] if report.get("run") else []),
             "- **検出が無いことは合格ではありません。** 異常かどうか・採否は人が見て決めます（数値は動画から測った値、VLM の指摘は推定）。",
             "- しきい値はどれも仮の値です（`docs/inspect.md`）。コマ番号は 0 始まりで、表の範囲は終わりのコマを含みます。",
             *([f"- **演出の時刻**（`cues`）と重なる出来事 {report['summary']['cues']['events_with_cue']} 件・重ならない出来事 "
                f"{report['summary']['cues']['events_without_cue']} 件"
                + (f"・演出の時刻を渡していないクリップの出来事 {report['summary']['cues']['events_unchecked']} 件"
                   if report['summary']['cues']['events_unchecked'] else "")
                + "。演出との重なりだけで異常は除外しません。未説明の信号を含む出来事を先に見てください。"]
               if report["summary"].get("cues") else []),
             ""]
    if "comparison" in report:
        delta = report["comparison"]
        lines += [f"## {comparison_text(delta)}", "",
                  "同じクリップの同じコマ範囲で信号等を比較。区間がずれると別件です。今回未検出でも解消したとは限りません。", ""]
        added, changed = set(delta["added"]), {pair["current"] for pair in delta["changed"]}
        for event in report["events"]:
            if event["id"] in added or event["id"] in changed:
                kind = "追加" if event["id"] in added else "変更"
                lines.append(f"- {kind} {event['id']}（{_frames_text(event['frames'])}）{_evidence_links(event)}")
        lines.append("")
    first = review_first(report["events"], thresholds=report.get("thresholds"))
    missing = sum(e.get("cue_context", {}).get("status") != "expected" for e in report["events"])
    lines += ["## 先に見る出来事", "", f"未説明の信号を含む {missing} 件のうち {len(first)} 件（最大 {REVIEW_FIRST_LIMIT} 件）。"
              "既存信号の閾値比（止まりは保持コマ数÷検出下限、設定画の色の欠けは欠落度）が大きい順の閲覧用一覧で、異常の確定や品質評価ではありません。"
              "全件は下の時刻順の表に残します。", ""]
    if first:
        lines += ["| ID | クリップ | コマ | 未説明の信号 | 内容 | 証拠 |", "| --- | --- | --- | --- | --- | --- |"]
        lines.extend(
            f"| {event['id']} | {event['clip']} | {_frames_text(event['frames'])} | {_unexplained(event)} | "
            f"{_cell(event['summary'])} | {_evidence_links(event)} |"
            for event in first
        )
    else:
        lines.append("該当する出来事はありません。演出と整合する候補も下の全件表で要確認のままです。")
    lines += _cued_section(report)
    if any(e.get("evidence_frames") for e in report["events"]):
        lines += ["", "証拠の crop は元解像度から余白つきで切り出し、長辺1280以下に縮小しています（小さい領域は拡大しません）。"
                  "全画面は長辺640以下。元の箱・画素数・縮小率・sha256 は JSON の `evidence_frames` にあります。"]
    if report.get("manual_sheets"):
        lines += ["", "## 未実施の検査を目視する", "",
                  "出来事が0件でも、見ていない検査があります。各クリップの検査区間を6等分したコマと動きの大きい最大2コマを並べました。"
                  "シートのSは等分、Mは動きの山。秒と元動画は隣のJSONで確認できます。"
                  "抜き出したコマの閲覧用で、区間全体の確認や検出性能を保証しません。", "",
                  "| クリップ | 未実施の検査 | コマ数 | 目視シート | コマと出所の記録 |", "| --- | --- | --- | --- | --- |"]
        for item in report["manual_sheets"]:
            skipped = "・".join(SKIP_LABELS.get(check, check) for check in item["skipped"])
            lines.append(f"| {item['clip']} | {skipped} | {item['frames']} | [開く]({item['path']}) | [JSON]({item['record']}) |")
    lines += _md_clips_and_events(report)
    if report["unused"]:
        lines += ["", "## 出力に出ない区間で見つけたもの", "",
                  f"dance の spec では使っていない元のコマで {len(report['unused'])} 件見つけました（一覧は inspect_report.json の unused）。"]
    lines += ["", "## 修正計画（提案。何も実行していません）", ""]
    if not plan["segments"]:
        lines.append("区間はありません。")
    else:
        lines += ["区間ごとに前後のコマ（anchors）と生成の素性（origin）を `fix_plan.json` に書きました。`mv inspect repair` に渡すと、使う手当てを見てから、部分だけ直した写しを作れます（docs/inspect.md）。", "",
                  "| 区間 | クリップ | 生成し直す元のコマ | 前後のコマ | 出来事 | 手当ての候補 |", "| --- | --- | --- | --- | --- | --- |"]
        for segment in plan["segments"]:
            anchors = "・".join(f"{side} {segment['anchors'][side]['frame']}" for side in ("before", "after") if segment["anchors"][side]) or "—"
            actions = "・".join(a["kind"] for a in segment["actions"])
            lines.append(f"| {segment['id']} | {segment['clip']} | {_frames_text(segment['source_frames'])} | {anchors} | "
                         f"{'・'.join(segment['events'])} | {actions} |")
    if report["skipped"]:
        lines += ["", "## 見ていない検査（未実施は合格ではありません）", ""]
        lines += [f"- {s['clip']}: {SKIP_LABELS.get(s['check'], s['check'])} — {s['reason']}" for s in report["skipped"]]
    if missing_extras := report.get("extras", {}).get("not_run", []):
        lines += ["", f"任意の検査のうち、設定の `extras` に無い {'・'.join(SKIP_LABELS[name] for name in missing_extras)} は動かしていません。"]
    if report.get("notes"):
        lines += ["", "## 注意", ""] + [f"- {note}" for note in report["notes"]]
    lines += _md_vlm_section(report["vlm"])
    lines += _md_references_section(report)
    return "\n".join(lines) + "\n"
