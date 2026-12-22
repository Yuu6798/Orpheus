"""動きの検品（check.animation）の報告を読む形にする所: 証拠の絵の一覧・読む用の表・わざと入れた破綻との照らし合わせ。

数えるのは animation_check.py。ここは、できた出来事の並べ方と書き方だけを持つ。
"""
from pathlib import Path

LABEL = {"penetration.arm_body": ("貫通", "腕が体に入る", "cm"), "penetration.arm_arm": ("貫通", "腕どうしが重なる", "cm"),
         "penetration.arm_leg": ("貫通", "腕が脚に入る", "cm"), "penetration.leg_leg": ("貫通", "脚どうしが重なる", "cm"),
         "penetration.body_cloth": ("貫通", "体が布を突き抜ける", "cm"), "penetration.floor": ("貫通", "足が床より下", "cm"),
         "penetration.hair_shoulder": ("貫通", "髪が肩・上腕・胸上部に入る", "cm"),
         "cloth.hem_tear": ("布", "兄弟鎖の間で布が伸びる", "cm"),
         "joint.wrist_bend": ("関節", "手首の曲げすぎ", "度"), "joint.wrist_twist": ("関節", "手首のねじれすぎ", "度"),
         "joint.neck": ("関節", "首の曲げすぎ", "度"), "joint.knee_back": ("関節", "ひざが逆に曲がる", "cm"),
         "motion.pop": ("飛び", "向きが 1 コマで飛ぶ", "度"), "motion.position_pop": ("飛び", "位置が 1 コマだけ飛ぶ", "cm"),
         "motion.jitter": ("震え", "小刻みに震える", "回"), "motion.foot_slide": ("足", "着いた足が滑る", "cm"),
         "motion.cut": ("切り替え", "全身が同じコマで切り替わる", "%")}
UNIT_ASCII = {"cm": "cm", "度": "deg", "回": "x", "%": "%"}   # 一覧の絵の字は ASCII だけ（書体に頼らない）
IMAGE_DIRECTORY = "img"                                       # 証拠の絵を置くフォルダ（報告と同じフォルダの中）


class SettingsError(ValueError):
    """パラメーターの誤り（工程は ToolError にして止める）。"""


# ---------------------------------------------------------------- 証拠の絵と読む用の表（検-6）
def evidence_events(events, max_images):
    """証拠の絵を描く出来事: 全身の切り替えを除き、severity の大きい順に max_images 件まで（同じなら報告の順）。"""
    return sorted((e for e in events if e["signal"] != "motion.cut"), key=lambda e: -e["severity"])[:max_images]


def table_markdown(report, image_dir=IMAGE_DIRECTORY):
    """読む用の表（Markdown）: 頭に、見つけた物と場所ごとのまとめ（severity の大きい順）、続けて出来事の一覧（時間の順。証拠の絵の名前）。
    リポジトリ外の試作の表と同じ形。終わりに、見なかった検査を足す。"""
    events, cfg = report["events"], report["thresholds"]
    f0, f1, fps = report["frames"][0], report["frames"][1], report["fps"]
    contact = "、".join("%s %d" % kv for kv in report.get("contact_frames", {}).items()) or "なし"
    lines = ["# 動きの検品の報告", "", "- 調べた物: `%s`" % report.get("blend", ""),
             "- コマ: %d〜%d（%.0f fps、%.2f 秒）" % (f0, f1, fps, (f1 - f0 + 1) / fps),
             "- 布として見た物: %s" % ("、".join(report.get("cloth_objects", [])) or "なし"),
             "- 出来事: %d 件（数と場所を出すだけ。異常と読むかは人が決める）" % len(events),
             "- 浅い接触（%g〜%g cm。出来事には挙げていない）のコマ数: %s" % (cfg["contact_min_m"] * 100, cfg["penetration_min_m"] * 100, contact),
             "", "## まとめ（見つけた物と場所ごと）", "", "| 見つけた物 | 場所 | 件数 | 合わせて何コマ | いちばん大きい値 | 最初に出る秒 |",
             "|---|---|---|---|---|---|"]
    groups = {}
    for event in events:
        groups.setdefault((event["title"], event["part"]), []).append(event)
    for (title, part), group in sorted(groups.items(), key=lambda kv: -max(x["severity"] for x in kv[1])):
        lines.append("| %s | %s | %d | %d | %.1f %s | %.2f |" % (title, part, len(group), sum(x["frames"][1] - x["frames"][0] + 1 for x in group),
                                                        max(x["peak_value"] for x in group), group[0]["unit"],
                                                        min(x["seconds"][0] for x in group)))
    lines += ["", "## 出来事の一覧（時間の順）", "", "| 番号 | 秒 | コマ | 種類 | 見つけた物 | 場所 | いちばん大きい所 | 絵 |", "|---|---|---|---|---|---|---|---|"]
    for event in events:
        a, b = event["frames"]
        seconds = "%.2f" % event["seconds"][0] if a == b else "%.2f〜%.2f" % tuple(event["seconds"])
        frames = "%d" % a if a == b else "%d〜%d" % (a, b)
        kind = event["kind"] + ("・一瞬" if event.get("momentary") else "")
        extra = "（%d 頂点）" % event["vertices"] if "vertices" in event else ""
        if "stretch_ratio" in event:
            extra = "（%.3f 倍）" % event["stretch_ratio"]
        images = " ".join("`%s/%s`" % (image_dir, name) for name in event.get("images", [])) or "—"
        lines.append("| %d | %s | %s | %s | %s | %s | %s %s%s（コマ %d） | %s |" % (
            event["id"], seconds, frames, kind, event["title"], event["part"], ("%.1f" % event["peak_value"]), event["unit"], extra,
            event["peak_frame"], images))
    if report.get("skipped"):
        lines += ["", "## 見なかった検査", ""] + ["- %s: %s" % (item["check"], item["reason"]) for item in report["skipped"]]
    return "\n".join(lines) + "\n"


def evidence_frame(name):
    """証拠の絵の名前（e<番号>_f<コマ>.jpg）のコマ。桁の数によらず、拡張子の前まで読む（10000 コマ目より後でも、負のコマでも）。"""
    return int(Path(name).stem.rsplit("_f", 1)[1])


def contact_sheets(report, folder, columns=6, rows=5, cell=300):
    """証拠の絵の一覧の絵（Pillow の画像の並び）。1 枚に rows 段まで、多ければ次の 1 枚へ。字は ASCII だけ（番号・秒・コマ・信号・値）。
    folder は証拠の絵のフォルダ。"""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=14)
    cells = [(event, name) for event in report["events"] for name in event.get("images", [])]
    sheets = []
    caption = 60
    for start in range(0, len(cells), columns * rows):
        chunk = cells[start:start + columns * rows]
        height = (len(chunk) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * cell, height * (cell + caption)), (24, 24, 26))
        draw = ImageDraw.Draw(sheet)
        for i, (event, name) in enumerate(chunk):
            with Image.open(Path(folder) / name) as image:
                tile = image.convert("RGB").resize((cell - 4, cell - 4), Image.LANCZOS)
            x, y = (i % columns) * cell, (i // columns) * (cell + caption)
            sheet.paste(tile, (x + 2, y + 2))
            frame = evidence_frame(name)
            seconds = (frame - report["frames"][0]) / report["fps"]
            draw.text((x + 4, y + cell), "#%d  %.2fs (f %d)%s" % (event["id"], seconds, frame, "  PEAK" if frame == event["peak_frame"] else ""),
                      fill=(255, 255, 0), font=font)
            draw.text((x + 4, y + cell + 18), "%s  %.1f %s" % (event["signal"], event["peak_value"], UNIT_ASCII[event["unit"]]),
                      fill=(235, 235, 235), font=font)
            draw.text((x + 4, y + cell + 36), "%s, %d frames" % (event["kind"] == "静的" and "static" or "dynamic",
                                                               event["frames"][1] - event["frames"][0] + 1), fill=(190, 190, 190), font=font)
        sheets.append(sheet)
    return sheets


# ---------------------------------------------------------------- わざと入れた破綻との照らし合わせ（検-7）
def expected_faults(expected):
    """わざと入れた破綻の一覧（motion.inject_faults の expected。{"faults": [{name, frames: [最初, 最後], signals: [...], part: [...]}]}）を
    確かめて、faults の並びを返す。"""
    faults = expected.get("faults") if isinstance(expected, dict) else None
    if not isinstance(faults, list) or not faults:
        raise SettingsError("expected は {\"faults\": [...]} の形にしてください（入れた破綻の並び）")
    for k, fault in enumerate(faults):
        frames = fault.get("frames") if isinstance(fault, dict) else None
        if (not isinstance(fault, dict) or not isinstance(fault.get("name"), str) or not isinstance(frames, list) or len(frames) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in frames) or frames[0] > frames[1]
                or not isinstance(fault.get("signals"), list) or not fault["signals"] or not all(s in LABEL for s in fault["signals"])
                or not isinstance(fault.get("part", []), list) or not all(isinstance(p, str) for p in fault.get("part", []))):
            raise SettingsError(f"expected の faults[{k}] は name・frames（[最初, 最後]）・signals（信号の名前）・part（場所の言葉）にしてください: "
                                f"{fault!r}")
    return faults


def match_expected(events, faults):
    """入れた破綻ごとに、見つけた出来事を照らし合わせる（試作と同じ決め方）: 信号が signals のどれかで、コマが前後 1 コマの余裕で重なり、
    場所の言葉に part のどれかを含む出来事。返す: {faults: [{name, frames, signals, found: [出来事の id]}], found, total, others: [id]}。"""
    rows, used, found = [], set(), 0
    for fault in faults:
        match = [e for e in events if e["signal"] in fault["signals"] and e["frames"][0] <= fault["frames"][1] + 1
                 and e["frames"][1] >= fault["frames"][0] - 1 and (not fault.get("part") or any(k in e["part"] for k in fault["part"]))]
        used.update(e["id"] for e in match)
        found += bool(match)
        rows.append({"name": fault["name"], "frames": list(fault["frames"]), "signals": list(fault["signals"]),
                     "part": list(fault.get("part", [])), "found": [e["id"] for e in match]})
    return {"faults": rows, "found": found, "total": len(rows), "others": [e["id"] for e in events if e["id"] not in used]}


def expected_markdown(report):
    """わざと入れた破綻と、見つけた出来事の照らし合わせの表（Markdown。試作の表と同じ形）。"""
    events = {e["id"]: e for e in report["events"]}
    matched = report["expected"]
    out = ["# わざと入れた破綻と、見つけた出来事の照らし合わせ", "", "| 入れた破綻 | 入れたコマ | 期待する種類 | 見つけたか | 見つけた出来事 |",
           "|---|---|---|---|---|"]
    for row in matched["faults"]:
        found = [events[i] for i in row["found"]]
        out.append("| %s | %d〜%d | %s | %s | %s |" % (
            row["name"], row["frames"][0], row["frames"][1], "・".join(row["signals"]), "見つけた" if found else "**見落とし**",
            "、".join("#%d %s %s %.1f%s（%d〜%d）" % (e["id"], e["title"], e["part"], e["peak_value"], e["unit"], *e["frames"]) for e in found)
            or "—"))
    rest = [events[i] for i in matched["others"]]
    out += ["", "入れた %d 件のうち、見つけたのは %d 件。" % (matched["total"], matched["found"]), "",
            "## 入れていない所で挙がった出来事（%d 件）" % len(rest), ""]
    out += ["- #%d %.2f 秒（コマ %d〜%d） %s／%s %.1f%s" % (e["id"], e["seconds"][0], e["frames"][0], e["frames"][1], e["title"], e["part"],
                                                    e["peak_value"], e["unit"]) for e in rest]
    return "\n".join(out) + "\n"
