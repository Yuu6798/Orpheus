"""The sheet as a table to read, beat by beat: what is declared, before anything is calculated.

It is written in Japanese like the review page. Whoever judges the finished dance compares it with this table, and a
movement that is not in the table is not claimed.
"""

import numpy as np

from .sheet import SCHEMA

SIDE = {"R": "右", "L": "左"}
AHEAD = 0.3  # a row up to this many beats before a count is written to that count


def _number(v, digits=2):
    text = f"{v:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _on_floor(r):
    """What a foot does that stays on the floor."""
    if any(r["move"]):
        return "滑らせる"
    if r["heel"] < 0 or r.get("around") is not None:
        return "かかとで回る"
    if r["heel"] or not r["hold"]:
        return "母趾球で回る"
    return "つま先を上げる" if r["hold"] < 0 else "かかとを上げる"


def _feet(score):
    """Where and when every foot leaves and lands. Swings belong to their landing, turns on the floor to their start."""
    out = []
    for r in score["feet"]["swings"]:
        to = f"({_number(r['xy'][0])}, {_number(r['xy'][1])}) 向き {_number(r['yaw'], 0)}°"
        on = "" if not r.get("stay") else "かかとで" if r["stay"] < 0 else "母趾球で"
        text = f"{SIDE[r['side']]}足 {_number(r['start'])}→{_number(r['end'])} {on}着地 {to}"
        out.append((r["end"], f"{text}：{r['name'].split()[0]}"))
    for r in score["feet"]["slides"]:
        text = f"{SIDE[r['side']]}足 {_number(r['start'])}→{_number(r['end'])} 床につけたまま{_on_floor(r)}"
        out.append((r["start"], f"{text}：{r['name'].split()[0]}"))
    return out


def _arms(sheet, side):
    for r in sheet.get("arms") or []:
        if side in r["arm"]:
            kept = f"、{_number(r['until'])} 拍まで保つ" if "until" in r else ""
            yield r["beat"], f"{_number(r['beat'])} {r['pose']}（{r.get('how', 'pass')}{kept}）"


def _body(sheet):
    turns = ("facing", "向き"), ("twist", "ひねり"), ("tilt", "傾き")
    for r in sheet.get("hips") or []:
        turned = "".join(f"、{word} {_number(r[k], 0)}°" for k, word in turns if r.get(k))
        yield r["beat"], f"{_number(r['beat'])} 腰 {_number(r.get('height_cm', 0), 1)} cm{turned}"
    for r in sheet.get("chest") or []:
        angles = "/".join(_number(r.get(k, 0), 0) for k in ("yaw", "lean", "open"))
        yield r["beat"], f"{_number(r['beat'])} 胸 {angles}"
    for r in sheet.get("face") or []:
        yield r["beat"], f"{_number(r['beat'])} 顔 {_number(r.get('yaw', 0), 0)}°"


def table(sheet, score, fps):
    """Markdown. ``score`` is the same sheet after ``sheet.compiled``."""
    seconds = sheet["beats"] * 60 / sheet["bpm"]
    start = score["origin"]
    first, end = int(np.floor(start + AHEAD)), int(np.floor(start + sheet["beats"] + AHEAD))
    columns = [_feet(score), *(list(_arms(sheet, s)) for s in "RL"), sorted(_body(sheet))]
    size = f"{_number(sheet['bpm'], 3)} BPM、{_number(sheet['beats'], 3)} 拍（{_number(start, 3)} 拍から）"
    lines = [
        f"# {sheet.get('title', '踊り')}：拍ごとの申告",
        "",
        f"{size}、{_number(seconds)} 秒、{round(seconds * float(fps))} コマ。",
        "左右は踊り手から見た向き。床の位置は m（x は踊り手の左、y の負が正面）。胸は ひねり/左への傾き/起こし（度）。",
        "",
        "|拍|秒|足|右腕|左腕|腰・胸・顔|",
        "|---:|---:|---|---|---|---|",
    ]
    for beat in range(first, end + 1):
        cells = [[text for at, text in rows if np.floor(at + AHEAD) == beat] for rows in columns]
        if any(cells):
            at = _number((beat - start) * 60 / sheet["bpm"])
            lines.append("|".join(["", str(beat), at, *("<br>".join(c) or "—" for c in cells), ""]))
    stops = [f"{_number(a)}〜{_number(b)} 拍" for a, b in score["stops"]]
    lines += ["", f"全身が止まる所：{'、'.join(stops) or 'なし'}。", "", f"元の譜面の書式：`{SCHEMA}`。"]
    return "\n".join(lines) + "\n"
