"""LRC（行・拡張）と ASS のカラオケの読み書き。中間形式（lyric_timing）の行と行き来する。

LRC の [offset:ミリ秒] は、広く使われる約束（正の値で歌詞が早く出る）で時刻に入れる。拡張 LRC は語の頭と終わりに
<mm:ss.xx> を書き、終わりの印は次の印とのあいだに字が無いことで見分ける。ASS は \\k・\\K・\\kf・\\ko（1/100 秒）を読む。
"""
import re

from .io import PipelineError

_STAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
_WORD = re.compile(r"<(\d+):(\d+(?:\.\d+)?)>")
_TAG = re.compile(r"\[([A-Za-z#]+):([^\]]*)\]\s*")
KARAOKE = ("kf", "k")


def _clock(minutes, seconds, where):
    try:
        return int(minutes) * 60 + float(seconds)
    except (OverflowError, ValueError) as error:
        raise PipelineError(f"{where} の時刻が大きすぎます") from error


def _words(text, start, shift, where):
    """(タグを外した本文, 語の並び)。タグの無い本文は語を作らない。"""
    marks = list(_WORD.finditer(text))
    if not marks:
        return text.strip(), []
    words, tail = [], text[:marks[0].start()]
    if tail.strip():
        words.append({"text": tail.lstrip(), "start_s": start})
    for mark, following in zip(marks, [*marks[1:], None]):
        at = _clock(mark[1], mark[2], where) + shift
        piece = text[mark.end():following.start() if following else len(text)]
        if piece.strip():
            words.append({"text": piece, "start_s": at})
        elif words:
            words[-1]["text"] += piece
            words[-1].setdefault("end_s", at)
    if not words:
        return "", []
    words[0]["text"], words[-1]["text"] = words[0]["text"].lstrip(), words[-1]["text"].rstrip()
    if any(a["start_s"] > b["start_s"] for a, b in zip(words, words[1:])) or any(
            w.get("end_s", w["start_s"]) < w["start_s"] for w in words):
        raise PipelineError(f"{where} の語の時刻が前後しています")
    return "".join(w["text"] for w in words), words


def read_lrc(text):
    """(行の並び, 情報の欄, 注意)。行は {text, start_s, end_s, words}。終わりの印（空の行）は直前の行の end_s にする。

    並びはファイルの順のまま。1 行に時刻が 2 つ以上あるファイルだけは、行を時刻の順に並べ、印も時刻で当てる。"""
    lines, tags, notes, shift = [], {}, [], 0.0
    raws = text.lstrip("\ufeff").splitlines()
    for number, raw in enumerate(raws, 1):
        found = _TAG.fullmatch(raw.strip())
        if found:
            if found[1].lower() == "offset":
                try:
                    shift = -int(found[2].strip() or 0) / 1000 + 0.0
                except ValueError as error:
                    raise PipelineError(f"LRC の {number} 行目の offset はミリ秒の整数にしてください") from error
                if shift:
                    notes.append(f"[offset:{found[2].strip()}] を時刻に入れました（正の値は歌詞を早く出す約束。{shift:+.3f} 秒）")
            else:
                tags[found[1]] = found[2].strip()
    ends, repeated = [], False
    for number, raw in enumerate(raws, 1):
        rest, starts = raw.strip(), []
        while found := _STAMP.match(rest):
            starts.append(found)
            rest = rest[found.end():].lstrip() if _STAMP.match(rest[found.end():].lstrip()) else rest[found.end():]
        where = f"LRC の {number} 行目"
        times = [_clock(m[1], m[2], where) + shift for m in starts]
        if any(t < 0 for t in times):
            raise PipelineError(f"{where} の時刻が offset を入れると 0 秒より前になります")
        repeated = repeated or len(times) > 1
        if times and not rest.strip():
            ends += times
            if lines and lines[-1]["end_s"] is None:
                lines[-1]["end_s"] = times[0]
            continue
        for start in times:
            body, words = _words(rest, start, shift + start - times[0], where)
            if body:
                lines.append({"text": body, "start_s": start, "end_s": None, "words": words})
    if repeated:
        lines.sort(key=lambda line: line["start_s"])
        for index, line in enumerate(lines):
            after = lines[index + 1]["start_s"] if index + 1 < len(lines) else float("inf")
            line["end_s"] = next((t for t in sorted(ends) if line["start_s"] < t <= after), None)
    for line in lines:
        if line["end_s"] is None and line["words"] and "end_s" in line["words"][-1]:
            line["end_s"] = line["words"][-1]["end_s"]
    return lines, tags, notes


def _centi(seconds):
    return round(seconds * 100)


def _stamp(centi):
    return f"{centi // 6000:02d}:{centi % 6000 // 100:02d}.{centi % 100:02d}"


def _single_row(line):
    if "\n" in line["text"]:
        raise PipelineError(f"行 {line['id']} の改行は LRC に書けません。先に行を分けてください")
    return line["text"]


def write_lrc(lines, tags, *, words=False):
    """行 LRC。words なら語の時刻も書く（拡張 LRC）。時刻は 1/100 秒。

    次の行の頭と同じ終わりも印を書く。省くと、続く行の終わりと、語より後まで続く行の終わりが読み直せない。"""
    out = [f"[{key}:{value}]" for key, value in tags.items()]
    ordered = sorted(lines, key=lambda line: line["start_s"])
    for index, line in enumerate(ordered):
        start = _centi(line["start_s"])
        following = _centi(ordered[index + 1]["start_s"]) if index + 1 < len(ordered) else None
        end = None if line["end_s"] is None else _centi(line["end_s"])
        if following is not None and (following <= start or (end is not None and end > following)):
            raise PipelineError(f"行 {line['id']} と {ordered[index + 1]['id']} が重なります。LRC は行を重ねられないので、"
                                "--track で 1 つのパートを選ぶか ASS に書いてください")
        body = _single_row(line)
        if words and line.get("words"):
            body, previous = "", None
            for word in line["words"]:
                if word.get("start_s") is None:
                    raise PipelineError(f"行 {line['id']} に時刻の無い語があるので拡張 LRC に書けません（--to lrc なら行だけを書けます）")
                at = _centi(word["start_s"])
                if previous is not None and at < previous:
                    raise PipelineError(f"行 {line['id']} の語の時刻が前後しています")
                body += f"<{_stamp(at)}>{word['text']}"
                previous = at
                if word.get("end_s") is not None:
                    previous = max(at, _centi(word["end_s"]))
                    body += f"<{_stamp(previous)}>"
        out.append(f"[{_stamp(start)}]{body}")
        if end is not None:
            out.append(f"[{_stamp(end)}]")
    return "\n".join(out) + "\n"


# ---- ASS ------------------------------------------------------------------------------------

_EVENT = ("layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text")
_BLOCK = re.compile(r"\{([^}]*)\}")
_K = re.compile(r"\\(?:kf|ko|kt|k|K)(\d+(?:\.\d+)?)")


def _ass_clock(value, where):
    found = re.fullmatch(r"\s*(\d+):(\d+):(\d+(?:\.\d+)?)\s*", value)
    if not found:
        raise PipelineError(f"{where} の時刻を H:MM:SS.cc の形にしてください: {value!r}")
    return int(found[1]) * 3600 + _clock(found[2], found[3], where)


def _plain(text):
    return re.sub(r"\\[Nn]", "\n", text).replace("\\h", "\u00a0")


def _ass_text(raw, start, dropped):
    """(本文, 語の並び)。カラオケのタグの間が 1 語。字の無いタグは間（休み）。"""
    parts, position, waiting = [], 0, None        # waiting は、まだ字の来ていないカラオケの長さ
    lead = ""
    for block in _BLOCK.finditer(raw):
        chunk = _plain(raw[position:block.start()])
        position = block.end()
        tags = _K.findall(block[1])
        if waiting is None:
            lead += chunk
        elif chunk or tags:
            parts.append((waiting, chunk))
            waiting = 0.0                         # 色などのタグの後も、同じ語が続く
        if re.search(r"\\kt", block[1]):
            raise PipelineError("ASS の \\kt（時刻の飛び）には対応していません")
        if _K.sub("", block[1]).strip():
            dropped.append(block[0])
        if tags:
            parts += [(float(value), "") for value in tags[:-1]]
            waiting = float(tags[-1])
    rest = _plain(raw[position:])
    if waiting is None:
        return (lead + rest).strip(), []
    parts.append((waiting, rest))
    clock, words = _centi(start), []
    if lead.strip():
        words.append({"text": lead, "start_s": clock / 100, "end_s": clock / 100})
    for length, chunk in parts:
        if chunk and words and length == 0:
            words[-1]["text"] += chunk
        elif chunk.strip():
            words.append({"text": chunk, "start_s": clock / 100, "end_s": (clock + length) / 100})
        elif chunk and words:
            words[-1]["text"] += chunk
        clock += length
    if words:
        words[0]["text"], words[-1]["text"] = words[0]["text"].lstrip(), words[-1]["text"].rstrip()
    return "".join(w["text"] for w in words), words


def read_ass(text):
    """(行の並び, 情報の欄, 注意)。Dialogue だけを読む。Name（無ければ、複数の Style があるとき Style）をパートの名前にする。"""
    section, order, rows, dropped, tags = "", None, [], [], {}
    for number, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line.lower()
            continue
        key, _, value = line.partition(":")
        if section == "[script info]" and key == "Title" and value.strip():
            tags["ti"] = value.strip()
        if section != "[events]":
            continue
        if key == "Format":
            order = [name.strip().lower() for name in value.split(",")]
        elif key == "Dialogue":
            names = order or list(_EVENT)
            cells = dict(zip(names, value.split(",", len(names) - 1)))
            where = f"ASS の {number} 行目"
            if not {"start", "end", "text"} <= cells.keys() or names[-1] != "text":
                raise PipelineError(f"{where} の欄が Format と合いません")
            start, end = _ass_clock(cells["start"], where), _ass_clock(cells["end"], where)
            if end < start:
                raise PipelineError(f"{where} の終わりが始まりより前です")
            body, words = _ass_text(cells["text"], start, dropped)
            if body:
                rows.append(({"text": body, "start_s": start, "end_s": end, "words": words},
                             cells.get("name", "").strip(), cells.get("style", "").strip()))
    styles = {style for _, _, style in rows}
    lines = []
    for line, name, style in sorted(rows, key=lambda row: row[0]["start_s"]):
        track = name or (style if len(styles) > 1 else "")
        lines.append({**line, **({"track": track} if track else {})})
    notes = [f"カラオケ以外の装飾タグ {len(dropped)} 個（{dropped[0]} など）は読みません"] if dropped else []
    return lines, tags, notes


def _ass_stamp(centi):
    return f"{centi // 360000}:{centi // 6000 % 60:02d}:{centi % 6000 // 100:02d}.{centi % 100:02d}"


def _ass_body(line, karaoke):
    text = line["text"]
    if any(char in text for char in "{}\\"):
        raise PipelineError(f"行 {line['id']} の {{ }} \\ は ASS の命令と区別できないので書けません")
    if not line.get("words"):
        return text.replace("\n", "\\N").replace("\u00a0", "\\h")
    clock, out = _centi(line["start_s"]), []
    for word in line["words"]:
        if word.get("start_s") is None or word.get("end_s") is None:
            raise PipelineError(f"行 {line['id']} の語「{word['text'].strip()}」に始まりか終わりが無いので、カラオケの長さを書けません")
        begin, end = _centi(word["start_s"]), _centi(word["end_s"])
        if begin < clock:
            raise PipelineError(f"行 {line['id']} の語「{word['text'].strip()}」が前の語か行の頭と重なります")
        if begin > clock:
            out.append(f"{{\\k{begin - clock}}}")          # 休み。長さの足し算がずれないように 1/100 秒の位置どうしで引く
        end = max(begin, end)
        out.append(f"{{\\{karaoke}{end - begin}}}{word['text']}".replace("\n", "\\N").replace("\u00a0", "\\h"))
        clock = end
    return "".join(out)


def write_ass(lines, tags, *, size=(1920, 1080), font="Noto Sans CJK JP", karaoke="kf"):
    """パートごとに Style と Layer を分けて書く。1 番目は下、2 番目は上、3 番目からは中央。"""
    if karaoke not in KARAOKE:
        raise PipelineError("カラオケの種類は kf（左から流す）か k（一度に変える）にしてください")
    tracks = list(dict.fromkeys(line.get("track") for line in lines))
    names = {track: f"Lyric{index + 1}" for index, track in enumerate(tracks)}
    for track in tracks:
        if track and ("," in track or "\n" in track):
            raise PipelineError(f"パートの名前に , や改行は使えません: {track!r}")
    points, margin = round(min(size) * .075), round(size[1] * .07)
    out = ["[Script Info]", *([f"Title: {tags['ti']}"] if tags.get("ti") else []), "ScriptType: v4.00+",
           f"PlayResX: {size[0]}", f"PlayResY: {size[1]}", "WrapStyle: 2", "ScaledBorderAndShadow: yes", "YCbCr Matrix: TV.709", "",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
           "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"]
    for index, track in enumerate(tracks):       # Primary = 歌った後の色、Secondary = 歌う前の色
        out.append(f"Style: {names[track]},{font},{points},&H0096DAFF,&H00FFFFFF,&H00241810,&H80000000,0,0,0,0,100,100,0,0,1,"
                   f"{max(1, points // 16)},0,{(2, 8, 5)[min(index, 2)]},{margin},{margin},{margin},1")
    out += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for line in sorted(lines, key=lambda row: row["start_s"]):
        if line["end_s"] is None:
            raise PipelineError(f"行 {line['id']} の終わりの時刻が無いので ASS に書けません")
        track = line.get("track")
        out.append(f"Dialogue: {tracks.index(track)},{_ass_stamp(_centi(line['start_s']))},{_ass_stamp(_centi(line['end_s']))},"
                   f"{names[track]},{track or ''},0,0,0,,{_ass_body(line, karaoke)}")
    return "\n".join(out) + "\n"
