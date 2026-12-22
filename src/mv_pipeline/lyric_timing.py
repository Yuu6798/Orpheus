"""歌詞の時刻の中間形式 lyric-timing/0.1 と、道具ごとの JSON・LRC・ASS との相互変換（`mv lyrics convert`）。

    {"schema_version": "lyric-timing/0.1", "audio_sha256": null, "tags": {}, "lines": [
      {"id": "lyric-001", "text": "窓の向こうへ", "start_s": 1.0, "end_s": 3.0, "timing_source": "model", "track": "main",
       "words": [{"text": "窓", "start_s": 1.0, "end_s": 1.4}, …], "mora": [["ma", 1.0, 1.2], …], "glyphs": [1.0, 1.4, …]}]}

欄は書いてあるものだけを持つ。時刻の無い行は start_s・end_s が null。timing_source は analysis と同じ model / interpolated /
manual / unknown に、出所を書かない形式から読んだ unstated を足したもの（確定や実測とは扱わない）。形式ごとの見た目の設定は
extra[形式名] に残し、同じ形式へ書くときだけ戻す。書き出したファイルを読み直して元と比べ、失われた欄を数で返す。

形式は contracts/ の外（この module が正）。
"""
import copy
import json
import re
from collections import Counter
from itertools import chain, count
from pathlib import Path

from . import lyric_text_formats, validate
from .io import PipelineError, read_json, sha256
from .validate import require

SCHEMA = "lyric-timing/0.1"
SOURCES = ("model", "interpolated", "manual", "unknown", "unstated")
LINE = ("id", "text", "start_s", "end_s", "section", "track", "timing_source", "review_status", "confidence", "words", "mora", "glyphs")
_WORD = {"t": "start_s", "end": "end_s"}


def _seconds(value, where):
    if value is None:
        return None
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1e9,
            f"{where} の時刻は 0 以上の秒にしてください")
    return float(value)


def _row(raw, index, kind, *, names=None, known=()):
    """形式の行 → 中間形式の行。names は 形式の欄 → 中間形式の欄。知らない欄は extra に残し、known は捨てる。"""
    require(isinstance(raw, dict), f"{index} 行目が JSON のオブジェクトではありません")
    names = {**{key: key for key in LINE}, **(names or {})}
    line, extra = {}, {}
    for key, value in raw.items():
        if key in names and names[key] not in line:
            line[names[key]] = copy.deepcopy(value)
        elif key not in known:
            extra[key] = copy.deepcopy(value)
    line["id"] = str(line.get("id") or f"lyric-{index:03d}")
    require(isinstance(line.get("text"), str) and line["text"].strip(), f"{line['id']} に本文 text がありません")
    for key in ("start_s", "end_s"):
        line[key] = _seconds(line.get(key), line["id"])
    if extra:
        line["extra"] = {kind: extra}
    return line


def _words(line, *, silent=()):
    """語の欄をそろえる。silent は秒を推した語の番号（0 始まり）。"""
    words = line.pop("words", None)
    if not words:
        return line
    out = []
    for number, word in enumerate(words):
        require(isinstance(word, dict) and isinstance(word.get("text"), str), f"{line['id']} の {number + 1} 番目の語に text がありません")
        item = {_WORD.get(key, key): value for key, value in word.items()}
        for key in ("start_s", "end_s"):
            if key in item:
                item[key] = _seconds(item[key], f"{line['id']} の語「{word['text']}」")
        if number in silent:
            item["timing_source"] = "interpolated"
        out.append(item)
    line["words"] = out
    return line


# ---- 読む ------------------------------------------------------------------------------------

def _lines_of(data, *path):
    for key in path:
        data = data.get(key) if isinstance(data, dict) else None
    require(isinstance(data, list) and data, "歌詞の行がありません")
    return data


def _read_timing(data, _):
    lines = []
    for index, raw in enumerate(_lines_of(data, "lines"), 1):
        require(isinstance(raw, dict), f"{index} 行目が JSON のオブジェクトではありません")
        extra = copy.deepcopy(raw.get("extra"))
        line = _row({key: value for key, value in raw.items() if key != "extra"}, index, "timing")
        if extra:
            line["extra"] = extra
        require(line.get("timing_source", "unknown") in SOURCES, f"{line['id']}.timing_source は {', '.join(SOURCES)} から選んでください")
        lines.append(_words(line))
    return {"audio_sha256": data.get("audio_sha256"), "tags": dict(data.get("tags") or {}), "lines": lines}, []


def _read_analysis(data, _):
    rows = [_row(raw, i, "analysis") for i, raw in enumerate(_lines_of(data, "lyrics"), 1)]
    return {"audio_sha256": data["audio"]["sha256"], "lines": rows}, []


def _read_timings(data, _):
    """手直しの時刻表と、同期器の共通形式。offset_s は時刻に足す。"""
    offset = data.get("offset_s", 0)
    rows = []
    for index, raw in enumerate(_lines_of(data, "lyrics"), 1):
        line = _row(raw, index, "alignment", known=("reason", "match_ratio"))
        for key in ("start_s", "end_s"):
            line[key] = None if line[key] is None else line[key] + offset
        line.setdefault("timing_source", ("model" if "tool" in data else "manual") if line["start_s"] is not None else "unknown")
        rows.append(line)
    notes = [f"offset_s {offset:+g} 秒を時刻に足しました"] if offset else []
    return {"audio_sha256": data.get("audio_sha256"), "lines": rows}, notes


def _read_props(data, _):
    fps, rows = data["fps"], []
    for index, raw in enumerate([*_lines_of(data, "lines"), *data.get("untimed", [])], 1):
        line = _row({k: v for k, v in raw.items() if k not in ("start_frame", "end_frame")}, index, "remotion-props")
        if "start_frame" in raw:
            line.update(start_s=raw["start_frame"] / fps, end_s=raw["end_frame"] / fps)
        rows.append(line)
    return {"audio_sha256": (data.get("sources") or {}).get("audio_sha256"), "lines": rows}, [
        f"コマ番号を {fps} fps のコマの頭の秒に直しました（元の秒とは最大 1 コマ違います）"]


def _read_words(data, _):
    rows = []
    for index, raw in enumerate(_lines_of(data, "lines") if isinstance(data, dict) else data, 1):
        line = _row(raw, index, "words", names={"start": "start_s", "end": "end_s"},
                    known=("reason", "match_ratio", "suggestion", "interpolated_words"))
        rows.append(_words(line, silent=raw.get("interpolated_words") or ()))
    return {"audio_sha256": data.get("audio_sha256") if isinstance(data, dict) else None, "lines": rows}, []


def _read_cues(data, _):
    """発音・字の台本の配列。行の始まりと終わりが無ければ、最初と最後の音から取る。"""
    rows = []
    for index, raw in enumerate(data, 1):
        line = _row(raw, index, "cues", names={"start": "start_s", "end": "end_s"})
        if line["end_s"] is None and "stop" in raw:
            line["end_s"] = _seconds(raw["stop"], line["id"])
        mora, glyphs = line.get("mora") or [], line.get("glyphs") or []
        starts = [*glyphs[:1], *[note[1] for note in mora[:1]]]
        if line["start_s"] is None and starts:
            line["start_s"] = float(min(starts))
        if line["end_s"] is None and mora:
            line["end_s"] = float(mora[-1][2])
        rows.append(line)
    return {"lines": rows}, []


def _reader(key, kind):
    def read(data, _):
        raws = _lines_of(data, key) if isinstance(data, dict) else data
        rows = [_words(_row(raw, i, kind, names={"start": "start_s", "end": "end_s"})) for i, raw in enumerate(raws, 1)]
        return {"lines": rows}, []
    return read


def _read_dance(data, path):
    raws, notes = _lines_of(data, "lyrics", "lines"), []
    if any(isinstance(value, dict) for row in raws for value in (
            row.get("start"), row.get("end"), *[word.get(key) for word in row.get("words", []) for key in ("t", "end")])):
        from .dance.spec import parse_spec
        solved = parse_spec(data, path.parent).data["lyrics"]["lines"]
        raws = copy.deepcopy(raws)
        for row, line in zip(raws, solved, strict=True):
            row.update(start=line["start"], end=line["end"])
            for word, done in zip(row.get("words", []), line["words"]):
                word.update({key: done[key] for key in ("t", "end") if key in done and key in word})
        notes.append("拍で書いた時刻を、spec の拍から秒に直しました")
    return {"lines": _reader("lines", "dance")({"lines": raws}, path)[0]["lines"]}, notes


def _read_lrc(text):
    """終わりの分からない行は、続く行の約束（mv export subtitles も同じ）に従って次の行の頭までとし、数を注意に残す。"""
    rows, tags, notes = lyric_text_formats.read_lrc(text)
    starts, filled = sorted({row["start_s"] for row in rows}), 0
    for row in rows:
        if row["end_s"] is None and row["start_s"] < starts[-1]:
            row["end_s"] = starts[starts.index(row["start_s"]) + 1]
            filled += 1
    if filled:
        notes.append(f"終わりの印が無い {filled} 行は、次の行の頭を終わりとみなしました（推定）")
    return rows, tags, notes


def _text_reader(parse):
    def read(text, _):
        rows, tags, notes = parse(text)
        lines = [{"id": f"lyric-{index:03d}", **{k: v for k, v in row.items() if k != "words" or v}} for index, row in enumerate(rows, 1)]
        return {"tags": tags, "lines": lines}, notes
    return read


READERS = {
    "timing": _read_timing, "analysis": _read_analysis, "alignment": _read_timings, "timings": _read_timings,
    "remotion-props": _read_props, "words": _read_words, "cues": _read_cues, "fx-draft": _reader("lines", "fx-draft"),
    "story": _reader("lyrics", "story"), "dance": _read_dance, "lines": _reader("lines", "lines"),
    "lrc": _text_reader(_read_lrc), "elrc": _text_reader(_read_lrc),
    "ass": _text_reader(lyric_text_formats.read_ass),
}


def detect(data, path):
    """中身から形式を決める。決まらなければ --from を求める。"""
    suffix = Path(path).suffix.lower()
    if suffix in (".lrc", ".elrc", ".ass", ".ssa"):
        return "ass" if suffix in (".ass", ".ssa") else "lrc"
    if isinstance(data, dict):
        version = str(data.get("schema_version", ""))
        if version == SCHEMA:
            return "timing"
        if version.startswith("remotion-props/"):
            return "remotion-props"
        if version.startswith("dance-shot/") or isinstance(data.get("lyrics"), dict):
            return "dance"
        if isinstance(data.get("lyrics"), list):
            if isinstance(data.get("audio"), dict):
                return "analysis"
            return "alignment" if "tool" in data else "timings" if "audio_sha256" in data else "story"
        rows = data.get("lines")
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            return "fx-draft" if "start_s" in rows[0] else "words"
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return "cues" if any("glyphs" in row or "mora" in row for row in data if isinstance(row, dict)) else "lines"
    raise PipelineError(f"{Path(path).name} の形式を中身から決められません。--from で指定してください（{', '.join(READERS)}）")


def load(path, kind=None):
    """(中間形式, 形式名, 注意)。フォルダーなら analysis.json を読む。"""
    path = Path(path)
    path = path / "analysis.json" if path.is_dir() else path
    require(path.is_file(), f"歌詞のファイルが見つかりません: {path}")
    text = path.suffix.lower() in (".lrc", ".elrc", ".ass", ".ssa") or kind in ("lrc", "elrc", "ass")
    try:
        data = path.read_text(encoding="utf-8-sig") if text else read_json(path)
    except UnicodeDecodeError as error:
        raise PipelineError(f"歌詞を UTF-8 で保存してください: {path}") from error
    kind = kind or detect(data, path)
    try:
        doc, notes = READERS[kind](data, path)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise PipelineError(f"{path.name} を {kind} の形式として読めません（{type(error).__name__}: {error}）") from error
    require(doc["lines"], f"{path.name} に歌詞の行がありません")
    validate.unique(doc["lines"], "id")
    for line in doc["lines"]:
        line.setdefault("timing_source", "unknown" if line["start_s"] is None else "unstated")
        if line["start_s"] is not None and line["end_s"] is not None:
            require(line["start_s"] <= line["end_s"], f"{line['id']} の終わりが始まりより前です")
    return {"schema_version": SCHEMA, "audio_sha256": doc.get("audio_sha256"), "tags": doc.get("tags", {}), "lines": doc["lines"]}, kind, notes


# ---- 書く ------------------------------------------------------------------------------------

def _own(line, kind):
    return copy.deepcopy(line.get("extra", {}).get(kind, {}))


def _pick(line, *keys):
    return {key: line[key] for key in keys if line.get(key) is not None}


def _source(line, options):
    """出所を書かなければならない形式で、出所の無い時刻を実測とみなさない。"""
    if line["timing_source"] == "unstated":
        return options.get("timing_source") or "interpolated"
    return line["timing_source"]


def _sourced(line, options):
    """analysis と同期の共通形式の時刻。unknown は時刻を持てない。"""
    source = _source(line, options)
    if source == "unknown" or line["start_s"] is None or line["end_s"] is None:
        return {"start_s": None, "end_s": None, "timing_source": "unknown"}
    return {"start_s": line["start_s"], "end_s": line["end_s"], "timing_source": source}


def _timed(doc):
    rows = [line for line in doc["lines"] if line["start_s"] is not None]
    require(rows, "時刻のある行が 1 つもありません")
    return rows


def _ended(doc):
    rows = _timed(doc)
    for line in rows:
        require(line["end_s"] is not None, f"{line['id']} に終わりの時刻がありません")
    return rows


def _write_analysis(doc, options):
    base = copy.deepcopy(options["base"])
    rows, lines = base["lyrics"], doc["lines"]
    require(len(lines) == len(rows), f"行の数が --base と違います（{len(lines)} / {len(rows)}）")
    by_id = {line["id"]: line for line in lines}
    if all(row["id"] in by_id for row in rows):
        lines = [by_id[row["id"]] for row in rows]
    for row, line in zip(rows, lines, strict=True):
        require(line["text"] == row["text"], f"--base の {row['id']} と本文が違います: {line['text']!r}")
        row.update(_sourced(line, options))
        timed = row["start_s"] is not None
        row.update(review_status=line.get("review_status", "unreviewed") if timed else "unreviewed",
                   confidence=line.get("confidence") if timed else None)
    validate.schema("analysis", base)
    return base


def _digest(doc, options):
    digest = doc["audio_sha256"] or options.get("audio_sha256")
    require(digest, "この形式には音源の sha256 が要ります。--base に analysis.json を渡してください")
    return digest


def _write_alignment(doc, options):
    rows = [{**_pick(line, "id", "text"), **_sourced(line, options)} for line in doc["lines"]]
    require(all(row["timing_source"] != "manual" for row in rows),
            "同期の共通形式は手直し（manual）の時刻を受け付けません。--to timings で書き、mv apply-edits に渡してください")
    return {"audio_sha256": _digest(doc, options), "offset_s": 0.0,
            "tool": {"name": "mv lyrics convert", "version": SCHEMA, "model": None}, "lyrics": rows}


def _write_timings(doc, options):
    return {"audio_sha256": _digest(doc, options), "lyrics": [_pick(line, "id", "text", "start_s", "end_s") for line in _ended(doc)]}


def _write_props(doc, options):
    base = copy.deepcopy(options["base"])
    require(str(base.get("schema_version", "")).startswith("remotion-props/"), "--base に、寸法と fps を持つ remotion-props の JSON を渡してください")
    # Remotion は同時に 1 行だけ出すので、mv render と同じ関数でコマにする（隣の行と同じコマは次の始まりで切り、歌の重なりは止める）
    rows, lines = sorted(_ended(doc), key=lambda row: row["start_s"]), []
    try:
        spans = validate.captions({"lyrics": [{"confidence": None, **row} for row in rows]}, base["fps"], base["duration_frames"])
    except PipelineError as exc:
        raise PipelineError(f"{exc} パートを合わせた歌詞なら、--track で 1 つを選べます") from exc
    for line, span in zip(rows, spans, strict=True):
        start, end = span["startFrame"], span["endFrame"]
        lines.append({"display": line["text"], "sung": True, **_own(line, "remotion-props"), **_pick(line, "id", "text"),
                      "start_frame": start, "end_frame": end, "timing_source": _source(line, options),
                      "review_status": line.get("review_status", "unreviewed"), "confidence": line.get("confidence")})
    base.update(lines=lines, untimed=[_pick(line, "id", "text", "timing_source") for line in doc["lines"] if line["start_s"] is None])
    return base


def _out_words(line, keep=None):
    names = {value: key for key, value in _WORD.items()}
    return [{names.get(key, key): value for key, value in word.items()
             if key != "timing_source" and value is not None and (keep is None or names.get(key, key) in keep)} for word in line["words"]]


def _write_words(doc, options):
    rows = []
    for line in doc["lines"]:
        row = {**_own(line, "words"), **_pick(line, "id", "text", "section", "track", "timing_source", "mora"),
               "start": line["start_s"], "end": line["end_s"]}
        if line.get("words"):
            row["words"] = _out_words(line)
            row["interpolated_words"] = [i for i, w in enumerate(line["words"]) if w.get("timing_source") == "interpolated"]
        rows.append(row)
    return {"lines": rows}


def estimate_glyphs(line):
    """語（無ければ行）の区間を字数で等分して、字ごとの歌い出しを推す（推定。実測ではない）。"""
    spans = [(w["text"], w.get("start_s"), w.get("end_s")) for w in line.get("words") or []] or [
        (line["text"], line["start_s"], line["end_s"])]
    out = []
    for index, (text, start, end) in enumerate(spans):
        if end is None:
            end = spans[index + 1][1] if index + 1 < len(spans) else line["end_s"]
        count = len("".join(text.split()))
        require(count == 0 or (start is not None and end is not None), f"{line['id']} の「{text}」に時刻がありません")
        out += [start + (end - start) * k / count for k in range(count)]
    return out


def _write_cues(doc, options):
    rows = []
    for line in doc["lines"]:
        row = {**_own(line, "cues"), **_pick(line, "text", "section", "track", "mora", "glyphs")}
        if "glyphs" not in row and options.get("estimate_glyphs"):
            row["glyphs"] = estimate_glyphs(line)
        require("glyphs" in row or row.get("mora"),
                f"{line['id']} に字の時刻 glyphs も発音 mora もありません。語の時刻から字数で推すなら --estimate-glyphs を付けてください")
        for key, name in (("start_s", "start"), ("end_s", "end")):
            if line[key] is not None and not (name == "end" and "stop" in row):
                row[name] = line[key]
        rows.append(row)
    return rows


def _simple(kind):
    def rows(doc, options):
        return [{**_own(line, kind), **_pick(line, "id", "start_s", "end_s", "text", "section")} for line in _ended(doc)]
    return rows


def _write_dance(doc, options):
    lines = []
    for line in _ended(doc):
        row = {"layer": options.get("layer") or "band", **_own(line, "dance"), "text": line["text"],
               "start": line["start_s"], "end": line["end_s"]}
        if line.get("words"):
            row["words"] = _out_words(line, ("text", "t", "end", "accent", "color", "row", "ruby"))
        lines.append(row)
    if options.get("base") is None:
        return {"lyrics": {"lines": lines}}
    base = copy.deepcopy(options["base"])
    require(str(base.get("schema_version", "")).startswith("dance-shot/"), "--base に dance の spec を渡してください")
    base["lyrics"] = {**(base.get("lyrics") or {}), "lines": lines}
    return base


def _write_lines(doc, options):
    return [{**_own(line, "lines"), **_pick(line, "id", "text", "section", "track"), "start": line["start_s"], "end": line["end_s"]}
            for line in _ended(doc)]


def _sung_ends(line):
    """終わりの無い語（拡張 LRC では普通）を、次の語の頭か行の終わりまで歌うとみなす。(行, 補った数)"""
    words, filled = [dict(word) for word in line.get("words") or []], 0
    for word, following in zip(words, [*words[1:], {"start_s": line["end_s"]}]):
        if word.get("start_s") is not None and word.get("end_s") is None and following.get("start_s") is not None:
            word["end_s"] = max(word["start_s"], following["start_s"])
            filled += 1
    return ({**line, "words": words} if filled else line), filled


def _write_ass(doc, options):
    return lyric_text_formats.write_ass([_sung_ends(line)[0] for line in _ended(doc)], doc["tags"], size=options.get("size") or (1920, 1080),
                                        font=options.get("font") or "Noto Sans CJK JP", karaoke=options.get("karaoke") or "kf")


WRITERS = {
    "timing": lambda doc, options: doc, "analysis": _write_analysis, "alignment": _write_alignment, "timings": _write_timings,
    "remotion-props": _write_props, "words": _write_words, "cues": _write_cues,
    "fx-draft": lambda doc, options: {"lines": _simple("fx-draft")(doc, options)},
    "story": lambda doc, options: {"lyrics": _simple("story")(doc, options)},
    "dance": _write_dance, "lines": _write_lines,
    "lrc": lambda doc, options: lyric_text_formats.write_lrc(_timed(doc), doc["tags"]),
    "elrc": lambda doc, options: lyric_text_formats.write_lrc(_timed(doc), doc["tags"], words=True),
    "ass": _write_ass,
}
NEEDS_BASE = {"analysis": "analysis.json", "remotion-props": "remotion-props の JSON"}


# ---- 失われた欄 --------------------------------------------------------------------------------

def _fields(line):
    """値のある欄を {欄の名前: 値の並び} で返す。語の欄は words.欄、形式だけの欄は extra.形式.欄。"""
    out = {}
    for key, value in line.items():
        if value is None or value == [] or (key == "timing_source" and value in ("unknown", "unstated")):
            continue
        if key == "words":
            for word in value:
                for name, inner in word.items():
                    if inner is not None:
                        out.setdefault(f"words.{name}", []).append(inner)
        elif key == "extra":
            out.update({f"extra.{kind}.{name}": [inner] for kind, rows in value.items() for name, inner in rows.items()})
        elif key == "mora":
            out["mora"] = [note[0] for note in value]
            out["mora の時刻"] = [float(t) for note in value for t in note[1:]]
        elif key == "glyphs":
            out["glyphs"] = [float(t) for t in value]
        else:
            out[key] = [value]
    return out


def _by_time(line):
    return line["start_s"] is None, line["start_s"] or 0.0


def compare(before, after):
    """書いて読み直した結果との違い。(消えた行の id, {欄: 無くなった・変わった値の数}, 秒の最大のずれ)。"""
    ids = {line["id"]: line for line in after["lines"]}
    same = all(line["id"] not in ids or ids[line["id"]]["text"] == line["text"] for line in before["lines"]) and any(
        line["id"] in ids for line in before["lines"])
    rest = sorted(after["lines"], key=_by_time)
    dropped, lost, shift = [], {}, 0.0
    for line in sorted(before["lines"], key=_by_time):
        other = ids.get(line["id"]) if same else next((row for row in rest if row["text"] == line["text"]), None)
        if other is None:
            dropped.append(line["id"])
            continue
        if not same:
            rest.remove(other)
        found = _fields(other)
        for name, values in _fields(line).items():
            others = found.get(name, [])
            missing = abs(len(values) - len(others))
            for a, b in zip(values, others):
                if isinstance(a, float) and isinstance(b, float) and abs(a - b) <= .1:
                    shift = max(shift, abs(a - b))
                elif a != b:
                    missing += 1
            if missing:
                lost[name] = lost.get(name, 0) + missing
    tags = after.get("tags", {})
    if gone := sum(tags.get(key) != value for key, value in before["tags"].items()):
        lost["tags"] = gone
    if before["audio_sha256"] and before["audio_sha256"] != after["audio_sha256"]:
        lost["audio_sha256"] = 1
    return dropped, dict(sorted(lost.items())), shift


def select(doc, track):
    """1 つのパートだけにする。"""
    lines = [line for line in doc["lines"] if (line.get("track") or "") == track]
    names = sorted({line.get("track") or "" for line in doc["lines"]})
    require(lines, f"パート {track!r} がありません（あるのは {', '.join(map(repr, names))}）")
    return {**doc, "lines": lines}


def merge(parts):
    """[(パートの名前, 中間形式)] を 1 つにまとめる。id は重なるときだけ パート名-id に変える。それも使われていれば -2、-3 と続ける。"""
    digests = {doc["audio_sha256"] for _, doc in parts if doc["audio_sha256"]}
    require(len(digests) < 2, "別の音源の歌詞は 1 つにまとめられません")
    require(len({name for name, _ in parts}) == len(parts), "パートの名前が重複しています")
    ids = Counter(line["id"] for _, doc in parts for line in doc["lines"])
    taken, lines = set(ids), []
    for name, doc in parts:
        for line in doc["lines"]:
            chosen = line["id"]
            if ids[chosen] > 1:
                stem = f"{name}-{chosen}"
                chosen = next(key for key in chain([stem], (f"{stem}-{n}" for n in count(2))) if key not in taken)
                taken.add(chosen)
            lines.append({**copy.deepcopy(line), "track": name, "id": chosen})
    return {"schema_version": SCHEMA, "audio_sha256": next(iter(digests), None), "tags": parts[0][1]["tags"],
            "lines": sorted(lines, key=_by_time)}


def render(doc, kind, options, folder):
    """(書く文字列, 失われたものの報告)。folder は読み直しのための一時フォルダー。"""
    if kind in NEEDS_BASE:
        require(options.get("base") is not None, f"--to {kind} には、元になる {NEEDS_BASE[kind]} を --base で渡してください")
    made = WRITERS[kind](doc, options)
    text = made if isinstance(made, str) else json.dumps(made, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = Path(folder) / ("again" + {"lrc": ".lrc", "elrc": ".lrc", "ass": ".ass"}.get(kind, ".json"))
    path.write_text(text, encoding="utf-8", newline="\n")
    again, _, _ = load(path, kind)
    kept = {**doc, "lines": [_sung_ends(line)[0] for line in doc["lines"]]} if kind == "ass" else doc
    dropped, lost, shift = compare(kept, again)
    report = {"dropped_lines": dropped, "lost_fields": lost, "max_time_shift_ms": round(shift * 1000, 3)}
    unstated = sum(line["timing_source"] == "unstated" for line in doc["lines"])
    if unstated and kind in ("analysis", "alignment", "remotion-props"):
        report["unstated_as"] = {"timing_source": options.get("timing_source") or "interpolated", "lines": unstated}
    if kind == "ass" and (filled := sum(_sung_ends(line)[1] for line in _ended(doc))):
        report["inferred_word_ends"] = filled
    if options.get("estimate_glyphs") and kind == "cues":
        report["estimated_glyphs"] = sum(len(estimate_glyphs(line)) for line in doc["lines"] if "glyphs" not in line)
    return text, report


def file_record(path, kind):
    path = Path(path)
    path = path / "analysis.json" if path.is_dir() else path
    return {"name": path.name, "kind": kind, "sha256": sha256(path)}


def track_name(value):
    require(re.fullmatch(r"[^\s=,][^=,\n]*", value or "") is not None, f"パートの名前を確かめてください: {value!r}")
    return value
