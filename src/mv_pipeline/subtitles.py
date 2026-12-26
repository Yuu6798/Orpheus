"""字幕ファイルの書き出し（`mv export subtitles`）。歌詞の行の時刻から SRT・WebVTT・LRC と、動画の概要欄に貼る歌詞を書く。

    mv export subtitles SOURCE --out DIR [--name STEM] [--formats srt,vtt,lrc,description] [--field text]
                        [--lead 0.15] [--tail 0.40] [--duration SEC] [--vtt-settings "line:8% position:50% align:center"]
                        [--description-heading "■ Lyrics"] [--description-body DESCRIPTION.txt] [--force]

SOURCE（行の本文と、歌い出し・歌い終わりの秒）:
- プロジェクトのフォルダか analysis.json: lyrics の text（--field alignment_text も可）・start_s・end_s。時刻の無い行（start_s が null）は
  字幕に入れず untimed に残す（`mv export remotion-props` と同じ）。
- 行の JSON: [{"start", "end", "text", "section", "id", ...}]（"start_s"・"end_s" でもよい。本文は --field の欄。既定は text、無ければ
  display か line）。
- LRC: [mm:ss.xx]本文。行の終わりは、空の行（終わりの印）か次の行の頭。最後の行に終わりの印が無ければ --duration まで。
  語の時刻 <mm:ss.xx>（拡張 LRC）は本文から外し、[offset:ミリ秒] は時刻に入れる（正の値は早く出す）。
- lyric-timing/0.1（`mv lyrics` の中間形式）。行の track（パートの名前）が違えば、同時に歌う行を重ねてよい（SRT・WebVTT だけ）。

字幕の出入り（実制作の公開準備の字幕と同じ式）:
    出る   = 歌い出し − lead（既定 0.15 秒。0 秒より前にはしない）
    消える = min(歌い終わり + tail（既定 0.40 秒）, 次の字幕の出る時刻)。字幕は重ねない。--duration があればそこで切る
行は歌い出しの順に並べる。歌い出しが同じ行、歌い終わりが歌い出しより前の行、字幕が出ている時間が無くなる行（0 秒に寄せた
字幕のすぐ後に次の行が来る、--duration の後に出る）があれば止める。時刻は字幕（srt・vtt・lrc）を書くときだけ確かめる
（--formats description だけなら、時刻の無い行ばかりでも概要欄の歌詞を書ける）。出入り（lead・tail・--duration で切る）は
SRT・WebVTT を書くときだけ（LRC は歌い出し・歌い終わりのまま書くので、lead では止めない）。

書き出すもの（UTF-8、BOM なし、改行は LF）:
    <STEM>.srt              番号・"HH:MM:SS,mmm --> HH:MM:SS,mmm"・本文を空行で区切る
    <STEM>.vtt              "WEBVTT" と同じ字幕（時刻の小数点は "."）。--vtt-settings を時刻の後ろに付ける（例: 画面の上 8% に置く）。
                            本文の & < > は文字参照（&amp; &lt; &gt;）にする（WebVTT のタグや文字参照として読まれないように）
    <STEM>.lrc              [mm:ss.xx]本文（歌い出しの時刻。lead を引かない）。次の行まで間があれば、歌い終わりに空の行（終わりの印）
    <STEM>_description.txt  見出しと、区間（section）ごとに空行で分けた本文（時刻の無い行も入れる）。動画の概要欄に貼る形
    <STEM>_subtitles.json   記録（入力の sha256・設定・行の数・時刻の出所・書いたファイルの sha256・注意）
時刻は秒をミリ秒（LRC は 1/100 秒）に丸める（Python の round）。丸めた時刻で字幕の長さが無くなる行（SRT・WebVTT）と、歌い出しが
同じになる行と、歌い出しと歌い終わりが同じになる行（LRC）は止める。行の時刻の出所（推定か確認済みか）は記録と結果に数で残し、確定扱いにしない。
--name はフォルダを含まないファイル名の頭（フォルダの区切り・..・ドライブは止める）。既にあるファイルと中身が違えば、--force を付けない限り
何も書かない。出力が入力（SOURCE・--description-body）と同じファイルになるときは、--force でも書かない。

形式 subtitles-export/0.1 の記録は contracts/ の外（この module が正）。
"""
import hashlib
import os
import re
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import NotRequired, TypedDict

from .io import PipelineError, atomic_json, read_json, sha256
from .io import same_file as _same_file  # 以前の名前
from .lyric_text_formats import read_lrc
from .publish import stage_outputs

SCHEMA = "subtitles-export/0.1"
FORMATS = ("srt", "vtt", "lrc", "description")
LEAD_S, TAIL_S = 0.15, 0.40
DESCRIPTION_HEADING = "■ Lyrics"
DESCRIPTION_LIMIT = 5000          # 動画の概要欄の上限（バイト。YouTube Data API の仕様）
_LRC = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)")


# ---- 読み込み -----------------------------------------------------------------------------------

class SourceRow(TypedDict):
    """プレーンテキストには時刻がなく、分析中の行には本文がない場合もある。"""

    id: str
    text: str | None
    start: float | None
    end: float | None
    section: NotRequired[object]
    timing: NotRequired[str]
    track: NotRequired[str]


def _text(value, where) -> str | None:
    """本文を 1 行ずつの空白を除いた形にする（空の行は除く）。空なら None。"""
    if value is None:
        return None
    lines = [line.strip() for line in str(value).replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    text = "\n".join(line for line in lines if line)
    if "-->" in text:
        raise PipelineError(f"{where} の本文に \"-->\" があります（SRT・WebVTT の時刻の区切りと同じ字なので書けません）")
    return text or None


def _time(value, where: str) -> float:
    # Check before conversion, including integers too large for a float.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= sys.float_info.max / 1000:
        raise PipelineError(f"{where} を確認してください。0 以上でミリ秒に変換できる有限の秒数を指定します")
    return float(value)


def _seconds(value, where) -> float | None:
    return None if value is None else _time(value, where + "の時刻")


def _from_analysis(data, field):
    if field not in ("text", "alignment_text"):
        raise PipelineError(f"analysis.json の lyrics の本文は text か alignment_text です（--field {field}）")
    lines: list[SourceRow] = []
    for number, row in enumerate(data["lyrics"]):
        if not isinstance(row, dict):
            raise PipelineError(f"lyrics[{number}] に本文と時刻の欄がありません")
        where = f"lyrics[{number}]（{row.get('id', number)}）"
        lines.append({"id": str(row.get("id", number + 1)), "text": _text(row.get(field), where), "section": None,
                      "start": _seconds(row.get("start_s"), where), "end": _seconds(row.get("end_s"), where),
                      "timing": f"{row.get('timing_source', 'unknown')}/{row.get('review_status', 'unreviewed')}"})
    return lines


def _from_lines(rows, field):
    lines: list[SourceRow] = []
    for number, row in enumerate(rows):
        if not isinstance(row, dict):
            raise PipelineError(f"行の JSON の {number} 番目が {{\"start\", \"end\", \"text\"}} の形ではありません")
        where = f"行 {number}（{row.get('id', number + 1)}）"
        if field == "text":
            value = next((row[key] for key in ("text", "display", "line") if row.get(key)), None)
        elif field in row:
            value = row[field]
        else:
            raise PipelineError(f"{where} に --field の欄 {field!r} がありません")
        start = row.get("start", row.get("start_s"))
        confidence = row.get("confidence")
        lines.append({"id": str(row.get("id", number + 1)), "text": _text(value, where), "section": row.get("section"),
                      "start": _seconds(start, where), "end": _seconds(row.get("end", row.get("end_s")), where),
                      "timing": confidence if isinstance(confidence, str) and confidence else "unknown"})
        if row.get("track"):
            lines[-1]["track"] = str(row["track"])
        if lines[-1]["start"] is None:
            raise PipelineError(f"{where} に歌い出しの時刻（start）がありません")
    return lines


def _from_lrc(text, notes=None):
    rows, _, found = read_lrc(text)
    lines: list[SourceRow] = []
    for number, row in enumerate(rows, 1):
        start = _time(row["start_s"], f"LRC の {number} 番目の歌詞の時刻")
        lines.append({"id": str(number), "text": _text(row["text"], f"LRC の {number} 番目の歌詞"), "section": None,
                      "start": start, "end": _seconds(row["end_s"], f"LRC の {number} 番目の歌詞"), "timing": "lrc"})
    if notes is not None:
        notes.extend(found)
    return lines


def read_source(path, field="text", notes=None) -> tuple[list[SourceRow], str, Path]:
    """(行の並び, 入力の種類, 読んだファイル)。行は {id, text, section, start, end, timing}（end は None のことがある）。
    notes のリストを渡すと、時刻に入れた offset など、読むときにしたことを足す。"""
    path = Path(path)
    if path.is_dir():
        path = path / "analysis.json"
    if not path.is_file():
        raise PipelineError(f"歌詞の行が見つかりません: {path}")
    if path.suffix.lower() == ".lrc":
        return _from_lrc(path.read_text(encoding="utf-8-sig"), notes), "lrc", path
    data = read_json(path)
    if isinstance(data, dict) and isinstance(data.get("lyrics"), list):
        return _from_analysis(data, field), "analysis", path
    if isinstance(data, dict) and data.get("schema_version") == "lyric-timing/0.1" and isinstance(data.get("lines"), list):
        return _from_lines([{**row, "confidence": row.get("timing_source")} for row in data["lines"] if isinstance(row, dict)
                            and row.get("start_s") is not None], field), "lines", path
    if isinstance(data, list):
        return _from_lines(data, field), "lines", path
    raise PipelineError(f"{path.name} は analysis.json（lyrics を持つ）でも行の JSON（[{{start, end, text}}, …]）でもありません")


# ---- 字幕の出入り ----------------------------------------------------------------------------------

def _following(rows, index):
    """同じパートの次の行。パートが違う行は重なってよい。"""
    return next((row for row in rows[index + 1:] if row.get("track") == rows[index].get("track")), None)


def timed(lines, duration=None):
    """時刻のある行（歌い出しの順。終わりの無い行は次の行の頭、最後は duration）と、時刻の無い行の id。本文の無い行は除く。"""
    rows = sorted((line for line in lines if line["start"] is not None and line["text"]), key=lambda line: line["start"])
    untimed = [line["id"] for line in lines if line["start"] is None and line["text"]]
    out = []
    for index, line in enumerate(rows):
        end = line["end"]
        if end is None:
            following = _following(rows, index)
            end = following["start"] if following else duration
            if end is None:
                raise PipelineError(f"最後の行（{line['id']}）の歌い終わりがわかりません。終わりの時刻を入れるか、--duration を渡してください")
        if end < line["start"]:
            raise PipelineError(f"行 {line['id']} の歌い終わり {end:g} 秒が歌い出し {line['start']:g} 秒より前です")
        following = _following(rows, index)
        if following and following["start"] == line["start"]:
            raise PipelineError(f"行 {line['id']} と {following['id']} の歌い出しが同じです（字幕は重ねないので、どちらか 1 行にしてください）")
        out.append({**line, "end": end})
    return out, untimed


def _check_settings(lead, tail, duration) -> None:
    _time(lead, "--lead")
    _time(tail, "--tail")
    if duration is not None and _time(duration, "--duration") == 0:
        raise PipelineError("--duration は 0 より大きい秒にしてください")


def cues(rows, lead=LEAD_S, tail=TAIL_S, duration=None):
    """[(出る, 消える, 本文)] と注意の文。式は実制作の公開準備の字幕と同じ（重ねない。消える時刻は次の字幕の出る時刻まで）。"""
    _check_settings(lead, tail, duration)
    out, warnings = [], []
    for index, row in enumerate(rows):
        a = row["start"] - lead
        e = row["end"] + tail
        if following := _following(rows, index):
            e = min(e, following["start"] - lead)      # 同じパートの字幕は重ねない
        if a < 0:
            warnings.append(f"行 {row['id']}: 歌い出し {row['start']:g} 秒が lead {lead:g} 秒より早いので、0 秒から出します")
            a = 0.0
        if duration is not None:
            if a >= duration:
                raise PipelineError(f"行 {row['id']} の字幕の出る時刻 {a:g} 秒が --duration {duration:g} 秒より後です")
            if e > duration:
                warnings.append(f"行 {row['id']}: 消える時刻 {e:g} 秒を --duration {duration:g} 秒で切りました")
                e = duration
        if not e > a or _milliseconds(e) <= _milliseconds(a):     # 書く時刻（ミリ秒）に丸めて長さが無くなる字幕も止める
            raise PipelineError(f"行 {row['id']} の字幕が出ている時間がありません（出る {a:.3f} 秒、消える {e:.3f} 秒）。"
                                "次の行の歌い出しが近すぎます。行を 1 つにまとめるか、--lead を小さくしてください")
        out.append((a, e, row["text"]))
    return out, warnings


# ---- 書き出しの形 ---------------------------------------------------------------------------------

def _milliseconds(t):
    return round(_time(t, "字幕の時刻") * 1000)


def srt_time(t):
    ms = _milliseconds(t)
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def vtt_time(t):
    return srt_time(t).replace(",", ".")


def _centiseconds(t):
    return round(_time(t, "LRC の時刻") * 100)


def lrc_time(t):
    m, cs = divmod(_centiseconds(t), 6000)
    s, cs = divmod(cs, 100)
    return f"[{m:02d}:{s:02d}.{cs:02d}]"


def srt(cue_list):
    return "\n".join(f"{k}\n{srt_time(a)} --> {srt_time(e)}\n{t}\n" for k, (a, e, t) in enumerate(cue_list, 1))


def vtt_text(text):
    """WebVTT の本文の & < > を文字参照にする。歌詞はただの文字なので、WebVTT のタグ（<i> など）や文字参照（&amp; など）として
    読まれて字が消えたり変わったりしないように（Love <forever> の <forever> はタグとして消える）。SRT と LRC はそのまま書く。"""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def vtt(cue_list, settings=""):
    tail = f" {settings.strip()}" if settings and settings.strip() else ""
    return "WEBVTT\n\n" + "\n".join(f"{k}\n{vtt_time(a)} --> {vtt_time(e)}{tail}\n{vtt_text(t)}\n"
                                    for k, (a, e, t) in enumerate(cue_list, 1))


def lrc(rows):
    """歌い出しの時刻の行と、次の行まで間があるときの終わりの印。複数行の本文は " / " でつなぐ（LRC は 1 行 1 時刻）。"""
    out = []
    if len({row.get("track") for row in rows}) > 1:
        raise PipelineError("LRC は別のパートの行を重ねられません。--formats から lrc を外すか、mv lyrics convert --track で 1 つのパートを選んでください")
    for index, row in enumerate(rows):
        if index and _centiseconds(row["start"]) <= _centiseconds(rows[index - 1]["start"]):
            raise PipelineError(f"行 {rows[index - 1]['id']} と {row['id']} の歌い出しが、LRC の 1/100 秒に丸めると同じ "
                                f"{lrc_time(row['start'])} になります（LRC では 2 行の順と時刻を分けられません）。"
                                "行を 1 つにまとめるか、--formats から lrc を外してください")
        if _centiseconds(row["end"]) <= _centiseconds(row["start"]):     # 終わりの印が自分の歌い出しと同じ時刻になる
            raise PipelineError(f"行 {row['id']} の歌い出しと歌い終わりが、LRC の 1/100 秒に丸めると同じ {lrc_time(row['start'])} "
                                "になります（LRC では行が出ている時間がありません）。歌い終わりを直すか、--formats から lrc を外してください")
        out.append(f"{lrc_time(row['start'])}{row['text'].replace(chr(10), ' / ')}")
        following = rows[index + 1]["start"] if index + 1 < len(rows) else None
        if following is None or _centiseconds(row["end"]) < _centiseconds(following):     # 次の行の頭と同じ印にはしない
            out.append(lrc_time(row["end"]))
    return "\n".join(out) + "\n"


def description(lines, heading=DESCRIPTION_HEADING):
    """見出しと、区間ごとに空行で分けた本文（入力の順。時刻の無い行も入れる）。"""
    blocks, current = [], object()
    for line in lines:
        if not line["text"]:
            continue
        if line["section"] != current:
            blocks.append([])
            current = line["section"]
        blocks[-1].append(line["text"])
    text = (f"{heading}\n" if heading else "") + "\n\n".join("\n".join(block) for block in blocks) + "\n"
    bad = sorted({ch for ch in text if ch in "<>"})
    if bad:
        raise PipelineError(f"概要欄の歌詞に使えない字 {' '.join(bad)} があります（YouTube の概要欄は < と > を受け付けません）")
    return text


# ---- 実行 ------------------------------------------------------------------------------------------

def _publish(record_path: Path, record: dict, changes: dict[Path, bytes]) -> None:
    with stage_outputs([*changes, record_path], prefix=".subtitles-") as tmp:
        for target, payload in changes.items():
            with (tmp / target.name).open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        atomic_json(tmp / record_path.name, record)


def _stem(name, path, kind):
    """出力の名前の頭。--name が無ければ、プロジェクトならフォルダの名前、ファイルならその名前（"." で渡されても絶対パスで取る）。
    フォルダ・..・ドライブを含む名前は、--out の外に書いてしまうので止める。"""
    stem = name or (path.resolve().parent.name if kind == "analysis" else path.stem)
    if stem in ("", ".", "..") or PurePosixPath(stem).name != stem or PureWindowsPath(stem).name != stem:
        raise PipelineError(f"--name はフォルダを含まないファイル名の頭にしてください（フォルダの区切り・..・ドライブは使えません）: {stem!r}")
    return stem


def _build_texts(formats, lines, rows, cue_list, vtt_settings, description_heading, description_body, out, stem):
    texts = {}
    if "srt" in formats:
        texts["srt"] = (out / f"{stem}.srt", srt(cue_list))
    if "vtt" in formats:
        texts["vtt"] = (out / f"{stem}.vtt", vtt(cue_list, vtt_settings))
    if "lrc" in formats:
        texts["lrc"] = (out / f"{stem}.lrc", lrc(rows))
    fit = None
    if "description" in formats:
        lyrics_text = description(lines, description_heading)
        texts["description"] = (out / f"{stem}_description.txt", lyrics_text)
        fit = {"bytes": len(lyrics_text.encode("utf-8"))}
        if description_body is not None:
            body = Path(description_body).read_text(encoding="utf-8-sig")
            total = len((body + "\n" + lyrics_text).encode("utf-8"))
            fit.update({"body": str(description_body), "total_bytes": total, "limit_bytes": DESCRIPTION_LIMIT})
            if total > DESCRIPTION_LIMIT:
                raise PipelineError(f"概要欄の本文と歌詞を合わせると {total} バイトで、上限 {DESCRIPTION_LIMIT} バイトを超えます")
    return texts, fit


def _collect_changes(data, record_path, path, description_body, force):
    inputs = {_same_file(path): str(path)}
    if description_body is not None:
        inputs[_same_file(description_body)] = str(description_body)
    for target in [target for target, _ in data.values()] + [record_path]:
        if _same_file(target) in inputs:
            raise PipelineError(f"{target.name} は入力（{inputs[_same_file(target)]}）と同じファイルです。入力は --force でも上書きしません。"
                                "--out か --name を変えてください")
    changed = [str(target) for target, payload in data.values() if target.is_file() and target.read_bytes() != payload]
    if changed and not force:
        raise PipelineError("中身の違うファイルが既にあります（上書きするなら --force）: " + ", ".join(changed))
    outputs = {}
    changes: dict[Path, bytes] = {}
    for key, (target, payload) in data.items():
        state = "unchanged" if target.is_file() and target.read_bytes() == payload else "written"
        if state == "written":
            changes[target] = payload
        outputs[key] = {"path": target.name, "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload), "state": state}
    return outputs, changes


def export(source, out, name=None, formats=("srt", "vtt", "lrc"), field="text", lead=LEAD_S, tail=TAIL_S, duration=None,
           vtt_settings="", description_heading=DESCRIPTION_HEADING, description_body=None, force=False):
    """字幕ファイルを書き、結果の辞書を返す。"""
    unknown = [f for f in formats if f not in FORMATS]
    if unknown or not formats:
        raise PipelineError(f"--formats は {', '.join(FORMATS)} から選んでください: {', '.join(unknown) or '（空）'}")
    _check_settings(lead, tail, duration)
    if vtt_settings and ("\n" in vtt_settings or "\r" in vtt_settings or "-->" in vtt_settings):
        raise PipelineError(f"--vtt-settings は 1 行の設定にしてください（改行と --> は WebVTT の字幕の区切りを壊します）: {vtt_settings!r}")
    notes: list[str] = []
    lines, kind, path = read_source(source, field, notes)
    rows, untimed, cue_list, warnings = [], [], [], []
    if any(f in formats for f in ("srt", "vtt", "lrc")):       # 時刻は字幕を書くときだけ確かめる（概要欄の歌詞は本文と区間だけ）
        rows, untimed = timed(lines, duration)
        if not rows:
            raise PipelineError(f"時刻のある歌詞の行がありません（{path.name}）")
        if "srt" in formats or "vtt" in formats:          # 出入り（lead・tail・--duration）は SRT・WebVTT のもの。LRC は歌い出し・歌い終わりのまま
            cue_list, warnings = cues(rows, lead, tail, duration)
        if untimed:
            warnings.append(f"時刻の無い行 {len(untimed)} 行は字幕に入れていません: {', '.join(untimed)}")
    warnings += notes
    empty = [line["id"] for line in lines if not line["text"]]
    if empty:
        warnings.append(f"本文の無い行 {len(empty)} 行は飛ばしました: {', '.join(empty)}")
    stem = _stem(name, path, kind)
    out = Path(out)
    texts, fit = _build_texts(formats, lines, rows, cue_list, vtt_settings, description_heading, description_body, out, stem)
    data = {key: (target, text.encode("utf-8")) for key, (target, text) in texts.items()}
    record_path = out / f"{stem}_subtitles.json"
    outputs, changes = _collect_changes(data, record_path, path, description_body, force)
    timing = {}
    for row in rows:
        timing[row["timing"]] = timing.get(row["timing"], 0) + 1
    record = {"schema_version": SCHEMA, "source": {"path": str(path), "kind": kind, "sha256": sha256(path)}, "field": field,
              "settings": {"lead_s": lead, "tail_s": tail, "duration_s": duration, "vtt_settings": vtt_settings.strip(),
                           "description_heading": description_heading if "description" in formats else None},
              "lines": len(lines), "cues": len(cue_list), "untimed": untimed, "timing": timing,
              "first": srt_time(cue_list[0][0]) if cue_list else None, "last": srt_time(cue_list[-1][1]) if cue_list else None,
              "description": fit,
              "outputs": outputs, "warnings": warnings}
    _publish(record_path, record, changes)
    return {"record": str(record_path), "outputs": {key: str(target) for key, (target, _) in data.items()},
            "cues": len(cue_list), "untimed": len(untimed), "timing": timing, "first": record["first"], "last": record["last"],
            "description": fit, "warnings": warnings}
