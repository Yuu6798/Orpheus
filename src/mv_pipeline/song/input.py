"""Read timing sources without assigning a human review to draft or estimated lines."""
import math
import re
from pathlib import Path

from .. import lyric_timing, pipeline, remotion_props, subtitles, validate
from ..io import PipelineError, atomic_json, read_json
from ..validate import require


def _check_lrc(text):
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or re.fullmatch(r"\[(?:ar|al|ti|au|by|length|re|ve|tool|lang):[^\]]*\]", line, re.I):
            continue
        if re.fullmatch(r"\[offset:\s*[+-]?\d+\s*\]", line, re.I):
            continue
        m = subtitles._LRC.fullmatch(line)
        if not m or float(m[2]) >= 60 or subtitles._LRC.match(m[3].lstrip()):
            raise PipelineError(f"LRC の {number} 行目を [00:01.50]歌詞 の形にし、1 行に時刻を 1 つだけ指定してください")


def _estimated(row):
    """モデルの推定と補間の時刻は、そう書いてある歌詞ファイルなら手直し（manual）として記録しない。"""
    source = str(row.get("timing", "")).split("/")[0]
    return source if source in ("model", "interpolated") else "manual"


def read_lyrics(path, reviewed, notes=None):
    path = Path(path)
    validate.input_file(path, "lyrics", "歌詞ファイル", missing_code="PIPELINE_ERROR")
    kind = path.suffix.lower()
    require(kind in (".txt", ".json", ".lrc"), "歌詞は .lrc、.json、または下書き用の .txt を指定してください")
    digest = None
    rows: list[subtitles.SourceRow]
    try:
        if kind == ".txt":
            require(not reviewed, "時刻のない .txt は試写用です。試写後に timings.json を調整し、--lyrics で渡してください")
            text = path.read_text(encoding="utf-8-sig")
            rows = [{"id": str(i), "text": s.strip(), "start": None, "end": None} for i, s in enumerate(text.splitlines(), 1) if s.strip()]
            require(not any(subtitles._LRC.match(r["text"] or "") for r in rows), "時刻のある歌詞は .lrc として保存してください")
        else:
            rows = []
            if kind == ".lrc":
                _check_lrc(path.read_text(encoding="utf-8-sig"))
            else:
                data = read_json(path)
                if isinstance(data, dict) and isinstance(data.get("lines"), list):      # 語の時刻の JSON と lyric-timing/0.1
                    doc, _, _ = lyric_timing.load(path)
                    require(len({line.get("track") for line in doc["lines"]}) == 1,
                            "パートが 2 つ以上あります。mv lyrics convert --track で主旋律を選び、もう一方は --harmony-lyrics に渡してください")
                    data = {"audio_sha256": doc["audio_sha256"], "lyrics": doc["lines"]}
                    rows = [{"id": line["id"], "text": line["text"], "start": line["start_s"], "end": line["end_s"],
                             "timing": line["timing_source"]} for line in doc["lines"]]
                if isinstance(data, dict):
                    digest = data.get("audio_sha256")
                    if digest is None and isinstance(data.get("audio"), dict):
                        digest = data["audio"].get("sha256")
                    data = data.get("lyrics")
                require(isinstance(data, list) and all(isinstance(r, dict) and isinstance(r.get("text"), str) for r in data),
                        '歌詞の JSON は [{"text": "…", "start": 1.2, "end": 3.4}, …] または timings.json の形です')
            if not rows:
                rows, _, _ = subtitles.read_source(path, notes=notes)
    except UnicodeDecodeError as exc:
        raise PipelineError(f"歌詞を UTF-8 で保存してください: {path}") from exc
    require(rows, "表示できる歌詞がありません。空白以外の文字を 1 行以上書いてください")
    previous_start = None
    for i, row in enumerate(rows, 1):
        require(row["text"] and len(row["text"].splitlines()) == 1, f"歌詞 {i} 行目には改行を含まない本文が必要です")
        if kind != ".txt":
            start, end = row["start"], row["end"]
            if start is None or not math.isfinite(start) or (end is not None and not math.isfinite(end)):
                raise PipelineError(f"歌詞 {i} 行目の時刻を秒で指定してください")
            if previous_start is not None:
                require(start > previous_start, f"歌詞 {i} 行目の開始を前の行より遅くしてください")
            previous_start = start
    return rows, kind, digest


def display_rows(rows, duration, fps, draft):
    """Keep source onsets. Reserve a blank frame between measured runs of lyric ink."""
    if draft:
        rows = [{**row, "start": duration * (i + .12) / len(rows)} for i, row in enumerate(rows)]
    timed, _ = subtitles.timed(rows, duration)
    result, shortened = [], []
    for i, row in enumerate(timed):
        start, end = row["start"], row["end"]
        name = f"歌詞 {i + 1} 行目"
        require(0 <= start < end <= duration + 1e-6, f"{name}の表示範囲を曲の中（0〜{duration:.3f} 秒）に収めてください")
        if i + 1 < len(timed):
            following = timed[i + 1]["start"]
            require(end <= following + 1e-6, f"{name}が次の行と重なります。終了か次の開始を直してください")
            boundary = (validate.frame_span(following, following, fps)[0] - 1) / fps
            if end > boundary:
                shortened.append(i + 1)
                end = boundary
        first, last = validate.frame_span(start, end, fps)
        require(end > start and first < last,
                f"{name}を表示できません。次の歌い出しまで表示 1 コマと空白 1 コマを確保してください")
        result.append({"text": row["text"], "start_s": start, "end_s": min(end, duration)})
    return result, shortened


def _word_times(lyrics, rows, before):
    """行ごとの語の時刻。時刻だけを直した再出力では、前の語の時刻を行の歌い出しの差だけずらして使う。"""
    kind = lyrics.suffix.lower()
    require(kind != ".txt", "--karaoke には語の時刻のある歌詞（拡張 LRC・--words-output の JSON など）が必要です")
    doc, _, _ = lyric_timing.load(lyrics)
    found = [line.get("words") for line in doc["lines"]]
    if before is not None and not any(found):
        old = {row["id"]: row for row in read_json(before)}
        for i, row in enumerate(rows):
            known = old.get(f"lyric-{i + 1:03d}")
            if known and known["text"] == row["text"]:
                shift = row["start"] - known["start_s"]
                found[i] = [{**word, **{key: word[key] + shift for key in ("start_s", "end_s") if word.get(key) is not None}}
                            for word in known["words"]]
    missing = [str(i) for i, words in enumerate(found, 1) if not words]
    require(not missing, f"--karaoke には全部の行に語の時刻が必要です。{', '.join(missing[:8])} 行目にありません")
    for i, (row, words) in enumerate(zip(rows, found, strict=True), 1):
        times = [word[key] for word in words for key in ("start_s", "end_s") if word.get(key) is not None]
        require(times, f"歌詞 {i} 行目の語に時刻がありません")
        end = row["end"] if row["end"] is not None else rows[i]["start"] if i < len(rows) else math.inf
        require(min(times) < end and max(times) >= row["start"], f"歌詞 {i} 行目の語の時刻が、行の時刻の外です。どちらかを直してください")
    return found


def harmony(root, path, props, duration, digest, notes=None):
    """同時に歌う別のパートを、主旋律とは別の表示の表にする。"""
    require(path.suffix.lower() != ".txt", "--harmony-lyrics には時刻のある歌詞（.lrc か .json）が必要です")
    rows, _, own = read_lyrics(path, False, notes)
    require(own is None or own == digest, "ハモリの歌詞の時刻表と音源が一致しません")
    material, _ = display_rows(rows, duration, props["fps"], False)
    lines = []
    for i, (row, source) in enumerate(zip(material, rows, strict=True), 1):
        start, end = validate.frame_span(row["start_s"], row["end_s"], props["fps"], props["duration_frames"])
        lines.append({"id": f"harmony-{i:03d}", "text": row["text"], "display": row["text"], "sung": True, "start_frame": start,
                      "end_frame": end, "timing_source": _estimated(source), "review_status": "unreviewed", "confidence": None})
    atomic_json(root / "harmony-timings.json", {"audio_sha256": digest, "lyrics": [
        {"id": line["id"], **row} for line, row in zip(lines, material, strict=True)]})
    result = {**props, "lines": lines, "untimed": []}
    atomic_json(root / "harmony-props.json", result)
    return result


def prepare(root, audio, lyrics, fps, size, reviewed, *, karaoke=False, word_times=None):
    notes: list[str] = []
    rows, kind, digest = read_lyrics(lyrics, reviewed, notes)
    source = root / "lyrics.txt"
    source.write_text("".join(r["text"] + "\n" for r in rows), encoding="utf-8")
    project = root / "lyrics"
    pipeline.initialize(project, audio, source, fps=fps, width=size[0], height=size[1])
    a = read_json(project / "analysis.json")
    sound = a["audio"]
    require(digest is None or digest == sound["sha256"], "歌詞の時刻表と音源が一致しません。試写時の音源を指定してください")
    material, shortened = display_rows(rows, sound["duration_s"], fps, kind == ".txt")
    edits = [{**line, "id": row["id"]} for row, line in zip(a["lyrics"], material, strict=True)]
    atomic_json(root / "timings.json", {"audio_sha256": sound["sha256"], "lyrics": edits})
    if reviewed:
        pipeline.import_edits(project, root / "timings.json")
    else:
        for row, edit, source in zip(a["lyrics"], edits, rows, strict=True):
            row.update(edit, timing_source="interpolated" if kind == ".txt" else _estimated(source))
        pipeline.save_analysis(project, a)
    remotion_props.export(project, root / "props.json", storyboard=False)
    props = read_json(root / "props.json")
    if karaoke:
        words = _word_times(Path(lyrics), rows, word_times)
        atomic_json(root / "word-times.json", [{"id": line["id"], "text": row["text"], "start_s": row["start"], "words": found}
                                               for line, row, found in zip(props["lines"], rows, words, strict=True)])
        for line, found in zip(props["lines"], words, strict=True):
            line["words"] = found
    timing = {"format": kind[1:], "blank_before_next": shortened, "audio_seconds": sound["duration_s"]}
    return props, {**timing, "notes": notes} if notes else timing
