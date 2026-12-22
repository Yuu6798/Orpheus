"""Optional adapter, run with the Python of an existing qwen-asr environment.

Local weights only. This wrapper has contract tests, but real singing quality
must be reviewed on the user's audio. No network download is initiated.

歌詞と語の並びは字の単位で照合し、合った行だけ秒を残す（scripts/lyric_match.py）。長い曲は --chunk-s か --segments で
区間に分けて同期器へ渡す。どちらも行のおおよその秒が要る（音から行の位置を推さない）。
"""
import argparse
import json
import math
import os
import sys
import tempfile
import unicodedata
import wave
from importlib.metadata import version
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lyric_match import THRESHOLD, loose_words, match_rows, split_words


def map_lines(lyrics, tokens, threshold=THRESHOLD, *, details=False):
    """行ごとの共通形式。合わない行だけ unknown・null。details なら (行, 照合の結果)。"""
    found = match_rows([row["alignment_text"] for row in lyrics], [token["text"] for token in tokens], threshold)
    output = []
    for row, match in zip(lyrics, found, strict=True):
        item = {"id": row["id"], "text": row["text"], "start_s": None, "end_s": None, "timing_source": "unknown"}
        if match["source"] != "unknown":
            start, end = tokens[match["first"]]["start_s"], tokens[match["last"]]["end_s"]
            if start < end:
                item.update(start_s=start, end_s=end, timing_source=match["source"])
            else:
                match["reason"] = "語の開始秒と終了秒が逆か同じ"
        if match["ratio"] < 1 or match.get("reason"):
            item["match_ratio"] = match["ratio"]
        if match.get("reason"):
            item["reason"] = match["reason"]
        output.append(item)
    return (output, found) if details else output


def word_lines(lyrics, rows, found, tokens, offset_s):
    """mv mora-draft と dance の lyrics.lines[].words に渡せる形。秒はプロジェクトの音源の時計。"""
    out = []
    for lyric, row, match in zip(lyrics, rows, found, strict=True):
        shift = lambda t: None if t is None else round(t + offset_s, 6)  # noqa: E731
        item = {"id": row["id"], "text": row["text"], "timing_source": row["timing_source"],
                "start": shift(row["start_s"]), "end": shift(row["end_s"])}
        if row["timing_source"] == "unknown":
            item["reason"] = row.get("reason", "行の秒がない")
        elif lyric["alignment_text"] != lyric["text"]:
            item["reason"] = "同期用の本文が表示の本文と違うので、語に分けていない"
        else:
            parts = split_words(row["text"], match["links"])
            item["words"] = [{"text": text, "t": shift(tokens[k]["start_s"]), "end": shift(tokens[k]["end_s"])}
                             for text, k in parts]
            edges = [] if row["timing_source"] == "model" else [0, len(parts) - 1][:len(parts)]
            loose = loose_words(parts, [token["text"] for token in tokens], match)
            item["interpolated_words"] = sorted({*edges, *loose}) if loose else edges
            if "reason" in row:
                item["reason"] = row["reason"]
        out.append(item)
    return out


def language_of(text, default="Japanese"):
    """字の種類だけで言語名を選ぶ。漢字だけの行は区別できないので既定に従う。"""
    counts: dict[str, float] = {"Japanese": 0, "Korean": 0, "English": 0}
    for char in unicodedata.normalize("NFKC", text):
        if "\u3040" <= char <= "\u30ff":
            counts["Japanese"] += 1
        elif "\uac00" <= char <= "\ud7a3":
            counts["Korean"] += 1
        elif char.isascii() and char.isalpha():
            counts["English"] += .25  # 1 語がおよそ 4 字
    name = max(counts, key=lambda k: counts[k])
    return name if counts[name] else default


def plan_chunks(lyrics, duration_s, chunk_s, *, by_language=False, offset_s=0.0):
    """行のおおよその秒から、chunk_s 秒以内の区間に分ける。切るのは前の行の終わりと次の行の頭が分かる所だけ。

    行の秒は解析の時計、duration_s と返す区間は同期器に渡す音声の時計（解析の秒 = 音声の秒 + offset_s）。"""
    if not 5 <= chunk_s <= 3600:
        raise ValueError("--chunk-s は 5〜3600 秒にしてください")
    if not math.isfinite(offset_s):
        raise ValueError("--offset-s は有限の秒にしてください")
    starts, ends = ([None if row.get(key) is None else row[key] - offset_s for row in lyrics] for key in ("start_s", "end_s"))
    outside = [row["id"] for row, start, end in zip(lyrics, starts, ends, strict=True)
               if (start is not None and start >= duration_s) or (end is not None and end <= 0)]
    if outside:
        raise ValueError(f"--offset-s {offset_s:g} では --audio（{duration_s:g} 秒）の外に出る行があります: {', '.join(outside)}。"
                         "解析の秒 = 分離後の秒 + offset_s です。符号と値を確かめてください")
    cuts = {}
    for i in range(1, len(lyrics)):
        if ends[i - 1] is None or starts[i] is None:
            continue
        # 秒が前後する行（重なるパートなど）があっても、どの行も切らない境目だけを使う
        before, after = max(t for t in ends[:i] if t is not None), min(t for t in starts[i:] if t is not None)
        if before <= after:
            cuts[i] = (before + after) / 2
    chunks, begin, start = [], 0, 0.0
    while begin < len(lyrics):
        stop, end = len(lyrics), duration_s
        choices = [(i, t) for i, t in cuts.items() if i > begin and t - start <= chunk_s]
        if by_language:
            language = language_of(lyrics[begin]["alignment_text"])
            change = next((i for i in range(begin + 1, len(lyrics))
                           if language_of(lyrics[i]["alignment_text"], language) != language and i in cuts), None)
            choices = [(i, t) for i, t in choices if change is None or i <= change]
            if change is not None and choices:
                stop, end = max(choices)
        if end - start > chunk_s:
            if not choices:
                raise ValueError(f"{lyrics[begin]['id']} から {chunk_s:g} 秒以内に、秒の分かる行の境目がありません。"
                                 "おおよその行の秒を mv apply-edits で入れるか、--segments で区間を渡してください")
            stop, end = max(choices)
        chunks.append({"start_s": start, "end_s": end, "ids": [row["id"] for row in lyrics[begin:stop]]})
        begin, start = stop, end
    return chunks


def check_segments(segments, lyrics, duration_s):
    """--segments の区間。すべての行をちょうど 1 回、歌詞の順に含むこと。"""
    if not isinstance(segments, list) or not segments:
        raise ValueError('--segments は [{"start_s": 0, "end_s": 60, "ids": ["…"]}, …] の配列にしてください')
    previous = 0.0
    for i, item in enumerate(segments, 1):
        times: list[Any] = [item.get("start_s"), item.get("end_s")] if isinstance(item, dict) else [None, None]
        if not all(type(t) in (int, float) and math.isfinite(t) for t in times) or not (
                previous <= times[0] < times[1] <= duration_s + 1e-6) or not isinstance(item.get("ids"), list):
            raise ValueError(f"--segments の {i} 番目の範囲と ids を確認してください（重ならず、音源の中で昇順）")
        previous = times[1]
    if [key for item in segments for key in item["ids"]] != [row["id"] for row in lyrics]:
        raise ValueError("--segments の ids には、すべての行を歌詞の順に 1 回ずつ入れてください")
    return segments


def _clip(source, target, start_s, end_s):
    with wave.open(str(source), "rb") as src:
        rate = src.getframerate()
        first, last = max(0, round(start_s * rate)), min(src.getnframes(), round(end_s * rate))
        src.setpos(first)
        with wave.open(str(target), "wb") as dst:
            dst.setparams(src.getparams())
            for position in range(first, last, 1 << 20):
                dst.writeframes(src.readframes(min(1 << 20, last - position)))
    return first / rate


def align_chunks(align, audio, lyrics, chunks, language, threshold=THRESHOLD):
    """区間ごとに align(音声のパス, 本文, 言語) を呼び、(行, 照合, 全語, 区間の記録) を返す。語の秒は音源全体の時計。"""
    by_id = {row["id"]: row for row in lyrics}
    rows, found, tokens, record = [], [], [], []
    with tempfile.TemporaryDirectory() as folder:
        for number, chunk in enumerate(chunks):
            part = [by_id[key] for key in chunk["ids"]]
            text = "\n".join(row["alignment_text"] for row in part)
            name = chunk.get("language") or (language_of(text) if language == "auto" else language)
            path, shift = audio, 0.0
            if chunk["start_s"] is not None:
                path = Path(folder) / f"{number:03d}.wav"
                shift = _clip(audio, path, chunk["start_s"], chunk["end_s"])
            heard = [{**t, "start_s": t["start_s"] + shift, "end_s": t["end_s"] + shift} for t in align(path, text, name)]
            lines, matches = map_lines(part, heard, threshold, details=True)
            for match in matches:
                if "first" in match:
                    match.update(first=match["first"] + len(tokens), last=match["last"] + len(tokens))
                match["links"] = [None if k is None else k + len(tokens) for k in match["links"]]
            rows += lines
            found += matches
            tokens += heard
            record.append({**chunk, "language": name, "tokens": len(heard)})
    return rows, found, tokens, record


def _duration(path):
    try:
        with wave.open(str(path), "rb") as src:
            return src.getnframes() / src.getframerate()
    except wave.Error as error:
        raise ValueError(f"区間に分けるには PCM WAV が必要です（{error}）") from error


def main(argv=None, align=None):
    p = argparse.ArgumentParser()
    for arg in ['audio', 'analysis', 'output', 'model-dir']:
        p.add_argument('--' + arg, required=True)
    p.add_argument('--offset-s', type=float, required=True)
    p.add_argument('--language', default='Japanese', help="言語名。auto なら区間ごとに字の種類から選ぶ")
    p.add_argument('--device', default='cpu')
    p.add_argument('--threshold', type=float, default=THRESHOLD, help=f"行を採る字の一致の割合（既定 {THRESHOLD}）")
    p.add_argument('--words-output', help="語ごとの秒も書き出す（mv mora-draft・mv lyrics convert に渡せる形）")
    split = p.add_mutually_exclusive_group()
    split.add_argument('--chunk-s', type=float, help="長い曲を、この秒以内の区間に分ける。行のおおよその秒が analysis に要る")
    split.add_argument('--segments', help='区間の JSON [{"start_s", "end_s", "ids", "language"}]。秒は --audio（分離後）の時計')
    args = p.parse_args(argv)
    if not Path(args.model_dir).is_dir():
        p.error('--model-dir must be a previously downloaded local model directory')
    if not 0 < args.threshold <= 1:
        p.error('--threshold は 0 より大きく 1 以下にしてください')
    a = json.loads(Path(args.analysis).read_text(encoding='utf-8-sig'))
    lyrics = a['lyrics']
    try:
        if args.segments:
            chunks = check_segments(json.loads(Path(args.segments).read_text(encoding='utf-8-sig')), lyrics, _duration(args.audio))
        elif args.chunk_s:
            chunks = plan_chunks(lyrics, _duration(args.audio), args.chunk_s, by_language=args.language == "auto",
                                 offset_s=args.offset_s)
        else:
            chunks = [{"start_s": None, "end_s": None, "ids": [row["id"] for row in lyrics]}]
    except ValueError as error:
        raise SystemExit(f"qwen_align: {error}") from error
    tool_version = "injected" if align else version('qwen-asr')
    rows, found, tokens, record = align_chunks(align or _model(args), args.audio, lyrics, chunks, args.language, args.threshold)
    result = {"audio_sha256": a['audio']['sha256'], "offset_s": args.offset_s,
              "tool": {"name": "qwen-asr", "version": tool_version, "model": Path(args.model_dir).name},
              "lyrics": rows, "raw_tokens": tokens}
    if len(record) > 1 or args.segments:
        result["chunks"] = record
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.words_output:
        timed = {"tool": result["tool"], "review_status": "unreviewed", "offset_s": args.offset_s,
                 "note": "start・end・t はプロジェクトの音源の秒。モデルの推定で、未確認",
                 "lines": word_lines(lyrics, rows, found, tokens, args.offset_s)}
        Path(args.words_output).write_text(json.dumps(timed, ensure_ascii=False, indent=2), encoding='utf-8')
    counts = {s: sum(r["timing_source"] == s for r in rows) for s in ("model", "interpolated", "unknown")}
    print(f"qwen_align: 歌詞 {len(rows)} 行 → model {counts['model']}・interpolated {counts['interpolated']}・"
          f"unknown {counts['unknown']}（推定。取り込んでも unreviewed）", file=sys.stderr)


def _model(args):
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from qwen_asr import Qwen3ForcedAligner
    model = Qwen3ForcedAligner.from_pretrained(args.model_dir,
        dtype=torch.float32 if args.device == 'cpu' else torch.bfloat16, device_map=args.device)

    def align(audio, text, language):
        results = model.align(audio=str(audio), text=text, language=language)
        return [{"text": item.text, "start_s": float(item.start_time), "end_s": float(item.end_time)} for item in results[0]]

    return align


if __name__ == '__main__':
    main()
