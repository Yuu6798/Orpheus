"""Prepare a revisable lip-sync draft and optional local listening excerpts."""
import wave
from pathlib import Path

from ..io import atomic_json, read_json, sha256
from ..media import pcm_wav
from ..mora_draft import draft, valid_time
from ..mora_reading import estimate
from ..validate import require
from ._sequence import new_directory


def _mora_draft_parser(commands):
    parser = commands.add_parser("mora-draft", help="語時刻を試聴してモーラに分ける",
                                 description="歌詞の語時刻と読みをモーラに分け、要修正箇所とリップシンクの下書きを作る。")
    parser.add_argument("words", type=Path, help="--words-output JSON, lines array or edited review.json"
                        "（音価が既知の語は mora_weights に長さの比を指定可）")
    parser.add_argument("--audio", type=Path, help="project audio (same clock) for flagged lines; PCM WAV is used as is, other formats are decoded")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--acoustic-snap", action="store_true",
                       help="--audio の発音候補・閉鎖候補で語内の等分時刻を微調整し、差分を残す")
    modes.add_argument("--singing-snap", action="store_true",
                       help="--audio の子音の始まりと後続音の持続を調べる歌唱用の試案。連母音の確認箇所を review.json に記録。差分は要試聴")
    parser.add_argument("--snap-max-ms", type=float, help="境界を動かす上限のミリ秒（既定 80。10〜300。等分尺の 40%% も超えない）")
    parser.add_argument("--snap-vowels", action="store_true", help="連母音と撥音の境界も、声の響きの変わり目が 1 つに決まる所だけ動かす")
    parser.add_argument("--estimate-readings", action="store_true",
                        help="読みの無い語を推定で埋める（漢字は Janome、ハングルと英語はつづりから近い口の形）。要試聴の印が残る")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")


def _line_times(line):
    times = [line.get("start"), line.get("end")]
    if "mora" in line:
        times.extend(t for note in line["mora"] for t in note[1:])
    else:
        for word in line.get("words") or []:
            times.extend([word.get("t"), word.get("end")])
    return [t for t in times if valid_time(t)]


def _windows(report):
    """Bracket adjacent untimed lines for listening only. Never invent their cue times."""
    flagged = {issue["line"] for issue in report["issues"]}
    rows = [_line_times(row) for row in report["lines"]]
    i = 0
    while i < len(rows):
        if rows[i]:
            if i + 1 in flagged:
                yield i + 1, i + 1, min(rows[i]), max(rows[i])
            i += 1
            continue
        begin = i
        while i < len(rows) and not rows[i]:
            i += 1
        if begin and i < len(rows) and max(rows[begin - 1]) < min(rows[i]):
            yield begin + 1, i, max(rows[begin - 1]), min(rows[i])


def _excerpts(audio, report, out):
    clips = []
    with wave.open(str(audio), "rb") as src:
        rate = src.getframerate()
        if not rate:
            raise ValueError("invalid WAV sample rate")
        for i, j, start, end in _windows(report):
            first = max(0, round((start - .5) * rate))
            last = min(src.getnframes(), round((end + .5) * rate))
            if first >= last:
                continue
            name = f"line-{i:03d}.wav"
            src.setpos(first)
            with wave.open(str(out / name), "wb") as dst:
                dst.setparams(src.getparams())
                dst.setnframes(last - first)
                for pos in range(first, last, 8192):
                    count = min(8192, last - pos)
                    data = src.readframes(count)
                    if len(data) != count * src.getnchannels() * src.getsampwidth():
                        raise ValueError("incomplete PCM WAV")
                    dst.writeframesraw(data)
            clips.append({"line": i, "last_line": j, "file": name, "start": first / rate, "end": last / rate})
    return clips


def mora_draft_command(args):
    source = read_json(args.words)
    lines = source.get("lines") if isinstance(source, dict) else source
    summary = {}
    if args.estimate_readings and isinstance(lines, list):
        lines, estimated = estimate(lines)
        summary["estimated_readings"] = estimated
    require(args.acoustic_snap or args.singing_snap or (args.snap_max_ms is None and not args.snap_vowels),
            "--snap-max-ms と --snap-vowels は --acoustic-snap か --singing-snap と使ってください")
    if args.acoustic_snap or args.singing_snap:
        from ..mora_snap import Snap

        flag = "--singing-snap" if args.singing_snap else "--acoustic-snap"
        require(args.audio, f"{flag} には --audio が必要です")
        audio_hash = sha256(args.audio)
        try:
            with pcm_wav(args.audio) as pcm, wave.open(str(pcm), "rb") as src:
                snap = Snap(src, singing=args.singing_snap, vowels=args.snap_vowels,
                            **({"max_shift": args.snap_max_ms / 1000} if args.snap_max_ms is not None else {}))
                report, timing = draft(lines, snap=snap)
        except EOFError as exc:
            raise ValueError("invalid PCM WAV") from exc
        summary["acoustic_snap"] = snap.summary()
        report["acoustic_snap"] = {**summary["acoustic_snap"], "audio_sha256": audio_hash, "changes": snap.moves}
        if snap.vowel_review:
            report["acoustic_snap"]["vowel_review"] = snap.vowel_review
    else:
        report, timing = draft(lines)
    if "weighted_words" in report:
        summary["weighted_words"] = report["weighted_words"]
    with new_directory(args.out) as out:
        if args.audio:
            try:
                with pcm_wav(args.audio) as pcm:
                    report["clips"] = _excerpts(pcm, report, out)
            except EOFError as exc:
                raise ValueError("invalid PCM WAV") from exc
        if args.acoustic_snap or args.singing_snap:
            require(sha256(args.audio) == audio_hash, "処理中に音源が変更されました")
        atomic_json(out / "review.json", report)
        if timing:
            atomic_json(out / "timing.json", timing)
    blocking = [issue for issue in report["issues"] if issue["blocking"]]
    status = "draft" if timing else "needs_edits"
    result = {"status": status, **summary,
              "review": str(args.out / "review.json"), "lines": len(report["lines"]),
              "inferred_ends": report["inferred_ends"],
              "issues": len(report["issues"]), "blocking": len(blocking),
              "timing": str(args.out / "timing.json") if timing else None,
              "timing_written": bool(timing),
              "blocking_codes": sorted({issue["code"] for issue in blocking})}
    if not timing:
        result["note"] = "要修正のため timing.json は書いていません。review.json の blocking な issues を直してください。"
    return result
