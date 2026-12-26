"""受け渡しの書き出し（`mv deliver`）。描いた区間の動画をつなぎ、音を付けて元データ（master）にし、確認用の小さい版と、
受け渡しのための片を作る。cv2 を使わない。

    mv deliver join SEGMENT... --out MASTER.mp4 [--audio SONG.wav [--audio-start SEC] [--fade-in 0.02] [--fade-out 0.25]] [--force]
    mv deliver review-copy MASTER --out REVIEW.mp4 [--limit-bytes 28000000] [--target-bytes 27000000] [--threads 1] [--force]
    mv deliver split MASTER --out DIR [--part-bytes 25000000] [--text-head BYTES] [--name NAME] [--title TITLE] [--sh] [--force]

join:

- SEGMENT: 区間の動画（同じ寸法・fps・符号化で書いたもの）を、つなぐ順に。フォルダを 1 つ渡すと、その中の seg_*.mp4 を名前の順に使う。
  名前が seg_<最初のコマ>_<終わりのコマ>.mp4 なら（実制作の区間の描画と同じ）、区間がすき間なく続くことと、区間ごとのコマ数
  （終わり − 最初）を確かめる。どの区間も同じ寸法・fps・映像の符号化であること（つなぎは再エンコードしないため）。
- つなぎ: ffmpeg の concat で、最初の映像トラックだけを再エンコードせずにつなぐ（-map 0:v:0 -c copy）。
  一覧には区間ごとの正確な長さ（パケットの時刻から出す）を
  duration で添える（ffmpeg 9 が書く区間は入れ物の長さが 1 ms 未満短いことがあり、それに任せると後の区間が前にずれるため）。
  全体のコマ数を確かめる。
- 音（--audio）: --audio-start 秒から映像の長さを切り出し、頭と終わりにフェードを掛けて AAC 192k・48kHz にする。映像の長さは
  パケットの時刻から正確に出す（表示の fps は丸めてあるため。整数の fps ならコマ数 / fps と同じ）。フェードの長さは音を付けるときだけ確かめる。
- 元データ: 映像と音を -c copy で合わせ、映像の長さで切り、faststart で書く。既にあって中身が違えば --force が要る。
  --out が入力（区間・--audio）と同じファイルなら、--force でも書かない。
- 記録 <MASTER の名前>.deliver.json: 区間（sha256・コマ数）・音・ffmpeg（パス・版・sha256）・コマンド・元データの bytes と sha256・
  構造検査（technical_pass。作品の採否ではない）。

実制作の仕上げ（片をつないで音を付ける）と同じ手順。音のない単一映像トラックで、同じ ffmpeg（ORPHEUS_FFMPEG で選べる）と同じ入力で、
区間の入れ物の長さが映像の長さ以上なら（ffmpeg 7.1 が書く区間）、元データは同じバイト列になる（一覧の duration は結果を変えない）。
色のタグは区間のまま（つなぐだけで変えない）。

review-copy（確認用の小さい版。実制作の仕上げと同じ式）:
- 元データが --limit-bytes（28,000,000）未満なら、そのまま写す。
- 超えたら 2 パスの H.264 にする。映像のビットレート = int((--target-bytes × 8 / 長さ − 192k) × 0.985)、maxrate 11M・bufsize 22M、
  preset slow、yuv420p。音はそのまま写す。元データとの SSIM（ffmpeg の ssim の All）を測る。
- x264 は複数のスレッドで動かすと、同じ入力でも走らせるたびにバイト列がわずかに変わる（1 パス目の統計から変わる。測った）。
  既定の --threads 1 は毎回同じバイト列になる。--threads 0 は ffmpeg に任せる（実制作と同じ。速いが毎回変わる）。
- 記録 <REVIEW の名前>.review.json: 元データ・作り方（写す / 2 パス）・ビットレート・コマンド・確認用の bytes と sha256・SSIM・構造検査。

split（受け渡しの片。実制作の受け渡しの道具と同じ形）:
- 元データを確かめる（moov が mdat より前の faststart、映像の流れ）。--part-bytes（25,000,000）ごとに <NAME>.partNN へ切る。
- join_master.bat（CP932・CRLF）: copy /b で片をつなぎ、certutil の SHA-256 を照合して【OK】／【NG】を出す。--title は bat の
  見出しの行に入る（既定は NAME）。NAME や見出しに CP932 の bat で扱えない字があるときと、bat の行が cmd の上限（8,191 字）を超える
  片の数になるときは、UTF-8 で片を何行かに分けてつなぐ bat にする（deliver_scripts.py）。
- --sh を付けると、macOS・Linux 用の join_master.sh も書く。
- <NAME の _master より前>_parts_SHA256SUMS.txt（片と元データの sha256）。
- 片を順につないだ sha256 が元データと同じかを、その場で確かめる（bat は実行しない）。記録は DIR の隣の <DIR の名前>.split.json
  （DIR を "." で渡しても、絶対パスにしてから名前と隣を決める）。片・bat・SHA256SUMS が元データと同じファイルになるなら、--force でも書かない。
- --text-head BYTES（既定 0 = 使わない）: 元データの先頭 BYTES を certutil -encode の形の base64 のテキスト <NAME>.part00.b64 にし、
  残りを --part-bytes ごとに <NAME>.part01 … に切る。受け渡しの経路が MP4 の頭を書き換える（MP4 で始まるファイルに C2PA の箱が
  足される）と、頭の片をバイトでつないだ元データが合わなくなる。テキストの片は書き換えられないので、bat が certutil -decode で
  頭の片を戻してからつなぐ（戻した頭の片は結合の後に消す）。
"""
import hashlib
import math
import os
import re
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import TypedDict

from . import deliver_scripts, locks, media, process
from .fx import probe
from .io import PipelineError, atomic_json, read_json, run_captured, sha256
from .io import same_file as _same_file  # 以前の名前

SCHEMA = "deliver-join/0.1"
REVIEW_SCHEMA = "deliver-review/0.1"
SPLIT_SCHEMA = "deliver-split/0.1"
FADE_IN_S, FADE_OUT_S = 0.02, 0.25          # 実制作の仕上げと fx の書き出しの既定
AAC_RATE, AAC_BLOCK = 48000, 1024
REVIEW_LIMIT, REVIEW_TARGET = 28_000_000, 27_000_000      # 確認用: これ未満ならそのまま / 2 パスの目標（バイト）
PART_BYTES = 25_000_000
CMD_LINE_LIMIT = 8191                     # Windows の cmd が 1 行に読める字数（bat の行にも掛かる）
_SEGMENT = re.compile(r"seg_(\d+)_(\d+)\.mp4", re.IGNORECASE)
_NAME = re.compile(r"[A-Za-z0-9._-]+")
_TITLE_BAD = set('&|<>^%"\r\n')
BAT = '''@echo off
rem {title} の元データ（{nbytes:,} バイト）を片から結合して SHA-256 を照合します（このフォルダで実行）
cd /d "%~dp0"
for %%F in ({parts}) do if not exist "%%F" (echo 見つからない片があります: %%F & pause & exit /b 1)
copy /y /b {plus} {name} >nul
if errorlevel 1 (echo 片を結合できませんでした & pause & exit /b 1)
certutil -hashfile {name} SHA256
echo 期待する SHA-256: {sha}
certutil -hashfile {name} SHA256 | findstr /i /c:"{sha}" >nul
if errorlevel 1 (echo 【NG】一致しません。片がそろっているか確かめてください) else (echo 【OK】一致しました。{name} が元の動画です)
pause
'''
TEXT_HEAD_BAT = '''@echo off
rem {title} の元データ（{nbytes:,} バイト）を片から結合して SHA-256 を照合します（このフォルダで実行）
cd /d "%~dp0"
for %%F in ({parts}) do if not exist "%%F" (echo 見つからない片があります: %%F & pause & exit /b 1)
certutil -f -decode {text} {head} >nul
if errorlevel 1 (echo 先頭の片を base64 から戻せませんでした & pause & exit /b 1)
copy /y /b {plus} {name} >nul
if errorlevel 1 (echo 片を結合できませんでした & del {head} & pause & exit /b 1)
del {head}
certutil -hashfile {name} SHA256
echo 期待する SHA-256: {sha}
certutil -hashfile {name} SHA256 | findstr /i /c:"{sha}" >nul
if errorlevel 1 (echo 【NG】一致しません。片がそろっているか確かめてください) else (echo 【OK】一致しました。{name} が元の動画です)
pause
'''


def certutil_text(data):
    """data を certutil -encode の形の base64 のテキストにする（見出しと結びの行、64 字ごとの改行、CRLF。certutil -decode で戻る）。"""
    import base64
    body = base64.b64encode(data).decode("ascii")
    lines = [body[i:i + 64] for i in range(0, len(body), 64)]
    return ("-----BEGIN CERTIFICATE-----\r\n" + "".join(f"{line}\r\n" for line in lines) + "-----END CERTIFICATE-----\r\n").encode("ascii")


def certutil_bytes(text):
    """certutil_text の逆（見出し・結びの行と改行を除いて base64 を戻す）。"""
    import base64
    lines = text.decode("ascii").replace("\r", "").split("\n")
    return base64.b64decode("".join(line for line in lines if line and not line.startswith("-----")), validate=True)


def _ffmpeg_info():
    """使う ffmpeg の {path, version, sha256}（実行ファイルが見つからなければ sha256 は None）。"""
    command = media.ffmpeg()
    found = str(command) if Path(command).is_file() else shutil.which(str(command))
    path = Path(found) if found else None
    result = run_captured([command, "-hide_banner", "-version"], default_timeout=30)
    version = (result.stdout.splitlines() or [""])[0].strip()
    return {"path": str(path or command), "version": version, "sha256": sha256(path) if path else None}


def _run(args, log):
    """実制作の仕上げと同じ前置き（-y -hide_banner -loglevel error）で ffmpeg を動かす。失敗したら出力の終わりを添えて止める。"""
    command = [media.ffmpeg(), "-y", "-hide_banner", "-nostdin", "-loglevel", "error", *[str(a) for a in args]]
    log.append(command)
    result = run_captured(command)
    if result.returncode != 0:
        raise PipelineError(f"ffmpeg が終了コード {result.returncode} で失敗しました: {result.stderr.strip()[-800:]}")
    return command


def _segments(paths):
    """つなぐ区間の並び。フォルダ 1 つなら seg_*.mp4 を名前の順に。"""
    paths = [Path(p) for p in paths]
    if len(paths) == 1 and paths[0].is_dir():
        found = sorted(paths[0].glob("seg_*.mp4"), key=lambda p: p.name)
        if not found:
            raise PipelineError(f"{paths[0]} に区間の動画（seg_*.mp4）がありません")
        return found
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise PipelineError("区間の動画が見つかりません: " + ", ".join(missing))
    return paths


def _ranges(segments):
    """名前が seg_<最初>_<終わり>.mp4 なら [(最初, 終わり)]。すき間・重なりがあれば止める。名前が違う区間があれば None。"""
    ranges = []
    for path in segments:
        match = _SEGMENT.fullmatch(path.name)
        if match is None:
            return None
        ranges.append((int(match[1]), int(match[2])))
    for (name, (a, b)) in zip(segments, ranges):
        if b <= a:
            raise PipelineError(f"{name.name}: 終わりのコマ {b} が最初のコマ {a} 以下です")
    for (left, (_, b)), (right, (a, _)) in zip(zip(segments, ranges), zip(segments[1:], ranges[1:])):
        if a != b:
            raise PipelineError(f"区間がつながっていません: {left.name} はコマ {b} で終わり、{right.name} はコマ {a} から始まります")
    return ranges


def video_seconds(path):
    """映像の長さ（秒の Fraction）。パケットの time base・pts・長さから正確に出す（最後のパケットの終わり − 最初の pts）。

    ffmpeg が表示する fps は 23.98 のように丸めてあるので、コマ数 / fps では端数のある fps（24000/1001 など）の長さがずれる
    （14,400 コマで 600.6 秒のところが 600.5004 秒）。整数の fps なら、コマ数 / fps とまったく同じ値になる。"""
    unit, packets = media.video_packets(path)
    start = min(pts for pts, _ in packets)
    return (max(pts + length for pts, length in packets) - start) * unit


def _microseconds(seconds):
    """秒（Fraction）をマイクロ秒に丸めた concat の duration の書き方（0.416667 など）。半分は切り上げる
    （concat が区間の入れ物から読む長さと同じ丸め。ffmpeg の av_rescale の AV_ROUND_NEAR_INF）。"""
    count = int(Fraction(seconds) * 1_000_000 + Fraction(1, 2))
    return f"{count // 1_000_000}.{count % 1_000_000:06d}"


def _concat_list(segments, path, lengths):
    """ffmpeg の concat の一覧（実制作と同じ file '<スラッシュ区切りの絶対パス>'。' はエスケープする）に、区間ごとの映像の長さ
    （video_seconds。パケットの時刻から出した正確な長さ）を duration で添える。

    添えないと、concat は区間の入れ物（mp4 の edit list）の長さで次の区間の時刻を決める。ffmpeg 9.0.2 はその長さのミリ秒に満たない
    分を落として書くことがあり（12 fps の 5 コマ 416.67 ms が 416 ms）、つなぎ目ごとに後の区間が 1 ms 未満ずつ前にずれる。入れ物の
    長さが映像の長さ以上の区間（ffmpeg 7.1 が書いたもの）では、添えても添えなくても同じバイト列になる（実制作の仕上げと同じ）。"""
    lines = []
    for segment, length in zip(segments, lengths, strict=True):
        name = segment.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{name}'\nduration {_microseconds(length)}\n")
    path.write_bytes("".join(lines).encode("utf-8"))


class _Segment(TypedDict):
    path: str
    sha256: str
    frames: int
    range: list[int] | None


def _check_segment_run(folder: Path, records: list[_Segment]) -> None:
    """Only a complete legacy run can be delivered by selecting its directory."""
    marker = (folder / "legacy.log").is_file() and any(folder.glob("seg_*.log"))
    path = folder / "manifest.json"
    message = f"{folder.name} の区間が揃っていないか実行記録と一致しません。fx legacy の実行結果を確認してください"
    if not path.is_file():
        if marker:
            raise PipelineError(message)
        return
    try:
        manifest = read_json(path)
    except (OSError, PipelineError, ValueError) as error:
        if marker:
            raise PipelineError(message) from error
        return  # An unrelated studio can also use manifest.json.

    from .fx.runs import RUN_SCHEMA
    if (not isinstance(manifest, dict) or manifest.get("kind") != "legacy"
            or manifest.get("schema_version") != RUN_SCHEMA):
        if marker:
            raise PipelineError(message)
        return
    if manifest.get("status") != "succeeded" or manifest.get("technical_pass") is not True:
        raise PipelineError(f"{folder.name} の fx legacy は正常に完了していません。成功した実行のフォルダを指定してください")
    planned = manifest.get("segments")
    interval = manifest.get("interval")
    if not isinstance(planned, list) or len(planned) != len(records) or not isinstance(interval, dict):
        raise PipelineError(message)
    cuts = interval.get("cuts")
    if (not isinstance(cuts, list) or len(cuts) != len(records) + 1
            or not all(type(cut) is int for cut in cuts)
            or interval.get("frames") != sum(record["frames"] for record in records)):
        raise PipelineError(message)
    for i, (part, actual) in enumerate(zip(planned, records, strict=True)):
        filename = Path(actual["path"]).name
        if (not isinstance(part, dict) or part.get("technical_pass") is not True
                or part.get("file") != filename or part.get("sha256") != actual["sha256"]
                or part.get("frames") != actual["frames"] or part.get("frame_range") != actual["range"]
                or cuts[i:i + 2] != actual["range"]):
            raise PipelineError(f"{message}（{filename}）")


def _decoded_frames(path: Path) -> int:
    """FFmpeg can report partial progress before failing on a damaged frame."""
    decoded = probe.decode(path, "v")
    if not decoded["ok"] or decoded["frames"] <= 0:
        message = decoded["error"] or "映像のコマがありません"
        raise PipelineError(f"{path.name} を最後まで復号できません。動画を確認して再度書き出してください。{message}")
    return decoded["frames"]


def _seconds(value, option: str) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0 <= value <= sys.float_info.max):
        raise PipelineError(f"{option} に 0 以上の有限の秒数を指定してください")


def _fade_end(duration, fade_in, fade_out, tail_silence):
    """指定は復号後の最小無音長。AAC の重なる 1 ブロックと MP4 の時刻丸め（1 ms）を見込む。"""
    last = round(duration * AAC_RATE) - math.ceil(tail_silence * AAC_RATE)
    end = max(0, ((last - AAC_RATE // 1000) // AAC_BLOCK - 1) * AAC_BLOCK)
    if end < round(fade_in * AAC_RATE) + round(fade_out * AAC_RATE) or (not end and last > 0):
        raise PipelineError("フェードと --tail-silence に AAC 用の余白を確保できません。合計を映像より 0.044 秒以上短くしてください")
    return end


def _silent_tail(master, channels, duration, fade_end, requested):
    """全チャンネルが厳密にゼロの連続標本を数える。映像終端後の AAC の埋め草は含めない。"""
    import numpy as np

    if not channels:
        raise PipelineError("--tail-silence の検証に必要な音声のチャンネル数を読めません")
    total = round(duration * AAC_RATE)
    args = [media.ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-i", str(master), "-map", "0:a:0",
            "-af", f"atrim=start_sample={fade_end}:end_sample={total}", "-f", "f32le", "pipe:1"]
    zeros = 0
    with tempfile.TemporaryFile() as errors, process.Stream(args, stderr=errors) as reader:
        while chunk := reader.read(8192 * channels * 4):
            if len(chunk) % (channels * 4):
                raise PipelineError("--tail-silence の復号標本が途中で途切れました")
            samples = np.frombuffer(chunk, dtype="<f4").reshape(-1, channels)
            active = np.flatnonzero(np.any(samples != 0, axis=1))
            zeros = len(samples) - int(active[-1]) - 1 if active.size else zeros + len(samples)
        if reader.wait():
            errors.seek(0)
            raise PipelineError(f"--tail-silence の復号に失敗しました: {errors.read().decode('utf-8', 'replace')[-300:]}")
    if zeros < math.ceil(requested * AAC_RATE):
        raise PipelineError(f"--tail-silence {requested:g} 秒に対し復号後の無音は {zeros / AAC_RATE:g} 秒です。音源の長さを確認してください")
    return {"tail_silence_s": requested, "fade_end_s": fade_end / AAC_RATE, "verified_silence_s": zeros / AAC_RATE}


def _audio_filters(duration, fade_in, fade_out, end):
    fades = [f"afade=t=in:st=0:d={float(fade_in)}"] if fade_in > 0 else []
    if end is not None:
        # 出力の標本単位で指定する。ns=1 は直前の 1 標本を等倍で残し、指定位置から 0 にする。
        length = min(end, max(1, round(fade_out * 48000)))
        fades.extend(["aresample=48000", "asetpts=N/SR/TB",
                      f"afade=t=out:ss={end - length}:ns={length}" if end else "volume=0"])
    elif fade_out > 0:
        fades.append(f"afade=t=out:st={duration - fade_out:.6f}:d={float(fade_out)}")
    return fades


def _validate_join_inputs(sources, segments, out, audio, audio_start, fade_in, fade_out, tail_silence):
    if out.suffix.lower() != ".mp4":
        raise PipelineError(f"--out は .mp4 にしてください: {out.name}")
    _seconds(fade_in, "--fade-in")
    _seconds(fade_out, "--fade-out")
    _seconds(tail_silence, "--tail-silence")
    if tail_silence and audio is None:
        raise PipelineError("--tail-silence には --audio が必要です")
    if audio is not None and not Path(audio).is_file():
        raise PipelineError(f"音声が見つかりません: {audio}")
    _seconds(audio_start, "--audio-start")
    inputs = {_same_file(path): path.name for path in segments}
    if audio is not None:
        inputs[_same_file(audio)] = Path(audio).name
    if _same_file(out) in inputs:          # 置き換えると入力が消える（区間のフォルダに書く、--audio に動画を渡すなど）
        raise PipelineError(f"--out {out.name} は入力（{inputs[_same_file(out)]}）と同じファイルです。入力は --force でも上書きしません")
    record_path = out.with_name(f"{out.stem}.deliver.json")
    if _same_file(record_path) in inputs:  # 記録を書くと入力が JSON で置き換わる
        raise PipelineError(f"記録 {record_path.name} が入力（{inputs[_same_file(record_path)]}）と同じファイルになります。--out の名前を変えてください")
    ranges = _ranges(segments)
    infos = [probe.inspect(p)["video"] for p in segments]
    keys = {(i["codec"], i["pix_fmt"], i["width"], i["height"], i["fps"]) for i in infos}
    if len(keys) != 1:
        raise PipelineError("区間の寸法・fps・映像の符号化がそろっていません（再エンコードせずにつなぐため）: "
                            + "; ".join(f"{p.name} {i['codec']} {i['pix_fmt']} {i['width']}x{i['height']} {i['fps']}fps"
                                        for p, i in zip(segments, infos, strict=True)))
    fps = infos[0]["fps"]
    if not fps or not math.isfinite(fps) or fps <= 0:
        raise PipelineError(f"{segments[0].name} の fps を読み取れません")
    return record_path, ranges, fps


def join(segments, out, audio=None, audio_start=0.0, fade_in=FADE_IN_S, fade_out=FADE_OUT_S, force=False, *,
         tail_silence=0.0, progress=None):
    """区間をつないで（音を付けて）元データを書き、結果の辞書を返す。"""
    sources = [Path(path) for path in segments]
    segments = _segments(sources)
    out = Path(out)
    record_path, ranges, fps = _validate_join_inputs(sources, segments, out, audio, audio_start, fade_in, fade_out, tail_silence)
    if progress:
        progress("[deliver] 1/4 元の映像を確認")
    records: list[_Segment] = []
    for index, path in enumerate(segments):
        frames = _decoded_frames(path)
        expected = None if ranges is None else ranges[index][1] - ranges[index][0]
        if expected is not None and frames != expected:
            raise PipelineError(f"{path.name} のコマ数 {frames} が名前の区間 {ranges[index][0]}〜{ranges[index][1]}（{expected} コマ）と合いません")
        records.append({"path": str(path), "sha256": sha256(path), "frames": frames,
                        "range": None if ranges is None else list(ranges[index])})
    if len(sources) == 1 and sources[0].is_dir():
        _check_segment_run(sources[0], records)
    total = sum(r["frames"] for r in records)
    if progress:
        progress("[deliver] 2/4 映像をつなぎ、コマ数を照合")
    lengths = [video_seconds(path) for path in segments]
    duration = float(sum(lengths, Fraction(0)))                                    # 表示の fps（丸めてある）では割らない
    if audio is not None and fade_in + fade_out > duration:                        # フェードは音にだけ掛ける
        raise PipelineError(f"フェード（{fade_in:g} + {fade_out:g} 秒）が長さ {duration:g} 秒より長いです")
    if tail_silence and fade_in + fade_out + tail_silence > duration + 1e-9:
        raise PipelineError(f"フェードと --tail-silence の合計が映像の長さ {duration:g} 秒より長いです")
    fade_end = _fade_end(duration, fade_in, fade_out, tail_silence) if tail_silence else None
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".deliver-", dir=out.parent))       # 置き換えを同じドライブで行うため、出力の隣に作る
    commands = []
    try:
        listing = work / "concat.txt"
        _concat_list(segments, listing, lengths)
        video = work / "video.mp4"
        # 区間の音声まで写すと、捨てる AAC の先行パケットで映像の先頭がずれることがある。
        # 長さを測った先頭の映像だけをつなぎ、音は次の工程で指定音源から付ける。
        _run(["-f", "concat", "-safe", "0", "-i", listing, "-map", "0:v:0", "-c", "copy", video], commands)
        joined = _decoded_frames(video)
        if joined != total:
            raise PipelineError(f"つないだ映像のコマ数 {joined} が区間の合計 {total} と合いません")
        master = work / "master.mp4"
        if progress:
            progress("[deliver] 3/4 " + ("音を付けて動画を作成" if audio is not None else "無音の動画を作成"))
        if audio is not None:
            sound = work / "audio.m4a"
            fades = _audio_filters(duration, fade_in, fade_out, fade_end)
            _run(["-ss", f"{audio_start:.6f}", "-t", f"{duration:.6f}", "-i", Path(audio), *(["-af", ",".join(fades)] if fades else []),
                  "-c:a", "aac", "-b:a", "192k", "-ar", "48000", sound], commands)
            _run(["-i", video, "-i", sound, "-map", "0:v", "-map", "1:a", "-c", "copy", "-t", f"{duration:.6f}", "-movflags", "+faststart",
                  master], commands)
        else:
            _run(["-i", video, "-map", "0:v", "-c", "copy", "-t", f"{duration:.6f}", "-movflags", "+faststart", master], commands)
        if progress:
            progress("[deliver] 4/4 動画を検査して保存")
        payload_sha = sha256(master)
        check = probe.check_video(master, fps=fps, frames=total, audio=audio is not None, audio_s=duration if audio is not None else None)
        margin = {}
        if fade_end is not None:
            margin = _silent_tail(master, (check["audio"] or {}).get("channels"), duration, fade_end, tail_silence)
        record = {"schema_version": SCHEMA, "segments": records, "fps": fps, "frames": total, "duration_s": round(duration, 6),
                  "audio": None if audio is None else {"path": str(audio), "sha256": sha256(audio), "start_s": audio_start,
                                                       "duration_s": round(duration, 6), "fade_in_s": fade_in, "fade_out_s": fade_out,
                                                       **margin,
                                                       "codec": "aac 192k 48000Hz"},
                  "ffmpeg": _ffmpeg_info(), "commands": [[str(part) for part in command[1:]] for command in commands],
                  "master": {"path": str(out), "bytes": master.stat().st_size, "sha256": payload_sha},
                  "check": check, "technical_pass": check["pass"]}
        state = _publish(master, out, force, record_path, record, "master")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"master": str(out), "sha256": record["master"]["sha256"], "bytes": record["master"]["bytes"], "state": state,
            "frames": total, "fps": fps, "duration_s": record["duration_s"], "segments": len(records),
            "audio": None if audio is None else str(audio), "technical_pass": check["pass"], "failures": check["failures"],
            "record": str(record_path)}


# ---- 確認用の小さい版 ---------------------------------------------------------------------------

def _ssim(review, master):
    """ffmpeg の ssim（All）。読めなければ None。"""
    command = [media.ffmpeg(), "-hide_banner", "-nostdin", "-i", str(review), "-i", str(master), "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-"]
    result = run_captured(command)
    found = re.search(r"All:([0-9.]+)", result.stderr)
    return float(found.group(1)) if found else None


OWNER = "owner.json"


def _publishing_dir(out):
    # 同じ出力を同時に差し替えない。長いファイル名をそのまま伸ばさない。
    key = hashlib.sha256(os.fsencode(out.name.casefold())).hexdigest()[:24]
    return out.parent / f".deliver-{key}.pending"


def _recover(pending, out, record_path, entry):
    """途中で止まった保存の残りを片付けて True。決められなければ何も変えずに False。

    呼ぶ側が output_lock を持つので、同じ PC の同じロックを使う保存は動いていない。残した側がそれと同じと分かるときだけ直す。
    """
    try:
        if read_json(pending / OWNER) != locks.output_domain():
            return False
        previous = pending / "previous.json"
        if previous.is_file():
            if not os.path.lexists(record_path):
                os.replace(previous, record_path)                  # 前の記録をよけた直後に止まった
            else:
                current = sha256(out) if out.is_file() else None
                if current is not None and current == read_json(record_path)[entry]["sha256"]:
                    previous.unlink()                              # 動画も記録も新しいものに替わっていた
                elif current is not None and current == read_json(previous)[entry]["sha256"]:
                    os.replace(previous, record_path)              # 記録だけが新しくなっていた
                else:
                    return False
        (pending / OWNER).unlink()
        pending.rmdir()
    except (OSError, PipelineError, ValueError, KeyError, TypeError):
        return False
    print(f"{out.name} の前の保存が途中で止まっていたので、残りを片付けて続けます。", file=sys.stderr)
    return True


def _publish(produced, out, force, record_path, record, entry):
    """検査と記録の作成を先に終え、動画は最後の 1 操作で置き換える。"""
    with locks.output_lock(out):
        return _publish_locked(produced, out, force, record_path, record, entry)


def _publish_locked(produced, out, force, record_path, record, entry):
    dest = record[entry]
    pending = _publishing_dir(out)
    try:
        try:
            pending.mkdir()
        except FileExistsError:
            if not _recover(pending, out, record_path, entry):
                raise
            pending.mkdir()
    except FileExistsError as exc:
        raise PipelineError(
            f"{out.name} は保存中か、前の保存が途中で止まりました。"
            f"処理中なら終了を待ってください。中断後は動画・記録と {pending} を保管し、別名で保存してください。"
        ) from exc
    try:
        atomic_json(pending / OWNER, locks.output_domain())
        if os.path.lexists(record_path) and not (record_path.is_file() or record_path.is_symlink()):
            raise PipelineError(f"記録の保存先がファイルではありません。{record_path}")
        if out.is_file():
            if not record["technical_pass"]:
                raise PipelineError(f"構造検査を通らないため {out.name} を置き換えません。"
                                    + " / ".join(record["check"]["failures"][:3]))
            if sha256(out) == dest["sha256"]:
                dest["state"] = "unchanged"
                atomic_json(record_path, record)
                return "unchanged"
            if not force:
                raise PipelineError(f"中身の違う {out.name} が既にあります（上書きするなら --force）")
        dest["state"] = "written"
        temporary = produced.parent / "record.json"
        atomic_json(temporary, record)
        previous = pending / "previous.json"
        had_record = record_path.is_file() or record_path.is_symlink()
        if had_record:
            os.replace(record_path, previous)
        installed = False
        try:
            os.replace(temporary, record_path)
            installed = True
            os.replace(produced, out)
        except BaseException:
            try:
                if had_record:
                    os.replace(previous, record_path)
                elif installed:
                    record_path.unlink()
            except OSError as restore:
                raise PipelineError(f"{out.name} の記録を戻せません。{record_path} と {pending} を確認してください。") from restore
            raise
        if had_record:
            try:
                previous.unlink()
            except OSError as error:
                raise PipelineError(f"{out.name} と記録は保存済みです。前の記録が {pending} に残っています。") from error
        return "written"
    finally:
        # 復元に失敗したときは、前の記録ごと残す。内容のある場所を削除しない。
        try:
            if not (pending / "previous.json").exists():
                (pending / OWNER).unlink(missing_ok=True)
                pending.rmdir()
        except OSError:
            pass


def review_copy(master, out, limit=REVIEW_LIMIT, target=REVIEW_TARGET, maxrate="11M", bufsize="22M", preset="slow", threads=1,
                force=False):
    """確認用の小さい版を書き、結果の辞書を返す。"""
    master, out = Path(master), Path(out)
    if not master.is_file():
        raise PipelineError(f"元データが見つかりません: {master}")
    if out.suffix.lower() != ".mp4":
        raise PipelineError(f"--out は .mp4 にしてください: {out.name}")
    if _same_file(out) == _same_file(master):
        raise PipelineError("--out が元データと同じファイルです")
    record_path = out.with_name(f"{out.stem}.review.json")
    if _same_file(record_path) == _same_file(master):    # 記録を書くと元データが JSON で置き換わる
        raise PipelineError(f"記録 {record_path.name} が元データと同じファイルになります。--out の名前を変えてください")
    for option, value in (("--target-bytes", target), ("--limit-bytes", limit)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise PipelineError(f"{option} は整数で指定し、0 より大きくしてください")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 0:
        raise PipelineError(f"--threads は 0（ffmpeg に任せる）か 1 以上にしてください: {threads}")
    info = probe.inspect(master)
    fps = info["video"]["fps"]
    if not fps or not math.isfinite(fps) or fps <= 0:
        raise PipelineError(f"{master.name} の fps を読み取れません")
    frames = _decoded_frames(master)
    duration = float(video_seconds(master))        # 表示の fps（丸めてある）では割らない。整数の fps ならコマ数 / fps と同じ
    size = master.stat().st_size
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".deliver-", dir=out.parent))
    commands, rate, ssim = [], None, 1.0
    try:
        review = work / "review.mp4"
        if size < limit:
            shutil.copyfile(master, review)
            method = f"元データをそのまま（{limit:,} バイト未満）"
        else:
            rate = int((target * 8 / duration - 192e3) * 0.985)
            if rate <= 0:
                raise PipelineError(f"--target-bytes {target:,} では、長さ {duration:g} 秒の映像に使えるビットレートが残りません")
            log = work / "2pass"
            encoder = ["-c:v", "libx264", *(["-threads", str(threads)] if threads else []), "-preset", preset, "-b:v", str(rate),
                       "-maxrate", maxrate, "-bufsize", bufsize, "-pix_fmt", "yuv420p"]
            _run(["-i", master, *encoder, "-pass", "1", "-passlogfile", log, "-an", "-f", "null", os.devnull], commands)
            _run(["-i", master, *encoder, "-pass", "2", "-passlogfile", log, "-c:a", "copy", "-movflags", "+faststart", review], commands)
            ssim = _ssim(review, master)
            method = f"2 パス {rate / 1e6:.2f} Mbps（maxrate {maxrate}）"
        written = _decoded_frames(review)
        if written != frames:
            raise PipelineError(f"確認用の版のコマ数 {written} が元データの {frames} と合いません")
        check = probe.check_video(review, fps=fps, frames=frames, audio=info["audio"] is not None)
        record = {"schema_version": REVIEW_SCHEMA,
                  "master": {"path": str(master), "bytes": size, "sha256": sha256(master), "frames": frames, "fps": fps},
                  "method": method, "settings": {"limit_bytes": limit, "target_bytes": target, "video_bitrate": rate, "maxrate": maxrate,
                                                 "bufsize": bufsize, "preset": preset, "threads": threads},
                  "repeatable": rate is None or threads == 1,
                  "ffmpeg": _ffmpeg_info(), "commands": [[str(part) for part in command[1:]] for command in commands],
                  "review": {"path": str(out), "bytes": review.stat().st_size, "sha256": sha256(review)},
                  "ssim_vs_master": ssim, "check": check, "technical_pass": check["pass"]}
        state = _publish(review, out, force, record_path, record, "review")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"review": str(out), "bytes": record["review"]["bytes"], "sha256": record["review"]["sha256"], "state": state,
            "method": method, "ssim_vs_master": ssim, "repeatable": record["repeatable"], "frames": frames,
            "technical_pass": check["pass"], "failures": check["failures"], "record": str(record_path)}


# ---- 受け渡しの片 ----------------------------------------------------------------------------------

def top_boxes(path):
    """MP4 のいちばん上の箱の名前の並び（ftyp・moov・mdat など）。"""
    path = Path(path)
    size, out, position = path.stat().st_size, [], 0
    with path.open("rb") as stream:
        while position < size:
            stream.seek(position)
            head = stream.read(16)
            if len(head) < 8:
                raise PipelineError(f"{path.name} の箱を読めません（{position} バイト目）")
            length = int.from_bytes(head[:4], "big")
            if length == 1:
                length = int.from_bytes(head[8:16], "big")
            elif length == 0:
                length = size - position
            if length < 8:
                raise PipelineError(f"{path.name} の箱の大きさが壊れています（{position} バイト目）")
            out.append(head[4:8].decode("latin1"))
            position += length
    return out


def _write_new(path, data):
    """data を、同じフォルダに新しく作った一時ファイル（ランダムな名前。既にあるファイルやリンクには作らない）に書いてから、
    path へ置き換える。決まった名前（<名前>.tmp）だと、既にある同じ名前のファイルを書き換えて消したり、それが元データへの
    リンクなら元データを書き換えたりする。path がリンクなら、リンクそのものを置き換える（リンクの先は書き換えない）。"""
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _fits_cp932(text):
    try:
        text.encode("cp932")
    except UnicodeEncodeError:
        return False
    return True


def _sums_name(name):
    """片の SHA256SUMS の名前（実制作と同じく、NAME の _master より前。_master が無ければ拡張子の前）。"""
    stem = name.rsplit("_master", 1)[0] if "_master" in name else Path(name).stem
    return f"{stem}_parts_SHA256SUMS.txt"


def _prepare_split_plan(master, out_dir, part_bytes, name, title, text_head, sh):
    if not master.is_file():
        raise PipelineError(f"元データが見つかりません: {master}")
    name = name or master.name
    problem = deliver_scripts.name_problem(name)
    if problem:
        raise PipelineError(f"--name を変えてください（結合のスクリプトで使うため）: {name!r} は{problem}")
    title = title if title is not None else name
    bad = sorted(set(title) & _TITLE_BAD)
    if bad:
        raise PipelineError(f"--title に bat で使えない字 {' '.join(repr(c) for c in bad)} があります")
    encoding = "cp932" if _NAME.fullmatch(name) and _fits_cp932(title) else "utf-8"
    if part_bytes < 1:
        raise PipelineError(f"--part-bytes は 1 以上にしてください: {part_bytes}")
    if text_head < 0:
        raise PipelineError(f"--text-head は 0 以上にしてください（0 は使わない）: {text_head}")
    folder = out_dir.resolve()             # "." で渡されても、記録は片のフォルダの隣に、フォルダの名前で書く
    if not folder.name:
        raise PipelineError(f"--out には名前のあるフォルダを指定してください（記録をその隣の <フォルダの名前>.split.json に書くため）: {out_dir}")
    boxes = top_boxes(master)
    if "moov" not in boxes or "mdat" not in boxes or boxes.index("moov") > boxes.index("mdat"):
        raise PipelineError(f"{master.name} は moov が mdat より前にありません（faststart で書き直してください）: {boxes}")
    total = master.stat().st_size
    head_bytes = min(text_head, total)              # 0 なら、先頭もほかと同じバイトの片
    count = 1 + -(-(total - head_bytes) // part_bytes) if head_bytes else max(1, -(-total // part_bytes))
    width = max(2, len(str(count - 1)))
    parts = [f"{name}.part{i:0{width}d}" for i in range(count)]
    digest = sha256(master)
    if head_bytes:
        text_name = f"{parts[0]}.b64"                 # 渡すのはテキストの片と、2 本目からのバイトの片
        pieces = [text_name] + parts[1:]
        bat = TEXT_HEAD_BAT.format(title=title, nbytes=total, parts=" ".join(pieces), text=text_name, head=parts[0],
                                   plus=" + ".join(parts), name=name, sha=digest)
    else:
        pieces = parts
        bat = BAT.format(title=title, nbytes=total, parts=" ".join(parts), plus=" + ".join(parts), name=name, sha=digest)
    longest = max(len(line) for line in bat.splitlines())
    if longest > CMD_LINE_LIMIT or encoding == "utf-8":   # 上の雛形は片の名前を 1 行に並べるので、片が多いと cmd が読めない行になる
        encoding = "utf-8"
        bat = deliver_scripts.long_bat(title, total, pieces, parts, name, digest)
    scripts = {"join_master.bat": bat.replace("\n", "\r\n").encode(encoding)}
    if sh:
        scripts["join_master.sh"] = deliver_scripts.posix_sh(title, total, pieces, parts, name, digest).encode("utf-8")
    return name, title, encoding, folder, boxes, total, head_bytes, parts, pieces, digest, scripts


def _write_and_verify_split_parts(master, out_dir, pieces, parts, head_bytes, part_bytes, scripts, name, digest):
    records = []
    with master.open("rb") as stream:
        if head_bytes:
            head = stream.read(head_bytes)
            target = out_dir / pieces[0]
            _write_new(target, certutil_text(head))
            records.append({"name": pieces[0], "bytes": target.stat().st_size, "sha256": sha256(target), "kind": "base64",
                            "decoded_name": parts[0], "decoded_bytes": len(head), "decoded_sha256": hashlib.sha256(head).hexdigest()})
        for part in pieces[1:] if head_bytes else parts:
            data = stream.read(part_bytes)
            target = out_dir / part
            _write_new(target, data)
            records.append({"name": part, "bytes": len(data), "sha256": sha256(target)})
    for script, content in scripts.items():
        _write_new(out_dir / script, content)
    sums = "".join(f"{r['sha256']}  {r['name']}\n" for r in records) + f"{digest}  {name}\n"
    sums_path = out_dir / _sums_name(name)
    _write_new(sums_path, sums.encode("utf-8"))
    joined = hashlib.sha256()
    for part in pieces:
        if head_bytes and part == pieces[0]:
            joined.update(certutil_bytes((out_dir / part).read_bytes()))      # bat の certutil -decode と同じく、テキストから戻す
            continue
        with (out_dir / part).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                joined.update(block)
    if joined.hexdigest() != digest:
        raise PipelineError("片をつないだ sha256 が元データと合いません（書き出しの途中で元データが変わった可能性があります）")
    return records, sums_path, joined.hexdigest()


def split(master, out_dir, part_bytes=PART_BYTES, name=None, title=None, force=False, text_head=0, *, sh=False):
    """元データを片に切り、結合の bat と SHA256SUMS を書いて、結果の辞書を返す。
    text_head > 0 なら、先頭 text_head バイトを certutil の形の base64 のテキストの片（<NAME>.part00.b64）にし、
    残りを part_bytes ごとの片（<NAME>.part01 …）にする（受け渡しの経路が MP4 の頭を書き換えても、つなげるように）。"""
    master, out_dir = Path(master), Path(out_dir)
    name, title, encoding, folder, boxes, total, head_bytes, parts, pieces, digest, scripts = _prepare_split_plan(
        master, out_dir, part_bytes, name, title, text_head, sh)
    streams = probe.inspect(master)
    targets = [out_dir / p for p in pieces] + [out_dir / p for p in scripts] + [out_dir / _sums_name(name)]
    record_path = folder.parent / f"{folder.name}.split.json"
    if any(_same_file(target) == _same_file(master) for target in targets + [record_path]):     # 置き換えると元データが消える
        raise PipelineError(f"片・bat・SHA256SUMS・記録の名前が元データ {master.name} と同じになります。--name か --out を変えてください"
                            "（元データは --force でも上書きしません）")
    if not force:
        clash = [t.name for t in targets if t.exists()]
        if clash:
            raise PipelineError(f"{out_dir} に同じ名前のファイルがあります（上書きするなら --force）: {', '.join(clash)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    records, sums_path, joined_sha256 = _write_and_verify_split_parts(master, out_dir, pieces, parts, head_bytes, part_bytes, scripts, name, digest)
    ok = True
    record = {"schema_version": SPLIT_SCHEMA,
              "master": {"path": str(master), "name": name, "bytes": total, "sha256": digest, "top_boxes": boxes,
                         "video": streams["video"], "audio": streams["audio"]},
              "part_bytes": part_bytes, "parts": records,
              "bat": {"name": "join_master.bat", "encoding": encoding, "newline": "CRLF", "sha256": sha256(out_dir / "join_master.bat")},
              "sums": {"name": sums_path.name, "sha256": sha256(sums_path)},
              "join_check": {"ok": ok, "joined_sha256": joined_sha256, "how": "片を順につないで sha256 を数えた（bat は実行していない）"}}
    if sh:
        record["sh"] = {"name": "join_master.sh", "encoding": "utf-8", "newline": "LF", "sha256": sha256(out_dir / "join_master.sh")}
    if head_bytes:
        record["text_head"] = {"bytes": head_bytes, "piece": pieces[0], "decoded_name": parts[0],
                               "format": "certutil -encode の形（-----BEGIN CERTIFICATE----- の行・64 字ごとの改行・CRLF・-----END CERTIFICATE----- の行）",
                               "how": "bat が certutil -f -decode で先頭の片を戻してからつなぎ、つないだ後に戻した片を消す"}
    atomic_json(record_path, record)
    return {"dir": str(out_dir), "parts": [r["name"] for r in records], "part_bytes": part_bytes, "text_head": head_bytes,
            "bat": str(out_dir / "join_master.bat"), **({"sh": str(out_dir / "join_master.sh")} if sh else {}),
            "sums": str(sums_path), "master_sha256": digest, "join_check": ok, "record": str(record_path)}
