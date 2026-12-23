"""`mv deliver join` と、cv2 を使わない共通の書き出し（encode.py）。

つなぎと音は、実制作の仕上げの手順（ffmpeg の引数をそのまま写した ref_join）と、同じ入力で同じバイト列になるかを比べる。
"""
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from fx_synth import run_cli

from mv_pipeline import deliver, encode, locks, media
from mv_pipeline.fx import probe
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256

SIZE, FPS = (64, 36), 12


def segment(path, first, count, size=SIZE, fps=FPS):
    """コマ番号 first から count コマの区間の動画（色が少しずつ変わる）。"""
    def frames():
        for n in range(first, first + count):
            image = np.zeros((size[1], size[0], 3), np.uint8)
            image[..., 0] = (n * 9) % 256
            image[: size[1] // 2, :, 1] = 200
            image[:, n % size[0]] = 255
            yield image
    encode.write_video(path, frames(), size, fps, 18, count)
    return path


def tone(path, seconds=4.0, rate=48000):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        n = int(seconds * rate)
        mono = (12000.0 * np.sin(2.0 * np.pi * 440.0 * np.arange(n, dtype=np.float64) / rate)).astype("<i2")
        stereo = np.repeat(mono[:, None], 2, axis=1)
        stream.writeframes(stereo.tobytes())
    return path


@pytest.fixture(scope="module")
def segments(tmp_path_factory):
    folder = tmp_path_factory.mktemp("deliver_segments") / "render"
    folder.mkdir()
    for first, count in ((0, 6), (6, 5), (11, 7)):
        segment(folder / f"seg_{first:05d}_{first + count:05d}.mp4", first, count)
    return folder


def _box(data, kind):
    """1 本の流れの mp4 で、kind の箱の中身の始まり（版が 0 であること）。"""
    at = data.find(kind)
    assert at > 0 and data.find(kind, at + 1) < 0 and data[at + 4] == 0, kind
    return at + 4


def set_edit_list(path, rounding):
    """映像の edit list の長さ（映画の時間単位）を、メディアの長さを rounding（math.floor / math.ceil）で丸めた値に書き換える。
    ffmpeg 7.1 は切り上げ（入れ物の長さが映像以上）、ffmpeg 9.0.2 はミリ秒に満たない分を落とすことがある（12 fps の 5 コマ: 417 → 416）。"""
    data = bytearray(path.read_bytes())
    movie_scale = struct.unpack(">I", data[_box(data, b"mvhd") + 12:][:4])[0]
    media = _box(data, b"mdhd")
    media_scale, media_length = struct.unpack(">II", data[media + 12:media + 20])
    edit = _box(data, b"elst")
    assert struct.unpack(">I", data[edit + 4:edit + 8])[0] == 1
    data[edit + 8:edit + 12] = struct.pack(">I", rounding(Fraction(media_length * movie_scale, media_scale)))
    path.write_bytes(bytes(data))


def frame_times(path):
    """映像のコマの表示の時刻（秒の Fraction。小さい順）。"""
    text = subprocess.run([media.ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                           "-f", "framecrc", "-"], capture_output=True, text=True, check=True).stdout
    base = Fraction(*map(int, [line for line in text.splitlines() if line.startswith("#tb 0:")][0].split(":")[1].split("/")))
    return sorted(int(line.split(",")[2]) * base for line in text.splitlines() if line and not line.startswith("#"))


# ---- 実制作の仕上げの手順（写し） ---------------------------------------------------------------------

def ref_join(segs, wav, t0, dur, fade_in, fade_out, out_dir):
    def run(args):
        subprocess.run([media.ffmpeg(), '-y', '-hide_banner', '-loglevel', 'error'] + args, check=True)
    lst = out_dir / 'concat.txt'
    lst.write_text(''.join(f"file '{str(s).replace(os.sep, '/')}'\n" for s in segs), encoding='utf-8')
    vid = out_dir / 'video_r.mp4'
    run(['-f', 'concat', '-safe', '0', '-i', str(lst), '-c', 'copy', str(vid)])
    aud = out_dir / 'audio_r.m4a'
    run(['-ss', f'{t0:.6f}', '-t', f'{dur:.6f}', '-i', str(wav), '-af',
         f"afade=t=in:st=0:d={fade_in},afade=t=out:st={dur - fade_out:.6f}:d={fade_out}",
         '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', str(aud)])
    master = out_dir / 'master_r.mp4'
    run(['-i', str(vid), '-i', str(aud), '-map', '0:v', '-map', '1:a', '-c', 'copy', '-t', f'{dur:.6f}', '-movflags', '+faststart', str(master)])
    return master


@pytest.mark.parametrize("replacement", [True, False])
def test_join_discards_segment_audio_before_it_can_shift_video(tmp_path, replacement):
    """各区間に AAC があっても、新しい音の有無にかかわらず最初の映像は 0 秒。"""
    video = segment(tmp_path / "silent.mp4", 0, 30, fps=30)
    sound = tone(tmp_path / "tone.wav", 2.0)
    source = tmp_path / "with_audio.mp4"
    subprocess.run([media.ffmpeg(), "-nostdin", "-v", "error", "-i", str(video), "-i", str(sound),
                    "-t", "1", "-c:v", "copy", "-c:a", "aac", str(source)], check=True)
    assert frame_times(source)[0] == 0
    master = tmp_path / "out.mp4"
    deliver.join([source, source], master, sound if replacement else None)
    assert frame_times(master) == [Fraction(i, 30) for i in range(60)]
    assert (probe.inspect(master)["audio"] is not None) == replacement


def test_join_equals_the_private_finish_and_records_it(segments, tmp_path):
    # 実制作の区間（ffmpeg 7.1）と同じく、区間の入れ物の長さが映像以上のときに、実制作の仕上げと同じバイト列になる
    local_segments = tmp_path / "render"
    shutil.copytree(segments, local_segments)
    for path in local_segments.glob("seg_*.mp4"):
        set_edit_list(path, math.ceil)
    wav = tone(tmp_path / "song.wav")
    result = deliver.join([local_segments], tmp_path / "out" / "master.mp4", wav, audio_start=0.5, fade_in=0.02, fade_out=0.5)
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    ref = ref_join(sorted(local_segments.glob("seg_*.mp4")), wav, 0.5, 18 / FPS, 0.02, 0.5, ref_dir)
    assert result["sha256"] == sha256(ref) and result["frames"] == 18 and result["technical_pass"], result
    record = read_json(tmp_path / "out" / "master.deliver.json")
    assert record["schema_version"] == "deliver-join/0.1" and [s["range"] for s in record["segments"]] == [[0, 6], [6, 11], [11, 18]]
    assert record["audio"]["start_s"] == 0.5 and record["audio"]["sha256"] == sha256(wav) and record["master"]["state"] == "written"
    assert record["ffmpeg"]["version"].startswith("ffmpeg version") and len(record["commands"]) == 3
    assert "afade=t=in:st=0:d=0.02,afade=t=out:st=1.000000:d=0.5" in record["commands"][1]
    assert record["check"]["audio"]["decoded_s"] == pytest.approx(1.5, abs=0.1)
    again = deliver.join([local_segments], tmp_path / "out" / "master.mp4", wav, audio_start=0.5, fade_in=0.02, fade_out=0.5)
    assert again["state"] == "unchanged" and again["sha256"] == result["sha256"]
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.startswith(".deliver-")]       # 作業フォルダは残さない


@pytest.mark.parametrize("fade", [0.0, 0.25])
def test_join_tail_silence_after_aac(segments, tmp_path, fade):
    from mv_pipeline.audio import end
    from mv_pipeline.gate import tail

    wav = tone(tmp_path / "song.wav", rate=44100)
    out = tmp_path / "silent-end.mp4"
    code, result, err = run_cli("deliver", "join", segments, "--out", out, "--audio", wav, "--audio-start", "0.4",
                                "--fade-out", str(fade), "--tail-silence", "0.12")
    assert code == 0 and result["technical_pass"], err
    assert result["duration_s"] == 1.5 and result["frames"] == 18
    audio = read_json(result["record"])["audio"]
    assert audio["tail_silence_s"] == 0.12
    assert 0.12 <= audio["verified_silence_s"] <= 0.165
    assert 1.5 - .165 <= audio["fade_end_s"] < 1.5 - .12
    report = tail.measure(out, tail.settings())
    assert report["status"] == "pass" and not report["measure"]["cut_while_sounding"]
    samples = end.decode(out, 48000)
    assert not samples[66240:72000].any()
    i = round((audio["fade_end_s"] - 0.1) * 48000)
    peak = np.max(np.abs(samples[i:i + 960]))
    ratio = peak / np.max(np.abs(samples[24000:48000]))
    assert (0.30 < ratio < 0.50) if fade else ratio > 0.9


def test_join_tail_silence_invalid(segments, tmp_path):
    out = tmp_path / "master.mp4"
    for value in (-0.1, math.nan, math.inf, True, 1.4, 1.23):
        with pytest.raises(PipelineError, match="tail-silence"):
            deliver.join([segments], out, tone(tmp_path / "song.wav"), tail_silence=value)
    with pytest.raises(PipelineError, match="--audio"):
        deliver.join([segments], out, tail_silence=0.1)
    assert not out.exists()


def test_short_audio_cannot_claim_a_silent_tail_or_replace_a_master(segments, tmp_path):
    out = tmp_path / "master.mp4"
    out.write_bytes(b"previous export")
    with pytest.raises(PipelineError, match="tail-silence"):
        deliver.join([segments], out, tone(tmp_path / "short.wav", seconds=.75), tail_silence=.12, force=True)
    assert out.read_bytes() == b"previous export"


def test_join_keeps_the_frame_grid_when_a_segment_container_is_cut_short(segments, tmp_path):
    # ffmpeg 9.0.2 は区間の edit list の長さのミリ秒に満たない分を落とすことがあり、concat がその長さで次の区間の時刻を決めると、
    # 後の区間が前にずれる（12 fps の 5 コマの区間の後が 8/12288 秒）。join は区間の正確な長さを一覧に添えるので、コマの格子に乗る
    local_segments = tmp_path / "render"
    shutil.copytree(segments, local_segments)
    for path in local_segments.glob("seg_*.mp4"):
        set_edit_list(path, math.floor)
    grid = [Fraction(n, FPS) for n in range(18)]
    plain = tmp_path / "plain"
    plain.mkdir()
    listing = plain / "concat.txt"
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in sorted(local_segments.glob("seg_*.mp4"))), encoding="utf-8")
    subprocess.run([media.ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(plain / "video.mp4")], check=True)
    assert frame_times(plain / "video.mp4") != grid                                       # 長さを添えないと、ずれる（この試験の前提）
    result = deliver.join([local_segments], tmp_path / "master.mp4", tone(tmp_path / "song.wav"))
    assert frame_times(tmp_path / "master.mp4") == grid and deliver.video_seconds(tmp_path / "master.mp4") == Fraction(18, FPS)
    assert result["frames"] == 18 and result["technical_pass"], result


def test_concat_durations_round_like_ffmpeg():
    assert deliver._microseconds(Fraction(5, 12)) == "0.416667" and deliver._microseconds(Fraction(1001, 1000)) == "1.001000"
    assert deliver._microseconds(Fraction(1, 2_000_000)) == "0.000001" and deliver._microseconds(Fraction(7, 2)) == "3.500000"
    assert deliver._microseconds(Fraction(3601, 1)) == "3601.000000"


def test_cancel_before_publication_preserves_existing_output_and_cleans_staging(segments, tmp_path):
    out = tmp_path / "master.mp4"
    out.write_bytes(b"previous")
    stages = []

    def progress(message):
        stages.append(message.split()[1])
        if message.startswith("[deliver] 4/4 "):
            raise PipelineError("cancel")

    with pytest.raises(PipelineError, match="cancel"):
        deliver.join([segments], out, force=True, progress=progress)
    assert stages == ["1/4", "2/4", "3/4", "4/4"]
    assert list(tmp_path.iterdir()) == [out] and out.read_bytes() == b"previous"


def test_existing_master_is_kept_without_force(segments, tmp_path):
    out = tmp_path / "master.mp4"
    out.write_bytes(b"older master")
    with pytest.raises(PipelineError, match="--force"):
        deliver.join([segments], out)
    assert out.read_bytes() == b"older master"
    result = deliver.join([segments], out, force=True)
    assert result["state"] == "written" and result["audio"] is None and result["technical_pass"]
    assert probe.inspect(out)["audio"] is None and probe.decode(out, "v")["frames"] == 18


def test_explicit_files_skip_the_range_check_and_keep_the_order(tmp_path):
    first = segment(tmp_path / "b.mp4", 0, 4)
    second = segment(tmp_path / "a.mp4", 4, 3)
    result = deliver.join([first, second], tmp_path / "m.mp4")
    record = read_json(tmp_path / "m.deliver.json")
    assert result["frames"] == 7 and [os.path.basename(s["path"]) for s in record["segments"]] == ["b.mp4", "a.mp4"]
    assert all(s["range"] is None for s in record["segments"])


@pytest.mark.parametrize("names, message", [
    ((("seg_00000_00006.mp4", 0, 6), ("seg_00007_00012.mp4", 7, 5)), "つながっていません"),
    ((("seg_00000_00006.mp4", 0, 5),), "合いません"),
    ((("seg_00006_00006.mp4", 0, 6),), "以下"),
])
def test_bad_segments_stop_with_the_cause(tmp_path, names, message):
    folder = tmp_path / "render"
    folder.mkdir()
    for name, first, count in names:
        segment(folder / name, first, count)
    with pytest.raises(PipelineError, match=message):
        deliver.join([folder], tmp_path / "m.mp4")


def test_segments_must_share_size_and_fps(tmp_path):
    segment(tmp_path / "a.mp4", 0, 4)
    segment(tmp_path / "b.mp4", 4, 4, size=(48, 36))
    with pytest.raises(PipelineError, match="そろっていません"):
        deliver.join([tmp_path / "a.mp4", tmp_path / "b.mp4"], tmp_path / "m.mp4")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(PipelineError, match="seg_"):
        deliver.join([empty], tmp_path / "m.mp4")
    with pytest.raises(PipelineError, match=".mp4"):
        deliver.join([tmp_path / "a.mp4"], tmp_path / "m.mov")


def ntsc_segment(path, count):
    """24000/1001 fps（表示は 23.98 fps）の区間。"""
    subprocess.run([media.ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=24000/1001",
                    "-frames:v", str(count), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_fractional_fps_segments_use_the_exact_duration(tmp_path):
    # 表示の fps（23.98）で割ると 48 コマが 2.0017 秒になり（正しくは 2.002 秒）、音の切り出しと元データの長さが短くなっていた
    folder = tmp_path / "ntsc"
    folder.mkdir()
    for first in (0, 24):
        ntsc_segment(folder / f"seg_{first:05d}_{first + 24:05d}.mp4", 24)
    result = deliver.join([folder], tmp_path / "master.mp4", audio=tone(tmp_path / "song.wav"))
    assert result["duration_s"] == 2.002 and result["frames"] == 48 and result["technical_pass"]
    commands = [" ".join(command) for command in read_json(result["record"])["commands"]]
    assert any("-t 2.002000" in command and "afade=t=out:st=1.752000" in command for command in commands)
    assert deliver.video_seconds(folder / "seg_00000_00024.mp4") == Fraction(1001, 1000)


def test_partly_decodable_video_is_not_a_shorter_delivery(tmp_path):
    # A fast-start MP4 still advertises its streams when a later sample is cut short.
    source = tmp_path / "broken.mp4"
    rand = np.random.default_rng(45)
    frames = (rand.integers(0, 256, (96, 160, 3), dtype="uint8") for _ in range(24))
    encode.write_video(source, frames, (160, 96), 12, 18, 24)
    data = source.read_bytes()
    source.write_bytes(data[:int(len(data) * 0.92)])
    assert not probe.decode(source, "v")["ok"]
    for name, action in [("join", lambda out: deliver.join([source], out)),
                         ("review", lambda out: deliver.review_copy(source, out))]:
        out = tmp_path / f"{name}.mp4"
        with pytest.raises(PipelineError, match="broken.mp4.*復号"):
            action(out)
        assert not out.exists() and not list(tmp_path.glob(f"{name}.*.json"))


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("mode", ["join", "review"])
def test_matching_frame_counts_do_not_hide_decode_failure(tmp_path, monkeypatch, mode, step):
    source = segment(tmp_path / "film.mp4", 0, 6)
    out = tmp_path / "old.mp4"
    record = tmp_path / ("old.deliver.json" if mode == "join" else "old.review.json")
    out.write_bytes(b"keep")
    record.write_bytes(b"metadata")
    decode = probe.decode
    calls = 0

    def failed(path, stream):
        nonlocal calls
        calls += 1
        status = decode(path, stream)
        return {**status, "ok": False, "error": "sample lost"} if calls == step else status

    monkeypatch.setattr(probe, "decode", failed)
    with pytest.raises(PipelineError, match="復号.*sample lost"):
        if mode == "join":
            deliver.join([source], out, force=True)
        else:
            deliver.review_copy(source, out, force=True)
    assert calls == step
    assert out.read_bytes() == b"keep" and record.read_bytes() == b"metadata"
    assert not list(tmp_path.glob(".deliver-*"))


def test_invalid_delivery_settings_fail_before_decoding(tmp_path, monkeypatch):
    source = tmp_path / "segment.mp4"
    source.write_bytes(b"unused")
    out = tmp_path / "out.mp4"
    monkeypatch.setattr(probe, "inspect", lambda _: pytest.fail("unexpected decoder"))
    for option in ("audio_start", "fade_in", "fade_out"):
        with pytest.raises(PipelineError, match="--" + option.replace("_", "-")):
            deliver.join([source], out, **{option: math.inf})
    for option in ("limit", "target", "threads"):
        with pytest.raises(PipelineError, match="--" + option):
            deliver.review_copy(source, out, **{option: math.inf})
    assert not out.exists()


def test_a_video_only_join_does_not_check_the_audio_fades(tmp_path):
    # フェードは音にだけ掛ける。1 コマ（12 fps で 0.083 秒）の区間も、音を付けなければつなげる
    one = segment(tmp_path / "one.mp4", 0, 1)
    result = deliver.join([one], tmp_path / "master.mp4")
    assert result["frames"] == 1 and result["technical_pass"]
    with pytest.raises(PipelineError, match="フェード"):
        deliver.join([one], tmp_path / "with_audio.mp4", audio=tone(tmp_path / "song.wav"))


def test_out_never_replaces_an_input_even_with_force(segments, tmp_path):
    # 区間のフォルダの区間や --audio の名前を --out にすると、置き換えで入力が消える
    first = sorted(segments.glob("seg_*.mp4"))[0]
    before = first.read_bytes()
    with pytest.raises(PipelineError, match="入力"):
        deliver.join([segments], first, force=True)
    assert first.read_bytes() == before
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(before)
    with pytest.raises(PipelineError, match="入力"):
        deliver.join([segments], clip, audio=clip, force=True)
    assert clip.read_bytes() == before and not list(tmp_path.glob(".deliver-*")) and not list(segments.glob(".deliver-*"))


def test_cli_joins_and_prints_a_summary(segments, tmp_path):
    wav = tone(tmp_path / "song.wav")
    code, result, err = run_cli("deliver", "join", segments, "--out", tmp_path / "cli.mp4", "--audio", wav, "--fade-out", "0.3")
    assert code == 0, err
    assert result["frames"] == 18 and result["technical_pass"] and result["record"].endswith("cli.deliver.json")
    code, _, err = run_cli("deliver", "join", segments, "--out", tmp_path / "cli.mp4", "--audio", tmp_path / "none.wav")
    assert code == 1 and "音声" in err


# ---- 共通の書き出し（encode.py） ------------------------------------------------------------------------

def test_encode_is_the_fx_writer_and_needs_no_cv2():
    from mv_pipeline.fx import render as fxrender
    assert fxrender.write_video is encode.write_video and fxrender.ffmpeg_command is encode.ffmpeg_command
    assert fxrender.FADE_OUT_S == encode.FADE_OUT_S == 0.25
    code = "import sys, mv_pipeline.encode, mv_pipeline.deliver; print(json.dumps(['cv2' in sys.modules]))"
    out = subprocess.run([sys.executable, "-c", "import json; " + code], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [False]


@pytest.mark.parametrize("fps", [24, 24.0, 23.976, 24000 / 1001, 30000 / 1001, 60000 / 1001])
def test_encoder_keeps_fractional_frame_rates(fps):
    command = encode.ffmpeg_command("o.mp4", (64, 36), fps, 18, 48)
    value = command[command.index("-framerate") + 1]
    assert float(value) == fps
    if fps == 24:
        assert value == "24"


def test_ffmpeg_command_has_no_thread_queue_size():
    """FFmpeg 9.1 では -thread_queue_size が出力専用になり、入力 pipe:0 の前に置くと ffmpeg が引数の読み取りで止まる。"""
    audios = (None, {"path": "song.wav", "start": 1.0, "duration": 2.0}, {"silent": True, "duration": 2.0})
    for audio in audios:
        command = encode.ffmpeg_command("o.mp4", (64, 36), 24, 18, 48, audio)
        assert "-thread_queue_size" not in command
        assert command[command.index("-i") - 2:command.index("-i") + 2] == ["-framerate", "24", "-i", "pipe:0"]


@pytest.mark.parametrize("platform", ["win32", "darwin", "linux"])
@pytest.mark.parametrize("audio", [None, {"path": "song.wav", "start": 0, "duration": 1},
                                   {"silent": True, "duration": 1}])
def test_reproducible_windows_x264_is_an_output_option(monkeypatch, platform, audio):
    monkeypatch.setattr(encode.media, "ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(encode.sys, "platform", platform)
    command = encode.ffmpeg_command("video.mp4", (288, 162), 12, 18, 12, audio)
    if platform == "win32":
        assert command.count("-x264-params") == 1
        index = command.index("-x264-params")
        assert command[index + 1] == "cpu-independent=1"
        assert max(i for i, arg in enumerate(command) if arg == "-i") < command.index("libx264") < index
        assert command[command.index("-crf") + 1] == "18"
    else:
        assert "-x264-params" not in command


def test_fx_fingerprint_covers_the_shared_writer(monkeypatch, tmp_path):
    from mv_pipeline import fx
    before = fx.fingerprint()
    original = fx.Path.read_bytes

    def changed(self):
        data = original(self)
        return data + b"#" if self.name == "encode.py" else data
    monkeypatch.setattr(fx.Path, "read_bytes", changed)
    assert fx.fingerprint() != before


# ---- 確認用の小さい版（review-copy） -------------------------------------------------------------------

def ref_two_pass(master, out, vb, work, threads=None):
    """実制作の仕上げの 2 パス（引数をそのまま写したもの。threads を渡すと -c:v libx264 の後に -threads を足す）。"""
    def run(args):
        subprocess.run([media.ffmpeg(), '-y', '-hide_banner', '-loglevel', 'error'] + args, check=True)
    plog = str(work / '2pass_ref')
    extra = ['-threads', str(threads)] if threads is not None else []
    run(['-i', str(master), '-c:v', 'libx264', *extra, '-preset', 'slow', '-b:v', str(vb), '-maxrate', '11M', '-bufsize', '22M',
         '-pix_fmt', 'yuv420p', '-pass', '1', '-passlogfile', plog, '-an', '-f', 'null', os.devnull])
    run(['-i', str(master), '-c:v', 'libx264', *extra, '-preset', 'slow', '-b:v', str(vb), '-maxrate', '11M', '-bufsize', '22M',
         '-pix_fmt', 'yuv420p', '-pass', '2', '-passlogfile', plog, '-c:a', 'copy', '-movflags', '+faststart', str(out)])
    return out


@pytest.fixture(scope="module")
def master(segments, tmp_path_factory):
    folder = tmp_path_factory.mktemp("deliver_master")
    out = folder / "master.mp4"
    deliver.join([segments], out, tone(folder / "song.wav"))
    return out


@pytest.mark.parametrize("route", ["join", "review"])
@pytest.mark.parametrize("failure", ["check_video", "_ffmpeg_info", "atomic_json", "invalid"])
def test_failed_finish_keeps_previous_movie_and_record(segments, master, tmp_path, monkeypatch, route, failure):
    movie = tmp_path / "movie.mp4"
    record = movie.with_suffix(".deliver.json" if route == "join" else ".review.json")
    movie.write_bytes(b"previous")
    record.write_bytes(b"old record")

    def fail(*args, **kwargs):
        raise OSError("interrupted")

    if failure == "invalid":
        monkeypatch.setattr(probe, "check_video", lambda *a, **kw: {"pass": False, "failures": ["invalid"]})
    else:
        monkeypatch.setattr(probe if failure == "check_video" else deliver, failure, fail)
    with pytest.raises((OSError, PipelineError), match="interrupted|invalid"):
        if route == "join":
            deliver.join([segments], movie, force=True)
        else:
            deliver.review_copy(master, movie, force=True)
    assert movie.read_bytes() == b"previous" and record.read_bytes() == b"old record"
    assert set(tmp_path.iterdir()) == {movie, record}


@pytest.mark.parametrize("had_record", [True, False])
def test_locked_movie_restores_the_record_and_allows_retry(tmp_path, monkeypatch, had_record):
    out = tmp_path / "out.mp4"
    record = out.with_suffix(".deliver.json")
    out.write_bytes(b"previous")
    if had_record:
        record.write_bytes(b"old record")
    folder = tmp_path / "staging"
    folder.mkdir()
    source = folder / "source.mp4"
    source.write_bytes(b"new")
    info = {"technical_pass": True, "master": {"sha256": sha256(source)}}
    replace = os.replace

    def locked(src, dst):
        if dst == out:
            assert read_json(record)["master"]["sha256"] == sha256(source)
            raise PermissionError("in use")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", locked)
        with pytest.raises(PermissionError, match="in use"):
            deliver._publish(source, out, True, record, info, "master")
    assert out.read_bytes() == b"previous" and source.is_file()
    assert record.exists() == had_record
    if had_record:
        assert record.read_bytes() == b"old record"
    assert not deliver._publishing_dir(out).exists()
    assert deliver._publish(source, out, True, record, info, "master") == "written"
    assert read_json(record)["master"]["sha256"] == sha256(out)
    assert not deliver._publishing_dir(out).exists()


def test_concurrent_or_interrupted_save_keeps_the_recovery_directory(tmp_path):
    out = tmp_path / "out.mp4"
    record = out.with_suffix(".deliver.json")
    out.write_bytes(b"previous")
    pending = deliver._publishing_dir(out)
    pending.mkdir()
    saved = pending / "previous.json"
    saved.write_bytes(b"recover")
    with pytest.raises(PipelineError, match="保存中"):
        deliver._publish(tmp_path / "new.mp4", out, True, record, {"master": {}}, "master")
    assert saved.read_bytes() == b"recover" and out.read_bytes() == b"previous" and not record.exists()


KILLED_SAVE = """
import json, os, sys
from pathlib import Path
from mv_pipeline import deliver
root, stop = Path(sys.argv[1]), int(sys.argv[2])
replace, count = os.replace, 0
def killed(src, dst):
    global count
    if Path(dst).name in ("previous.json", "out.deliver.json", "out.mp4"):
        if count == stop:
            os._exit(9)
        count += 1
    replace(src, dst)
os.replace = killed
info = {"technical_pass": True, "master": {"sha256": deliver.sha256(root / "new.mp4")}}
deliver._publish(root / "new.mp4", root / "out.mp4", True, root / "out.deliver.json", info, "master")
"""


@pytest.mark.parametrize("stop", [0, 1, 2, 3])
def test_a_killed_save_is_finished_or_undone_by_the_next_one(tmp_path, capsys, stop):
    out, record, new = tmp_path / "out.mp4", tmp_path / "out.deliver.json", tmp_path / "new.mp4"
    out.write_bytes(b"previous")
    record.write_text(json.dumps({"master": {"sha256": sha256(out)}}), encoding="utf-8")
    old = record.read_bytes()
    new.write_bytes(b"new")
    if stop == 3:         # 動画の置き換えまで済み、前の記録を消す前に止まった
        script = KILLED_SAVE.replace("os.replace = killed", "Path.unlink = lambda *a, **k: os._exit(9)")
    else:
        script = KILLED_SAVE
    assert subprocess.run([sys.executable, "-c", script, str(tmp_path), str(stop)]).returncode == 9
    pending = deliver._publishing_dir(out)
    assert pending.is_dir()
    with locks.session(wait=10), locks.output_lock(out):
        assert deliver._recover(pending, out, record, "master")
    assert not pending.exists() and "片付けて" in capsys.readouterr().err
    assert out.read_bytes() == (b"new" if stop == 3 else b"previous")
    assert read_json(record)["master"]["sha256"] == sha256(out)
    assert stop == 3 or record.read_bytes() == old
    if stop != 3:
        info = {"technical_pass": True, "master": {"sha256": sha256(new)}}
        assert deliver._publish(new, out, True, record, info, "master") == "written"
        assert not pending.exists() and read_json(record)["master"]["sha256"] == sha256(out)


def test_a_save_left_by_another_computer_is_not_touched(tmp_path):
    out, record = tmp_path / "out.mp4", tmp_path / "out.deliver.json"
    pending = deliver._publishing_dir(out)
    pending.mkdir()
    atomic_json(pending / "owner.json", {**locks.output_domain(), "host": "elsewhere"})
    with pytest.raises(PipelineError, match="保存中"):
        deliver._publish(tmp_path / "new.mp4", out, True, record, {"master": {}}, "master")
    assert (pending / "owner.json").is_file()


def test_two_saves_of_one_file_do_not_mix(tmp_path):
    out = tmp_path / "out.mp4"
    errors = []

    def other():
        try:
            deliver._publish(tmp_path / "new.mp4", out, True, tmp_path / "out.deliver.json", {"master": {}}, "master")
        except PipelineError as error:
            errors.append(str(error))

    with locks.output_lock(out):
        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
    assert len(errors) == 1 and "保存中" in errors[0] and not list(tmp_path.iterdir())


def test_recovery_record_survives_a_second_filesystem_error(tmp_path, monkeypatch):
    out = tmp_path / "out.mp4"
    record = out.with_suffix(".deliver.json")
    out.write_bytes(b"previous")
    record.write_bytes(b"old record")
    source = tmp_path / "source.mp4"
    source.write_bytes(b"new")
    pending = deliver._publishing_dir(out)
    info = {"technical_pass": True, "master": {"sha256": sha256(source)}}
    replace = os.replace

    def locked(src, dst):
        if dst == out or src == pending / "previous.json":
            raise PermissionError("in use")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PipelineError, match="記録を戻せません"):
        deliver._publish(source, out, True, record, info, "master")
    assert out.read_bytes() == b"previous"
    assert (pending / "previous.json").read_bytes() == b"old record"


def test_review_copy_under_the_limit_is_the_master_itself(master, tmp_path):
    result = deliver.review_copy(master, tmp_path / "review.mp4")
    assert (tmp_path / "review.mp4").read_bytes() == master.read_bytes()
    assert "そのまま" in result["method"] and result["ssim_vs_master"] == 1.0 and result["repeatable"] and result["technical_pass"]
    record = read_json(tmp_path / "review.review.json")
    assert record["schema_version"] == "deliver-review/0.1" and record["commands"] == [] and record["settings"]["video_bitrate"] is None


def test_two_pass_follows_the_private_commands_and_one_thread_repeats(master, tmp_path):
    first = deliver.review_copy(master, tmp_path / "a.mp4", limit=1, target=60_000)
    again = deliver.review_copy(master, tmp_path / "b.mp4", limit=1, target=60_000)
    assert first["sha256"] == again["sha256"] and first["repeatable"]                    # 1 スレッドは毎回同じバイト列
    vb = int((60_000 * 8 / (18 / FPS) - 192e3) * 0.985)
    assert first["method"] == f"2 パス {vb / 1e6:.2f} Mbps（maxrate 11M）" and 0.5 < first["ssim_vs_master"] <= 1.0
    work = tmp_path / "ref"
    work.mkdir()
    ref = ref_two_pass(master, work / "ref.mp4", vb, work, threads=1)
    assert sha256(ref) == first["sha256"]
    record = read_json(tmp_path / "a.review.json")
    assert record["settings"]["video_bitrate"] == vb and record["commands"][0][-3:] == ["-f", "null", os.devnull]
    assert probe.decode(tmp_path / "a.mp4", "v")["frames"] == 18 and probe.inspect(tmp_path / "a.mp4")["audio"] is not None
    auto = deliver.review_copy(master, tmp_path / "c.mp4", limit=1, target=60_000, threads=0)
    assert not auto["repeatable"] and "-threads" not in read_json(tmp_path / "c.review.json")["commands"][0]


@pytest.mark.parametrize("kwargs, message", [
    ({"out": "x.mov"}, ".mp4"),
    ({"threads": -1}, "--threads"),
    ({"target": 0}, "0 より大きく"),
    ({"limit": 1, "target": 1000}, "ビットレート"),
])
def test_review_copy_stops_with_the_cause(master, tmp_path, kwargs, message):
    out = tmp_path / kwargs.pop("out", "r.mp4")
    with pytest.raises(PipelineError, match=message):
        deliver.review_copy(master, out, **kwargs)
    with pytest.raises(PipelineError, match="同じファイル"):
        deliver.review_copy(master, master)


# ---- 受け渡しの片（split） --------------------------------------------------------------------------

REF_BAT = '''@echo off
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


def ref_split(master, odir, name, title, part):
    """実制作の受け渡しの道具の片・bat・SHA256SUMS（書き方をそのまま写したもの。bat の実行は除く）。"""
    os.makedirs(odir, exist_ok=True)
    parts = []
    with open(master, 'rb') as f:
        for i, b in enumerate(iter(lambda: f.read(part), b'')):
            pn = f'{name}.part{i:02d}'
            Path(odir, pn).write_bytes(b)
            parts.append(pn)
    nbytes, msha = os.path.getsize(master), sha256(master)
    with open(os.path.join(odir, 'join_master.bat'), 'w', encoding='cp932', newline='\r\n') as f:
        f.write(REF_BAT.format(title=title, nbytes=nbytes, parts=' '.join(parts), plus=' + '.join(parts), name=name, sha=msha))
    sums_p = os.path.join(odir, name.rsplit('_master', 1)[0] + '_parts_SHA256SUMS.txt')
    psha = {p: sha256(os.path.join(odir, p)) for p in parts}
    Path(sums_p).write_text(''.join(f'{h}  {p}\n' for p, h in psha.items()) + f'{msha}  {name}\n',
                             encoding='utf-8', newline='\n')
    return parts


def test_split_writes_the_same_parts_bat_and_sums_as_the_private_tool(master, tmp_path):
    result = deliver.split(master, tmp_path / "parts", 9000, "SONG_r1_master.mp4", "テスト Shorts r1")
    ref = ref_split(master, tmp_path / "ref", "SONG_r1_master.mp4", "テスト Shorts r1", 9000)
    assert [os.path.basename(p) for p in result["parts"]] == ref and len(ref) >= 2
    for name in ref + ["join_master.bat", "SONG_r1_parts_SHA256SUMS.txt"]:
        assert (tmp_path / "parts" / name).read_bytes() == (tmp_path / "ref" / name).read_bytes(), name
    assert b"".join((tmp_path / "parts" / p).read_bytes() for p in ref) == master.read_bytes() and result["join_check"]
    bat = (tmp_path / "parts" / "join_master.bat").read_bytes()
    assert b"\r\n" in bat and b"\n" not in bat.replace(b"\r\n", b"") and "テスト Shorts r1".encode("cp932") in bat
    record = read_json(tmp_path / "parts.split.json")
    assert record["schema_version"] == "deliver-split/0.1" and record["master"]["top_boxes"][:2] == ["ftyp", "moov"]
    with pytest.raises(PipelineError, match="--force"):
        deliver.split(master, tmp_path / "parts", 9000, "SONG_r1_master.mp4")
    assert deliver.split(master, tmp_path / "parts", 9000, "SONG_r1_master.mp4", force=True)["join_check"]
    assert deliver.split(master, tmp_path / "plain")["sums"].endswith("master_parts_SHA256SUMS.txt")     # _master の無い名前


@pytest.mark.parametrize("kwargs, message", [
    ({"name": "a%b.mp4"}, "使えない字"),
    ({"name": "it's.mp4"}, "使えない字"),
    ({"name": " 曲.mp4"}, "前後の空白"),
    ({"title": "A & B"}, "使えない字"),
    ({"part_bytes": 0}, "1 以上"),
])
def test_split_refuses_names_that_break_the_bat(master, tmp_path, kwargs, message):
    with pytest.raises(PipelineError, match=message):
        deliver.split(master, tmp_path / "parts", **kwargs)


def test_split_into_dot_keeps_the_record_beside_the_parts_folder(master, tmp_path, monkeypatch):
    # "." の名前は空で、隣も "." なので、記録が名前の無い ".split.json" として片のフォルダの中にできていた
    # （記録には元データのパスが入るので、片と一緒に渡ってしまう）
    parts = tmp_path / "song_parts"
    parts.mkdir()
    monkeypatch.chdir(parts)
    result = deliver.split(master, ".", 9000, "SONG_r1_master.mp4")
    assert result["record"] == str(tmp_path / "song_parts.split.json") and (tmp_path / "song_parts.split.json").is_file()
    assert not any(p.suffix == ".json" for p in parts.iterdir())


def test_split_never_writes_over_the_master_even_with_force(segments, tmp_path):
    # 元データの名前が片の名前と同じだと、片を書く置き換えで元データが消える
    folder = tmp_path / "upload"
    folder.mkdir()
    deliver.join([segments], tmp_path / "song.mp4", tone(tmp_path / "song.wav"))
    before = (tmp_path / "song.mp4").read_bytes()
    (folder / "SONG.part00").write_bytes(before)
    with pytest.raises(PipelineError, match="元データ SONG.part00 と同じ"):
        deliver.split(folder / "SONG.part00", folder, 9000, "SONG", force=True)
    assert (folder / "SONG.part00").read_bytes() == before


def test_split_writes_through_new_temporary_files(master, tmp_path):
    # 片は決まった名前 <名前>.partNN.tmp に書いてから置き換えていたので、同じ名前の既にあるファイルを --force なしで書き換えて消していた
    parts = tmp_path / "parts"
    parts.mkdir()
    keep = parts / "SONG_r1_master.mp4.part00.tmp"
    keep.write_bytes(b"someone else's file")
    result = deliver.split(master, parts, 9000, "SONG_r1_master.mp4")
    assert keep.read_bytes() == b"someone else's file" and result["join_check"]
    assert [p.name for p in parts.iterdir() if p.name.endswith(".tmp")] == [keep.name]       # 自分の一時ファイルは残さない


def test_split_does_not_write_through_a_link_at_a_temporary_name(master, tmp_path):
    # その一時ファイルの名前が元データへのリンクだと、リンクの先の元データを書き換えていた
    parts = tmp_path / "parts"
    parts.mkdir()
    before = master.read_bytes()
    try:
        os.symlink(master, parts / "SONG_r1_master.mp4.part00.tmp")
    except (OSError, NotImplementedError):
        pytest.skip("この環境ではファイルのシンボリックリンクを作れない")
    assert deliver.split(master, parts, 9000, "SONG_r1_master.mp4")["join_check"]
    assert master.read_bytes() == before


def test_records_never_replace_an_input(segments, master, tmp_path):
    # 記録（<名前>.deliver.json・<名前>.review.json・<フォルダの名前>.split.json）が入力と同じファイルだと、入力が JSON で置き換わっていた
    one = sorted(segments.glob("seg_*.mp4"))[0]
    clip = tmp_path / "m.deliver.json"
    clip.write_bytes(one.read_bytes())
    with pytest.raises(PipelineError, match="記録 m.deliver.json"):
        deliver.join([clip], tmp_path / "m.mp4")
    assert clip.read_bytes() == one.read_bytes() and not (tmp_path / "m.mp4").exists()
    copy = tmp_path / "r.review.json"
    copy.write_bytes(master.read_bytes())
    with pytest.raises(PipelineError, match="記録 r.review.json"):
        deliver.review_copy(copy, tmp_path / "r.mp4")
    assert copy.read_bytes() == master.read_bytes() and not (tmp_path / "r.mp4").exists()
    named_like_record = tmp_path / "parts.split.json"
    named_like_record.write_bytes(master.read_bytes())
    with pytest.raises(PipelineError, match="記録の名前が元データ"):
        deliver.split(named_like_record, tmp_path / "parts", 9000, "SONG_r1_master.mp4")
    assert named_like_record.read_bytes() == master.read_bytes() and not (tmp_path / "parts").exists()


def _run_script(command, folder):
    done = subprocess.run(command, cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


SCRIPT_CASES = [("SONG_r1_master.mp4", 9000, 0), ("SONG_r1_master.mp4", None, 0), ("曲 ☀・表 (仮)_master.mp4", 9000, 0),
                ("曲名_master.mp4", None, 4096), ("SONG_r1_master.mp4", 9000, 4096)]


@pytest.mark.parametrize("name, part, text_head", SCRIPT_CASES)
def test_split_scripts_put_the_master_back(master, tmp_path, name, part, text_head):
    """bat は Windows で、sh はある所で、実際に動かす。part が None なら約 400 本（1 行に並べると cmd の上限を超える）。"""
    parts = tmp_path / "parts"
    result = deliver.split(master, parts, part or master.stat().st_size // 400 + 1, name, None if name.isascii() else "表題 ☀", sh=True,
                           text_head=text_head)
    assert len(result["parts"]) > (350 if part is None else 1)
    record = read_json(tmp_path / "parts.split.json")
    encoding = record["bat"]["encoding"]
    assert encoding == ("cp932" if part and name.isascii() else "utf-8")
    bat = (parts / "join_master.bat").read_bytes().decode(encoding)
    assert max(len(line) for line in bat.split("\r\n")) <= deliver.CMD_LINE_LIMIT
    sh = (parts / "join_master.sh").read_bytes()
    assert not re.search(rb"\$\w+[\x80-\xff]", sh)                   # macOS の sh は、続く全角の字まで変数の名前と読む
    assert b"\r" not in sh and record["sh"]["sha256"] == hashlib.sha256(sh).hexdigest()
    before = {p.name for p in parts.iterdir()}
    commands = []
    if os.name == "nt":
        commands.append(["cmd", "/c", ".\\join_master.bat"])
    shell = _posix_shell()
    if shell:
        commands.append([shell, "join_master.sh"])
    for command in commands:
        code, output = _run_script(command, parts)
        assert code == 0, output.decode("utf-8", "replace")          # 落ちた理由は、スクリプトの出力にしか出ない
        assert (parts / name).read_bytes() == master.read_bytes()
        (parts / name).unlink()
        assert {p.name for p in parts.iterdir()} == before          # 途中のファイルを残さない
    # 欠けた片と、書き換わった片
    last = parts / result["parts"][-1]
    data = last.read_bytes()
    last.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    if shell:
        assert _run_script(commands[-1], parts)[0] == 1 and not (parts / name).exists()
    last.unlink()
    for command in commands:
        assert _run_script(command, parts)[0] == 1 and not (parts / name).exists()


def _posix_shell():
    """sh のある所。Windows では Git の sh（System32 の bash は WSL の入口なので使わない）。"""
    if os.name != "nt":
        return shutil.which("sh")
    git = shutil.which("git")
    return next((str(p) for p in (Path(git).resolve().parents[1] / "bin/sh.exe", Path(git).resolve().parents[2] / "bin/sh.exe")
                 if p.is_file()), None) if git else None


def test_the_join_script_is_not_fooled_by_our_own_mv(master, tmp_path):
    """Orpheus を入れた仮想環境を有効にした Linux・macOS では、PATH の先頭の mv がこのパイプラインの命令になる。"""
    shell = _posix_shell()
    if not shell:
        pytest.skip("sh が無い")
    parts, fake = tmp_path / "parts", tmp_path / "bin"
    deliver.split(master, parts, 9000, "SONG_r1_master.mp4", None, sh=True)
    fake.mkdir()
    (fake / "mv").write_text("#!/bin/sh\necho our own mv >&2\nexit 2\n", encoding="utf-8", newline="\n")
    (fake / "mv").chmod(0o755)
    line = f'PATH="{fake.as_posix()}:$PATH"; export PATH; mv 2>/dev/null; [ $? = 2 ] || exit 9; exec sh join_master.sh'
    if os.name == "nt":                                              # Git の sh の PATH は /c/… の形
        line = line.replace(fake.as_posix(), f"/{fake.drive[0].lower()}{fake.as_posix()[2:]}")
    code, output = _run_script([shell, "-c", line], parts)
    assert code == 0, output.decode("utf-8", "replace")
    assert (parts / "SONG_r1_master.mp4").read_bytes() == master.read_bytes()


def test_split_needs_a_faststart_master(master, tmp_path):
    slow = tmp_path / "slow.mp4"
    subprocess.run([media.ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(master), "-c", "copy", str(slow)], check=True)
    assert deliver.top_boxes(slow).index("mdat") < deliver.top_boxes(slow).index("moov")
    with pytest.raises(PipelineError, match="faststart"):
        deliver.split(slow, tmp_path / "parts")


# ---- 先頭の片をテキストにする（--text-head） -------------------------------------------------------------

def ref_text_head_pieces(master, head, part):
    """実制作の受け渡しの道具（先頭 head バイトを certutil の形の base64 に、残りを part バイトごとに）の片の中身を順に返す。
    書き方をそのまま写したもの（名前は道具の .001.b64・.002 … で、ここでは中身だけを比べる）。"""
    import base64
    data = master.read_bytes()
    b = base64.b64encode(data[:head]).decode('ascii')
    txt = ('-----BEGIN CERTIFICATE-----\r\n' + '\r\n'.join(b[i:i + 64] for i in range(0, len(b), 64)) + '\r\n-----END CERTIFICATE-----\r\n').encode('ascii')
    return [txt] + [data[i:i + part] for i in range(head, len(data), part)]


def rewrite_mp4_heads(folder):
    """MP4 の頭（ftyp の箱）で始まるファイルにだけ、ftyp の直後へ uuid の箱を足す（受け渡しの経路が C2PA の箱を足すのと同じ形の書き換え）。
    書き換えたファイルの名前を返す。"""
    changed = []
    for path in sorted(folder.iterdir()):
        data = path.read_bytes()
        if len(data) >= 8 and data[4:8] == b"ftyp":
            end = struct.unpack(">I", data[:4])[0]
            box = struct.pack(">I", 8 + 16 + 8) + b"uuid" + bytes(range(16)) + b"c2pa-box"
            path.write_bytes(data[:end] + box + data[end:])
            changed.append(path.name)
    return changed


def join_like_bat(folder, record):
    """bat と同じ手順（テキストの片を戻してから、名前の順につなぐ）でつないだバイト列。"""
    out = b""
    for part in record["parts"]:
        piece = (folder / part["name"]).read_bytes()
        out += deliver.certutil_bytes(piece) if part.get("kind") == "base64" else piece
    return out


def test_split_text_head_writes_the_same_pieces_as_the_private_tool(master, tmp_path):
    result = deliver.split(master, tmp_path / "parts", 9000, "SONG_r1_master.mp4", "テスト Shorts r1", text_head=4096)
    names = result["parts"]
    assert names[0] == "SONG_r1_master.mp4.part00.b64" and names[1] == "SONG_r1_master.mp4.part01" and result["text_head"] == 4096
    pieces = [(tmp_path / "parts" / n).read_bytes() for n in names]
    assert pieces == ref_text_head_pieces(master, 4096, 9000)              # 制作の道具と、片の中身がバイト単位で同じ
    text = pieces[0]
    assert text.startswith(b"-----BEGIN CERTIFICATE-----\r\n") and text.endswith(b"-----END CERTIFICATE-----\r\n")
    assert b"\n" not in text.replace(b"\r\n", b"") and max(len(line) for line in text.split(b"\r\n")) == 64
    assert deliver.certutil_bytes(text) == master.read_bytes()[:4096]
    assert all(p[4:8] != b"ftyp" for p in pieces)                          # MP4 の頭で始まる片が無い
    record = read_json(tmp_path / "parts.split.json")
    assert join_like_bat(tmp_path / "parts", record) == master.read_bytes() and result["join_check"]
    assert record["text_head"]["bytes"] == 4096 and record["text_head"]["decoded_name"] == "SONG_r1_master.mp4.part00"
    assert record["parts"][0]["decoded_sha256"] == sha256_bytes(master.read_bytes()[:4096])
    sums = (tmp_path / "parts" / "SONG_r1_parts_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert [line.split("  ")[1] for line in sums] == names + ["SONG_r1_master.mp4"]      # 戻した頭の片は渡さないので載せない
    bat = (tmp_path / "parts" / "join_master.bat").read_bytes()
    assert b"\r\n" in bat and b"\n" not in bat.replace(b"\r\n", b"")
    lines = bat.decode("cp932").split("\r\n")
    assert "certutil -f -decode SONG_r1_master.mp4.part00.b64 SONG_r1_master.mp4.part00 >nul" in lines
    assert any(line.startswith("copy /y /b SONG_r1_master.mp4.part00 + SONG_r1_master.mp4.part01 + ") for line in lines)
    assert "del SONG_r1_master.mp4.part00" in lines and "テスト Shorts r1" in lines[1]
    assert lines.index("del SONG_r1_master.mp4.part00") > next(i for i, line in enumerate(lines) if line.startswith("copy /y /b"))
    loop = next(line for line in lines if line.startswith("for %%F in ("))
    assert "SONG_r1_master.mp4.part00.b64" in loop and "SONG_r1_master.mp4.part00 " not in loop       # 確かめるのは渡した片


def sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def test_split_text_head_survives_a_transfer_that_rewrites_mp4_heads(master, tmp_path):
    # 受け渡しの経路が MP4 の頭に箱を足すと、先頭の片（MP4 の頭）が書き換わり、バイトでつないだ元データが合わなくなっていた
    plain = deliver.split(master, tmp_path / "plain", 9000, "SONG_r1_master.mp4")
    assert rewrite_mp4_heads(tmp_path / "plain") == ["SONG_r1_master.mp4.part00"]
    joined = b"".join((tmp_path / "plain" / n).read_bytes() for n in plain["parts"])
    assert sha256_bytes(joined) != plain["master_sha256"]
    text = deliver.split(master, tmp_path / "text", 9000, "SONG_r1_master.mp4", text_head=4096)
    assert rewrite_mp4_heads(tmp_path / "text") == []                     # テキストの片もバイトの片も、MP4 の頭で始まらない
    assert sha256_bytes(join_like_bat(tmp_path / "text", read_json(tmp_path / "text.split.json"))) == text["master_sha256"]


def test_split_text_head_bounds(master, tmp_path):
    whole = deliver.split(master, tmp_path / "whole", 9000, "SONG_r1_master.mp4", text_head=10 ** 9)    # 元データより大きい: 片はテキストの 1 本
    assert whole["parts"] == ["SONG_r1_master.mp4.part00.b64"] and whole["text_head"] == master.stat().st_size and whole["join_check"]
    lines = (tmp_path / "whole" / "join_master.bat").read_bytes().decode("cp932").split("\r\n")
    assert "copy /y /b SONG_r1_master.mp4.part00 SONG_r1_master.mp4 >nul" in lines
    with pytest.raises(PipelineError, match="0 以上"):
        deliver.split(master, tmp_path / "neg", 9000, "SONG_r1_master.mp4", text_head=-1)
    off = deliver.split(master, tmp_path / "off", 9000, "SONG_r1_master.mp4", text_head=0)           # 0 は前と同じ（バイトの片だけ）
    assert off["text_head"] == 0 and off["parts"][0] == "SONG_r1_master.mp4.part00"
    assert "text_head" not in read_json(tmp_path / "off.split.json")


def test_cli_review_copy_and_split(master, tmp_path):
    code, result, err = run_cli("deliver", "review-copy", master, "--out", tmp_path / "r.mp4")
    assert code == 0 and result["technical_pass"], err
    code, result, err = run_cli("deliver", "split", master, "--out", tmp_path / "parts", "--part-bytes", "8000", "--title", "試し")
    assert code == 0 and result["join_check"] and len(result["parts"]) >= 2, err
    code, result, err = run_cli("deliver", "split", master, "--out", tmp_path / "text", "--part-bytes", "8000", "--text-head", "2048")
    assert code == 0 and result["join_check"] and result["parts"][0].endswith(".part00.b64") and result["text_head"] == 2048, err
