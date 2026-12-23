"""圧縮した音源の読み込み（`mv audio wav` と、grid・hits の読み込み）。音は合成。"""
import wave

import numpy as np
import pytest
from fx_synth import run_cli

from mv_pipeline import media
from mv_pipeline.audio import pcm
from mv_pipeline.gate import lines
from mv_pipeline.io import PipelineError, run_captured, sha256

RATE = 48000


def source_wav(path, seconds=8.0, channels=2):
    """0.5 秒おきのクリックと弱い雑音。"""
    rng = np.random.default_rng(1)
    y = 0.001 * rng.standard_normal(int(seconds * RATE))
    n = int(0.05 * RATE)
    for t in np.arange(0.25, seconds - 0.1, 0.5):
        i = int(t * RATE)
        y[i:i + n] += 0.6 * np.exp(-np.arange(n) / (0.01 * RATE)) * rng.standard_normal(n).clip(-1, 1)
    data = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((channels, 2, RATE, 0, "NONE", ""))
        out.writeframes(np.repeat(data[:, None], channels, axis=1).tobytes())
    return path


def encode(wav, target, codec):
    done = run_captured([media.ffmpeg(), "-v", "error", "-y", "-i", str(wav), "-c:a", *codec, str(target)])
    if done.returncode:
        pytest.skip(f"この FFmpeg には {codec[0]} が無い")
    return target


def samples(path):
    with wave.open(str(path), "rb") as stream:
        assert stream.getsampwidth() == 2 and stream.getframerate() == RATE
        return np.frombuffer(stream.readframes(stream.getnframes()), "<i2").reshape(-1, stream.getnchannels()) / 32768


def test_a_lossless_source_comes_back_sample_for_sample(tmp_path):
    wav = source_wav(tmp_path / "a.wav")
    flac = encode(wav, tmp_path / "a.flac", ["flac"])
    code, out, _ = run_cli("audio", "wav", flac, "--out", tmp_path / "b.wav", "--bits", "16")
    assert code == 0 and out["state"] == "written" and out["sha256"] == sha256(tmp_path / "b.wav") and out["source_sha256"] == sha256(flac)
    assert np.array_equal(samples(tmp_path / "b.wav"), samples(wav)) and out["channels"] == 2
    assert run_cli("audio", "wav", flac, "--out", tmp_path / "b.wav", "--bits", "16")[1]["state"] == "unchanged"
    code, _, error = run_cli("audio", "wav", flac, "--out", tmp_path / "b.wav", "--bits", "24")
    assert code == 1 and "--force" in str(error)


@pytest.mark.parametrize("bits", [16, 24, 32])
def test_the_written_wav_has_the_plain_header_python_311_can_read(tmp_path, bits):
    """FFmpeg は 24・32 bit を拡張形式の見出しで書き、Python 3.11 の wave はそれを読めない。音は変えずに見出しだけ直す。"""
    wav = source_wav(tmp_path / "a.wav")
    pcm.run(encode(wav, tmp_path / "a.flac", ["flac"]), tmp_path / "b.wav", bits=bits)
    assert (tmp_path / "b.wav").read_bytes()[20:22] == b"\x01\x00"
    with wave.open(str(tmp_path / "b.wav"), "rb") as stream:
        raw = np.frombuffer(stream.readframes(stream.getnframes()), np.uint8).reshape(-1, bits // 8)
    assert np.array_equal(raw[:, -2:].copy().view("<i2").reshape(-1, 2) / 32768, samples(wav))
    if (soundfile := pcm._soundfile()) is not None:                    # soundfile でも同じ音として読める
        assert np.array_equal(soundfile.read(tmp_path / "b.wav")[0], samples(wav))


@pytest.mark.parametrize(("suffix", "codec"), [(".mp3", ["libmp3lame", "-b:a", "192k"]), (".m4a", ["aac", "-b:a", "192k"]),
                                              (".opus", ["libopus", "-b:a", "160k"])])
def test_compressed_sources_keep_their_time(tmp_path, suffix, codec):
    wav = source_wav(tmp_path / "a.wav")
    encoded = encode(wav, tmp_path / f"a{suffix}", codec)
    pcm.run(encoded, tmp_path / "b.wav", bits=16)
    a, b = samples(wav)[:, 0], samples(tmp_path / "b.wav")[:, 0]
    n = min(len(a), len(b))
    assert abs(len(a) - len(b)) < 0.06 * RATE
    product = np.fft.irfft(np.fft.rfft(b[:n], 2 * n) * np.conj(np.fft.rfft(a[:n], 2 * n)))
    lag = int(np.argmax(product))
    assert abs(lag if lag < n else lag - 2 * n) <= 2                   # 圧縮で付いた頭の余分は取り除かれている


@pytest.mark.parametrize(("suffix", "codec"), [(".flac", ["flac"]), (".m4a", ["aac", "-b:a", "256k"]), (".opus", ["libopus", "-b:a", "192k"])])
def test_the_grid_and_hits_read_compressed_sources(tmp_path, suffix, codec):
    pytest.importorskip("librosa")
    pytest.importorskip("soundfile")
    from mv_pipeline.audio import grid, hits
    wav = source_wav(tmp_path / "a.wav")
    encoded = encode(wav, tmp_path / f"a{suffix}", codec)
    want, got = (grid.estimate(p, 119, 121) for p in (wav, encoded))
    assert got["audio"]["sha256"] == sha256(encoded)                   # 記録は元のファイルに結び付く
    assert abs(got["bpm"] - want["bpm"]) <= 0.1 and abs(got["phase_s"] - want["phase_s"]) <= 0.02
    # 圧縮は弱い打点を増減させるので、はっきりした打点だけを比べる
    a, b = ([hit["t"] for hit in hits.estimate(p)["onsets"] if hit["strength"] > 0.5] for p in (wav, encoded))
    assert len(a) == len(b) >= 14 and max(abs(x - y) for x, y in zip(a, b)) < 0.006


@pytest.mark.parametrize("bits", [16, 24, 32])
def test_the_written_wav_is_the_same_sound_for_gate_lines_without_soundfile(tmp_path, monkeypatch, bits):
    """`mv audio wav` の既定は 24 bit。soundfile の無い環境でも `mv gate lines --vocals` がそのまま読める。"""
    wav = source_wav(tmp_path / "a.wav")
    pcm.run(wav, tmp_path / "b.wav", bits=bits)
    direct = lines._read_audio(tmp_path / "b.wav") if pcm._soundfile() is not None else None
    monkeypatch.setattr(pcm, "_soundfile", lambda: None)
    samples, rate = lines._read_audio(tmp_path / "b.wav")
    assert samples.dtype == np.float32 and samples.min() < -0.1 and samples.max() > 0.1
    if direct is not None:
        assert rate == direct[1] and np.array_equal(samples, direct[0])


def test_the_standard_reader_path_does_not_need_soundfile(tmp_path, monkeypatch):
    monkeypatch.setattr(pcm, "_soundfile", lambda: None)
    wav = source_wav(tmp_path / "a.wav", 1.0)
    flac = encode(wav, tmp_path / "a.flac", ["flac"])
    with pcm.readable(wav) as path:
        assert path == wav
    with pcm.readable(flac) as path:
        assert path != flac
        with wave.open(str(path), "rb") as stream:
            assert stream.getsampwidth() == 4 and stream.getnframes() == RATE
    assert not path.exists()


def test_what_is_not_sound_and_bad_outputs_stop(tmp_path):
    text = tmp_path / "a.mp3"
    text.write_text("これは音ではない", encoding="utf-8")
    with pytest.raises(PipelineError, match="読めません"):
        pcm.run(text, tmp_path / "b.wav")
    assert not (tmp_path / "b.wav").exists()
    wav = source_wav(tmp_path / "a.wav", 0.5)
    for out, bits in ((tmp_path / "b.mp3", 24), (tmp_path / "b.wav", 8), (wav, 24)):
        with pytest.raises(PipelineError):
            pcm.run(wav, out, bits)
