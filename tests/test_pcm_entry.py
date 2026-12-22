"""圧縮した音源を、PCM の WAV だけを読む道具へ渡す共通の入口。"""
import wave

import numpy as np
import pytest

from mv_pipeline import cue_movie, media
from mv_pipeline.cli_commands import cue_editor, mora_draft
from mv_pipeline.io import PipelineError, sha256

RATE = 16000


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "song.wav"
    samples = (np.sin(np.arange(RATE * 3) * .1) * 12000).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes(samples.tobytes())
    return path


def encoded(wav, suffix, *options):
    path = wav.with_suffix(suffix)
    media.run([media.ffmpeg(), "-v", "error", "-y", "-i", wav, *options, path])
    return path


def test_wav_is_passed_through_and_lossless_audio_keeps_every_sample(wav):
    with media.pcm_wav(wav) as same:
        assert same == wav
    with media.pcm_wav(encoded(wav, ".flac")) as decoded, wave.open(str(decoded)) as got, wave.open(str(wav)) as want:
        assert (got.getframerate(), got.getnchannels(), got.getnframes()) == (RATE, 1, want.getnframes())
        raw = np.frombuffer(got.readframes(got.getnframes()), np.uint8).reshape(-1, 3)
        assert not raw[:, 0].any() and raw[:, 1:].tobytes() == want.readframes(want.getnframes())
        kept = decoded
    assert not kept.exists()


def test_float_wav_and_mp3_reach_the_wave_only_tools(wav, tmp_path):
    for path in (encoded(wav, ".mp3"), encoded(wav, ".float.wav", "-c:a", "pcm_f32le")):
        before = sha256(path)
        assert cue_movie._seconds(path) == pytest.approx(3, abs=.1)
        out = tmp_path / f"copy-{path.suffix[1:]}.wav"
        with media.pcm_wav(path) as pcm:
            assert cue_editor._copy_audio(pcm, out, None)["duration"] == pytest.approx(3, abs=.1)
            clips = mora_draft._excerpts(pcm, {"lines": [], "issues": []}, tmp_path)
        assert clips == [] and sha256(path) == before


def test_decoded_audio_opens_with_the_wave_module_of_python_311(wav, tmp_path, monkeypatch):
    """3.11 の wave は拡張形式の見出しを読めない。FFmpeg は 24 bit をその形で書く。"""
    paths = [encoded(wav, ".mp3"), encoded(wav, ".flac"), encoded(wav, ".24.wav", "-c:a", "pcm_s24le")]
    before = [sha256(path) for path in paths]
    monkeypatch.setattr(wave, "WAVE_FORMAT_EXTENSIBLE", -1, raising=False)
    for path in paths:
        with media.pcm_wav(path) as pcm:
            assert pcm.read_bytes()[20:22] == b"\x01\x00"
            assert cue_editor._copy_audio(pcm, tmp_path / "copy.wav", None)["duration"] == pytest.approx(3, abs=.1)
            assert mora_draft._excerpts(pcm, {"lines": [], "issues": []}, tmp_path) == []
        assert cue_movie._seconds(path) == pytest.approx(3, abs=.1)
    assert [sha256(path) for path in paths] == before


def test_not_audio_is_still_refused(tmp_path):
    (tmp_path / "text.mp3").write_text("not audio", encoding="utf-8")
    with pytest.raises(PipelineError, match="音源を読み取れません"):
        cue_movie._seconds(tmp_path / "text.mp3")
