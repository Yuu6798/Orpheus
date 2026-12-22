"""音のミックス（fx/mixdown.py）。合成の音だけ。"""
import json
import os

import numpy as np
import pytest

from mv_pipeline.fx import mixdown
from mv_pipeline.io import PipelineError

RATE = mixdown.RATE


def tone(path, hz=440.0, seconds=2.0, level=0.25, stereo=False):
    t = np.arange(int(seconds * RATE)) / RATE
    wave = level * np.sin(2 * np.pi * hz * t)
    mixdown._write_wav(path, [np.stack([wave, wave], 1)], len(t))
    if not stereo:
        mono = path.with_suffix(".m.wav")
        mixdown._ffmpeg(["-i", str(path), "-af", "pan=mono|c0=c0", "-c:a", "pcm_f32le", str(mono)], "test")
        mono.replace(path)


def mix(tmp_path, tracks, master=None, duration=None, name="out.wav"):
    report = mixdown.render(mixdown.normalize({"tracks": tracks, "master": master or {}}), lambda rel: tmp_path / rel, tmp_path / name, duration)
    back = tmp_path / f"{name}.back.wav"
    mixdown._ffmpeg(["-i", report["path"], "-c:a", "pcm_f32le", str(back)], "test")
    return report, np.array(mixdown.read_wav(back))


def rms(samples, a, b):
    return np.sqrt((samples[int(a * RATE):int(b * RATE)] ** 2).mean(0))


def test_sum_start_pan_and_gain(tmp_path):
    tone(tmp_path / "a.wav")
    tone(tmp_path / "b.wav", 1000, 1.0, 0.1, stereo=True)
    tracks = [{"id": "a", "path": "a.wav"}, {"id": "b", "path": "b.wav", "start_s": 0.5, "pan": 1, "gain_db": -6.0206}]
    report, out = mix(tmp_path, tracks)
    t = np.arange(2 * RATE) / RATE
    want = np.stack([0.25 * np.sin(2 * np.pi * 440 * t)] * 2, 1)
    want[RATE // 2:RATE * 3 // 2, 1] += 0.05 * np.sin(2 * np.pi * 1000 * np.arange(RATE) / RATE)
    assert report["duration_s"] == 2 and np.abs(out - want).max() < 2e-6           # モノラルは左右へ同じ大きさ
    assert report["tracks"][1] | {"sha256": ""} == {"id": "b", "path": "b.wav", "sha256": "", "start_s": 0.5, "end_s": 1.5}
    assert mix(tmp_path, tracks, name="two.wav")[0]["sha256"] == report["sha256"]
    assert not list(tmp_path.glob("mix_*"))                                        # 途中のファイルを残さない


def test_volume_keys_fades_loop_and_trim(tmp_path):
    tone(tmp_path / "a.wav", seconds=1.0)
    track = {"id": "a", "path": "a.wav", "loop": True, "keys": [{"t": 1, "db": 0}, {"t": 2, "db": -20}, {"t": 3, "db": -120}]}
    _, out = mix(tmp_path, [track], duration=4.0)
    full = 0.25 / np.sqrt(2)
    assert len(out) == 4 * RATE
    assert rms(out, 0, 1)[0] == pytest.approx(full, rel=1e-3) and rms(out, 1.49, 1.51)[0] == pytest.approx(full * 10 ** -0.5, rel=0.02)
    assert rms(out, 3.02, 4)[0] == 0
    _, faded = mix(tmp_path, [{"id": "a", "path": "a.wav", "offset_s": 0.5, "fade_in_s": 0.1, "fade_out_s": 0.1}])
    assert len(faded) == RATE // 2 and rms(faded, 0, 0.01)[0] < 0.15 * full and rms(faded, 0.49, 0.5)[0] < 0.15 * full
    with pytest.raises(PipelineError, match="duration_s"):
        mix(tmp_path, [{"id": "a", "path": "a.wav", "loop": True}])


def test_a_fade_out_ends_with_the_mix_even_when_the_reverb_rings_on(tmp_path):
    tone(tmp_path / "a.wav", seconds=4.0)
    track = {"id": "a", "path": "a.wav", "fade_out_s": 1.0}
    for reverb in ({}, {"reverb": {"wet": 0.2}}):
        report, out = mix(tmp_path, [{**track, **reverb}], duration=3.0)
        assert len(out) == 3 * RATE and report["tracks"][0]["end_s"] == 3
        assert rms(out, 2.95, 3)[0] < 0.05 * rms(out, 1.5, 1.6)[0]
    _, longer = mix(tmp_path, [{**track, "reverb": {"wet": 0.2}}])                                # 長さを決めなければ、響きの終わりまで
    assert len(longer) > 4 * RATE and rms(longer, 3.9, 4)[0] > 0.5 * rms(longer, 1.5, 1.6)[0]


def test_ducking_lowers_only_while_the_voice_sounds(tmp_path):
    tone(tmp_path / "bed.wav", 200, 6.0, 0.2)
    tone(tmp_path / "voice.wav", 3000, 1.0, 0.2)
    tracks = [{"id": "bed", "path": "bed.wav", "duck": {"by": ["voice"], "db": -12, "attack_s": 0.1, "hold_s": 0.2, "release_s": 0.5}},
              {"id": "voice", "path": "voice.wav", "start_s": 2}]
    report, out = mix(tmp_path, tracks)
    t = np.arange(len(out)) / RATE

    def level(a, b):
        part = slice(int(a * RATE), int(b * RATE))
        return 2 * abs(np.mean(out[part, 0] * np.exp(-2j * np.pi * 200 * t[part])))
    assert level(0.5, 1.5) == pytest.approx(0.2, rel=1e-3) and level(2.3, 2.9) == pytest.approx(0.2 * 10 ** -0.6, rel=0.01)
    assert level(4.5, 5.5) == pytest.approx(0.2, rel=1e-3)
    assert report["tracks"][0]["ducked_s"] == pytest.approx(1.7, abs=0.05)
    with pytest.raises(PipelineError, match="duck"):
        mix(tmp_path, [{"id": "a", "path": "bed.wav", "duck": {"by": ["nobody"]}}])


def test_eq_compressor_and_reverb_change_what_they_should(tmp_path):
    tone(tmp_path / "low.wav", 60, 2.0, 0.2)
    tone(tmp_path / "high.wav", 4000, 2.0, 0.2)
    eq = [{"type": "highpass", "hz": 400}]
    _, low = mix(tmp_path, [{"id": "a", "path": "low.wav", "eq": eq}])
    _, high = mix(tmp_path, [{"id": "a", "path": "high.wav", "eq": eq}])
    assert rms(low, 0.5, 1.5)[0] < 0.05 * 0.2 and rms(high, 0.5, 1.5)[0] == pytest.approx(0.2 / np.sqrt(2), rel=0.02)
    _, squeezed = mix(tmp_path, [{"id": "a", "path": "high.wav", "compressor": {"threshold_db": -30, "ratio": 10}}])
    assert rms(squeezed, 1, 1.8)[0] < 0.5 * 0.2 / np.sqrt(2)
    _, hall = mix(tmp_path, [{"id": "a", "path": "high.wav", "reverb": {"wet": 0.5, "decay_s": 1.0}}])
    assert len(hall) > len(high) and rms(hall, 2.02, 2.2)[0] > 10 * max(rms(hall, 2.8, 2.95)[0], 1e-9)
    np.testing.assert_allclose((mixdown.impulse({**mixdown.REVERB}) ** 2).sum(0), 1, rtol=1e-3)


def test_convolution_in_blocks_equals_the_whole(tmp_path):
    signal = np.random.default_rng(0).standard_normal((70000, 1)).astype(np.float32)
    response = np.random.default_rng(1).standard_normal((500, 2)).astype(np.float32)
    whole = np.stack([np.convolve(signal[:, 0], response[:, c]) for c in range(2)], 1)
    np.testing.assert_allclose(mixdown.convolve(signal, response, tmp_path / "w.npy"), whole, atol=2e-3)


def test_loudness_target_with_and_without_the_limiter(tmp_path):
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((6 * RATE, 1)) * 0.02
    noise[::RATE // 2] = 0.9                                       # 時々、鋭い山
    mixdown._write_wav(tmp_path / "n.wav", [np.repeat(noise, 2, 1)], len(noise))
    quiet, _ = mix(tmp_path, [{"id": "a", "path": "n.wav"}], {"lufs": -40})
    assert quiet["measured"]["lufs"] == pytest.approx(-40, abs=0.1) and not quiet["limited"]
    loud, out = mix(tmp_path, [{"id": "a", "path": "n.wav"}], {"lufs": -20, "true_peak_db": -2}, name="loud.flac")
    assert loud["limited"] and loud["measured"]["lufs"] == pytest.approx(-20, abs=0.5) and loud["measured"]["true_peak_db"] <= -1.95
    assert np.abs(out).max() <= 10 ** (-2 / 20)
    mixdown._write_wav(tmp_path / "z.wav", [np.zeros((RATE, 2))], RATE)
    with pytest.raises(PipelineError, match="無音"):
        mix(tmp_path, [{"id": "a", "path": "z.wav"}], {"lufs": -14})


def test_command_writes_the_mix_and_its_record(tmp_path):
    from mv_pipeline.cli import main
    tone(tmp_path / "a.wav")
    spec = {"schema_version": "fx-mix/0.1", "tracks": [{"id": "a", "path": "a.wav"}], "master": {"lufs": -20}}
    (tmp_path / "mix.json").write_text(json.dumps(spec), encoding="utf-8")
    assert main(["fx", "mix", str(tmp_path / "mix.json"), str(tmp_path / "song.wav")]) in (0, None)
    record = json.loads((tmp_path / "song.json").read_text(encoding="utf-8"))
    assert record["measured"]["lufs"] == pytest.approx(-20, abs=0.1) and record["file"] == "song.wav"
    with pytest.raises(PipelineError, match="同じ"):
        mixdown.run(tmp_path / "mix.json", tmp_path / "a.wav", tmp_path / "r.json")
    before = {p: p.read_bytes() for p in (tmp_path / "a.wav", tmp_path / "mix.json")}
    spellings = [tmp_path / "a.wav", tmp_path / "sub" / ".." / "a.wav", *([tmp_path / "A.WAV", tmp_path / "MIX.JSON"] if os.name == "nt" else [])]
    link = tmp_path / "linked.wav"
    os.link(tmp_path / "a.wav", link)
    for report in (*spellings, link, tmp_path / "mix.json", tmp_path / "new.wav"):          # 記録も、素材・設定・出力と重なれば、描く前に止める
        with pytest.raises(PipelineError, match="同じ"):
            mixdown.run(tmp_path / "mix.json", tmp_path / "new.wav", report)
        assert not (tmp_path / "new.wav").exists() and {p: p.read_bytes() for p in before} == before, report
    for out in (*spellings[:3], link):
        with pytest.raises(PipelineError, match="同じ"):
            mixdown.run(tmp_path / "mix.json", out)
    spec["tracks"][0]["volume"] = 3
    (tmp_path / "mix.json").write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(PipelineError, match="volume"):
        mixdown.run(tmp_path / "mix.json", tmp_path / "x.wav")
