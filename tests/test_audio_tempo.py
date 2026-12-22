"""変わるテンポ・拍子の追跡（`mv audio beats`）と、その記録を使う側。音は合成で、拍と小節の頭の時刻が分かっている。"""
import json
import wave

import numpy as np
import pytest
from fx_synth import run_cli

from mv_pipeline.audio import clock, compare, features, lows, tempo
from mv_pipeline.dance.beats import load_grid
from mv_pipeline.io import PipelineError

RATE = 22050


def write(path, y):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def layout(count, sizes):
    """拍の数と小節の拍数の並び → 小節の頭の拍の番号（最後の拍数は繰り返す）。"""
    heads, k = [], 0
    while k < count:
        heads.append(k)
        k += sizes[min(len(heads) - 1, len(sizes) - 1)]
    return heads


def song(path, periods, sizes, accent=True, chords=False):
    """(音源, 拍の時刻, 小節の頭の時刻)。拍に低い打音、拍の間に弱い雑音。accent は小節の頭を強く、chords は小節ごとに和音を変える。"""
    times = np.concatenate([[0.5], 0.5 + np.cumsum(periods)])
    heads = layout(len(times), sizes)
    rng = np.random.default_rng(4)
    seconds = times[-1] + 0.6
    y = 0.002 * rng.standard_normal(int(seconds * RATE))
    n = int(0.1 * RATE)
    env = np.exp(-np.arange(n) / (0.02 * RATE))

    def add(t, sound):
        i = int(round(t * RATE))
        y[i:i + n] += sound[:len(y) - i]

    for k, t in enumerate(times):
        low = 0.8 if accent and k in heads else 0.3
        add(t, low * env * np.sin(2 * np.pi * 60 * np.arange(n) / RATE) + 0.15 * env * rng.standard_normal(n))
        if k + 1 < len(times):
            add((t + times[k + 1]) / 2, 0.08 * env * rng.standard_normal(n))
    if chords:
        at = np.arange(len(y)) / RATE
        shapes = [(261.6, 329.6, 392.0), (349.2, 440.0, 523.3), (392.0, 493.9, 587.3), (220.0, 261.6, 329.6)]
        for i, head in enumerate(heads):
            end = times[heads[i + 1]] if i + 1 < len(heads) else seconds
            inside = (at >= times[head]) & (at < end)
            for f in shapes[i % 4]:
                y[inside] += 0.06 * np.sin(2 * np.pi * f * at[inside])
    return write(path, y), times, times[heads]


def human(count):
    return 0.5 + np.random.default_rng(2).normal(0, 0.008, count)


@pytest.mark.parametrize(("periods", "sizes", "meters", "options"), [
    (60 / np.linspace(90, 130, 100), [4], [4], {}),                                  # だんだん速くなる
    (human(90), [4], [4], {}),                                                       # 演奏の揺れ
    ([0.5] * 98, [4] * 8 + [3] * 8 + [4], [3, 4], {}),                               # 途中だけ 3 拍子
    (60 / np.linspace(100, 140, 100), [3], [3, 4], {"accent": False, "chords": True}),   # 強さは同じで和音だけが変わる 3 拍子
])
def test_beats_and_bar_starts_follow_the_known_performance(tmp_path, periods, sizes, meters, options):
    audio, times, heads = song(tmp_path / "a.wav", periods, sizes, **options)
    record = tempo.estimate(audio, 80, 150, meters)
    beats = compare.compare(record["beats_s"], list(times), 15)
    assert beats["recall"] == 1 and beats["precision"] == 1 and beats["offset_ms"]["max_abs"] < 5
    bars = compare.compare(record["downbeats"], list(heads), 15)
    assert bars["recall"] >= 0.9 and bars["precision"] >= 0.9


def test_a_sudden_tempo_change_is_followed_within_a_beat(tmp_path):
    audio, times, _ = song(tmp_path / "a.wav", [0.6] * 40 + [0.45] * 50, [4])
    record = tempo.estimate(audio, 80, 150)
    result = compare.compare(record["beats_s"], list(times), 15)
    assert len(record["beats_s"]) == len(times) and result["matched"] >= len(times) - 1
    assert record["tempo"][20]["bpm"] == pytest.approx(100, abs=1) and record["tempo"][70]["bpm"] == pytest.approx(133.3, abs=1)


def test_one_marked_bar_start_moves_the_bars(tmp_path):
    audio, times, _ = song(tmp_path / "a.wav", [0.5] * 60, [4])
    record = tempo.estimate(audio, 90, 150, downbeat_at=times[10] + 0.05)
    assert any(abs(t - times[10]) < 0.01 for t in record["downbeats"]) and record["downbeat"]["method"] == "marked"


def test_the_record_drives_the_tools_that_read_a_grid(tmp_path):
    audio, times, heads = song(tmp_path / "a.wav", 60 / np.linspace(90, 130, 60), [4])
    code, out, _ = run_cli("audio", "beats", audio, "--bpm-min", "80", "--bpm-max", "150")
    path = tmp_path / "a.beats.json"
    assert code == 0 and out["variable"] is True and out["bar_sizes"] == [4] and out["weak_beats"] == 0
    record = json.loads(path.read_text(encoding="utf-8"))
    read = load_grid({"path": "a.beats.json"}, lambda p: tmp_path / p)
    assert read.at_beat(10) == record["beats_s"][10]
    data = features.record(audio, 30, path)
    at = [data["features"]["beat_num"][int(round(t * 30))] for t in times[::7]]
    assert max(abs(a - k) for a, k in zip(at, range(0, len(times), 7))) < 0.08 and data["grid"]["variable"] is True
    rows = lows.record(audio, path)["measure"]["rows"]
    assert [row["beat"] for row in rows] == list(range(len(rows))) and rows[-1]["start_s"] == pytest.approx(times[-2], abs=0.01)


def test_hits_get_their_place_from_uneven_beats(tmp_path):
    pytest.importorskip("librosa")
    from mv_pipeline.audio import hits
    audio, times, heads = song(tmp_path / "a.wav", 60 / np.linspace(90, 130, 60), [4])
    tempo.run(audio, 80, 150)
    record = hits.estimate(audio, tmp_path / "a.beats.json")
    assert record["grid"]["variable"] is True and "beats_s" not in record["grid"]
    near = [hit for hit in record["onsets"] if np.abs(heads - hit["t"]).min() < 0.02]
    assert len(near) >= len(heads) - 1
    for hit in near:
        assert hit["bar"] + (hit["beat"] - 1) / 4 == pytest.approx(int(np.argmin(np.abs(heads - hit["t"]))) + 1, abs=0.02)


def test_positions_between_and_outside_uneven_beats():
    beats, heads = [1.0, 2.0, 2.5, 3.0, 4.0], [2.0, 4.0]
    assert clock.position(beats, 1.5) == 0.5 and clock.position(beats, 2.25) == 1.5
    assert clock.position(beats, 0.0) == -1.0 and clock.position(beats, 5.0) == 5.0
    assert clock.bar_beat(beats, heads, 3, 2.5) == (1, 2.0) and clock.bar_beat(beats, heads, 3, 1.0) == (0, 3.0)
    assert clock.bar_beat(beats, heads, 3, 4.0) == (2, 1.0) and clock.bar_beat(beats, heads, 3, 7.5) == (3, 1.5)
    even = {"beats_s": [0.5, 1.0, 1.5, 2.0, 2.5], "period_s": 0.5, "beats_per_bar": 2, "downbeats": [0.5, 1.5, 2.5]}
    assert not clock.varies(even) and clock.varies({**even, "downbeats": [0.5, 2.0, 2.5]}) and clock.varies({**even, "period_s": 0.49})


def test_silence_and_bad_settings_stop(tmp_path):
    quiet = write(tmp_path / "q.wav", np.zeros(RATE * 10))
    with pytest.raises(PipelineError, match="立ち上がり"):
        tempo.estimate(quiet)
    for options in ({"bpm_min": 150, "bpm_max": 100}, {"meters": [1]}, {"meters": []}, {"stiffness": 0}, {"downbeat_at": 99}):
        with pytest.raises(PipelineError):
            tempo.estimate(quiet, **options)
