"""声の検査の選択肢（音量の基準・雑音の底・低い声・早まりの補正・候補・ID）。声はすべて合成で、正解の時刻と高さが分かっている。"""
import csv
import json
import wave

import numpy as np
import pytest
from fx_synth import run_cli
from test_gate import timeline

from mv_pipeline.audio import compare
from mv_pipeline.gate import checks, demo, lines
from mv_pipeline.io import PipelineError

RATE = 48000


def write(path, y, rate=RATE):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def sparse_voice(path, starts, length=0.3, seconds=40.0, noise_db=-50.0):
    """雑音の中に短い声（尺の 5% 未満）。"""
    y = 0.5 * 10 ** (noise_db / 20) * np.random.default_rng(0).standard_normal(int(seconds * RATE))
    t = np.arange(int(length * RATE)) / RATE
    shape = np.minimum(1, np.minimum(t / 0.02, (length - t) / 0.03))
    for start in starts:
        i = int(start * RATE)
        y[i:i + len(t)] += 0.5 * shape * np.sin(2 * np.pi * 220 * t)
    return write(path, y)


def test_a_sparse_voice_needs_the_peak_reference(tmp_path):
    pytest.importorskip("librosa")
    from mv_pipeline.gate import vocals
    starts = [5.0, 15.0, 25.0, 35.0]
    path = sparse_voice(tmp_path / "v.wav", starts)
    usual = vocals.voice(path)                                          # 95 パーセンタイルが雑音の大きさになり、ほぼ全部が「声」
    assert sum(s["length_s"] for s in usual["segments"]) > 30 and "5%" in vocals.summary(usual, None, None)["note"]
    peak = vocals.voice(path, reference="peak")
    assert [s["start"] for s in peak["segments"]] == pytest.approx(starts, abs=0.02) and peak["settings"]["reference"] == "peak"
    above = vocals.voice(path, above_noise_db=20)
    assert [s["start"] for s in above["segments"]] == pytest.approx(starts, abs=0.02)
    assert above["settings"]["used_threshold_db"] == pytest.approx(above["settings"]["noise_db"] + 20)
    code, out, _ = run_cli("gate", "voice", path, "--out", tmp_path / "o.json")
    assert code == 0 and "note" in out and not {"note", "_note"} & set(json.loads((tmp_path / "o.json").read_text(encoding="utf-8")))


def test_a_low_voice_is_found_with_a_lower_pitch_limit(tmp_path):
    pytest.importorskip("librosa")
    from mv_pipeline.gate import vocals
    t = np.arange(int(0.5 * RATE)) / RATE
    notes = [40, 43, 45]                                                # E2 G2 A2（82〜110 Hz）
    parts = [0.4 * np.minimum(1, np.minimum(t / 0.02, (0.5 - t) / 0.03))
             * sum(np.sin(2 * np.pi * k * 440 * 2 ** ((n - 69) / 12) * t) / k for k in range(1, 6)) / 2 for n in notes]
    path = write(tmp_path / "v.wav", np.concatenate(parts))
    assert not {n["midi"] for n in vocals.notes(path, 0, 1.5)["notes"]} & set(notes)
    low = vocals.notes(path, 0, 1.5, fmin=65)
    assert [n["midi"] for n in low["notes"] if n["end"] - n["start"] > 0.2] == notes and low["settings"]["fmin_hz"] == 65
    for bad in ((10, 1000), (300, 200), (65, 9000)):
        with pytest.raises(PipelineError, match="fmin"):
            vocals.notes(path, 0, 1.5, *bad)


def test_the_uncompared_last_alignment_is_reported(tmp_path):
    pytest.importorskip("librosa")
    from mv_pipeline.gate import vocals
    reference = np.repeat([60.0, 64.0, 67.0], 10)
    candidate = np.concatenate([np.full(20, 55.0), reference])
    found = vocals.match(reference, candidate, 1.0, 5.0)
    assert "--include-end" in vocals._end_note(reference, candidate, 1.0, 5.0, found) and "4.2 秒" in vocals._end_note(reference, candidate, 1.0, 5.0, found)
    inside = np.concatenate([np.full(20, 55.0), reference, np.full(20, 55.0)])
    assert vocals._end_note(reference, inside, 1.0, 5.0, vocals.match(reference, inside, 1.0, 5.0)) is None


def test_the_early_reading_is_cancelled_by_the_measured_shift(tmp_path):
    onsets = [0.9, 3.0, 5.2, 7.7, 10.1]
    demo.vocals(tmp_path / "v.wav", onsets, 12.0, attack_ms=25.0, seed=3)
    (tmp_path / "l.json").write_text(json.dumps([{"id": f"L{k}", "text": f"行{k}", "start": t - 0.1} for k, t in enumerate(onsets)]), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps(onsets), encoding="utf-8")

    def offset(folder, *options):
        code, out, _ = run_cli("gate", "lines", tmp_path / "l.json", tmp_path / folder, "--vocals", tmp_path / "v.wav", *options)
        assert code == 0
        measured = json.loads((tmp_path / folder / "lines_measured.json").read_text(encoding="utf-8"))
        assert [row["id"] for row in measured] == ["L0", "L1", "L2", "L3", "L4"]
        return out, compare.compare([row["start"] for row in measured], onsets, 70)["offset_ms"]["median"]

    plain, before = offset("a")
    auto, after = offset("b", "--onset-shift-ms", "auto")
    assert "onset_shift_ms" not in plain and before == pytest.approx(-20, abs=10.01)
    assert auto["onset_shift_ms"] == pytest.approx(20, abs=5) and abs(after) < 10.01 and abs(after) < abs(before)
    assert offset("c", "--onset-shift-ms", "50")[1] == pytest.approx(before + 50, abs=0.1)
    assert run_cli("gate", "lines", tmp_path / "l.json", tmp_path / "d", "--onset-shift-ms", "10")[0] == 1       # 声が無い


def test_lines_that_are_not_found_get_candidates(tmp_path):
    demo.vocals(tmp_path / "v.wav", [1.0, 4.0], 7.0, attack_ms=20.0)
    # 4.0 秒の歌い出しは 2 行目の窓（2.6 ± 1.5 秒）の中だが、3 行目との中点（3.8 秒）より後なので 2 行目は見つからない
    rows = [{"text": "a", "start": 0.9}, {"text": "b", "start": 2.6}, {"text": "c", "start": 5.0}]
    (tmp_path / "l.json").write_text(json.dumps(rows), encoding="utf-8")
    lines.make_table(tmp_path / "l.json", tmp_path / "o", tmp_path / "v.wav", window=1.5, candidates=3)
    measured = json.loads((tmp_path / "o" / "lines_measured.json").read_text(encoding="utf-8"))
    missed = [row for row in measured if row["method"] == "not_found"]
    assert missed and any(abs(c["start"] - 4.0) < 0.05 for row in missed for c in row["candidates"]) and "candidates" not in measured[0]
    with (tmp_path / "o" / "lines_table.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.reader(stream))
    assert table[0][-1] == "候補" and table[1][-1] == "" and any("3.9" in row[-1] or "4.0" in row[-1] for row in table[2:])
    lines.make_table(tmp_path / "l.json", tmp_path / "p", tmp_path / "v.wav", window=1.5)
    assert "candidates" not in (tmp_path / "p" / "lines_measured.json").read_text(encoding="utf-8")


def test_lines_of_a_sparse_voice(tmp_path):
    starts = [5.0, 15.0, 25.0]
    path = sparse_voice(tmp_path / "v.wav", starts, noise_db=-30.0)
    (tmp_path / "l.json").write_text(json.dumps([{"text": str(t), "start": t - 0.2} for t in starts]), encoding="utf-8")
    assert "note" in lines.make_table(tmp_path / "l.json", tmp_path / "a", path)
    result = lines.make_table(tmp_path / "l.json", tmp_path / "b", path, reference="peak")
    assert result["vocals_onset"] == 3 and "note" not in result


def test_compressed_vocals_are_read(tmp_path):
    from mv_pipeline import media
    from mv_pipeline.io import run_captured
    onsets = [1.0, 3.0, 5.0]
    demo.vocals(tmp_path / "v.wav", onsets, 7.0)
    assert run_captured([media.ffmpeg(), "-v", "error", "-i", str(tmp_path / "v.wav"), "-c:a", "aac", "-b:a", "192k", str(tmp_path / "v.m4a")]).returncode == 0
    (tmp_path / "l.json").write_text(json.dumps([{"text": "x", "start": t} for t in onsets]), encoding="utf-8")
    result = lines.make_table(tmp_path / "l.json", tmp_path / "o", tmp_path / "v.m4a")
    measured = json.loads((tmp_path / "o" / "lines_measured.json").read_text(encoding="utf-8"))
    assert result["vocals_onset"] == 3 and [row["start"] for row in measured] == pytest.approx(onsets, abs=0.04)


def test_different_id_systems_fall_back_to_the_order(tmp_path):
    rows = [{"layer": "band", "text": t, "start": s, "end": s + 0.5, "box": None, "lyric_id": key} for t, s, key in (("あ", 1.0, "cue-1"), ("い", 2.0, "cue-2"))]
    measured = [{"text": t, "start": s, "method": "vocals_onset", "id": key} for t, s, key in (("あ", 1.1, "L1"), ("い", 2.1, "L2"))]
    data = timeline(duration_s=3.0, lyrics=rows, seams=[], flashes=[])
    row = checks.check_lyric_time(data, measured, "band", dict(checks.THRESHOLDS))
    assert row["status"] == "pass" and "ID で" not in row["summary"]
