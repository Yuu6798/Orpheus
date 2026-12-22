"""features の追加の値・調と区間・駆動の曲線・正解との比較・打点の補正。音はすべて合成で、正解が分かっている。"""
import json
import wave

import numpy as np
import pytest
from fx_synth import run_cli

from mv_pipeline.audio import compare, descriptors, drive, features, structure
from mv_pipeline.io import PipelineError

RATE = 22050


def write(path, y):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def tone(hz, seconds, harmonics=(1.0, 0.5, 0.25)):
    t = np.arange(int(seconds * RATE)) / RATE
    return sum(a * np.sin(2 * np.pi * hz * (k + 1) * t) for k, a in enumerate(harmonics)) * 0.3


# ---- features --extra


def test_pitch_is_found_across_the_voice_range():
    for hz in (82.4, 110.0, 220.0, 440.0, 880.0):
        found = descriptors.f0(tone(hz, 1.0), RATE, 30, 30, (65, 1000))[3:-3]
        assert all(v is not None for v in found) and max(abs(1200 * np.log2(v / hz)) for v in found) < 10        # 10 セント以内
    rng = np.random.default_rng(0)
    noise = descriptors.f0(0.2 * rng.standard_normal(RATE), RATE, 30, 30, (65, 1000))
    assert sum(v is not None for v in noise) <= 1 and descriptors.f0(np.zeros(RATE), RATE, 30, 30, (65, 1000)) == [None] * 30


def test_activity_marks_the_sung_part_over_a_noise_floor():
    rng = np.random.default_rng(1)
    y = 0.003 * rng.standard_normal(4 * RATE)
    y[RATE:2 * RATE] += tone(220, 1.0)
    y[int(3.0 * RATE):int(3.5 * RATE)] += 0.1 * tone(330, 0.5)[:int(0.5 * RATE)]
    active, floor = descriptors.vad(y, RATE, 50, 200)
    truth = [1 if 1 <= (i + 0.5) / 50 < 2 or 3 <= (i + 0.5) / 50 < 3.5 else 0 for i in range(200)]
    assert floor < -30 and sum(a != b for a, b in zip(active, truth)) <= 14           # 終わりに 0.1 秒までの余りが付く
    assert descriptors.vad(np.zeros(RATE), RATE, 50, 50) == ([0] * 50, None)
    assert descriptors.vad(tone(220, 1.0), RATE, 50, 50)[0][5:45] == [1] * 40


def test_chroma_and_flux_follow_the_notes():
    y = np.concatenate([tone(261.63, 1.0, (1.0,)), tone(440.0, 1.0, (1.0,))])
    rows = descriptors.chroma(y, RATE, 20, 40)
    assert all(int(np.argmax(row)) == 0 for row in rows[2:15]) and all(int(np.argmax(row)) == 9 for row in rows[25:38])
    flux = descriptors.flux(y, RATE, 20, 40)
    assert int(np.argmax(flux[5:35])) + 5 in (19, 20, 21)


def test_extra_values_are_added_only_on_request(tmp_path):
    audio = write(tmp_path / "a.wav", tone(220, 2.0))
    plain = features.record(audio, 30)
    assert "extra" not in plain["method"] and not set(descriptors.NAMES) & set(plain["features"])
    code, out, _ = run_cli("audio", "features", audio, "--extra", "f0,vad,flux,chroma", "--f0-hz", "100", "500")
    record = json.loads((tmp_path / "a.features.json").read_text(encoding="utf-8"))
    assert code == 0 and out["extra"] == ["chroma", "f0", "flux", "vad"]
    assert {len(record["features"][name]) for name in descriptors.NAMES} == {record["features"]["frames"]}
    assert record["method"]["extra"]["f0"] == {"estimated": True, "method": "yin", "limit": 0.15, "band_hz": [100.0, 500.0]}
    assert {k: record["features"][k] for k in plain["features"]} == plain["features"]
    for bad in ("f0,pitch", ","):
        with pytest.raises(PipelineError):
            features.record(audio, 30, extra=bad)


# ---- structure


def chord(notes, seconds):
    return sum(tone(440 * 2 ** ((n - 69) / 12), seconds, (1.0, 0.3)) for n in notes) / 2


C, F, G, AM = (48, 60, 64, 67), (53, 60, 65, 69), (43, 59, 62, 67), (45, 60, 64, 69)


@pytest.mark.parametrize(("shift", "name"), [(0, "C"), (2, "D"), (7, "G"), (10, "A#")])
def test_the_key_of_a_major_cadence(shift, name):
    y = np.concatenate([chord([n + shift for n in notes], 1.0) for notes in (C, F, G, C) * 3])
    found = structure.measure(y)
    assert (found["key"]["key"], found["key"]["mode"]) == (name, "major")
    roots = [row["chord"] for row in found["chords"] if row["end_s"] - row["start_s"] > 0.5]
    assert roots[:3] == [structure.NOTES[(k + shift) % 12] for k in (0, 5, 7)]


def test_a_minor_key_and_noise():
    a_minor = [(45, 57, 60, 64), (50, 57, 62, 65), (40, 56, 59, 64), (45, 57, 60, 64)]          # Am Dm E Am
    found = structure.measure(np.concatenate([chord(notes, 1.0) for notes in a_minor * 3]))
    assert (found["key"]["key"], found["key"]["mode"]) == ("A", "minor")
    noise = structure.measure(0.2 * np.random.default_rng(0).standard_normal(8 * RATE))
    assert noise["key"] is None and {row["chord"] for row in noise["chords"]} == {"N"}


def test_a_section_change_is_found_and_moved_to_the_bar(tmp_path):
    quiet = np.concatenate([0.15 * chord(notes, 2.0) for notes in (AM, F) * 3])
    loud = np.concatenate([chord([n + 12 for n in notes], 2.0) for notes in (C, G) * 3])
    loud += 0.12 * np.random.default_rng(0).standard_normal(len(loud))
    audio = write(tmp_path / "a.wav", np.concatenate([quiet, loud]))
    from mv_pipeline.io import sha256
    beats = [0.05 + 0.5 * k for k in range(47)]
    grid = {"schema_version": "audio-grid/0.1", "audio": {"sha256": sha256(audio)}, "beats_s": beats, "downbeats": beats[::4]}
    (tmp_path / "g.json").write_text(json.dumps(grid), encoding="utf-8")
    code, _, _ = run_cli("audio", "structure", audio, "--grid", tmp_path / "g.json")
    record = json.loads((tmp_path / "a.structure.json").read_text(encoding="utf-8"))
    near = [s for s in record["sections"] if abs(s["start_s"] - 12.0) < 0.6]
    assert code == 0 and record["estimated"] is True and len(near) == 1 and near[0]["bar_start_s"] == pytest.approx(12.05)
    assert record["sections"][0]["start_s"] == 0 and record["sections"][-1]["end_s"] == pytest.approx(record["seconds"])


# ---- drive


RECORD = {"schema_version": "audio-hits/0.1", "audio": {"sha256": "0" * 64},
          "strong": [{"t": 1.0, "strength": 0.5}, {"t": 1.2, "strength": 1.0}, {"t": 3.0, "strength": 0.1}]}


def value(keys, t):
    return float(np.interp(t, [k["t"] for k in keys], [k["v"] for k in keys]))


def test_pulses_rise_fall_and_take_the_larger_where_they_overlap():
    keys = drive.curve(RECORD, "strong", base=1, gain=2, attack=0.1, decay=0.4, by_strength=True, tolerance=0)
    for t in np.linspace(0.8, 3.4, 400):
        want = max(max(0.0, h["strength"] * min((t - h["t"] + 0.1) / 0.1, 1 - (t - h["t"]) / 0.4)) for h in RECORD["strong"])
        assert value(keys, t) == pytest.approx(1 + 2 * want, abs=2e-3)
    assert value(drive.curve(RECORD, "strong", threshold=0.3), 3.0) == 0            # しきい値以下の打点は使わない
    shifted = drive.curve(RECORD, "strong", start=1.0, end=1.5)
    assert shifted[0] == {"t": 0.0, "v": 1.0} and shifted[-1]["t"] == 0.5


def test_a_limited_pulse_keeps_its_slope_up_to_the_limit():
    one = {**RECORD, "strong": [{"t": 1.0, "strength": 1.0}]}
    keys = drive.curve(one, "strong", attack=1.0, decay=1.0, limit=(0, 0.5), tolerance=0)
    assert keys == [{"t": 0.0, "v": 0.0}, {"t": 0.5, "v": 0.5}, {"t": 1.0, "v": 0.5}, {"t": 1.5, "v": 0.5}, {"t": 2.0, "v": 0.0}]
    both = drive.curve(one, "strong", attack=1.0, decay=1.0, limit=(0.2, 0.6), tolerance=0.001)      # 1 つの坂が上下の両方をまたぐ
    record = {"features": {"fps": 10, "bass": [0, 1, 0, 1, 0]}}
    frames = drive.curve(record, "bass", limit=(0.25, 0.75), tolerance=0)
    whole = drive.curve(record, "bass", tolerance=0)
    for t in np.linspace(0, 2, 401):
        assert value(both, t) == pytest.approx(np.clip(1 - abs(t - 1), 0.2, 0.6), abs=2e-3)
        assert value(frames, t / 5) == pytest.approx(np.clip(value(whole, t / 5), 0.25, 0.75), abs=2e-3)


def test_the_power_bends_the_slopes_of_a_pulse():
    one = {**RECORD, "strong": [{"t": 1.0, "strength": 1.0}]}
    for power in (0.5, 2.0, 8.0):
        keys = drive.curve(one, "strong", attack=1.0, decay=1.0, power=power, limit=(0, 0.7), tolerance=0)
        for t in np.linspace(0, 2, 401):
            assert value(keys, t) == pytest.approx(min(0.7, (1 - abs(t - 1)) ** power), abs=0.01)


def test_pulses_of_any_strength_follow_the_largest():
    rng = np.random.default_rng(5)
    for _ in range(20):
        at = np.cumsum(rng.uniform(0.05, 0.4, 8)).round(4).tolist()
        hits = [{"t": t, "strength": s} for t, s in zip(at, rng.uniform(0.05, 1, 8).round(3).tolist(), strict=True)]
        keys = drive.curve({"strong": hits}, "strong", attack=0.3, decay=0.8, by_strength=True, tolerance=0)
        for t in np.linspace(0.0, keys[-1]["t"], 500):
            want = max(max(0.0, h["strength"] * min((t - h["t"] + 0.3) / 0.3, 1 - (t - h["t"]) / 0.8)) for h in hits)
            assert value(keys, t) == pytest.approx(want, abs=2e-3)


def test_thinning_stays_within_the_tolerance():
    rng = np.random.default_rng(3)
    values = np.clip(np.cumsum(rng.normal(0, 0.05, 300)) + 0.5, 0, 1).round(4).tolist()
    record = {"features": {"fps": 30, "bass": values}}
    full, thin = (drive.curve(record, "bass", tolerance=t) for t in (0, 0.05))
    assert len(full) == 301 and len(thin) < 200
    assert max(abs(value(thin, k["t"]) - k["v"]) for k in full) <= 0.0501
    limited = drive.curve(record, "bass", gain=3, limit=(0.2, 1.1), tolerance=0)
    assert min(k["v"] for k in limited) >= 0.2 and max(k["v"] for k in limited) <= 1.1


def test_a_curve_goes_into_one_field_of_a_copy(tmp_path):
    (tmp_path / "h.json").write_text(json.dumps(RECORD), encoding="utf-8")
    spec = {"lights": [{"id": "key", "intensity": 1.0}, {"id": "rim", "intensity": 0.5}], "note": "x"}
    (tmp_path / "s.json").write_text(json.dumps(spec), encoding="utf-8")
    code, out, _ = run_cli("audio", "drive", tmp_path / "h.json", "--track", "strong", "--into", tmp_path / "s.json", "--at", "lights.1.intensity")
    made = json.loads((tmp_path / "s_drive.json").read_text(encoding="utf-8"))
    assert code == 0 and out["at"] == "lights.1.intensity" and max(k["v"] for k in made["lights"][1]["intensity"]) == 1.0
    assert made["lights"][0] == spec["lights"][0] and json.loads((tmp_path / "s.json").read_text(encoding="utf-8")) == spec
    code, out, _ = run_cli("audio", "drive", tmp_path / "h.json", "--track", "strong")
    assert code == 0 and json.loads((tmp_path / "h.strong.drive.json").read_text(encoding="utf-8"))["schema_version"] == "audio-drive/0.1"
    for options in (["--track", "strong", "--into", tmp_path / "s.json", "--at", "lights.2.intensity"], ["--track", "bass"],
                    ["--track", "strong", "--at", "note"], ["--track", "strong", "--start", "9"]):
        assert run_cli("audio", "drive", tmp_path / "h.json", *options)[0] == 1


# ---- compare


def test_matches_are_one_to_one_and_offsets_have_a_sign(tmp_path):
    result = compare.compare([1.01, 1.03, 2.02, 5.0], [1.0, 2.0, 3.0], 50)
    assert (result["matched"], result["found"], result["truth"]) == (2, 4, 3)
    assert result["offset_ms"] == {"median": 15.0, "median_abs": 15.0, "max_abs": 20.0}
    assert result["missed_s"] == [3.0] and result["extra_s"] == [1.03, 5.0]
    assert (result["precision"], result["recall"]) == (0.5, 0.6667)
    assert compare.compare([1.0, 9.0], [1.0, 2.0], 50, (0, 1.5))["f"] == 1.0
    labels = tmp_path / "l.txt"
    labels.write_text("1.000000\t1.000000\tA\n\\\t20.0\t100.0\n2.500000\t3.0\tB\n", encoding="utf-8")
    assert compare.labels(labels) == [1.0, 2.5]
    (tmp_path / "r.json").write_text(json.dumps([{"start": 1.02}, {"start": 2.5}]), encoding="utf-8")
    code, out, _ = run_cli("audio", "compare", tmp_path / "r.json", labels, "--track", "lines", "--out", tmp_path / "c.json")
    assert code == 0 and out["matched"] == 2 and "status" not in out
    assert json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))["labels"]["path"] == "l.txt"


def test_unusable_labels_and_records_stop(tmp_path):
    (tmp_path / "l.txt").write_text("はじまり\t1\n", encoding="utf-8")
    (tmp_path / "e.json").write_text("[]", encoding="utf-8")
    (tmp_path / "r.json").write_text(json.dumps({"beats_s": [1.0]}), encoding="utf-8")
    for labels, track in (("l.txt", "beats"), ("e.json", "beats"), ("none.json", "beats"), ("r.json", "beats"), ("e.json", "downbeats")):
        assert run_cli("audio", "compare", tmp_path / "r.json", tmp_path / labels, "--track", track)[0] == 1


# ---- hits の補正と選び方


def test_the_shift_can_be_measured_again_on_synthetic_clicks(tmp_path):
    pytest.importorskip("librosa")
    from mv_pipeline.audio import hits, tempo
    times = np.arange(0.7, 9.0, 0.41)
    audio = write(tmp_path / "a.wav", tempo.click_track(times, 10) * 0.6)
    code, out, _ = run_cli("audio", "hits", audio, "--strong-shift-ms", "auto", "--onset-shift-ms", "auto")
    # 強打は 23 ms ごとのコマなので、クリックの置き方で数 ms 変わる（既定の −16.7 と同じ向き・近い大きさ）
    assert code == 0 and out["strong_shift_ms"] == pytest.approx(-16.7, abs=8) and out["onset_shift_ms"] == pytest.approx(18.7, abs=1)
    record = json.loads((tmp_path / "a.hits.json").read_text(encoding="utf-8"))
    assert record["settings"]["shift_measured_on"] == "synthetic clicks" and "shift_measured_on" not in hits.estimate(audio)["settings"]
    result = compare.compare([hit["t"] for hit in record["onsets"] if hit["strength"] > 0.5], list(times), 20)
    assert result["f"] == 1.0 and abs(result["offset_ms"]["median"]) < 3
    strong = compare.compare([hit["t"] for hit in record["strong"]], list(times), 40)
    assert strong["precision"] == 1.0 and abs(strong["offset_ms"]["median"]) < 8


def test_the_selection_numbers_can_be_changed(tmp_path):
    pytest.importorskip("librosa")
    from mv_pipeline.audio import hits, tempo
    y = tempo.click_track(np.arange(1.0, 9.0, 1.0), 10) * 0.6 + 0.012 * tempo.click_track(np.arange(1.5, 9.0, 1.0), 10)
    audio = write(tmp_path / "a.wav", y)
    usual, strict = (len(hits.estimate(audio, onset_delta=delta)["onsets"]) for delta in (0.05, 3.0))
    assert strict < usual
    for options in ({"strong_percentile": 0}, {"strength_percentile": 101}, {"onset_delta": 0}, {"onset_shift_ms": "fast"}):
        with pytest.raises(PipelineError):
            hits.estimate(audio, **options)
