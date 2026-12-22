"""Seventh chords, inversions, key changes and section names from synthetic tones and fixed tables."""

import json
import random
import wave

import numpy as np
import pytest

from mv_pipeline import cli
from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.story import harmony, music, structure
from mv_pipeline.story.common import intact, load

RATE = 11025


def tone(midi, seconds, gain=1.0, decay=0.5):
    t = np.arange(round(RATE * seconds)) / RATE
    hz = 440 * 2 ** ((midi - 69) / 12)
    return gain * sum(decay**k * np.sin(2 * np.pi * hz * (k + 1) * t) for k in range(6))


def play(notes, bass, seconds=2.0):
    y = 0.04 * (sum(tone(n, seconds) for n in notes) + tone(bass, seconds, 1.2))
    ramp = np.minimum(1, np.arange(len(y)) / 200)
    return y * ramp * ramp[::-1]


def measured(mono, fps=30):
    frames = round(len(mono) * fps / RATE)
    found = structure.measure(mono, RATE, fps, frames)
    bins = found["bins"]
    at = np.array([r["frame"] for r in bins])
    chroma = np.array([r["chroma"] for r in bins])
    clear = np.array([r["level_db"] >= -65 and r["flatness"] <= 0.18 for r in bins])
    edges = np.r_[np.rint(at * RATE / fps).astype(int), len(mono)]
    return at, chroma, clear, harmony._bass(mono, RATE, (edges[:-1] + edges[1:]) // 2), frames


def test_triads_sevenths_and_inversions_are_told_apart():
    rng, parts, expected = random.Random(8), [], []
    for _ in range(40):
        quality, root = rng.choice(list(harmony.QUALITIES)), rng.randrange(12)
        notes = [(root + n) % 12 for n in harmony.QUALITIES[quality]]
        inversion = rng.randrange(len(notes)) if rng.random() < 0.4 else 0
        parts.append(play([60 + n for n in notes], 36 + notes[inversion]))
        name = harmony.NOTES[root] + quality
        expected.append(name + (f"/{harmony.NOTES[notes[inversion]]}" if inversion else ""))
    at, chroma, clear, bass, frames = measured(np.concatenate(parts))
    rows = harmony.chords(chroma, clear, bass, at, frames)
    assert rows[0]["start"] == 0 and rows[-1]["end"] == frames and all(a["end"] == b["start"] for a, b in zip(rows, rows[1:]))
    found = [next(r["name"] for r in rows if r["start"] <= 60 * i + 30 < r["end"]) for i in range(40)]
    assert sum(a == b for a, b in zip(found, expected)) >= 39


def test_noise_and_silence_have_no_chord_or_key():
    for mono in (np.zeros(RATE * 4), np.random.default_rng(2).normal(0, 0.05, RATE * 4)):
        at, chroma, clear, bass, frames = measured(mono)
        assert {r["name"] for r in harmony.chords(chroma, clear, bass, at, frames)} == {"N"}
        assert harmony.keys(chroma, clear, at, frames, 4) == ([], [])


def progression(shift):
    rows = [([60, 64, 67], 36), ([57, 60, 64], 45), ([60, 65, 69], 41), ([55, 59, 62], 43)]
    return np.concatenate([play([n + shift for n in notes], bass + shift) for notes, bass in rows])


def test_key_change_is_found_near_the_joint_and_not_invented():
    at, chroma, clear, _, frames = measured(np.concatenate([progression(0)] * 2 + [progression(2)] * 2))
    areas, changes = harmony.keys(chroma, clear, at, frames, 4)
    assert [(a["key"], a["mode"]) for a in areas] == [("C", "major"), ("D", "major")]
    assert [c["relation"] for c in changes] == ["+2"] and abs(changes[0]["frame"] - 480) <= 4 * 30
    at, chroma, clear, _, frames = measured(np.concatenate([progression(0)] * 4))
    areas, changes = harmony.keys(chroma, clear, at, frames, 4)
    assert len(areas) == 1 and not changes
    assert harmony.key(chroma.mean(axis=0))["key"] == "C"


def table(rows, seconds=10, fps=30):
    """[(repeat_of, level_db)] as equal sections with one level each."""
    size = seconds * fps
    sections = [{"start": i * size, "end": (i + 1) * size, "strength": 0.5, "repeat_of": r, "similarity": None if r is None else 0.95}
                for i, (r, _) in enumerate(rows)]
    bins = [{"frame": i * size + 15 * k, "level_db": level} for i, (_, level) in enumerate(rows) for k in range(20)]
    return sections, bins


SONG = [(None, -30), (None, -20), (None, -10), (1, -20), (2, -10), (None, -18), (2, -9), (None, -32)]


def sung(*indices):
    return [{"start_s": i * 10.0, "end_s": i * 10 + 9.0, "section": None} for i in indices]


def test_section_names_follow_repeats_levels_and_vocals():
    sections, bins = table(SONG)
    plain = harmony.name_sections(sections, bins, 30)
    assert [r["name"] for r in plain] == ["Intro", "Verse", "Chorus", "Verse", "Chorus", "Bridge", "Chorus", "Outro"]
    assert [r["letter"] for r in plain] == list("ABCBCDCE") and all(r["source"] == "estimated" for r in plain)
    known = harmony.name_sections(sections, bins, 30, sung(1, 2, 3, 4, 6))
    assert known[5]["name"] == "Interlude" and known[0]["estimate"]["confidence"] > plain[0]["estimate"]["confidence"]
    assert all(r["estimate"]["confidence"] <= 0.7 for r in known)


def test_no_name_without_evidence():
    sections, bins = table([(None, -20), (None, -20), (None, -20)])
    assert [r["name"] for r in harmony.name_sections(sections, bins, 30)] == [None, None, None]
    sections, bins = table([(None, -20), (0, -20), (None, -20), (2, -20)])
    assert "Chorus" not in [r["name"] for r in harmony.name_sections(sections, bins, 30)]


def test_a_persons_name_wins_and_keeps_the_estimate():
    sections, bins = table(SONG)
    lines = [{**r, "section": "サビ"} for r in sung(2)] + [{**r, "section": "Aメロ"} for r in sung(1)]
    labels = [{"start_s": 9.0, "end_s": 20.0, "name": "語り"}]
    rows = harmony.name_sections(sections, bins, 30, lines, labels)
    assert (rows[1]["name"], rows[1]["source"]) == ("語り", "labels") and rows[2]["name"] == "サビ"
    assert rows[2]["estimate"]["name"] == "Chorus" and rows[2]["overlap"] == 0.9
    # The label reaches only one second into the intro.
    assert rows[0]["name"] == "Intro" and rows[0]["source"] == "estimated"


def test_names_that_fit_no_section_are_listed_and_empty_lyrics_mean_no_vocals():
    sections, bins = table(SONG)
    labels = [{"start_s": 12.0, "end_s": 15.0, "name": "合いの手"}, {"start_s": 20.0, "end_s": 30.0, "name": "サビ"}]
    rows = harmony.name_sections(sections, bins, 30, None, labels)
    assert rows[1]["source"] == "estimated" and rows[2]["name"] == "サビ"
    lost = harmony.unplaced(sections, rows, labels, None, 30)
    assert lost == [{"source": "labels", "name": "合いの手", "start_s": 12.0, "end_s": 15.0}]
    rows = harmony.name_sections(sections, bins, 30, [])
    assert {r["name"] for r in rows} == {"Intro", "Interlude", "Outro"} and rows[2]["vocal_share"] == 0
    # The same time sung by two voices is still one covered time.
    twice = [{"start_s": 20.0, "end_s": 23.0, "section": "x"}] * 2
    assert harmony.name_sections(sections, bins, 30, twice)[2]["vocal_share"] == 0.3


def test_command_writes_a_separate_sealed_record(tmp_path, capsys):
    mono = np.concatenate([progression(0)] * 3)
    with wave.open(str(tmp_path / "a.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((mono * 32767).astype("<i2").tobytes())
    music.analyze(tmp_path / "a.wav", tmp_path / "music.json")
    before = sha256(tmp_path / "music.json")
    atomic_json(tmp_path / "labels.json", {"labels": [{"start_s": 0, "end_s": 24, "name": "全部"}]})
    args = ["story", "harmony", *(str(tmp_path / n) for n in ("a.wav", "music.json", "h.json"))]
    assert cli.main([*args, "--labels", str(tmp_path / "labels.json")]) == 0
    result, data = json.loads(capsys.readouterr().out), load(tmp_path / "h.json")
    assert sha256(tmp_path / "music.json") == before and intact(data) and data["estimated"] is True
    assert data["analysis"] == load(tmp_path / "music.json")["digest"] and result["key"]["key"] == "C"
    assert {r["name"] for r in data["sections"]} == {"全部"} and "確率ではありません" in data["note"]
    atomic_json(tmp_path / "bad.json", {"labels": [{"start_s": 0, "end_s": 99, "name": "x"}]})
    with pytest.raises(PipelineError, match="曲の範囲"):
        harmony.analyze(tmp_path / "a.wav", tmp_path / "music.json", tmp_path / "h2.json", labels=tmp_path / "bad.json")
    (tmp_path / "a.wav").write_bytes((tmp_path / "a.wav").read_bytes() + b"\0\0")
    with pytest.raises(PipelineError, match="SHA-256"):
        harmony.analyze(tmp_path / "a.wav", tmp_path / "music.json", tmp_path / "h2.json")


def test_the_key_matches_the_audio_structure_command():
    from mv_pipeline.audio import structure as audio_structure
    rng = np.random.default_rng(3)
    for chroma in (*rng.random((150, 12)), *(rng.random((50, 12)) ** 4 * 50), np.zeros(12), np.ones(12)):
        assert harmony.key(chroma) == audio_structure.key(chroma)
