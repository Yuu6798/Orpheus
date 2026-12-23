"""mv analyze --structure: 区切り・調・和音の候補。合成音だけでの確認で、実際の曲での精度は測っていない。"""
import json

import numpy as np
import pytest

pytest.importorskip("librosa")
soundfile = pytest.importorskip("soundfile")

from mv_pipeline import cli, demo, pipeline  # noqa: E402
from mv_pipeline.audio import beat_structure as structure  # noqa: E402
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256  # noqa: E402

RATE, BEAT = 22050, 0.5
C, D, E, F, G, Am = (60, 64, 67), (62, 65, 69), (64, 67, 71), (57, 60, 65), (59, 62, 67), (57, 60, 64)


def part(chords, bars, harmonics, level):
    t = np.arange(int(RATE * BEAT * 4)) / RATE
    fade = np.minimum(1, np.minimum(t / .01, (BEAT * 4 - t) / .03))
    out = []
    for i in range(bars):
        notes = [440 * 2 ** ((note - 69) / 12) for note in chords[i % len(chords)]]
        out.append(level * fade * sum(np.sin(2 * np.pi * f * h * t) / h for f in notes for h in range(1, harmonics + 1)))
    return np.concatenate(out)


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    """静かな 8 小節・明るい 8 小節・同じ静かな 8 小節・別の 4 小節。1 小節 2 秒。"""
    quiet, bright, other = part([C, G, Am, F], 8, 2, .05), part([F, G, C, C], 8, 8, .15), part([D, E], 4, 1, .03)
    path = tmp_path_factory.mktemp("structure") / "song.wav"
    soundfile.write(path, np.concatenate([quiet, bright, quiet, other]), RATE, subtype="PCM_16")
    return path


def test_boundaries_labels_levels_and_harmony_of_a_known_song(song):
    beats = list(np.arange(0, 56, BEAT))
    result = structure.analyze(song, beats, 56.0)
    rows = result["sections"]
    assert rows[0]["start_s"] == 0 and rows[-1]["end_s"] == 56
    assert all(a["end_s"] == b["start_s"] for a, b in zip(rows, rows[1:]))
    starts = {row["start_s"]: row for row in rows}
    assert {16.0, 32.0, 48.0} <= set(starts)
    assert starts[0]["label"] == starts[32.0]["label"] != starts[16.0]["label"]
    assert starts[16.0]["rms_dbfs"] > starts[0]["rms_dbfs"] + 6
    real = min(starts[t]["boundary_strength"] for t in (16.0, 32.0, 48.0))
    assert all(row["boundary_strength"] < real for t, row in starts.items() if t not in (0, 16.0, 32.0, 48.0))
    assert result["key"]["name"] == "C major" and result["key"]["margin"] > 0
    assert [row["name"] for row in result["chords"][:4]] == ["C", "G", "Am", "F"]
    assert result["downbeats"]["phase"] == 0 and result["downbeats"]["times_s"][:3] == [0, 2, 4]


def test_the_start_of_the_song_is_not_a_beat():
    chroma_labels = ["C"] * 4 + ["G"] * 4 + ["C"] * 4 + ["F"] * 4 + ["C"] * 4
    beats = [3.2 + .5 * i for i in range(20)]
    assert structure.downbeats(chroma_labels, beats) == {"assumed_meter": 4, "phase": 0, "margin": 1.0, "times_s": beats[::4]}


def test_a_song_with_an_intro_does_not_get_a_downbeat_at_zero(tmp_path):
    lead = np.zeros(int(RATE * 3.2))
    soundfile.write(tmp_path / "late.wav", np.concatenate([lead, part([C, G, Am, F], 8, 2, .05)]), RATE, subtype="PCM_16")
    beats = list(3.2 + np.arange(0, 16, BEAT))
    found = structure.analyze(tmp_path / "late.wav", beats, 19.2)["downbeats"]
    assert found["phase"] == 0 and found["times_s"] == pytest.approx(beats[::4])


def test_silence_and_songs_without_beats_do_not_invent_structure(tmp_path, song):
    soundfile.write(tmp_path / "silence.wav", np.zeros(RATE * 5), RATE)
    empty = structure.analyze(tmp_path / "silence.wav", [], 5.0)
    assert (empty["sections"], empty["key"], empty["chords"], empty["downbeats"]) == ([], None, [], None)
    loose = structure.analyze(song, [], 56.0)
    assert loose["unit"] == "0.5s" and loose["chords"] == [] and loose["downbeats"] is None
    held = np.concatenate([part([C], 4, 2, .05)] * 2)
    soundfile.write(tmp_path / "held.wav", held, RATE)
    assert structure.analyze(tmp_path / "held.wav", list(np.arange(0, 16, BEAT)), 16.0)["downbeats"] is None


def test_the_default_analysis_is_unchanged_and_candidates_are_applied_by_hand(tmp_path, song, capsys):
    root = demo.create(tmp_path / "song", 320, 180)
    assert cli.main(["analyze", str(root)]) == 0
    assert capsys.readouterr().out == "OK\n" and not (root / "work/structure.json").exists()
    before = (root / "analysis.json").read_bytes()
    assert cli.main(["analyze", str(root), "--structure"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["estimated"] and (root / "analysis.json").read_bytes() == before
    assert read_json(root / "analysis.json")["sections"] == []
    draft = root / shown["edits_draft"]
    lyrics = read_json(root / "analysis.json")["lyrics"]
    pipeline.import_edits(root, draft)
    after = read_json(root / "analysis.json")
    assert after["lyrics"] == lyrics and len(after["sections"]) == shown["sections"]
    assert all(row["review_status"] == "confirmed" for row in after["sections"])


def test_a_corrected_draft_is_not_lost(tmp_path):
    root = demo.create(tmp_path / "song", 320, 180)
    pipeline.analyze(root, structure=True)
    draft = root / "work/sections.edits.json"
    corrected = draft.read_text(encoding="utf-8").replace('"lyrics"', '"note": "直した", "lyrics"')
    draft.write_text(corrected, encoding="utf-8")
    digest = sha256(draft)
    pipeline.analyze(root, structure=True)
    assert [sha256(p) for p in (root / "work").glob("sections.edits-*.json")] == [digest]


def test_an_old_draft_cannot_undo_newer_corrections(tmp_path):
    root = demo.create(tmp_path / "song", 320, 180)
    pipeline.analyze(root, structure=True)
    draft = root / "work/sections.edits.json"
    edits = read_json(root / "edits/timings.json")
    edits["lyrics"][0]["start_s"] += .1
    atomic_json(root / "new.json", edits)
    pipeline.import_edits(root, root / "new.json")
    before = (root / "analysis.json").read_bytes()
    with pytest.raises(PipelineError, match="作り直して"):
        pipeline.import_edits(root, draft)
    assert (root / "analysis.json").read_bytes() == before
    pipeline.analyze(root, structure=True)
    pipeline.import_edits(root, draft)
    pipeline.import_edits(root, draft)                       # 同じ下書きを直して入れ直すのは続けられる
    assert read_json(root / "analysis.json")["lyrics"][0]["start_s"] == edits["lyrics"][0]["start_s"]


def test_an_applied_draft_cannot_undo_corrections_made_from_the_edits(tmp_path):
    """下書きを入れた後、手直しの写しを直して入れたら、元の下書きはもう古い。"""
    root = demo.create(tmp_path / "song", 320, 180)
    pipeline.analyze(root, structure=True)
    draft = root / "work/sections.edits.json"
    pipeline.import_edits(root, draft)
    changed = read_json(draft)
    changed["sections"][0]["label"] = "前奏"
    atomic_json(draft, changed)
    pipeline.import_edits(root, draft)                       # 同じファイルの続き
    edits = read_json(root / "edits/timings.json")
    edits["sections"][0]["label"] = "導入"
    for _ in range(2):                                       # 写しも、続けて直せる
        edits["lyrics"][0]["start_s"] += .05
        atomic_json(root / "new.json", edits)
        pipeline.import_edits(root, root / "new.json")
    before = (root / "analysis.json").read_bytes()
    with pytest.raises(PipelineError, match="作り直して"):
        pipeline.import_edits(root, draft)
    assert (root / "analysis.json").read_bytes() == before
    assert read_json(root / "edits/timings.json")["sections"][0]["label"] == "導入"


def test_confirmed_sections_are_not_replaced_without_a_word(tmp_path, monkeypatch, capsys):
    root = demo.create(tmp_path / "song", 320, 180)
    pipeline.analyze(root, structure=True)
    pipeline.import_edits(root, root / "work/sections.edits.json")
    confirmed = read_json(root / "edits/timings.json")["sections"]
    assert pipeline.analyze(root, structure=True)["replaces_confirmed_sections"] == len(confirmed) > 0
    assert "確認済みの区間" in capsys.readouterr().err
    (root / "work/structure.json").unlink()
    monkeypatch.setattr(structure, "analyze", lambda *a: {"sections": [], "key": None})
    pipeline.analyze(root, structure=True)                   # 候補が無いときの下書きは、確認済みの区間を消さない
    assert read_json(root / "work/sections.edits.json")["sections"] == confirmed
