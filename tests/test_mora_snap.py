"""Known PCM edges are test fixtures, not annotations of real singers."""

import io
import json
import wave

import numpy as np
import pytest

from mv_pipeline import cli
from mv_pipeline.io import atomic_json, read_json, sha256
from mv_pipeline.mora_draft import draft
from mv_pipeline.mora_snap import Snap, _path


def _wav(signal, rate=16000, width=2, channels=1):
    out = io.BytesIO()
    if channels == 2:
        signal = np.column_stack([signal, -signal])
    with wave.open(out, "wb") as stream:
        stream.setparams((channels, width, rate, 0, "NONE", "none"))
        quantized = np.rint(signal * ((1 << (8 * width - 1)) - 1)).astype("<i4")
        if width == 1:
            stream.writeframes((quantized + 128).astype("u1").tobytes())
        else:
            stream.writeframes(quantized.view("u1").reshape(-1, 4)[:, :width].tobytes())
    return out.getvalue()


def _word(text, end=0.6):
    return {"text": text, "words": [{"text": text, "t": 0, "end": end}]}


def _closure(rate):
    t = np.arange(round(rate * 0.6)) / rate
    return np.where(
        t < 0.165, 0.5 * np.sin(2 * np.pi * 300 * t), np.where(t < 0.45, 0, 0.55 * np.sin(2 * np.pi * 525 * t))
    )


@pytest.mark.parametrize(("rate", "width", "channels"), [(8000, 1, 1), (16000, 2, 1), (44100, 3, 2), (48000, 4, 2)])
def test_local_snap_tracks_closure_and_release_without_moving_endpoints(rate, width, channels):
    row = _word("きって")
    signal = _closure(rate)
    with wave.open(io.BytesIO(_wav(signal, rate, width, channels)), "rb") as source:
        snap = Snap(source)
        report, timing = draft([row], snap=snap)
    assert report["issues"] == []
    assert [edit["kind"] for edit in snap.moves] == ["closure", "attack"]
    assert snap.summary()["moved"] == 2
    first, pause, last = timing[0]["mora"]
    assert first[1] == 0 and last[2] == 0.6
    assert first[2] == pause[1] == pytest.approx(0.165, abs=0.006)
    assert pause[2] == last[1] == pytest.approx(0.45, abs=0.006)
    assert report["lines"][0]["suggestion"] == timing[0]["mora"]
    assert draft([row])[1][0]["mora"][0][2] == pytest.approx(0.2)


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_band_limited_consonant_precedes_vowel_return(rate):
    t = np.arange(round(rate * 0.6)) / rate
    rng = np.random.default_rng(903)
    # Same band-limited onset at every sample rate, followed by a stronger vowel.
    noise = rng.normal(0, 0.15, 4800)
    hiss = np.interp(8000 * t, np.arange(noise.size), noise)
    tone = 0.48 * np.sin(2 * np.pi * 275 * t)
    samples = np.where(t < 0.255, tone, np.where(t < 0.295, hiss, tone))
    with wave.open(io.BytesIO(_wav(samples, rate)), "rb") as wav:
        _, notes = draft([_word("あさ")], snap=Snap(wav))
    assert notes[0]["mora"][0][2] == pytest.approx(0.255, abs=0.009)


def test_no_evidence_preserves_equal_split_and_protected_inputs():
    rng = np.random.default_rng(1901)
    t = np.arange(9600) / 16000
    for data in (np.zeros_like(t), 0.55 * np.sin(2 * np.pi * 240 * t), rng.normal(0, 0.05, t.size)):
        with wave.open(io.BytesIO(_wav(data)), "rb") as source:
            snap = Snap(source)
            rows = [_word("かた")]
            assert draft(rows, snap=snap) == draft(rows)
            assert not snap.moves
    with wave.open(io.BytesIO(_wav(_closure(16000))), "rb") as source:
        for line in [
            {**_word("きって"), "interpolated_words": [0]},
            {"text": "きって", "mora": [["ki", 0, 0.217], ["Q", 0.217, 0.4], ["te", 0.4, 0.6]]},
            _word("キー", 0.32),
            _word("きって", 0.12),
            _word("きって", 0.8),
            _word("謎"),
        ]:
            snap = Snap(source)
            assert draft([line], snap=snap) == draft([line])
            assert not snap.moves


@pytest.mark.parametrize("text", ["かた", "かま", "かっ"])
def test_isolated_click_is_neither_an_attack_nor_a_closure(text):
    rate = 16000
    t = np.arange(round(rate * 0.6)) / rate
    rng = np.random.default_rng(8359)
    click = rng.normal(0, 0.3, t.size).clip(-0.7, 0.7) * ((t >= 0.334) & (t < 0.340))
    for data in [click, 0.2 * np.sin(2 * np.pi * 250 * t) + click]:
        with wave.open(io.BytesIO(_wav(data)), "rb") as wav:
            snap = Snap(wav)
            assert draft([_word(text)], snap=snap) == draft([_word(text)])
            assert not snap.moves and snap.summary()["retained"] == 1


def test_dp_rejects_competing_peaks_that_collapse_a_mora():
    path = _path([[(0, 0)], [(0.1, 0), (0.14, 0.8)], [(0.16, 0.7), (0.2, 0)], [(0.3, 0)]], 0.1)
    assert path == [0, 0.14, 0.2, 0.3]


def test_snap_cli_records_hash_preserves_review_and_drives_lipsync(tmp_path, capsys):
    words = tmp_path / "words.json"
    wav = tmp_path / "sound.wav"
    out = tmp_path / "proposal"
    atomic_json(words, [_word("きって")])
    wav.write_bytes(_wav(_closure(16000)))
    args = ["--response-json", "mora-draft", str(words), "--acoustic-snap", "--out", str(out)]
    assert cli.main(args) == 1
    assert not out.exists()
    capsys.readouterr()
    assert cli.main([*args, "--audio", str(wav)]) == 0
    answer = json.loads(capsys.readouterr().out)["result"]
    assert answer["acoustic_snap"]["moved"] == 2
    review = read_json(out / "review.json")
    assert review["review_status"] == "unreviewed"
    assert review["acoustic_snap"]["audio_sha256"] == sha256(wav)
    assert all(8 < abs(m["delta_ms"]) <= 80 for m in review["acoustic_snap"]["changes"])
    assert (
        cli.main(
            ["lipsync", str(out / "timing.json"), "--out", str(tmp_path / "lip"), "--fps", "30", "--frames", "18"]
        )
        == 0
    )
    bad = tmp_path / "bad"
    wav.write_bytes(wav.read_bytes()[:-12])
    assert cli.main(["mora-draft", str(words), "--out", str(bad), "--acoustic-snap", "--audio", str(wav)]) == 1
    assert not bad.exists()


@pytest.mark.parametrize(("rate", "width", "channels"), [(4000, 1, 1), (16000, 2, 1), (44100, 3, 2), (48000, 4, 2)])
def test_singing_marks_stop_closure_before_the_louder_return(rate, width, channels):
    t = np.arange(round(rate * 0.6)) / rate
    a = 0.5 * np.sin(2 * np.pi * 312 * t)
    mix = np.where(t < 0.255, a, np.where(t < 0.341, 0, 0.87 * a)) + 0.055 * np.cos(2 * np.pi * 147 * t)
    with wave.open(io.BytesIO(_wav(mix, rate, width, channels)), "rb") as source:
        previous, singing = Snap(source), Snap(source, singing=True)
        for engine in (previous, singing):
            _, timing = draft([_word("あか")], snap=engine)
            assert timing[0]["mora"][0][1] == 0 and timing[0]["mora"][-1][2] == 0.6
        assert previous.moves[0]["to"] == pytest.approx(0.341, abs=0.005)
        assert singing.moves[0]["to"] == pytest.approx(0.255, abs=0.005)
        assert singing.moves[0]["kind"] == "consonant"
        assert "mode" not in previous.summary()


def test_singing_requires_a_following_sound_in_the_same_word():
    t = np.arange(16000) / 16000
    a = 0.5 * np.sin(2 * np.pi * 240 * t)
    # A voice beyond the word end must not validate a terminal drop.
    events = (t < 0.24) | (t > 0.40)
    ambiguous = ((t > 0.24) & (t < 0.26)) | ((t > 0.29) & (t < 0.31))
    for data, end in (
        (a * events, 0.4), (a * ambiguous, 0.6), (a * (t < 0.25), 0.6), (a, 0.6),
        (np.random.default_rng(118).normal(0, 0.08, len(t)), 0.6),
    ):
        rows = [_word("あか", end)]
        with wave.open(io.BytesIO(_wav(data)), "rb") as source:
            snap = Snap(source, singing=True)
            assert draft(rows, snap=snap) == draft(rows)
            assert not snap.moves and snap.summary()["retained"] == 1


def test_singing_cli_stays_opt_in_and_preserves_human_edits(tmp_path, capsys):
    path, wav, out = tmp_path / "words.json", tmp_path / "sound.wav", tmp_path / "out"
    wav.write_bytes(_wav(np.tile(_closure(16000), 2)))
    manual = [["ki", 0.6, 0.799], ["Q", 0.799, 1.01], ["te", 1.01, 1.2]]
    atomic_json(path, [_word("きって"), {"text": "きって", "mora": manual}])
    args = ["--response-json", "mora-draft", str(path), "--singing-snap", "--out", str(out)]
    assert cli.main(args) == 1 and not out.exists()
    capsys.readouterr()
    assert cli.main([*args, "--audio", str(wav)]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["acoustic_snap"]["mode"] == "singing"
    report = read_json(out / "review.json")
    assert report["review_status"] == "unreviewed"
    assert report["acoustic_snap"]["audio_sha256"] == sha256(wav)
    assert [m["kind"] for m in report["acoustic_snap"]["changes"]] == ["closure", "attack"]
    assert read_json(out / "timing.json")[1]["mora"] == manual


def test_vowel_review_locates_unweighted_boundaries_without_changes_or_extra_clips(tmp_path, capsys):
    wav, path, out = tmp_path / "mix.wav", tmp_path / "words.json", tmp_path / "out"
    wav.write_bytes(_wav(np.zeros(16000 * 3)))
    words = [
        {"text": "青い", "reading": "あおい", "t": 0},
        {"text": "キー", "t": 0.6},
        {"text": "声", "reading": ["ko", "e", "e"], "t": 1.0},
        {"text": "おう", "mora_weights": [2, 1], "t": 1.6, "end": 2.2},
    ]
    rows = [{"text": "青いキー声おう", "words": words},
            {"text": "あお", "words": words, "mora": [["a", 2.2, 2.4], ["o", 2.4, 3]]}]
    atomic_json(path, rows)

    def run(source, dest, flag="--singing-snap"):
        assert cli.main(["--response-json", "mora-draft", str(source), "--audio", str(wav),
                         flag, "--out", str(dest)]) == 0
        return json.loads(capsys.readouterr().out)["result"], read_json(dest / "review.json")

    result, report = run(path, out)
    info = result["acoustic_snap"]
    assert info["vowel_words"] == 3 and info["vowel_boundaries"] == 5
    assert info["moved"] == 0 and info["retained"] == 6 and "vowel_review" not in info
    assert not report["clips"] and not report["issues"] and not list(out.glob("*.wav"))
    assert report["acoustic_snap"]["vowel_review"] == [
        {"line": 1, "word": 1, "different": [1, 2]},
        {"line": 1, "word": 2, "same": [1]},
        {"line": 1, "word": 3, "different": [1], "same": [2]},
    ]
    assert read_json(out / "timing.json") == draft(rows)[1]
    other, plain = run(path, tmp_path / "acoustic", "--acoustic-snap")
    assert "vowel_words" not in other["acoustic_snap"] and "vowel_review" not in plain["acoustic_snap"]
    for word in report["lines"][0]["words"][:3]:
        word["mora_weights"] = [1, 2] if word["text"] == "キー" else [1, 2, 1]
    edited, again = tmp_path / "edited.json", tmp_path / "rerun"
    atomic_json(edited, report)
    fixed, reread = run(edited, again)
    assert "vowel_review" not in reread["acoustic_snap"]
    assert fixed["weighted_words"] == 4 and fixed["acoustic_snap"]["reasons"] == {"mora_weights": 6}
    assert [m[2] for m in read_json(again / "timing.json")[0]["mora"][:3]] == pytest.approx([0.15, 0.45, 0.6])


def test_vowel_check_is_word_local_even_if_too_short_to_snap():
    with wave.open(io.BytesIO(_wav(np.zeros(16000))), "rb") as source:
        engine = Snap(source, singing=True)
        sounds = ["a", "n", "i", "Q", "u", "ko", "u", "se", "i", "kya", "a"]
        edges = [i / 20 for i in range(len(sounds) + 1)]
        assert engine.align(2, 4, sounds, edges, False) == edges
        assert engine.vowel_review == [{"line": 2, "word": 4, "different": [6, 8], "same": [10]}]
        assert engine.summary()["reasons"] == {"short": 10}


@pytest.mark.parametrize("singing", [True, False])
def test_explicit_note_ratios_split_only_the_declared_word_and_take_priority(singing):
    row = {"text": "きってきって", "words": [
        {"text": "きって", "mora_weights": [3, 1, 1], "t": 0},
        {"text": "きって", "t": 0.6, "end": 1.2},
    ]}
    with wave.open(io.BytesIO(_wav(np.tile(_closure(16000), 2))), "rb") as source:
        snap = Snap(source, singing=singing)
        report, notes = draft([row], snap=snap)
        assert report["weighted_words"] == 1 and report["review_status"] == "unreviewed"
        assert not report["issues"] and report["inferred_ends"] == 1
        assert [v[2] for v in notes[0]["mora"]] == pytest.approx([0.36, 0.48, 0.6, 0.765, 1.05, 1.2], abs=0.006)
        assert snap.summary()["reasons"] == {"mora_weights": 2} and len(snap.moves) == 2
        assert all(move["word"] == 2 for move in snap.moves)
        assert draft(report["lines"])[1][0]["mora"][:3] == notes[0]["mora"][:3]
        assert draft([_word("きって")])[1][0]["mora"][0][2] == pytest.approx(0.2)


@pytest.mark.parametrize("weights", [[], [1], [1, 1, 2], "1,2", [None, 3], [True, 1], [0, 5],
                                     [-1, 3], [1, float("nan")], [float("inf"), 1], [10**500, 2],
                                     [1e308, 1e-300], None])
def test_invalid_note_ratios_never_silently_fall_back(weights):
    row = _word("かま")
    row["words"][0]["mora_weights"] = weights
    with pytest.raises(ValueError, match="line 1, word 1: mora_weights"):
        draft([row])


def test_weighted_cli_scales_notes_keeps_hold_warning_and_manual_mora(tmp_path, capsys):
    path, out = tmp_path / "words.json", tmp_path / "out"
    row = _word("あお", 3.0)
    row["words"][0]["mora_weights"] = [1.5e308, 5e307]
    manual = {"text": "あ", "mora": [["a", 3.1, 3.5]], "words": row["words"]}
    atomic_json(path, [row, manual])
    assert cli.main(["--response-json", "mora-draft", str(path), "--out", str(out)]) == 0
    info = json.loads(capsys.readouterr().out)["result"]
    assert info["weighted_words"] == 1 and info["issues"] == 1 and info["blocking"] == 0
    notes = read_json(out / "timing.json")
    assert notes[0]["mora"] == [["a", 0, 2.25], ["o", 2.25, 3.0]]
    assert notes[1]["mora"] == manual["mora"]
    assert read_json(out / "review.json")["issues"][0]["code"] == "long_hold"


# ---- 母音から母音への境界（--snap-vowels） -----------------------------------------------------

FORMANTS = {"a": (800, 1300), "i": (300, 2300), "u": (350, 1200), "e": (500, 1900), "o": (500, 850), "n": (250, 1100)}


def _sung(first, second, cut, *, rate=16000, pitch=180, vibrato=0.0, noise=0.0, end=0.8):
    """声の高さを揺らし、響きだけを cut 秒で 20 ms かけて替えた合成音。"""
    t = np.arange(round(rate * end)) / rate
    f0 = pitch * (1 + vibrato * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / rate
    mix = np.clip((t - cut) / 0.020 + 0.5, 0, 1)
    low, high = ((1 - mix) * a + mix * b for a, b in zip(FORMANTS[first], FORMANTS[second]))
    out = np.zeros(len(t))
    for k in range(1, 30):
        f = k * f0
        level = 1 / (1 + ((f - low) / 90) ** 2) + 0.6 / (1 + ((f - high) / 120) ** 2) + 0.02
        out += level / k**0.5 * np.sin(k * phase) * (f < rate / 2)
    return 0.5 * out / np.abs(out).max() + noise * np.random.default_rng(0).normal(size=len(t))


def _snap(signal, text, rate=16000, **options):
    with wave.open(io.BytesIO(_wav(signal, rate)), "rb") as source:
        snap = Snap(source, **options)
        return snap, draft([_word(text, 0.8)], snap=snap)[1][0]["mora"][0][2]


@pytest.mark.parametrize("sound", [{}, {"vibrato": 0.03}, {"noise": 0.03}, {"rate": 44100, "pitch": 240}])
def test_vowel_change_is_found_only_when_asked(sound):
    """決められない組は等分のまま残る。動かしたときは必ず正しい境に寄る。"""
    found = 0
    for pair, text in (("ai", "あい"), ("ue", "うえ"), ("oa", "おあ"), ("ie", "いえ"), ("an", "あん")):
        for cut in (0.35, 0.45):
            signal = _sung(*pair, cut, **sound)
            rate = sound.get("rate", 16000)
            snap, edge = _snap(signal, text, rate, vowels=True)
            if snap.moves:
                found += 1
                assert edge == pytest.approx(cut, abs=0.012) and snap.moves[0]["kind"] == "vowel"
            else:
                assert edge == pytest.approx(0.4)
            assert _snap(signal, text, rate)[1] == pytest.approx(0.4)
    assert found >= 8


def test_steady_or_equal_vowels_stay_put():
    for vowel in "aiueo":
        snap, edge = _snap(_sung(vowel, vowel, 0.4, vibrato=0.05, noise=0.03), "あい", vowels=True)
        assert edge == pytest.approx(0.4) and not snap.moves
    assert _snap(_sung("a", "i", 0.35), "ああ", vowels=True)[1] == pytest.approx(0.4)


def test_the_reach_can_be_changed_and_is_recorded(tmp_path, capsys):
    signal = _sung("a", "i", 0.29)
    assert _snap(signal, "あい", vowels=True)[1] == pytest.approx(0.4)
    snap, edge = _snap(signal, "あい", vowels=True, max_shift=0.15)
    assert edge == pytest.approx(0.29, abs=0.012) and snap.summary()["max_shift_ms"] == 150
    words, wav = tmp_path / "words.json", tmp_path / "a.wav"
    atomic_json(words, [_word("あい", 0.8)])
    wav.write_bytes(_wav(signal))
    args = ["--response-json", "mora-draft", str(words), "--audio", str(wav), "--snap-vowels", "--snap-max-ms", "150", "--out"]
    assert cli.main([*args, str(tmp_path / "no")]) == 1
    capsys.readouterr()
    assert cli.main([*args, str(tmp_path / "yes"), "--singing-snap"]) == 0
    assert read_json(tmp_path / "yes/review.json")["acoustic_snap"]["changes"][0]["kind"] == "vowel"
