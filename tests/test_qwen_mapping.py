import importlib.util
import json
import wave
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("qwen_adapter", Path(__file__).resolve().parents[1] / "scripts/qwen_align.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
map_lines = module.map_lines


def test_repeated_lines_map_sequentially():
    lyrics = [{"id": str(i), "text": "声", "alignment_text": "こえ"} for i in range(2)]
    tokens = [{"text": "こ", "start_s": 1, "end_s": 1.3}, {"text": "え", "start_s": 1.3, "end_s": 2},
              {"text": "こえ", "start_s": 3, "end_s": 4}]
    rows = map_lines(lyrics, tokens)
    assert [r["start_s"] for r in rows] == [1, 3]


def test_token_mismatch_stays_unknown():
    assert map_lines([{"id": "1", "text": "声", "alignment_text": "こえ"}],
                     [{"text": "違う", "start_s": 1, "end_s": 2}])[0]["timing_source"] == "unknown"


def test_token_crossing_line_does_not_guess_boundary():
    rows = map_lines([{"id": str(i), "text": "a", "alignment_text": "a"} for i in range(2)],
                     [{"text": "aa", "start_s": 1, "end_s": 4}])
    assert all(r["timing_source"] == "unknown" for r in rows)


def lyric(number, text, start=None, end=None):
    return {"id": f"L{number}", "text": text, "alignment_text": text, "start_s": start, "end_s": end}


def heard(text, start, step=.2):
    return [{"text": c, "start_s": round(start + i * step, 3), "end_s": round(start + (i + 1) * step, 3)}
            for i, c in enumerate(text)]


def test_one_bad_line_does_not_erase_the_others():
    lyrics = [lyric(1, "あおい空"), lyric(2, "とおい海"), lyric(3, "しろい雲")]
    tokens = heard("あおい空", 1) + heard("べつのうた", 3) + heard("しろい雲", 6)
    rows = map_lines(lyrics, tokens)
    assert [r["timing_source"] for r in rows] == ["model", "unknown", "model"]
    assert rows[2]["start_s"] == 6 and rows[1]["start_s"] is None and rows[1]["reason"]


def test_width_case_and_combining_marks_are_folded():
    rows = map_lines([lyric(1, "ＡＢＣ ｶﾞｷﾞ")], [{"text": "abc", "start_s": 1, "end_s": 2}, {"text": "か\u3099ギ".replace("か", "カ"), "start_s": 2, "end_s": 3}])
    assert rows[0] == {"id": "L1", "text": "ＡＢＣ ｶﾞｷﾞ", "start_s": 1, "end_s": 3, "timing_source": "model"}


def test_missing_edge_is_marked_as_an_estimate():
    row = map_lines([lyric(1, "とおい海の音")], heard("おい海の音", 2))[0]
    assert row["timing_source"] == "interpolated" and row["start_s"] == 2


def test_chunks_cut_only_between_known_lines():
    lyrics = [lyric(i, "あ" * 4, i * 10, i * 10 + 8) for i in range(6)]
    chunks = module.plan_chunks(lyrics, 60, 25)
    assert [c["ids"] for c in chunks] == [["L0", "L1"], ["L2", "L3"], ["L4", "L5"]]
    assert [(c["start_s"], c["end_s"]) for c in chunks] == [(0, 19), (19, 39), (39, 60)]
    with pytest.raises(ValueError, match="境目がありません"):
        module.plan_chunks([lyric(i, "あ") for i in range(3)], 60, 25)


def test_chunks_use_the_clock_of_the_separated_vocal(tmp_path):
    """行の秒は解析の時計、切る音声は分離後の時計（解析の秒 = 分離後の秒 + offset_s）。"""
    times = [10, 30, 50, 70]
    lyrics = [lyric(i, text, start, start + 5) for i, (text, start) in enumerate(zip("あいうえ", times, strict=True))]
    with wave.open(str(tmp_path / "v.wav"), "wb") as w:
        w.setparams((1, 2, 100, 0, "NONE", ""))
        w.writeframes(b"\0\0" * 100 * 120)
    (tmp_path / "a.json").write_text(json.dumps({"audio": {"sha256": "0" * 64}, "lyrics": lyrics}), encoding="utf-8")
    module.main(["--audio", str(tmp_path / "v.wav"), "--analysis", str(tmp_path / "a.json"), "--output", str(tmp_path / "o.json"),
                 "--model-dir", str(tmp_path), "--offset-s", "-20", "--chunk-s", "45"],
                lambda path, text, language: [{"text": t, "start_s": 1.0 + i, "end_s": 1.5 + i} for i, t in enumerate(text.split())])
    chunks = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["chunks"]
    spans = {key: (c["start_s"], c["end_s"]) for c in chunks for key in c["ids"]}
    assert len(chunks) > 1
    for row in lyrics:
        begin, end = spans[row["id"]]
        assert begin <= row["start_s"] + 20 and row["end_s"] + 20 <= end


def test_chunks_refuse_lines_outside_the_vocal_and_never_cut_through_a_line():
    lyrics = [lyric(i, "あ", i * 10, i * 10 + 5) for i in range(6)]
    with pytest.raises(ValueError, match="--offset-s.*L4, L5"):
        module.plan_chunks(lyrics, 60, 25, offset_s=-20)
    # 行の秒が前後する所（重なるパートなど）の境目では切らない
    crossed = [lyric(0, "あ", 0, 5), lyric(1, "い", 50, 55), lyric(2, "う", 20, 25), lyric(3, "え", 60, 65)]
    chunks = module.plan_chunks(crossed, 70, 65)
    spans = {key: (c["start_s"], c["end_s"]) for c in chunks for key in c["ids"]}
    assert all(spans[r["id"]][0] <= r["start_s"] and r["end_s"] <= spans[r["id"]][1] for r in crossed)


def test_language_changes_start_a_new_chunk():
    lyrics = [lyric(1, "あおい空", 0, 4), lyric(2, "Blue sky again", 5, 9), lyric(3, "しろい雲", 10, 14)]
    chunks = module.plan_chunks(lyrics, 15, 60, by_language=True)
    assert [c["ids"] for c in chunks] == [["L1"], ["L2"], ["L3"]]
    assert [module.language_of(r["text"]) for r in lyrics] == ["Japanese", "English", "Japanese"]
    assert module.language_of("푸른 하늘") == "Korean" and module.language_of("青空") == "Japanese"


def test_chunked_run_restores_the_whole_clock_and_writes_words(tmp_path):
    audio = tmp_path / "song.wav"
    with wave.open(str(audio), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(1000)
        out.writeframes(b"\0\0" * 30000)
    lyrics = [lyric(1, "あおい空", 2, 6), lyric(2, "Blue sky", 14, 18)]
    (tmp_path / "analysis.json").write_text(json.dumps({"audio": {"sha256": "0" * 64}, "lyrics": lyrics}), encoding="utf-8")
    seen = []

    def align(path, text, language):
        with wave.open(str(path)) as clip:
            seen.append((clip.getnframes(), text, language))
        return heard(text.replace(" ", ""), 1)

    out, words = tmp_path / "out.json", tmp_path / "words.json"
    module.main(["--audio", str(audio), "--analysis", str(tmp_path / "analysis.json"), "--output", str(out), "--model-dir",
                 str(tmp_path), "--offset-s", "0.5", "--language", "auto", "--chunk-s", "21", "--words-output", str(words)], align)
    assert seen == [(9500, "あおい空", "Japanese"), (20500, "Blue sky", "English")]
    result = json.loads(out.read_text(encoding="utf-8"))
    assert [(r["start_s"], r["timing_source"]) for r in result["lyrics"]] == [(1, "model"), (10.5, "model")]
    timed = json.loads(words.read_text(encoding="utf-8"))["lines"]
    assert timed[1]["start"] == 11 and "".join(w["text"] for w in timed[1]["words"]) == "Blue sky"
    assert timed[0]["words"][1] == {"text": "お", "t": 1.7, "end": 1.9}


def test_segments_must_cover_every_line_in_order():
    lyrics = [lyric(1, "あ"), lyric(2, "い")]
    good = [{"start_s": 0, "end_s": 5, "ids": ["L1"]}, {"start_s": 5, "end_s": 9, "ids": ["L2"]}]
    assert module.check_segments(good, lyrics, 10) is good
    with pytest.raises(ValueError, match="1 回ずつ"):
        module.check_segments(good[:1], lyrics, 10)


def _timed_words(text, tokens):
    lyrics = [lyric(1, text)]
    rows, found = map_lines(lyrics, tokens, details=True)
    return module.word_lines(lyrics, rows, found, tokens, 0.0)[0]


@pytest.mark.parametrize("text, tokens, words, marks", [
    ("abcdef", "a b X d e f", ["a", "bc", "d", "e", "f"], [1]),                 # c は b の区間に入れただけ
    ("abcdef", "a b d e f", ["a", "bc", "d", "e", "f"], [1]),                   # c が抜けた
    ("abcdef", "a bX c d e f", ["a", "b", "c", "d", "e", "f"], [1]),            # b の語が余分な字も含む
    ("abcdef", "a b X c d e f", ["a", "b", "c", "d", "e", "f"], []),            # 余分な語はどの語にも入らない
    ("abcdef", "X b c d e f", ["ab", "c", "d", "e", "f"], [0, 4]),              # 端が合わない行は、以前と同じく両端
    ("abcdefgh", "X b c X e f g h", ["ab", "cd", "e", "f", "g", "h"], [0, 1, 5]),
    ("a, b! cdef", "a b c d e f", ["a, ", "b! ", "c", "d", "e", "f"], []),      # 記号と空白は合わない字に数えない
    ("㌢あい", "セ ンチ あ い", ["㌢", "あ", "い"], []),                          # すべて合う行は変えない
])
def test_a_word_that_absorbed_an_unmatched_letter_is_marked(text, tokens, words, marks):
    tokens = [{"text": t, "start_s": i * 1.0, "end_s": i + .9} for i, t in enumerate(tokens.split())]
    line = _timed_words(text, tokens)
    assert [w["text"] for w in line["words"]] == words and line["interpolated_words"] == marks


def test_the_mark_reaches_the_mora_draft():
    from mv_pipeline.mora_draft import draft

    tokens = heard("あいんえおか", 1, .5)
    line = _timed_words("あいうえおか", tokens)
    assert line["timing_source"] == "model"
    issues = draft([line])[0]["issues"]
    assert [(i["code"], i["word"]) for i in issues] == [("interpolated", 2)]
