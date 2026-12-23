"""mv song で選べる字組み（折り返し・縦書き・ルビ）と、歌に合わせた色・別のパート。素材は合成。"""
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont
from test_song import fixtures, invoke

from mv_pipeline import song_frames, song_typeset, typesetting
from mv_pipeline.io import PipelineError, atomic_json, read_json

JAPANESE = next((path for path in map(Path, (
    "C:/Windows/Fonts/YuGothB.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")) if path.exists()), None)
LRC = "[00:00.30]<00:00.30>High <00:00.80>Tide<00:01.40>\n[00:01.50]<00:01.60>Paper <00:02.00>moon<00:02.60>\n[00:02.70]\n"


def line(text, **fields):
    return {"id": "a", "display": text, "start_frame": 0, "end_frame": 48, **fields}


def arrange(text, size=(640, 360), font=None, **options):
    font = font or ImageFont.load_default(size=song_typeset.EM)
    marks = song_typeset.ruby_marks(text, options.pop("rules", []), 1)
    return song_typeset.arrange(line(text, ruby=marks), font, size, options.pop("anchor", "lower"), options)


def test_wrap_uses_more_rows_instead_of_small_letters():
    text = "one two three four five six seven eight nine ten eleven twelve thirteen"
    squeezed, _ = song_frames._arrange(line(text), ImageFont.load_default(size=192), (360, 640), "lower")
    pixels, placed = arrange(text, (360, 640), wrap="phrase")
    assert pixels > 1.3 * squeezed
    assert len({round(p.y / pixels / 1.35) for p in placed}) >= 3
    assert "".join(p.char for p in placed) == text.replace(" ", "") and [p.index for p in placed] == list(range(len(placed)))
    assert all(0 < p.x < 360 and 0 < p.y < 640 for p in placed)


def test_ruby_rules_prefer_the_line_and_the_longer_base():
    rules = [["空", "そら"], ["大空", "おおぞら"], ["空", "くう", 2]]
    assert song_typeset.ruby_marks("大空と空", rules, 1) == ((0, 2, "おおぞら"), (3, 4, "そら"))
    assert song_typeset.ruby_marks("空", rules, 2) == ((0, 1, "くう"),)


def test_ruby_rules_that_fit_no_line_are_named_and_letters_stay_whole():
    rules = [["空", "そら"], ["空", "くう", 2], ["海", "うみ"]]
    assert song_typeset.unused_rules(["大空", "声"], rules) == rules[1:]
    assert song_typeset.ruby_marks("か\u3099か", [["か", "k"]], 1) == ((2, 3, "k"),)      # 「が」の濁点だけを残さない


def test_ruby_is_above_and_moves_with_its_base():
    pixels, placed = arrange("Paper moon", rules=[["moon", "lu"]], ruby=True)
    base = [p for p in placed if p.scale == 1]
    small = [p for p in placed if p.scale < 1]
    assert [p.char for p in small] == ["l", "u"] and {p.index for p in small} == {5}
    assert max(p.y for p in small) < min(p.y for p in base) - .4 * pixels
    assert base[5].x - pixels < np.mean([p.x for p in small]) < base[8].x + pixels
    with pytest.raises(PipelineError, match="長すぎます"):
        arrange("a moon", rules=[["a", "much longer reading"]], ruby=True)


def test_vertical_columns_go_right_to_left_and_turn_words():
    _, placed = arrange("a12 bc!? d", vertical="right")
    assert [p.char for p in placed] == ["a", "1", "2", "b", "c", "!?", "d"]      # a12 は欧文の語
    assert [p.angle for p in placed] == [-90, -90, -90, -90, -90, 0, 0]
    assert [p.y for p in placed] == sorted(p.y for p in placed)
    pixels, two = arrange("one two three four five six seven", vertical="center")
    columns = [round(p.x / pixels) for p in two]
    assert columns[0] > columns[-1]


@pytest.mark.skipif(JAPANESE is None, reason="日本語の書体が無い")
def test_vertical_punctuation_with_a_real_font():
    font = ImageFont.truetype(str(JAPANESE), song_typeset.EM)
    pixels, placed = arrange("「声ー」、っ", font=font, vertical="right")
    at = {p.char: p for p in placed}
    column = at["声"].x
    assert {c for c, p in at.items() if p.angle} == {"「", "ー", "」"}
    assert at["、"].x > column + .2 * pixels and at["っ"].x > column
    assert at["「"].y > at["声"].y - pixels      # 始め括弧は次の字の側に寄る


def test_letter_times_follow_the_words():
    words = [{"text": "ab ", "start_s": 1.0, "end_s": 2.0}, {"text": "cd", "start_s": 3.0}]
    assert song_typeset.letter_spans("ab cd", words, 0, 4, {}) == [(1, 1.5), (1.5, 2), (3, 3.5), (3.5, 4)]
    with pytest.raises(PipelineError, match="歌詞と違います"):
        song_typeset.letter_spans("ab", [{"text": "x", "start_s": 0}], 0, 1, {})


def test_a_word_without_a_length_is_drawn():
    options = {"words": True}
    row = {**line("ab"), "words": [{"text": "a", "start_s": .5, "end_s": .5}, {"text": "b", "start_s": .5, "end_s": .9}]}
    sample = song_frames._set_line(row, ImageFont.load_default(size=192), (640, 360), 12, "still", "lower", None, options)
    assert [(glyph.index, color == song_frames.ACCENT) for glyph, color, _ in sample(.25)] == [(0, False), (1, False)]
    assert [(glyph.index, color == song_frames.ACCENT) for glyph, color, sung in sample(.6) if sung == 1] == [(0, True), (1, False)]


def test_a_word_without_length_changes_colour_at_once(tmp_path):
    words = [{"text": "one ", "start_s": .5, "end_s": .5}, {"text": "two", "start_s": .5, "end_s": 1}]
    props = {"width": 320, "height": 180, "fps": 12, "duration_frames": 18, "lines": [
        line("one two", start_frame=0, end_frame=18, words=words)]}
    draw, _ = song_frames.compose(props, motion="still")
    draw(tmp_path / "f")
    warm = [(lambda f: ((f[..., 3] > 200) & (f[..., 0] - f[..., 2] > 60)).any(0).sum())(
        np.asarray(Image.open(tmp_path / f"f/{i:06d}.png")).astype(int)) for i in (3, 7, 13)]
    assert warm[0] == 0 < warm[1] < warm[2]


@pytest.mark.parametrize("letter", ["e\u0301", "か\u3099", "は\u309a", "ｶﾞ", "葛\U000e0100", "❤\ufe0f", "👩\u200d👧", "👍🏽", "🇯🇵"])
def test_long_rows_break_only_between_visible_letters(letter):
    font = ImageFont.load_default(size=song_typeset.EM)
    for text in (letter * 24, f"あ{letter}" * 12, f"{letter} " * 14 + letter):
        rows = song_frames._break(text, len, 4, splits=song_frames._seams(text))
        assert len(rows) == 2 and all(set(typesetting.graphemes(row)) <= set(typesetting.graphemes(text)) for row in rows)
        _, centers = song_frames._arrange(line(text), font, (720, 1280), "lower")
        assert len(centers) == len(song_typeset.units(text, {})) and len({round(y) for _, y in centers}) >= 2


def test_combining_marks_stay_on_their_letter():
    _, placed = song_frames._arrange(line("e\u0301a"), ImageFont.load_default(size=192), (640, 360), "lower")
    assert len(placed) == 2


def test_karaoke_ruby_harmony_and_revision(tmp_path, capsys):
    pytest.importorskip("cv2")
    audio, image, _ = fixtures(tmp_path)
    lyrics, second, ruby = tmp_path / "words.lrc", tmp_path / "second.lrc", tmp_path / "ruby.json"
    lyrics.write_text(LRC, encoding="utf-8")
    second.write_text("[00:00.60]ooh\n[00:01.90]\n", encoding="utf-8")
    atomic_json(ruby, [["moon", "lu"]])
    args = ["--audio", audio, "--image", image, "--size", "320x180", "--fps", 12, "--motion", "still"]
    first = tmp_path / "first"
    reply = invoke(capsys, first, *args, "--lyrics", lyrics, "--karaoke", "--ruby", ruby, "--harmony-lyrics", second)
    assert reply["ok"], reply["error"]["message"]
    result = reply["result"]
    assert "notes" not in result["timing"] and "notes" not in result["harmony"]
    assert result["technical_pass"] and result["harmony"]["lines"] == 1 and result["settings"]["karaoke"]
    frames = [np.asarray(Image.open(first / f"frames/{i:06d}.png")).astype(int) for i in (4, 10, 16)]
    warm = [((f[..., 3] > 200) & (f[..., 0] - f[..., 2] > 60)).any(0) for f in frames]
    assert not warm[0][160:].any() and warm[1].sum() < warm[2].sum()      # 歌い終わった所から色が付く
    overlap = np.asarray(Image.open(first / "harmony-frames/000010.png"))
    assert overlap[:90, :, 3].any() and not overlap[90:, :, 3].any() and frames[1][90:, :, 3].any()

    again = tmp_path / "again"
    timings = read_json(first / "timings.json")
    timings["lyrics"][0].update(start_s=.4)
    atomic_json(tmp_path / "edited.json", timings)
    reply = invoke(capsys, again, "--from", first, "--lyrics", tmp_path / "edited.json")
    assert reply["ok"], reply["error"]["message"]
    assert reply["result"]["settings"] == result["settings"]
    words = read_json(again / "word-times.json")
    assert words[0]["words"][0]["start_s"] == pytest.approx(.4) and words[1]["words"][0]["start_s"] == pytest.approx(1.6)

    plain = tmp_path / "plain"
    assert not invoke(capsys, plain, *args, "--lyrics", tmp_path / "edited.json", "--karaoke")["ok"]


def test_plain_settings_are_recorded_as_before(tmp_path, capsys):
    pytest.importorskip("cv2")
    audio, image, text = fixtures(tmp_path)
    reply = invoke(capsys, tmp_path / "p", "--audio", audio, "--image", image, "--lyrics", text, "--size", "320x180", "--fps", 12)
    assert set(reply["result"]["settings"]) == {"motion", "anchor", "bpm", "custom_font_sha256"}
    assert "harmony" not in reply["result"]
    with wave.open(str(audio)) as sound:
        assert sound.getnframes()
