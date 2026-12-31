"""言葉の切り替え。既定の日本語は変えず、訳は原文と一対一で、記録と JSON の応答は言葉によらない。"""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import pytest

from mv_pipeline import cli, i18n, page
from mv_pipeline.cli_help import OVERVIEW, OVERVIEW_EN

SRC = Path(cli.__file__).parent
CATALOG = json.loads((SRC / "i18n_en.json").read_text(encoding="utf-8"))
JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龥]")
PAGES = ("cue_editor", "song_review", "workbench")


@pytest.fixture()
def english(monkeypatch):
    monkeypatch.setenv(i18n.LANG_ENV, "en")


@pytest.mark.parametrize(("value", "expected"), [(None, "ja"), ("", "ja"), ("ja", "ja"), ("fr", "ja"), ("english", "ja"), ("en", "en"), ("EN_US.UTF-8", "en")])
def test_japanese_unless_english_is_asked_for(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(i18n.LANG_ENV, raising=False)
    else:
        monkeypatch.setenv(i18n.LANG_ENV, value)
    assert i18n.language() == expected
    assert i18n.t("版 {number} がありません", number=3) == ("There is no version 3" if expected == "en" else "版 3 がありません")


# 途中で枝分かれする所や変数に入れた語から組む文。test_composed_messages が、組んだ形で確かめる
COMPOSED = {
    "処理は完了していません。 下のボタンは前回の結果を開きます。", "{name}を書き出しました    {size}    {lines} 行    拍の照合なし",
    "{step}/5  {action}    {count} コマ", "{step}/5  {action}    {count} 枚",
    "別の処理がこのプロジェクトを使用中です。終了を待ってからもう一度実行してください。",
    "別の処理が {name} へ保存中です。終了を待ってからもう一度実行してください。",
}


def templates():
    """プログラムの中の文。埋め込む所は {} にする。"""
    found = set()
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.JoinedStr):
                found.add("".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                found.add(node.value)
    return found


def test_every_translation_has_a_source_and_the_same_blanks():
    text = "\n".join(templates())
    unused = []
    for source, target in CATALOG["text"].items():
        assert JAPANESE.search(source) or "{" in source, source
        assert not JAPANESE.search(target), target
        blanks = re.findall(r"\{(\w+)\}", source)
        assert set(re.findall(r"\{(\w+)\}", target)) == set(blanks), source
        parts = [re.escape(part) for part in re.split(r"\{\w+\}", source)]
        # 1 つの {名前} が、続いた 2 つの埋め込みや、別に組む文を受けることもある
        if not re.search(r".*?".join(parts), text):
            unused.append(source)
    assert set(unused) == COMPOSED


def test_composed_messages(english):
    from mv_pipeline import locks
    from mv_pipeline.start import describe_progress

    assert i18n.message(describe_progress("[lyrics] 3/9 コマ")[1]) == "2/5  Drawing lyrics    3/9 frames"
    assert i18n.message(describe_progress("[stills] 1/3 枚")[1]) == "1/5  Preparing images    1/3 images"
    assert i18n.message("処理は完了していません。 下のボタンは前回の結果を開きます。").startswith("The job did not finish.")
    for note in ("    拍の照合なし", ""):
        assert i18n.message(f"試写版を書き出しました    640 × 360    8 行{note}").startswith("Rendered: preview    640 × 360    8 lines")
    text = i18n.message(locks._message("別の処理が 出力 へ保存中です。", None, None))
    assert text == "Another process is saving to 出力. Wait for it to finish and run this again."


@pytest.mark.parametrize("name", PAGES)
def test_pages_have_no_japanese_left_and_no_dead_entries(english, name):
    sources = page.script(name) + (page.HERE / f"{name}.html").read_text(encoding="utf-8")
    dead = [text for text in CATALOG["pages"][name] if text not in sources]
    assert not dead
    built = page.build(name, {"text": "歌詞はそのまま"})
    assert "\\u6b4c" in built and not JAPANESE.search(built)
    # 文の中の引用符や改行は、スクリプトを壊す
    for text in {**CATALOG["pages"]["common"], **CATALOG["pages"][name]}.values():
        assert not re.search(r"[\"`\\\n]|\$\{", text)


def test_default_pages_are_untouched(monkeypatch):
    monkeypatch.delenv(i18n.LANG_ENV, raising=False)
    built = page.build("cue_editor", {})
    assert "発音と文字を合わせる" in built and "Align sounds" not in built


def test_messages_are_replaced_only_as_a_whole(english):
    assert i18n.message("前の試写") == "Previous"
    assert i18n.message("前の試写 と利用者の文") == "前の試写 と利用者の文"
    assert i18n.message("2/5  背景と音源の長さを確認") == "2/5  Checking the lengths of the background and audio"
    assert i18n.message("画面\n前の試写") == "画面\nPrevious"
    assert i18n.message("見つかりません: 0/歌詞/a.wav") == "Not found: 0/歌詞/a.wav"
    assert i18n.message("") == ""


def test_english_help_lists_the_same_commands(english):
    def names(text):
        return [line.split()[0] for line in text.splitlines() if line.startswith("  ") and line[2].islower() and line[2:].split("  ")[0].strip()]
    assert names(OVERVIEW_EN)[2:] == names(OVERVIEW)
    assert all(len(line) <= 80 for line in OVERVIEW_EN.splitlines()) and not JAPANESE.search(OVERVIEW_EN)
    parser = cli.parser()
    assert parser.format_help().count("Make a preview") == 1
    commands, = (a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert "hide progress" in commands.choices["cue-movie"].format_help()


def test_errors_are_translated_but_records_are_not(english, tmp_path, capsys):
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    argv = ["cue-editor", str(tmp_path / "bad.json"), "--out", str(tmp_path / "out")]
    assert cli.main(argv) == 1
    assert "Error: Check the JSON in bad.json (line 1, column 2" in capsys.readouterr().err
    assert cli.main(["--response-json", *argv]) == 1
    assert "書き方を確認" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_a_missing_part_points_to_the_feature_list(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(i18n.LANG_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert cli.main(["song", str(tmp_path / "out"), "--demo", "--size", "256x144", "--quiet"]) == 1
    lines = capsys.readouterr().err.splitlines()
    assert "opencv-python-headless が必要です" in lines[-2] and lines[-1].endswith("orpheus-mv features")
    assert cli.main(["cue-editor", str(tmp_path / "none.json"), "--out", str(tmp_path / "out")]) == 1
    assert "features" not in capsys.readouterr().err
