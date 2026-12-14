"""First-use questions must lead to an actionable starter without stealing other demos."""
import pytest

from orpheus_catalog.capability_catalog import build_catalog, search_catalog


@pytest.fixture(scope="module")
def catalog():
    return build_catalog(runtime=False)


@pytest.mark.parametrize("query, expected", [
    ("初回にWindowsの起動画面でデモを試す", "mv.song"),
    ("パソコンでMVを始める", "mv.song"),
    ("初めてWindowsの画面で動画を作る、音楽と歌詞のデモを試す", "mv.song"),
    ("制作画面を開く", "mv.song"),
    ("コマンドを使わずにMVを作りたい", "mv.song"),
    ("歌詞MVのデモを見たい", "mv.song"),
    ("歌詞付きMVのデモ", "mv.song"),
    ("歌詞 MV のデモ", "mv.song"),
    ("歌詞付き MV のデモを見たい", "mv.song"),
    ("歌詞つきMVのデモを作りたい", "mv.song"),
    ("歌詞MVの下書き", "workflow.lyric_mv_draft"),
    ("動画作成のGUI", "mv.song"),
    ("スターターを起動する", "mv.song"),
    ("Orpheusの起動画面", "mv.song"),
    ("Orpheusを初めて使う", "mv.song"),
    ("Start-Orpheus.cmd", "mv.song"),
    ("orpheus-start", "mv.song"),
    ("MVのデモを試したい", "mv.song"),
    ("Windowsで歌詞動画", "mv.song"),
    ("GUIで歌詞動画を作る", "mv.song"),
    ("素材がなくてもMVを試せる？", "mv.song"),
    ("画面でファイルを選びたい", "mv.song"),
    ("12秒のデモ", "mv.song"),
    ("FXのデモを試す", "mv.fx.demo"),
    ("fx demo", "mv.fx.demo"),
    ("fxのデモ", "mv.fx.demo"),
    ("ダンスのデモを試す", "mv.dance.demo"),
    ("dance demo", "mv.dance.demo"),
    ("mv.dance.demo", "mv.dance.demo"),
    ("検品のデモを試す", "mv.inspect.demo"),
    ("inspect demo", "mv.inspect.demo"),
    ("gateのデモ", "mv.gate.demo"),
    ("gate demo", "mv.gate.demo"),
    ("3Dレシピの実行前確認", "model3d.plan"),
])
def test_first_run_and_named_demos(catalog, query, expected):
    hit, = search_catalog(catalog, query, limit=1)["results"]
    item = hit["item"]
    assert item["id"] == expected
    if expected == "mv.song":
        assert "orpheus-start" in item["summary"] and "--demo" in item["summary"]
        assert item["entrypoint"]["docs"] == "docs/song.md"


@pytest.mark.parametrize("query", [
    "3Dのデモを試す", "パソコンの時計", "Windowsの時計", "パソコンを買う", "スタートアップ企業", "GUIで写真を整理する",
])
def test_shared_words_alone_do_not_lead_to_a_song_project(catalog, query):
    hits = search_catalog(catalog, query, limit=1)["results"]
    assert not hits or hits[0]["item"]["id"] != "mv.song"
