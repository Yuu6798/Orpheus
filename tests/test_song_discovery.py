"""Choose the operation the editor needs, keeping explicit IDs and workflow routes intact."""
import pytest

from orpheus_catalog.capability_catalog import build_catalog, search_catalog


@pytest.fixture(scope="module")
def catalog():
    return build_catalog(runtime=False)


@pytest.mark.parametrize("query, target", [
    ("歌詞のタイミングを直す", "mv.song"),
    ("歌詞の時刻を合わせたい", "mv.song"),
    ("試写を修正", "mv.song"),
    ("タップで歌い出しを記録", "mv.song"),
    ("タップ入力", "mv.song"),
    ("テキストの歌詞を曲に合わせる", "mv.song"),
    ("歌詞表示を1コマずらす", "mv.song"),
    ("LRCから試写を作りたい", "mv.song"),
    ("歌詞の開始を直す", "mv.song"),
    ("自分の曲でMV", "mv.song"),
    ("歌詞の表示時間を編集", "mv.song"),
    ("歌詞のずれを調整", "mv.song"),
    ("リップシンク", "mv.lipsync"),
    ("口パク", "mv.lipsync"),
    ("歌声に合わせて口を動かす", "mv.lipsync"),
    ("動く顔に口を追従", "mv.lipsync"),
    ("母音で口の形を変える", "mv.lipsync"),
    ("lip sync", "mv.lipsync"),
    ("リリックモーション", "mv.lyric-motion"),
    ("歌詞を一文字ずつ動かす", "mv.lyric-motion"),
    ("歌詞を縦書きにする", "mv.lyric-motion"),
    ("文字と顔の重なり", "mv.lyric-motion"),
    ("キネティックタイポグラフィ", "mv.lyric-motion"),
    ("文字の動き", "mv.lyric-motion"),
    ("リップシンクの下書き", "mv.mora-draft"),
    ("モーラ変換", "mv.mora-draft"),
    ("発音時刻の補正", "mv.mora-draft"),
    ("読み仮名", "mv.mora-draft"),
    ("歌詞の読みをモーラに分ける", "mv.mora-draft"),
    ("口パクの下書き", "mv.mora-draft"),
])
def test_search_song_editing_tasks(catalog, query, target):
    choices = search_catalog(catalog, query, limit=3)["results"]
    assert choices[0]["item"]["id"] == target


@pytest.mark.parametrize("query", ["書類を直す", "鉄道の時刻を直す", "全身のストレッチを直す"])
def test_action_alone_does_not_recommend_an_eye_or_lyrics_workflow(catalog, query):
    results = search_catalog(catalog, query, limit=3)["results"]
    assert not {"mv.song", "workflow.eye_rebuild"} & {row["item"]["id"] for row in results}


def test_exact_alias_beats_substring_without_overriding_an_explicit_id():
    def item(key, alias):
        return {"id": key, "aliases": [alias], "kind": "command"}

    catalog = {"workflows": [], "capabilities": [
        item("mv.foo", "メロディー"), item("mv.bar", "メロディーの下書き"), item("mv.other", "mv.foo")]}
    expected = {"メロディー": "mv.foo", "メロディーの下書きを作りたい": "mv.bar", "mv.foo": "mv.foo"}
    for q, target in expected.items():
        assert search_catalog(catalog, q, limit=1)["results"][0]["item"]["id"] == target
