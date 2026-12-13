"""Regression examples curated while developing Japanese catalog hints.

The examples cover specific actions, not whether a beginner can finish an MV.
"""
import pytest

from orpheus_catalog.capability_catalog import build_catalog, get_item, search_catalog


@pytest.fixture(scope="module")
def catalog():
    return build_catalog(runtime=False)


@pytest.mark.parametrize("query, candidates", [
    ("作画の受け渡しを確認する", "mv.handoff.check"),
    ("MV制作のワークフローを確認する", "mv.workflow.check"),
    ("演出の静止画や歌詞とクリップを描く", "mv.fx.stills mv.fx.render mv.overlay"),
    ("音源の拍の格子と低音の抜けを調べる", "mv.audio.grid mv.audio.lows"),
    ("複数のマスクを作って切り抜く", "mv.fx.masks"),
    ("動画の手ぶれを補正して色を合わせる", "mv.fx.clips"),
    ("動画のシーンを時刻でつなぐ", "mv.fx.timeline.new mv.fx.timeline"),
    ("画像の変更が指定した範囲だけか確認したい", "mv.handoff.check"),
    ("制作の手順を計画したい", "mv.workflow.plan"),
    ("未完了の工程を知りたい", "mv.workflow.check"),
    ("低音が抜ける場所を探す", "mv.audio.lows"),
    ("ドラムの強い打音を見つける", "mv.audio.hits"),
    ("テンポに合わせて拍を推定する", "mv.audio.grid"),
    ("強い音に合わせてライトを点滅させる", "mv.audio.keys"),
    ("ベースの強さをフレームごとに取得する", "mv.audio.features"),
    ("音楽が終わる位置を知りたい", "mv.audio.end"),
    ("背景を切り抜くマスクを作成したい", "mv.fx.masks"),
    ("生成動画の手ブレ補正", "mv.fx.clips"),
    ("複数のカットをつなぎたい", "mv.fx.timeline mv.fx.timeline.new"),
    ("ショットの切替時刻と拍の関係を確認する", "mv.fx.timeline.plan"),
    ("静止画で照明の違いを比べる", "mv.fx.stills"),
    ("背景に歌詞を合成したい", "mv.overlay workflow.lyric_mv_fx"),
    ("書き出し途中のエラーを調べる", "mv.status"),
    ("修正された絵のはみ出しをチェック", "mv.handoff.check"),
    ("差分がマスクの外に出ていないか見たい", "mv.handoff.check"),
    ("新曲で何から手をつけるか", "mv.workflow.plan mv.song"),
    ("どの段階まで作業が済んだか調べたい", "mv.workflow.check mv.status"),
    ("編集作業の残り工程を表示", "mv.workflow.check"),
    ("ビートと小節の位置がほしい", "mv.audio.grid"),
    ("一定のBPMを求めたい", "mv.audio.grid"),
    ("バスドラのタイミング抽出", "mv.audio.hits"),
    ("曲に合わせて明かりを変えたい", "mv.audio.keys"),
    ("低域が消える区間", "mv.audio.lows"),
    ("無音のしっぽの長さ", "mv.audio.end"),
    ("音量の推移を出したい", "mv.audio.features"),
    ("被写体用の白黒マスクを用意", "mv.fx.masks"),
    ("生成したクリップの揺れを消す", "mv.fx.clips"),
    ("映像の色調を元画像へ寄せたい", "mv.fx.clips"),
    ("ショットの一覧をつくりたい", "mv.fx.timeline.plan mv.fx.stills"),
    ("フェードで何場面か接続", "mv.fx.timeline mv.fx.timeline.new"),
    ("Aメロとサビの間に暗転を入れたい", "mv.fx.timeline mv.fx.timeline.new"),
    ("4パターンの結果を見比べたい", "mv.fx.compare mv.fx.stills mv.fx.render"),
    ("作業を続きからやり直す", "mv.resume"),
    ("透過PNGに書いた字を動画に載せる", "mv.overlay"),
    ("動画と歌詞を合わせて出力", "mv.overlay mv.song workflow.lyric_mv_fx"),
    ("音に合わせて踊らせる", "workflow.dance_edit mv.dance"),
    ("BGMを重ねる", "mv.deliver mv.deliver.join"),
    ("画像を受け取る", "mv.handoff.take mv.handoff"),
    ("動画素材の手振れと色味を直したい", "mv.fx.clips"),
    ("マスクを作りたい", "mv.fx.masks"),
    ("イラストを直してもらったので元の絵と比較", "mv.handoff.check"),
    ("作業に抜けがないかチェック", "mv.workflow.check"),
    ("工程をスキップして理由も残す", "mv.workflow.omit"),
    ("拍の位置を割り出す", "mv.audio.grid"),
    ("曲のBPMを知りたい", "mv.audio.grid"),
    ("低音の弱い部分はどこ", "mv.audio.lows"),
    ("打音の強さをライトの明るさに反映", "mv.audio.keys mv.audio.hits"),
    ("曲が終わったあとの静かな秒数", "mv.audio.end"),
    ("時刻を指定してショットを配置する", "mv.fx.timeline.new mv.fx.timeline.plan"),
    ("ショット間のクロスフェード", "mv.fx.timeline"),
    ("効果をかける前後の動画を比較したい", "mv.fx.compare"),
    ("動画の上に透過の連番を乗せる", "mv.overlay"),
    ("別の人に直してもらった画像を取り込む", "mv.handoff.take"),
    ("映像と音声を結合して一本化したい", "mv.deliver.join"),
    ("中断した作業を再開", "mv.resume"),
    ("ダンス編集の計画を立てる", "mv.workflow.plan workflow.dance_edit mv.dance.plan"),
    ("MVのプロジェクトが失敗した所を確認する", "mv.status mv.workflow.check"),
])
def test_named_production_goal_ranks_a_matching_tool_first(catalog, query, candidates):
    best, = search_catalog(catalog, query, limit=1)["results"]
    assert best["item"]["id"] in candidates.split()


@pytest.mark.parametrize("query, candidates", [
    ("ワークフローで必要な素材を洗い出す", "mv.workflow.plan mv.workflow.prepare"),
    ("低音と高音の変化をグラフにしたい", "mv.audio.features"),
])
def test_compound_goals_can_also_find_the_target_in_a_shortlist(catalog, query, candidates):
    ids = {hit["item"]["id"] for hit in search_catalog(catalog, query, limit=3)["results"]}
    assert ids.intersection(candidates.split())


def test_audio_and_video_aliases_do_not_match_only_on_a_verb(catalog):
    for query in ("時計の時間を合わせる", "電車に合わせて起こす", "書類を直す"):
        assert search_catalog(catalog, query, limit=3)["results"] == []


def test_specific_hints_retain_the_command_and_its_requirements(catalog):
    item = get_item(catalog, "mv.audio.grid")
    assert item["entrypoint"]["argv"] == ["mv", "audio", "grid"]
    assert "推定" in item["summary"]
    assert item["entrypoint"]["docs"] == "docs/audio.md"
    for key in ("mv.status", "mv.resume"):
        assert get_item(catalog, key)["entrypoint"]["docs"] == "docs/runbook.md"
