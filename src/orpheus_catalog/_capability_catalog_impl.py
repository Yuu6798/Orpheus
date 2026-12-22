"""AIがOrpheusの道具を目的から逆引きするための機械可読カタログ。"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import re
import unicodedata
from collections import Counter
from importlib import util as importlib_util
from pathlib import Path
from typing import Any, TypedDict

from .capability_workflows import WORKFLOWS
from .maturity import VALID_MATURITY, MaturityAssessmentError, apply_assessments

CATALOG_SCHEMA = "orpheus-capability-catalog/0.7"
SEARCH_SCHEMA = "orpheus-capability-search/0.5"
VALID_PARAMETER_STATUS = {"schema", "cli", "docs", "undocumented"}
VALID_COMPONENT_STATES = {"available", "missing", "broken"}
VALID_EFFECT_MODES = {"never", "opt-in", "always", "recipe-defined", "environment-dependent", "unknown"}
EXTRA_IMPORTS = {"analysis": "librosa", "fx": "cv2"}
MACHINE_READABLE_PARAMETER_STATUS = {"schema", "cli"}
TOOL_RESOLUTION = {
    "ffmpeg": {"resolution": "override-or-bundled-or-path", "environment": "ORPHEUS_FFMPEG",
               "required_on_path": False, "bundled_by": "imageio-ffmpeg"},
    "ffprobe": {"resolution": "optional-override", "environment": "ORPHEUS_FFPROBE", "required_on_path": False, "required": False},
    "node": {"resolution": "env-or-path", "environment": "ORPHEUS_NODE", "required_on_path": False},
    "remotion": {"resolution": "project-dependency", "required_on_path": False},
    "remotion-ffmpeg": {"resolution": "project-dependency", "required_on_path": False, "bundled_by": "remotion"},
    "browser": {"resolution": "env-or-managed-download", "environment": "ORPHEUS_BROWSER",
                "required_on_path": False, "network_on_first_use": True},
    "loopback": {"resolution": "local-bind-and-connect", "required_on_path": False},
    "blender": {"resolution": "configured-path", "parameter": "blender", "context_tool": "blender", "required_on_path": False},
    "configured-adapter": {"resolution": "configured-argv", "required_on_path": False},
    "configured-renderer": {"resolution": "configured-argv", "required_on_path": False},
    "configured-process": {"resolution": "configured-argv", "required_on_path": False},
    "optional-vlm-adapter": {"resolution": "configured-argv", "required_on_path": False, "required": False},
    "recipe-defined": {"resolution": "recipe-defined", "required_on_path": None},
}



class CatalogError(ValueError):
    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details


MV_OVERRIDES = {
    "story": {"domain": "2d", "maturity": "experimental", "docs": "docs/story.md",
              "aliases": ["世界観台帳", "制作資産管理", "時期別の人物設定", "絵コンテ", "演出意図", "自動カット割り"]},
    "archive": {"domain": "2d", "maturity": "experimental", "docs": "docs/archive.md",
                "aliases": ["作業フォルダーの自動整理", "Google Drive", "Googleドライブへ退避", "空き容量", "バックアップと復元"]},
    "song-history": {"domain": "2d", "maturity": "experimental", "docs": "docs/song-history.md",
                     "aliases": ["試写をまとめて保管", "編集履歴を復元", "試写のバックアップ", "重複ファイルをまとめる",
                                 "試写の履歴を保管", "制作フォルダーを復元", "試写の保管容量", "song archive"]},
    "song": {"domain": "2d", "maturity": "experimental", "docs": "docs/song.md",
             "aliases": ["音源と画像から歌詞MV", "自分の曲でMV", "LRC", "歌詞付きの試写", "歌詞動画を一度で作る", "lyric video",
                         "試写", "タップ入力", "歌い出し", "歌詞のタイミング", "歌詞の時刻", "歌詞表示", "歌詞の開始",
                         "歌詞を編集", "歌詞のずれ", "歌詞を曲に合わせる", "時刻表を保存", "テキストの歌詞", "歌詞の表示時間",
                         "時刻のない歌詞", "歌詞と音のズレ", "歌詞と曲を合わせる", "歌詞の編集", "歌詞のプレビュー", "歌詞の出る時間",
                         "orpheus-start", "Start-Orpheus.cmd", "起動画面", "制作画面",
                         "Orpheusを初めて使う", "12秒のデモ", "画面でファイルを選ぶ", "パソコンでMVを始める",
                         "GUIで歌詞動画", "動画作成のGUI", "スターターを起動", "コマンドを使わずにMV",
                         "歌詞のデモ", "歌詞MVのデモ", "歌詞付きMVのデモ", "歌詞つきMVのデモ",
                         "歌詞付き MV のデモ", "歌詞つき MV のデモ", "MVのデモ", "MV のデモ",
                         "素材がなくてもMV", "画面で動画を作る", "MVのデモ動画",
                         "Windowsで歌詞動画を作りたい", "初めて歌詞動画", "歌詞動画のデモ", "MVの作成画面",
                         "曲と静止画を選ぶ", "素材を用意せずにMV", "画面を開いて曲を選ぶ", "手元の素材で作る"]},
    "mora-draft": {"domain": "audio", "maturity": "experimental", "docs": "docs/mora-draft.md",
                   "aliases": ["発音時刻の補正", "音響補正", "モーラ変換", "Suno語タイミング", "リップシンクの下書き", "口パクの下書き", "モーラの下書き",
                               "発音の下書き", "読み仮名", "歌詞の試聴", "読みをモーラに分ける", "歌詞をモーラに分ける"]},
    "cue-movie": {"domain": "2d", "maturity": "experimental", "docs": "docs/cue-movie.md",
                  "aliases": ["発音と文字の試写", "口パクと文字を動画にする", "編集した台本からMP4", "口と歌詞を合成",
                              "cues.edited.jsonを動画にする", "発音と文字を映像にする", "台本の書き出し"]},
    "cue-editor": {"domain": "2d", "maturity": "experimental", "docs": "docs/cue-editor.md",
                   "aliases": ["発音と文字の時刻を別々に直す", "発音と文字を合わせる", "声と文字のタイミング",
                               "モーラの時刻を編集", "発音の境界を動かす", "母音の境界を調整",
                               "口と文字を別々に動かす", "発音と文字を別々に動かす時刻表の編集と保存",
                               "一文字ごとのタイミングを直す", "モーラの試聴", "タイミング編集画面"]},
    "song-clip": {"domain": "2d", "maturity": "experimental", "docs": "docs/song.md",
                  "aliases": ["曲の一部だけ試写", "直した歌詞時刻を短く確かめる", "歌詞の区間だけ描き直す", "短い試写"]},
    "workbench": {"domain": "workflow", "maturity": "experimental", "docs": "docs/workbench.md",
                  "aliases": ["ワークベンチ", "編集と試写をまとめた画面", "編集の自動保存", "編集の版を残す", "画面から命令を動かす",
                              "ブラウザで編集して短く試写"]},
    "features": {"domain": "workflow", "maturity": "experimental", "docs": "docs/distribution.md",
                 "aliases": ["使える機能の一覧", "配布物に入っているもの", "足りない部品を調べる"]},
    "lyric-motion": {"domain": "2d", "maturity": "experimental", "docs": "docs/lyric-motion.md",
                  "aliases": ["リリックモーション", "歌詞を一文字ずつ動かす", "文字別の時刻", "縦書き", "歌詞アニメーション", "キネティックタイポグラフィ",
                              "lyric motion", "文字の動き", "文字を弾ませる", "歌詞を動かす", "歌詞の再配置", "顔を避ける", "文字と顔の重なり",
                              "歌詞の出方", "字幕の出方", "歌詞の入りと消え方"]},
    "lyrics": {"domain": "text", "maturity": "experimental", "docs": "docs/lyrics.md",
               "aliases": ["歌詞の形式の変換", "歌詞JSONの変換", "拡張LRC", "ASS字幕", "カラオケ字幕", "karaoke", "enhanced LRC", "デュエット",
                           "ハモリの歌詞", "別パートの歌詞をまとめる"]},
    "lipsync": {"domain": "2d", "maturity": "experimental", "docs": "docs/lipsync.md",
                  "aliases": ["リップシンク", "歌唱", "口パク", "口形", "発音", "母音", "viseme", "lip sync", "歌声に合わせて口を動かす",
                              "動く顔に口を追従", "口の位置", "mouth track", "口の絵を差し替える", "口のスプライト"]},
    "mouth-track": {"domain": "2d", "maturity": "experimental", "docs": "docs/lipsync.md",
                    "aliases": ["口の位置を追う", "口の追跡", "動画の口の座標", "口の印を追う", "mouth tracking"]},
    "rebase-storyboard": {"domain": "2d", "maturity": "experimental", "docs": "docs/runbook.md",
                          "aliases": ["絵コンテの付け替え", "歌詞を直したら絵コンテが使えない", "analysis_sha256 の更新", "絵コンテのハッシュ更新",
                                      "歌詞の変更を絵コンテに反映"]},
    "workflow": {"domain": "workflow", "maturity": "stable", "docs": "docs/workflow.md",
                 "aliases": ["工程計画", "制作計画", "完了確認", "何をすればよい"]},
    "run-adapter": {"domain": "integration", "maturity": "stable", "docs": "docs/adapters.md",
                    "aliases": ["歌詞同期", "音源分離", "外部モデル接続", "Suno語タイミング"]},
    "audio": {"domain": "audio", "maturity": "experimental", "docs": "docs/audio.md",
              "aliases": ["拍解析", "BPM", "強打", "低音", "音ハメ"]},
    "fx": {"domain": "2d", "maturity": "experimental", "docs": "docs/fx.md",
           "aliases": ["一枚絵を動かす", "2.5D", "視差", "局所光", "複数ショット"]},
    "dance": {"domain": "dance", "maturity": "experimental", "docs": "docs/dance.md",
              "aliases": ["ダンス編集", "グリーンバック", "人物を背景に合成", "縦動画"]},
    "gate": {"domain": "quality", "maturity": "experimental", "docs": "docs/gate.md",
             "aliases": ["書き出し前検査", "歌詞時刻検査", "明滅", "同期確認"]},
    "inspect": {"domain": "quality", "maturity": "experimental", "docs": "docs/inspect.md",
                "aliases": ["動画の破綻", "異常検出", "検品", "衣装の崩れ", "動きの不連続"]},
    "handoff": {"domain": "quality", "maturity": "experimental", "docs": "docs/handoff.md",
                "aliases": ["受け渡し画像の検査", "指定範囲外を変えない", "画像修正の確認", "マスク編集", "外部画像生成", "外部動画生成"]},
    "sheet": {"domain": "quality", "maturity": "experimental", "docs": "docs/sheet.md",
              "aliases": ["コンタクトシート", "コマを並べる", "比較画像"]},
    "deliver": {"domain": "delivery", "maturity": "experimental", "docs": "docs/deliver.md",
                "aliases": ["納品", "区間を結合", "音を付ける", "確認用動画", "チェックサム"]},
    "overlay": {"domain": "2d", "maturity": "experimental", "docs": "docs/fx.md",
                "aliases": ["透過連番", "アルファ動画", "歌詞を重ねる", "題字を重ねる"]},
    "export": {"domain": "text", "maturity": "experimental", "docs": "docs/subtitles.md",
               "aliases": ["字幕", "SRT", "WebVTT", "LRC", "書き出し"]},
    "layer": {"domain": "2d", "maturity": "experimental", "docs": "docs/remotion-props.md", "aliases": ["透過レイヤー"]},
}

# まとまりの見出しの別名に足す、命令ごとの別名と入口の資料（目的の言い方から、その命令とレシピを先に引けるように）
MV_COMMAND_OVERRIDES = {
    ("story", "check"): {"aliases": ["演出制限", "演出の制限を確認", "許可外のカメラと効果を確認"]},
    ("story", "plan"): {"aliases": ["配役と参照画像", "配役の固定", "演出の許可範囲", "参照画像の割当"]},
    ("story", "prepare"): {"aliases": ["台本から下書き", "台本から字幕配置見本", "story 初稿"]},
    ("story", "harmony"): {"aliases": ["コード進行", "コード進行の推定", "転回形", "転調", "転調の候補", "セブンスコード", "楽曲構成の名前", "サビの推定"]},
    ("story", "migrate"): {"aliases": ["台帳の形式を変換", "台帳の起動", "台帳を差分で保存"]},
    ("story", "verify"): {"aliases": ["台帳の検証", "台帳の履歴を確認", "台帳の破損を調べる"]},
    ("story", "branch"): {"aliases": ["台帳の分岐", "世界設定の別案"]},
    ("story", "merge"): {"aliases": ["台帳の合流", "3方向マージ", "世界設定の衝突", "古い提案を最新版に合わせる"]},
    ("story", "compile"): {"aliases": ["絵コンテ変換", "絵コンテをタイムラインに変換", "振付の移植", "振付ジョブ", "story to fx"]},
    ("story", "refine"): {"aliases": ["同じ絵の連続静止", "絵コンテの見直し", "演出意図の反映", "歌詞と原画の対応"]},
    ("story", "kanji"): {"aliases": ["漢字変換", "漢字候補", "歌詞の表記揺れ", "同音異義語", "かな漢字変換", "誤変換の検出"]},
    ("story", "apply-kanji"): {"aliases": ["選択した漢字を反映", "歌詞の表記変更を適用"]},
    ("fx", "demo"): {"aliases": ["FXのデモ素材"]},
    ("dance", "demo"): {"aliases": ["ダンスのデモ"]},
    ("gate", "demo"): {"aliases": ["gateのデモ"]},
    ("gate", "detect"): {"aliases": ["外部の顔検出器をつなぐ", "検出結果を顔の枠に変換"]},
    ("gate", "track"): {"aliases": ["枠を追跡", "動画の中の物を追う", "追跡して揺れを測る"]},
    ("gate", "faces"): {"aliases": ["顔の見切れ", "指定した枠が切れる", "背景の顔を残す"]},
    ("gate", "flashes"): {"aliases": ["完成動画の明滅を調べる", "全画面の明滅", "明滅を数える"]},
    ("inspect", "demo"): {"aliases": ["検品のデモ"]},
    ("inspect", "cuts"): {
        "summary": "一定 fps の動画でカット位置と各ショット中央をコマ番号・秒で出します。元の寸法・色タグも確認でき、結果は mv sheet --cuts に渡せます。",
        "aliases": ["動画のカット境界抽出", "ショットの中央コマ", "フレーム差分でカット割りを検出",
                    "カットの位置を出す", "カット位置を調べる", "カット点を検出", "カットの秒数を調べる", "カットが切り替わる",
                    "動画の切り替わり", "シーンの切り替わり", "カットが変わる時刻", "動画の色タグを確認", "色タグを確認", "色空間タグを調べる",
                    "クロスフェードを見つける"],
    },
    ("sheet",): {
        "summary": "動画の各カットの中央や指定時刻のコマを並べます。--cuts auto --guides で座標目盛りも重ねられます。",
        "aliases": ["カットの中央を一覧", "カットの位置を一覧", "動画に座標グリッド", "座標付きで並べる", "座標目盛り", "カットの一覧画像", "動画のピクセル座標"],
    },
    ("workflow", "prepare"): {
        "aliases": ["既存runから設定を補完", "実素材の設定を準備", "不足入力と再開方法", "設定の組立て", "prepare"],
    },
    ("fx", "draft"): {
        "docs": "docs/recipes/lyric-mv-draft.md",
        "aliases": ["mv fx draft", "カット表から下書き", "字幕付きの仮編集", "下書きの字幕の出方", "下書きの歌詞の出方",
                    "カットをまたぐ字幕の位置", "字幕の位置を行ごとに固定", "字幕配置", "字幕配置の比較", "字幕の候補を比較", "字幕の初期配置"],
    },
    ("fx", "draft-copy"): {
        "docs": "docs/recipes/lyric-mv-draft.md",
        "aliases": ["mv fx draft-copy", "試写のコピー", "下書きに確認メモを添える"],
    },
    ("fx", "quick"): {
        "docs": "docs/recipes/one-image.md",
        "aliases": ["一枚の画像から動画", "静止画から動画", "静止画を動画にする", "画像から動画を作る", "1枚の絵を動画にする",
                    "1枚の絵を動かす", "一枚絵の動画", "絵を動かす", "画像を動かす", "寄りから引きの動画"],
    },
    ("inspect", "init"): {
        "aliases": ["自分の動画を検品する", "検品の設定を書く", "inspect.json を作る", "カットを渡して検品する",
                    "設定画と照らして検品する"],
    },
    ("inspect", "repair"): {
        "summary": "検品の修正計画から、部分だけ直した別の動画か dance の設定の写しを作ります。既定は計画の表示だけで、--apply で書きます。",
        "aliases": ["修正計画を実行する", "壊れたコマを差し替える", "壊れたコマを補間する", "重複コマを間引く", "直したコマを動画に戻す"],
    },
    ("archive", "upload"): {"aliases": ["Driveへ直接アップロード", "同期アプリなしで退避", "アップロードを再開"]},
    ("archive", "fetch"): {"aliases": ["Driveからダウンロード", "退避先から取り戻す"]},
    ("archive", "seal"): {"aliases": ["退避を暗号化", "バックアップの暗号化"]},
    ("handoff", "request"): {
        "aliases": ["画像編集の依頼の束", "マスク編集の準備", "ナノバナナ依頼作成", "送らずに束を書く"],
    },
    ("handoff", "run"): {
        "aliases": ["外部画像アダプタ実行", "ナノバナナ接続", "Nano Banana 3", "マスク編集を実行"],
    },
    ("handoff", "unpack"): {
        "aliases": ["レイヤー分解の受け取り", "切り抜きの受け取り", "背景の板を作る", "透過マスクを展開", "深度のカラーマップ"],
    },
    ("handoff", "register"): {
        "summary": "受け取った画像や動画を、assets.json・世界の台帳の入力・fx ショットの設定へ登録します。",
        "aliases": ["生成した画像を登録", "assets.json に足す", "世界の台帳に素材を足す", "fx ショットに深度とマスクを入れる"],
    },
    ("audio", "beats"): {
        "summary": "テンポや拍子が途中で変わる曲の拍を1つずつ追い、拍と小節の頭の時刻を推定します。",
        "aliases": ["テンポが変わる曲", "可変テンポ", "変拍子", "3拍子", "テンポの揺れ", "演奏の拍を追う"],
    },
    ("audio", "compare"): {
        "summary": "推定した拍・打点・区間・歌い出しを、人が付けた正解の時刻と比べ、一致した数とずれを出します。合否は決めません。",
        "aliases": ["正解の時刻と比べる", "推定のずれを測る", "ラベルとの照合"],
    },
    ("audio", "drive"): {
        "summary": "音の特徴量や打点から、どの設定の欄にも使える時刻と値の並びを作ります。",
        "aliases": ["音で動かす値", "音に合わせた動きのキー", "駆動曲線", "オーディオリアクティブ"],
    },
    ("audio", "structure"): {
        "summary": "曲の調・和音・区間の変わり目を推定します。区間にサビなどの名前は付けません。",
        "aliases": ["曲の調", "キーの推定", "和音の推定", "曲の区間", "曲の構成"],
    },
    ("audio", "wav"): {
        "summary": "圧縮音源や動画の音を、PCM の WAV に直します。",
        "aliases": ["WAVに変換", "M4AをWAVに", "MP3をWAVに", "音源の形式を変える"],
    },
    ("audio", "end"): {
        "summary": "音量が基準を超える最後の区間と、その後のデジタル無音の長さを測ります。",
        "aliases": ["音楽が終わる", "曲が終わる", "音の終わり", "末尾の無音", "曲の終端", "無音の長さ", "無音のしっぽ", "末尾の静寂", "曲の終わり",
                    "音が消える位置"],
    },
    ("audio", "features"): {
        "summary": "各コマの低音・中音・高音の強さ、音量、音の立ち上がりを求めます。",
        "aliases": ["低音の強さ", "ベースの強さ", "フレームごとの音量", "周波数帯ごとの音量", "音の特徴量", "音量の推移", "帯域別の音量",
                    "低音と高音の変化", "声の高さの推移", "スペクトルの変化"],
    },
    ("audio", "grid"): {
        "summary": "一定のテンポを仮定し、拍と小節の頭が来る時刻や、実際の音とのずれを推定します。",
        "aliases": ["拍の格子", "ビートグリッド", "拍を推定", "テンポを推定", "小節の頭", "拍のずれ", "ビートと小節", "拍を取る",
                    "BPMを計測", "曲のBPM", "BPMの推定", "一定のBPM", "テンポ解析", "拍の位置", "拍の時刻"],
    },
    ("audio", "hits"): {
        "summary": "強い打音と、音の立ち上がりの時刻や強さを推定します。個別の楽器の識別は行いません。",
        "aliases": ["打音", "強い打音", "アタックの検出", "打点を探す", "バスドラ", "音の立ち上がり"],
    },
    ("audio", "keys"): {
        "summary": "打音に合わせて光の強さを変えるキーを付けた、fx 用のショット設定のコピーを作ります。",
        "aliases": ["打音に合わせて光らせる", "ライトを点滅", "音に合わせてライト", "強打で発光", "照明のキー", "明かりを変える"],
    },
    ("audio", "lows"): {
        "summary": "音が続く中で低音だけが弱くなる区間を探します。拍の格子があると拍単位でも調べられます。",
        "aliases": ["低音の抜け", "低音が抜ける", "ベースが消える", "低音が弱い", "低域が消える", "ベースの抜け", "低音が弱い部分",
                    "低音の弱い所"],
    },
    ("dance", "plan"): {
        "summary": "ダンスの台本を読み、決まった時刻を表にして表示します。",
        "aliases": ["ダンス編集の計画", "ダンスの時刻表"],
    },
    ("dance", "render"): {
        "summary": "ダンスの台本から動画とタイムラインを描画します。切れ目の回転中心は pivot、人物の位置ずらしは clips[].shift で指定します。",
        "aliases": ["踊りの動画", "ダンス動画を作る", "つなぎをずらす", "つなぎずらし", "回転中心", "回転の中心"],
    },
    ("deliver", "join"): {
        "summary": "描画済みの区間を順に連結し、音声を付けた MP4 を作ります。",
        "aliases": ["BGMを付ける", "BGMを重ねる", "映像と音声を結合", "再エンコードせずにつなぐ", "再圧縮せずに結合"],
    },
    ("deliver", "kit"): {
        "summary": "動画・サムネイル・字幕・題名と説明を公開用の一式にまとめ、公開先の決まりと照らします。送信はしません。",
        "aliases": ["YouTubeの公開準備", "公開用にまとめる", "投稿の準備", "サムネイルと概要欄を確認"],
    },
    ("deliver", "kit-check"): {
        "summary": "公開用の一式が、作ったときと同じで、公開先の決まりに合うかをもう一度確かめます。",
        "aliases": ["公開前の最終確認", "投稿前の確認"],
    },
    ("fx", "clips"): {
        "summary": "正しい BT.601 / BT.709 行列の SDR 背景動画は fx timeline で直接読めます。規格を揃える必要がある場合だけ normalize_bt709 で再符号化します。揺れ止め・色合わせも可能です。",
        "aliases": ["色タグを揃える", "色タグをそろえる", "色タグの統一", "色空間タグを統一", "BT709に統一", "fpsを揃える", "normalize_bt709",
                    "クリップの準備", "BT.709に変換", "固定fps", "手ブレ補正", "手ぶれを補正", "動画の色を合わせる", "動画を安定化", "色合わせ", "動画の揺れ",
                    "クリップの揺れ", "映像の色調", "色を元画像に合わせる", "手ぶれ補正", "手振れ補正", "色味を直す"],
    },
    ("fx", "compare"): {
        "summary": "基準の動画と描画済みの 4 通りの演出を一画面に並べた動画を作ります。",
        "aliases": ["4パターンの比較", "演出を見比べる", "基準動画と比較", "動画を比較", "動画の見比べ"],
    },
    ("fx", "encoders"): {
        "summary": "この PC の FFmpeg で、書き出しの形式（HEVC・AV1・ProRes・DNxHR・10 bit・HDR の入れ物・EXR）とハードウェアの符号化が使えるかを、小さな絵を実際に符号化して確かめます。",
        "aliases": ["ハードウェアエンコード", "GPUで書き出し", "NVENC", "AMF", "QuickSync", "ProRes", "10bit", "HDR", "書き出しの形式", "使えるエンコーダー"],
        "docs": "docs/fx-options.md",
    },
    ("fx", "mix"): {
        "summary": "複数の音声を 1 本に混ぜます。音量の折れ線、ほかの音が鳴る間だけ下げるダッキング、EQ、圧縮、響き、LUFS への大きさ合わせができます。",
        "aliases": ["音声ミックス", "音を混ぜる", "複数の音声を重ねる", "ダッキング", "BGMを下げる", "ラウドネス", "LUFS", "音量をそろえる", "音量キーフレーム",
                    "イコライザー", "リミッター"],
        "docs": "docs/fx-options.md",
    },
    ("fx", "masks"): {
        "summary": "アルファ画像や多角形、GrabCut などの指定から切り抜き用のマスクを作ります。",
        "aliases": ["マスクを作る", "マスクを作成", "複数のマスク", "切り抜きマスク", "GrabCut", "白黒マスク"],
    },
    ("fx", "render"): {
        "summary": "1 ショットをカメラ・レイヤー・光の組み合わせで描き、4 通りを比較できます。深度の基準面は pivot、前後移動は dolly で指定します。",
        "aliases": ["演出を描く", "演出の描画", "カメラと光", "演出を比較", "前後移動", "深度の基準面", "カメラを前後に動かす"],
    },
    ("fx", "stills"): {
        "summary": "時刻と演出の組み合わせごとに静止画を並べます。基準動画と比較できます。",
        "aliases": ["演出の静止画", "静止画で比較", "照明の違い", "演出の一覧画像", "ショットの一覧"],
    },
    ("fx", "timeline"): {
        "summary": "複数のショットをカット、クロスフェード、暗転、フラッシュ、焼け抜けでつなぐためのコマンド群です。",
        "aliases": ["カットをつなぐ", "ショットをつなぐ", "シーンのつなぎ", "場面転換", "クロスフェード", "暗転", "焼け抜け"],
    },
    ("fx", "timeline", "new"): {
        "summary": "ショットの設定ファイルと開始時刻からタイムラインを作ります。動画の描画は別の操作です。",
        "aliases": ["時刻でつなぐ", "シーンをつなぐ", "開始時刻で並べる", "タイムラインを作る", "カットをつなぐ", "ショットを配置",
                    "ショットの順番"],
    },
    ("fx", "timeline", "camera3d"): {
        "summary": "同じ静止画を使う複数カットのカメラを、3D の plan.shots で読めるショット表に書き出します。",
        "aliases": ["画像から2Dと3Dの制作工程をつなぐ", "画像から2Dから3D", "2Dのカメラを3Dへ", "カメラ演出を再利用する",
                    "カメラを使い回す", "絵コンテのカメラを3Dに写す", "絵コンテのカメラを3Dに渡す", "3Dのショット表"],
        "docs": "docs/recipes/image-to-stage.md",
    },
    ("fx", "timeline", "plan"): {
        "summary": "ショットと場面転換の時刻や、最も近い拍を表にします。",
        "aliases": ["切替時刻", "切り替えと拍", "ショットの時刻", "場面転換と拍", "ショットの一覧"],
    },
    ("fx", "timeline", "render"): {
        "summary": "タイムラインを描画し動画と検査記録を残します。--start と --duration で区間だけ再描画できます。",
        "aliases": ["タイムラインを描画", "つないだ映像を書き出す", "タイムラインの一部だけ描画", "区間だけ再描画", "部分描画",
                    "背景にして仕上げ直す", "動画の再仕上げ", "動画の一部だけ再描画"],
    },
    ("handoff", "check"): {
        "summary": "受け取った絵を元画像と照らし合わせ、サイズとマスクの外側に変更がないかを確認します。必要なら範囲外を復元できます。",
        "aliases": ["作画の受け渡し", "受け取った絵を検査", "指定範囲外の変更", "画像の変更箇所", "作画の差分", "許可した範囲だけ",
                    "修正された絵", "マスクの外", "はみ出しの検査", "元の絵と比較", "元画像と比較"],
    },
    ("handoff", "take"): {
        "summary": "外部で編集した画像を受け取り、依頼と対応付けて保存します。",
        "aliases": ["外部で作った画像を取り込む", "手作業の編集結果を取り込む", "Geminiアプリ結果の取り込み", "画像を受け取る",
                    "修正画像の受け取り"],
    },
    ("overlay",): {
        "summary": "透過 PNG の連番やアルファ付き動画を背景に重ねます。歌詞や題字に影や光彩も付けられます。",
        "aliases": ["歌詞を合成", "背景に歌詞", "透過PNG", "字を動画に載せる"],
    },
    ("resume",): {
        "summary": "保存済みのプロジェクトで必要な解析・絵コンテ・素材の有無を調べ、前回の設定で描画します。足りないファイルは手動で取り込みます。",
        "aliases": ["制作を再開", "途中から再開", "続きから", "中断した作業"],
    },
    ("status",): {
        "summary": "プロジェクトの job.json を開き、工程ごとの状態や失敗の記録を表示します。",
        "aliases": ["制作の状態", "描画の失敗", "書き出し途中", "エラーの確認", "作業の状態", "作業が済んだか", "失敗した工程",
                    "失敗した箇所"],
    },
    ("workflow", "check"): {
        "summary": "保存された計画と作業記録を照合し、残りの工程や検査に失敗した箇所を示します。",
        "aliases": ["ワークフローを確認", "工程の確認", "未完了の工程", "制作の進捗", "不足している工程", "ワークフローの検査",
                    "残りの工程", "作業の進み具合", "進捗確認", "作業の進捗", "未実施の工程", "作業の完了",
                    "どこまで済んだか", "工程の抜け", "作業の抜け"],
    },
    ("workflow", "omit"): {
        "summary": "意図して省略する工程と理由を記録します。検査の失敗は残ります。",
        "aliases": ["工程を省略", "省略理由の記録"],
    },
    ("workflow", "plan"): {
        "summary": "制作の目的に沿って、必要な入力と実行手順、工程間で渡すファイルを計画に保存します。",
        "aliases": ["制作の手順", "工程の計画", "ワークフローを作る", "制作に必要な工程", "制作を始める", "作業の順番", "何から始める",
                    "制作の流れ", "新曲の制作", "何から手をつける"],
    },
    ("workflow", "restore"): {
        "summary": "省略した工程を再び必須に戻します。",
        "aliases": ["省略を取り消す", "工程を復活"],
    },
}

class _Runtime(TypedDict, total=False):
    external_process: str
    external_process_note: str
    network: str
    network_note: str
    tools: list[str]


class _ModelOverride(TypedDict, total=False):
    aliases: list[str]
    summary: str
    network_mode: str
    network_note: str
    external_process_mode: str
    external_process_note: str
    tools: list[str]
    tool_requirements: list[dict[str, str | bool]]


MV_RUNTIME: dict[tuple[str, ...], _Runtime] = {
    ("story", "refine"): {"network": "never", "external_process": "never"},
    ("story", "migrate"): {"network": "never", "external_process": "never"},
    ("story", "verify"): {"network": "never", "external_process": "never"},
    ("story", "branch"): {"network": "never", "external_process": "never"},
    ("story", "merge"): {"network": "never", "external_process": "never"},
    ("story", "harmony"): {"network": "never", "external_process": "never"},
    ("story", "kanji"): {"network": "never", "external_process": "never",
                         "network_note": "拡張候補を使う場合だけ japanese extra を事前に導入。原稿と辞書は端末で照合する"},
    ("story", "apply-kanji"): {"network": "never", "external_process": "never"},
    ("workflow", "prepare"): {"network": "never", "external_process": "never",
                              "external_process_note": "選択したローカル記録と素材を照合し設定を書く。描画・検品は次の操作として返す"},
    ("init",): {"external_process": "always", "tools": ["ffmpeg"],
                "external_process_note": "音源の正規化と切り出しでFFmpegを起動する"},
    ("render",): {"external_process": "always", "tools": ["node", "remotion", "ffmpeg"]},
    ("preview",): {"external_process": "always", "tools": ["node", "remotion", "browser", "ffmpeg"]},
    ("verify",): {"external_process": "always", "tools": ["ffmpeg"]},
    ("run-adapter",): {
        "network": "recipe-defined", "external_process": "always", "tools": ["configured-adapter"],
        "network_note": "argvで指定した同期器・分離器の実装と設定次第。未キャッシュ重みを取得する実装もあり得る",
        "external_process_note": "ユーザーが確認したargvの外部プログラムを起動する",
    },
    ("workflow", "check"): {"external_process": "opt-in", "tools": ["ffmpeg"],
                            "external_process_note": "gate設定などを渡した場合に検査用プロセスを使う"},
    ("fx", "render"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("fx", "stills"): {"external_process": "opt-in", "tools": ["ffmpeg"],
                        "external_process_note": "参照動画など動画入力を読む場合に使う"},
    ("fx", "compare"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("fx", "clips"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("fx", "encoders"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("fx", "mix"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("fx", "legacy"): {
        "network": "recipe-defined", "external_process": "always", "tools": ["configured-renderer"],
        "network_note": "外部レンダラーの実装と設定次第",
        "external_process_note": "指定した外部レンダラーを起動する",
    },
    ("fx", "timeline", "render"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("fx", "timeline", "camera3d"): {},
    ("fx", "timeline", "new"): {},                 # spec を読んで timeline.json を書くだけ（送信・外部プロセスなし）
    ("fx", "draft-copy"): {},  # Local checksums and copies, no encoder or network.
    ("fx", "draft"): {"external_process": "always", "tools": ["ffmpeg"],
                      "external_process_note": "動画の書き出しと復号に FFmpeg を使う。--sheet-only は静止画の確認のみ"},
    ("fx", "quick"): {"external_process": "opt-in", "tools": ["ffmpeg"],
                      "external_process_note": "--render で動画を書き出すときだけFFmpegを使う（一式と--previewの静止画は使わない）"},
    ("dance", "render"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("dance", "stills"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("dance", "passes"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("dance", "finish"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("inspect", "cuts"): {"external_process": "always", "tools": ["ffmpeg"],
                          "external_process_note": "最初の映像のコマ時刻と画素を FFmpeg で読む"},
    ("inspect", "check"): {
        "network": "opt-in", "external_process": "always", "tools": ["ffmpeg", "optional-vlm-adapter", "optional-segmenter"],
        "network_note": "--vlmか--segmenterと--allow-sendを明示した場合だけ、設定がsends_data=trueの外部プログラムが送信できる",
        "external_process_note": "動画の復号にFFmpegを使い、--vlm・--segmenter指定時はその外部プログラムも起動する",
    },
    ("inspect", "repair"): {
        "network": "opt-in", "external_process": "always", "tools": ["ffmpeg", "optional-repair-program"],
        "network_note": "--programと--allow-sendを明示した場合だけ、設定がsends_data=trueの外部プログラムが送信できる",
        "external_process_note": "--applyで動画の復号と書き出しにFFmpegを使い、--program指定時は外部の補間・生成プログラムも起動する",
    },
    ("inspect", "init"): {"external_process": "always", "tools": ["ffmpeg"],
                          "external_process_note": "動画の大きさ・fps・尺を読むのにFFmpegを使う（静止画は読むだけで起動しない）"},
    ("inspect", "recall"): {},                     # 報告と指摘の JSON を読むだけ（送信・外部プロセスなし）
    ("handoff", "request"): {},                    # 依頼の束とマスク PNG を書くだけ（送信・外部プロセスなし）
    ("handoff", "take"): {"external_process": "opt-in", "tools": ["ffmpeg"],
                          "external_process_note": "動画を取り込むときだけ、大きさと尺を ffprobe で読む"},
    ("handoff", "unpack"): {},                     # layers / cutout の結果を下流素材・確認画像・数値記録へ展開するだけ（送信・外部プロセスなし）
    ("handoff", "register"): {},                   # 束の出力を写して、指定した JSON に登録するだけ（送信・外部プロセスなし）
    ("handoff", "run"): {
        "network": "opt-in", "external_process": "always", "tools": ["configured-adapter"],
        "network_note": "設定が sends_data=true の画像・動画アダプターは --allow-send を明示したときだけ外部へ送信できる",
        "external_process_note": "ユーザーが --adapter で明示した外部アダプターを起動する（同じ依頼の有効な控えがあれば起動しない）",
    },
    ("gate", "flashes"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("gate", "faces"): {"external_process": "opt-in", "tools": ["ffmpeg"],
                        "external_process_note": "動画のショットがあれば、枠を写すために動画を読む"},
    ("gate", "tail"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("gate", "track"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("gate", "detect"): {"external_process": "always", "tools": ["ffmpeg", "configured-adapter"],
                         "external_process_note": "利用者が -- の後に書いた検出器を起動する。検出器が送信するかは利用者が選んだプログラムによる"},
    ("sheet",): {"external_process": "opt-in", "tools": ["ffmpeg"],
                 "external_process_note": "動画入力または並べた動画の出力で使う"},
    ("layer", "render"): {"external_process": "always", "tools": ["node", "remotion", "browser"]},
    ("overlay",): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "join"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "review-copy"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "split"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "kit"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "kit-check"): {"external_process": "always", "tools": ["ffmpeg"]},
}

MODEL3D_OVERRIDES: dict[str, _ModelOverride] = {
    "check.animation": {"aliases": ["動きの検査", "動きの破綻", "姿勢の崩れを調べる"]},
    "motion.resample_keypoints": {"aliases": ["キーポイントのフレームレート", "70点のfps変換", "点列のコマ数をそろえる", "点のフレームレート"]},
    "vrm.motion_rig": {"aliases": ["転写用の骨", "VRMの作業用の骨", "VRMの骨を付け替える", "作業用の骨", "作業用の骨を作る"]},
    "vrm.apply_motion": {"aliases": ["動きを元の骨名に戻す", "VRMに動きを戻す", "モーションを戻す"]},
    "motion.ribbon_bones": {"aliases": ["帯の揺れ", "帯の垂れ", "帯が揺れる"]},
    "motion.edit_keypoints": {"aliases": ["動きの手直し", "動きを手直しする", "関節位置の手直し", "顔の向きを修正", "拳の握り"]},
    "motion.retarget": {"aliases": ["骨の移し替え", "骨に動きを移す", "動きのリターゲット", "頭の基準角", "頭の向きの基準"]},
    "motion.spring_bones": {"aliases": ["髪や袖を揺らす", "髪に揺れをつける", "髪を揺らす", "髪の小動作", "髪が揺れる", "髪の揺れ"]},
    "motion.sleeve_bones": {"aliases": ["袖を動かす", "袖を揺らす", "袖の小動作", "袖口を動かす", "袖の揺れ", "袖口の遅れ"]},
    "render.stage": {"aliases": ["ステージを描く", "ステージ描画", "舞台を描く"]},
    "check.on_screen": {"summary": "指定した骨や点が画面に入るかを舞台の描画前に調べる。",
                        "aliases": ["踊り手の見切れを描く前に調べる", "手足の見切れ", "3Dの画角と余白", "カメラの画面外に出る骨"]},
    "check.eyes": {"summary": "頭候補の目の構造を数値と確認画像で調べる。",
                   "aliases": ["目の構造検査", "白目", "瞳", "まぶた", "目の候補を調べる"]},
    "model.eye_rig": {"summary": "目の骨を眼球中心へ置き、瞳のウェイトを左右の目の骨へ割り当てる。",
                      "aliases": ["目の骨", "瞳のウェイト", "眼球リグ", "視線リグ"], "tools": ["blender"]},
    "model.eye_keys": {"summary": "まばたきを直し、縮瞳・横伸び・つぶれ・見開きの形状キーを追加する。",
                       "aliases": ["まばたき", "縮瞳", "見開き", "目の形状キー"], "tools": ["blender"]},
    "vrm.look_at": {"summary": "VRMの視線を目の骨で動かす設定にし、瞳の滑る量から倍率を作る。",
                    "aliases": ["VRM視線", "look at", "視線設定", "目で追う"], "tools": ["blender"]},
    "render.eye_sheet": {"summary": "目を姿勢×見る向きで描いて並べ、はみ出し・浮き・すき間を目視する。",
                         "aliases": ["目の破綻", "視線の確認", "目を多方向から確認", "白目がはみ出す", "瞳が浮く"], "tools": ["blender"]},
    "external.run": {
        "aliases": ["外部プロセス", "生成器を呼ぶ", "外部リギング", "任意CLI接続"],
        "tools": ["configured-process"], "network_mode": "recipe-defined", "external_process_mode": "always",
        "network_note": "configのargvで指定した外部プログラムの実装と設定次第",
        "external_process_note": "configのargvで指定した外部プログラムを毎回起動する",
    },
}


from functools import lru_cache as _lru_cache  # noqa: E402


@_lru_cache(maxsize=4096)
def _normal_str(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _normal(value: Any) -> str:
    return _normal_str(value if isinstance(value, str) else str(value))


def _json_value(value: Any) -> Any:
    if value is argparse.SUPPRESS:
        return None
    if isinstance(value, Path):
        return str(value)
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _effect(mode: str = "never", note: str | None = None) -> dict[str, Any]:
    if mode not in VALID_EFFECT_MODES:
        raise CatalogError("BAD_EFFECT_MODE", f"実行効果のmodeが不正です: {mode}", mode=mode)
    result: dict[str, Any] = {"mode": mode}
    if note:
        result["note"] = note
    return result


def _tool_requirement(name: str) -> dict[str, Any]:
    detail = copy.deepcopy(TOOL_RESOLUTION.get(name, {"resolution": "unknown", "required_on_path": None}))
    return {"name": name, **detail}


def _requirements(extras=(), tools=(), *, network="never", external_process="never",
                  network_note=None, external_process_note=None) -> dict[str, Any]:
    names = list(dict.fromkeys(tools))
    return {"extras": list(extras), "tools": names,
            "tool_requirements": [_tool_requirement(name) for name in names],
            "network": _effect(network, network_note),
            "external_process": _effect(external_process, external_process_note)}


def _mode(value: Any, default: str = "never") -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return "recipe-defined" if value else "never"
    if isinstance(value, str) and value in VALID_EFFECT_MODES:
        return value
    raise CatalogError("BAD_EFFECT_MODE", f"実行効果のmodeが不正です: {value!r}", mode=value)


def _component_failure(error: Exception, missing_modules: set[str]) -> tuple[str, str]:
    """トップレベルのoptional package自体が無いときだけ ``missing`` にする。

    ``model3d`` はあるが ``model3d.ops`` が無い、または依存moduleが無い場合は、
    導入済みcomponentが不完全なので ``broken`` とする。
    """
    roots = {name.split(".", 1)[0] for name in missing_modules}
    missing = isinstance(error, ModuleNotFoundError) and error.name in roots
    return ("missing" if missing else "broken"), f"{type(error).__name__}: {error}"


def _argument(action: argparse.Action) -> dict[str, Any]:
    choices = ([_json_value(choice) for choice in action.choices]
               if action.choices is not None and not isinstance(action, argparse._SubParsersAction) else None)
    required = bool(action.required)
    if not action.option_strings and action.nargs not in ("?", "*", argparse.OPTIONAL, argparse.ZERO_OR_MORE):
        required = True
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse.BooleanOptionalAction)):
        type_name = "bool"
    elif isinstance(action, argparse._CountAction):
        type_name = "int"
    else:
        type_name = getattr(action.type, "__name__", None) if action.type else None
    return {"name": action.dest, "options": list(action.option_strings), "required": required, "nargs": action.nargs,
            "type": type_name, "choices": choices, "default": _json_value(action.default), "metavar": action.metavar,
            "action": type(action).__name__}


def _schema(arguments: list[dict[str, Any]]) -> dict[str, Any]:
    properties, required = {}, []
    for arg in arguments:
        prop: dict[str, Any] = {"x-options": arg["options"], "x-action": arg["action"]}
        if arg["choices"] is not None:
            prop["enum"] = arg["choices"]
        elif arg["type"] in ("int", "float"):
            prop["type"] = "integer" if arg["type"] == "int" else "number"
        elif arg["type"] == "bool" or arg["action"] in ("_StoreTrueAction", "_StoreFalseAction", "BooleanOptionalAction"):
            prop["type"] = "boolean"
        else:
            prop["type"] = "string"
        if arg["nargs"] in ("+", "*") or (isinstance(arg["nargs"], int) and arg["nargs"] > 0):
            prop = {"type": "array", "items": prop, "x-nargs": arg["nargs"]}
        if arg["action"] in ("_AppendAction", "_AppendConstAction"):
            prop = {"type": "array", "items": prop, "x-repeatable": True}
        if arg["default"] is not None:
            prop["default"] = arg["default"]
        properties[arg["name"]] = prop
        if arg["required"]:
            required.append(arg["name"])
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _walk_parser(parser: argparse.ArgumentParser, path: tuple[str, ...] = (), help_text: str | None = None):
    if path:
        yield path, parser, help_text
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        help_by_name = {choice.dest: choice.help for choice in action._choices_actions}
        for name, child in action.choices.items():
            yield from _walk_parser(child, (*path, name), help_by_name.get(name))


def _mv_extras(path: tuple[str, ...]) -> list[str]:
    top = path[0]
    if path == ("story", "compile"):
        return ["fx"]
    if path == ("story", "prepare"):
        return ["analysis", "fx"]
    if path in (("story", "analyze"), ("story", "harmony")):
        return ["analysis"]
    if path == ("workflow", "prepare"):
        return ["fx"]
    if path == ("analyze",):
        return ["analysis"]
    if top == "audio":
        return ["analysis"] if len(path) > 1 and path[1] in {"grid", "hits"} else []
    if top == "fx":
        if len(path) == 1 or path[1] in {"legacy", "accept", "draft-copy"}:
            return []
        if path[1] == "timeline" and (len(path) == 2 or path[2] in {"plan", "new"}):
            return []
        return ["fx"]
    if top == "dance":
        return [] if len(path) == 1 or path[1] in {"plan", "accept"} else ["fx"]
    if top == "inspect":
        return [] if len(path) == 1 or path[1] in {"recall", "init", "cuts"} else ["fx"]
    if top == "gate" and len(path) > 1 and path[1] in {"voice", "notes", "repeat"}:
        return ["analysis"]
    if top == "gate" and len(path) > 1 and path[1] in {"faces", "track", "detect"}:
        return ["fx"]           # fx の timeline の素材・動画のコマを読む
    if top in {"overlay", "song"}:
        return ["fx"]
    return []


def _availability_for_extras(extras: list[str], spec_cache: dict[str, bool] | None = None) -> dict[str, Any]:
    missing = []
    for extra in extras:
        module = EXTRA_IMPORTS.get(extra)
        if module is None:
            continue
        if spec_cache is not None and module in spec_cache:
            found = spec_cache[module]
        else:
            try:
                found = importlib_util.find_spec(module) is not None
            except (ImportError, AttributeError, ValueError):
                found = False
            if spec_cache is not None:
                spec_cache[module] = found
        if not found:
            missing.append({"extra": extra, "import": module})
    return {"available": not missing,
            "reason": None if not missing else "optional extra が現在のPython環境にありません",
            "missing_extras": missing}


def _mv_capabilities() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    component = {"available": False, "state": "missing", "reason": None, "commands": 0}
    try:
        cli = importlib.import_module("mv_pipeline.cli")
        root = cli.parser()
    except Exception as error:
        state, reason = _component_failure(error, {"mv_pipeline", "mv_pipeline.cli"})
        component.update(state=state, reason=reason)
        return component, []
    capabilities = []
    spec_cache: dict[str, bool] = {}
    for path, parser, help_text in _walk_parser(root):
        top = path[0]
        meta: dict[str, Any] = dict(MV_OVERRIDES.get(top, {}))
        command = MV_COMMAND_OVERRIDES.get(path, {})
        if command:
            meta.update(docs=command.get("docs", meta.get("docs", "docs/runbook.md")),
                        aliases=list(dict.fromkeys([*command.get("aliases", []), *meta.get("aliases", [])])))
        actions = [a for a in parser._actions if not isinstance(a, argparse._HelpAction | argparse._SubParsersAction)]
        arguments = [_argument(action) for action in actions]
        has_children = any(isinstance(a, argparse._SubParsersAction) for a in parser._actions)
        summary = command.get("summary") or parser.description or help_text or f"mv {' '.join(path)}"
        extras = _mv_extras(path)
        runtime = MV_RUNTIME.get(path, {})
        capabilities.append({
            "id": "mv." + ".".join(path), "kind": "command-group" if has_children else "command",
            "domain": meta.get("domain", "video"), "maturity": meta.get("maturity", "stable"), "summary": summary,
            "aliases": list(meta.get("aliases", [])), "tags": list(dict.fromkeys(path)),
            "entrypoint": {"argv": ["mv", *path], "docs": meta.get("docs", "docs/runbook.md"),
                           "response_json": {"argv": ["mv", "--response-json", *path],
                                             "schema": cli.cli_response.SCHEMA,
                                             "docs": "docs/capabilities.md#mv-の構造化応答"}},
            "inputs": [a["name"] for a in arguments if a["required"]], "outputs": [],
            "parameters": {"status": "cli", "schema": _schema(arguments), "arguments": arguments},
            "requires": _requirements(extras, runtime.get("tools", ()),
                                      network=runtime.get("network", "never"),
                                      external_process=runtime.get("external_process", "never"),
                                      network_note=runtime.get("network_note"),
                                      external_process_note=runtime.get("external_process_note")),
            "availability": _availability_for_extras(extras, spec_cache),
        })
    component.update(available=True, state="available", reason=None, commands=len(capabilities))
    return component, capabilities


def _model3d_capabilities() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    component = {"available": False, "state": "missing", "reason": None, "operations": 0}
    try:
        ops = importlib.import_module("model3d.ops")
        descriptions = ops.describe()
    except Exception as error:
        state, reason = _component_failure(error, {"model3d", "model3d.ops"})
        component.update(state=state, reason=reason)
        return component, []
    capabilities = [{
        "id": "model3d.run", "kind": "command", "domain": "model3d", "maturity": "experimental",
        "summary": "RecipeGraphを依存順に実行し、生成物・観測・未解決・再利用元をRunRecordへ残す。",
        "aliases": ["3Dレシピ", "3Dモデルを加工", "VRM", "Blender"], "tags": ["recipe", "run"],
        "entrypoint": {"argv": ["model3d", "run", "RECIPE"], "docs": "docs/model3d.md"},
        "inputs": ["recipe"], "outputs": ["RunRecord", "工程ごとの生成物"],
        "parameters": {"status": "schema", "schema": {"$ref": "tools/model3d/src/model3d/schemas/recipe.schema.json"}},
        "requires": _requirements(["model3d"], ["recipe-defined"], network="recipe-defined",
                                  external_process="recipe-defined",
                                  network_note="recipe内のexternal.runなど、選んだ操作と設定次第",
                                  external_process_note="recipe内の操作がBlenderや任意CLIを起動する場合がある"),
        "availability": {"available": True, "reason": None},
    }]
    for raw in descriptions:
        name = raw["operation"]
        metadata = raw.get("capability") if isinstance(raw.get("capability"), dict) else {}
        override = MODEL3D_OVERRIDES.get(name, {})
        parameters = metadata.get("parameters") if isinstance(metadata.get("parameters"), dict) else {"status": "undocumented", "schema": None}
        tools = list(metadata.get("tools") or override.get("tools") or [])
        network = _mode(metadata.get("network_mode", metadata.get("network", override.get("network_mode"))))
        external = _mode(metadata.get("external_process_mode", metadata.get("external_process", override.get("external_process_mode"))),
                         "always" if tools else "never")
        capabilities.append({
            "id": f"model3d.{name}", "kind": "operation", "domain": "model3d",
            "maturity": metadata.get("maturity", "experimental"),
            "summary": override.get("summary") or metadata.get("summary") or raw.get("summary") or name,
            "aliases": list(dict.fromkeys([*(metadata.get("aliases") or []), *(override.get("aliases") or [])])),
            "tags": list(dict.fromkeys([name.split(".", 1)[0], *(metadata.get("tags") or [])])),
            "entrypoint": {"argv": ["model3d", "run", "RECIPE"], "recipe_operation": name,
                           "docs": metadata.get("docs", "docs/model3d.md")},
            "inputs": list(raw.get("inputs") or []), "outputs": list(raw.get("outputs") or []), "parameters": parameters,
            "requires": _requirements(["model3d"], tools, network=network, external_process=external,
                                      network_note=metadata.get("network_note") or override.get("network_note"),
                                      external_process_note=metadata.get("external_process_note") or override.get("external_process_note")),
            "cacheable": bool(raw.get("cacheable", True)), "selectable": list(raw.get("selectable") or []),
            "availability": {"available": True, "reason": None},
        })
    component.update(available=True, state="available", reason=None, operations=len(descriptions))
    return component, capabilities


def _placeholder(id: str, component_name: str, component: dict[str, Any]) -> dict[str, Any]:
    domain = "model3d" if id.startswith("model3d.") else "unknown"
    name = id.removeprefix("model3d.")
    override = MODEL3D_OVERRIDES.get(name, {})
    registered_missing = component.get("state") == "available"
    if registered_missing:
        reason = "現在の版に登録されていません"
    elif component.get("state") == "broken":
        reason = f"{component_name}コンポーネントの読込みに失敗しました: {component.get('reason')}"
    else:
        reason = component.get("reason") or f"{component_name}コンポーネントが導入されていません"
    return {"id": id, "kind": "operation" if domain == "model3d" else "command", "domain": domain,
            "maturity": "experimental", "summary": override.get("summary", f"現在の環境では取得できない能力: {id}"),
            "aliases": list(override.get("aliases", [])), "tags": [], "entrypoint": {"argv": [], "docs": None},
            "inputs": [], "outputs": [], "parameters": {"status": "undocumented", "schema": None},
            "requires": _requirements([domain] if domain == "model3d" else [], []),
            "availability": {"available": False, "reason": reason, "component": component_name,
                             "component_state": component.get("state"),
                             "missing_from_registered_component": registered_missing}}


def _workflow_availability(workflow: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    unavailable = [step["capability"] for step in workflow["steps"] if step.get("required", True)
                   and not by_id[step["capability"]]["availability"]["available"]]
    return {"available": not unavailable, "reason": None if not unavailable else "必須の道具が現在の環境で使えません",
            "unavailable": unavailable}


def _workflow_parameter_readiness(workflow: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def summarize(steps):
        ids = [step["capability"] for step in steps]
        statuses = Counter(by_id[id]["parameters"]["status"] for id in ids)
        machine = [id for id in ids if by_id[id]["parameters"]["status"] in MACHINE_READABLE_PARAMETER_STATUS]
        documented = [id for id in ids if by_id[id]["parameters"]["status"] != "undocumented"]
        return {"total": len(ids), "machine_readable": len(machine), "documented": len(documented),
                "machine_readable_complete": len(machine) == len(ids),
                "undocumented": [id for id in ids if by_id[id]["parameters"]["status"] == "undocumented"],
                "statuses": {key: statuses.get(key, 0) for key in sorted(VALID_PARAMETER_STATUS)}}
    required = [step for step in workflow["steps"] if step.get("required", True)]
    return {"required": summarize(required), "all": summarize(workflow["steps"])}


def build_catalog() -> dict[str, Any]:
    mv_component, capabilities = _mv_capabilities()
    model3d_component, model3d = _model3d_capabilities()
    capabilities.extend(model3d)
    by_id = {item["id"]: item for item in capabilities}
    components = {"mv": mv_component, "model3d": model3d_component}
    for workflow in WORKFLOWS:
        for step in workflow["steps"]:
            if step["capability"] not in by_id:
                component_name = "model3d" if step["capability"].startswith("model3d.") else "mv"
                item = _placeholder(step["capability"], component_name, components[component_name])
                capabilities.append(item)
                by_id[item["id"]] = item
    capabilities.sort(key=lambda item: item["id"])
    workflows: list[dict[str, Any]] = []
    for raw in WORKFLOWS:
        item = copy.deepcopy(dict(raw))
        item["availability"] = _workflow_availability(item, by_id)
        item["parameter_readiness"] = _workflow_parameter_readiness(item, by_id)
        workflows.append(item)
    workflows.sort(key=lambda item: item["id"])
    try:
        apply_assessments(capabilities, workflows)
    except MaturityAssessmentError as error:
        raise CatalogError("INVALID_MATURITY_ASSESSMENTS", str(error), errors=error.errors) from error
    counts = Counter(item["parameters"]["status"] for item in capabilities)
    return {"schema_version": CATALOG_SCHEMA, "components": components,
            "coverage": {"capabilities": len(capabilities), "workflows": len(workflows),
                         "parameters": {key: counts.get(key, 0) for key in sorted(VALID_PARAMETER_STATUS)},
                         "machine_readable_parameters": sum(counts.get(key, 0) for key in MACHINE_READABLE_PARAMETER_STATUS)},
            "capabilities": capabilities, "workflows": workflows}


def validate_catalog(catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    data, errors, ids = catalog or build_catalog(), [], set()
    capability_ids = {item.get("id") for item in data.get("capabilities", [])}
    for name, component in data.get("components", {}).items():
        state = component.get("state")
        if state not in VALID_COMPONENT_STATES:
            errors.append({"code": "BAD_COMPONENT_STATE", "component": name, "state": state})
        if isinstance(component.get("available"), bool) and component.get("available") != (state == "available"):
            errors.append({"code": "COMPONENT_STATE_MISMATCH", "component": name, "state": state})
    for item in [*data.get("capabilities", []), *data.get("workflows", [])]:
        id = item.get("id")
        if not isinstance(id, str) or not id:
            errors.append({"code": "MISSING_ID"}); continue
        if id in ids:
            errors.append({"code": "DUPLICATE_ID", "id": id})
        ids.add(id)
        if item.get("maturity") not in VALID_MATURITY:
            errors.append({"code": "BAD_MATURITY", "id": id})
        if not str(item.get("summary", "")).strip():
            errors.append({"code": "MISSING_SUMMARY", "id": id})
        if not isinstance(item.get("availability", {}).get("available"), bool):
            errors.append({"code": "BAD_AVAILABILITY", "id": id})
        if item.get("kind") != "workflow":
            if item.get("parameters", {}).get("status") not in VALID_PARAMETER_STATUS:
                errors.append({"code": "BAD_PARAMETER_STATUS", "id": id})
            requires = item.get("requires", {})
            for effect in ("network", "external_process"):
                mode = requires.get(effect, {}).get("mode") if isinstance(requires.get(effect), dict) else None
                if mode not in VALID_EFFECT_MODES:
                    errors.append({"code": "BAD_EFFECT_MODE", "id": id, "effect": effect, "mode": mode})
            names = requires.get("tools", [])
            details = requires.get("tool_requirements", [])
            if [tool.get("name") for tool in details if isinstance(tool, dict)] != names:
                errors.append({"code": "TOOL_REQUIREMENTS_MISMATCH", "id": id})
    starter_ids = set()
    workflow_ids = {item.get("id") for item in data.get("workflows", [])}
    for workflow in data.get("workflows", []):
        for alternative in workflow.get("alternatives", []):
            target = alternative.get("id") if isinstance(alternative, dict) else None
            if target not in workflow_ids or target == workflow.get("id"):
                errors.append({"code": "UNKNOWN_ROUTE_ALTERNATIVE", "id": workflow.get("id"), "alternative": target})
        if not isinstance(workflow.get("asset_expectations"), list):
            errors.append({"code": "BAD_ASSET_EXPECTATIONS", "id": workflow.get("id")})
        if not isinstance(workflow.get("starters"), list):
            errors.append({"code": "BAD_STARTERS", "id": workflow.get("id")})
        for starter in workflow.get("starters", []):
            starter_id = starter.get("id") if isinstance(starter, dict) else None
            if not starter_id or starter_id in starter_ids:
                errors.append({"code": "BAD_STARTER_ID", "id": workflow.get("id"), "starter": starter_id})
            starter_ids.add(starter_id)
            commands = starter.get("commands") if isinstance(starter, dict) else None
            if not isinstance(commands, list) or not commands or not all(isinstance(argv, list) and argv and all(isinstance(v, str) and v for v in argv) for argv in commands):
                errors.append({"code": "BAD_STARTER_COMMANDS", "id": workflow.get("id"), "starter": starter_id})
        for step in workflow.get("steps", []):
            if step.get("capability") not in capability_ids:
                errors.append({"code": "UNKNOWN_CAPABILITY", "id": workflow.get("id"), "capability": step.get("capability")})
    return {"schema_version": "orpheus-capability-validation/0.4", "valid": not errors, "errors": errors,
            "coverage": data.get("coverage", {})}


def _parameter_statuses(item: dict[str, Any]) -> set[str]:
    if item.get("kind") != "workflow":
        return {item.get("parameters", {}).get("status")}
    statuses = item.get("parameter_readiness", {}).get("all", {}).get("statuses", {})
    return {status for status, count in statuses.items() if count}


def filter_items(catalog: dict[str, Any], *, domain=None, kind=None, maturity=None, available_only=False,
                 parameter_status=None, machine_readable_only=False):
    result = []
    for item in [*catalog["capabilities"], *catalog["workflows"]]:
        if domain and item.get("domain") != domain:
            continue
        if kind and item.get("kind") != kind:
            continue
        if maturity and item.get("maturity") != maturity:
            continue
        if available_only and not item["availability"]["available"]:
            continue
        if parameter_status and parameter_status not in _parameter_statuses(item):
            continue
        if machine_readable_only:
            if item.get("kind") == "workflow":
                if not item.get("parameter_readiness", {}).get("required", {}).get("machine_readable_complete"):
                    continue
            elif item.get("parameters", {}).get("status") not in MACHINE_READABLE_PARAMETER_STATUS:
                continue
        result.append(item)
    return result


def get_item(catalog: dict[str, Any], id: str) -> dict[str, Any]:
    for item in [*catalog["capabilities"], *catalog["workflows"]]:
        if item["id"] == id:
            return item
    raise CatalogError("NOT_FOUND", f"能力または workflow が見つかりません: {id}", id=id)


_NGRAM_DROP = re.compile(r"[^0-9a-zぁ-んァ-ン一-龥々ー]+")
_TERM_SPLIT = re.compile(r"[\s、。,.!?！？/]+")
_BETWEEN_NOUNS = re.compile(r"(?<=[ァ-ヶー一-龥々]{2})の(?=[ァ-ヶー一-龥々])")
_INTENT_WORDS = ("したい", "作りたい", "作る", "直す", "確認", "調べる", "仕上げる")
_FULL_FIELDS = (("aliases", 180), ("summary", 140), ("tags", 90), ("inputs", 45), ("steps", 75), ("starters", 95), ("assets", 55))
_TERM_FIELDS = (("aliases", 42), ("summary", 32), ("tags", 24), ("id", 20), ("steps", 18), ("starters", 26), ("assets", 16))


def _ngrams(text: str, n=2) -> set[str]:
    return set(_ngrams_norm(_normal(text), n))


@_lru_cache(maxsize=2048)
def _ngrams_norm(norm_text: str, n=2) -> frozenset[str]:
    # Compare 「歌詞の時刻」 like 「歌詞時刻」. 「鉄道の時刻」 then shares only 「時刻」.
    compact = _NGRAM_DROP.sub("", _BETWEEN_NOUNS.sub("", norm_text))
    return frozenset(compact[i:i+n] for i in range(max(0, len(compact)-n+1))) if len(compact) >= n else (frozenset((compact,)) if compact else frozenset())


# A shared action or the generic request for a demo alone does not identify a specific object.
# For example, 「歌詞のタイミングを直す」 and 「視線を直す」 only share 「を直す」.
_ACTION_GRAMS = frozenset().union(*(_ngrams_norm(text) for text in (
    "を直す", "を直したい", "を作る", "を作りたい", "を確認", "を調べる", "を仕上げる", "したい",
    "に合わせて", "を合わせる", "を合成", "をつなぐ", "を探す", "が消える", "を受け取る", "してほしい", "のデモ",
)))


def _prepare_query(query: str) -> tuple[str, list[str], frozenset[str], bool]:
    q = _normal(query)
    terms = [term for term in _TERM_SPLIT.split(q) if len(term) >= 2]
    qgrams = _ngrams_norm(q)
    has_intent = any(word in q for word in _INTENT_WORDS)
    return q, terms, qgrams, has_intent


def _score(query: str, item: dict[str, Any], _prepared: tuple[str, list[str], frozenset[str], bool] | None = None) -> tuple[float, list[str]]:
    q, terms, qgrams, has_intent = _prepare_query(query) if _prepared is None else _prepared
    reasons: list[str] = []
    score = 0.0
    aliases = [_normal(v) for v in item.get("aliases", [])]
    fields = {
        "id": _normal(item.get("id", "")),
        "summary": _normal(item.get("summary", "")),
        "aliases": " ".join(aliases),
        "tags": " ".join(_normal(v) for v in item.get("tags", [])),
        "inputs": " ".join(_normal(v) for v in item.get("inputs", item.get("required_inputs", []))),
        "steps": " ".join(_normal(v.get("purpose", "")) for v in item.get("steps", [])),
        "starters": " ".join(_normal(v) for starter in item.get("starters", [])
                             for v in (starter.get("id", ""), starter.get("summary", ""), starter.get("docs", ""))),
        "assets": " ".join(_normal(v) for asset in item.get("asset_expectations", [])
                           for v in (asset.get("name", ""), asset.get("purpose", ""), asset.get("source", ""))),
    }
    if fields["id"] == q:
        score += 1000
        reasons.append("id が完全一致")
    elif q in fields["id"]:
        score += 180
        reasons.append("id に一致")
    if q:
        for field, weight in _FULL_FIELDS:
            if q in fields[field]:
                score += weight
                reasons.append(f"{field} に問い合わせ全体が一致")
    for term in terms:
        for field, weight in _TERM_FIELDS:
            if term in fields[field]:
                score += weight
    exact = [alias for alias in aliases if len(alias) >= 2 and (alias in q or q in alias)]
    if exact:
        score += min(140, 55 * len(exact))
        reasons.append("別名: " + ", ".join(exact[:3]))
    # A more specific task such as 「口パクの下書き」 wins a tie with 「口パク」.
    longest = max((len(alias) for alias in exact if alias in q), default=0)
    score += min(5, longest / 2)
    if q in aliases and len(q) >= 2:
        score += 150
        reasons.append("別名が完全一致")
    if qgrams and aliases:
        best_cov = 0.0
        best_alias = ""
        max_shared_grams = 0
        for alias in aliases:
            grams = _ngrams_norm(alias)
            if grams:
                common = qgrams & grams
                if not common or (common <= _ACTION_GRAMS and alias not in q and q not in alias):
                    continue
                coverage = len(common) / len(grams)
                if coverage < 0.45:
                    continue
                max_shared_grams = max(max_shared_grams, len(common - _ACTION_GRAMS))
                if coverage > best_cov or (coverage == best_cov and alias > best_alias):
                    best_cov, best_alias = coverage, alias
        if best_alias:
            # 同じ組の各命令が継承する「低音」との一致だけで並ぶ場合は「低音の弱い所」のように
            # 共通する文字の組が多い命令を優先する。加点は 1 未満に抑える。
            score += best_cov * 125 + min(max_shared_grams, 8) / 10
            reasons.append(f"目的の別名に近い: {best_alias} ({best_cov:.2f})")
    semantic = score
    if semantic < 10:
        return 0, []
    if item.get("kind") == "workflow":
        score += 12
        if semantic >= 20 and has_intent:
            score += 90
            reasons.append("目的文なので workflow を優先")
    if item.get("availability", {}).get("available"):
        score += 2
    return score, list(dict.fromkeys(reasons))[:5]


def search_catalog(catalog: dict[str, Any], query: str, *, domain=None, kind=None, maturity=None,
                   available_only=False, parameter_status=None, machine_readable_only=False, limit=10) -> dict[str, Any]:
    if not query.strip():
        raise CatalogError("EMPTY_QUERY", "検索する目的を空にできません")
    if not 1 <= limit <= 100:
        raise CatalogError("BAD_LIMIT", "limit は 1〜100 にしてください", limit=limit)
    candidates = filter_items(catalog, domain=domain, kind=kind, maturity=maturity, available_only=available_only,
                              parameter_status=parameter_status, machine_readable_only=machine_readable_only)
    prepared = _prepare_query(query)
    ranked: list[dict[str, Any]] = []
    for item in candidates:
        score, reasons = _score(query, item, prepared)
        if score >= 10:
            ranked.append({"score": round(score, 3), "reasons": reasons, "item": item})
    ranked.sort(key=lambda row: (-row["score"], row["item"]["id"]))
    _prefer_active_alternatives(ranked, query)
    return {"schema_version": SEARCH_SCHEMA, "query": query,
            "filters": {"domain": domain, "kind": kind, "maturity": maturity, "available_only": available_only,
                        "parameter_status": parameter_status, "machine_readable_only": machine_readable_only},
            "results": ranked[:limit], "searched": len(candidates)}


def _prefer_active_alternatives(ranked: list[dict[str, Any]], query: str) -> None:
    """Same-purpose routes only: exchange a frozen route with its named active alternative.

    Unrelated rows keep their positions and score order. Explicit IDs retain the
    requested route, and a known unavailable alternative never displaces it.
    """
    q_norm = _normal(query)
    for frozen in list(ranked):
        item = frozen["item"]
        if item.get("route_status") != "frozen" or q_norm == _normal(item["id"]):
            continue
        candidates = {entry["id"] for entry in item.get("alternatives", [])}
        if not candidates:
            continue
        old_index = ranked.index(frozen)
        item_tags = set(item.get("tags", []))
        for index in range(old_index + 1, len(ranked)):
            alternative = ranked[index]
            target = alternative["item"]
            if target["id"] not in candidates or target.get("route_status") != "active":
                continue
            availability = target.get("availability", {})
            if not availability.get("available") or availability.get("runnable") is False:
                continue
            specific_tags = item_tags - set(target.get("tags", []))
            if any(len(tag) > 2 and _normal(tag) in q_norm for tag in specific_tags):
                continue
            ranked[old_index], ranked[index] = alternative, frozen
            alternative["reasons"].append(f"同じ目的の凍結経路 {item['id']} より現行の道筋を優先")
            break
