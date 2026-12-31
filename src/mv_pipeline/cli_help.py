"""Short, grouped entry points for the top-level CLI. Keep individual parsers authoritative."""

OVERVIEW = """Orpheus  手元の曲と歌詞、静止画から MP4 を作ります。

まずは 12 秒の見本を作る（fx が必要です）
  ソース版    uv run --no-sync mv song projects/first --demo --size 640x360
  配布版      orpheus-mv song projects/first --demo --size 640x360
  保存先は新しいフォルダーへ。完成後は review.html で歌い出しを直せます。

各操作の最後に --help を付けると、詳しい使い方が分かります。

試写を作る
  song                曲・歌詞・静止画から MP4 と時刻の編集ページを作る
  song-history        試写の履歴を一覧・保管・照合・復元する
  song-clip           直した歌詞時刻で、曲の一部だけを短く試写する
  archive             作業データの整理・Google Drive 退避・復元
  story               世界観と素材を管理し、曲から絵コンテを作る
  decompile           自作・許諾動画のカット、キメと背景を演出台帳にする
  decompile-score     演出台帳と追跡点から揺れの譜面を推定し再生する
  decompile-recast    演出台帳を別体格・別衣装で再演する

画面で作業する
  workbench           編集・試写・ほかの命令をまとめた手元用の画面を開く
  features            いまの入れ方で使えるもの・足りないものを一覧にする

発音と歌詞を合わせる
  lyrics              歌詞の時刻を台本・LRC・ASS などの間で変換する
  mora-draft          語の時刻と読みから発音の下書きを作る
  cue-editor          音を聴きながら発音と文字の時刻を別々に直す
  cue-movie           編集した台本から口と文字を重ねた試写を作る
  lipsync             口の形と開き方を決めて透過画像の連番を作る
  mouth-track         手で付けた口の印を動画の動きで追う
  lyric-motion        歌詞を文字ごとに動かして透過画像の連番を作る

演出を組み立てる
  workflow            制作に必要な工程を決め、未実施の作業を確認する
  audio               拍や打音を推定し、音量や低音の変化を調べる
  fx                  一枚絵を動かし、光やカメラを設定して場面をつなぐ
  dance               人物の動画と背景・歌詞を音に合わせて合成する
  handoff             画像編集の依頼を準備し、受け取った絵を照合する
  layer               Remotion で透過レイヤーを描画する
  overlay             透過連番やアルファ付き動画を背景に重ねる

仕上げと確認
  sheet               指定時刻のコマを一覧にして見比べる
  gate                歌詞の時刻、顔との重なり、動画の終端などを調べる
  inspect             生成動画の異常を探し、該当箇所を報告する
  formats             JSON の設定の版を調べ、古い版を今の版の写しにする
  export              字幕や外部レンダラーに渡すファイルを書き出す
  deliver             動画と音声を結合する、または確認用の縮小版を作る

プロジェクトと絵コンテ
  init                音源と歌詞からプロジェクトを作る
  analyze             プロジェクトの音源を解析する
  update-lyrics       歌詞を差し替える
  import-alignment    外部で求めた歌詞時刻を取り込む
  apply-edits         手作業の修正を反映する
  run-adapter         指定した外部ツールで音源分離や歌詞同期を行う
  export-brief        絵コンテ作成用の資料を書き出す
  import-storyboard   絵コンテを取り込む
  rebase-storyboard   歌詞や解析の変更後に、絵コンテの結び付きを付け替える
  import-assets       画像素材を登録する
  confirm-assets      参照画像の変更を確認済みにする
  validate            入力と設定の整合性を調べる
  status              各工程の実行状況を表示する

従来の Remotion 描画（保守凍結）
  demo                絵コンテと素材のそろった見本を作る
  preview             試写を書き出すか Studio を開く
  render              動画を描画し、技術検査を行う
  verify              保存済みの動画を再検査する
  resume              必要な入力を確認し、描画を再開する"""

# ORPHEUS_LANG=en のときの案内。命令の並びは上と同じにする（tests/test_i18n.py で照合）
OVERVIEW_EN = """Orpheus  makes an MP4 from your song, lyrics and still images.

Start with a 12-second sample (needs the fx extra)
  source      uv run --no-sync mv song projects/first --demo --size 640x360
  package     orpheus-mv song projects/first --demo --size 640x360
  Use a new output folder. Then fix the sung starts in review.html.

Add --help after any command for its details.

Make a preview
  song                make an MP4 and a timing page from a song and lyrics
  song-history        list, archive, check and restore previews
  song-clip           render a short part again with corrected lyric times
  archive             clean up, archive and restore working files
  story               manage a world and its assets, and plan a storyboard
  decompile           extract cues from original or licensed footage
  decompile-score     fit and replay a sway score from a ledger and tracking points
  decompile-recast    restage a ledger with a different actor and costume

Work on one page
  workbench           open a local page for editing, previews and other commands
  features            list what works in this installation and what is missing

Match sounds and lyrics
  lyrics              convert lyric times between cues, LRC, ASS and others
  mora-draft          draft sounds from word times and readings
  cue-editor          edit the times of sounds and letters while listening
  cue-movie           render a preview from the edited cues
  lipsync             choose mouth shapes and draw transparent frames
  mouth-track         follow hand-placed mouth marks through a video
  lyric-motion        animate lyrics per letter as transparent frames

Build the staging
  workflow            decide the steps a production needs and check what is left
  audio               estimate beats and hits, and measure loudness and bass
  fx                  animate a still with light and cameras, and join shots
  dance               composite a dancer, background and lyrics to the music
  handoff             prepare image edit requests and check what comes back
  layer               render a transparent layer with Remotion
  overlay             put transparent frames or alpha video over a background

Finish and check
  sheet               compare frames at given times on one sheet
  gate                check lyric times, overlaps with faces, the end and more
  inspect             look for anomalies in a generated video and report them
  formats             check settings versions and make copies in the new version
  export              write files for captions and external renderers
  deliver             join picture and sound, or make a small review copy

Projects and storyboards
  init                make a project from audio and lyrics
  analyze             analyze the audio of a project
  update-lyrics       replace the lyrics
  import-alignment    import lyric times found elsewhere
  apply-edits         apply manual corrections
  run-adapter         run the configured tool for stems or lyric alignment
  export-brief        write the material for making a storyboard
  import-storyboard   import a storyboard
  rebase-storyboard   relink a storyboard after lyrics or analysis changed
  import-assets       register images
  confirm-assets      mark changed reference images as checked
  validate            check that inputs and settings agree
  status              show the state of each step

Older Remotion rendering (maintenance only)
  demo                make a sample with a storyboard and assets
  preview             render a preview or open Studio
  render              render the video and check it technically
  verify              check a saved video again
  resume              check the inputs and continue rendering"""
