# 画像と歌詞から fx で MV を作る

音源と画像での[試写](../song.md)や、カット表と歌詞時刻からの[下書き](lyric-mv-draft.md)も選べる。

## まず通し例

```sh
uv sync --locked --extra fx
uv run --no-sync python examples/fx_mv/run.py projects/fx-mv-example
```

[合成例](../../examples/fx_mv/README.md)で工程を確認。Pillow を使い Node・ブラウザー不要。

## 1. 素材と時刻

制作先 `P` に `song.wav`、`lyrics.txt`、`images/` を置く。全工程で0秒・尺・寸法・fpsを揃える。実素材はGitに入れない。

```sh
uv run mv workflow plan P/timeline.json --purpose fx-timeline --lyrics --brief
uv run mv init P/lyrics --audio P/song.wav --lyrics P/lyrics.txt --duration 8 --width 1280 --height 720 --fps 24
uv run mv gate lines P/lines.json P/line-check
uv run mv apply-edits P/lyrics P/timings.json
```

`lines.json` は `[{"start":0.5,"text":"歌詞"},…]`。候補は試聴で確認（分離ボーカルは `gate lines` に `--vocals P/vocals.wav`）。[行時刻](../runbook.md)を `timings.json` の `lyrics` 配列に全行の `id`・`text`・`start_s`・`end_s` で記す。

`analysis.json` の `audio.source_sha256` は元音源、`audio.sha256` は正規化した WAV。`timings.json` の `audio_sha256` には後者を使う。

timeline の `beats` は `mv audio grid P/song.wav`（analysis extra）の `path` か確認済みの `bpm`・`offset_s`。省略は `mv workflow omit P/workflow.json beats --reason "理由"`（`complete_with_omissions`）。

## 2. 画像を並べて描く

`shot.json` のカメラを調整する。quick は4秒以上。短いカットは timeline で切り出す。

```sh
uv run mv fx quick P/images/a.png P/shots/01 --size 1280x720 --fps 24 --seconds 4
uv run mv fx quick P/images/b.png P/shots/02 --size 1280x720 --fps 24 --seconds 4
uv run mv fx timeline new P/shots/01/shot.json P/shots/02/shot.json --starts 0,4 --duration 8 --out P/timeline.json --transition xfade:0.3 --crf 10
# 拍を使う場合はここで timeline.json の beats を設定する
uv run mv fx timeline plan P/timeline.json
uv run mv fx timeline render P/timeline.json --out P/fx_runs
```

spec・素材はtimeline配下へ。音はjoinで付ける。quickのhooksを使う場合はrenderに`--hooks FILE`を明示する。

## 3. 歌詞の透過PNGを重ねる

```sh
uv run mv export remotion-props P/lyrics --out P/props.json --no-storyboard
```

`props.json` の `start_frame` は開始秒×fpsを切り捨て、`end_frame` は終了秒×fpsを切り上げた値（そのコマを含まない）。連番にはこの値を使う。`mv fx draft` は開始秒以上・終了秒未満のコマを表示する。

歌詞は **外部PNG**（[mv lyric-motion](../lyric-motion.md) 等）か `mv layer render --props P/props.json --composition LyricLayer --out P/layer_runs`。RemotionはNode・依存・ブラウザー・loopback通信が必要。不可なら外部PNG。原寸・同fps・全尺・0始まりの欠番なしstraight α連番に効果を焼き、overlayは無変形。縦は `ShortsLyricLayer` と[縦用レシピ](stills-shorts.md)。

`P/layers.json` に相対パスを書く。

```json
{"schema_version":"fx-overlay-layers/0.1","layers":[{"path":"lyric_frames","first_frame":0,"missing":"error"}]}
```

```sh
uv run mv gate timeline --frames P/lyric_frames --hints P/hints.json --lyrics P/props.json --layer band --out P/lyric-timeline.json
uv run mv overlay --base P/fx_runs/RUN/timeline.mp4 --layers P/layers.json --out P/overlay_runs --crf 16
uv run mv deliver join P/overlay_runs/RUN/overlay.mp4 --out P/master.mp4 --audio P/song.wav
```

`RUN` は実行ID、`hints.json` は行IDと字の領域。重なる行は別々に描き、`--frames DIR:行id` を繰り返す（[実測](../gate.md#連番から-timeline-を起こすmv-gate-timeline)）。見えない行・欠けたPNGを成功扱いにしない。

## 4. 確認して渡す

`confirmed.json` は試聴済み時刻。`recovery` の不足分を補い同じ `--out` へ再実行できる。[設定準備](../workflow.md#既存runから設定を準備するexperimental)。

```sh
uv run mv --response-json workflow prepare --from-plan P/workflow.json --run P/fx_runs/RUN --overlay-run P/overlay_runs/RUN --deliver P/master.deliver.json --lyrics-project P/lyrics --lyric-timeline P/lyric-timeline.json --measured-lines P/line-check/lines_measured.json --confirmed P/confirmed.json --out P/prepared
uv run mv gate check P/prepared/gate.json
uv run mv gate flashes P/master.mp4 --brief
uv run mv sheet P/master.mp4 --out P/sheet.jpg --at 1 3 5 7 --brief
uv run mv workflow check P/prepared/workflow.json --brief --out P/check
```

パスはJSON基準。既存記録の起点は `--record-base`。手編集した設定は上書きしない。`prepared` は設定準備。工程完了は check、詳細は `P/check/workflow_report.json` で確認。顔・字・UI枠は代表コマでも確認し、採否は人が再生して決める。

[検品](../inspect.md)の報告は check に `--inspect-report REPORT` で渡す。未実施も明示する。確認版は `mv deliver review-copy`、分割は `mv deliver split`。送信・公開は別途依頼する。
