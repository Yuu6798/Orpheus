# 画像と歌詞から fx で MV を作る

音源・確認済み歌詞・画像からfx timeline → 透過PNG → overlay → 音付き動画へ進む。`workflow.lyric_mv_fx` は実験的。

## まず通し例

```sh
uv sync --locked --extra fx
uv run --no-sync python examples/fx_mv/run.py projects/fx-mv-example
```

合成素材で工程を確認する。Pillowを使いNode・ブラウザー不要。実曲の評価や採用ではない。[例の説明](../../examples/fx_mv/README.md)。

## 1. 素材と時刻

以下の `P` は制作フォルダ。`song.wav`、`lyrics.txt`、`images/`を置き、全工程の0秒・尺・寸法・fpsを揃える。例は8秒・1280×720・24fps。実素材はGitに入れない。

```sh
uv run mv workflow plan P/timeline.json --purpose fx-timeline --lyrics
uv run mv init P/lyrics --audio P/song.wav --lyrics P/lyrics.txt --duration 8 --width 1280 --height 720 --fps 24
uv run mv gate lines P/lines.json P/line-check
uv run mv apply-edits P/lyrics P/timings.json
```

`lines.json` は `[{"start":0.5,"text":"歌詞"},…]`。確認表を音と照合し、`timings.json` に `{"audio_sha256":"analysis.jsonのaudio.sha256","lyrics":[…]}` を書く。全行の `id`・`text`・`start_s`・`end_s` を入れる（[行時刻](../runbook.md)）。推定を確認済みにしない。分離ボーカルがあれば `gate lines` に `--vocals P/vocals.wav` を付けられるが、候補は試聴で確認する。

拍候補は `mv audio grid P/song.wav`（analysis extra、任意）。拍はtimelineの`beats`に格子の`path`か確認済みの`bpm`・`offset_s`を指定する。使わなければ `mv workflow omit P/workflow.json beats --reason "理由"` とし、結果は`complete_with_omissions`になる。

## 2. 画像を並べて描く

既存のshot specかquickを使い、`shot.json`のカメラを調整する。quickは4秒以上。短いカットはtimelineで必要な長さだけ使う。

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

歌詞は **外部PNG**（[mv lyric-motion](../lyric-motion.md) 等）か `mv layer render --props P/props.json --composition LyricLayer --out P/layer_runs`。RemotionはNode・依存・ブラウザー・loopback通信が必要。不可なら外部PNG。原寸・同fps・全尺・0始まりの欠番なしstraight α連番に効果を焼き、overlayは無変形。縦は `ShortsLyricLayer` と[縦用レシピ](stills-shorts.md)。

`P/layers.json`（パスはこのファイルからの相対）:

```json
{"schema_version":"fx-overlay-layers/0.1","layers":[{"path":"lyric_frames","first_frame":0,"missing":"error"}]}
```

```sh
uv run mv gate timeline --frames P/lyric_frames --hints P/hints.json --lyrics P/props.json --layer band --out P/lyric-timeline.json
uv run mv overlay --base P/fx_runs/RUN/timeline.mp4 --layers P/layers.json --out P/overlay_runs --crf 16
uv run mv deliver join P/overlay_runs/RUN/overlay.mp4 --out P/master.mp4 --audio P/song.wav
```

`RUN`は返されたrun ID。`hints.json`は行idと字の領域の対応。領域が重なる場合は行別に描き、`--frames DIR:行id`を繰り返す（[実測](../gate.md#連番から-timeline-を起こすmv-gate-timeline)）。見えない行・欠けたPNGを成功扱いにしない。

## 4. 確認して渡す

選んだrunから設定を準備する。`RUN`は実際のID、`confirmed.json`は試聴済み時刻。足りない入力は結果の`recovery`に残り、補って同じ`--out`へ再実行できる。[詳細](../workflow.md#既存runから設定を準備するexperimental)。

```sh
uv run mv --response-json workflow prepare --from-plan P/workflow.json --run P/fx_runs/RUN --overlay-run P/overlay_runs/RUN --deliver P/master.deliver.json --lyrics-project P/lyrics --lyric-timeline P/lyric-timeline.json --measured-lines P/line-check/lines_measured.json --confirmed P/confirmed.json --out P/prepared
uv run mv gate check P/prepared/gate.json
uv run mv gate flashes P/master.mp4 --brief
uv run mv sheet P/master.mp4 --out P/sheet.jpg --at 1 3 5 7 --brief
uv run mv --response-json workflow check P/prepared/workflow.json
```

参照はJSON基準、既存記録の相対パス起点は`--record-base`で示す。手編集した設定は上書きしない。`prepared`は設定準備で、工程完了はcheckで確認する。顔・字・UI枠は代表コマも見る。technical_pass・工程完了・作品採否は別で、採否は人が再生して決める。

必要なら `mv inspect init P/master.mp4 --out P/inspect` → `mv inspect check P/inspect/inspect.json`。報告はpreparedのworkflow checkに`--inspect-report REPORT`で渡す。未実施の検査は未実施と記す。確認版は `mv deliver review-copy`、分割は `mv deliver split`。送信・公開は別途依頼する。
