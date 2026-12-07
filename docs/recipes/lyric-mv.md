# 画像と歌詞から fx で MV を作る

音源・確認済みの歌詞時刻・画像から、fx timeline → 透過PNG → overlay → 音付き動画まで進む。`workflow.lyric_mv_fx` は実験的。外部スキルは不要。

## まず通し例

```sh
uv sync --locked --extra fx
uv run --no-sync python examples/fx_mv/run.py projects/fx-mv-example
```

合成素材からMP4と工程確認を残す。Pillowで歌詞を描くのでNode・ブラウザー・通信は不要。実曲の同期・見た目・速度の評価ではなく、acceptedにしない。[例の説明](../../examples/fx_mv/README.md)。

## 1. 素材と時刻

以下の `P` は制作フォルダ。`song.wav`、`lyrics.txt`、`images/`を置き、全工程の0秒・尺・寸法・fpsを揃える。例は8秒・1280×720・24fps。実素材はGitに入れない。

```sh
uv run mv workflow plan P/timeline.json --purpose fx-timeline --lyrics
uv run mv init P/lyrics --audio P/song.wav --lyrics P/lyrics.txt --duration 8 --width 1280 --height 720 --fps 24
uv run mv gate lines P/lines.json P/line-check
uv run mv apply-edits P/lyrics P/timings.json
```

`lines.json` は `[{"start":0.5,"text":"歌詞"},…]`。確認表を音と照合し、`timings.json` に `{"audio_sha256":"analysis.jsonのaudio.sha256","lyrics":[…]}` を書く。全行の `id`・`text`・`start_s`・`end_s` を入れる（[行時刻](../runbook.md)）。推定を確認済みにしない。分離ボーカルがあれば `gate lines` に `--vocals P/vocals.wav` を付けられるが、候補は試聴で確認する。

必要なら `mv audio grid P/song.wav`、強打なら `mv audio hits P/song.wav`（analysis extra）。解析は任意。拍はtimelineの`beats`に格子の`path`か確認済みの`bpm`・`offset_s`を指定する。使わなければ `mv workflow omit P/workflow.json beats --reason "理由"` とし、結果は`complete_with_omissions`になる。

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

spec・素材はtimelineのフォルダ内に置く。quickは画像をshot内へコピーする。音は最後のjoinで一度付ける。quickのhooksは自動でtimelineへ移らない。既存hooksを使うときだけrenderに`--hooks FILE`を明示する。

## 3. 歌詞の透過PNGを重ねる

```sh
uv run mv export remotion-props P/lyrics --out P/props.json --no-storyboard
```

歌詞は **外部PNG**（JIZURA等）か `mv layer render --props P/props.json --composition LyricLayer --out P/layer_runs` で描く。Remotion層にはNode・依存・ブラウザーとloopback通信が要る。loopback禁止なら外部PNGを使う。workflowの対象は同寸法・同fps・全尺のstraight α連番、先頭0から欠番なし。影・拡縮・不透明度・時刻移動はPNGに焼き、overlay側は無変形にする。縦は `ShortsLyricLayer` と[縦用レシピ](stills-shorts.md)を参照。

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

`gate.json`には実測した`lyric-timeline.json`、確認済み時刻、`master.mp4`を指定し、[gateの設定](../gate.md)で確認する。顔・字・UI枠は代表コマも見る。

`P/fx-evidence.json`に背景run・overlay run・deliver記録・gate設定・元音源・歌詞projectを指定する（[設定](../workflow.md)、通し例）。参照はJSON基準、各記録の相対パス起点は`record_base`で示す。gateには実測歌詞timelineと背景runのカット情報を合わせ、`measured_lines`・`confirmed`・`tail:{}`を指定する。変更・欠落による未完了を完成扱いにしない。technical_pass・工程完了・作品の採否は別で、採否は人が通常再生して決める。

```sh
uv run mv gate check P/gate.json
uv run mv gate flashes P/master.mp4 --brief
uv run mv sheet P/master.mp4 --out P/sheet.jpg --at 1 3 5 7 --brief
uv run mv workflow check P/workflow.json
```

必要なら `mv inspect init P/master.mp4 --out P/inspect` → `mv inspect check P/inspect/inspect.json`。報告はworkflow checkに`--inspect-report REPORT`で渡す。未実施の検査は未実施と記す。容量が大きければ `mv deliver review-copy P/master.mp4 --out P/review.mp4`、分割なら `mv deliver split P/master.mp4 --out P/parts`。送信・公開は別の依頼で行う。
