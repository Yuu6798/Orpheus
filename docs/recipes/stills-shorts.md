# 複数の静止画から歌詞付きの縦の短い動画（レシピ）

何枚かの静止画・音源・確認済みの歌詞の時刻から、縦（9:16）の歌詞付きの短い動画を作るだけなら、このレシピで足りる。道具はどれも既存のもの（`mv fx quick`・`mv fx timeline new`・`mv fx timeline render`・`mv init`・`mv apply-edits`・`mv export remotion-props`・`mv layer render`・`mv overlay`・`mv deliver join`・`mv gate flashes`・`mv sheet`・`mv inspect`）。[実曲1曲・静止画4枚の縦型編集](../production-checks.md#静止画と縦型の別編集)で、改行修正後の差分描画と工程検査まで確認した。

本編の MV から縦の Shorts を切り出すなら、こちらではなく `docs/fx.md` の「本編の timeline から縦の Shorts を作る」（`workflow.shorts_from_timeline`）。

守ること:
- technical_pass（機械の検査）と採否を分けて書く。採否は依頼した人が決める。
- 歌詞の時刻は確認済みのものを使う（推定の時刻を確定扱いにしない）。
- 素材と動画は Git に入れない。送信・公開しない。
- 全尺・原寸の背景と、欠番なしの無変形透過PNG → overlay → deliver は `mv workflow plan P/timeline.json --purpose fx-timeline --lyrics` で記録する。拍を使わなければ `mv workflow omit P/workflow.json beats --reason "理由"`。確認済み時刻・実測PNG・gate・証拠ファイルは [歌詞MVのレシピ](lyric-mv.md) と同じ。overlay で足す影・縁・光・板と一定の不透明度は対象に入る（飾りの見え方は測らない）。拡縮・移動・時刻の変更・フェードを overlay でする経路は完了確認の対象外で、未確認事項を併記する。

## 流れ

プロジェクトのフォルダ `P` の中に全部を置く（fx timeline はフォルダの外の spec・音を読まない）。

0. **置く**: `P/images/`（静止画）・`P/song.wav`（音源）・`P/lyrics.txt`（1 行 1 歌詞）と、行ごとの確認済みの秒。
1. **カットを決める**: 画像の順と、カットの秒（歌詞の行頭か行の切れ目が目安。1 カット 2〜4 秒）。
2. **ショット**（画像ごと。点は `mv fx guides IMAGE --out grid.jpg --brief` の目盛りで読む）:
   ```sh
   uv run mv fx quick P/images/a.png P/shots/01 --size 1080x1920 --fps 30 --seconds 4 --focus 0.30,0.38
   ```
   - `--seconds` は 4 秒から（quick の下限）。カットが 4 秒より短ければ 4 秒で作り、timeline が頭からカットの長さだけ使う（寄りから引きの頭の所）。長いカットはその秒にする。
   - 横長の絵は、縦の窓で左右を追う（`frame: source`。顔は `--focus` の点のまわりが切れないように quick が収める）。全景でも元の画素を 1.5 倍より引き伸ばす大きさでは、quick は寄りを付けない（`plan.md` の「寄りの上限」）。小さい絵は `--size 720x1280`。
   - quick の hooks（やわらかい光・暗転）と頭の黒は、まとめた timeline では使わない（カメラの動きだけ）。
3. **つなぐ**（描かない）と **描く**:
   ```sh
   uv run mv fx timeline new P/shots/01/shot.json P/shots/02/shot.json P/shots/03/shot.json \
       --starts 0,2.4,4.8 --duration 7.2 --out P/timeline.json --first black:0.4 --transition xfade:0.3 --crf 10
   uv run mv fx timeline plan P/timeline.json
   uv run mv fx timeline render P/timeline.json
   ```
   - `--crf 10` は歌詞を重ねる前の中間（強い圧縮を 2 回重ねない。重ねで仕上げの crf にする）。
   - 同じ絵の違う寄りを `xfade` でつながない（二重写しになる）。ショットごとにつなぎを変えるなら、書いた timeline.json を直す。
4. **歌詞の層**:
   ```sh
   uv run mv init P/lyrics --audio P/song.wav --lyrics P/lyrics.txt --width 1080 --height 1920 --fps 30
   uv run mv apply-edits P/lyrics P/timings.json
   uv run mv export remotion-props P/lyrics --out P/props.json --no-storyboard
   uv run mv layer render --props P/props.json --composition ShortsLyricLayer
   ```
   - `P/timings.json` は確認済みの時刻: `{"audio_sha256": "<P/lyrics/analysis.json の audio.sha256>", "lyrics": [{"id": "lyric-001", "text": "…", "start_s": 0.4, "end_s": 2.6}, …]}`。`id` と `text` は `analysis.json` の `lyrics` の順のまま写す（形は `docs/runbook.md`）。
   - `ShortsLyricLayer` は、縦画面の操作部品の目安（下 0.80〜・右 0.86〜）を避けて、字の下端を画面の高さの 0.78 に、左右を幅の 15% ずつ空けて置く。目安なので、スマホで確かめる。
   - Node・Remotion・ブラウザーとloopback通信が要る（`pnpm install --frozen-lockfile`。初回は Remotion がブラウザーを取りに行くことがある。手元にあれば `ORPHEUS_BROWSER` で指す）。loopback禁止なら外部PNGを使う。
   - JIZURA など外で描いた歌詞の透過連番を使うなら、この段を飛ばし、次の `layers.json` の `path` にその連番を書く。
5. **重ねる**: `P/layers.json` を書いて重ねる。
   ```json
   {"schema_version": "fx-overlay-layers/0.1",
    "layers": [{"path": "layer_runs/<run_id>/frames", "first_frame": 0, "missing": "error"}]}
   ```
   ```sh
   uv run mv overlay --base P/fx_runs/<run_id>/timeline.mp4 --layers P/layers.json --crf 16
   ```
   - workflowへ渡す連番は同寸法・同fps・全尺のstraight α。影・縁・光・板と一定の不透明度は `style` で足せる。拡縮・移動・時刻の変更・フェードはPNGに焼く。欠番を透明で埋めて完了扱いにしない。同じ場所で歌詞を切り替え、各行の間が1コマ以上空くなら [1層での表示計測と顔の確認](../workflow.md#同じ位置に出る歌詞と顔を確認する) に従い `gate timeline --frames DIR --split-on-gaps` を使える。重なる場合は行別連番にして `gate timeline --frames DIR:行id` で測る。
   - `ShortsLyricLayer` で文字や位置だけを直した場合は `layer render` に `--reuse-from 前回のrunディレクトリ` を追加できる。顔に重なった行は props のその行だけに `"raise_px": 230` のように上へ動かす量を画素で指定し、修正後の連番で再検査する。詳細は [差分描画の条件](../remotion-props.md)。
6. **音と書き出し**: `uv run mv deliver join P/fx_runs/<run_id>/overlay_runs/<run_id>/overlay.mp4 --out P/master.mp4 --audio P/song.wav`（頭 0.02 秒・終わり 0.25 秒のフェードが既定）。
7. **確かめる**:
   ```sh
   uv run mv gate flashes P/master.mp4 --brief
   uv run mv sheet P/master.mp4 --out P/sheet.jpg --at 1.2 3.6 6.0 --brief          # 各カットの真ん中の秒。顔と字の置き場を 1 枚で見る
   uv run mv inspect init P/master.mp4 --out P/inspect --cuts 2.4,4.8               # 2 つ目からのカットの秒
   uv run mv inspect check P/inspect/inspect.json --brief
   ```
   - 検品の出来事は要確認で、合否ではない。カットに重なる出来事には、カットが書き添えられる。
   - [歌詞MVのレシピ](lyric-mv.md)に従って `gate check` と `workflow check P/workflow.json` を実行する。元の映像・連番・音・出力の変更や欠落を確認する。工程完了は作品の採用を意味しない。

## 工程接続の追加確認（2026-12-07、合成素材だけ）

`examples/fx_mv/run.py ... --width 180 --height 320` で8秒・12fps・2行の外部PNGを通し、背景 → 無変形合成 → 音声付き動画の technical_pass と workflow の `complete` を確認した。拍は合成音の既知の120 BPM、歌詞は合成表示区間で、歌唱・人の試聴・作品採用はない。Remotion層や下記の旧style設定まで検証した結果ではない。この範囲だけ、以前の「fx Shortsではworkflowを使わない」という例外を解除した。

## 確かめたこと（2026-12-01、Windows の PC、合成素材だけ）

- 合成の横長の絵 5 枚（1920x1080。顔の代わりの丸の位置を変えた）・12 秒の合成の音・4 行の歌詞で、720x1280・30fps・360 コマを最後まで通した。
  - `mv fx quick`（5 枚とも寄り 1.27 倍・顔の切れ 0 秒）→ `mv fx timeline new` → `render`（technical_pass）→ 歌詞の層（`ShortsLyricLayer` で 360 コマ。既存のブラウザーを `ORPHEUS_BROWSER` で指した）→ `mv overlay`（technical_pass）→ `mv deliver join`（technical_pass）。
  - 明滅 0 回。検品の出来事 0（切り抜きが無いので、形・衣装などは未実施）。一覧の画像で、字が行の時刻どおりに出入りし、字の下端が画面の 0.78 にあることを目で見た。
- 確かめていないこと: 実作品の絵と曲、1080x1920 の本番の大きさ、長い行の折り返し、スマホでの見え方、quick の hooks（光・暗転）を timeline に入れること。
