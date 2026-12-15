# 歌詞付き MV の下書き（`mv fx draft`）

カット表と歌詞の時刻から音付き MP4 を作る実験的な機能。Node とブラウザーは不要。

```sh
uv sync --locked --extra fx
uv run --no-sync mv fx draft MATERIAL OUT --sheet-only --brief
uv run --no-sync mv fx draft MATERIAL OUT --audio-bitrate 320k --review --brief
```

`OUT` は素材の外に置く。インストール版は `orpheus-mv fx draft`。音源と画像だけなら [mv song](../song.md)、工程別の編集・納品は [本制作](lyric-mv.md) へ。

最初に `layout.jpg` を見る。上下の字幕が顔に重なれば、2 回目に `--place-lines vertical-right P01 P02` のように行全体を縦書きにする。位置だけ変えるなら `--place-lines top P02` でもよい。複数回指定でき、同じ ID の重複は不可。配置 JSON より優先する。`--compare-layouts` とは併用せず、比較の後に選んだ指定を渡す。

一覧で小さい行や 36 枠に入らなかった行は、次のように拡大して比べる。画像を指定行と重なるカットだけに絞り、配置と保護枠は全行で確認する。最大 36 枠。8 枠以下では大きく表示する。

```sh
uv run --no-sync mv fx draft MATERIAL CHECK --sheet-only --brief --show-lines P02 --compare-layouts bottom top vertical-right
```

`--brief` は標準出力をテキストで短くする。単独のプレビューでは対象の先頭 36 行の表示コマ、カット、実高、縁と動きを含む範囲の上限（右・下は含まない）を表示。書き出しでは検査結果と見直す位置を表示する。機械処理では `--brief` を外して JSON を使う。

## 出力された MP4 の確認

- `verified` は全編復号、形式、尺、コマ数、カット数、歌詞の描画区間、保護枠との重なり数の要約。画像と歌詞の内容・好みは判定しない。`report.json` は技術記録。`--review` では行ごとの配置（時刻順）、実高、字幕の総コマ数と音声の照合を要約する。書き換えると記録のハッシュと合わなくなるので、追加の判断は別に残す。`draft.evidence.json` は行別記録とハッシュ（ローカルパスを含む）。
- `--review` では **MP4 から** `draft.jpg`（カット一覧）と `draft.lyrics.jpg`（各行の最初・中央・最後）を作る。各 36 枠・36 行まで均等抜粋。ラベルは絵の外。指定しなければ圧縮前のカット一覧のみ。
- `review` は実高の最小値（縁を除く描画時の値）、出入り一覧の省略行数、原音との照合結果。`audio.zero_lag_correlation` は同時刻の波形相関（無音等は `null`）、`rms_ratio` は実効値の比。48 kHz ステレオの共通区間で測る。音ずれの秒数・歌唱との同期・採否は判定しない。顔との重なりと読みやすさは一覧で、動きと音は動画で確認する。

## 素材をそろえる

`MATERIAL` に PCM の `audio.wav`、画像、下記 2 ファイル、`fonts/` に書体 1 つ（ttf / otf / ttc）を置く。書体は `--font FONT` でも指定できる。各リスト内の ID は一意にする。

`cuts.json` は 0 秒始まり。

```json
{"size":[1280,720],"fps":24,"cuts":[
  {"id":"gate","image":"gate.jpg","start_s":0,"move":"push_in","source_avoid":[[0.35,0.15,0.65,0.55]]},
  {"id":"room","image":"room.png","start_s":3,"move":"pan_left","in":"xfade","in_dur_s":0.5}
]}
```

- 寸法は 16～4096 の偶数、fps は 1～120。カット開始は `round(start_s * fps)`、総コマ数は `round(WAVサンプル数 * fps / レート)`。任意の `frames`・`duration_s` は音源照合用。
- 比率を保って全面に切り抜き、透明部は黒。`move` は `hold`（既定）、`push_in`・`pull_out`（倍率 1～1.07）、`pan_left`・`pan_right`・`pan_up`・`pan_down`（元画像の該当辺の 5%）。`in` は `cut`（既定）か `xfade`（直前の最終背景と混合、1 コマ以上・カット長未満）。

`lyrics.json` は WAV 先頭からの秒数。

```json
{"lines":[
  {"id":"P01","start_s":0.5,"end_s":2.6,"text":"朝の扉を開こう"},
  {"id":"P02","start_s":3.1,"end_s":5.8,"text":"風が呼んでいる","section":"chorus"}
]}
```

表示は `[ceil(start_s * fps), ceil(end_s * fps))`。1 コマ以上、重複なし、180 文字以内。縁付きで文字実高は画面高の 8% 以上、`chorus` は 12% 以上。長い行は自動改行と最大 2 割の横縮小を試す。収まらなければ `\n` か行分割する。

## 字幕を一括比較して試写する

1. `--sheet-only` で `layout.jpg` にカット×歌詞行の区間を最大 36 枠表示。全行の `line_layouts`（保護枠があれば `safe_placements` 付き）、`unsampled_lines` を返す。`--guides` は目盛りと枠。`--compare-layouts` は 1～6 候補（`auto` / `flow` / `slide` / 位置 / 配置 JSON）を並べ、候補別の重なり・位置変更を `candidates` に返す。
2. 必要なら `--layout positions.json` をプレビューと本番の両方に渡す。例は `{"line_placements":{"P02":"top"},"avoid":{"room":[[0.2,0.55,0.8,1]]}}`。位置は `bottom`（既定）、`top`、各々に `-left` / `-right` を付けた計 6 種。行 > カット別 `placements` > 素材の `placement` > 自動の順。
3. 顔のアップで上下に余白がないときは `{"line_placements":{"P02":"vertical-right"}}` で行全体を右端の縦書きにできる。左端は `vertical-left`。候補比較にも使える。明示改行は次の列へ。日本語向けの簡易組版で、字は上から下、列は右から左。長音・括弧等を回転し小書き仮名は右上へ寄せる。欧文も 1 字ずつ正立。縦書き専用字形や縦中横は未対応。縦書きの実高は行内の最大字高で測る。
4. 枠は `[左,上,右,下]`（0～1）。`avoid` は出力画面、`source_avoid` は元画像基準で切り抜きとカメラの移動を反映。素材と配置 JSON の枠は合算。顔の自動検出はしない。
5. 再出力は別フォルダーか `--force`。`draft.lyrics.jpg` がある出力先では `--review --force` で一緒に更新する。検査失敗時は直前の動画を残す。

### 動き・音声・検査出力

- `--lyric-motion flow`（既定）は全文を見せたまま左下から入り、左から明るくなり右上へ抜ける（各最大約 0.44 秒）。縦書きは上下に動き、読む順に発光する。同じ行では xfade の前の絵も含め保護枠を避ける共通位置を優先。`slide` は上下移動とカット別の配置。`review_points` は行内移動・行間の上下反転の時刻と空白コマ数。
- `draft.mp4` は H.264 yuv420p BT.709（`--crf` 0～51、既定 17）。`--encode-preset` は medium（既定）/ fast / faster。試写は `--encode-preset faster --crf 15` も選べる。画質と容量は変わる。音は 48 kHz 2ch AAC（`--audio-bitrate` 128k / 192k〈既定〉/ 256k / 320k）。原音は先頭から、音量変更・フェードなし。[圧縮時の再現性](../evaluations.md#本制作の入力を使った処理別の再計測)。
