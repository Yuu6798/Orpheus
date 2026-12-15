# 歌詞付き MV の下書き（`mv fx draft`）

カット表・時刻付き歌詞・画像・音源から試写用 MP4 を作る。実験的。Node・ブラウザー不要。

```sh
uv sync --locked --extra fx
uv run --no-sync mv fx draft MATERIAL WORK --sheet-only --placement-pages --brief
uv run --no-sync mv fx draft MATERIAL WORK --review --brief --audio-bitrate 320k --encode-preset faster --crf 15
```

`WORK` は素材の外。インストール版は `orpheus-mv fx`。音と絵だけなら [mv song](../song.md)、納品は [本制作](lyric-mv.md)。

1. `layout.jpg` で顔・見せ場を確認。縁と動きを含む枠が水色なら横書き、黄なら縦書き、太枠が現在位置。迷う行の ID に対応する `layout.01.jpg` などを開く。各段は同じコマに下・上・右縦・左縦の字幕を描いた例。`!` は保護枠との重なり、`N/A` は描画不可。
2. 狭い行には書き出し時に `--place-lines vertical-right P01 P02` や `--place-lines top P03` を追加。同一 ID は一度だけ。配置 JSON より優先。圧縮を標準に戻すなら最後の 2 オプションを外す。
3. 図だけなら `--placement-pages` を `--placement-map` に替え、現在の配置で文字を描くなら両方とも外す。例は歌詞のある抜粋だけ、最大 6 枚。以前のページが残るときは別の出力先を使う。特定の行や独自の配置を拡大比較するには次の手順を使う。`--compare-layouts` は配置図や `--place-lines` と併用しない。

```sh
uv run --no-sync mv fx draft MATERIAL CHECK --sheet-only --brief --show-lines P02 --compare-layouts bottom top vertical-right
```

`--brief` は短文（先頭 36 行）。通常は JSON。図の `@C`・`@L` はカット・行番号。元の ID を `--show-lines` に渡すと抜粋し 8 枠以下なら拡大。全行を検査する。

## 試写の確認とコピー

- 全編を復号し、形式・尺・コマ数・字幕区間を確認。`--review` は MP4 から `draft.jpg`（カット）、`draft.lyrics.jpg`（行の最初・中央・最後）を均等抜粋（各 36 枠・36 行まで）。指定なしは圧縮前のカット一覧のみ。
- `review` は最小実高（縁なし）、原音との同時刻の波形相関（無音等は `null`）と実効値比。48 kHz ステレオの共通区間で測る。顔・読みやすさは一覧で、動き・歌との同期は動画で確認する。
- 確認メモを添える場合は次の 1 行。`WORK` の技術記録と動画・報告書・一覧を照合し、空の `OUT` に `draft.mp4` と `report.json` を複製する。`--note` は複数回可。送信や再圧縮、元素材の再検査はしない。パスを含む `draft.evidence.json` は作業用。共有前にメモと警告も確認する。

```sh
uv run --no-sync mv fx draft-copy WORK OUT --note "次の試写で歌との同期を確認"
```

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
2. 必要なら `--layout positions.json` をプレビューと本番の両方に渡す。例は `{"line_placements":{"P02":"top"},"avoid":{"room":[[0.2,0.55,0.8,1]]}}`。横書きは `bottom`（既定）、`top`、各々に `-left` / `-right` を付けた計 6 種。行 > カット別 `placements` > 素材の `placement` > 自動の順。
3. 左右の縦書きは `vertical-left` / `vertical-right`。明示改行は次の列へ。日本語向けの簡易組版で、字は上から下、列は右から左。長音・括弧等を回転し小書き仮名は右上へ寄せる。欧文も 1 字ずつ正立。縦書き専用字形や縦中横は未対応。縦書きの実高は行内の最大字高で測る。
4. 枠は `[左,上,右,下]`（0～1）。`avoid` は出力画面、`source_avoid` は元画像基準で切り抜きとカメラの移動を反映。素材と配置 JSON の枠は合算。
5. 再出力は別フォルダーか `--force`。`draft.lyrics.jpg` がある出力先では `--review --force` で一緒に更新する。検査失敗時は直前の動画を残す。

### 動き・音声・検査出力

- `--lyric-motion flow`（既定）は全文を見せたまま左下から入り、左から明るくなり右上へ抜ける（各最大約 0.44 秒）。縦書きは上下に動き、読む順に発光する。同じ行では xfade の前の絵も含め保護枠を避ける共通位置を優先。`slide` は上下移動とカット別の配置。`review_points` は行内移動・行間の上下反転の時刻と空白コマ数。
- `draft.mp4` は H.264 yuv420p BT.709（`--crf` 0～51、既定 17）。`--encode-preset` は medium（既定）/ fast / faster。速さに応じて画質と容量も変わる。音は 48 kHz 2ch AAC（`--audio-bitrate` 128k / 192k〈既定〉/ 256k / 320k）。原音は先頭から、音量変更・フェードなし。[圧縮時の再現性](../evaluations.md#本制作の入力を使った処理別の再計測)。
