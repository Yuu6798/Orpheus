# 歌詞付き MV の下書き（`mv fx draft`）

試写用MP4（実験機能）。Node・ブラウザー不要。

```sh
uv sync --locked --extra fx
uv run --no-sync mv fx draft MATERIAL WORK --sheet-only --placement-pages --brief
uv run --no-sync mv fx draft MATERIAL WORK --review --brief --audio-bitrate 320k --encode-preset faster --crf 15
```

`WORK` は素材外。配布版は `orpheus-mv fx`。音と絵なら [mv song](../song.md)、納品は [本制作](lyric-mv.md)。

1. `layout.jpg` で顔と見せ場を確認。水色は上下、黄は縦書き、太枠が現在位置。図のみは `--placement-map`、両指定なしは字幕入り。
2. `layout.01.jpg` 等（最大6枚）で4配置。`!` は保護枠と重複、`N/A` は描画不可。旧ページがあれば別の出力先へ。
3. 書き出しに `--place-lines vertical-right P01 P02 --place-lines top P03` 等を追加。ID重複不可、配置JSONより優先。標準圧縮は末尾2指定を外す。

圧縮前の出入りは `CHECK/layout.jpg`（開始・中央・最後、最大36行。動画・音声は未検査）。

```sh
uv run --no-sync mv fx draft MATERIAL CHECK --sheet-only --motion-sheet --brief --show-lines P02 --place-lines vertical-right P02
```

配置図・比較・目盛りは別実行。通常はJSON、`--brief` は短文（先頭36行）。`@C`・`@L` はカット・行番号。`--show-lines` は行IDで抜粋。全行検査。

**歌詞をログに出せる場合**は配置確認に `--show-cues`。カット・歌詞（＊サビ）各36件。コマ区間と入力秒（カットは開始と切替長、歌詞は開始以上終了未満）。`notes` は各4件、行指定で省略。`focus` は表示のみ。続きや独自欄は素材を参照。

## 試写の確認とコピー

- 全編復号で形式・尺・コマ数を検査。`--review` は MP4 からカット `draft.jpg`（最大36枠）、歌詞 `draft.lyrics.jpg`（開始・中央・最後、最大36行）を抜粋。指定なしは圧縮前のカット一覧のみ。
- つなぎは `--review --cut-sheet`。`draft.cuts.jpg` に先頭・末尾（IN・END）とフェードの中間・最終・直後（MIX・FADE・CLEAR）。最大36カットを均等抜粋。`f` は0始まり。同じコマは1枠。1コマのフェードはMIXなし。対応は `review.cut_samples`。
- `review` は縁なし最小字高、波形相関（無音等は `null`）と実効値比（48 kHz ステレオ共通区間）。顔・可読性は目視、動き・同期は再生で確認。
- 動画・報告書・一覧を照合、空の `OUT` に `draft.mp4` と `report.json` を複製。送信・再圧縮・素材再検査なし。パス入りの `draft.evidence.json` は作業用。
- `--receipt` は複製操作を報告書に追記し、コピー先2点を再照合。SHA-256と項目数を表示。失敗時は残ったファイルを確認。
- `--tool` 道具、`--skipped` 未実施事項、`--note` メモをコピーに追記（各複数可）。共有前に内容を確認。

```sh
uv run --no-sync mv fx draft-copy WORK OUT --receipt --note "同期は試聴待ち"
```

## 素材をそろえる

`MATERIAL` に `audio.wav`（PCM）、画像、下記2表、`fonts/` に書体1つ（ttf/otf/ttc）。`--font FONT` も可。各表のIDは一意。

歌詞の漢字や表記を見直すときは `uv run --no-sync mv story kanji MATERIAL/lyrics.json words --font MATERIAL/fonts/caption.ttf` で候補を出します。書体名は実ファイルに合わせます。`words/index.html` で選び、`mv story apply-kanji` で別名に保存します。演出表を使っている場合は元の演出表から見直すと、引用とのずれも確認できます。[表記と引用の確認手順](../story.md)

全角空白が四角い字になる書体では、横 1 字幅の透明な余白か縦の空きマスを使い、補正した位置を記録します。ほかの文字の欠けは行と位置を確認して書体を替えます。静止画に重なる字幕を動かさないときは、`move` が `hold` でフェードのないカットに `"freeze_frame": true` を指定します。字幕の開始や終了がその途中にある場合は、先に表示区間をそろえます。

`cuts.json` は 0 秒始まり。

```json
{"size":[1280,720],"fps":24,"cuts":[
  {"id":"gate","image":"gate.jpg","start_s":0,"move":"push_in","source_avoid":[[0.35,0.15,0.65,0.55]]},
  {"id":"room","image":"room.png","start_s":3,"move":"pan_left","in":"xfade","in_dur_s":0.5}
]}
```

- 寸法は 16～4096 の偶数、fps は 1～120。開始は `round(start_s * fps)`、総コマ数は `round(WAVサンプル数 * fps / レート)`。`frames`・`duration_s` は照合用（任意）。
- 比率維持で全面表示。透明部は黒。`move` は `hold`（既定）、`push_in`・`pull_out`（倍率 1～1.07）、`pan_left`・`pan_right`・`pan_up`・`pan_down`（元画像の該当辺の 5%）。`in` は `cut`（既定）か `xfade`（直前の最終背景と混合、1 コマ以上・カット長未満）。

`lyrics.json` はWAV先頭からの秒数。

```json
{"lines":[
  {"id":"P01","start_s":0.5,"end_s":2.6,"text":"朝の扉を開こう"},
  {"id":"P02","start_s":3.1,"end_s":5.8,"text":"風が呼んでいる","section":"chorus"}
]}
```

表示は `[ceil(start_s * fps), ceil(end_s * fps))`。1 コマ以上、重複なし、180 文字以内。縁付き。文字実高は画面高の8%以上、`chorus` は12%以上。自動改行・最大2割の横縮小で収まらなければ `\n` か行分割。

## 字幕を一括比較して試写する

1. 通常の `--sheet-only` はカット×行を最大36枠表示。全行の `line_layouts`（保護枠があれば `safe_placements`）、`unsampled_lines` を返す。`--guides` は目盛りと枠。`--compare-layouts` は1～6候補（`auto` / `flow` / `slide` / 位置 / 配置JSON）の重なりと移動を `candidates` に返す。`--place-lines` は別実行。
2. `--layout positions.json` は確認と本番に指定。例 `{"line_placements":{"P02":"top"},"avoid":{"room":[[0.2,0.55,0.8,1]]}}`。横書きは `bottom`（既定）、`top` と各 `-left` / `-right` の6種。行 > カット別 `placements` > 素材の `placement` > 自動。
3. 縦書きは `vertical-left` / `vertical-right`。上から下、列は右から左、明示改行で次の列。長音・括弧等を回転、小書き仮名は右上、欧文も1字ずつ正立。縦書き専用字形と縦中横は未対応。実高は行内の最大字高。
4. 枠は `[左,上,右,下]`（0～1）。`avoid` は出力画面、`source_avoid` は元画像基準で切り抜きとカメラの移動を反映。素材と配置 JSON の枠は合算。
5. 再出力は別フォルダーか `--force`。既存の一覧も同じ指定（`--review`、必要なら `--cut-sheet`）で更新。検査失敗時は直前の動画を保持。

### 動き・音声・検査出力

- `--lyric-motion flow`（既定）は全文を見せたまま左下から入り、左から明るくなり右上へ抜ける（各最大約 0.44 秒）。縦書きは上下に動き、読む順に発光する。同じ行では xfade の前の絵も含め保護枠を避ける共通位置を優先。`slide` は上下移動とカット別の配置。`review_points` は行内移動・行間の上下反転の時刻と空白コマ数。
- `draft.mp4` は H.264 yuv420p BT.709（`--crf` 0～51、既定 17）。`--encode-preset` は medium（既定）/ fast / faster。速さに応じて画質と容量も変わる。音は 48 kHz 2ch AAC（`--audio-bitrate` 128k / 192k〈既定〉/ 256k / 320k）。先頭から音量変更・フェードなし。[圧縮時の再現性](../evaluations.md#本制作の入力を使った処理別の再計測)。
