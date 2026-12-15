# 歌詞付き MV の下書き（`mv fx draft`）

カット表と歌詞時刻から、字幕配置の一括比較と音付き試写 MP4 を書き出す。背景の動き・つなぎ・歌詞・音声を一度に合成し、Node とブラウザーは不要。実験的な機能。

```sh
uv sync --locked --extra fx
uv run --no-sync mv fx draft MATERIAL OUT --sheet-only --compare-layouts auto bottom top --guides
uv run --no-sync mv fx draft MATERIAL OUT --audio-bitrate 320k
```

1 回目で全歌詞行と候補配置を 1 枚の `OUT/layout.jpg` に並べて比べ、2 回目で音付き MP4 の書き出しと復号検査まで終える。インストール版は `orpheus-mv fx draft MATERIAL OUT`。`OUT` は素材フォルダー外を指定する。音源と画像のみの場合は [mv song](../song.md)、工程別編集と納品は [本制作の手順](lyric-mv.md) へ。

## 素材をそろえる

`MATERIAL` に `audio.wav`（PCM）、静止画、`cuts.json`、`lyrics.json` を置く。書体を `fonts/` に 1 ファイル（ttf / otf / ttc）置くか `--font FONT` で指定する。

```json
{
  "size": [1280, 720], "fps": 24,
  "cuts": [
    {"id": "gate", "image": "gate.jpg", "start_s": 0, "move": "push_in",
     "source_avoid": [[0.35, 0.15, 0.65, 0.55]]},
    {"id": "room", "image": "room.png", "start_s": 3, "move": "pan_left",
     "in": "xfade", "in_dur_s": 0.5, "avoid": [[0.2, 0.55, 0.8, 1]]}
  ]
}
```

- 幅・高さは 16～4096 の偶数、fps は 1～120。総コマ数は `round(WAVサンプル数 * fps / レート)`（有理数計算）。各カットは 0 始まりで `[round(start_s * fps), 次カット開始)`、最終カットは総コマ数末尾まで続く。任意の `frames` と `duration_s` は音源照合用。
- `move` は `hold`（既定）、`push_in`、`pull_out`、`pan_left`、`pan_right`、`pan_up`、`pan_down`。画面を覆うように拡大・縮小して切り抜き、透明部の下地は黒。
- `in` は `cut`（既定）または `xfade`（2 カット目以降、直前カットの最終背景コマから `in_dur_s` 秒溶け込む。1 コマ以上・次境界未満）。

`lyrics.json` は WAV 先頭を 0 秒として秒単位で指定する。

```json
{
  "lines": [
    {"id": "P01", "start_s": 0.5, "end_s": 2.6, "text": "朝の扉を開こう"},
    {"id": "P02", "start_s": 3.1, "end_s": 5.8, "text": "風が呼んでいる", "section": "chorus"}
  ]
}
```

カット・歌詞は各リスト内で一意の `id` が必要。歌詞の表示コマは `[ceil(start_s * fps), ceil(end_s * fps))`（1 コマ以上、同時表示なし、180 文字以内）。文字実高は画面の 8% 以上（`section: "chorus"` は 12% 以上）。長い行は自動改行と最大 2 割の横縮小を試し、収まらなければ `\n` か行分割する。

## 字幕を一括比較して試写する

1. 単独の `--sheet-only`（および本番の `draft.jpg`）でも、同一カット内の短い歌詞を含め**カット×歌詞行ごとの区間**（36 枠まで、超過時は均等抜粋）を描く。標準出力に全行の `line_layouts`（保護枠がある行は非重複の `safe_placements` 付き）と `unsampled_lines` を返し、`--guides` を足すと出力画面 `0.2 / 0.4 / 0.6 / 0.8` の目盛りと保護枠を重ねる。`--compare-layouts auto bottom top` を併用すると 1～6 候補（`auto` / `flow` / `slide` / 6 位置名 / 配置 JSON）を一度に比較し、`candidates` に重なり数や移動数を返す。
2. 隠したくない顔や見せ場の保護枠は 2 通り指定できる（顔の自動検出は行わない）。`avoid` は**出力画面基準** `0～1` の `[左, 上, 右, 下]`（`--guides` の目盛りで読む）。`source_avoid` は**元画像基準** `0～1` の `[左, 上, 右, 下]`（`mv fx guides` 等で読む）で、アスペクト比切り抜きと歌詞表示中のカメラ移動区間に追従して出力画面へ自動投影する。元のカット表を保つには `positions.json` に `{"avoid":{...},"source_avoid":{...}}` と書く（両方合算）。
3. 行途中で位置を固定するには `positions.json` に `{"line_placements":{"P02":"top"}}`、カット単位は `{"placements":{"room":"top"}}` を書き `--layout positions.json` を渡す。優先順は行 > カット > 素材 `placement` > 自動。位置は `bottom`（既定）、`top`、`bottom-left`、`bottom-right`、`top-left`、`top-right`。
4. 同じ出力先の再生成は `--force` を使う。検査失敗時は直前の動画を残し、`--sheet-only` で動画は置き換わらない。

### 動き・音声・検査出力

- `--lyric-motion flow`（既定）は左下から入り左から順に明るくなり、行末は右上へ抜ける（出入り各最大約 0.44 秒、カット跨ぎでも動きは継続）。自動配置は行が跨ぐ全カット（`xfade` 中の直前絵を含む）で保護枠を避けられる共通位置を優先する。`slide` は上下移動のみでカット別自動配置。
- `review_points` は行内の位置変化（`within_line`）と行間の上下反転（`between_lines`）の時刻 `at_s`・`frame`・`blank_frames` を返す。
- 出力は `draft.mp4`（H.264 `yuv420p` BT.709 / 48 kHz 2ch AAC）、`draft.jpg`、`report.json`、`draft.evidence.json`（ローカルパスを含む）。`--crf` は 0～51（既定 17）、`--audio-bitrate` は `128k` / `192k`（既定）/ `256k` / `320k`（書き出し後の音声再エンコード不要）。音声は WAV 先頭 0.0 秒から無加工で同期し、音声フェードは一切追加しない。同じ入力でも[スレッド数で MP4 が変わる場合がある](../evaluations.md#本制作の入力を使った処理別の再計測)。
- 本番実行の標準出力 `verified` に復号検査済みの形式・BT.709・音声原点 `0.0` 秒・フェード無追加・音源尺と復号尺・コマ数・カット数と境界数・描画歌詞行数・`avoid_overlaps`・丸め規則が返るため、追加の `ffprobe` や `draft.evidence.json` 読込は不要。下書き採否は `human_review: pending` のまま動画を試聴して判断する。本制作は [fx のレシピ](lyric-mv.md) へ。
