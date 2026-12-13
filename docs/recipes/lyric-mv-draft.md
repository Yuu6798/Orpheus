# 歌詞付き MV の下書き（`mv fx draft`）

カット表と歌詞の時刻が決まったら、まず字幕の位置を一覧で見て、次に音付きで試写する。背景の動き・つなぎ・歌詞・音声を一度に書き出す。ローカルで動き、Node とブラウザーは不要。実験的な機能。

```sh
uv sync --locked --extra fx
uv run --no-sync mv fx draft MATERIAL OUT --sheet-only
uv run --no-sync mv fx draft MATERIAL OUT
```

インストール版では `fx` を含む環境で `orpheus-mv fx draft MATERIAL OUT`。`OUT` は素材フォルダーの外を指定する。手元に音源と画像だけがある場合は [mv song](../song.md)、各工程を編集して納品まで進める場合は [本制作の手順](lyric-mv.md) へ。

## 素材をそろえる

`MATERIAL` に `audio.wav`（PCM）、静止画、`cuts.json`、`lyrics.json` を置く。歌詞を描ける書体を `fonts/` に 1 ファイル（ttf / otf / ttc）置くか、`--font FONT` で指定する。以下は 6 秒の WAV を使う例。

`cuts.json` は時刻順に書き、先頭を 0 秒にする。画像は素材内の相対パスで指定する。

```json
{
  "size": [1280, 720], "fps": 24,
  "cuts": [
    {"id": "gate", "image": "gate.jpg", "start_s": 0, "move": "push_in"},
    {"id": "room", "image": "room.png", "start_s": 3, "move": "pan_left",
     "in": "xfade", "in_dur_s": 0.5, "avoid": [[0.2, 0.55, 0.8, 1]]}
  ]
}
```

- 幅と高さは 16～4096 の偶数。fps は 1～120。総コマ数は WAV の長さと fps から計算する。任意の `frames` と `duration_s` は音源との照合用。各カットの開始は最寄りのコマで、最後のカットは音源の末尾まで続く。
- `move` は `hold`（既定）、`push_in`、`pull_out`、`pan_left`、`pan_right`、`pan_up`、`pan_down`。画像は画面を覆うように拡大・縮小し、はみ出す部分を切り取る。透明部分の下地は黒。
- `in` は `cut`（既定）または `xfade`。後者は 2 カット目以降で直前の背景の最終コマから溶け込ませる。`in_dur_s` は 1 コマ以上、次の境界までの長さ未満にする。

`lyrics.json` は WAV の先頭を 0 秒として秒単位で指定する。

```json
{
  "lines": [
    {"id": "P01", "start_s": 0.5, "end_s": 2.6, "text": "朝の扉を開こう"},
    {"id": "P02", "start_s": 3.1, "end_s": 5.8, "text": "風が呼んでいる", "section": "chorus"}
  ]
}
```

カットと歌詞には各リスト内で一意の `id` が必要。歌詞は開始を含み終了を含まない。1 コマ以上表示し、別の歌詞と同時に出さない。1 件 180 文字以内。文字そのものの高さは画面の 8% 以上、`section` が `chorus` のときは 12% 以上。長い行は自動改行と最大 2 割の横方向の縮小を試す。収まらない場合は `\n` で改行するか行を分ける。

## 字幕を直して試写する

1. `--sheet-only` の `OUT/layout.jpg` で配置を見る。最大 36 カットから各 1 コマを選ぶ。全行、切り替えの瞬間、動きの確認には動画も使う。
2. 隠したくない範囲はカットの `avoid` に、**出力画面**を基準にした 0～1 の `[左, 上, 右, 下]` の配列で指定する。指定があれば重なりが最も小さい候補を選ぶ。顔の自動検出は行わない。
3. 位置を固定するなら、カットの `placement` か別ファイルを使う。例の `room` だけを上にするには `{"placements":{"room":"top"}}` を `positions.json` として保存し、上の両コマンドに `--layout positions.json` を付ける。別ファイルが優先。位置は `bottom`（既定）、`top`、`bottom-left`、`bottom-right`、`top-left`、`top-right`。
4. 同じ出力を作り直すときは別の出力先か `--force` を使う。動画の検査に失敗した場合は直前の動画を残す。一覧だけの実行で動画は置き換わらない。

音付きの `draft.mp4`（H.264 / AAC）、確認用の `draft.jpg`、確認と省略事項の `report.json`、入力のハッシュと行ごとの描画範囲を記録した `draft.evidence.json` が出る。`--crf` は 0～51（既定 17）。記録にはローカルのパスを含む。

`technical_pass` は復号、形式、コマ数と描画記録などの確認。`warnings` で保護範囲との重なりを確認し、動画を再生して読みやすさ・動き・歌唱との同期を判断する。下書きの採用は `human_review: pending` のまま。工程別の証拠が必要な制作は [fx のレシピ](lyric-mv.md) に進む。
