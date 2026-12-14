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

1. `--sheet-only` の `OUT/layout.jpg` で配置を見る。最大 36 カットから各 1 コマを選ぶ。表示しきれない歌詞も全行の配置を調べ、保護範囲との重なりと、見直す時刻を標準出力に示す。
2. 隠したくない範囲はカットの `avoid` に、**出力画面**を基準にした 0～1 の `[左, 上, 右, 下]` の配列で指定する。元のカット表を保つには、次の `positions.json` に `{"avoid":{"room":[[0.2,0.55,0.8,1]]}}` と書く。両方に指定した範囲を合わせて使う。顔の自動検出は行わない。
3. 同じ行の途中で読む場所を変えたくないときは、`positions.json` に `{"line_placements":{"P02":"top"}}` を保存し、上の両コマンドに `--layout positions.json` を付ける。カット単位なら `{"placements":{"room":"top"}}`。両方を指定でき、優先順は行、カット、素材の `placement`、自動配置の順。位置は `bottom`（既定）、`top`、`bottom-left`、`bottom-right`、`top-left`、`top-right`。
4. 同じ出力を作り直すときは別の出力先か `--force` を使う。動画の検査に失敗した場合は直前の動画を残す。一覧だけの実行で動画は置き換わらない。

### 行の入りと終わりを動画で見る

既定の `--lyric-motion flow` は横書きの全文を保ち、左下から定位置に落ち着く間に文字を左から順に明るくする。行末では右上へ抜ける。出入りは各約 0.44 秒までで、短い行では短縮する。1 コマだけの行は静止。カットが変わっても同じ行の動きは最初からやり直さない。

- 自動配置は、同じ行に関わるカットを通じて `avoid` を避けられる位置を優先する。溶け込み中は直前の絵も対象。共通の空きがなければ各カットで重なりが最も小さい位置を選ぶ。
- 上下移動だけにする場合は `--lyric-motion slide`。従来のカットごとの自動配置を使う。どちらでも行単位で位置を固定できる。
- `review_points` は、行の途中で指定位置が変わるコマ（`within_line`）と、次の行で上と下が入れ替わるコマ（`between_lines`）。`at_s` は変更後の最初の秒、`frame` は 0 始まりのコマ、`blank_frames` は直前の空白コマ数。例えば `at_s` が 12 なら 11 秒ごろから再生し、目で追えるかを確かめる。左右だけが変わる行間や、文字の出入りの動きは含まない。
- `--sheet-only` は `warnings` と `review_points` を各 6 件まで表示し、総数を `warning_count` と `review_point_count` に示す。動画を作ると `draft.evidence.json` に全件と、行内で位置が変わる行の ID（`repositioned_lines`）が残る。

音付きの `draft.mp4`（H.264 / AAC）、確認用の `draft.jpg`、確認と省略事項の `report.json`、入力のハッシュと行ごとの描画範囲を記録した `draft.evidence.json` が出る。`--crf` は 0～51（既定 17）。記録にはローカルのパスを含む。

同じ試写を後で見比べるときは、元の MP4 と記録を残し、別の出力先に書き出す。入力が同じでも、[圧縮に使うスレッド数の違いで MP4 が変わる場合がある](../evaluations.md#本制作の入力を使った処理別の再計測)。

`technical_pass` は復号、形式、コマ数と描画記録などの確認。`warnings` で保護範囲との重なりを確認し、動画を再生して読みやすさ・動き・歌唱との同期を判断する。下書きの採用は `human_review: pending` のまま。工程別の証拠が必要な制作は [fx のレシピ](lyric-mv.md) に進む。
