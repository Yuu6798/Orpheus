# 手元の曲で歌詞付き MV を作る

`mv song` は音源、歌詞、静止画をまとめて受け取り、試写できる MP4 と編集用の時刻表を作ります。ネット接続や Node は導入後の書き出しに不要です。位置付けは実験的です。

## まず 12 秒試す

リポジトリのルートで実行します。出力先には新しいフォルダーか空のフォルダーを指定します。PowerShell の `mv` は別のコマンドを指すため `uv run --no-sync mv` と書きます。

```sh
uv sync --locked --extra fx
uv run --no-sync mv song projects/first --demo --size 640x360
```

`projects/first/master.mp4` を再生します。デモの音、風景 3 枚、短い英語の文はローカルで組み立てます。既知の表示時刻を使う合成例で、歌声は含みません。

## 自分の音源で試写する

```sh
uv run --no-sync mv song projects/test --audio song.wav --lyrics words.lrc --image sea.jpg --image sky.png
```

`projects/test/preview.mp4` で音と文字を確認します。`sheet.jpg` は場面の一覧です。入力は読み取り専用で扱い、出力先には画像、正規化した音源、歌詞の連番、設定、検査記録が残ります。素材が含まれるフォルダー全体を公開しないでください。

- 歌詞は UTF-8 で保存します。LRC は 1 行に開始時刻 1 つ。時刻だけの行で終了を指定できます。offset は事前に時刻へ反映してください。
- 時刻がなければ `--lyrics words.txt` を使えます。空行を除き、行数で均等に分けた仮置きです。発音の推定は行いません。
- 既存の `timings.json` や `[{"text":"窓を開けて","start":0.5,"end":3.8}]` の JSON も使えます。時刻は音源の先頭からの秒です。
- 日本語はローカルの日本語フォントを探します。文字が足りない場合は `--font "書体のパス"` を指定します。長い行は 2 段まで折り返し、収まらない場合は該当行を示して止まります。

```text
[00:00.50]窓を開けて
[00:03.80]
[00:04.20]遠くの海へ
[00:07.50]
```

## 時刻を直して書き出す

`timings.json` の各行の `start_s` と `end_s` を音に合わせて調整します。音源の照合に使う `audio_sha256` は残します。行同士は重ねず、曲の中に収めます。開始はフレームの先頭に切り下げ、実際の文字表示を測るために次の行の前に最低 1 コマの空白を取ります。隣の行に合わせて終了を短くした行番号は `result.json` の `timing.blank_before_next` に記録します。

時刻と本文を確認したら、同じ素材と調整したファイルで別の出力先に書き出します。

```sh
uv run --no-sync mv song projects/final --audio song.wav --lyrics projects/test/timings.json --image sea.jpg --image sky.png --reviewed
uv run --no-sync mv workflow check projects/final/workflow.json
```

`--reviewed` は利用者が試聴し、時刻を確認したことを表す指定です。`.txt` に直接付けることはできません。確認後の動画は `master.mp4` です。

## 見た目と進行

| 指定 | 作用 |
|---|---|
| `--image` | 指定順に均等に時間を分け、ゆっくり寄り引きして画面全体に表示。縦横比が違うと中央を基準に端を切り取ります。 |
| `--size 720x1280` | 縦動画。省略時は最初の絵に合わせて横 1280×720 または縦 720×1280。各辺 144〜4096 の偶数。 |
| `--fps 24` | 既定は 24。1〜60 の整数。 |
| `--anchor upper` | 歌詞を上に配置。中央は `center`、下は `lower`（既定）。 |
| `--motion float` | 穏やかな出現。弾む `impact`、拍で拡縮する `echo`、静止する `still` も選べます。文字の順次表示は行の長さから作る演出です。 |
| `--bpm 120` | 0 秒を拍頭にした既知のテンポを使います。指定がなければ拍の照合を省略し、演出上の拍は 120 BPM です。 |
| `--quiet`、`--json` | 進捗の非表示、機械向けの結果。エラーも扱う場合は `mv --response-json song …` を使います。 |

## 確かめたこと

合成音と静止画の通し例、テキストから試写して修正した時刻で縦に書き出す試験、手元の実曲 1 曲（110.44 秒、19 行、画像 3 枚）の全尺試写を行いました。実曲の試写では確認と作品採用を保留しています。

[fx の工程](recipes/lyric-mv.md)で、計画、透過 PNG の実表示、背景描画、合成、音付け、同じ入力での工程確認を実行します。`result.json` の `technical_pass` は動画ファイルの技術検査です。時刻未確認の試写は `workflow: incomplete` のままです。確認後は最終動画の gate と末尾検査も実行します。拍の照合を省略すると `complete_with_omissions` になります。`accepted` は常に false です。

歌声と口の細かな同期には [リップシンク](lipsync.md)、文字別の歌い出しや顔を避ける配置には [リリックモーション](lyric-motion.md) を使います。
