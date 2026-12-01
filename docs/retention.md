# retention（視聴維持率を区間に重ねる・実験的）

公開した動画の視聴維持率（YouTube Analytics の値）を、曲の区間・歌詞の行・任意の区間に重ねて、
「どの区間で見るのをやめた人が多いか」を数字で並べる。検品（[inspect](inspect.md)）や書き出し前の検査（[gate](gate.md)）が見ない、
「単調」「後半が弱い」のような手戻りの手がかりを、視聴者の側の数字で補うための道具。

- 作品の良し悪し・採否・好みは判定しない。落ちた理由も推定しない（区間の中身・サムネイル・流入元・曲の長さなど、理由はいくつもある）。
- 何も送らない。API から値を取るのは人（下の「値の取り方」）。値はリポジトリに入れない（作品ごとの数字なので `projects/` か Drive に置く）。
- 実際の値ではまだ通していない（2026-12-01。合成の表のテストだけ）。最初の実際の値で、列名・刻み・`--by lyrics` の見え方を確かめて、この資料を直す。

## 使い方

```sh
uv run mv retention retention.json --analysis projects/song-a/analysis.json --table              # 曲の区間ごと
uv run mv retention retention.json --analysis projects/song-a/analysis.json --by lyrics --brief  # 歌詞の行ごと
uv run mv retention retention.csv --sections sections.json --duration 219.6 --out retention_sections.json
```

- 入力の表: YouTube Analytics API の応答の JSON（`columnHeaders` と `rows`）か、同じ列名の CSV。列は `elapsedVideoTimeRatio`（経過の割合 0〜1）・`audienceWatchRatio`（その時点の維持率。見直しがあると 1 を超える）・`relativeRetentionPerformance`（同じくらいの長さの動画と比べた相対の値。0〜1、0.5 が中央。無くてもよい）。
- 区間: `--analysis` はプロジェクトの `analysis.json` の `sections`（既定）か `lyrics`（`--by lyrics`。時刻の無い行は飛ばして数を warnings に書く）。`--sections` は `[{"label", "start", "end"}]`（秒。`start_s`・`end_s` も読む）の JSON か、`label,start,end` の CSV。
- 長さ: `--duration`（秒）。無ければ `analysis.json` の `audio.duration_s`、それも無ければ区間のいちばん遅い終わり。どれを使ったかは `duration_source` に書く。

## 出すもの

- 区間ごと: 入りと出の維持率（`watch_in`・`watch_out`）、落ち（`drop` = 入り − 出）、10 秒あたりの落ち（`drop_per_10s`）、相対の値の平均（`relative_mean`）、区間に入る表の点の数。
- `steepest_drops`（10 秒あたりの落ちが大きい 3 区間）と `rises`（維持率が上がった区間。見直し・巻き戻しの多い所）。
- `--table` は Markdown の表、`--brief` は 1 行。

約束（推定ではない）: 境目の維持率は表の点を直線でつないだ値。表の刻み（長さ ÷ 点の数。3 分半の曲で約 2 秒）の 2 倍より短い区間は、境目がほぼ補間なので `warnings` に書く。カットごと（1〜2 秒）の比べには細かさが足りない。

## 値の取り方（人が行う）

YouTube Studio の画面の書き出しは、動画ごとの要約の表で、位置ごとの維持率の曲線は入っていないことが多い（2026-12-01 に外部の資料で確かめた範囲。Studio で確かめてはいない）。
位置ごとの値は YouTube Analytics API の `reports.query` で取る（Google の API Explorer なら、自分のアカウントでログインして画面から実行できる）。

- `ids=channel==MINE`、`startDate`・`endDate`（公開日から今日まで）、`dimensions=elapsedVideoTimeRatio`、`metrics=audienceWatchRatio,relativeRetentionPerformance`、`filters=video==動画の ID`
- 返った JSON をそのままファイルに保存して `mv retention` に渡す。
- この手順は API の資料によるもので、実際の応答ではまだ通していない。

## 限界

- 維持率は視聴の合計で、誰がどこでやめたかは分からない。冒頭の落ちは、区間の中身より、サムネイルと題名からの期待との差で起きることが多い（推定。一般的な傾向）。
- 公開から日の浅い動画は値が少なく、ぶれる。
- Shorts は繰り返し再生で 1 を超えやすい。本編と同じ目で比べない。
