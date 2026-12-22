# 語の時刻から発音の下書きを作る（mv mora-draft）

語ごとの発音区間を読みのモーラ数で等分する。[実曲3曲で読み・休符の修正と音価指定を確認した](production-checks.md#発音と口形)。必要に応じて音声の変化点で語内の境界を微調整できる。漢字の読みや区間内の歌い方は自動判定しない。
[合成例](../examples/lipsync/words.json) で「空」を2音に分け、「へ」の前に休符を残す。

```sh
uv run mv mora-draft examples/lipsync/words.json --out projects/reading
uv run mv lipsync projects/reading/timing.json --fps 24 --frames 54 --out projects/voice
```

## 語の時刻を試聴して直す

保存済みの Suno の整列結果があれば、[アダプタ](adapters.md) の `--words-output` に
`--word-ends` を付ける。切り出し前の音源と Suno が同じ時間軸なら次の例のようにする。

```sh
uv run python scripts/suno_align.py --suno suno.json --analysis projects/song/work/analysis.raw.json --source-offset-s 0 --output projects/song/work/align.json --words-output projects/song/work/words.json --word-ends
uv run mv mora-draft projects/song/work/words.json --audio projects/song/work/audio/clip.wav --out projects/listen
```

1. `review.json` の `issues` を見る。行と語の番号は1始まり。`blocking` が真の項目が先に並ぶ。
   任意の `--audio` には台本と同じ時間軸の音源を指定する（PCM WAV はそのまま、MP3・FLAC などは WAV に直して読む。元の WAV があればそれを使う）。時刻が分かる要確認行だけ前後0.5秒を含む WAV に切り出す。
   `clips` の `start` を試聴中の経過秒に足すと台本の秒になる。時刻のない行は前後の行の間をまとめて試聴できる
   （`line` から `last_line`）。前後の手掛かりもない行は切り出さない。
2. `review.json` の `lines` を編集する。漢字などで `reading` が null の語には歌った読みをかな、または `["so", "ra"]` のように入れる。
   助詞や長音も聴いて直す。語の開始秒は `t`、終了秒は `end`。語の間は休符になる。
   語時刻のない行や細かく直す行は、行に直接 `"mora": [["so", 0.25, 0.5], ["ra", 0.5, 1.0]]` のように**行全体**を指定する。指定した行では語の時刻を使わない。
3. 次のコマンドで別名に作り直す。初回の `suggestion` は読めた範囲の提案で毎回再計算する。残したい時刻は `mora` に移す。

```sh
uv run mv mora-draft projects/listen/review.json --out projects/corrected
```

終了コード0は確認用の出力に成功したことを示す。`status` が `needs_edits` なら要修正箇所があり、
部分的な `timing.json` は出さない。このとき `timing_written` は偽、`timing` は null、`blocking_codes` に理由が並び、
`note` に `timing.json` を書いていないことを明示する。`draft` なら全行の `timing.json` を試聴と照合し、[mv lipsync](lipsync.md) へ渡す。
歌詞の確認状態は変更しない。既存の出力先には上書きしない。

## 音声から語内の境界を微調整する

```sh
uv run --no-sync mv mora-draft words.json --audio song.wav --acoustic-snap --out snapped
```

`--acoustic-snap` は任意です。台本と同じ時間軸の PCM WAV（モノラルまたはステレオ、8・16・24・32 bit、4〜384 kHz）が必要です。
既存の NumPy で等分境界の周辺だけを解析します。促音や m・b・p の前では音量が下がる位置、ほかの子音や促音の後では短時間スペクトルや音量が急に立ち上がる位置を探します。直前の音が弱まり、高い周波数の雑音に切り替わるときは、その直後に強くなる母音よりも先にある子音の候補を優先します。短い打音を拾いにくくするため、閉鎖前の音の持続と、立ち上がり後に音量の増加や周波数構成の変化が残るかも調べます。根拠が続かない山は `transient` として保留します。隣り合う区間が短くなりすぎない組合せを動的計画法で選びます。

- 語の両端、語間の休み、手で確定した行の `mora` は維持します。移動は最大80ミリ秒か等分尺の40%の小さい方まで、各区間は等分尺の45%以上です。
- 等分尺が60ミリ秒未満、補間された語時刻、音源範囲外、母音・長音の継続、根拠が弱いか複数の山が競合する場合は等分を保ちます。等分との差が8ミリ秒以内の山にも動かしません。
- `review.json` の `acoustic_snap.changes` に行・語・境界の番号（1始まり）、`from` と `to`（秒）、`delta_ms`、`kind`（`closure` または `attack`）が残ります。`retained` は動かさなかった自動下書きの語内境界数です。読みや時刻に問題があるときは、従来どおり修正後に `timing.json` を作ります。
- 伴奏の打点にも反応し得ます。発音の正解や手直しの削減を保証しません。試聴して残したい行は `suggestion` を確認・修正して `mora` に移してください。再実行で音響候補を使うには同じ音源とオプションを指定します。

## 歌声と音価を使う場合

```sh
uv run --no-sync mv mora-draft words.json --audio song.wav --singing-snap --out singing
```

`--singing-snap` は歌声向けの別候補です。`--acoustic-snap` と同じ PCM WAV と移動上限を使い、両方を同時には指定できません。倍音の弱まりや子音の後に声が続くかを調べ、単発の打音やフェードで動きにくくします。`review.json` の `acoustic_snap.mode` は `singing`、`changes` の `kind` には `consonant` も入ります。伴奏を分離する機能はありません。等分から離れた境界は直しきれず、動かした箇所でも誤差が増えることがあります。

音符の長さが分かる語だけ、`words` の各要素に `mora_weights` を追加できます。例の「そら」は0.9秒を1対2に分け、境界を1.3秒に置きます。

```json
{"text":"空","reading":["so","ra"],"t":1.0,"end":1.9,"mora_weights":[1,2]}
```

- 語の両端を保ち、モーラごとに正で有限の数を1個ずつ使います。既存の楽譜や台本から比率を指定します。楽譜の読み込みや音符と歌詞の対応付けは行いません。
- 手で明示した行の `mora` を最優先し、そのほかは `mora_weights` がある語だけ比率を使います。残る語だけ音響処理または等分に回します。音価を使った語の数は `weighted_words` です。自動計算した部分は引き続き要試聴です。

### 連母音と長音の見直し

「青い」の「あ・お・い」や「キー」の「き・い」は、子音の立ち上がりだけでは切れ目が決まりません。`--singing-snap` はこの語内境界を等分の位置に残します。CLI の `acoustic_snap.vowel_words` と `vowel_boundaries` は、見直せる語と境界の数です。該当時だけ `review.json` の `acoustic_snap.vowel_review` に場所を記録します。

```json
[{"line":1,"word":2,"different":[1,2]},{"line":2,"word":1,"same":[1]}]
```

`line`、`word`、境界番号はすべて1始まりです。上の例では1行目の2語目で、第1・第2モーラの直後を確認します。`different` は母音が変わる場所、`same` は同じ母音が続く場所です。「ー」は直前の母音に展開します。「おう」「えい」なども入力の読みで区別し、実際に伸ばした長さは推定しません。語をまたぐ境界、撥音・促音の隣、明示した `mora` や `mora_weights` は対象外です。この記録だけで問題件数や試聴用 WAV は増えません。

譜面や歌い方から音価が分かるときは、該当する語に比率を書き、`review.json` を入力にして別の出力先で再実行します。例えば「あ・お・い」を1対2対1で歌う語には `"mora_weights":[1,2,1]` を指定します。比率はその語全体に適用されます。音価が分からない場合は等分から試聴し、必要なら行の `mora` を直します。譜面の長さと実際の歌い出しがずれることもあります。

## 入力と注意点

- `lines` または配列そのものを使う。各行の `words` の `text` をつなぐと元の `text` になること。行や語の空白は照合時に無視する。空白だけの語は休符として扱い、読みや長さゼロでは止めない。
  既に切り出し後の秒なので `offset_s` は再適用しない。`--word-ends` を使わず語の `end` を省いた場合は
  次の語の開始か行の `end` で仮に埋め、件数を `inferred_ends` に出す。休符が長音になり得るので要確認。明示的な null は補わない。
- かなは語ごとに変換する。拗音は1音、撥音は `n`、促音は `Q`、長音符は直前の母音として1音に数える。空白と句読点は除く。
  語をまたぐ長音符などは読みを指定する。`reading: []` は意図して歌わない語に限る。
- 読みが必要な語、時刻不明、長さゼロ、逆転、重複、行の不一致は修正する。推定した語や1音2秒超の区間は試聴の目印で、下書きは作れる。
  歌詞と整列結果の行数が違うと全行に語時刻が付かないことがある。対応が確認できるまで行を自動でずらさない。

## 確かめたこと

非公開の実曲1曲で、採用テイクの初回は100音を提案し、48語の読みと2行の語時刻、長さゼロの語尾1件を要修正とした。
制作台本と試聴で補い、全19行223音を渡して2,651コマ分の口形を出力した。
別テイクは整列結果に行の重複があり、診断用に行数を合わせると同じ語尾の長さゼロを検出した。
この制作例での自動採時の精度や作業時間の短縮は測っていない。
別の[語内の発音補正と音価を試した記録](evaluations.md#縦型動画で字幕と発音と振付を合わせる)では、合成音で時刻の誤差を、実曲の2テイクで口形の出力と再現性を調べた。実曲の発音時刻は推定値で、同期の正否は耳で確認する必要がある。
