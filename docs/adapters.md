# 分離・歌詞同期アダプター

Python本体に大型モデル依存を混ぜず、既存環境の実行ファイルを引数配列で呼びます。
JSON内のargvは**ローカルで実行するプログラムの設定**です。自分で内容を確認した設定だけをrun-adapterに渡してください。
storyboardや画像プロンプトからプログラムを起動することはありません。

## 共通形式

```json
{
  "tool": "existing-aligner",
  "version": "installed-fixed-version",
  "argv": ["C:/models/aligner/.venv/Scripts/python.exe", "C:/models/aligner/wrapper.py", "--audio", "{audio}", "--analysis", "{analysis}", "--output", "{output}"]
}
```

利用可能な置換はaudio、lyrics、analysis、output と、Orpheus のソース一式の場所を指す repo。シェルは使いません。

argv の先頭（実行ファイル）は次のどれかで指定します。相対パスは受け付けません。

| 書き方 | 使うもの |
|---|---|
| 絶対パス | そのファイル（モデルごとに別の環境を使うときの基本） |
| `{python}` | Orpheus を動かしている Python |
| 名前だけ（例 `whisperx`） | Orpheus と同じ環境の実行ファイル、なければ PATH。Windows でも今いるフォルダーは見ません。`.bat`・`.cmd` は名前だけでは選びません（絶対パスなら使えます） |

実際に使った実体は `work/<種類>.provenance.json` の `executable` に残ります。名前だけの指定で実体が変わったときは、前の結果を使い回しません。

この設定に `"timeout_s": 900` を追加すると、外部処理を待つ上限を 900 秒にできます。
省略時は環境変数 `ORPHEUS_PROCESS_TIMEOUT_S`、どちらも未指定なら 7,200 秒です。
いずれも 0 より大きい有限の秒数を指定してください。開始からの経過時間で判断します。

起動したプログラムが先に終了しても、標準出力や標準エラーを引き継いだ子が書き終えるまで、
同じ制限時間内で待ちます。両方を閉じて別に動くプログラムは、起動元で完了を待ってください。
上限に達すると処理の終了を試み、`PROCESS_TIMEOUT` を返します。途中で出力された内容は
`work/adapter.log` で確認できます。切り離された処理や、OS の制限で一緒に管理できなかった子まで
停止できる保証はありません。
前回の成功ファイルを途中の出力に差し替えず、自動でもやり直しません。
入力や空き容量、処理が残っていないかを確認し、必要な場合だけ待ち時間を延ばして同じコマンドを実行します。

環境変数は音源の正規化、Remotion の動画書き出しと検査など、共通の呼び出しを使う処理にも適用されます。
個別の指定がない場合、動画情報の照会は 120 秒、実行ファイルの照会は 30 秒、それ以外は 7,200 秒です。
編集中の Studio や独自のタイムアウトを持つツールの待ち時間は変更しません。

別のボーカル音源は `input_audio`（プロジェクト相対パス）と `input_sha256` を追加して指定します。

```sh
uv run mv run-adapter projects/song-a aligner-config.json --kind alignment
uv run mv run-adapter projects/song-a separator-config.json --kind separation
```

separationはwork/vocals.wavに出力します。設定に既知の `offset_s` を必ず記録します。
同期の出力は以下の共通JSONです。clip_time = model_time + offset_s。分離器の遅延もこの補正に含めます。

```json
{
  "audio_sha256": "完成ミックスの正規化音源ハッシュ",
  "offset_s": 0.0,
  "tool": {"name": "aligner", "version": "固定版", "model": "使用モデル"},
  "lyrics": [
    {"id": "lyric-001", "text": "窓の向こうへ", "start_s": 1.0, "end_s": 4.0, "timing_source": "model"}
  ]
}
```

confidenceはconfidence_definitionがある場合のみ搬入します。全モデル結果はunreviewedとして扱います。
補間した値はinterpolated、取得できない行はunknown・nullとします。
`uv run mv import-alignment PROJECT result.json` で既存JSONだけを搬入することもできます。

## 同梱の接続スクリプト

- `scripts/demucs_separate.py`: 既存のdemucs環境からHTDemucsのvocalsを取り出します。伴奏や4・6ステムの保存と遅れの計測もできます（下の「音源分離のステムと遅れ」）。未キャッシュの重みはDemucsがダウンロードする可能性があります。
- `scripts/qwen_align.py`: 既存qwen-asr環境と事前取得済みのローカルモデルを使用します。モデルディレクトリ、言語、デバイス、offsetを明示します。ネットワーク経由の重み取得は無効です。
- `scripts/suno_align.py`: 保存済みのSunoの歌詞アラインメント（語ごとの秒）を共通形式へ変換します。音源もモデルも使わず、標準ライブラリだけで動きます。ネットワークには出ません（下の「Sunoの語タイミング」）。

Qwenのargv例：

```json
{
  "tool": "qwen-asr",
  "version": "使用環境の実際の版",
  "argv": ["C:/models/qwen/.venv/Scripts/python.exe", "{repo}/scripts/qwen_align.py", "--audio", "{audio}", "--analysis", "{analysis}", "--output", "{output}", "--model-dir", "C:/models/Qwen3-ForcedAligner-0.6B", "--offset-s", "0", "--language", "Japanese", "--device", "cpu"]
}
```

Qwenの文字・単語結果を歌詞行へ順に対応付けます。照合は字の単位で、全角半角・大文字小文字・空白・記号の違いは無視します。

- 頭と終わりの字が語の境目で一致した行は model。行の中だけ字が違うときは `match_ratio` と `reason` を残します。
- 頭か終わりの字が食い違う行は、その位置の語から推した秒なので interpolated。
- 一致が6割（`--threshold`）に満たない行、省かれた繰り返しのように複数の場所へ当てられる行、1つの語が行の境目をまたぐ行だけを unknown・null にします。合った行の時刻は残ります。
- `--words-output words.json` で語・字ごとの秒（`t`・`end`）を別ファイルに残します。`mv import-alignment` は行の秒だけを取り込むので、[mv mora-draft](mora-draft.md) や [mv lyrics convert](lyrics.md) に使う秒はこのファイルを渡してください。歌詞と字が違う所を吸収した語と、行の端を推した語は `interpolated_words` に番号（0から）を残します。
- 長い曲は `--chunk-s 120` で区間に分けます。切るのは analysis に前後の行の秒がある境目だけで、音から行の位置を推しません。行の秒は `--offset-s` で分離後の音声の時計に直してから切り、音声の外に出る行があれば止めます。秒が無ければ `--segments segments.json`（`[{"start_s": 0, "end_s": 95.5, "ids": ["lyric-001"], "language": "Japanese"}]`。全行を順に1回ずつ。秒は `--audio` に渡す分離後の音声の時計）を渡します。
- `--language auto` は区間ごとに字の種類（かな・ハングル・ラテン文字）から言語を選びます。漢字だけの行は区別できないので日本語とします。

区間分け・照合は合成の入力と代役の同期器で確かめた範囲です。
confidenceは生成しません。動作確認済みの分離・同期モデルはこの実装環境では見つかっておらず、実モデル推論は未検証です。
実曲の最初の比較は最大2経路に抑え、不十分な部分はapply-editsで修正して制作を続けます。

## 音源分離のステムと遅れ

```sh
python scripts/demucs_separate.py --audio clip.wav --output vocals.wav --stems 4 --stems-dir stems --report stems.json
python scripts/demucs_separate.py --audio clip.wav --measure-only vocals.wav
```

- `--stems` は 2（既定。`vocals`・`no_vocals`＝伴奏）、4（＋`drums`・`bass`・`other`）、6（＋`guitar`・`piano`。既定のモデルは `htdemucs_6s`）。`--stems-dir` に全ステムを残します。省略時は従来どおりボーカルだけです。
- `--report` と `--measure-only` は、元の音源との相互相関を曲の5か所で取り、`offset_s`（音源の秒 = 分離後の秒 + offset_s）を測ります。`reliable` が true のときだけ run-adapter の設定の `offset_s` に使ってください。相関が低い・場所ごとに2 ms より散らばる場合は false です。16・24・32 bit の整数 PCM WAV どうしで測ります。
- ステムの受け渡しと計測は、代役の分離器と、遅れが既知の合成音で確かめました。本物のモデルの遅れや分離の質は測っていません。

## Sunoの語タイミング

Sunoの歌詞アラインメントの応答（`{"status": "complete", "words": [{"word", "start_s", "end_s", "success", "p_align"}]}`）をJSONで保存し、プロジェクトのanalysis.jsonと合わせて共通形式にします。音源を使わないので、run-adapterを通さずに実行してimport-alignmentで取り込みます。

```sh
uv run python scripts/suno_align.py --suno suno-alignment.json --analysis projects/song-a/analysis.json --output projects/song-a/work/suno-alignment.json --source-offset-s 0
uv run mv import-alignment projects/song-a projects/song-a/work/suno-alignment.json
```

リップシンク用には `scripts/suno_align.py` に `--words-output words.json --word-ends` を付けると、
語の終了秒も残せます。[mv mora-draft](mora-draft.md) に渡して試聴・補正してください。dance-shot/0.3 も `words[].end` を受け付け、[`style.wipe`](dance.md) で色を流す終わりに使います。0.1・0.2 の spec に貼るときは `--word-ends` を省きます。

`--source-offset-s` はSunoの秒から `mv init` に渡した音源の秒へのずれです（mv initに渡した音源の秒 = Sunoの秒 + これ）。Sunoからダウンロードした音源をそのまま使ったなら0です。切り出しの頭（analysisの `audio.source_start_s`）は自動で引き、出力の `offset_s` はそれを合わせた値になります（切り出しの秒 = Sunoの秒 + offset_s）。

- **行の分け方**：語の文字列をつないだ全文を改行で切ります。改行はふつう次の行の頭の語に付いて来ますが（`"\nしろい"` のような語）、前の語の後ろにあっても同じに扱います。`[Verse]` `[Chorus]` などの角かっこの見出しと行の両端の空白は外し、行の中の空白（`" そら"` の頭の空白）は行の字に残します。最後の語の後ろの改行は数えません。丸かっこ（コーラス）は歌われる字として残します。
- **行の秒**：頭の語の `start_s` から終わりの語の `end_s` までです。頭か終わりの語が `success: false`（Sunoが置けず、隣の語から推した秒）なら interpolated、そうでなければ model です。行の途中の `success: false` は行の秒に使いません。
- **行の対応**：Sunoの行と歌詞の行を順に1対1で当てます。字は全角半角・大文字小文字・空白・記号の違いを無視して比べ、`text` か `alignment_text` と一致すれば同じ行とします。行数が違うときや字が違う行があるときは、Qwenと同じ字の単位の照合に切り替え、合った行の秒を残して合わない行だけunknown・nullにします（頭か終わりの字が違う行はinterpolated）。切り出しの外と分かっている行は先に除きます。理由は各行の `reason` と標準エラーに出ます。`--strict` を付けると、以前のとおり1行でも違えば全部の行をunknownにします。
- **曲の一部を使うとき**（`mv init --start S --duration D`）：歌詞を切り出しの行だけにしたときは、Sunoの行のうち切り出しの中に収まる行（続いた並び）が歌詞と同じ数のときだけ、それを当てます。同じ字の行（くり返しのサビなど）は秒で見分けます。切り出しのすぐ外の行の秒が分からないときは、数では当てず字の照合に進みます。
- **unknownになる行**：行の境目をまたぐ語（1つの語に前の行の終わりと次の行の頭が入っている）のある2行と、切り出しの範囲からはみ出す行です。
- **残すもの**：元の語の並びは `raw_words`、Sunoの `audio_id` は `suno` に残ります。confidenceは作りません（`p_align` の定義をSunoが示していないため）。`tool.version` はSunoが版を返さないので既定で `not reported by Suno` です。取得日などを残すなら `--tool-version` で書きます。
- **前提（未検証）**：Sunoの1回の生成で出る2曲は歌詞が同じなので、字の照合では見分けられません。ダウンロードした音源と同じ曲の `audio_id` の応答を使ってください。Sunoの0秒とダウンロードしたWAV・MP3の0秒がそろっていることも前提で、確かめていません（MP3はデコーダの遅れが出ることがあります）。

2026-11-06に、Sunoの実際の応答1曲分（7行）で、作品フォルダで使った使い捨ての変換と行・語の秒が一致することを確かめました。Sunoの秒が実際の歌い出しに合っているかは確かめていません。取り込んだ行はunreviewedのままなので、試聴で確かめるかapply-editsで直します。

### 語の秒（dance spec 用）

`--words-output words.json` で行ごとの語の秒も書き出します。`lines[]` の `text`・`start`・`end`・`words`（あれば）を写して `layer` を足すと、dance specの `lyrics.lines[]` の行になります。`id`・`timing_source`・`interpolated_words`・`reason` は確かめるための印で、dance specのスキーマが受け付けないので写しません。unknownの行は `start`・`end` がnullなので使えません。

```json
{"id": "lyric-001", "text": "窓の向こうへ", "timing_source": "model", "start": 1.0, "end": 3.0,
 "words": [{"text": "窓", "t": 1.0}, {"text": "の", "t": 1.4}, {"text": "向こう", "t": 1.6}, {"text": "へ", "t": 2.4}],
 "interpolated_words": []}
```

- 秒はプロジェクトの切り出し音源の秒（Sunoの秒 + offset_s）です。dance specの `audio` がその切り出し音源で `offset_s` が0なら、動画の秒と同じです。
- `words` をつなぐと `text` と一致します（dance specの決まり）。Sunoの字が歌詞の行と字面で違う行（空白・記号・全角半角だけの違い）や、秒の無い語がある行は語に分けず、`words` を付けません（dance specでは行だけで描かれます）。
- `interpolated_words` は `success: false` の語と、歌詞とSunoの字が違う語の番号（0から）です。`start`・`end` は歌っている間なので、字を出す長さは作品ごとに決めます。

公式API参照：[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)、[Demucs](https://github.com/facebookresearch/demucs)。
