# 歌詞の時刻の形式をそろえる（mv lyrics）

実験的。歌詞の時刻を持つ道具ごとの JSON・LRC・ASS の間を、中間形式 `lyric-timing/0.1` を経て変換する。
音から時刻を求めたり、確認済みにしたりはしない。

```sh
uv run mv lyrics convert words.lrc --to timing --out projects/a/lyrics.json
uv run mv lyrics convert projects/song/work/words.json --to ass --size 1280 720 --out projects/a/karaoke.ass
uv run mv lyrics convert projects/a/lyrics.json --to analysis --base projects/song/analysis.json --out projects/a/analysis.new.json
uv run mv lyrics merge --track main=main.lrc --track harmony=second.lrc --out projects/a/duet.json
```

## 形式

入力の形式は中身から決める。決まらないときは `--from` で指定する。既にある出力先には書かない。

| 名前 | 使う所 | 書くときに要るもの |
|---|---|---|
| `timing` | 中間形式。どの欄も失わない | |
| `analysis` | `mv init` の `analysis.json` | `--base` に元の analysis。本文と行の数が同じこと |
| `alignment` | 同期の共通形式（`mv import-alignment`） | 音源の sha256（入力に無ければ `--base` に analysis） |
| `timings` | `mv song`・`mv apply-edits` の時刻表 | 同上 |
| `remotion-props` | `mv export remotion-props` | `--base` に寸法と fps を持つ props |
| `words` | `--words-output`・`mv mora-draft` | |
| `cues` | `mv lipsync`・`lyric-motion`・`cue-editor`・`cue-movie` の配列 | 行ごとの `glyphs` か `mora`。無ければ `--estimate-glyphs` |
| `fx-draft` / `story` | `mv fx draft`・`mv story` の歌詞 | |
| `dance` | `mv dance` の spec | 任意の `--base` に spec。無ければ `lyrics.lines` だけを書く |
| `lines` | `mv gate lines`・`mv export subtitles` の行 | |
| `lrc` / `elrc` | 行の LRC / 語の時刻を `<分:秒>` で持つ拡張 LRC | |
| `ass` | 字幕の ASS。語の時刻は `\k`・`\kf` | 語に始まり。終わりが無い語は次の語か行の終わりまでとみなし、数を `inferred_word_ends` に残す |

`analysis.json` は制作の途中の記録と結び付いているので、直接入れ替えるより `alignment` か `timings` を書いて `mv import-alignment`・`mv apply-edits` に渡す方が安全。

## 失われるもの

書いたファイルを読み直して元と比べ、結果に残す。変換そのものは止めない。

- `lost_fields`: 欄の名前と、無くなった・変わった値の数。例えば行の LRC では語の時刻、`section`、出所が残らない。
- `dropped_lines`: 書けなかった行の id（時刻の無い行など）。
- `max_time_shift_ms`: 丸めで動いた秒の最大。LRC・ASS は 1/100 秒、`remotion-props` はコマに丸める。ASS のカラオケの長さは 1/100 秒の位置どうしの差で書くので、行の後ろへ誤差がたまらない。

見た目などその形式だけの設定は、中間形式の `extra` に残り、同じ形式に戻すときだけ使われる。

## 出所

LRC・ASS・行の JSON などには、時刻が実測か推定かが書かれていない。中間形式では `unstated` とし、`analysis`・`alignment`・`remotion-props` に書くときは `interpolated`（推定扱い）にする。
根拠があるときだけ `--timing-source model` か `manual` を指定する。`--estimate-glyphs` の字の時刻は語の区間を字数で等分した推定で、数を `estimated_glyphs` に残す。

## LRC と ASS の約束

- `[offset:+500]` は「歌詞を 0.5 秒早く出す」として時刻に入れる（広く使われる約束）。書き出しでは offset を使わない。時刻を 2 つ以上持つ行は、行を分けて読む。
- 行の終わりは、書くときは次の行の頭と同じでも必ず印（時刻だけの行）にする。印も語の終わりも無い行を読むときは次の行の頭までとみなし、行の数を `notes` に残す（推定）。最後の行の終わりは補わない。
- 拡張 LRC の語の終わりは、次の印までに字が無いときだけ読む。書くときは語ごとに始まりと終わりを書く。
- ASS は `Dialogue` だけを読む。`\k`・`\K`・`\kf`・`\ko` 以外の装飾は読まずに注意を出し、`\kt` は止める。書いた ASS は基本の見た目なので、書体の名前・色・位置は用途に合わせて直す。

## 同時に歌うパート

`merge` は行に `track`（パートの名前）を付けて 1 つにまとめる。行の `id` は、ほかのパートと重なるときだけ `パート名-id` に変える（その名前も使われていれば `-2`、`-3` と続ける）。`--track 名前` で 1 つのパートだけを書ける。

- ASS はパートごとに Style と Layer を分ける。SRT・WebVTT は `mv export subtitles` に `timing` か `lines` の JSON を渡すと、違うパートの行を重ねて書く。LRC は重ねられないので止まる。
- 動画では `mv song --harmony-lyrics`（[手順](song.md)）か、[dance](dance.md) の別々の層に書く。
- `analysis.json` と Remotion の字幕は、重なる行を受け付けない（契約のまま）。`--to remotion-props` は、歌が重なっていれば止まる。丸めて同じコマに掛かるだけの隣の行は、前の行を次の始まりで切る。

## 確かめたこと

合成の歌詞で、全形式の書き出しと読み直し、語の時刻、丸め、出所の扱い、別のパートを確かめた。LRC・拡張 LRC・ASS を 2 回またぐ全部の順と、そこから書く SRT で、時刻・本文・パートが保たれることも確かめた（`tests/test_lyric_timing.py`）。
ASS の色の流れは ffmpeg（libass）で 1 コマ描いて目で確かめた。ほかの再生ソフトでの表示と、実曲の歌詞ファイルでの往復は確かめていない。
