# Orpheus / オルフェウス

[![CI](https://github.com/Yuu6798/Orpheus/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuu6798/Orpheus/actions/workflows/ci.yml)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

手元の曲に歌詞と絵を重ね、タイミングを直しながら MP4 を作るローカル制作ツールです。
行ごとの歌い出しに加え、口の動きと一文字ずつの出現時刻も調整できます。

Orpheus is a local toolkit for making reproducible music videos from audio, lyrics and images. The guides are in Japanese.

**[目的別の最短ルート](docs/getting-started.md)** ・ [自分の曲で試す](docs/song.md) ・ [発音と文字を動かす](docs/cue-editor.md) ・ [環境構築と開発](docs/setup.md)

## まず試す

デモは **12 秒**。風景 3 枚と器楽曲、短い英語の歌詞をこの端末で作ります。自分の素材や API キーは不要です。

### Windows で画面を開く

1. [ソース一式](https://github.com/Yuu6798/Orpheus/archive/refs/heads/main.zip)を展開し、[uv](https://docs.astral.sh/uv/) 0.13.5 以上を用意します。
2. 展開先の [Start-Orpheus.cmd](Start-Orpheus.cmd) をダブルクリックします。初回はインターネット接続が必要です。
3. 「デモを試す」で保存先を選び、「デモを作る」を押します。完成したら試写を開きます。

画面には Tk 付きの Python が必要です。起動で止まったら、同じフォルダーの [Windows-Help.html](Windows-Help.html) を開いて表示番号を確認してください。
Smart App Control がオンの環境は未確認です。ブロックされた場合は保護設定を変えず、通知を確認してください。

**体験版 ZIP を受け取った方**は、全体を展開して `Orpheus/はじめに.html` を開いてください。
ブラウザー体験版では見本を再生して時刻を編集できます。MP4 の書き出しには Windows 制作体験版かソース版を使います。[体験版の違いと準備](docs/getting-started.md#体験版を受け取ったら)

### コマンドで作る

ソースのルートで実行します。Windows・macOS・Linux で同じ手順です。

```sh
uv sync --locked --extra fx
uv run --no-sync mv song projects/first --demo --size 640x360
```

`projects/first/` にできるファイルを開きます。再度試すときは、新しい出力先を指定してください。

| 開くファイル | できること |
| --- | --- |
| `master.mp4` | 音と映像を再生する |
| `review.html` | 曲を聴きながら行の時刻を調整し、JSON を保存する |
| `sheet.jpg` | 3 場面を並べて確認する |

## 自分の曲で作る

制作画面の「手元の素材で作る」で音源、歌詞、静止画を選びます。時刻付きの `.lrc` と、時刻のない `.txt` が使えます。
コマンドの場合は上の手順で `fx` を準備し、次のファイル名を自分の素材に置き換えます。

```sh
uv run --no-sync mv song projects/try --audio song.wav --lyrics words.lrc --image scene.jpg
```

この例で再生するのは **`projects/try/preview.mp4`** です。デモと、歌詞の時刻を確認済みとして書き出した動画は `master.mp4` です。

- **歌い出しを直す**　`review.html` で時刻を保存し、「前の試写を直す」で[新しい版を書き出します](docs/song.md#時刻を直して書き出す)。変更のない静止画は再利用できます。
- **口と文字を別々に動かす**　「発音と文字」で[見本の台本](examples/lyric-motion/timing.json)を選び、編集ページで時刻を調整して保存します。「動画にする」で背景と口の位置を指定し、[試写を書き出します](docs/cue-movie.md)。
- **演出や構成を組む**　新規の歌詞付き MV は [fx の制作レシピ](docs/recipes/lyric-mv.md) に進みます。[工程の計画と確認](docs/workflow.md)では、足りない入力や未実施の工程が分かります。

歌詞の行と発音・文字では、保存した JSON の使い方が異なります。[編集結果の使い分け](docs/getting-started.md#編集した-json-の使い道)

試写は版ごとに別のフォルダーに残ります。素材によっては 1 回に数百 MB 必要です。空き容量のある場所を選び、[試写の履歴](docs/song-history.md)からまとめて保管できます。

## 何ができるか

| 目的 | 手順 |
| --- | --- |
| 画像から動画を作る | [1 枚の絵](docs/recipes/one-image.md) ・ [複数の絵で縦動画](docs/recipes/stills-shorts.md) ・ [演出と合成](docs/fx.md) |
| カット表と時刻付き歌詞で試写する | [字幕の位置を見比べて下書きを作る](docs/recipes/lyric-mv-draft.md) |
| 歌詞を演出する | [読みの下書き](docs/mora-draft.md) ・ [リップシンク](docs/lipsync.md) ・ [リリックモーション](docs/lyric-motion.md) ・ [字幕](docs/subtitles.md) |
| 音と動きを合わせる | [拍・打音・低音](docs/audio.md) ・ [ダンス編集](docs/dance.md) ・ [3D の制作手順](docs/model3d-dance.md) |
| 編集した絵を受け取る | [画像の依頼と差分の確認](docs/handoff.md) ・ [キャラクターの確認](docs/character-review.md) |
| 仕上がりを調べる | [歌詞・顔・拍の検査](docs/gate.md) ・ [動画の検品](docs/inspect.md) ・ [一覧画像](docs/sheet.md) ・ [納品用の動画](docs/deliver.md) |

## 必要なもの

ソース版は Python 3.11〜3.13 と uv 0.13.5 以上を使います。上のデモには `fx` と imageio-ffmpeg 同梱の FFmpeg を使います。Node.js と Blender は不要です。
macOS の `fx` は 15 以降が対象です。Windows ARM64 での OpenCV 利用には制限があります。

既存の Remotion 本体の描画は保守凍結中です。Remotion を透過レイヤーに使う機能は引き続き利用できます。
[追加の依存関係・Python 配布版・既存の制作手順](docs/setup.md)

## 範囲と限界

- 制作画面と `mv song` は試験提供中です。デモには歌声がないため、実曲の歌詞の同期は耳で確認してください。
- 標準の試写は端末内で作ります。初回の環境構築や一部の外部ツールでは通信が発生します。共有前に、試写ページや履歴に含まれる歌詞・音源・パスを確認してください。
- `technical_pass` は動画の構造などを検査した結果です。作品の採用（`accepted`）は人が決めます。[機能ごとの確認範囲](docs/maturity.md)
- [89.57 秒の下書きでの比較](docs/evaluations.md#本編用の下書きを同じ素材で比較した結果)。1 曲で、独立した AI が自己確認と報告を終えるまでを測りました。
  - #489 直後と #505 直後の比較（6 組）では、平均時間が 42.8%減、総トークンが 33.7%減。キャッシュ済み入力を除くと 7.3%減でした。
  - Orpheus を使えない場合と #505 直後の比較（別の 3 組）では、平均時間が 66.4%減、総トークンが 50.9%減でした。
  - その後のカット一覧とコピー先の照合を含む制作比較、作品の採否は未確認です。

## 開発

[セットアップと検証](docs/setup.md#開発とテスト) ・ [機能カタログの使い方](docs/capabilities.md) ・ [開発時の決まり](AGENTS.md) ・ [CI](.github/workflows/ci.yml)

## ライセンス

このリポジトリのコードと資料は [Apache License 2.0](LICENSE) です。外部ツール・モデル・素材にはそれぞれの[利用条件](docs/dependencies.md)が適用されます。
