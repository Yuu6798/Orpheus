# Orpheus / オルフェウス

[![CI](https://github.com/Yuu6798/Orpheus/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuu6798/Orpheus/actions/workflows/ci.yml)
[![PolyForm Strict License 1.0.0](https://img.shields.io/badge/license-PolyForm%20Strict%201.0.0-blue.svg)](LICENSE)

**曲・歌詞・1 枚の絵から、手元のパソコンでミュージックビデオ（MP4）を作れます。**
ブラウザーで曲を聴きながら歌い出し、口の動き、文字の出現時刻を調整できます。設定を JSON に保存して、同じ素材で別の演出を試せます。

ソース版では、曲に合わせた絵コンテの比較、既存動画の部分修正、3D キャラクターの造形・振付・撮影もできます。
標準の試写と書き出しは端末内で完結します。未公開の音源・歌詞・イラストをクラウドや生成 AI に自動送信しません。

Orpheus is a local toolkit for making music videos from audio, lyrics and images. Set `ORPHEUS_LANG=en` before launching the editor. [English guide](docs/en/getting-started.md) · [License](LICENSE)

**[12 秒のデモ](#まず試す)** ・ [目的から選ぶ](#何ができるか) ・ [自分の曲で作る](#自分の曲で作る) ・ [絵コンテ](#絵コンテを比べる) ・ [3D とダンス](#3d-キャラクターと背景を描く) ・ [検証結果](#実測値と機能別の検証状況) ・ [動作環境](#必要なもの) ・ [開発](#開発)

## まず試す

まずは **12 秒のデモを再生**してみましょう。風景 3 枚、器楽曲、短い英語の歌詞をこの端末で作ります。自分の素材も API キーも不要です。

**3 通りのうち、自分に合う手順を 1 つだけ選んでください。**

- [コマンド 2 行で作る](#コマンドで作る)（Windows・macOS・Linux）
- [コマンドを使わずに作る](#画面を開く)（Windows・macOS・Linux）
- [配布された体験版 ZIP を開く](#体験版-zip-を使う)

### コマンドで作る

**準備（Windows・macOS 15 以降・Linux のソース版）**　[uv](https://docs.astral.sh/uv/) 0.13.5 以上と Python 3.11〜3.13 を使います。初回はインターネット接続が必要です。このデモに Node.js と Blender は不要です。

**実行**　[ソース一式（ZIP）](https://github.com/Yuu6798/Orpheus/archive/refs/heads/main.zip)をすべて展開し、`pyproject.toml` があるフォルダーで実行します。

```sh
uv sync --locked --extra fx
uv run --no-sync mv song projects/first --demo --size 640x360
```

**完成したら**　`projects/first/master.mp4` を再生します。もう一度試すときは、`projects/first` を新しい出力先に置き換えてください。

コマンド例の `uv run --no-sync` も含めて実行してください。PowerShell や macOS・Linux のシェルで `mv` を単独で実行すると、ファイルの移動になります。

### 画面を開く

**準備（ソース版）**　[uv](https://docs.astral.sh/uv/) 0.13.5 以上、Tk 付きの Python 3.11〜3.13、初回のインターネット接続が必要です。

1. [ソース一式（ZIP）をダウンロード](https://github.com/Yuu6798/Orpheus/archive/refs/heads/main.zip)し、すべて展開します。
2. 展開先で、Windows は [Start-Orpheus.cmd](Start-Orpheus.cmd)、macOS は [Start-Orpheus.command](Start-Orpheus.command) をダブルクリックします。Linux は端末で `sh Start-Orpheus.sh` を実行します。
3. 「デモを試す」で保存先を選び、「デモを作る」を押します。

**完成したら**　試写を開いて再生します。続けて[最初の歌詞を直してみましょう](#最初の歌詞を直す)。

起動で止まったら、同じフォルダーの [Windows-Help.html](Windows-Help.html) を開いて表示番号を確認してください。Smart App Control がオンの環境は未確認です。ブロックされた場合は保護設定を変えず、通知を確認してください。

### 体験版 ZIP を使う

**準備（体験版）**　配布された ZIP をすべて展開し、`Orpheus/はじめに.html` を Edge または Chrome で開きます。GitHub の「Download ZIP」はソース版です。

- **ブラウザー体験版**　インストール不要。見本を再生して時刻を編集・保存できます。MP4 の書き出しには Windows 制作体験版かソース版を使います。
- **Windows 制作体験版**　案内に従って `Start-Orpheus.cmd` を開き、自分の素材から MP4 を作れます。初回はインターネット接続と、uv 0.13.5 以上または 64 ビットの Python 3.11〜3.13（Tk・venv・pip 付き）が必要です。[体験版の違いと準備](docs/getting-started.md#体験版を受け取ったら)

### 最初の歌詞を直す

ソース版でデモを作ったら、保存先で次の 3 ファイルを開いてみてください。

| ファイル | 試すこと |
| --- | --- |
| `master.mp4` | 12 秒の映像と音を再生する |
| `review.html` | 最初の行を選び、「開始」の「＋」を押して歌い出しを 1 コマ遅らせる |
| `sheet.jpg` | 3 場面を 1 枚で見比べる |

編集と短い試写を同じ画面で続けるには、`uv run --no-sync mv workbench projects` で[ワークベンチ](docs/workbench.md)を開きます。

`review.html` の「時刻表を保存」を押すと、調整結果を JSON ファイルに残せます。変更は次の書き出しで反映され、元の動画も残ります。

## 何ができるか

| 手元にあるもの・目的 | 試す手順 |
| --- | --- |
| 曲と歌詞と絵がある | [歌い出しを直して試写](#自分の曲で作る) ・ [カット表から字幕を配置](docs/recipes/lyric-mv-draft.md) ・ [カメラや光を加えて仕上げる](docs/recipes/lyric-mv.md) |
| 静止画から動画を作る | [1 枚の絵に動きを付ける](docs/recipes/one-image.md) ・ [複数の絵で縦動画](docs/recipes/stills-shorts.md) ・ [演出と合成](docs/fx.md) |
| 既存の動画を直す | [色タグとカット位置を調べ、演出を足して必要な区間だけ差し替える](docs/recipes/video-refinish.md) |
| 世界観と原画からカット割りを決める | [同じ曲で 3 案を比較](#絵コンテを比べる) ・ [素材と演出の対応を管理](docs/story.md) |
| 口や文字を歌声に合わせる | [読みの下書き](docs/mora-draft.md) ・ [リップシンク](docs/lipsync.md) ・ [リリックモーション](docs/lyric-motion.md) ・ [字幕](docs/subtitles.md) |
| 音と動きを合わせる | [拍・打音・低音](docs/audio.md) ・ [ダンス編集](docs/dance.md) ・ [曲に合わせて舞台とカメラを動かす](docs/model3d/camera.md#段取りを組む) |
| 設定画や 3D モデルがある | [造形・振付・撮影の手順](#3d-キャラクターと背景を描く) ・ [背景と人物を合成するデモ](#背景と人物の前後関係を比べる) |
| 編集した絵を受け取る | [画像の依頼と差分の確認](docs/handoff.md) ・ [キャラクターの確認](docs/character-review.md) |
| 仕上がりを調べる | [歌詞・顔・拍の検査](docs/gate.md) ・ [動画の検品](docs/inspect.md) ・ [一覧画像](docs/sheet.md) ・ [納品用の動画](docs/deliver.md) |
| GPU に渡す前に作業量と回収手順を確認する | [送信せずに荷造り・予算照合・停止・回収を試す](docs/recipes/gpu-rehearsal.md)（ソース版）。[SSH・RunPod・Colab への受け渡し](docs/recipes/gpu-rehearsal.md#実際のジョブを動かす)は実験的で、実機では未確認 |

[目的別の最短ルート](docs/getting-started.md)では、作業の順番と編集した JSON の使い道を確認できます。ソース版で[環境を準備](#コマンドで作る)したら、[機能カタログ](docs/capabilities.md)で手順を探せます。次の例では、字幕配置の候補を 3 件表示し、そのうち `mv.fx.draft` の説明を読みます。

```sh
uv run --no-sync orpheus search "字幕配置" --limit 3 --brief
uv run --no-sync orpheus docs mv.fx.draft --text
```

実行に必要なものが揃っているかは `uv run --no-sync orpheus doctor mv.fx.draft` で確認できます。検査だけを行い、追加のインストールや描画はしません。

## 自分の曲で作る

### 1. 曲・歌詞・絵を選ぶ

制作画面の「手元の素材で作る」で音源、歌詞、静止画を選びます。歌詞は UTF-8 の時刻付き `.lrc` か、時刻なしの `.txt` です。`.txt` の各行には等間隔で仮の時刻が付きます。

コマンドなら[デモの手順](#コマンドで作る)で `fx` を準備し、3 つのファイル名を自分の素材に置き換えます。

```sh
uv run --no-sync mv song projects/try --audio song.wav --lyrics words.lrc --image scene.jpg
```

この例の試写は **`projects/try/preview.mp4`** です。[自分の曲で試す](docs/song.md)

### 2. 歌い出しを直して書き出す

1. 同じフォルダーの `review.html` をブラウザーで開きます。曲を聴いて波形を見ながら、「現在位置」や「＋」「−」で行の時刻を直します。
2. 「時刻表を保存」を押し、`timings.edited.json` を保存します。
3. 制作画面の「前の試写を直す」で試写のフォルダーと時刻表を選び、[新しい版を書き出します](docs/song.md#時刻を直して書き出す)。試聴後に時刻を確認済みとして書き出すと **`master.mp4`** ができます。

コマンドでは、次の `timings.edited.json` を保存したファイルのパスに置き換えます。`--reviewed` は試聴して確認したときだけ付けます。

```sh
uv run --no-sync mv song projects/final --from projects/try --lyrics timings.edited.json --reviewed
```

条件が同じなら、変更のない静止画は再利用できます。試写は版ごとに別フォルダーに残り、素材によっては 1 回に数百 MB 必要です。空き容量のある場所を選び、[試写の履歴](docs/song-history.md)からまとめて保管できます。

試写や検品画像が増えたときは、[作業データの整理・Google Drive への退避と復元](docs/archive.md)を使えます。下の `STUDIO_DIR` は、Git リポジトリや仮想環境の外にある作業フォルダーの絶対パスに置き換えます。`..` は使えません。作業フォルダー内の `work/trial` を調べ、ファイルを削除せずに候補を新しい `plan.json` に保存します。

```sh
uv run --no-sync mv archive plan "STUDIO_DIR" --scope work/trial --out plan.json
```

### 3. 口と文字を別々に動かす

例えば「空へ」なら、「そ・ら・え」の 3 音に口を合わせながら、文字を「空」「へ」の 2 回に分けて表示できます。

1. 制作画面の「発音と文字」で[見本の台本](examples/lyric-motion/timing.json)を選び、[編集ページ](docs/cue-editor.md)を開きます。
2. 発音と文字の時刻を 1 コマずつ調整し、`cues.edited.json` を保存します。
3. 「保存した台本を試写」でそのファイルを選び、背景と口の位置を指定して[試写 MP4](docs/cue-movie.md) を作ります。再起動後は「動画にする」から選べます。

行の時刻表と、発音・文字の台本には[別の JSON を使います](docs/getting-started.md#編集した-json-の使い道)。

### 4. 演出を加えて検品する

新規の歌詞付き MV には、[カメラや光を加える制作レシピ（fx）](docs/recipes/lyric-mv.md)が使えます。[工程の計画と確認](docs/workflow.md)で足りない入力や未実施の工程を確認し、[書き出した動画を検品](docs/inspect.md)します。

### 5. 手元の動画に打点を置く

[既存動画の再仕上げ](docs/recipes/video-refinish.md)では、元の MP4 を背景に使い、座標を読んで光を足し、必要な区間だけを差し替えます。
**正しい BT.601 系・BT.709 の行列で記録された通常の SDR 動画は、そのまま読めます。** 色タグを揃えるためだけの再圧縮は省けます。
既存作品 1 本で演出の位置を変えたとき、修正した 1 秒の外で差が出たのは、全編の再符号化で 96 コマ、前後の区間を再利用すると 0 コマでした。[比較条件と結果](docs/evaluations.md#既存動画の再仕上げ)

```sh
uv run --no-sync mv sheet pv.mp4 --cuts auto --cuts-out cuts.json --guides --units px --out centers.png --brief
```

カット表と中央コマの座標一覧を一度に保存し、元の色タグも確認できます。`mv fx timeline render` も `--brief` で警告を全件残したまま出力を短くできます。[作成時間と入出力の実測](docs/evaluations.md#既存動画の再仕上げにかかる時間と入出力)

| やりたいこと | 使う機能 | 合成素材で確認した範囲 |
|---|---|---|
| カットと座標を調べる | [`mv inspect cuts`](docs/inspect.md) → [`mv sheet --cuts`](docs/sheet.md)・`mv inspect init --cuts` | 15 秒・37 ショットの境界 36 か所と中央 37 枚。実写の急な動きは要確認 |
| 中間素材の規格を変える必要がある | [`mv fx clips`](docs/fx.md#クリップの下ごしらえmv-fx-clips) の `normalize_bt709` | 色行列とタグの変換、可変 fps から 24 fps、yuv420p。SDR の YUV 動画が対象 |
| 音に合わせて演出する | [fx-timeline の `features`](docs/fx.md) と `ctx.audio_at(t)` | 5 列を部分描画でも参照。入力変更時にキャッシュを更新 |
| 同じ動画を重ねるときのずれを探す | [`mv fx timeline plan`](docs/fx.md) と描画ログ | 8 秒地点、0.55 秒の重なり、中心差 0.01 の警告。画面上のぼけ自体は測らない |
| Python なしで効果を重ねる | [`cues`](docs/fx.md) → `mv sheet --events` | 輪・火花・閃き・揺れと、部分描画の発火コマ |
| フェード後に無音を残す | [`mv deliver join --audio song.wav --tail-silence 0.12`](docs/deliver.md) → `mv gate tail` | 15 秒の動画で復号後の無音 0.13067 秒。20 条件 × 2 通りで指定以上の無音と検査通過を確認 |

[合成素材の測定条件と結果](docs/evaluations.md#動画の仕上げと打点の受け渡し)を掲載しています。個別の制作例で確認した範囲は[機能ごとの確認範囲](#機能ごとの確認範囲)を参照してください。

## 絵コンテを比べる

**`mv story`（[実制作検証済み](docs/production-checks.md#原典の改訂と再使用)）** は、同じ曲と台本からカットの長さや切替位置が異なる案を作ります。8 秒の作例では、停留所の灯りがつく瞬間と、その前後の「間」を見比べられます。手持ちの素材や Mondo は不要です。

ソース版のルートで実行します。`projects/story` には新しいフォルダー名を使ってください。ほかの追加機能を併用中なら、最初の行にその `--extra` も指定します。

```sh
uv sync --locked --extra analysis --extra fx
uv run --no-sync python examples/story/run.py projects/story --adaptive
uv run --no-sync mv story compare projects/story/ledger projects/story/brief.json projects/story/adaptive/analysis.json projects/story/compare
uv run --no-sync mv story check projects/story/ledger projects/story/compare/balanced --brief
```

`projects/story/compare/index.html` をブラウザーで開くと、**標準・余韻・律動** の 3 案から各絵コンテに進めます。比較には `--adaptive` で作った楽曲構造付きの解析を使います。

**1案を字幕配置まで確認する**ときは、同じ作例で次を実行できます。配置一覧は `sheet.txt`、全行の詳細は `sheet.json` に残し、端末には未確認件数や警告などを返します。

```sh
uv run --no-sync mv story prepare projects/story/ledger projects/story/brief.json projects/story/song.wav projects/story/first --analysis projects/story/adaptive/analysis.json --profile balanced --refine both --font projects/story/caption.ttf --provisional
```

`projects/story/first/board/index.html` と `projects/story/first/sheet/layout.jpg` を確認します。[新しい曲での使い方と試写への進み方](docs/story.md#mv-story-prepare-で初稿を字幕配置まで作る)と[実曲2曲での時間・入出力の比較](docs/evaluations.md#台本からの試写と既存カット表での下書きにかかる時間と入出力)を参照できます。

`story check` と `story prepare` は、`errors: 0` でもカットが提案の段階なら `ready: false` を返します。採用するテイクは人が決めます。

演出文と原画の取り違えや、同じ絵の静止が続く箇所を確認するには、上の標準案から見直し用の絵コンテを作ります。歌詞の漢字変換は、原文を隣に表示して選んだ箇所だけを新しいファイルに反映できます。

```sh
uv run --no-sync mv story refine projects/story/ledger projects/story/compare/balanced projects/story/retake
uv run --no-sync mv story kanji examples/story/spelling.txt projects/story/words
```

`projects/story/retake/index.html` で変更と保留、`projects/story/words/index.html` で表記の候補を確認します。別添の短い歌詞例では、同じ「はし」が前後の語に応じて「橋」「端」「箸」の順に変わります。日本語の活用・複合語も調べる場合は、最初の `uv sync` に `--extra japanese` を加え、`kanji` で `--extended` と新しい出力先を指定してください。「選択を保存」で作成した `kanji-choices.json` をリポジトリのルートに置いた場合は、次のコマンドで反映できます。

```sh
uv run --no-sync mv story apply-kanji examples/story/spelling.txt projects/story/words/report.json kanji-choices.json projects/story/selected.txt
```

歌詞を含む演出表を入力している場合は、`--sync-quotes` で引用も同じ行を指すように更新できます。

### 既存の絵コンテから試写と振付へ

合成例の `projects/story` で試せます。原音、画像、絵コンテの指紋とカット境界を照合し、ローカルに設定を書き出します。

```sh
uv run --no-sync mv story compile projects/story/ledger projects/story/board projects/story/song.wav projects/story/jobs --grid projects/story/grid.json --font projects/story/caption.ttf --dance --xfade-frames 3 --provisional
uv run --no-sync mv fx timeline plan projects/story/jobs/timeline.json
```

[配役・演出の制限](docs/story.md#演出と配役の指定)と[実行用ファイルへの変換](docs/story.md#mv-story-compile-で実行用ファイルを作る)は任意です。
次の機能も手元の素材と設定で動きます。指定した入力と出力について、[実曲で確認できた範囲](#機能ごとの確認範囲)をまとめました。

- 人物や題字を避ける [字幕の初期配置](docs/recipes/auto-place.md)には `--auto-place` を使います。`--caption-rescue fit-panel` を足すと四隅、縦長画面の小さめの文字、空白を使った2段組みや左右に分けた縦書き、暗い帯も候補に入ります。連続する行の暗帯は [`--panel-section` または `--panel-gap-s`](docs/recipes/auto-place.md#連続する歌詞の暗帯を揃える) で揃えられます。
- 語の読みと時刻から作る[発音の下書き](docs/mora-draft.md#歌声と音価を使う場合)は、`--singing-snap` で歌声の変化を探せます。[連母音・長音の確認箇所](docs/mora-draft.md#連母音と長音の見直し)は `review.json` に残ります。音価が分かる語だけ `mora_weights` に比率を渡します。
- `story compile --dance-target` に[移植先の設定](docs/story.md#振付の生成と切出し)を渡すと、別環境の Terpsichore で実行できるジョブを作れます。手首が届かないときは鎖骨の動きと衣装を避ける範囲を指定できます。見切れが心配な場合は [画角の提案](docs/story.md#腕や袖が見切れるとき)も出せます。

[実曲 2 曲の初回測定](docs/evaluations.md#絵コンテからの実行設定と字幕配置と発音時刻の下書き)では、字幕 69 行中 14 行で位置を決められませんでした。[同じ素材での再検査](docs/evaluations.md#動く背景での字幕)では、候補を追加して 14 行すべてに配置が決まり、残り 55 行の位置は変わりませんでした。

**どの JSON を直すか**

| 直すもの | 変更するファイル | 結果の確認先 |
| --- | --- | --- |
| 世界観・演出 | `world.json` を台帳に提案。演出は `brief.json` や `edits.json` で修正 | `bindings.json` で素材、`sync.json` でカットと拍を照合 |
| 字幕 | `story prepare` は `layout.json`、`story compile` と `fx draft` の自動配置は `auto-layout.json` | `placement.json` に選んだ理由と要確認行を記録 |
| 振付・画角 | 拍表や `target.json` を直して再変換 | `compile.json` は変換記録、`job.json` は実行用。移植後の画角は `report.json` |

[秒・コマ・拍と座標の読み方](docs/story.md#編集するファイルと単位) ・ [世界観と素材の登録・部分修正・採用記録](docs/story.md) ・ [拍を変える作例と中間画の補い方](examples/story/README.md) ・ [Mondo のローカルプレビューを使う場合](examples/story/MONDO.md)

### 画像から 2D の動きと 3D の画角を作る

静止画に付けた寄りやパンを 3D のカメラでも使えます。ソース一式のあるフォルダーで次を実行すると、
合成画像で 2 カットの試写と 3D の時刻表ができます。Blender はこの試作には不要です。

```sh
uv sync --locked --extra fx --extra model3d
uv run --no-sync python examples/image_to_stage/run.py projects/camera
```

[実画像・モデルの指定と出力の見方](docs/recipes/image-to-stage.md)に沿って、同じ動きを別の背景でも試せます。
`mv fx timeline camera3d` は縦横 3 作品の [2,701 コマで時刻と画角を照合](docs/recipes/image-to-stage.md#実素材での確認)しました。
同じ 3 本を 30 fps で描き直し、字幕付きの 3,336 コマでも確認しました。
[ツールキット各段の入口と残る検証](docs/roadmap.md#ツールキットの移行状況2026-12-22)も参照できます。

## 3D キャラクターと背景を描く

手元の素材に合わせて、必要な工程から始められます。各ツールはファイルでデータを受け渡します。ソース版での[環境の準備](#必要なもの)はツールごとに異なります。

| ツール | 作例と確認先 |
| --- | --- |
| [Daedalus](docs/daedalus.md) | [合成人形](docs/daedalus.md#まず合成人形を動かす)を `viewer.html` で回し、設定画と重ねて髪・顔・衣装を確認します。[レイヤー分解図から頭を作る見本](docs/daedalus-drawn.md#見本で試す)では、「描画設定」の「息づかい」でまばたきと髪の揺れを確認できます。造形には[斜めの絵](docs/daedalus-drawn.md#斜めの絵があるとき)も使えます。 |
| [Terpsichore](docs/terpsichore.md) | [18 拍の譜面](docs/terpsichore-dance.md#最初の-18-拍)から踊りを作り、`take/review.html` で拍ごとの姿勢を確認します。[既存の骨格への移植](docs/terpsichore.md#既存の-vrm-などの骨格を踊らせる)もできます。 |
| [model3d](docs/model3d.md) | [静止画の寄りやパンを 3D のショット表に移す](docs/recipes/image-to-stage.md)と、時刻と画角を確認できます。Blender では[照明を付けて舞台で描く](docs/model3d/stage.md#舞台で描く)ほか、[要素別に出力](docs/model3d/passes.md#要素別に描く)できます。 |
| [Aether](docs/aether.md#描画方式の選び方) | 人物と 3DGS・4DGS の背景を重ねます。`aether_viewer.html` で描画済みの色と深度を比較し、視点を変えるときは `cameras.json` を編集して描き直します。 |

自作の人物を踊らせるときは、Daedalus の `bind.npz` を Terpsichore に渡し、戻ってきた `target.npz` を人物の設計書の `motion` に指定します。[骨格と動きの受け渡し](docs/daedalus.md#造形振付撮影の分担)

### 譜面から、計算だけで動画を描く

踊り・人物・カメラ・景色・動画までを、見本の譜面と人形で 1 回で作ります。Blender も画像生成も使いません。成熟度は**実験的**です。

```sh
uv sync --locked --extra fx
uv sync --locked --project tools/terpsichore --python 3.13
uv sync --locked --project tools/daedalus --python 3.13
uv sync --locked --project tools/aether --python 3.13 --extra fast
uv run --no-sync python examples/laplace_film/run.py projects/laplace-film --frames 120
```

`projects/laplace-film/video/<run_id>/dance.mp4` に、夜の花畑の水の上で踊り始める 2 秒ができます。
描画の [`aether laplace`](docs/aether.md#光を前後から言い当てて描く)（ラプラス予測描写）は、間のコマの光を過去と未来の両方から予測し、画面での色が合わない所だけを測り直します。
譜面・カメラ・景色の直し方、自分の人物や曲の渡し方は[手順書](docs/recipes/laplace-film.md)にあります。

### 背景と人物の前後関係を比べる

Aether のデモでは、人物と光球の前後が入れ替わる 16 コマを CPU で描きます。自分の素材や Blender は不要です。リポジトリ直下で、新しい出力先を指定します。

```sh
uv sync --locked --project tools/aether
uv run --no-sync --project tools/aether aether demo projects/aether-demo
```

`projects/aether-demo/render/aether_viewer.html` を開き、仕切りを動かして光球の縁と深度を見比べます。手前ほど白く表示されます。

- **人物と背景を別々に描く**場合は、[`aether stage`](docs/aether.md#背景と遮蔽深度を書き出す) で背景と 16 ビットの深度画像を作ります。カメラ・コマ番号・深度範囲を揃え、背景と人物の色と深度を `mv dance passes` に渡します。`depth_occlusion` を指定すると、`room_depth` と `char_depth` が揃ったコマで手前の物が人物を隠します。
- **ぼけた前景の奥まで一緒に描く**場合は、[`aether bake`](docs/aether.md#人物の粒子を作る) で Daedalus の人物を粒子に変換し、[`aether render`](docs/aether.md#同じ空間で描画する) で人物・霧・光・背景を同じ空間で描きます。完成した連番を `mv dance finish` で仕上げます。

本描画の前に、[`aether shot`](docs/aether.md#画角と余白からカメラを作る) で画角と上下の余白を決め、[`aether preview`](docs/aether.md#代表コマで背景塗膜合成を比べる) で代表コマを試せます。背景・人物の塗膜・合成結果を並べると、手前の柱に隠れた姿勢も確認できます。
姿勢やカメラを直した後は、[`aether render --reuse`](docs/aether.md#姿勢などを直したコマだけ描き直す) で前回と入力が同じコマを再利用できます。動きをぼかす設定では、前後のコマも照合します。

カメラに近い粒子が画面を覆うときは [`lens.near_clip_m` と `near_fade_m`](docs/aether.md#背景と遮蔽深度を書き出す) で距離を調整できます。顔の手前の光粒だけを弱めるには [`face_guard`](docs/aether.md#同じ空間で描画する) を使います。

<details>
<summary>デモの 2 方式をそれぞれ MP4 に書き出す</summary>

本体の `fx` が必要です。[最初のデモ](#コマンドで作る)で準備していない場合は、先に `uv sync --locked --extra fx` を実行します。`--directory` で各設計書のある場所から起動し、検証対象の外に書き出します。

```sh
uv run --no-sync --directory projects/aether-demo mv dance passes dance.json --out ../aether-passes
uv run --no-sync --directory projects/aether-demo/render mv dance finish finish.json --out ../../aether-finish
```

`projects/aether-passes/` と `projects/aether-finish/` の各実行フォルダーにある `dance.mp4` を見比べます。背景・人物・描画の再生成結果は `projects/aether-demo/demo.json` の `checks` で確認できます。

</details>

## 実測値と機能別の検証状況

[実制作で確認した範囲](docs/production-checks.md)と[比較実験の記録](docs/evaluations.md)を分けて掲載しています。操作ごとの状態は[カタログ全体の成熟度](#カタログ全体の成熟度)から確認できます。

### 3D の造形・振付・描画

Daedalus・Terpsichore・Aether はいずれも実験的なツールです。以下は各作例の条件で測った結果です。

- **Daedalus** で[斜めの設定画を使って頬の形を調整](docs/evaluations.md#斜めの設定画から頬の丸みを読む)しました。2 体を左右から見た計 4 枚のうち、絵とモデルの輪郭の差が 3 枚で縮まり、1 枚で広がりました。調整に使った絵との照合なので、別の角度からも確認が必要です。
- **Terpsichore** で[1 曲・1,558 コマの譜面を再計算](docs/terpsichore-dance.md#確かめたこと)し、計算処理の移植前後で全 77 段階の配列がビット単位で一致しました。完成版で個別に加えた腕と腰の補正は含みません。
- **Aether** で[人物の周囲を回り込むカット](docs/evaluations.md#回り込むカメラで粒子の描画時間と手前の光を比べる)を描きました。実キャラクター 1 体と合成の室内で、960×540 の代表 3 コマを各 3 回測った描画時間の中央値は、高速化の前後で **62.76 秒 → 23.00 秒 / コマ**。同じ設定で全 60 コマの色と深度がバイト単位で一致しました。1920×1080 は 2 コマだけ確認しました。

### 字幕配置の時間とトークン数

動画背景 960 枚で字幕の比較画像を作る時間が、同じ設定で **103.83 秒から 34.96 秒** に短縮されました。上下左右に置けない行で四隅や 2 段組みも試すと 34.78 秒でした。

3 条件とも自動配置（`--auto-place`）を使いました。削減率は、従来版と、更新版で候補を追加した場合（`--caption-rescue fit-panel`）を比べた値です。

| 測定項目 | 従来版 → 更新版 → 候補追加 | 削減率 |
| --- | ---: | ---: |
| 静止画・秒 | 4.16 → 3.59 → 3.74 | **10.0%** |
| 静止画・トークン | 451 → 451 → 336 | **25.5%** |
| 動画背景・秒 | 103.83 → 34.96 → 34.78 | **66.5%** |
| 動画背景・トークン | 844 → 844 → 698 | **17.3%** |

表の値は静止画 6 枚・10 ショットで各 12 回、動画背景で各 6 回測った中央値です。トークン数はコマンドと標準出力・標準エラーを `o200k_base` で換算しました。制作全体の消費量や料金は測っていません。

<details>
<summary>測定条件と自動配置なしの結果</summary>

- 同じ Windows 端末で従来版（`684c127b`）と更新版（`fa7a4039`）の実行順を入れ替えました。削減率は丸め前の中央値から計算しています。
- 静止画は解析済みの `story prepare`、動画背景は `fx draft --sheet-only --placement-pages --brief` を起動から終了まで計測しました。音源解析、保護枠の準備、全編の書き出し、手直しは含みません。
- 更新版で候補を追加すると、静止画は 12 組とも時間が増え、動画背景は短縮と増加が 3 組ずつでした。
- 自動配置を使わない標準設定では、従来版から更新版への変更で静止画は 3.07 → 3.08 秒、動画背景は 12.15 → 8.23 秒でした。

[全条件の測定結果](docs/evaluations.md#準備時間と-cli-の入出力) ・ [実行順を揃えた組ごとの差](docs/evaluations.md#同じ組の中で比べた差)

</details>

### 機能ごとの確認範囲

2026-12-22 に実曲 3 曲から横 2 本・縦 1 本の短編を制作し、計 111.2 秒、3,336 コマを出力しました。次の 6 項目は表に記載した範囲で実制作検証済み（`verified`）です。[曲ごとの内訳・失敗例・追試方法](docs/production-checks.md)も記録しました。

| 機能と主なコマンド | 実素材で確認したこと | 制作時に確認すること |
| --- | --- | --- |
| [演出制限](docs/story.md#演出と配役の指定)<br>`mv story check` | 初回案 **57 カット**で許可外のカメラ・効果は 0 件。別編集を含む全 4 強度帯で許可表を照合し、違反 5 件を拒否 | low は別編集の冒頭 24 コマ。演出意図は人が確認 |
| [配役と参照画像](docs/story.md#演出と配役の指定)<br>`mv story plan` | 固定・順番・楽曲区間・シード指定の **4 方式**で候補と一致。過去の素材とテイクも再使用 | 原画と属性の登録が必要。顔や口の位置は自動検出しない |
| [絵コンテ変換](docs/story.md#mv-story-compile-で実行用ファイルを作る)<br>`mv story compile` | 最終 **56 カット**の開始・終了、拍や打点 **957 件**の時刻と所属が一致。復元後の再変換で 132 ファイルが一致 | 時刻の受け渡しを確認。曲のテンポや打点の自動判定は別途確認 |
| [字幕配置](docs/recipes/auto-place.md)<br>`mv fx draft --auto-place` | 配置候補と手直しを併用。最終 21 行の表示 **2,779 コマ**で指定保護枠との重なり 0 | 初稿に要確認行あり。絵・時刻を直したら再検査し、改行を試写で確認 |
| [発音の下書き](docs/mora-draft.md#歌声と音価を使う場合)<br>`mv mora-draft` | 試聴して読み・休符を直し、**274 モーラ**を口形に反映。音価指定 25 語で時間比が一致 | 別の[歌唱例1曲](docs/production-checks.md#歌唱例を使った補正精度の再検査)では補正後も25境界中15件で誤差80 ms超。試聴が必要 |
| [振付の移植](docs/story.md#振付の生成と切出し)<br>`mv story compile --dance` | 2 体で手首の平均ずれが **30.69 → 7.68 px**、**19.94 → 0.15 px**。別に画角を調整し、縦で手・袖などが見切れるコマが **222 → 0、284 → 0** | 一定テンポと対応付け済みの骨格が前提。単眼復元と衣装全体の衝突は対象外 |

[歌詞付き映像の仕上げ](docs/production-checks.md#歌詞付き映像の仕上げ)では、使用する絵とテイクを保って切り替えを指定拍に合わせ直し、1 コマを超えるずれが **53 か所中 27 → 0** になりました。3 本とも工程は完了しましたが、顔や揺れなど入力のない検査は未実施です。

[表の機能名で検索](docs/production-checks.md#見出しからの逆引き)できます。例えば `uv run --no-sync orpheus search "振付の移植" --limit 1 --brief` で、確認済みの操作と資料を参照できます。

[既存モデルの舞台映像](docs/production-checks.md#既存モデルから舞台映像まで)では、8 種類の効果と 2 台のカメラを使った 9 秒の演出版を確認しました。[既存動画の再仕上げ](docs/production-checks.md#既存動画の再仕上げ)では、2 秒の区間だけを差し替えた前後の映像が **3 本合計 3,156 コマ**で一致しました。音声を差し替えた 6 本で見つけた[映像の開始時刻のずれ](docs/production-checks.md#音声付き動画の開始時刻)を修正し、別編集を含む 17 本で映像と音声が 0 秒から始まることを確認しました。

[全画面の明滅](docs/production-checks.md#全画面の明滅の計数)は 17 本で輝度差を 2 通りに変え、回数が別計算と一致しました。部分的な光や色だけの変化は検査範囲外です。

<details>
<summary>以前の素材での測定結果と処理時間</summary>

以前の[演出・配役・変換](docs/evaluations.md#絵コンテの変換と差分)は実曲 2 曲、[字幕・発音・振付](docs/evaluations.md#縦型動画で字幕と発音と振付を合わせる)は別の曲の 2 テイクで試しました。

| 機能 | 検証結果と注意点 |
| --- | --- |
| [演出制限](docs/story.md#演出と配役の指定) | カメラや効果の制限に違反したカットは 2 曲で **0 件**。演出意図との一致は人が確認します。 |
| [配役と参照画像](docs/story.md#演出と配役の指定) | 固定・順番・楽曲区間・シード指定の **4 方式**を試しました。候補画像は事前に登録します。顔や口の位置は自動検出しません。 |
| [絵コンテ変換](docs/story.md#mv-story-compile-で実行用ファイルを作る) | 2 曲の **全 124 カット**で FX 変換後も開始・終了コマが一致。振付の生成には一定テンポの拍が必要です。 |
| [字幕配置](docs/recipes/auto-place.md) | 前景の透明度か保護枠を使います。候補追加で人物・文字との重なりは **425 → 0**（歌詞表示 867 コマ）、別テイクの人物・題字枠では **246 → 0**（740 コマ）。最初のテイクで 4 行の字が小さくなりました。 |
| [発音の下書き](docs/mora-draft.md#歌声と音価を使う場合) | **合成音**の 1,120 箇所で発音時刻の平均絶対誤差は等分 23.09 ms、歌声向け補正 4.77 ms。実曲で各 960 コマの口形を出力しましたが、歌声との同期精度は未確認です。 |
| [振付の移植](docs/story.md#振付の生成と切出し) | 3D モデル 1 体で手首の平均ずれは **20.99 → 15.62 px**。腕や衣装など 17 組を検査し、干渉は 960 コマ中 **288 → 0**。同じ画角で腕や袖が見切れるコマは 200 → 228 に増えました。 |

表の[振付移植の結果](docs/evaluations.md#生成振付の移植)は最初のテイクのものです。従来のカメラ補正に鎖骨の動きと両手の間隔の調整を加えると、1,014 コマの[移植計算](docs/evaluations.md#同じ組の中で比べた差)は 0.180 → 1.216 秒に増えました（各 8 回の中央値）。

</details>

### 受け渡しと画角の再検査

| 確認したこと | 結果 | 使うときの注意 |
| --- | --- | --- |
| 字幕と FX の保護枠 | 7 種のカメラ動作を含む合成試験で、画面内 22,098 件の最大差が **10.914 px → 0.0011 px 未満** | EXIF 回転後の原画を基準にします。`story prepare` の配置の編集先は `layout.json` に統一しました。 |
| 暗帯の切り替え | 33 行の実曲で `--panel-gap-s 1.5` を指定すると **7 回 → 2 回** | 帯は 12 → 25 行。仮の楽節名で揃える場合は 13 行、切り替え 6 回でした。 |
| 連母音と長音 | 3 曲 4 テイクで確認候補 **126 境界**。1,077 モーラの時刻と口形出力は変更前と一致 | うち 909 モーラは仮の読みです。境界の正しさは試聴で確認します。 |
| 鎖骨補正後の画角 | 上表の 1 体で、提案した焦点距離を試すと腕・袖の見切れは **228 → 0 コマ**、別テイクも **243 → 0 コマ** | 各 960 コマ。関節に 27 px の余白を指定し、画角を広げた場合です。自動でカメラは動きません。 |
| 秒・コマ・整数拍 | 合成 **3,264 入力**で計算どおりに切り出し。別に 80 万件で拍の目印の丸め違いが **1,058 → 0 件** | 既存 2 曲 124 カットの同期表と振付ジョブは変更前と一致しました。 |
| 曲末の減速・拍子の変化 | 実演の小節頭を使った 2 例で、振付を止めた最初の原因箇所を表示。FX 単体は両方変換 | 自動推定した等間隔の拍表では実演の変速を判別できません。 |

[測定条件と限界](docs/evaluations.md#字幕と振付と時刻の受け渡し)に、帯の追加数、画角の違い、補間した拍の扱いを記載しています。[今回の再検査](docs/production-checks.md#振付と実モデルの受け渡し)では、体格の異なる 2 体への書き戻しまで確認しました。

### カタログ全体の成熟度

2026-12-28 時点の[機能カタログ](docs/maturity.md#確認方法)には、`model3d` を含めて **432 操作・18 ワークフロー** があります。下の[開発用の環境](#開発)で `uv run --no-sync orpheus validate` を実行すると、その環境で参照できる件数と定義の整合性を確認できます。

| [成熟度](docs/maturity.md#状態の意味) | 操作 | ワークフロー |
| --- | ---: | ---: |
| 本体・安定契約 | 21 | 1 |
| 実制作検証済み | 220 | 10 |
| 実験的 | 191 | 6 |
| 外部実装 | 0 | 1 |

例えば `mv story compile` は、[記載した変換と移植](docs/production-checks.md#絵コンテと拍の変換)で実制作検証済みです。単眼復元を含む `workflow.terpsichore` と、[低色差や明滅に課題が残るカット抽出](docs/production-checks.md#カット候補の限界)は実験的です。`uv run --no-sync orpheus show mv.story.compile` で対象範囲と限界を確認できます。

## 必要なもの

- **ソース版の本体**　Python 3.11〜3.13 と uv 0.13.5 以上。12 秒のデモには `fx` と `imageio-ffmpeg` 同梱の FFmpeg を使います。制作画面を開く場合は Tk も必要です。
- **対応環境**　macOS の `fx` は 15 以降が対象です。Windows ARM64 の OpenCV 対応は実験的で、OpenCV 内蔵の FFmpeg はありません。
- **3D**　`model3d` は本体の `--extra model3d` で追加できます。Daedalus・Terpsichore・Aether は Python 3.13 を使い、各手順の `--project` で個別に準備します。Blender を使う工程は[3D の手引き](docs/model3d.md)で確認してください。
- **Remotion**　Node.js 22 以上と [`package.json`](package.json) 指定の pnpm を使います。MV 本体の制作は保守凍結中で、既存プロジェクトの再描画・検証と[透過レイヤーの描画](docs/remotion-props.md)に対応します。新規の歌詞付き MV は [fx の通し例](docs/recipes/lyric-mv.md#まず通し例)から始められます。

[追加の依存関係・Python 配布版・既存の制作手順](docs/setup.md) ・ [配布物に入っているもの](docs/distribution.md)

## 範囲と限界

- 制作画面と `mv song` は試験提供中です。デモには歌声がないため、実曲では歌詞と口の動きが歌声に合うか耳と目で確認してください。
- 標準の試写は端末内で作ります。初回の環境構築や一部の外部ツールでは通信が発生します。共有前に、試写ページや履歴に含まれる歌詞・音源・パスを確認してください。
- `technical_pass` は動画の構造などを検査した結果です。作品の採用（`accepted`）は人が決めます。[機能ごとの確認範囲](docs/maturity.md)

<details>
<summary>別の試験で測った AI の作業全体（試写の作成から自己確認・報告まで）</summary>

[89.57 秒の 1 曲](docs/evaluations.md#本編用の下書きを同じ素材で比較した結果)で、独立した AI エージェントが同じ素材から試写を作り、自己確認と報告を終えるまでを測りました。字幕の事前確認を追加した版での結果です。

| 比較元 | 組数 | 平均所要時間 | 平均総トークン | キャッシュ済みの入力を除いた入出力 |
| --- | ---: | ---: | ---: | ---: |
| 改善前の版 | 6 組 | 42.8% 減 | 33.7% 減 | 7.3% 減 |
| Orpheus を使えない場合 | 別の 3 組 | 66.4% 減 | 50.9% 減 | 32.2% 減 |

素材作りと仕上げは対象外です。カット一覧とコピー先の照合を加えた後の制作全体の比較と、人による作品の採否は未確認です。ほかの曲でも同じ効果が出るか、料金が下がるかは確認していません。

</details>

## 開発

**開発用のセットアップ**　音声解析、映像合成、model3d、日本語の処理をまとめて準備します。`uv sync` は指定を省いた追加機能を外すので、併用する `--extra` は一度に指定します。

```sh
uv sync --locked --extra analysis --extra fx --extra model3d --extra japanese
uv run --no-sync orpheus validate
```

[セットアップとテスト](docs/setup.md#開発とテスト) ・ [コードの配置](docs/setup.md#ソースの配置) ・ [開発時の決まり](AGENTS.md) ・ [CI の検査項目](.github/workflows/ci.yml)

| コマンド・役割 | 実装と資料 |
| --- | --- |
| `mv` で試写・検品・工程管理 | [src/mv_pipeline](src/mv_pipeline/) ・ [入出力の仕様](contracts/) |
| `orpheus` で機能・入出力・検証記録を検索 | [src/orpheus_catalog](src/orpheus_catalog/) ・ [機能カタログ](docs/capabilities.md) ・ [JSON の形式](docs/formats.md) ・ [比較実験](docs/evaluations.md) |
| `model3d` でモデルを加工し、カメラ・照明を設定 | [tools/model3d](tools/model3d/) ・ [操作の索引](docs/model3d.md#操作の索引) ・ [非公開ツール一式が必要な既存レシピ](docs/model3d-dance.md) |
| `daedalus` で造形・塗膜・リグ・表情・揺れ・歩きを設定 | [tools/daedalus](tools/daedalus/) ・ [設定画から GLB と確認用 HTML を作る](docs/daedalus.md) ・ [Python API](docs/daedalus-api.md) |
| `terpsichore` で振付を生成し、動きを復元・移植 | [tools/terpsichore](tools/terpsichore/) ・ [BVH 出力と動きの照合](docs/terpsichore.md) ・ [拍ごとの譜面](docs/terpsichore-dance.md) |
| `aether` で深度合成用の背景を作り、4DGS と[計算だけの場面](docs/aether.md#光を前後から言い当てて描く)を描画 | [tools/aether](tools/aether/) ・ [入力と描画の設定](tools/aether/README.md) ・ [再生成と照合](docs/aether.md#別の場所に再生成する) |
| Remotion で描画 | [renderer](renderer/) ・ [環境構築](docs/setup.md#既存の-remotion-プロジェクト) |

## ライセンス

このリポジトリのコードと資料は [PolyForm Strict License 1.0.0](LICENSE) です。外部ツール・モデル・素材にはそれぞれの[利用条件](docs/dependencies.md)が適用されます。
