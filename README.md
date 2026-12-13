# Orpheus / オルフェウス

[![CI](https://github.com/Yuu6798/orpheus/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuu6798/orpheus/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

音源・歌詞・画像・設定ファイルから、**ローカルで再生成できる**ミュージックビデオ（MV）を組み立てる道具箱です。
Python が入力の検証と工程の記録を担い、描画は Remotion（2D の MV）、OpenCV（演出・ダンス合成）、Blender（3D。外部プロセス）に任せます。

> Orpheus is a local, reproducible toolkit for building music videos from audio, lyric timings, images and JSON specs.
> Python validates inputs and journals every step; rendering is delegated to Remotion, OpenCV and (optionally) Blender.
> Documentation is in Japanese.

**はじめて使う方へ**　Windows では [uv](https://docs.astral.sh/uv/) 0.13.5 以上を用意し、展開したフォルダーで
[Start-Orpheus.cmd](Start-Orpheus.cmd) をダブルクリックしてください。最初は「デモを作る」で 12 秒の動画を作れます。
次は「手元の素材で作る」で音源、歌詞、画像を選びます。[試写と歌詞の修正手順](docs/song.md)

起動画面は実験的な機能です。初回の環境構築はインターネット接続が必要です。制作と試聴はこの端末で行い、API キーは不要です。
起動できないときは同じフォルダーの [Windows-Help.html](Windows-Help.html) を開き、表示された番号を確認してください。
Smart App Control がオンの環境では起動未確認です。ブロックされた場合は保護設定を変えずに通知内容を確認してください。
画面を使わずに試す場合は [5 分で試す](#5-分で試す) に進んでください。

## 特徴

- **再現できる**: 入力は SHA-256 で記録し、同じ入力なら再描画しない。出力ごとに入力の写しと検証結果を残す。
- **目的から始められる**: `orpheus search "目的"` で workflow を逆引きし、`starters` から既存の合成例をそのまま試せる。
- **勝手に送信しない**: 生成 AI の API、クラウドへの送信、公開は行わない。初回のブラウザー取得など環境依存の通信と、明示した外部プログラムの副作用は能力目録に表示する。
- **採点しない**: 自動で出すのは構造の検査（`technical_pass`）だけ。作品としての採否（`accepted`）は人が記録する。
- **契約を守る**: MV の入出力の形は `contracts/` の JSON Schema が正典。拡張機能の設定はその外で版を管理し、実制作の確認範囲を操作ごとに記録する。

## 何ができるか

並びは、入口（`orpheus search`）→ 現行の実装を実素材と照合した記録がある道具 → 実験的な道具 → 本体（安定契約）の道具の順です。
本体のうち `mv render` の描画（静止画のパン・ズーム・クロスフェード・1 行字幕）は、安定契約の範囲ですが、実制作では使っておらず、保守凍結です（[roadmap](docs/roadmap.md) の「現状」）。Remotion を透過レイヤーの部品として使う `mv layer render` は、これとは別です。

| 入口 | できること | 状態 | 詳細 |
|---|---|---|---|
| `orpheus search "目的"` | 制作目的から workflow と道具を検索し、必要資産、既存スターター、依存の解決方法、通信可能性、パラメータ整備率を JSON で読む | 本体 | [capabilities](docs/capabilities.md) |
| `mv fx render` / `stills` | 1 枚絵から、カメラ・空間レイヤー・局所光・調色で動画を作り、4 版を並べて比べる（深度とマスクは任意。無ければ、それを使う機能だけが使えない） | 実制作検証済み（記載範囲） | [fx](docs/fx.md) |
| `mv fx timeline` | いくつもの fx のショットを、カット・クロスフェード・黒・フラッシュ・焼け抜けでつないで 1 本にする。`--hooks` で、炎・刃の火・火の粉・灯の点灯・稲光・雨・暖色の光・形に集まる光の粒などの演出の部品（`fx.fire`・`fx.sky`・`fx.accent`・`fx.particles`）を掛ける | 実制作検証済み（`render`・`plan` の記載範囲） | [fx › timeline](docs/fx.md#timeline複数のショットをつなぐfx-timeline02)、[演出の hooks](docs/fx.md#演出の-hooks火空と天気明かり) |
| `mv overlay` | 透過の連番（PNG）やアルファつき動画を土台に重ねて、fx と同じ式と印で H.264 にする | 実制作検証済み（記載範囲） | [fx › overlay](docs/fx.md#overlay透過レイヤーの重ね合わせfx-lyric-1) |
| `mv deliver join` / `review-copy` / `split` | 描いた区間の動画を再エンコードせずにつなぎ、音を付けて元データの MP4 にする。確認用の小さい版（2 パス）と、受け渡しの片（結合の bat と SHA256SUMS つき）も作る | 実制作検証済み（記載範囲） | [deliver](docs/deliver.md) |
| `mv export subtitles` | 歌詞の行の時刻から、字幕ファイル（SRT・WebVTT・LRC）と動画の概要欄に貼る歌詞を書く | 実制作検証済み（SRT・VTT・概要欄） | [subtitles](docs/subtitles.md) |
| `mv export remotion-props` | analysis / storyboard から、Remotion 側が秒を扱わずに済むコマ番号だけの props.json を書く | 実制作検証済み（記載範囲） | [remotion-props](docs/remotion-props.md) |
| `mv layer render` | Remotion の透過レイヤーの描画を工程として包み、版・sha256・ブラウザー・描画時間・決定論の確認を台帳に残す | 実制作検証済み（記載範囲） | [remotion-props › 台帳](docs/remotion-props.md#描画を台帳に載せるmv-layer-render) |
| `mv audio keys` | 打点の記録から fx-shot の光の強さのキー（稲妻の明滅）を作り、その光のキーだけを置き換えた spec を隣に書く | 実制作検証済み（記載範囲） | [audio](docs/audio.md) |
| `mv audio end` / `mv gate tail` | 指定窓で音の終わりと、その後に続く映像の長さを測る | 実制作検証済み（計測の範囲） | [audio](docs/audio.md) / [gate](docs/gate.md) |
| `mv fx guides` | 素材の絵に座標の目盛りを重ねて、光や炎を置く位置を読む | 実制作検証済み（PNG） | [fx › 見比べの補助](docs/fx.md#見比べの補助目盛り基準の列比較動画) |
| `mv fx legacy` | 手元の描画スクリプトを、リポジトリに入れずに呼んで run として記録する。`--cuts` で区間を同時に描き、`mv deliver join` でつなぐ | 実制作検証済み（接続口） | [fx › legacy 接続](docs/fx.md#legacy-接続) |
| `mv dance finish` | 完成済みの不透明コマに仕上げと音を付けて書き出す（透過要素の全体合成は別） | 実制作検証済み（記載範囲） | [dance](docs/dance.md) |
| `mv handoff check` | 別の担当から届いた絵の機械的な検査（変えてよい範囲の外が元の絵と同じか・大きさ）。範囲の外を元に戻した絵も書ける | 実制作検証済み（記載範囲） | [handoff](docs/handoff.md) |
| `mv sheet` | 動画や透過連番の指定時刻・出来事のコマを 1 枚に並べて見る（合否なしの閲覧用） | 実制作検証済み（動画比較） | [sheet](docs/sheet.md) |
| `model3d` | 設定画や既存モデルから、部位と骨の対応・加工レシピ・検査・書き出し・動きの移し替え・舞台描画を記録つきで進める | 操作別：実制作検証済み／実験的 | [model3d](docs/model3d.md) |
| `mv fx quick` | 一枚絵から、寄り → 線に沿って移る → 山場（閃光・揺れ・火花・衝撃の輪。静かな絵は山場なしの型）→ 全景へ引く → 暗転の一式（spec・timeline・hooks・plan.md）を組み、下見の一覧と本番を描いて、確認の画像と要約を出す | 実験的 | [一枚の画像から動画](docs/recipes/one-image.md) |
| `mv audio grid` | 曲の音の立ち上がりに一定のテンポの格子を当てはめ、拍と小節の頭の時刻を推定して、音源か analysis.json の隣に書く（dance・fx-timeline の `beats` がそのまま読める。値は推定） | 実験的 | [audio](docs/audio.md) |
| `mv audio hits` | 曲の音から、強打（ときどき光らせるものに使う疎な一覧）と、帯域差分の打点（強さつきの密な一覧）の時刻を推定して、音源か analysis.json の隣に書く（格子の記録を渡せば小節と拍の位置も。値は推定） | 実験的 | [audio](docs/audio.md) |
| `mv dance` | 緑背景の人物動画をステージに合成し、カメラと縦の歌詞を載せる | 実験的 | [dance](docs/dance.md) |
| `mv gate` | 書き出し前の機械的な検査（歌詞時刻・UI 枠・拍・書き出し）、歌詞の行・秒の確認表、透過連番から起こす timeline、完成動画の明滅の回数（`mv gate flashes`。規格への適合は判定しない）、分離ボーカルの声の区間・音符・旋律の繰り返しのずれ（`mv gate voice`・`notes`・`repeat`。数字だけ） | 操作別：実験的（`check` ほか）／実制作検証済み（`timeline`・`faces`・`final`） | [gate](docs/gate.md) |
| `mv inspect` | 生成動画の異常候補をコマと秒で見つけ、分類し、設定画と照合して修正計画を書く | 実験的 | [inspect](docs/inspect.md) |
| `mv init … render verify` | 音源・歌詞時刻・静止画・演出 JSON から、パン・ズーム・クロスフェードと歌詞テロップつきの MP4 を描く | 本体（実制作では未使用・保守凍結） | [runbook](docs/runbook.md) |
| `mv workflow` | 用途別（fx timeline / 既存の歌詞 MV / ダンス編集）に必要な工程を並べ、現在のファイルから完了を確認する | 本体（fx経路は実験的） | [workflow](docs/workflow.md) |
| `mv run-adapter` | 手元に入れてある歌詞同期器・音源分離器を argv 設定で呼び、結果を取り込む | 本体 | [adapters](docs/adapters.md) |

fx や dance に無い描き方を自前のスクリプトで書くときは、色・記録・つなぎ・検査だけを借りられる（[自前の描画スクリプトから乗る](docs/external-renderer.md)）。

「本体（stable）」は既存の安定契約の範囲です。2026-11-20 に制作記録を見直し、現行実装を実素材で照合した操作を「実制作検証済み（verified）」へ更新しました。設定が `contracts/` の外にあることと、実素材で未確認であることを分けています。
「実験的（experimental）」には、残る確認事項と昇格条件を付けています。確認範囲・根拠・限界・次の見直し時期は [機能の成熟度](docs/maturity.md) と `orpheus show ID` の `maturity_assessment` を参照してください。verified は機能・オプションの記載範囲に限り、作品の採用や全環境での再現を自動で保証する表示ではありません。

```sh
uv run orpheus capabilities --maturity verified
uv run orpheus show mv.deliver.join
uv run orpheus show model3d.vrm.bake_springs
```

## 必要なもの

| ツール | 版 |
|---|---|
| Python | 3.11〜3.13 |
| [uv](https://docs.astral.sh/uv/) | 0.13.5 以上（`uv self update` か `pip install -U "uv>=0.13.5"`） |
| Node.js（Remotion使用時） | 22 以上 |
| pnpm（Remotion・描画コードの開発時） | 11（`package.json` の `packageManager` に固定） |
| FFmpeg | MV は実行可能な imageio-ffmpeg 同梱版を優先。`ORPHEUS_FFMPEG=system` で PATH の版、パス指定で特定の実体を選べる |
| Blender | `model3d` の描画工程だけ。別プロセスで呼ぶ |

`fx` extra の OpenCV 5.1 の配布済み macOS wheel は macOS 15 以上が必要です。Windows ARM64 wheel は実験的で、OpenCV 内蔵の FFmpeg はありません（Orpheus の FFmpeg 外部プロセスとは別）。

初回の `mv render` では Remotion が Chrome Headless Shell を取得します。既存のブラウザーを使うときは環境変数 `ORPHEUS_BROWSER` に実行ファイルのパスを入れてください。
ffprobe は PATH のもの、無ければ Remotion 同梱版を使います（`ORPHEUS_FFPROBE` で指定可）。

## 5 分で試す

音源がなくても、次の 2 行で風景と器楽曲を生成し、12 秒の歌詞付き動画を作れます。

```sh
uv sync --locked --extra fx
uv run --no-sync mv song projects/first --demo --size 640x360
```

`projects/first/master.mp4` を再生してください。`sheet.jpg` では 3 場面を並べて確認できます。
この [mv song](docs/song.md) は実験的な操作です。合成音に歌声は含みません。

デモの出力先には新しいフォルダーか空のフォルダーを指定してください。
もう一度試すときは `projects/demo-2` のように名前を変えると、前の素材と設定を残せます。

まず目的から既存のスターターを確認できます。

```sh
uv run orpheus search "既存の資産で短い歌詞MVを作りたい"
uv run orpheus show workflow.lyric_mv_fx
uv run orpheus schema catalog
```

新規の歌詞付きMVは [fxのレシピ](docs/recipes/lyric-mv.md) から始めます。`workflow.lyric_mv_fx.starters` の通し例は、合成音・架空歌詞・幾何学画像を用意し、fx timeline → 透過PNG → overlay → 音声付き動画 → workflow checkを通します。外部スキルやNode・ブラウザーは不要です。実曲の同期精度・作品の採否・制作速度の比較ではありません。

```sh
uv sync --locked --extra fx
uv run --no-sync python examples/fx_mv/run.py projects/fx-mv-example
```

保守凍結中のRemotion本体は `workflow.lyric_mv` と [既存例](examples/workflow/README.md) を残しています。`stable` は既存契約の分類で、新規制作への推薦とは別です。Remotionを使う例・歌詞層の描画にはブラウザーとloopback通信が必要です。既存の小さなMVデモを試す場合は、リポジトリのルートで次を実行します。

```sh
uv sync --locked --extra analysis
pnpm install --frozen-lockfile
uv run mv demo projects/demo
uv run mv render projects/demo
uv run mv verify projects/demo
```

動画は `projects/demo/runs/<run_id>/video.mp4`、検証結果は同じフォルダーの `verification.json` に出ます。検証記録には凍結入力と現在入力のSHA-256、および `current_inputs_match` が含まれます。
拡張機能にも同じ形で合成素材のデモがあります（`--extra fx` が要ります）。

```sh
uv sync --locked --extra analysis --extra fx --extra model3d
uv run mv fx demo projects/fxdemo && uv run mv fx render projects/fxdemo/spec.json
uv run mv dance demo projects/dancedemo && uv run mv dance render projects/dancedemo/spec.json
uv run mv inspect demo projects/inspectdemo && uv run mv inspect check projects/inspectdemo/inspect.json
uv run model3d demo projects/model3d-demo && uv run model3d run projects/model3d-demo/recipe.json
```

`uv sync` は指定しなかった extra を外すので、使う extra は毎回まとめて書きます。

## Python 環境にインストールして使う

Python 3.11〜3.13 と uv がある環境で、ダウンロードしたソースのルートから専用環境へ入れます。
次の例では、この環境と出力先を新しく作ります。PowerShell や macOS・Linux のシェルでは `mv` が
ファイル移動の命令になるので、直接実行するときは `orpheus-mv` を使います。`uv run --no-sync mv` も使えます。

```sh
uv sync --locked --no-dev --no-editable --extra fx
uv run --no-sync orpheus-mv --version
uv run --no-sync orpheus doctor workflow.lyric_mv_fx --timeout 30
uv run --no-sync orpheus docs workflow.lyric_mv_fx --text
uv run --no-sync orpheus-mv fx demo projects/first-shot --width 640 --height 360 --duration 3
uv run --no-sync orpheus-mv fx render projects/first-shot/spec.json
```

動画は `projects/first-shot/fx_runs/` に出ます。`uv build` で作成する wheel は Python の機能、入力定義、プロンプト、資料を同梱しています。
別の仮想環境で使う場合は `uv pip install "dist/実際のファイル名.whl[fx]"` のように fx も選んでください。
配布版では `orpheus search "歌詞付きMV" --limit 1 --brief` の `starters` がインストール済みのコマンドを案内します。
`PROJECT_DIR` は新しい出力先の名前に置き換えてください。`orpheus --version` で版を確認できます。
`model3d` は別の wheel です。`uv build tools/model3d --out-dir dist` で作って同じ環境に追加すると、合成デモも使えます。
Remotion の描画にはソース一式・Node.js・pnpm が必要です。外部スクリプトや `examples/` を使うときもソース版を選んでください。

## 実曲で MV を作る流れ

手元の素材を試す最短の手順は [mv song](docs/song.md) です。

```sh
uv run --no-sync mv song projects/try --audio song.wav --lyrics words.lrc --image scene.jpg
```

`review.html` を開くと、試写と行ごとの時刻調整、JSON の保存ができます。時刻のない `.txt` も試写に使えます。
時刻を確認したら、`uv run --no-sync mv song projects/final --from projects/try --lyrics timings.edited.json --reviewed` で再出力できます。保存先に合わせて JSON のパスを指定してください。
確認後の書き出しや複数枚の画像、縦動画の指定は [手順と設定](docs/song.md#時刻を直して書き出す) を参照してください。

新規の歌詞付きMVは [公開レシピ](docs/recipes/lyric-mv.md) で、音源・歌詞時刻・画像 → fx timeline → 透過PNG → overlay → deliver と進めます。制作前に `mv workflow plan P/timeline.json --purpose fx-timeline --lyrics`、制作後に `mv workflow check P/workflow.json` で現在の入力と出力を照合します。Remotionで歌詞層を描く場合はloopback通信が必要で、禁止された環境でも外部PNGを使えます。実曲の歌詞時刻は試聴で確認し、工程完了と作品採用を分けます。

### 既存のRemotion経路（保守凍結）

ここは本体（Remotion で描く）経路の手順です。この経路の描画は実制作では使っておらず、保守凍結です（[roadmap](docs/roadmap.md) の「現状」）。
実作品の本編と縦の Shorts を描き直して照合した記録があるのは、`mv fx timeline` → `mv overlay` → `mv deliver` の道です（[fx › timeline](docs/fx.md#timeline複数のショットをつなぐfx-timeline02)、[deliver](docs/deliver.md)、範囲と限界は [機能の成熟度](docs/maturity.md)）。縦の Shorts の手順は `uv run orpheus show workflow.shorts_from_timeline` で読めます。

```sh
# 1. 用途を選ぶと、必要な入力・使うコマンド・次の工程への受け渡しが workflow.json に並ぶ
uv run mv workflow plan projects/song-a --purpose lyric-mv

# 2. 計画に沿って既存コマンドで進める（抜粋。全体は docs/runbook.md）
uv run mv init projects/song-a --audio song.wav --lyrics lyrics.txt --start 60 --duration 45
uv run mv analyze projects/song-a                       # 拍・BPM 候補（librosa）
uv run mv apply-edits projects/song-a timings.json      # 歌詞の行時刻（手修正）。モデルの同期結果は import-alignment
uv run mv export-brief projects/song-a                  # 演出担当（人や AI）へ渡す資料
uv run mv import-storyboard projects/song-a storyboard.json
uv run mv import-assets projects/song-a assets.json
uv run mv preview projects/song-a --studio              # Remotion Studio で確認
uv run mv render projects/song-a --profile final
uv run mv verify projects/song-a

# 3. 必要な工程が済んでいるかを現在のファイルから確認する（未実施・未確認なら終了コード 1）
uv run mv workflow check projects/song-a/workflow.json --out projects/song-a/workflow-report
```

- 時刻の 0 秒は切り出した音源の先頭です。元曲の開始秒と元ファイルのハッシュは別に残ります。
- 歌詞時刻やサビの区間は推測して確定扱いにしません。モデルの推定は `unreviewed` のまま取り込み、確認した行だけが本番描画に使えます。
- 拍や歌詞同期を意図して省くときは `mv workflow omit PLAN beats --reason "…"` で理由を記録します。省略は検査の合格には変わりません。
- 合成素材で全工程を通す実行例: `uv sync --locked --extra analysis` と `pnpm install --frozen-lockfile` の後、`uv run --no-sync python examples/workflow/run.py projects/workflow-example`（[examples/workflow](examples/workflow/README.md)）。

## リポジトリの構成

```
contracts/            MV の入出力契約（analysis / storyboard / assets の JSON Schema）。変更には承認が要る
src/mv_pipeline/      CLI `mv` と工程管理。fx / dance / gate / inspection はサブパッケージ
renderer/             Remotion のコンポジションと描画スクリプト（TypeScript）
tools/model3d/        自作 3D ツール `model3d`（別パッケージ。mv_pipeline と互いに import しない）
scripts/              既存の同期器・分離器・VLM を呼ぶアダプターの例（ネットワークに出るものは明記）
prompts/              演出担当へ渡す指示文（storyboard / 画像の様式）
examples/             契約の例と合成通し例。fx_mv/ はfx経路、workflow/ は既存Remotion経路
docs/                 手順・仕様・検証記録・ロードマップ
tests/                pytest。fx / model3d のテストは各 extra が無いと黙って skip される
projects/             作業用（Git には入れない。音源・画像・動画・鍵を置く場所）
```

## 範囲と限界

- 実曲の MV には、音源・正しい歌詞・対象区間・画像が要ります。合成素材の描画が通ることは、実曲の同期精度を保証しません。
- 画像は手動で搬入し、演出はファイルで受け渡します。画像生成 API、LLM への送信、Drive への公開は含みません。
- 歌詞同期器（Qwen）と音源分離器（Demucs）の接続スクリプトは同梱していますが、モデルの実行環境は別に用意します。
- 推定のしきい値・既定値には仮のものが残ります。操作ごとの実素材の確認範囲と残条件は [機能の成熟度](docs/maturity.md) と各ドキュメントに記録しています。
- 作品の素材・モデル・動画・鍵・費用はこのリポジトリに含めません。

## 開発

```sh
uv sync --locked --extra analysis --extra fx --extra model3d && pnpm install --frozen-lockfile
uv run pytest                  # 数分。fx / model3d のテストは各 extra がある環境でだけ走る
pnpm typecheck && pnpm test    # tsc --noEmit / node --test
```

- 開発の決まり（契約の不変、実測と推定の区別、依頼のない送信・公開の禁止、検証・依存のルール）は [AGENTS.md](AGENTS.md) が正です。Claude Code 向けの運用は [CLAUDE.md](CLAUDE.md)。
- 依存は `uv.lock` / `pnpm-lock.yaml` で固定し、直接依存は exact pin。依存を変えたら lock も同じ PR で更新します。
- CI（[.github/workflows/ci.yml](.github/workflows/ci.yml)）は Python 3.11 / 3.13 のテスト、Node の型検査とテスト、合成素材での描画（MV / fx / dance / inspect / model3d）、`pip-audit` を回します。成果物はアップロードしません。
- Python の両バージョンで音声解析と2種類の FFmpeg による復号を検証します。実際の Blender・VRM Add-on が必要なテストは `pytest -m blender` で選び、専用の CI ジョブで実行します。各ジョブは担当する pytest テストにスキップがあれば失敗します。
- main へ直接 push せず、トピックブランチから PR にします。コミットは Conventional Commits（日本語可）。

## ドキュメント

| 文書 | 内容 |
|---|---|
| [runbook.md](docs/runbook.md) | MV 制作の実行手順（入力 → 歌詞時刻 → 演出 → 描画 → 検証） |
| [workflow.md](docs/workflow.md) | 用途別の制作計画と完了確認 |
| [capabilities.md](docs/capabilities.md) | 制作目的から workflow と道具を逆引きする能力カタログ |
| [maturity.md](docs/maturity.md) | 操作ごとの成熟度、実制作の根拠、残る条件と次の見直し |
| [evaluations.md](docs/evaluations.md) | 道具を使うと作業の重さや出来がどう変わったかの記録（使う側と使わない側の比較）と、その測り方 |
| [after-production.md](docs/after-production.md) | 作品が終わったあとの知見の持ち帰り（洗い出し → 判断 → 引き継ぎ書と制作後記 → 凍結 → 小さな PR）と、知見の置き場 |
| [adapters.md](docs/adapters.md) | 歌詞同期・音源分離アダプターの共通形式と接続例 |
| [remotion-props.md](docs/remotion-props.md) | Remotion を透過レイヤーの部品として使うための、コマ番号だけの props の書き出し |
| [sheet.md](docs/sheet.md) | 時刻や出来事のコマを 1 枚に並べる閲覧用のシート |
| [subtitles.md](docs/subtitles.md) | 歌詞の行の時刻からの字幕ファイル（SRT・WebVTT・LRC）と、概要欄に貼る歌詞 |
| [fx.md](docs/fx.md) / [dance.md](docs/dance.md) / [gate.md](docs/gate.md) / [inspect.md](docs/inspect.md) / [handoff.md](docs/handoff.md) | 拡張機能の使い方と限界 |
| [deliver.md](docs/deliver.md) | 区間の動画のつなぎ、音を付けた元データ、確認用の小さい版、受け渡しの片 |
| [model3d.md](docs/model3d.md) / [model3d-dance.md](docs/model3d-dance.md) / [model3d-review.md](docs/model3d-review.md) | 3D ツールの使い方、既存制作レシピの接続、実行確認の記録 |
| [dependencies.md](docs/dependencies.md) | 採用ツールの版と利用条件（Remotion の利用条件を含む） |
| [implementation-validation.md](docs/implementation-validation.md) / [validation.md](docs/validation.md) | 実装と納品物の検証記録 |
| [design.md](docs/design.md) | 元の設計（設計時の仮名 `ugh-mv-pipeline` は本リポジトリの `Orpheus`） |
| [roadmap.md](docs/roadmap.md) | ロードマップ（実装前の計画を含む。実装済みの機能とは区別） |

## ライセンス

コードと資料は [Apache License 2.0](LICENSE) です。
依存するライブラリと外部ツール（Remotion、Blender、生成モデル、推定モデルなど）はそれぞれのライセンスに従います。GPL のコードは入れません。
