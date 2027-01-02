# Orpheus / オルフェウス

[![CI](https://github.com/Yuu6798/Orpheus/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuu6798/Orpheus/actions/workflows/ci.yml)
[![PolyForm Strict License 1.0.0](https://img.shields.io/badge/license-PolyForm%20Strict%201.0.0-blue.svg)](LICENSE)

**曲・歌詞・1 枚の絵から、手元のパソコンでミュージックビデオ（MP4）を作れます。**
標準の試写と書き出しは端末内で完結し、未公開の音源・歌詞・イラストを外部へ自動送信しません。

ブラウザーで歌い出し・口の動き・文字の出現時刻を直して JSON に保存でき、同じ素材で何度でも再現できます。ソース版では、曲に合わせた絵コンテ比較、既存動画の部分修正、3D キャラクターの造形・振付・撮影まで扱えます。

Orpheus is a local toolkit for making reproducible music videos from audio, lyrics, and images. Set `ORPHEUS_LANG=en` before launching the editor. [English guide](docs/en/getting-started.md) · [License](LICENSE)

**[まず試す](#まず試す)** ・ [何ができるか](#何ができるか) ・ [自分の曲で作る](#自分の曲で作る) ・ [絵コンテを比べる](#絵コンテを比べる) ・ [3D と撮影](#3d-キャラクターと背景を描く) ・ [実測値と成熟度](#実測値と成熟度) ・ [必要なもの](#必要なもの) ・ [開発](#開発)

---

## まず試す

素材も API キーも不要で、**12 秒のデモ動画（MP4）** を手元で作れます。

### コマンド 2 行で作る（Windows・macOS 15+・Linux）

[uv](https://docs.astral.sh/uv/) 0.13.5 以上と Python 3.11〜3.13 を用意し、[ソース一式（ZIP）](https://github.com/Yuu6798/Orpheus/archive/refs/heads/main.zip)を展開したフォルダーで実行します（初回のみネット接続が必要。Node.js・Blender 不要）。

```sh
uv sync --locked --extra fx
uv run --no-sync mv song projects/first --demo --size 640x360
```

> `uv run --no-sync` も含めて実行してください。`mv` 単独では OS のファイル移動コマンドになります。

完了すると `projects/first/` に次の 3 つができます。

- **`master.mp4`** — 12 秒のデモ映像と音
- **`review.html`** — ブラウザーで歌い出しを 1 コマ単位で調整し、`時刻表を保存` で JSON 出力
- **`sheet.jpg`** — 3 場面を 1 枚で見比べる一覧画像

### コマンドを使わずに試す

- **画面から起動（ソース版）** — 展開先の [Start-Orpheus.cmd](Start-Orpheus.cmd)（Windows）、[Start-Orpheus.command](Start-Orpheus.command)（macOS）、または `sh Start-Orpheus.sh`（Linux）を開き、「デモを試す」を実行します（Tk 付き Python が必要）。起動で止まったら [Windows-Help.html](Windows-Help.html) を確認してください（Smart App Control オン環境は未確認）。
- **体験版 ZIP** — 配布 ZIP を展開し、`Orpheus/はじめに.html` を Edge / Chrome で開きます（[体験版の違いと準備](docs/getting-started.md#体験版を受け取ったら)）。
- **ワークベンチ** — 編集と短い試写を 1 画面で続けるには `uv run --no-sync mv workbench projects` を使います（[使い方](docs/workbench.md)）。

---

## 何ができるか

| 目的 | 入口・手順 |
| --- | --- |
| 曲・歌詞・絵から MV を作る | [自分の曲で作る](#自分の曲で作る) ・ [カット表から字幕配置](docs/recipes/lyric-mv-draft.md) ・ [演出付き MV レシピ](docs/recipes/lyric-mv.md) |
| 静止画から動画を作る | [1 枚の絵](docs/recipes/one-image.md) ・ [複数の絵で縦動画](docs/recipes/stills-shorts.md) ・ [演出と合成（fx）](docs/fx.md) |
| 既存動画を部分修正する | [色タグ・カット検出と必要区間だけの差し替え](docs/recipes/video-refinish.md) |
| 絵コンテを比較・変換する | [3 案の絵コンテ比較](#絵コンテを比べる) ・ [素材と演出の台帳管理](docs/story.md) |
| 口と文字を歌声に合わせる | [読みの下書き](docs/mora-draft.md) ・ [リップシンク](docs/lipsync.md) ・ [リリックモーション](docs/lyric-motion.md) ・ [字幕](docs/subtitles.md) |
| 音と動きを合わせる | [拍・打音解析](docs/audio.md) ・ [ダンス編集](docs/dance.md) ・ [3D カメラ段取り](docs/model3d/camera.md#段取りを組む) |
| 3D 造形・振付・撮影を行う | [Daedalus / Terpsichore / Athena / model3d / Aether](#3d-キャラクターと背景を描く) ・ [譜面から計算だけで描く](#譜面から計算だけで動画を描く) |
| 動作修正後に差分再計算・再演する | [接触補正・描画前検査・並列中割り](docs/parallel-rendering.md) ・ [演出台帳化と別衣装再演](docs/decompile.md)（実験的） |
| 仕上がりを検品・整理する | [書き出し前検査](docs/gate.md) ・ [動画検品](docs/inspect.md) ・ [納品動画](docs/deliver.md) ・ [退避と復元](docs/archive.md) |
| GPU 実行前に荷造り・回収を試す | [送信なしのリハーサル](docs/recipes/gpu-rehearsal.md)（実機受け渡しは実験的・未確認） |

手順に迷ったら、[目的別の最短ルート](docs/getting-started.md)または機能カタログで検索できます。

```sh
uv run --no-sync orpheus search "字幕配置" --limit 3 --brief
uv run --no-sync orpheus docs mv.fx.draft --text
```

---

## 自分の曲で作る

1. **試写を作る** — 音源・歌詞（`.lrc` または仮時刻用の `.txt`）・静止画を渡します（[詳細](docs/song.md)）。
   ```sh
   uv run --no-sync mv song projects/try --audio song.wav --lyrics words.lrc --image scene.jpg
   ```
2. **歌い出しを直して書き出す** — `projects/try/review.html` で時刻を調整して `timings.edited.json` を保存し、試聴確認後に `--reviewed` 付きで書き出します。
   ```sh
   uv run --no-sync mv song projects/final --from projects/try --lyrics timings.edited.json --reviewed
   ```
3. **さらに作り込む**
   - **口と文字を別々に動かす** — [発音と文字の編集](docs/cue-editor.md) → [試写 MP4](docs/cue-movie.md)（[見本台本](examples/lyric-motion/timing.json)）。
   - **カメラや演出を加える** — [歌詞付き MV レシピ（fx）](docs/recipes/lyric-mv.md) ・ [工程の確認](docs/workflow.md) ・ [検品](docs/inspect.md)。
   - **既存動画に演出を足す** — 正しい BT.601 / BT.709 の SDR 動画は再圧縮せず背景にでき、`mv sheet pv.mp4 --cuts auto` から必要区間だけ差し替えられます（[手順](docs/recipes/video-refinish.md)）。

---

## 絵コンテを比べる

**`mv story`（実制作検証済み）** は、同じ曲と台本から **標準・余韻・律動** の 3 案を生成してブラウザーで見比べられます（8 秒の合成作例は素材不要）。

```sh
uv sync --locked --extra analysis --extra fx
uv run --no-sync python examples/story/run.py projects/story --adaptive
uv run --no-sync mv story compare projects/story/ledger projects/story/brief.json projects/story/adaptive/analysis.json projects/story/compare
```

`projects/story/compare/index.html` で 3 案を確認できます。続けて次の工程へ進めます。

- **字幕配置と漢字表記の確認** — `mv story prepare` で初稿と字幕配置一覧（`layout.jpg`）、`mv story refine` で見直し案、`mv story kanji` で同音異義語の候補確認ができます（[詳細](docs/story.md#mv-story-prepare-で初稿を字幕配置まで作る)）。
- **試写・振付ジョブへの変換** — `mv story compile` で FX タイムラインや Terpsichore 向け振付ジョブへ変換でき、人物や題字を避ける [自動字幕配置](docs/recipes/auto-place.md) や [発音の下書き](docs/mora-draft.md#歌声と音価を使う場合) も連携します（[詳細](docs/story.md#mv-story-compile-で実行用ファイルを作る)）。
- **2D の動きを 3D カメラへ移す** — `examples/image_to_stage/run.py` で静止画の寄り・パンを 3D 時刻表に変換できます（[詳細](docs/recipes/image-to-stage.md)）。

---

## 3D キャラクターと背景を描く

必要な工程から個別に始められ、各ツールはファイルで連携します。`Daedalus`・`Terpsichore`・`Athena`・`Aether` は独立した Python 3.13 環境で動く**実験的**ツールです。

| ツール | 役割と主な入口 |
| --- | --- |
| **[Daedalus](docs/daedalus.md)** | 設定画からメッシュ・塗膜・リグ・表情・揺れを生成。[合成人形デモ](docs/daedalus.md#まず合成人形を動かす) ・ [レイヤー分解から頭を組む](docs/daedalus-drawn.md#見本で試す) ・ [ブロック台帳差分構築と部品地図試写（`look`）](docs/daedalus.md#変わった部位だけ作り直す) ・ [接触補正](docs/daedalus.md#ボーンごとの距離場で接触を補正する) ・ [描画前検査](docs/daedalus.md#描画前の骨格と揺れの検査daedalus-preflight) ・ [骨格連動中割り](docs/daedalus.md#原画から歩行を中割りする) |
| **[Terpsichore](docs/terpsichore.md)** | 譜面からの力学振付生成と動きの復元・移植。[18 拍の譜面](docs/terpsichore-dance.md#最初の-18-拍) ・ [変更箇所だけの差分再計算](docs/terpsichore-dance.md#前の版から続ける計算2026-12-29) ・ [既存 VRM 骨格への移植](docs/terpsichore.md#既存の-vrm-などの骨格を踊らせる) |
| **[Athena](docs/athena.md)** | 「何秒に斬る・当たる・着地する」の譜面から、疾走・刀・槍・被弾の動きを計算。[6 秒の見本](docs/athena.md#まず-6-秒を動かす) ・ [動作の一覧](docs/athena.md#動作の一覧) ・ [できた動きの検査](docs/athena.md#検査で分かること) ・ [他のエンジンに渡す](docs/athena.md#他のエンジンに渡す) |
| **[model3d](docs/model3d.md)** | 3D モデルの加工、カメラ・照明・要素別レンダリング。[操作の索引](docs/model3d.md#操作の索引) ・ [舞台描画](docs/model3d/stage.md#舞台で描く) ・ [要素別出力](docs/model3d/passes.md#要素別に描く) |
| **[Aether](docs/aether.md#描画方式の選び方)** | 人物と 3DGS / 4DGS 背景を CPU で合成。[合成デモ](docs/aether.md#合成素材で両方式を試す) ・ [Numba 高速版](docs/aether.md#高速版を使う) ・ [3 層深度付き中割り（`keyflow`）](docs/aether.md#原画と深度から中割りする) ・ [双方向照明予測（`laplace`）](docs/aether.md#光を前後から言い当てて描く) ・ [嵐舞台と効果音（`storm`）](docs/aether.md#きっかけの表から嵐の舞台と効果音を描く) |

### 譜面から、計算だけで動画を描く

Blender も画像生成も使わず、見本の譜面と人形から踊り・カメラ・景色・MP4 までを 1 回で生成します（実験的）。

```sh
uv sync --locked --extra fx --extra model3d
uv sync --locked --project tools/terpsichore --python 3.13
uv sync --locked --project tools/daedalus --python 3.13
uv sync --locked --project tools/aether --python 3.13 --extra fast
uv run --no-sync python examples/laplace_film/run.py projects/laplace-film --frames 120
```

`projects/laplace-film/video/<run_id>/dance.mp4` に 2 秒の見本が出力されます。既定で描画前に動きと接触を検査し、書き出した動画を元のコマと照合します。自分の人物・譜面・曲の指定方法は [手順書](docs/recipes/laplace-film.md) を参照してください。

### 主な 3D ワークフロー

- **背景と人物の前後合成（`aether demo`）** — `uv run --no-sync --project tools/aether aether demo projects/aether-demo` で、人物と光球の前後が入れ替わる 16 コマの深度合成ビューアーを確認できます。`aether stage`（深度分離合成）と `aether bake` → `aether render`（同一空間描画・Numba 高速化・共有風場・花びら・動きぼけ）を選べます（[詳細](docs/aether.md#同じ空間で描画する)）。
- **動作修正後の差分再計算・検査・並列中割り** — [部位・コマ単位の数値編集](docs/dance.md#動作と衣装とカメラの変更を統合する)後、`daedalus contact` → `daedalus inbetween` → `daedalus preflight` → `mv gate preflight` → `aether render --reuse` → `aether keyflow --reuse` の順で変更範囲だけを再計算・検証できます（[通し手順と並列数の目安](docs/parallel-rendering.md)）。
- **自作映像の演出台帳化と別衣装での再演** — `mv decompile` でカット・キメ・カメラを台帳化し、`mv decompile-recast` で別の体格・衣装のモデルへ全カットを再演できます（[詳細](docs/decompile.md)。自作または利用許諾のある映像のみ、無許諾転用不可）。

---

## 実測値と成熟度

実制作での確認範囲は [production-checks.md](docs/production-checks.md)、各条件の比較記録は [evaluations.md](docs/evaluations.md) にまとめています。

### 代表的な実測値

| 領域 | 測った内容と結果 | 注意・限界 |
| --- | --- | --- |
| **2D 実制作（verified）** | 実曲 3 曲（計 111.2 秒・3,336 コマ）で演出制限・配役・絵コンテ変換・字幕配置・発音下書き・振付移植の 6 機能を確認（[詳細](docs/production-checks.md)） | 顔や揺れなど未入力の検査は対象外。採否は人が確認 |
| **字幕配置の高速化** | 動画背景 960 枚の比較画像生成が **103.83 → 34.78 秒**（66.5% 減）、CLI 入出力トークン **17.3% 減**（[条件](docs/evaluations.md#準備時間と-cli-の入出力)） | 音源解析・保護枠作成・全編書き出しは含まない |
| **Daedalus（実験的）** | [ブロック台帳](docs/evaluations.md#変わった部位だけを作り直し粗い殻で先に動かす)で前髪変更が立ち姿 **34.0 → 11.1 秒**・組立一式 **121.2 → 13.4 秒**（SHA-256 一致）。[先読み物理](docs/evaluations.md#急な歩き出しの手前で髪と布の揺れを直す)で合成 153 骨のめり込み **6.4690 → 0.1812 mm** | [実キャラ中割り単体](docs/evaluations.md#両袖の接触と旋回後の原画の追加)では生の前景色差 8/255 超が平均 21.87% 残存 |
| **Terpsichore（実験的）** | [釣り合い計算の高速化](docs/terpsichore-dance.md#前の版から続ける計算2026-12-29)で実制作 1,558 コマが **843 → 443 秒**（ビット一致）。7 回修正の合計は差分再計算で **228.3 → 28.9 分** | 計算上の物理整合であり、踊りの良し悪しは人が判断 |
| **Aether（実験的）** | [Numba 版](docs/evaluations.md#実キャラクターの描画時間と高速版の色と深度を比べる)で実キャラ 1 コマ中央値 **21.76 → 5.30 秒**。[双方向照明予測（`laplace`）](docs/evaluations.md#光を前後から言い当てた絵と全部を測った絵)で実キャラ 60 fps 平均差 **0.37/255**・全体 CPU 約 **12% 減**（[布対応 30 fps](docs/evaluations.md#布の変位を反映した光の予測と再描画の範囲)は 8/255 超 0.0478%）。[2 ワーカー描画](docs/evaluations.md#描画の四コマ分割と検証付き再利用)は合成 64 コマで **1.84 倍** | 並列数の効果は入力と空きメモリに依存。別機種間のバイト一致は未保証 |
| **演出台帳再演（実験的）** | [12 カット 15 秒の再演](docs/evaluations.md#衣装と体格を替えた十二カットの再演)で衣装面の侵入 **22.739 → 0 mm**・瞳遮蔽 0 コマ、同一環境で全 746 ファイル一致 | 自作・許諾映像のみ対象。画質・演技の採否は人が判断 |

<details>
<summary>2D 制作・受け渡し・AI 作業比較の詳細リンクを見る</summary>

- **既存動画の部分差し替え**: 1 秒修正時の範囲外差分が全編再符号化 96 コマ → 前後再利用 **0 コマ**（[詳細](docs/evaluations.md#既存動画の再仕上げ)）。
- **保護枠・画角・時刻の受け渡し**: 保護枠の最大差 `10.914 → <0.0011 px`、画角提案で袖見切れ `228 → 0 コマ`（[詳細](docs/evaluations.md#字幕と振付と時刻の受け渡し)）。
- **AI 作業全体の比較**: 89.57 秒の 1 曲で改善前比 所要時間 **42.8% 減**・総トークン **33.7% 減**（[詳細](docs/evaluations.md#本編用の下書きを同じ素材で比較した結果)）。
- **実キャラ前髪の束単位再利用**: 102 束中 1 束修正で平均 **47.7 → 28 秒**、1 画素差なし（[詳細](docs/evaluations.md#実キャラクターの前髪を直した束だけ塗り直す)）。
- **背景分離と 3 層輪郭補正（合成 120 コマ）**: 平均誤差面積率 **0.758% → 0.558%**（[詳細](docs/evaluations.md#背景と動く衣装を分けた場合)）。

</details>

### カタログ全体の成熟度

2027-01-02 時点の[機能カタログ](docs/maturity.md#確認方法)には、`model3d` を含めて **456 操作・18 ワークフロー** があります。個別の範囲と限界は `uv run --no-sync orpheus show <ID>` で確認できます。

| [成熟度](docs/maturity.md#状態の意味) | 操作 | ワークフロー |
| --- | ---: | ---: |
| 本体・安定契約 | 21 | 1 |
| 実制作検証済み | 220 | 10 |
| 実験的 | 215 | 6 |
| 外部実装 | 0 | 1 |

---

## 必要なもの

- **本体（ソース版）** — Python 3.11〜3.13 と uv 0.13.5 以上（デモには `fx` と同梱 FFmpeg を使用。画面起動には Tk が必要）。
- **OS の注意** — macOS の `fx` は 15 以降。Windows ARM64 の OpenCV は実験的。
- **3D ツール** — `model3d` は `--extra model3d`。Daedalus / Terpsichore / Athena / Aether は Python 3.13 で `--project` ごとに同期。Blender 利用工程は [3D の手引き](docs/model3d.md) を参照。
- **Remotion（保守凍結中）** — Node.js 22+ と [`package.json`](package.json) 指定の pnpm（既存案件の再描画と[透過レイヤー描画](docs/remotion-props.md)向け。新規 MV は [fx レシピ](docs/recipes/lyric-mv.md#まず通し例)を推奨）。

[環境構築の詳細](docs/setup.md) ・ [配布物の内容](docs/distribution.md)

## 範囲と限界

- 制作画面と `mv song` は試験提供中です。実曲の歌詞・口の動きは必ず耳と目で確認してください。
- 標準処理は端末内で完結しますが、初回セットアップや一部の外部ツールは通信を行います。共有前に試写ページや履歴内のパス・素材を確認してください。
- `technical_pass` は構造や数値の機械検査であり、作品の採用（`accepted`）は人が判断します（[成熟度の基準](docs/maturity.md)）。

---

## 開発

```sh
uv sync --locked --extra analysis --extra fx --extra model3d --extra japanese
uv run --no-sync orpheus validate
```

> `uv sync` は指定を省いた `--extra` を外すため、併用する追加機能は一度に指定してください。

[セットアップとテスト](docs/setup.md#開発とテスト) ・ [コードの配置](docs/setup.md#ソースの配置) ・ [開発時の決まり](AGENTS.md) ・ [CI 設定](.github/workflows/ci.yml)

| コンポーネント | 実装・資料 |
| --- | --- |
| `mv`（試写・検品・工程・演出台帳） | [src/mv_pipeline](src/mv_pipeline/) ・ [contracts](contracts/) ・ [演出台帳](docs/decompile.md) |
| `orpheus`（機能・形式・評価カタログ） | [src/orpheus_catalog](src/orpheus_catalog/) ・ [カタログ](docs/capabilities.md) ・ [形式](docs/formats.md) ・ [評価](docs/evaluations.md) |
| `model3d`（3D 加工・カメラ・照明） | [tools/model3d](tools/model3d/) ・ [操作索引](docs/model3d.md#操作の索引) ・ [既存レシピ](docs/model3d-dance.md) |
| `daedalus`（造形・リグ・揺れ・中割り） | [tools/daedalus](tools/daedalus/) ・ [手引き](docs/daedalus.md) ・ [Python API](docs/daedalus-api.md) |
| `terpsichore`（振付生成・復元・移植） | [tools/terpsichore](tools/terpsichore/) ・ [手引き](docs/terpsichore.md) ・ [譜面](docs/terpsichore-dance.md) |
| `athena`（アクションの動きと検査） | [tools/athena](tools/athena/) ・ [手引き](docs/athena.md) ・ [譜面とファイルの仕様](tools/athena/README.md) |
| `aether`（深度合成・4DGS・光予測） | [tools/aether](tools/aether/) ・ [設定仕様](tools/aether/README.md) ・ [並列・差分手順](docs/parallel-rendering.md) |
| Remotion（保守凍結中の描画） | [renderer](renderer/) ・ [環境構築](docs/setup.md#既存の-remotion-プロジェクト) |

## ライセンス

このリポジトリのコードと資料は [PolyForm Strict License 1.0.0](LICENSE) です。外部ツール・モデル・素材にはそれぞれの[利用条件](docs/dependencies.md)が適用されます。
