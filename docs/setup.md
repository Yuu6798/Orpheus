# 環境構築と開発

[最初の試写](../README.md#まず試す) ・ [目的別の最短ルート](getting-started.md) ・ [Windows で起動できないとき](../Windows-Help.html)

## 使う機能に合わせて準備する

ソース一式を展開し、`pyproject.toml` があるフォルダーで実行します。
Python 3.11〜3.13 と [uv](https://docs.astral.sh/uv/) 0.13.5 以上が対象です。
初回は Python や依存パッケージの取得にインターネット接続が必要です。

| やりたいこと | 準備 |
| --- | --- |
| まず試写を作る、歌詞と口を動かす | `uv sync --locked --extra fx` |
| 上記に加えて拍を解析する | `uv sync --locked --extra fx --extra analysis` |
| 3D の作業もする | `uv sync --locked --extra fx --extra analysis --extra model3d`。Blender を使う操作には別途 Blender が必要です |
| 日本語の漢字の読みと表記の候補（`mv story kanji` など）も使う | 上のどれかに `--extra japanese` を足す |
| Remotion で描く、描画コードを開発する | Python の環境に加えて Node.js 22 以上と [package.json](../package.json) 指定の pnpm 11.19.0 で `corepack pnpm install --frozen-lockfile` |

以下の Node.js の例では `corepack pnpm` でプロジェクト指定の版を使います。Corepack がない環境で指定の pnpm を用意した場合は、先頭の `corepack` を省けます。

`uv sync` は指定しなかった追加機能を外します。使うものをまとめて指定し、その後は `uv run --no-sync` で実行します。
PowerShell や macOS・Linux のシェルで `mv` を単独で打つと、ファイルの移動を意味します。
このガイドでは `uv run --no-sync mv`、仮想環境から直接呼ぶときは `orpheus-mv` を使います。

- **制作画面**には Tk が必要です。ソース版の起動は、Windows では [Start-Orpheus.cmd](../Start-Orpheus.cmd)、macOS では [Start-Orpheus.command](../Start-Orpheus.command)、Linux では [Start-Orpheus.sh](../Start-Orpheus.sh) を使います。どれも `--check` を付けると起動条件だけを調べます。フォルダーを移しても、次の起動で環境を直します。
- **英語で使う**には、起動する前に `ORPHEUS_LANG=en` を設定します。制作画面・編集画面・ワークベンチと、命令の主な案内とエラーが英語になります。既定は日本語です。`--response-json` の結果は言葉によらず同じです。[English guide](en/getting-started.md)
- **いま使えるもの**は `orpheus-mv features` で一覧にできます。[配布物ごとの違い](distribution.md)
- **OpenCV** は `fx` に含まれます。5.1 の macOS 向けパッケージは macOS 15 以降が対象です。Windows ARM64 対応は実験的で、OpenCV 内蔵の FFmpeg はありません。
- **FFmpeg** は実行可能な imageio-ffmpeg 同梱版を優先します。`ORPHEUS_FFMPEG` に `system` を指定すると PATH 上のものを使います。実行ファイルのパスでも指定できます。[依存ツールと利用条件](dependencies.md)

## 作りたいものから探す

目当ての機能を探して、必要な節だけ開けます。下の例は歌詞付き MV の候補と動作条件を調べ、試写を直す手順を表示します。

```sh
uv run --no-sync orpheus search "歌詞付きMV" --limit 3 --brief
uv run --no-sync orpheus doctor workflow.lyric_mv_fx --timeout 30
uv run --no-sync orpheus docs mv.song --toc
uv run --no-sync orpheus docs docs/song.md --section "時刻を直して書き出す" --text
```

新しい歌詞付き MV の通し例は [fx の制作レシピ](recipes/lyric-mv.md) にあります。`fx` だけで、合成音・架空の歌詞・画像から完成動画と工程の確認まで試せます。
次の例は新しい出力先で実行してください。

```sh
uv run --no-sync python examples/fx_mv/run.py projects/fx-mv-example
```

確認済みの範囲は `uv run --no-sync orpheus show mv.deliver.join` などで確認できます。
`verified` は、記載された操作と条件について実素材を使った記録があります。
`stable` は入出力の契約を保つ機能、`experimental` は試験提供中、`external` は別途用意する外部ツールです。

3D は大きな資料を開く前に操作を絞り込めます。たとえば舞台を描く場合は、`model3d` を追加して次の順で調べます。

1. `uv run --no-sync model3d ops render --brief` で描画に使う操作を一覧にします。
2. `uv run --no-sync orpheus docs model3d.render.stage --text --max-chars 1350` で「舞台で描く」の冒頭を読みます。
3. 入力の型や設定値をすべて見るには `uv run --no-sync model3d ops render.stage` を使います。

[機能カタログ](capabilities.md) ・ [3D の全操作](model3d.md) ・ [ダンス制作との接続](model3d-dance.md) ・ [3D の動作確認](model3d-review.md)

## Python 環境にインストールして使う

ソースから Python の配布版と同じ構成を試す場合は、別に展開したソース一式のルートで次を実行します。
ここで使う環境に開発用ツールを追加する場合は、下の「開発とテスト」の手順で同期し直してください。

```sh
uv sync --locked --no-dev --no-editable --extra fx
uv run --no-sync orpheus-mv --version
uv run --no-sync orpheus-mv fx demo projects/first-shot --width 640 --height 360 --duration 3
uv run --no-sync orpheus-mv fx render projects/first-shot/spec.json
```

動画は `projects/first-shot/fx_runs/` にできます。
`uv build` で作成する wheel には、Python の機能、入力の定義、プロンプト、資料が入ります。
別の仮想環境で使う場合は `uv pip install "dist/実際のファイル名.whl[fx]"` のファイル名を置き換えてください。
`model3d` は `uv build tools/model3d --out-dir dist` で作る別の wheel です。
Remotion の描画、外部スクリプト、`examples/` の実行にはソース一式を用意してください。

## 既存の Remotion プロジェクト

Remotion 本体での MV 制作は保守凍結中です。既存のプロジェクトの再描画や検証には次の経路を使えます。
[透過レイヤーを使う手順](remotion-props.md) もあります。どちらもブラウザーと端末内のループバック通信が必要です。

```sh
uv sync --locked --extra analysis
corepack pnpm install --frozen-lockfile
uv run --no-sync mv demo projects/demo
uv run --no-sync mv render projects/demo
uv run --no-sync mv verify projects/demo
```

初回描画で Chrome Headless Shell を取得します。`ORPHEUS_BROWSER` で既存のブラウザーを指定できます。
ffprobe は要りません（動画の検査も FFmpeg だけで行います）。ffprobe の結果で確かめたいときだけ、`ORPHEUS_FFPROBE` に実体を指定します。

保存先は `projects/demo/runs/<run_id>/` です。`video.mp4` を再生し、検証結果の `current_inputs_match` で描画後に入力が変わっていないか確認します。
失敗した描画の記録は、直前に成功した実行と区別されます。
[既存例](../examples/workflow/README.md) ・ [制作手順](runbook.md) ・ [外部レンダラー](external-renderer.md)

## 開発とテスト

```sh
uv sync --locked --extra analysis --extra fx --extra model3d --extra japanese
corepack pnpm install --frozen-lockfile
uv run --no-sync ruff check
uv run --no-sync ty check --error-on-warning
uv run --no-sync python .github/check-quality-limits.py
uv run --no-sync orpheus validate
uv run --no-sync pytest -q -rs -m "not blender"
corepack pnpm typecheck
corepack pnpm test                     # 画面（HTML）のテストを含む（tests/ui/。script の検査に typescript を使う）
corepack pnpm test:e2e                 # 編集画面とワークベンチを実ブラウザーで操作（下の説明）
```

- 4 つの追加機能（`analysis`・`fx`・`model3d`・`japanese`）のどれかが無いと、対応するテストは飛ばされます。`pytest` は始めと終わりに足りない名前を「未検証あり」と表示します。`-rs` でスキップの理由を確認します。Blender と VRM Add-on が必要なテストは `pytest -m blender` で選択し、CI の専用ジョブで実行します。
- `ty` は `src`・`scripts`・`examples`・`.github`・`tools/gpu_job`・`tools/preview` を検査します。`tools/model3d`・`tools/terpsichore`・`tests` の型の指摘、`zip` の `strict` の無い所、複雑度 45 を超える関数は、`.github/quality-limits.json` の件数より増えると `check-quality-limits.py` が止めます。減らしたら `--update` で上限を下げ、増やす必要があるときは理由を PR に書いて `--update --allow-increase` を使います。
- `pnpm test:e2e` は Chrome Headless Shell か `ORPHEUS_BROWSER` の Chrome 系ブラウザーを、使い捨てのプロファイルで起動します。無ければ理由を出して skip し、`ORPHEUS_REQUIRE_BROWSER=1` では失敗にします。使う Python は `ORPHEUS_PYTHON` で指定します。
- 制作画面（Tk）の検査は `uv run --no-sync python .github/check-start-window.py` です。画面を出せる環境が要ります。
- 基準版との描画比較は、Git の履歴がある環境で `uv run --no-sync python tools/check_golden.py` を実行します。浅いクローンで基準のコミットがないときは `--fetch` を付けると origin から取得します。
- 描画を変えたときは Remotion のデモを再検証します。fx の変更では [Python 配布版の例](#python-環境にインストールして使う)の末尾 2 行も実行し、出力の `technical_pass` を確認します。
- 変更ごとにブランチを分け、Conventional Commits 形式でコミットして PR を作成します。依存を変える場合は `uv.lock` または `pnpm-lock.yaml` も更新します。`contracts/` の変更には承認が必要です。GPL のコードは含めません。

[開発の決まり](../AGENTS.md) ・ [Claude Code 向けの手順](../CLAUDE.md) ・ [CI の検査項目](../.github/workflows/ci.yml)

## ソースの配置

| 探しているもの | フォルダー |
| --- | --- |
| 工程管理、入力の検査、各コマンド | [src/mv_pipeline](../src/mv_pipeline/) ・ [入力と出力の契約](../contracts/) |
| 検索用のデータ、資料と評価記録の照合 | [src/orpheus_catalog](../src/orpheus_catalog/) |
| Remotion での描画 | [renderer](../renderer/) |
| 独立した 3D パッケージ | [tools/model3d](../tools/model3d/)。MV 本体とファイルで受け渡します |
| 合成例や外部ツールとの接続 | [examples](../examples/) ・ [scripts](../scripts/) ・ [prompts](../prompts/) |
| 配布物と検証 | [体験版の作成](../tools/preview/README.md) ・ [tests](../tests/) |

`projects/` は Git の管理対象外です。音源や画像、編集中のファイルは別途バックアップしてください。

## 関連資料

- [音源分離・歌詞同期との接続](adapters.md)には別途モデルと実行環境を用意します。外部へ素材を渡す前に、送信先・利用条件と共有範囲を確認してください。フックや外部スクリプトは、内容を確認して信頼できるものだけ実行します。
- [機能の成熟度](maturity.md) ・ [評価の記録](evaluations.md) ・ [実装の検証](implementation-validation.md) ・ [納品物の検証](validation.md)
- [当初の設計の記録](design.md) ・ [ロードマップ](roadmap.md) ・ [制作後の振り返り](after-production.md)
