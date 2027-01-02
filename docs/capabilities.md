# AI向け能力カタログ

`orpheus` は、Orpheus にある道具を一覧・検索し、実行前提を調べる入口です。制作依頼から既存の道具を逆引きし、README や各資料を端から読む前に候補を絞ります。検索の軽い検査と `doctor` の詳しい検査は [availability](#availability-とコンポーネント状態) を参照。

```sh
uv run orpheus search "目の破綻を確認して直したい" --limit 3 --brief
uv run orpheus search "目の破綻を確認して直したい"
uv run orpheus show workflow.eye_rebuild
uv run orpheus capabilities --domain model3d --available-only
uv run orpheus workflows --query "朗読動画"
uv run orpheus capabilities --parameter-status undocumented
uv run orpheus workflows --machine-readable-only
uv run orpheus schema catalog
uv run orpheus validate
uv run orpheus docs model3d.check.animation --text
uv run orpheus evaluations --target workflow.one_image
```

出力は成功・失敗ともJSONです。成功は `{"ok": true, ...}`、失敗は次の形です。

`search` と `workflows` に `--brief` を付けると、`id`・`kind`・`maturity`・`score`（検索のみ）・`summary`・`docs`・登録状態（`available`、欠落時の `reason` と `missing`）・実行前提（`runnable`、検査範囲 `runtime_check`、不足時の `blocked_by`）・workflow の `starters` のコマンドを字下げなしの JSON で返します（`orpheus schema brief`）。必要条件を確認済みの明示代替は `alternative` に 1 件だけ出ます。引数・工程・成熟度の根拠は `uv run orpheus show ID --brief` で読みます。

要約表示では、同じ目的の現行経路が上位にあり、登録済みで実行できる場合にだけ、その経路を代替として指定した凍結経路を省きます。検索語のない `workflows --brief` は、同じページに代替があるかを確認します。テスト用の `script.*_standin` も通常の要約検索では省きます。表示件数の上限はこれらの処理後に適用します。

特定の経路を探すときは ID を直接指定するか、検索語に `Remotion`・「凍結」・「代役」・`standin` などを含めます。MCP の `orpheus_search` も既定の `brief=true` で同じ表示になります。候補を省かずに確認するには、CLI の `--brief` を外すか、MCP で `brief=false` を指定します。

`show ID --brief` は通常の詳細から評価履歴（`evaluations`）だけを省き、1行の JSON にします。表示を省いても記録の検証は行います。履歴の要点は `uv run orpheus evaluations --target ID --brief`、全履歴の見出しも一緒に読むときは `uv run orpheus show ID` を使います。

```json
{
  "ok": false,
  "error": {
    "code": "NOT_FOUND",
    "message": "能力または workflow が見つかりません: ...",
    "details": {},
    "retryable": true
  }
}
```

## 何を載せるか

`orpheus`、`orpheus-mv`（`mv`）、`model3d` のコマンドを直接実行してファイルやパイプに出すとき、
出力の文字コードは UTF-8。たとえば Python からは `subprocess.run(..., capture_output=True, encoding="utf-8")`
で受け取る。端末の文字コードと入力ファイルの形式は変えない。シェルがリダイレクト時に文字列を変換する場合は、
シェル側の設定も確認する。結果の受け取り側が途中でパイプを閉じた場合、出力は未完了で終了コードは 1。

- `mv` は既存の `argparse` 定義からコマンド・必須引数・選択肢・既定値を実行時に収集する。
- `model3d` が導入されていれば、`model3d ops` と同じ登録済み操作を実行時に読み取る。
- よく使う目的は `workflow.*` として、道具の順番、人が決める箇所、必要入力をまとめる。
- workflow の `asset_expectations` は必要な資産の種類と出所、`starters` は既存の合成例のコマンド・期待出力・限界を示す。
- optional extra が無いときもworkflowが参照する重要操作は索引に残し、`availability.available: false` と理由を返す。
- `orpheus schema catalog|search|response` で、消費側がフィールド位置を推測せずに使える公開JSON Schemaを返す。

カタログのコードは `src/orpheus_catalog/` に置く。これは `mv_pipeline` と `model3d` のどちらにも属さない読み取り専用の統合層で、両方の登録情報を参照する。制作実行層どうしは互いにimportせず、動画・3Dの接続は従来どおりファイルとRunRecordで行う。

## `mv` の構造化応答

実作業の `mv` も、**コマンドの前**に `--response-json` を付けると、stdout に JSON を1件だけ返します。付けなければ従来の出力・終了コードのままです。カタログの `entrypoint.response_json` には、このモードの argv と schema の名前があります。

```sh
uv run mv --response-json workflow check P/workflow.json --fx-evidence P/fx-evidence.json
uv run mv --response-json inspect check P/inspect.json --brief
uv run mv --response-json fx timeline --help
uv run orpheus schema mv-response
uv run orpheus schema mv-recovery
```

```json
{"schema_version":"mv-cli-response/0.1","command":"mv workflow check","ok":true,"exit_code":1,"result":{"overall":"incomplete"}}
```

この例の `result` は説明用の抜粋です。`ok: true` はコマンドが例外なしで結果を返したことだけを示します。工程の未完了や検査の不合格は `result` に残り、従来どおり終了コード1を返します。`technical_pass`・`accepted`・`overall` を `ok` から推定しません。

失敗は `ok: false` と `error.code/message/details/retryable/recovery`。引数の誤りは終了2、実行中の例外は終了1、利用者の中断は終了130です。`--detailed-exit-codes` を付けたときだけ、実行中の例外の終了コードを原因ごとに分けます（[一覧](runbook.md#同時に動かすとき終了コード)）。`FILE_NOT_FOUND` なら例外が持つ `details.path`、`INVALID_JSON` なら行・列を返します。汎用の `PipelineError` は `PIPELINE_ERROR` のままにし、文言から不足入力や復旧コマンドを推測しません。`retryable: null` は再実行可否が未判断です。`true` も同じ呼出しの自動反復を指示しません。

`recovery` は共通の `mv-recovery/0.1`。工程検査・設定準備では `result.recovery` にあります。

| 項目 | 用途 |
| --- | --- |
| `required_inputs` | 不足・無効・古い・未確認・阻害・充足済みの入力を、ID・種類・理由・判明したパスと根拠で区別する |
| `next_actions` | 次の操作と、その前に必要な入力ID。実行内容が確定したときだけ `argv` と `cwd` を返す |
| `resume` | 再開対象、必要入力、再開用 `argv` / `cwd`、現時点の `ready` |
| `retryable` / `automatic_retry` | 前提を直した後の再実行可否。自動再試行は常にfalse |

引数名・型・選択肢はparserの情報、ファイルやJSONの失敗は実際のパス・検証結果から返します。JSON Pointerの空文字（文書全体）と `/`（空のキー）は区別します。入力値や出力先が未定なら、実行できるふりをした雛形コマンドは返しません。原因不明の外部プロセス失敗も、取得できた終了コード・argv・ログだけを根拠とし、再試行可否は未判断のままです。

返された `argv` はシェル文字列に連結せず、配列のまま `cwd` で実行します。Orpheusへの呼出しは現在のPythonを絶対パスで指すため、別cwdや通常のPATHでも同じ環境を使えます。`requires` の入力を直し、結果の `overall`・`status` を再確認してください。`ready` は完了・採用の判定ではありません。[既存runからの準備](workflow.md#既存runから設定を準備するexperimental)も参照。

このモードでは既存の `--brief` より構造化結果を優先し、コマンド個別の `--json` も有効にします。元から文字列だけを返す計画などは `result` が文字列、Path は文字列、None は null です。help は実行せず `result.help` と終了0を返します。進捗や子プロセスの継承stdoutはstderrへ回します（通常のCLIプロセス。Pythonへ組み込んで標準ストリームに実fdが無い場合はPython出力だけ）。JSONの非ASCII文字はエスケープするため、Windowsの出力文字コードにも依存しません。結果の直列化だけが失敗した場合は `RESULT_SERIALIZATION_ERROR` で、実処理の副作用が無かったとはみなしません。

## `maturity` と確認の根拠

検索の公開 schema は `0.5`、カタログは `0.7`、brief は `0.2`（カタログ `0.4` で `verified`、`0.5` で `evaluations`、`0.6` で `records_review`、`0.7` で実行前提と経路の状態を足した）。検証結果は `0.4`、CLI の応答 envelope は `0.1` のまま。
`stable`（本体・安定契約）、`experimental`（残る確認事項あり）、`external`（外部実装への接続）も引き続き使う。
意味・昇格条件・操作ごとの記録は [機能の成熟度](maturity.md) を参照。

```sh
uv run orpheus capabilities --maturity verified
uv run orpheus show mv.deliver.join
uv run orpheus workflows --maturity experimental
```

見直した操作には `maturity_assessment` を付ける。`reviewed_on`・`review_basis`・`reason`・`scope`・`evidence`・
`limitations`・`promotion_criteria`・`next_review` から、何を根拠にどこまで確認したか、残る確認は何かを読む。
これは既存の実制作照合記録を監査した結果で、今回非公開の素材を再実行したという記録ではない。
同じグループの兄弟操作や workflow 全体へは自動で昇格を広げない。

`maturity` は `availability`・`parameters.status`・`technical_pass`・人の作品採用とは独立している。
実制作検証済みの操作も、必要な環境や素材が無ければ今は実行できない。設定形式が `contracts/` の外であることだけを理由に、
実素材の確認実績を消さない。

## `availability` とコンポーネント状態

`availability.available` は従来どおり、現在の Python 環境でコマンドと optional extra を発見できるかを示します。`--available-only` もこの意味を保ちます。実行前提は別の `runnable` と `blocked_by` で読みます。

| `runnable` | 意味 |
|---|---|
| `true` | 今回調べた必要条件がそろっている。素材を渡した描画の成功は未確認 |
| `false` | 実行ファイルの欠落、loopback の拒否など、確認できた阻害条件がある |
| `null` | recipe の実行ファイル指定や要件情報などが不足し、判断できない |

`blocked_by` は不足・未確認の条件と理由、workflow では該当する必須工程も返します。任意工程の不備は workflow 全体を止めません。`runtime_check: discovery` は検索時の軽い検査で、FFmpeg・Node の版取得（各 3 秒以内）、依存の存在、必要な loopback 通信を確かめます。既存ブラウザーや Blender は起動せず、未検査は `null` とします。`probe` は `doctor` によるそれらの起動・依存の import の検査も含みます。どちらも実素材の成立、演出の出来、Blender add-on まで保証しません。

`requires.tools` は互換用の名前一覧です。実際の解決方法は `requires.tool_requirements` を読みます。MV 側の FFmpeg は `ORPHEUS_FFMPEG` の明示指定、なければ imageio-ffmpeg 同梱版、同梱版が使えなければ PATH の順です。`ORPHEUS_FFMPEG=system` は PATH の版を明示して選びます。明示指定の失敗を別の版で隠しません。ffprobe は不要で、`ORPHEUS_FFPROBE` を指定したときだけ使います。Node は `ORPHEUS_NODE` または PATH です。`model3d render.assemble` は、recipe の `ffmpeg` → `model3d run --tool ffmpeg=PATH` の後に、同じ順で選びます。`doctor` は 3D の recipe を推測せず、未指定を `null` とします。

`required_on_path` は PATH 上の実行ファイルが必須かを示します。`required: false` は明示オプションでだけ使う道具（検品の外部 VLM など）です。Remotion の `mv render`・`preview`・`resume`・`layer render` はローカルサーバーを使うため `loopback` を必要条件に含めます。インターネット接続の可否とは別です。

動けない workflow に明示された目的同等の `alternatives` があり、その候補自身の `runnable` が `true` なら、`availability.alternative` に 1 件だけ返します。別目的の一枚絵動画を歌詞付き本編 MV の代わりとは扱いません。条件を確認できる代替が無いときは提示しません。

### 実行環境を確かめる（`orpheus doctor`）

```sh
uv run orpheus doctor
uv run orpheus doctor workflow.lyric_mv
uv run orpheus doctor mv.fx.quick --timeout 5
uv run orpheus doctor model3d.render.eye_sheet --tool blender=/path/to/blender
uv run orpheus schema doctor
```

`doctor` は実験的です。ID を指定したときはその必須工程と明示された代替の必要条件だけ、指定しなければ FFmpeg・FFprobe・Node・Remotion・ブラウザー・loopback・Blender・extras を検査します。1 つの起動は既定 3 秒（`--timeout` で 0 より大きく 30 秒以下）、loopback は最大 1 秒です。プロセスや通信が拒否されたら理由を残し、権限やネットワーク制限を変更しません。

Chrome は `ORPHEUS_BROWSER` または既存の Remotion 管理 Chrome Headless Shell を調べます。管理版の VERSION が合わない場合は不足として返し、`ensureBrowser`、取得、インストール、描画は行いません。Blender は `--tool blender=PATH` の指定を `--version` で起動するだけで、制作環境の設定は書き換えません。3D の FFmpeg も `--tool ffmpeg=PATH` で検査対象を明示できます。

`mv render`・通常の `preview`・再描画する `resume` では、Remotion が動画の圧縮に使う `remotion-ffmpeg` も必要です。`ORPHEUS_FFMPEG` とは別に選ばれます。`uv run orpheus doctor mv.render` で実際の起動先と終了コードを調べられます。検索時にはこの起動を試さず、`mv layer render` の静止画の出力にも要求しません。`-version` の成功だけで実描画の成功は保証できません。

MV の選択 FFmpeg が同梱版以外なら、`doctor` は同梱版の版も確認して `bundled` に残し、違う版には `warnings` を付けます。同梱版を起動できない場合はその理由を残します。版差の注意だけで、明示して選んだ実行可能な FFmpeg を利用不能にはしません。検索時はこの比較を行いません。

終了コードは必要条件の確認済みが `0`、不足・未確認が `1`、引数の誤りが `2` です。報告が作れた場合の JSON envelope は `ok: true` なので、実行可否は `result.availability.runnable` を読みます。`unshare -n` などのネットワーク名前空間では loopback インターフェース自体の状態でも結果が変わります。テストによる拒否の模擬と、その環境で実際に観測した失敗は区別します。

### コンポーネント状態

コンポーネントには次の `state` があります。

| 値 | 意味 |
|---|---|
| `available` | 登録表を読めた |
| `missing` | optional component が導入されていない |
| `broken` | 導入済みの可能性があるが、import・登録表生成・parser生成に失敗した |

`missing` はカタログ全体の破損ではありません。`broken` は利用不能を隠さず、`orpheus validate`を不合格にします。登録表を読めたのにworkflowが参照する能力が存在しない場合も不合格です。

## `mv` と `model3d` の外の入口

次の入口も、同じ `search`・`show`・`docs` で引けます。成熟度の査定と副作用の宣言は、ほかの項目と同じく必須です。

| 識別子 | 入口 | 使える場所 |
|---|---|---|
| `orpheus.*` | `orpheus` 自身の命令 | 配布版・ソース一式 |
| `app.start` | `orpheus-start`（[起動画面](song.md#画面から始める)） | 配布版・ソース一式 |
| `script.*` | `python scripts/…`（[同期・分離](adapters.md)、[画像](handoff.md)、[動画](video-gemini-omni.md)、[検品](inspect.md)のアダプタと代役） | ソース一式だけ |
| `tool.gpu_job.*` | `python tools/gpu_job/run.py …`（[GPU に渡す前の予行](recipes/gpu-rehearsal.md)） | ソース一式だけ |
| `tool.gpu_launch.*` | `python tools/gpu_job/job.py …`（[実際のジョブ](recipes/gpu-rehearsal.md#実際のジョブを動かす)。`run` は送信と課金を伴う） | ソース一式だけ |
| `tool.preview`・`tool.check_golden`・`tool.compare_sequences` | 配布と開発の道具 | ソース一式だけ |
| `terpsichore.*` | 別の Python 環境で動く [Terpsichore](terpsichore.md) の命令 | ソース一式だけ |
| `aether.*` | [Aether](aether.md) で背景の深度や人物の粒子を作り、同じ空間で描画・再生成する命令 | ソース一式だけ |
| `athena.*` | [Athena](athena.md) で疾走・刀・槍・被弾の動きを譜面から計算し、できた動きを検査する命令 | ソース一式だけ |
| `daedalus.*` | 別の Python 環境で動く [Daedalus](daedalus.md) の命令 | ソース一式だけ |

- 体験版の ZIP は `uv run --no-sync python -m tools.preview --out trial.zip --font FONT.ttf` で作り、`python -m tools.preview --verify trial.zip` で中身を照合する。`--windows` は Git の履歴から配布物を組み立てるので、部品が手元に無いと uv が取得し得る。
- ソース一式だけの入口は、配布版では `components` に `missing` と出し、候補に出さない。
- 引数は手で書かず、実際の構文解析器から `src/orpheus_catalog/tool_parameters.json` へ写す。カタログを読むときに scripts や別環境の道具は import しない。
- 素材を送るアダプタの `network` は `opt-in`。どれも、`--allow-send` が無ければ送らずに止まる。`mv handoff run`・`mv inspect check` から呼ぶときは、そちらに付けた `--allow-send` が渡る。`always` は、投入済みの Batch の状態の確認と結果の取得だけ。
- `tool.gpu_launch.*` のうち提供元とやり取りする命令は、相手が設定で決まるので `recipe-defined`。`local` なら通信しない。`run` は `--allow-spend` と、`plan` が出した digest の両方が無ければ始めない（`local` 以外）。

## 通信と外部プロセス

`requires.network` と `requires.external_process` は、**カタログを読むときではなく、その能力を実行したとき**の副作用を表します。

| `mode` | 意味 |
|---|---|
| `never` | その能力の実装経路では行わない |
| `opt-in` | 明示したフラグや設定のときだけ行う。既定は無効 |
| `always` | 通常の実行で行う |
| `recipe-defined` | adapter・renderer・recipeなど、ユーザーが渡した設定と外部実装次第 |
| `environment-dependent` | キャッシュ・環境変数・初回取得の状態で変わる。`note`とtool解決情報を確認する |
| `unknown` | 操作は登録済みだが、宣言が無い。`never`とは扱わず実装・資料を確認する。同梱の項目に残っていると `orpheus validate` が `UNDECLARED_EFFECT` で止まる |

例:

- `mv render`・`mv preview`・`mv resume`・`mv layer render` のネットワークは `environment-dependent`。`ORPHEUS_BROWSER`を指定せず管理ブラウザーも未取得の初回は、RemotionがChrome Headless Shellを取得し得る。
- `mv inspect check` のネットワークは `opt-in`。`--vlm`と`--allow-send`を明示し、設定が送信型の場合だけ外部送信できる。
- `mv run-adapter`、`mv fx legacy`、`model3d external.run` のネットワークは `recipe-defined`。呼び出す外部プログラムを確認する。
- `mv analyze`・`mv audio grid`・`mv audio hits` の外部プロセスは `environment-dependent`。librosa が読み取り部品を調べるときに、PATH の `ffmpeg -version` を試す場合がある（復号には使わない）。
- `mv gate check` は設定に動画検査の材料がある場合だけFFmpegを起動するため、外部processは`opt-in`。
- `model3d check.eyes` はNumPyとPillowで動き、Blenderを起動しない。
- `model3d model.eye_rig`、`model.eye_keys`、`vrm.look_at`、`render.eye_sheet`、`blender.run_script`はBlenderを起動する。`render.assemble`はFFmpegを起動する。
- `model3d.check.colors` は静止画だけなら外部プログラムを起動しない。動画を含む場合は FFmpeg が必要。`model3d.check.video_frames` と `model3d.render.assemble` は常に FFmpeg を使う。
- `model3d.render.show` は入力 `hooks` に指定した Python を Blender で実行する。通信の有無は台本によるため `recipe-defined` とする。
- `model3d.motion.extract_s3d_colab` はノートブックを端末内に書く。後から Colab で実行するときの通信や必要な権限は別に確認する。
- 同梱の 3D 操作には実行時の通信と外部プロセスの有無を個別に登録している。Blender 本体の環境と追加のアドオンは利用者が確認する。古いツールや拡張で申告がない場合は `unknown` とし、操作名などから `never` と推定しない。

`orpheus capabilities`、`search`、`show`、`workflows`、`validate`、`docs`、`evaluations` は外部へのネットワーク送信、外部 AI、Blender、描画処理を起動しません。登録情報を読み、実行前提を付ける場合は FFmpeg・Node の版取得、ローカルファイル、必要な loopback の bind・connect・受信を調べます。ブラウザー・設定済み Blender の版取得や依存の import プロセスは `doctor` でだけ起動します。

## `parameters.status`

| 値 | 意味 |
|---|---|
| `schema` | 機械可読な設定スキーマがある |
| `cli` | 既存CLIのparserから引数仕様を取得した |
| `docs` | 資料に値と制約があり、機械可読スキーマは無い |
| `undocumented` | 操作は見つかったが、引数の機械可読な説明をカタログへまだ持ち帰っていない |

`undocumented` は「引数を推測してよい」という意味ではありません。`entrypoint.docs`、`model3d ops`、操作のテスト・実装を確認し、作品固有の値は非公開のrecipeやpresetに置きます。

## workflowの位置づけ

workflowは自動実行器ではなく、目的から既存の道具へ到達するための目録です。各workflowには次の補助情報があります。

- `asset_expectations`: 必須・任意の資産、MIME相当の種類、想定する出所、用途。
- `starters`: 既存の合成例を実行するargv、期待する出力、評価していない範囲。空なら汎用スターターはまだ無い。
- `parameter_readiness`: 必須工程と全工程について、`schema / cli / docs / undocumented`の件数と、機械可読な引数仕様が揃っているか。
- `route_status`: 指定された道筋の `active` / `frozen`。成熟度とは別で、既存の安定契約を保守凍結しても `stable` は維持する。
- `alternatives`: 同じ目的を別の道筋で進めるIDと適用範囲。機能がすべて同じ、または現在の環境で動くという保証ではない。

`--parameter-status undocumented`で未整備の道具・workflowを抽出でき、`--machine-readable-only`で必須工程の引数がすべて`schema`または`cli`のworkflowだけに絞れます。これは`undocumented`を推測で埋めず、実装・資料を確認すべき場所を明示するためのものです。

新規の歌詞付きMVは `workflow.lyric_mv_fx` の `starter.synthetic_fx_lyric_mv` と短い [レシピ](recipes/lyric-mv.md) へ進みます。

```sh
uv sync --locked --extra fx
uv run --no-sync python examples/fx_mv/run.py PROJECT_DIR
```

この例は合成音・架空歌詞・幾何学画像を生成し、fx timeline・外部透過PNG・overlay・音声付き動画・workflow checkまで通します。Remotion本体の `workflow.lyric_mv` と [従来例](../examples/workflow/README.md) も保持します。実曲の歌唱同期や作品採用を評価する例ではありません。

目的検索では、凍結経路に明示された同目的の現行経路だけを優先します。無関係の道具・workflowを成熟度や可用性だけで一律に並べ替えません。IDの完全一致やRemotionなど経路固有の指定は尊重し、動かないと判明した代替への順位入れ替えもしません。`--brief` でも凍結状態と代替の範囲を読めます。

`workflow.eye_rebuild` は、次を順に示します。

1. `model3d.check.eyes` でBlenderを起動せず現在の目を調べる。
2. `model3d.model.eye_rig` で目の骨と瞳ウェイトを整える。
3. `model3d.model.eye_keys` でまばたきと形状キーを整える。
4. `model3d.vrm.look_at` でVRMの視線を設定する。
5. `model3d.render.eye_sheet` で姿勢と視点を変えて確認する。

`workflow.delivery`は、工程範囲を次のように分けます。

1. `mv deliver join`: 区間の結合と任意の音声付与。
2. `mv deliver review-copy`: 必要な場合だけ容量を抑えた確認版を作る。
3. `mv deliver split`: 必要な場合だけ分割片、結合用bat、`SHA256SUMS`を作る。

各工程の値と見た目の採否は、人が対象作品に合わせて決めます。`technical_pass`や`status: succeeded`から、作品の`accepted`を自動で決めません。

`workflow.shorts_from_timeline`は、本編のfx timelineから縦のShortsを作る順を示します（手順と罠は[fx](fx.md)の「本編の timeline から縦の Shorts を作る」）。

1. `mv fx timeline plan`: 縦用のspecに差し替えたtimelineのショット・つなぎ・秒を確かめる（任意）。
2. `mv fx timeline render`: 区間だけを本編の秒で縦に描く（`--start`・`--duration`・`--hooks`）。
3. `mv overlay`: 歌詞と終わりのカードの透過連番を重ねる（任意。`first_frame`は区間の頭のコマ番号）。
4. `mv deliver join`: 同じ区間の音を付ける（`--audio-start`は区間の頭）。そのあとの確認版と分割は`workflow.delivery`と同じです。

`workflow.one_image`は、一枚の画像から短い動画を作る最短の順を示します（手順と罠は[一枚の画像から動画](recipes/one-image.md)。`mv.fx.quick`の資料もこのレシピ）。

1. `mv fx guides --brief`: 顔・線・山場の座標を読む（任意）。
2. `mv fx quick`: spec・timeline・hooks・plan.md を組み、`--preview`で下見の一覧、`--render`で本番と確認（`check.jpg`と要約: 寄りの最大・明滅・顔の切れ・元画像との差・止まったコマ）を出す。実行のたびに`log.md`へ記録を足す。
3. `mv inspect check --brief`: 検品（任意。`mv gate flashes`は quick の確認が同じ測り方で済ませる）。

手元の動画に演出を足す場合は `workflow.video_refinish` が[既存動画の再仕上げ](recipes/video-refinish.md)を案内します。
最初の 2 コマンドで色タグ・カット位置・座標を確認できます。元動画を直接使う場合、中間変換は不要です。

```sh
uv run orpheus search "既存の動画を背景にして仕上げ直す" --limit 3 --brief
uv run orpheus docs workflow.video_refinish --text
```

## 資料の節だけを読む（`orpheus docs`）

道具 1 つを調べるときは、必要な節から読む。`orpheus docs ID` は、その ID の資料（workflow は `docs`、ほかは `entrypoint.docs`）から、その道具に触れる節だけを出す。

```sh
uv run orpheus docs model3d.check.animation --text      # 道具の節だけ
uv run orpheus docs mv.deliver.join                     # JSON（節ごとの見出し・行番号・字数）
uv run orpheus docs model3d.check.animation --toc       # その資料の見出しの一覧
uv run orpheus docs docs/model3d.md --section "動きを検品する（check.animation）" --text
```

- [model3d の目次](model3d.md) から操作名で分冊を引く。ID と `--toc` を組み合わせるとその章だけ、`docs/model3d.md --toc` は全章の見出しを返す。分冊にある見出しは `file` と `line` で実際の位置が分かる。分冊前のパスから `--section` で見出しを指定できる。分冊内の表だけに当たるときは見出し行と該当行を抜粋する。
- 探す語: model3d の操作は操作名（例 `check.animation`）。コマンドは argv をつないだ句（例 `mv deliver join`。`RECIPE` のような大文字の置き場所は除く）で、見つからなければ末尾の語を 1 つずつ落とす。ただし 3 語より短くはしない（`mv fx` のような広すぎる句にしない）。workflow は、資料の全体が上限以下なら全体を出し（`matched_by: "whole_file"`）、超えるなら ID の末尾（例 `one_image`）と `aliases` で探す。
- 当て方の順: (1) 見出しに語を含む節（見出しから、同じか浅い level の次の見出しの前まで）が `heading`。(2) 本文の行に含むなら、その行を囲むいちばん深い節が `body`。節が上限を超えるときは、その節の中で語を含む塊（空行で区切った連続行。表の行なら、表の見出し行と区切り行を付ける）だけを出す。当たった表の行の最初の欄に語があり、その行が同じ資料の節へリンクしていれば（`docs/model3d.md` の操作の表など）、リンク先の節を先に出す（`link`）。(3) どこにも無ければ `none` と、見出しの一覧（`toc`）。
- workflow は、名前で当たらないか、抜粋が 1000 字に届かなければ、工程（`steps`）の道具の句（`mv.deliver.join` → `mv deliver join`、`model3d.check.eyes` → `check.eyes`）でも探して足す。名前で当たらなかったときの `matched_by` は `steps`。
- カタログの全項目が、どれかの当て方で当たる（`none` が無い）ことをテストで確かめる。道具を足すときは、指す資料にその道具の名前を書く。
- 照合では、バッククォートを除き、大文字と小文字・全角と半角を同じに見て、全角の字に接する空白を無視する。英数字の語は、語の途中では当てない（`check.vrm` は `check.vrm_roll` に当たらない）。見出しに数えるのは、``` か ~~~ の囲みの外の `#`〜`######` だけ。
- 字数は Python の `len`（改行も 1 字）。上限は `--max-chars`（既定 8000）。文書の順に、収まる節を出し、収まらない節は `truncated: true` と `more`（`heading`・`line`・`chars`）に回す。最初の節だけで上限を超えるときは、その頭を行の切れ目で出す（囲みの途中では切らない）。
- `--toc` は見出しの一覧（`level`・行番号・節の字数。字数は下位の節を含む）。`--section` は見出しを名指す（バッククォートと前後の空白を除いて完全一致。無ければ部分一致が 1 つだけのとき。複数なら候補つきの `AMBIGUOUS_SECTION`）。パスはリポジトリの根からの相対で `docs/` の下の `.md` だけ（ほかは `BAD_DOCS_PATH`）。返す見出しはバッククォートを除いた形なので、そのまま `--section` に渡せる。
- `--text` は JSON の封筒の代わりに、節ごとに `<!-- FILE:LINE 見出しの道筋 -->` の 1 行と本文を出す（`more` も注釈の行で出す）。
- ID はいくつでも並べられる（`uv run orpheus docs ID1 ID2 … --text`。JSON は `orpheus-docs-excerpts/0.1` の `results`）。上限は ID ごと。前の ID で出した節は、2 回目から本文を出さず `repeated`（`shown_with` に最初の ID）に回す。呼び出しの回数を減らすため、要る道具はまとめて 1 回で読む。
- JSON の結果は `{"schema_version": "orpheus-docs-excerpt/0.1", "id", "file", "file_chars", "terms", "matched_by", "sections": [{"heading", "heading_path", "level", "line", "chars", "text"}], "chars_total", "truncated", "more"}`。`--section` のときは `id` の代わりに `section` で、`matched_by` は `exact` か `partial`。`terms` は試した語の順で、当たったときは最後の語で当たった。`line` は節の見出しの行（塊なら塊の頭、表なら当たった行）。
- ソースから使うときはリポジトリの `docs/`、wheel から導入したときは同梱の `docs/` を読む。
  環境変数 `ORPHEUS_DOCS_ROOT` に `docs/` を持つディレクトリを指定して上書きできる。指定先に `docs/` が無ければ `DOCS_NOT_FOUND`。

## 効果の記録（`orpheus evaluations`）

道具を使うと、作業の重さや出来がどう変わったかを測った記録。正典は `src/orpheus_catalog/evaluations_d/`（形は `orpheus schema evaluations`）、一覧と測り方は [効果の記録](evaluations.md)。

```sh
uv run orpheus evaluations --brief
uv run orpheus evaluations --kind paired_agent_run --brief --per-kind 5
uv run orpheus evaluations --id eval.one_image.with_without.2026-11-28
uv run orpheus evaluations --target workflow.one_image
uv run orpheus evaluations --coverage          # 記録の無い所を数える
```

- `--brief` は種類ごとの総数と最新の要点（`id`・`date`・`kind`・`headline`）を返す。各種類 3 件まで。`--per-kind N` で 1 以上を指定できる。測定日→記録日→登録順の降順。`total` は絞り込み後の総数、`by_kind` はその内訳、`count` は表示件数。形は `orpheus schema evaluations-brief`。
- `--coverage` は記録の件数を数える。記録の無い workflow、測り方の偏り、成熟度ごとの記録の有無が出る。記録が無いことは、道具が悪いという意味ではない。
- `--kind` で測り方を絞る。`--id` には要約の記録 ID を渡す。条件はすべて同時に適用され、指定の記録 ID が該当しないときは `NOT_FOUND`。
- `--brief` を付けないときの出力は `{"schema_version": "orpheus-evaluations/0.2", "count": n, "evaluations": [記録の全項目]}`。`--target ID` は、その ID を `targets` に含む記録だけ（記録が無ければ 0 件。カタログに無い ID は `NOT_FOUND`）。
- 記録の `targets` に当たる道具と workflow には、`orpheus show ID` で `evaluations`（`id`・`date`・`kind`・`headline`・`source`）が付く。親や兄弟の道具、`search --brief` には広げない。
- `kind` は `paired_agent_run`（Orpheus を使う側と使わない側のエージェントを走らせて比べた実測）か `static_proxy`（エージェントを走らせずに数えた代理の指標）、または `records_review`（過去の制作記録から数えた実測）。結果の行は、比べた値（`with`・`without`）か、数えた値（`value`・`n`・`ci95`・`chance`）。
- `orpheus validate` は、記録の schema 違反・id の重複・日付の形（YYYY-MM-DD）・`ratio` と「`with / without` を小数 2 桁に丸めた値」の 0.01 を超える差・カタログに無い `targets` を拾う（optional component が未導入なら、その ID は不存在と断定しない）。記録が壊れているときは、カタログを読む命令がどれも `INVALID_EVALUATIONS` で止まる（一部だけ通したり、推測で直したりしない）。

## 形式と昇格の準備（`orpheus formats`・`orpheus readiness`）

- `uv run orpheus formats [NAME]`: JSON の形式の版・名乗る欄・書く所・読む所・JSON Schema。古い設定の写しを作るのは `mv formats migrate`（[形式の一覧と移し方](formats.md)）。
- `uv run orpheus readiness [ID]`: 実制作検証済みの操作を安定契約へ上げる条件のうち、何が残っているか。成熟度は書き換えない（[昇格の準備状況](maturity.md#昇格の準備状況を確かめる)）。

## レシピ雛形・統一実行・ローカル MCP（`orpheus template`・`orpheus exec`・`orpheus mcp`）

能力や workflow の入口を探すには `uv run orpheus template ID` を使う。コマンドの引数は `argv_template`、workflow の各工程は `steps` に入る。登録済みの JSON Schema がある形式や model3d 操作では、設定またはレシピの雛形（`json_template`）と制約（`parameter_guide`）も確認できる。`--out FILE` は雛形があればその JSON を、なければコマンドの案内を保存する。山括弧の項目やゼロ埋めのダイジェストは仮の値なので、実行前に確認する。

`--for PATH` は複数指定できる。GLB・glTF・OBJ・NPZ・JSON・WAV・画像・フォルダーを読み、骨名・材質名・部位名・モーフ名・寸法などを `vocabulary` にまとめる。入力の種類と制約が合う項目だけを雛形に使う。たとえば FX の素材は設定 JSON と同じフォルダーか、その下に置く。フォルダーの外の素材はコピーしない。

```sh
uv run --no-sync orpheus template fx-shot --for work/base.png --for work/audio.wav --out work/shot.json
uv run --no-sync orpheus template check.sheet_match --for front.png --for render.png --out compare.json
uv run --no-sync model3d plan compare.json
uv run --no-sync orpheus exec model3d.check.sheet_match -- compare.json
```

`uv run orpheus exec ID [--timeout SECONDS] [-- ARGS …]` は相対パスを呼び出し元で解釈し、対象の仮想環境からコマンドを起動する。操作 ID ではその操作だけのレシピを指定し、複数工程には `model3d.run` を使う。`tools/*` の環境がない場合は `orpheus doctor ID` が示す `uv sync --locked --project …` で用意する。各 CLI 単体でも `ORPHEUS_AGENT=1` で構造化 JSON 応答と未知フラグの候補（`error.details.candidates`）を有効にできる。

`uv run orpheus mcp --print-config` でクライアントに貼り付ける `mcpServers` 設定を出力する。`uv run orpheus mcp` は標準入出力で JSON-RPC 2.0（JSONL または `Content-Length`）を受け、検索・詳細表示・資料抜粋・雛形・形式・効果記録・環境検査・工程計画を提供する。`orpheus_template` に `out_path` を渡すとファイルを書き込む。`orpheus_workflow` の計画作成や検査結果の保存も出力先を確認して使う。

## 追加・更新

- 目的別workflowは `src/orpheus_catalog/capability_workflows.py` に追加する。
- `mv`の用途語・資料・成熟度・実行効果は `src/orpheus_catalog/capability_catalog.py` の `MV_OVERRIDES`と`MV_RUNTIME`で補う。まとまりの中の1つの命令だけに足す用途語と資料（レシピなど）は`MV_COMMAND_OVERRIDES`に置く。引数仕様は既存parserを正典とする。
- よく頼まれる目的の最短の手順は `docs/recipes/` に置き（4,000字程度まで）、対応するworkflowと命令の`docs`から指す。`AGENTS.md`の最初の項目が、docsの全体より先にレシピを読むよう案内する。
- 実制作に基づく成熟度の見直しは `src/orpheus_catalog/maturity_d/` に完全な能力IDで記録し、`docs/maturity.md` の一覧も更新する。グループの既定値より個別の見直しを優先する。実装の挙動が変わったときは根拠の適用範囲も見直す。
- `scripts/`・`tools/`（Terpsichore・Aether・Athena・Daedalus を含む）・起動画面は `src/orpheus_catalog/catalog_tools.py` の `ITEMS` に 1 項目ずつ足す。単独で使わない部品は `NOT_ENTRYPOINTS` に理由を書く。引数は `ORPHEUS_UPDATE_GOLDEN=1` を付けて `tests/test_catalog_tools.py` を流すと写し直せる。登録漏れ・引数の違い・送信の宣言漏れは、同じテストで落ちる。
- `model3d`の操作は登録表から自動収集される。検索語を補う必要がある重要操作だけ `MODEL3D_OVERRIDES` に別名と説明を置く。
- 操作は `model3d.ops.register(..., capability={...})` で任意の検索語、資料、必要ツール、parameter schema、通信・外部プロセスのmodeを公開できる。仕様が無い間は `undocumented` のままにする。
- 版の付いた JSON の形式を足したら `src/orpheus_catalog/formats.json` に 1 行足す（[新しい形式を足す](formats.md#新しい形式を足す)）。登録が無いとテストが落ちる。
- 道具の効果を測ったら `src/orpheus_catalog/evaluations_d/` に記録し、[効果の記録](evaluations.md) の表にも 1 行足す。
- 公開schemaは `src/orpheus_catalog/schemas/` に置き、`uv run orpheus schema NAME`で返す（`catalog`・`search`・`response`・`brief`・`evaluations`・`evaluations-brief`・`doctor`・`mv-response`・`mv-recovery`）。
- `uv run orpheus validate` と能力カタログのテストで、JSON Schema、IDの重複、workflowの参照切れ、スターターのargv、tool解決情報、コンポーネント破損、実行効果のmode、効果の記録を確認する。
