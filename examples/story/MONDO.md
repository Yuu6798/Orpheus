# Mondo の限定プレビューを使う

通常の `mv story` はオフラインで動きます。Mondo の対案が必要なときにだけこの例を使います。
[保存した応答を読む手順](../../docs/story.md)が最も簡単です。以下は Mondo v1.12.6 の
`936e5a0da04205f8736eb259719f8a056da212d5` で確認した開発用の接続です。実験的機能です。

## 接続前の確認

実際に Mondo を起動する場合は、同じ端末で以下の両方が動くことを確認してください。Orpheus の通常の作例が動いていても、別プロセスから実行ファイルを見つけられない場合があります。

```sh
ffmpeg -version
ffprobe -version
```

どちらかが見つからない場合は、両方の実行ファイルがあるフォルダーをその端末の `PATH` に加えて再確認します。保存済みの応答だけを照合する場合は Mondo の起動は不要です。

- Orpheus ソースのルートで、解析依存を含む開発環境を使います。Mondo のソース・依存は別に用意し、
  `--python` には Mondo 用の Python 実行ファイルを指定します。Mondo の認証情報は使いません。
- `--mondo` は対象コミットの追跡ファイルを変更していない作業ツリーを指定します。
  `--laya` はローカルに用意済みのモデルディレクトリーです。各ファイルを配布元のマニフェストで照合します。
  `--writer` はローカル設定に使う既存モデルの識別ファイルです。文章や映像の生成は行いません。
- この例は別プロセスの一時ディレクトリーで Mondo を起動します。通信先は `127.0.0.1` です。
  実行する操作はバージョン確認、原音のローカル登録、制作プレビューの3種類です。実行IDは捨てます。
  入力は信頼できる手元のファイルを使ってください。自動ダウンロードや本制作の開始はありません。
- `--cache` は個人作業用の場所を指定します。ファイルの照合は誤用や破損を検出するためのものです。
  第三者がデータとハッシュを同時に書き換えられる保存先は避けてください。

## 1曲の入力例

`request.json` の `song` は固定の仮名です。音源は別の引数で指定し、Mondo に登録したローカルの識別子に
置き換えます。`storyboard.panels` の各 `direction` は Orpheus の各場面の `intent` と完全に合わせます。
空白と改行も照合します。1〜24枚までです。

```json
{
  "kind": "video", "title": "夜道", "song": "song.wav", "direction": "",
  "seed": 0, "render_seed": 0, "backend": "local_h3", "aspect": "16:9",
  "beats_per_bar": 4, "bars_per_phrase": 8, "analysis_driver": "mix",
  "vocab_selection": "legacy", "style_id": "daylight",
  "storyboard": {
    "enabled": true, "mode": "narrative",
    "panels": [{"direction": "雲を見る"}, {"direction": "灯りを見る"}]
  }
}
```

```sh
uv run --no-sync python examples/story/mondo_live.py ledger brief.json song.wav request.json assisted --mondo MONDO --python MONDO_PYTHON --laya LAYA --writer WRITER --cache cache
```

通常は2つの解析を並行して行います。`--analysis rich.json` は構造解析済みの記録を再利用します。
`--probe` を付けると先に単体案を作り、どの候補に最大の加点を与えても動かない場合はプレビューを
省きます。省略の証明が成立しない場合は通常の照会を行うので、この設定で遅くなることもあります。
`--fallback` を指定すると、プレビュー取得に失敗したときに `status=fallback` を明記して単体で続行します。
原音・作業指示や台帳が不正なときは停止します。

## 同曲の複数案と部分修正

`jobs.json` 内のパスはそのファイルの場所が基準です。実験用の再割り当てを使わなければ、演出文を変更した
新しい要求は標準プレビューに戻ります。`id` は結果フォルダー名です。既存の出力先は使いません。

```json
{
  "jobs": [
    {"id":"first","brief":"brief.json","request":"request.json"},
    {"id":"slower","brief":"brief.json","request":"request.json","profile":"linger"},
    {"id":"edited","brief":"revised.json","request":"revised-request.json"}
  ]
}
```

```sh
uv run --no-sync python examples/story/mondo_batch.py ledger song.wav jobs.json plans --mondo MONDO --python MONDO_PYTHON --laya LAYA --writer WRITER --cache cache --analysis rich.json --experimental-reassign
```

1回の処理で同じ原音・台帳を使う案に限ります。`batch.json` に各案の処理方法、照会回数、使用した版、
未確認件数を記録します。`probe`、`gain` も各ジョブに指定できます。パネルを指定範囲だけ作り直すときは、
作った絵コンテを `mv story replan` に渡せます。

## 何を再利用するか

| 処理 | 適用範囲 |
|---|---|
| `mcp` | 同じ録音・要求全体・モデル群・接続環境・フレームレートに対する記録がないときに標準プレビューを取得します。 |
| `verified_ticks` | 照合済みの時刻記録を読みます。外部の生成用ID・価格・権限は再利用しません。 |
| `experimental_reassign` | 同じプロセスで取得した親があり、本文の配列だけを変えた場合に Mondo 自身の `storyboard.align` を呼びます。 |
| `proven_no_change` | `probe` が全ての自動切替で加点が効かないと証明した場合です。 |
| `disabled` | `gain` が0のときに外部の照会を省きます。 |

再割り当ては通常の動画、ローカルの `local_h3`、`mix`、固定シード0、`legacy`、全体の演出文が空、
画像なしの `narrative` だけが対象です。親と正規化後の依存項目を照合します。対象外の有効な要求は標準の
プレビューを使います。対応外の入力や上限超過は明示的に拒否します。実験用と通常のキャッシュは分離しています。
起動時の照合はモデルと音源の実データを読みます。モデルが利用できない端末では、既に保存した
`ticks.json` を `mv story plan ... --timing ticks.json` で指定できます。

キャッシュにある `timing.json` は照合情報を含む外枠付きです。`--timing` で指定した場合は保存済みの
観測として外枠と時刻の指紋、原音、尺、演出原文を検査し、現在のMondo実行環境は調べません。
破損時はライブ接続で `--refresh` を明示します。保存したカット表は再照会の有無に
かかわらず、元の指示・時代・素材・尺を検査します。`mv_pipeline.story.session.Session` は同一プロセスで
`plan` した版の `lookup` に対応します。同一条件と絵コンテ、検査、表示ファイル、候補の実体を照合して
既存の場所を返します。新しい絵コンテを作らないため、計画し直す処理と区別してください。

## 別のプロセスで本文を直したときの再割り当て（実験用）

`examples/story/resume/bridge.py` は、既に Orpheus の解析を持っている場合に使えます。
新しい出力フォルダーを毎回指定します。初回は `--save-parent` で標準 MCP を呼び、親を明示的に残します。
次回は `--parent` にそのファイルを渡し、必要なら割り当てだけ計算し直します。対照の `--standard` は
保存済みの親を使わず、毎回新しい Mondo で標準プレビューを取得します。

```sh
uv run --no-sync python examples/story/resume/bridge.py ledger brief.json song.wav rich.json request.json first --python MONDO_PYTHON --mondo MONDO --laya LAYA --writer WRITER --save-parent
uv run --no-sync python examples/story/resume/bridge.py ledger revised.json song.wav rich.json revised-request.json edited --python MONDO_PYTHON --mondo MONDO --laya LAYA --writer WRITER --parent first/parent.json
```

- `first/parent.json` は演出の原文、区間、ショットの時計・カメラ語彙、設定などの指紋を含む個人用の記録です。
  音源・画像・生成 ID・料金情報は含みません。時刻だけの `ticks.json` より大きくなります。
  自分で保存した信頼できるローカルファイルに限ります。完全性の検査は署名の代わりにはなりません。
- 起動ごとに音源、モデル実体、版、環境を確認します。親が完全一致なら `verified_parent`、
  本文だけを変更した対応条件なら Mondo の割り当て関数で元の親を再現してから `experimental_resume` を試みます。
  どちらもスタジオの起動と新たな MCP プレビューを省けます。新たな音源の解析を省く機能ではありません。
- 依存条件の変化や対象外の有効な依頼は標準 MCP に戻り、`receipt.json` の `fallback_reason` で理由を確認できます。
  親の破損・再現不能・実行環境の検証失敗・原文の不一致は停止します。元のファイルは書き換えません。
  `plan/index.html` で実際の案と保留項目を確認します。出力の `ticks.json` は同じ原音と本文の
  `mv story compare`、`mv story replan` でも使えます。最終的な採用は別に判断します。
