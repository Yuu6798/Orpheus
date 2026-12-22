# GPU に渡す前に、手元で荷造りと回収を試す

ソース版の実験用ツールです。指定したファイルを別のフォルダーに複製し、行きと帰りで容量と SHA-256 を照合します。
素材を送信する機能も、外部コマンドや GPU を起動する機能もありません。実際の起動にはその都度、別の承認が必要です。

## 1 分で試す

リポジトリのルートで実行します。初回は同梱の例を予算設定と小さな入力の両方に使います。
作業先は同期や共有の対象外にあるローカルの新しいフォルダーを選んでください。

```sh
uv run --no-sync python tools/gpu_job/run.py pack --settings tools/gpu_job/example.json --input tools/gpu_job/example.json --out projects/trial/job
uv run --no-sync python tools/gpu_job/run.py status projects/trial/job
```

`state` が `ready` なら、`files` の順・容量・ハッシュ、`units`、`settings`、`expires_ms`（有効期限、Unix エポックからのミリ秒）を確認します。
続ける場合は、このジョブの `digest` の 64 文字を `DIGEST` に入れます。

```sh
uv run --no-sync python tools/gpu_job/run.py simulate projects/trial/job --confirm DIGEST
uv run --no-sync python tools/gpu_job/run.py collect projects/trial/job --out projects/trial/returned
```

成功すると `returned/000.bin` が入力と同じ内容になり、照合記録が `returned/receipt.json` に残ります。
入力の順番に `000.bin`、`001.bin` と並びます。実際の処理によって変わる映像やモデルの品質は判定しません。

[確認した範囲と測定結果](../evaluations.md#gpu-作業のローカル予行)で、返却物の照合と停止を試した条件を確認できます。

## 予算と停止

- [設定の例](../../tools/gpu_job/example.json) はすべて正の整数です。単位は模擬用です。
  `max_bytes` が合計容量、`max_seconds` が模擬実行の制限時間、`valid_seconds` が荷造り完了からの有効期間です。
- `max_seconds` を分に切り上げ、`units_per_minute` を掛けます。入力の合計バイト数を MiB に切り上げ、
  `units_per_mib` を掛けて往復 2 回分を加えます。例では 90 秒、1 MiB 以下なら 2 × 3 + 2 × 1 = 8。
  容量か `max_units` を超える場合は作成しません。料金、待ち時間、実際の出力容量の見積もりは含みません。
- 停止するには、同じ端末で開始前に、または別の端末で実行中に
  `uv run --no-sync python tools/gpu_job/run.py stop projects/trial/job` を実行します。
  各ファイルを開く前、最大 1 MiB の読み取りごと、完了の直前に確認します。進行中のディスク読み書きは終わるまで待ちます。
- `status` で `running` は実行中、`stopped` は停止済み、`expired` は期限切れ、`timed_out` は時間上限、
  `failed` は失敗です。停止と完了が重なったら先に確定した結果が残ります。
  `completed` のときだけ、回収の際に再び全ファイルを照合して新しい出力先を作ります。
- 模擬実行はジョブごとに 1 回です。やり直す場合は `pack` の出力先を変え、もう一度内容を確認します。
  `digest` はジョブの取り違えを防ぐ照合値です。本人確認や署名の機能はありません。作業領域は利用者自身が管理してください。

## 3D 工程から渡す

既存の [model3d](../model3d.md) を使う場合は `model3d` の追加依存が必要です。
成功した run の出力を選び、次の例の `RUN` と `CAMERAS_FILE` を実際の場所に置き換えてください。
`camera/cameras` は工程 ID と出力名の組です。

```sh
uv run --no-sync model3d handoff RUN camera/cameras projects/trial/handoff.json
uv run --no-sync python tools/gpu_job/run.py pack --settings tools/gpu_job/example.json --input CAMERAS_FILE --handoff projects/trial/handoff.json --out projects/trial/camera-job
```

- `--input` に 1〜64 個の空でない通常ファイルを個別に指定します。フォルダー、重複、リンク、ネットワーク共有形式のパスは避けてください。
- `--handoff` は任意で複数指定できます。既存の `model3d-handoff/0.1` の形式と成功状態を確かめ、明示した入力のパス、容量、SHA-256 と突き合わせます。
  控えから別のファイルを自動で追加しません。対応した入力には `handoff: true` が付きます。
- `job.json` と回収記録は、元のパスや環境の情報を転記しません。入力の中身はそのまま複製します。
  個人情報や鍵を含めず、元データと複製の扱いを事前に確認してください。
- 元の 3D 工程の仕様は変わりません。ログ、回収先、ジョブのファイル形式はこの試験専用です。
