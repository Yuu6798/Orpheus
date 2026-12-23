# GPU に渡す前に、手元で荷造りと回収を試す

ソース版の実験用ツールです。道具は 2 つあります。

- `run.py`（予行）: 指定したファイルを別のフォルダーに複製し、行きと帰りで容量と SHA-256 を照合します。
  素材を送信する機能も、外部コマンドや GPU を起動する機能もありません。返るものは入力と同じ内容です。
- `job.py`（実ジョブ）: 契約に書いた命令を手元・SSH 先・RunPod で動かし、新しくできた出力を受け取ります。Colab には
  ノートブックを書き出します。[下の節](#実際のジョブを動かす)を参照してください。起動と送信には、その都度の確認が要ります。

まず予行の使い方です。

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

## 実際のジョブを動かす

実験的です。手元の合成素材と、偽の RunPod サーバー・偽の ssh / scp でだけ確かめました。**本物の RunPod・SSH 先・Colab・
GPU・コンテナではまだ一度も動かしていません。** 最初の 1 回は、小さな入力と低い `max_cost` で試してください。

### 手元で通す

課金も送信もありません。同梱の例は、設定から連番の PNG を新しく作ります。

```sh
uv run --no-sync python tools/gpu_job/job.py pack tools/gpu_job/example_job/job.json projects/gpu/example
uv run --no-sync python tools/gpu_job/job.py plan projects/gpu/example --provider local
uv run --no-sync python tools/gpu_job/job.py run projects/gpu/example --provider local --out projects/gpu/example-out
```

`example-out/outputs/` に出力、`receipt.json` に照合の記録、`log.txt` に命令のログが入ります。
途中のログと進み具合は標準エラーへ順に出て、最後の要約だけが標準出力の JSON です。
終了コードは 0 が成功、1 がジョブの失敗、2 が始める前に断った、**3 が「止まったことを確かめられないか、台帳に残せなかった」**です。

### 契約（`gpu-job/0.1`）

[例の契約](../../tools/gpu_job/example_job/job.json)を写して直します。知らない項目は断ります。`job.py check 契約.json` で、省略を埋めた形を見られます。

| 項目 | 内容 |
|---|---|
| `command` | 引数の配列。`{inputs}` と `{outputs}` は実行先の場所に、単独の `{python}` は実行先の Python に置き換わる |
| `image` | `名前@sha256:…` だけ（タグだけは断る）。RunPod とコンテナでは必須 |
| `gpu` | `types`（試す順）、`count`、`min_vram_gb`、`min_ram_gb`、`min_vcpu`、`min_cuda`。命令の前に `nvidia-smi` で枚数とメモリを確かめる |
| `inputs` | `source`（契約の場所からの相対パス）と `path`（渡す名前）。ファイルでもフォルダーでもよい。リンクは断る |
| `outputs` | `path`・`type`（`file` / `dir`）・`max_bytes` が必須。`required`・`min_bytes`・`min_files`・`max_files`・`suffixes`・`format` で検査を足す |
| `limits` | `max_input_bytes`・`max_output_bytes`・`run_seconds` が必須。`queue_seconds`（空き待ち）・`setup_seconds`（準備と送信）・`collect_seconds`（回収）・`max_cost` |
| `env` / `secret_env` | 値を書く変数 / 名前だけを書き、手元の環境変数から渡す変数。値は標準入力で渡し、ログでは `***` にする |
| `retry` | `max_attempts` と、繰り返してよい失敗の種類 `on`。前の起動が止まったと確かめてから、残りの上限の中でだけ繰り返す |
| `stop` | `lease_seconds`（手元が見なくなってから止まるまで）・`verify_seconds`（停止の確認を続ける時間）・`stall_seconds`（出力が無いまま待つ上限。0 で無効） |

- 命令は `JOB_INPUTS`・`JOB_OUTPUTS` でも場所を読めます。`JOB_PROGRESS` のファイルへ `{"done": 3, "total": 10}` を書くと、手元に進み具合が出ます。
- どの終わり方（完了・失敗・時間切れ・中断・通信断・費用の上限など）でも最後に必ず止めます。契約で外すことはできません。
- `format` は、途中で切れたファイルや別の形式を見つける検査です。`npy` と `npz` は、見出しの形と型から決まる長さの中身があることまで見ます。絵や動画の出来は判定しません。
- 契約に書いていない出力は送らず、名前だけを `receipt.json` に残します。

### 秘密の値と署名

- 「止まった」と言うのは、命令だけでなく、子孫のプロセスとコンテナまで残っていないと確かめたときだけです。見張り役が落ちたあとに確かめられるのは
  Linux だけで、ほかの OS や、自分のものか分からないプロセスが同じグループに残っているときは、触らずに未確認（終了コード 3）にします。
  環境変数を消したうえで別のセッションへ移ったプロセスは見つけられません。macOS では、別のセッションへ移った OS 付属のプログラムも
  見つけられません（OS が環境変数を見せないため）。命令の中でそういう常駐の仕方をしないでください。
- 物置き経由の転送も `setup_seconds`・`collect_seconds` と停止の指示に従います（断片の途中でも切ります）。
- SSH の接続・道具の設置・照合も `setup_seconds` と停止の指示に従います（1 秒ごとに見て、待っている ssh / scp を止めます）。
- 見張り役は、結果をまとめている間も 1 秒ごとに印を付けます。30 秒途絶えたら落ちたとみなし、停止の確認へ進みます。
- `pack` は、鍵に似た形・鍵に使う名前のファイル・今の環境変数（名前に KEY / TOKEN / SECRET などを含むもの）の値が入力にあれば止まります。
  形が似ているだけと確かめたものは `--allow-suspect 束の中の名前` で通せます。環境変数の値そのものは通せません。
  知られた形しか見つけられないので、渡すものは自分でも確かめてください。
- 環境変数 `GPU_JOB_HMAC_KEY`（32 文字以上）があると、束と結果に HMAC-SHA256 の署名を付け、書き換えを断ります。
  署名した束の結果に署名が無ければ受け取りません。承知で受け取るなら `run`・`recover` に `--accept-unsigned` を付けます（署名があるのに
  合わないものは、付けても断ります）。
  実行先へは、その起動だけに使う鍵を渡します。命令自身が実行先で悪さをする場合は防げません。
- 契約・提供元の設定・物置きの設定・台帳に鍵は書きません（書いてあれば断ります）。

### 計画と費用

`plan` は何も作らず、単価・最悪の費用・上限と `digest` を出します。課金のある起動は、次の 3 つがそろったときだけです。

```sh
uv run --no-sync python tools/gpu_job/job.py plan JOB --provider provider.json
uv run --no-sync python tools/gpu_job/job.py run JOB --provider provider.json --out OUT --allow-spend --confirm DIGEST
```

1. 契約に `limits.max_cost` があり、最悪の費用（単価 ×（準備 + 実行 + 回収 + 停止の余裕 120 秒））が残りの上限に収まる。
2. `--allow-spend` を付けた。
3. `--confirm` が今の計画の `digest` と同じ（単価・内容・提供元が変われば変わる）。

単価は提供元の応答か `--per-hour` だけを使い、この道具は料金表を持ちません。費用は単価 × 時間の**推定**で、請求額ではありません。
起動待ちの時間は、台帳に実績があるときだけ中央値を出します。`--mbps` を付けると転送の時間も計算します。

### RunPod

```json
{"provider": "runpod", "cloud": "SECURE", "root": "/workspace/gpu_jobs", "identity_file": "C:/Users/me/.ssh/id_ed25519"}
```

- 公式の [REST API v2](https://docs.runpod.io/api-reference-v2/pods/create-a-pod)（2026-12-23 に文書を確認）を使います。鍵は環境変数 `RUNPOD_API_KEY` で、
  Pod の読み書きと catalog の読み取りの権限が要ります。
- SSH の公開鍵を RunPod のアカウントに登録しておきます。`image` は sshd が動き、22/tcp で受け、`python3` があるものを使います。
  公式のテンプレート以外は[公式の手順](https://docs.runpod.io/pods/configuration/use-ssh)で sshd を用意し、起動の命令は `cmd` に書けます。
- 公開 IP の無い Pod にはつながらず、`setup_seconds` で止めます。ホスト鍵は API 越しに読んで照合します。
  API の実行機能が使えないアカウントでは `"host_key": "accept-new"` にできますが、最初の接続先は確かめられません。
- Pod には自動停止の期限（`stopAt`）を付け、手元が見ている間だけ `lease_seconds` ずつ延ばします。PC が落ちても、その時間で止まります。
  期限が来た Pod は停止した状態で残るので、`reconcile` で消します。
- 終わりには Pod を削除し、消えたことを読み直します。ネットワークボリュームは作りません。
- 見積もりは計算の単価だけです。ディスクの分は `extra_per_hour` で足せます。

### SSH

```json
{"provider": "ssh", "host": "gpu-box", "user": "worker", "root": "/home/worker/gpu_jobs"}
```

- PC に入っている `ssh` と `scp` を呼びます。`"copy": "rsync"` で `rsync` も選べます。パスワードは聞かないので、鍵でつながるようにしておきます。
- `image` を使うなら `"container": ["docker"]` を足します。無ければ接続先の環境でそのまま動かし、`receipt.json` に `image_used: false` と残します。
- 借りた機械は、`per_hour`・`stop_command`・`state_command` を一緒に書きます。`state_command` は `running` か `stopped` を出す命令です。
  書かないと、この道具は命令だけを止め、機械の課金は止めません。

### S3 互換 / R2 などの物置きを経由する

`--relay relay.json` で、断片を物置き経由にできます。行き（`input_upload` と `input_fetch`）、帰り（`output_upload` と `output_fetch`）の一方だけでもかまいません。

```json
{"input_upload": {"command": ["rclone", "copyto", "{file}", "store:bucket/{job}/{name}"]},
 "input_fetch": {"urls_env": "INPUT_GET_URLS"}}
```

- `command` は外部プログラムの引数です。`urls_env` は、事前署名 URL を断片の順に空白か改行で並べた環境変数の名前です。URL は記録に残しません。
- 断片の数は `pack` の `parts`、大きさは `--part-mib` です。帰りは `max_output_bytes` ÷ 断片の大きさの分だけ用意します。
- 物置きに残ったものは消しません。期限か手作業で片付けてください。

### 途中で切れたとき

- 転送は断片ごとに SHA-256 を照合し、届いていない断片だけをやり直します。
- 手元が落ちたら、`list --open` で札を見て `recover JOB 札 --out OUT` で続けます。済んだ段は飛ばします。直前まで見ていた道具があると 90 秒待ちます。
- 別の端末から止めるには `stop 札` を使います。指示は `run` 1 回の全体に残り、空き待ちや再試行の待ち時間でも、次は作りません。
  作成の要求を送っている最中なら、送った側が、できたものを止めてから終わります（そのあいだ `stop` は待ちます）。
- 同じ束を同時に 2 つは動かせません。道具が落ちた直後は、90 秒待つと次を始められます。
- 作成の返事を失ったときは、札の名前で `verify_seconds` の間探します。RunPod では最後の要求から 240 秒たつまで「作られていない」とは言わないので、
  `verify_seconds` を短くすると終了コード 3 になります。返事の無い作成のあとは、一覧に無くても自動では再試行しません。
- 回収まで済んだ起動を別の `--out` で `recover` すると、止めたうえで元の出力先を知らせ、終了コード 1 にします（`output_elsewhere`）。
- **終了コード 3 が出たら、課金が続いているおそれがあります。** `reconcile` で確かめ、だめなら提供元の画面で止めてください。

```sh
uv run --no-sync python tools/gpu_job/job.py reconcile
uv run --no-sync python tools/gpu_job/job.py reconcile --stop --confirm DIGEST
```

1 行目は台帳と提供元の一覧を突き合わせて出すだけです。2 行目は、同じ一覧のときだけ止めて確かめます。
ほかの道具が見ている最中のものと、再試行を待っている `run`（`waiting_runs`）は、両方に `--include-active` を付けたときだけ止めます。
PC が眠っていただけのことがあるので、印の古い `run` も `waiting_runs` に数えます。落ちたままの `run` は、同じ束を次に動かすと消えます。

作ったときと違う API の鍵では、見つからないものを「無い」とは言わず、終了コード 3 にします。鍵を失効させたあとなど、道具ではもう確かめられないときは、
作ったアカウントの画面で自分で確かめ、札を名指しして閉じます。1 行目は探す名前と番号と `digest` を出すだけです。

```sh
uv run --no-sync python tools/gpu_job/job.py close-by-hand 札
uv run --no-sync python tools/gpu_job/job.py close-by-hand 札 --confirm DIGEST --stopped-at 2026-01-01T00:00:00Z
```

台帳には「人が確認」と残り、道具が止めたとは書きません。`--stopped-at` は画面で読めた停止の時刻です。省くと今まで動いたとして費用を数えるので、
同じ束の残りの上限が減ります。閉じたものが後で一覧に出れば、`reconcile` がまた対象にします。
対象はこの台帳の札が付いたものだけで、別の台帳の札は名前、札の無いものは数だけを知らせます。

台帳は `~/.orpheus/gpu_jobs.sqlite3`（`GPU_JOB_LEDGER` か `--ledger` で変更）です。消すと、動いているものを自分の札と見分けられなくなります。

### Colab

自動操作はしません。ノートブックと束を書き出し、人が Drive に置いて実行し、持ち帰った結果を照合します。

```sh
uv run --no-sync python tools/gpu_job/job.py colab-export JOB projects/gpu/colab
uv run --no-sync python tools/gpu_job/job.py colab-import JOB projects/gpu/result-TAG --out OUT
```

`image` は使えません。`run_seconds` は守りますが、使える時間・GPU・費用は Colab 側で決まり、`max_cost` は効きません。最後のセルがランタイムを切りますが、
切れたことは Colab の画面で確かめてください。
