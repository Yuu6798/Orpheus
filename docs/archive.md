# 作業フォルダーの整理と Google Drive への退避

`mv archive` の[ローカルでの計画・保管・一覧・照合・復元](production-checks.md#試写履歴とローカル退避)は実制作検証済みです。Driveへの送信・検証や原本の解放は実験段階です。試写、検品用の画像、動画などを指定範囲から探します。自動実行のスケジュールや常駐処理はありません。制作中の処理を止め、専用の作業領域で実行します。共有中のフォルダーや他の人が書き込める場所を使わないでください。

## 1. 削除せずに候補を確認する

例では `studio/work/trial` に試写、`studio/outputs` に残したい成果物があります。対象は作業元からの相対パスで、区切りには `/` を使います。計画・退避先・復元先は作業元の外に置きます。

```console
uv run mv archive plan studio --scope work/trial --protect work/trial/adopted --keep outputs --out plan.json
uv run mv archive pack studio plan.json --out bundle --part-mib 1024
uv run mv archive list bundle --query draft
uv run mv archive verify bundle
```

- `--scope` を繰り返すと複数範囲を指定できます。既定では更新後24時間以上のメディアで、パスに qa、check、checks、test、tests、temp、tmp、trial、trials、render、renders、frames、preview、previews、draft、drafts、probe、proofs、scratch、cache、intermediate、intermediates のいずれかのフォルダーがある場合だけ候補にします。新しいテスト素材を含める例は `--hours 0` です。
- 入力・原画用の inputs、assets、originals、source、完成品用の outputs、final などの保護名、隠し項目、管理領域、リンク、複数の名前を持つ同一実体を除外します。作業元は Git リポジトリや Python 仮想環境の外に用意します。ファイル名だけで作品の採否は分かりません。残したいファイル・フォルダーは `--protect` で除外してください。
- `--keep` でメディアやテキスト資料を退避だけするよう指定できます。範囲が重なる場合は大文字・小文字の違いを無視して除外と保全を優先します。拡張子や認証情報の検査には限界があります。計画の `rows` と `keep`、検索ページ `bundle/index.html` を確認し、秘密情報や権限のない素材は含めないでください。ZIP は暗号化されません。暗号化するときは[6 節](#6-暗号化してから退避する)。
- 同じ内容は SHA-256 ごとに1回だけ格納し、`index.json` に元のパスとの対応を記録します。分割は圧縮前の目安です。単一ファイルは分割しません。pack の `index_sha256` を保管します。計画と ZIP は別の作業にも流用しないでください。

## 2. 本人限定の Drive フォルダーへ退避する

パソコン版 Google Drive の同期先に、本人だけがアクセスできる空のフォルダーを作ります。下の `SYNC` はそのローカルパス、`ID` はそのフォルダーの Drive ID に置き換えます。初回はランダムな確認用ファイルだけを置きます。同期先と Drive のフォルダーが一致してから本体を送ります。

```console
uv run mv archive bind SYNC --allow-send
uv run mv archive send bundle SYNC --folder-id ID --live --wait 120 --allow-send
uv run mv archive check-drive SYNC --folder-id ID --live --wait 900
```

`--live` は環境変数 `ORPHEUS_DRIVE_TOKEN` に設定した短期の OAuth アクセストークンで [Drive のファイル情報](https://developers.google.com/workspace/drive/api/reference/rest/v3/files)と[フォルダー直下の一覧](https://developers.google.com/workspace/drive/api/reference/rest/v3/files/list)を読み取ります。メタデータを読める権限が必要です。API から所有者本人の項目でゴミ箱の外にあることも確認します。トークンをコマンド行やファイルに書かないでください。実データの転送は同期クライアントが行います。send が返す `awaiting_drive` は同期を確認する前の状態です。同じ内容の送信は再試行できます。異なる同名ファイルは上書きしません。

### Google Drive コネクタを使う場合

`--live --wait 秒数` を `--evidence evidence.json` に替えられます。信頼できるエージェントが該当フォルダーを一覧取得し、フォルダーと直下の各ファイルについて Drive の `get_file_metadata` を取得します。照合のたびに新しく取得してください。次の形式にまとめて作業元・同期先の外に置きます。

- 最上位は `observed_at`（取得時点の Unix 秒）、`folder`（親のメタデータ）、`files`（各項目のメタデータの配列）です。
- 必要なフィールドは `id,name,mimeType,size,sha256Checksum,parents,shared,trashed,ownedByMe,permissions(type,role)`。コネクタの `title, mime_type, sha256_checksum, parent_ids` も受け付けます。名前、ハッシュ、権限以外の個人情報は不要です。
- 10分を過ぎた取得結果、共有中の項目、親・権限・ハッシュの不一致や欠落では停止します。コネクタでは自分が所有者かどうかとゴミ箱の状態が省略される場合があります。その場合は本人のアカウントで、本人専用のマイドライブの通常フォルダーから取得したことを確認してください。証跡ファイル自体の発行元や改ざんは認証できません。第三者のファイルや退避先に同梱された証跡は使わず、直接照会できる場合は `--live` を優先します。

## 3. 明示的に整理する

`HASH` は自分が確認した pack の `index_sha256` です。計画の作業元と同期先をもう一度指定します。

```console
uv run mv archive release SYNC studio --folder-id ID --live --confirm HASH --receipt released.jsonl
```

全 ZIP と内部ファイル、Drive 上の確認ファイル・索引・検索ページ・ZIP、削除候補の実体と内容を照合します。候補に差異があれば削除開始前に停止します。削除中も直前に再照合し、対象のファイルだけを個別に削除します。空のフォルダーは残します。容量は対象ファイルの合計と実際の空き容量の差を別々に報告します。

ローカル作業用 ZIP まで外す場合だけ `--drop-parts bundle` を付けます。検索ページと索引は手元に残ります。処理は複数ファイルにまたがるため、途中で中断した場合は既に削除した項目があり得ます。JSONL 記録と手元の状態を照合し、必要なら復元してから新しい計画を作成してください。

## 4. 元の名前で別の場所に戻す

```console
uv run mv archive list SYNC --path work/trial
uv run mv archive restore SYNC --path work/trial --out recovered
```

`--path` は1ファイルでもフォルダーでも指定できます。省略すると全件を展開します。ダウンロードした場合は `index.json` と list の `parts` に表示された ZIP を同じフォルダーに置いてください。既存の復元先への上書きは拒否します。作成するのは通常ファイルで、OS のアクセス権やリンクは復元しません。失敗した場合は一部だけ展開された可能性があるため、新しい復元先で再試行します。

以前の整理で作った「退避と整理の一覧.csv」は、list と restore に `--legacy-csv 一覧のパス` を指定して読めます。信頼できる手元の一覧を使ってください。旧形式からの削除操作はありません。

## 5. 同期アプリを使わずに Drive API で上げる・取り戻す

パソコン版 Google Drive を使わず、[再開可能アップロード](https://developers.google.com/workspace/drive/api/guides/manage-uploads)で直接送れます（実験的。確認は手元の偽の Drive だけです）。`ID` は本人だけがアクセスできる、空の Drive フォルダーの ID です。

```console
uv run mv archive upload bundle --folder-id ID --state upload.json --allow-send
uv run mv archive check-drive bundle --folder-id ID --live
uv run mv archive fetch --folder-id ID --out recovered-bundle
uv run mv archive fetch --folder-id ID --out some-parts --path work/trial
```

- トークンは自分で用意します。ファイルの書き込みと読み取りの権限が要ります。`ORPHEUS_DRIVE_TOKEN` か、トークンだけを書いたファイルのパスを `ORPHEUS_DRIVE_TOKEN_FILE` に入れます。ファイルは要求ごとに読み直すので、長い送信の途中で自分の道具が更新できます。このコマンドはトークンの発行や更新をしません。
- 中断したら同じコマンドをもう一度実行します。Drive が受け取った位置を問い合わせて続けます。`--state` の途中経過には送信用の URL（1週間有効。これを知る人は続きを送れます）が入るので、共有しないでください。終わると消えます。
- 429・5xx・切断は間隔を空けてやり直します（`Retry-After` があればそれに従います）。受け取られた位置が進まないまま 6 回失敗すると止まります。トークンの期限切れでは止まり、新しいトークンで再開できます。
- 同じ中身のファイルは送り直しません。フォルダーに別のファイルや、同じ名前の異なるファイルがあれば、何も上書きせずに止まります。
- 上げる前に `bundle` に確認用のファイル `orpheus-bind.txt` を置きます。上げた後は Drive 側の SHA-256・大きさ・権限を照合します。その後は `SYNC` の代わりに `bundle` を渡して、`check-drive` と `release` を使えます。原本の削除の条件は同じです。`--drop-parts` には別の場所の複製が要ります。
- `fetch` は ZIP の大きさと SHA-256 を照合します。`list`・`restore` はそのまま使えます。
- 共有ドライブのフォルダーは `--shared-drive ドライブのID` を `upload`・`fetch`・`check-drive` に付けます。ドライブのメンバーは中身を読めます。所有者本人だけの保管を確かめられないので、共有ドライブを根拠にした `release` はできません。

## 6. 暗号化してから退避する

暗号化は [age](https://github.com/FiloSottile/age) や GnuPG など、自分で入れたプログラムに任せます（実験的。確認はテスト用の変換プログラムだけです）。設定の例:

```json
{"format": "orpheus-crypt/1", "suffix": ".age",
 "encrypt": ["C:/tools/age.exe", "-R", "C:/keys/recipients.txt", "-o", "{output}", "{input}"],
 "decrypt": ["C:/tools/age.exe", "-d", "-i", "C:/keys/key.txt", "-o", "{output}", "{input}"]}
```

```console
uv run mv archive seal bundle --out sealed --crypt crypt.json
uv run mv archive upload sealed --folder-id ID --state upload.json --allow-send
uv run mv archive fetch --folder-id ID --out sealed-back
uv run mv archive unseal sealed-back --out bundle-back --crypt crypt.json
```

- ZIP と索引と検索ページを全部暗号化します。元のファイル名は、暗号化した索引の中にだけ残ります。外から見えるのは ZIP の数と大きさです。
- `seal` は 1 ファイルずつ復号し直し、元と同じに戻ることを確かめてから出力します。確かめる間だけ、出力先の隣に元の内容の一時ファイルができます。
- パスワードや鍵そのものを設定に書かないでください。鍵のファイルの場所か、プログラム自身の入力の仕組みを使います。端末からの入力を求めるプログラムは動きません。鍵を失うと戻せません。鍵は別の場所に保管してください。
- 暗号化した一式の `restore` は、`unseal` してから行います。暗号化した一式を根拠にした `release` はできません。
