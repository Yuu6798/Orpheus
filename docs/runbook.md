# 実行手順

すべてリポジトリのルートで実行します。Pythonパッケージ単独配布ではなく、renderer/contractsを含むチェックアウトを使用します。

AIなどが結果を読む場合は `mv --response-json <command> ...` で、成功・失敗・終了コードを1件のJSONにできます。`ok` は作品の合格を表しません。既存出力を使う場合は指定不要です（[構造化応答](capabilities.md#mv-の構造化応答)）。

## 1. 入力を用意

歌詞はUTF-8、一行を一つの表示単位にします。対象区間に含まれる歌詞だけを入力します。

```sh
uv run mv init projects/song-a --audio song.wav --lyrics lyrics.txt --start 60 --duration 45
uv run mv analyze projects/song-a
```

`mv init` は素材を一時フォルダーで確認してから、プロジェクトのファイルを配置します。
歌詞の文字コードや音声の読み込みで止まったら入力を直し、同じコマンドを再実行できます。
既存の入力・設定と保存先が重なる場合は、新しいプロジェクト名を指定してください。
同時実行を防ぐ `.lock` ファイルは終了後も残ります。

### 同時に動かすとき・終了コード

- 同じプロジェクトを使う処理は 1 つずつ動きます。使用中なら、相手のコマンド・PID・開始時刻を出してすぐ止まります。終わるまで待つなら `mv --lock-wait 600 render …`（秒。環境変数 `ORPHEUS_LOCK_WAIT_S` でも可）。
- `mv status` はロックを待たずに読めます。実行中の処理、または途中で止まった工程があれば標準エラーに出します。
- プロジェクトを持たない道具（`audio`・`sheet`・`deliver`・`archive` など）は、書き出し先ごとに同じ排他をします。読むだけの命令には掛けません。排他が効くのは同じ PC の同じ利用者どうしです。
- 強制終了してもロックは残りません。止まった工程は次の処理が「失敗」として閉じ、保存済みの結果とは扱いません。
- エラーの終了コードは、既定では以前と同じ 1 です（引数の誤り 2、中断 130）。原因で分けたいときは `mv --detailed-exit-codes …`（環境変数 `ORPHEUS_EXIT_CODES=detailed` でも可）を使います。

| コード | 原因 |
|---|---|
| 1 | 命令は動いたが、検査の不合格・工程の未完了がある |
| 2 | 引数の誤り |
| 3 / 4 | 入力の内容の誤り / ファイルが無い |
| 5 | 必要なプログラム・追加機能が無い |
| 6 | ほかの処理が使用中 |
| 7 / 8 | 外部プログラムの時間切れ / 失敗 |
| 9 / 10 | 書き出し先が既にある / 読み書きの失敗 |
| 11 / 70 | ほかのエラー / プログラムの内部エラー |
| 130 | 利用者の中断 |

初期設定は1920×1080・30fps。`--width`、`--height`、`--fps`で変更可能です。
時刻の0秒は切り出し音源の先頭です。元曲の開始秒と元ファイルのハッシュは別に残ります。
analyzeは拍・BPM候補を計算し、RMSをwork/librosa.jsonに保存します。歌詞時刻やサビラベルを推測して確定扱いにはしません。
`mv analyze PROJECT --structure` を付けると、区切り・区間ごとの音量・調・和音・小節の頭（4 拍子と仮定）の候補を `work/structure.json` に書きます（実験的。合成音だけで確認）。

- どれも推定です。区間の文字（A・B…）は似た区間をまとめただけで、サビなどの意味ではありません。区切りは多めに出るので、`boundary_strength` の小さいものから疑ってください。
- `analysis.json` の `sections` は空のままです。使うときは、下書き `work/sections.edits.json`（今の歌詞の手直しも入っています）の区間と名前を直し、`mv apply-edits PROJECT work/sections.edits.json` で入れます。入れた区間は確認済みとして扱われます。前から確認済みの区間があると置き換わります（個数を知らせます）。下書きの後に手直しを変えたときは、古い下書きを断るので作り直してください。

## 2. 歌詞時刻を確認

最短経路は手修正JSONの搬入です。analysis.jsonの音源ハッシュ・歌詞ID・表示テキストを転記します。

```json
{
  "audio_sha256": "analysis.jsonのaudio.sha256を転記",
  "lyrics": [
    {"id": "lyric-001", "text": "窓の向こうへ", "start_s": 0.75, "end_s": 3.4}
  ]
}
```

```sh
uv run mv apply-edits projects/song-a timings.json
```

このファイルは現在の手修正全体として置き換えます。前版はeditsに保存されます。
モデル同期の取り込みは `mv import-alignment PROJECT FILE`（時刻は unreviewed のまま取り込む）。形式と既存モデル接続は [adapters.md](adapters.md) を参照してください。
再解析してもeditsの値を最後に適用します。歌詞変更は `mv update-lyrics PROJECT lyrics.txt` を使います。

- 行の番号ではなく本文の並びで照合します。行を足しても消しても、本文が同じ行の ID・時刻・確認済みの印は残ります。
- 書き換えた行は ID だけを残して時刻を消し、足した行には新しい ID を付けます（消した行の番号は使い回しません）。消した行の手直しは外します（前の本文と手直しは edits に残ります）。
- 照合の結果は `work/lyrics-update.json` に残ります。同じ歌詞の繰り返しの数が変わったときは、どの回が増減したかを本文だけでは決められないので、`check_repeats` の行の時刻を確かめてください。
- 更新の途中で強制終了すると、描画や取り込みは「途中で止まっています」と断ります。同じコマンドをもう一度実行すれば最後まで進みます（`apply-edits`・`import-alignment`・`analyze` も同じ）。

歌詞IDまたはテキストが変わった修正は適用せずissuesに残します。音源・切り出しを変える場合は新しいプロジェクトを初期化してください。

## 3. 演出を作る

```sh
uv run mv export-brief projects/song-a
```

work/briefにanalysis、ハッシュと描画設定、スキーマ、指示書を出力します。世界観の希望と一緒に演出担当へ渡し、返却されたstoryboardを取り込みます。

```sh
uv run mv import-storyboard projects/song-a storyboard.json
```

歌詞の時刻や本文、拍だけを直したときは、絵コンテの結び付きだけを付け替えられます（実験的。シーンの区切り・絵・動きは変えません）。

```sh
uv run mv rebase-storyboard projects/song-a
```

前の絵コンテは edits に残ります。`review_scenes` には、変わった歌詞が載るシーンが出ます（取り込み時の解析結果が `work/storyboard.analysis.json` に無いと `null` で、すべてのシーンの見直しが要ります）。
無くなった歌詞を指すシーンがあれば一覧を出して止まります。その参照を外してよければ `--drop-missing-lyrics` を付けます。音源・長さ・fps が違うときは使えません。

演出から見直すときは新しいbriefを出し、演出を再確認して新しいanalysis_sha256を反映したstoryboardを取り込んでください。
シーンは0から総フレーム数まで連続させます。総フレーム数はceil(sample_count × fps / sample_rate)。
字幕は歌詞時刻に従い、lyric_idsやシーン境界では切りません。

## 4. 画像を取り込む

画像をプロジェクト内のimagesへコピーし、contracts/assets.schema.jsonに従ってassets.jsonを作ります。
相対パス、実寸、実ファイルのSHA-256、参照画像IDを記録します。

```sh
uv run mv import-assets projects/song-a assets.json
```

画像1枚を変えたら、そのハッシュ・寸法を更新して再登録します。参照画像が変わった場合は依存画像の連続性を確認し、`confirm-assets PROJECT`で確認完了を記録します。
画像生成APIは呼びません。既存画像も生成済み画像も同じ契約で扱います。

## 5. 確認と描画

### 一時領域と出力先を確認

描画前に、Node が実際に使う一時領域と、動画・ログを保存する `runs` の空き容量・書き込み権限を確認します。Linux/macOS では次のように確認できます。

```sh
orpheus_tmpdir="$(node -p 'require("node:os").tmpdir()')"
df -h "$orpheus_tmpdir" projects/song-a/runs
test -w "$orpheus_tmpdir"
test -w projects/song-a/runs
```

`/tmp` は環境によってディスク上にも tmpfs 上にもあります。小容量の tmpfs などで容量が足りない場合は、十分な空き容量と書き込み権限のあるディスク上のディレクトリを `TMPDIR` に指定します。以下の `/mnt/render-disk` は、実際のディスクのマウント先に置き換えてください。設定後は一時領域と出力先の容量を再確認します。

```sh
mkdir -p /mnt/render-disk/orpheus-tmp
export TMPDIR=/mnt/render-disk/orpheus-tmp
node -p 'require("node:os").tmpdir()'
df -h "$TMPDIR" projects/song-a/runs
test -w "$TMPDIR"
```

`TMPDIR` の変更は動画の出力先を変えません。bundle には素材のコピーも作られるため、1回の描画で必要な一時容量を確保してください。必要量は素材や描画条件で変わり、固定の容量閾値による自動停止は行いません。

### 描画を実行

```sh
uv run mv validate projects/song-a
uv run mv preview projects/song-a
uv run mv preview projects/song-a --studio
uv run mv render projects/song-a --profile final
uv run mv verify projects/song-a
uv run mv resume projects/song-a
```

previewは未確認時刻を警告付きで許可します。Studioは終了するまでコマンドを実行したままにします。
finalはunknown、未確認・修正要の歌詞、未解決issuesがあれば停止します。明示的にstoryboard.render.show_lyricsをfalseにすれば字幕なしで描画できます。
実際に歌唱が重なる行は自動で一方を隠しません。人が表示行を選び、契約の歌詞時刻を整理してください。
resumeは現在の契約を検査し、必要な場合のみ描画を再開します。分離・同期・API生成は勝手に再実行しません。
途中の工程からやり直すときは `mv resume PROJECT --from analyze`（または `separation`・`alignment`）を使います。指定した工程と、その後に前に実行した工程を順に進め、最後に描画します。入力も設定も同じ工程は、保存済みの結果を照合して使います。
`separation` と `alignment` は、前に `run-adapter` で使った設定ファイル（場所は job.json の `config_path`）の外部プログラムを動かします。この指定がなければ外部プログラムは動きません。
fx・dance・layer・song は、同じコマンドをもう一度実行すると、入力が同じ完成済みの run を使います。
前の run と同じ音源・画像の複製を省くには、`mv render PROJECT --share-inputs` を使います（run どうしのハードリンク。プロジェクトの元の素材とは結びません）。片方の run の素材を上書きすると、もう片方も変わります。

各runにJSON・画像・正規化音源・手修正・バージョン指紋・描画ログ・動画・検証結果が残ります。
一時動画は検証に通ってからvideo.mp4になります。失敗したrunも調査用に残り、過去の成功動画は上書きされません。

### 失敗時の診断と後始末

`job.json` の形式に問題がある場合、`mv verify` や `mv resume` は該当する項目を示して停止します。プロジェクトを別の場所にコピーしてから、同じプロジェクトの正常なバックアップで記録と素材の組み合わせを確認してください。`mv status PROJECT` では、工程ごとの形式を検査せずに記録の内容を表示できます。

記録の数値が有限の範囲を超える場合や、オブジェクトと配列を合わせて 256 階層を超える場合は、表示と再開のどちらも `INVALID_JSON` で停止します。記録は上書きされません。元の記録を保管してから、構文や文字コード（UTF-8）、数値の桁数、入れ子を確認してください。表示できても、再開に必要な項目がそろっているとは限りません。

バックアップがない場合も、`job.json` や `runs` を削除せずに残してください。別のフォルダーで元の音源・歌詞と確認済みの入力から作り直すと、以前の出力を見比べられます。

`runs/<run_id>/render.log` には renderer の標準出力・標準エラーの全文が残ります。失敗時は、失敗工程、元のエラーと取得できる原因コード・cause、一時領域と出力先の空き容量、メモリ状況を一時 bundle の削除前に記録します。CLI の原因要約と併せて確認し、`ENOSPC` などの原因コードをメモリ不足と取り違えないようにします。診断情報を取得できなくても、元のエラーを保持します。

外部プログラム（Remotion・アダプター・レイヤーの描画・FFmpeg の一部）のログは、終わるのを待たずに届いた順に書きます。長い描画の進み具合は `render.log` や `work/adapter.log` を開けば見え、強制終了してもそこまでの分が残ります。正常に終わったときの中身は以前と同じ並び（標準出力の後に標準エラー）です。

通常終了・例外時には、その描画で作った一時 bundle の削除を試みます。過去に残ったディレクトリや、`SIGKILL` などの強制終了による残骸は自動削除しません。古い `remotion-webpack-bundle-*` を整理する場合は、対象のパスと、実行中の描画が使用していないことを確認してから個別に削除してください。`runs` は調査記録として残します。ログの保存先自体が容量不足の場合やプロセスの強制終了時には、診断を保存できない場合があります。

## 検証結果の読み方

- technical_passは映像・音声の機械検査の成功です。
- acceptedは常にfalseから始まります。視聴して採用した場合だけ手動で別の視聴記録に残してください。
- AACの許容差は1フレーム＋1024音声サンプルです。使用した値を検証JSONへ保存します。
- 元音源に対して250msごとの音量低下とゼロ遅延相関を調べます。元から静かな区間は無音異常にしません。
- verifyは記録されたrunを検査し、現在のJSONと一致するかも表示します。入力更新後の古い動画を現在の成果物と混同しないでください。

視聴時には行の境界、繰り返し、長い母音、英日混在、文字の収まり、画像の連続性を確認してください。
成果物の搬出はvideo.mp4を指定の保存先へコピーします。外部アップロードは独立の操作です。

## ほかのコマンド

| コマンド | すること |
|---|---|
| `mv demo PROJECT` | 合成の素材で、小さなデモの制作フォルダを作る（README の「5 分で試す」） |
| `mv status PROJECT` | 工程の台帳（`job.json`）をそのまま出す |
| `mv confirm-assets PROJECT` | 取り込んだ素材を確認済みにする（`work/asset-review.json` を、変更なし・要確認なしで書き直す） |
