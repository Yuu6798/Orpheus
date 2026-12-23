# handoff（届いた絵の機械的な検査）

成熟度と実素材の確認範囲は操作ごとに記録する。[機能の成熟度](maturity.md) と `orpheus show ID` を参照。

絵の描き直しを別の担当（画像を生成する別のエージェントや、人）に頼んだとき、届いた絵を受け取る前に機械で確かめる道具。

- **採点器ではない**: 「変えてよい範囲」の外が元の絵と同じか、大きさが同じか、だけを見る。絵の良し悪し・頼んだ通りに描けたか・作品としての採用は判定しない。
- **決まりとの関係**: AGENTS.md の「生成物の開発中は測定器・検証器の機能を足さない」の例外として、2026-11-16 にユーザーが認めた（受け渡しの絵の検査器）。
  例外はこの `mv handoff` の範囲だけ。
- **なぜ**: リポジトリ外の 2 作目の VRM のダンスで、表情の差分（微笑み・閉じ目）の顔の絵を別の担当に頼んだ。差分の絵の「変えてよい範囲」（目と眉のまわり、
  口のまわり）の外が少しでも変わっていると、絵を切り替えたときに顔全体がちらつく。届いた絵を検査し、範囲の外を元の絵に戻してから使った。
- 頼むときは、元の絵・変えてよい範囲（元の絵の画素の箱）・見本を渡し、受け取ったらこの検査をかける（小さな線の手直しは頼み直さず、画像の処理で行うと早い）。

## 1. 届いた絵を検査する

```sh
uv run mv handoff check 元の絵.png 届いた絵.png --region 390,555,870,700 --region 520,790,736,890 --restore 戻した絵.png
```

- 元の絵と届いた絵を 8 ビットの RGB で読み（アルファは捨てる）、画素ごとの差（3 色の差の絶対値の最大。0〜255）を測る。依存は numpy と Pillow だけ。
- `--region x0,y0,x1,y1`: 変えてよい範囲（くり返し可。元の絵の画素。右と下は含まない）。1 つ以上要る。
  `--regions-width W` を渡すと、幅 W の絵で書いた範囲として、元の絵の幅に合わせて伸ばす（頼んだときの絵と大きさが違うとき）。
- 大きさ: 届いた絵の大きさが元と違えば `fail`（測らない）。`--allow-resize` なら、届いた絵を元の大きさへ面積の平均で縮めて比べ、`warn`（位置が
  合っている前提。ずれていれば、範囲の外の差が大きく出る）。
- 範囲の外: 差が `--tolerance`（既定 8）を超える画素の数が `--max-changed`（既定 0）を超えたら `fail`。差の最大と平均、差が 24 を超える画素を囲む箱
  （範囲を書いた座標）も出す。PNG の保存のしかたの違いで 1〜2 の差が出ることがあるので、`--tolerance` は 0 にしない。
- 範囲の中: 差が `--tolerance` を超える画素が 1 つも無ければ `warn`（頼んだ所が変わっていない。取り違えた絵かもしれない）。
- `--restore OUT.png`: 範囲の外を元の絵に戻した絵を書く（PNG だけ。JPEG などの非可逆の書き出しは、戻した範囲の外の画素まで変えて、
  切り替えたときのちらつきを戻してしまうので、ほかの拡張子は検査の前に止める）。範囲の縁は `--feather`（既定 12。範囲を書いた座標の画素）でなめらかにつなぐ（範囲を
  `--feather` だけ内側へ縮めてから、σ `--feather` ÷ 2 でぼかす。範囲の外には一切にじまない）。合否に関係なく書く（大きさが違い、`--allow-resize`
  が無いときは書けない）。戻した絵は、その後の工程（`model3d` の `texture.project_reference` で頭の色の絵に写すなど）の入力にする。
- 出力（`--out`。既定は届いた絵の隣の `<届いた絵の名前>_handoff_report/`）は `handoff_report.json`（`handoff-check/0.1`）: 2 つの絵の名前と sha256、
  大きさ、設定、範囲の外と中の数、戻した絵の名前と sha256、`status`（`pass`・`warn`・`fail`）と理由。同じ入力と設定なら同じ報告（時刻や絶対パスは
  書かない）。標準出力には要約。
- 終了コードは `fail` のとき 1（`warn` は 0）。

## 2. 依頼の束・外部アダプタ・結果の取り込み（`request` / `run` / `take` / `check --job`）

別の担当（Nano Banana 3 などの外部画像エンジン、または Gemini アプリ・Flow 等での手作業）へ依頼を渡し、返ってきた絵を同じ検査へ通すための入口。

- **Orpheus 本体はネットワークを呼ばない**: 送るのは CLI の `--adapter` で明示した外部プログラムだけ。設定 JSON の `"sends_data": true` のときは `--allow-send` が無ければ起動しない（`mv inspect --vlm` と同じ決まり）。同梱の送信プログラム（`image_gemini.py`・`video_gemini_omni.py`）を `"sends_data": false` と書いた設定は断る。送信プログラムは、直接動かしたときも `--allow-send` が無ければ送らずに止まる（`--dry-run` は送らない）。`mv handoff run` に付けた `--allow-send` は同梱の送信プログラムへ渡るので、設定の `argv` に書かなくてよい。
- **型**: `contracts/` の外（`image-job/0.1`・`image-job-request/0.1`・`image-job-result/0.1`）。
  - `request.json` には手元の絶対パスを入れない（ローカル元絵パスは `packet_local.json` に分離し、`request_sha256` がフォルダ移動に左右されないようにする）。
  - 入力 PNG はすべての仕事種別で画素データだけ書き直し、元画像の `tEXt` 等のメタデータを外へ出さない。
  - `packet_local.json` には、依頼と元絵の場所を束からの相対パスと絶対パスの両方で書く。フォルダーごと移しても束だけ移しても、中身（sha256）の合う元絵を探して検査できる。絶対パスだけの前の形も読める。
  - `expected` フィールドは依頼の記録用メタであり、現在の実装では自動合否判定には使わない。
- **3 つの口と検査への接続**:
  1. `uv run mv handoff request JOB.json [--out DIR]` — 依頼の束（`request.json` と `inputs/` の PNG・白黒マスク PNG）だけを書く。送信はしない。
     - 書き直すときは、新しい依頼と画像を作り終えてから切り替えます。入力や設定が変わった場合、前の依頼・画像・ローカル情報は `history/request_NNN/` に残ります。入力、設定とローカル情報が同じ場合は複製しません。
     - 同じ束への `request`・`run`・`take` の同時実行は止めます。処理が終わってから再実行するか、別の `--out` を指定してください。
     - 手作業で渡す場合は、現在の `request.json` と、そこに記載された `inputs/` の画像だけを選んでください。`packet_local.json` や `history/` には手元のパスや過去の依頼が含まれます。
  2. `uv run mv handoff run JOB.json --adapter ADAPTER.json [--allow-send] [--force]` — 束を書き、同じ `request_sha256` かつ同じアダプタ設定（`x_adapter_tool`）の控え（`ok`・`blocked`）が既にあれば黙って送り直さず控えを返す（再実行は `--force`）。`--force` や別アダプタで再実行する前には、前回の `result.json`・`outputs/`・`adapter.log`・`response_raw.json` を `history/run_NNN/` へ自動退避し、seed 無しで消えた絵を失わないようにする。
     - 送信の途中で止まった依頼は、束の `pending.json` を見て扱う。受け付け済みなら同じコマンドで続きを待ち（絵のダウンロードに失敗したときは絵だけを取り直し）、受け付けられたか分からないとき・Batch で送った束の回収前・別の依頼が途中のときは送らない。作り直すときは `--force`（[外部 API の予算・台帳・再試行](external-api.md)）。
     - `timeout_s` は正の有限な秒数です（既定 660 秒）。制限時間を超えた場合はアダプタとその子プロセスの停止を試みます。`PROCESS_TIMEOUT` が出たら `adapter.log` と出力を確認してください。外部サービス側の処理が取り消されたかは、再送前に送信先で確認してください。
  3. `uv run mv handoff take JOB.json --from DIR_OR_IMG [--tool manual] [--model ID]` — アプリや手作業で作った画像を取り込み、元のメタデータ（C2PA / SynthID）を保ったまま `result.json` に整える（既存結果があれば `history/run_NNN/` へ退避）。
  - 検査への接続: `uv run mv handoff check --job PACKET_OR_JOB [--restore OUT.png]` — 束から元絵（sha256 を依頼時と照合し、EXIF 向きがある画像は正立化して比較）・`regions`・切り出し枠を読み、切り出して送った絵は元絵へ貼り戻してから第 1 節と同じ検査と範囲外の復元を行う。マスク画像のみを指定した（`regions` の無い）依頼を検査するときは `--region X0,Y0,X1,Y1` の指定が要る。
- **大きい絵・透過・制約の扱い（`kind: "edit"`）**:
  - 送信前の手元検証: 空でない `prompt`、元絵 512×512 以上・2K の枠以下・縦横比 8:1 以下、同サイズの PNG マスク、白画素（>127）1 画素以上を要求する。公式文書は上限を「2K のパッチの枠」とだけ書いているので、2K の出力寸法の表（2048×2048・2720×1530・1024×4096 など）がどれも収まる 32 px 角 4,096 枚を上限にしている（この数値は表からの推定）。
  - 元絵が 2048 px を超える（例: 4096² のテクスチャ）ときは、`regions` のまわりを公式縦横比に合う枠（1024²・2048² 等）に自動切り出しして送り、`check --job` で拡縮なしに元の座標へ貼り戻す。枠に収まる元絵（2720×1530 など）を切り出さずに丸ごと送るときは `settings.crop: "never"` を指定する。
  - 元絵に透過があるときは既定背景色（`[128, 128, 128]`）の上に合成した不透明 PNG を送り、`check --job --restore` では**範囲外の RGBA 4 チャンネルを元絵から 1 ビットも変えずそのまま写す**（限界: 範囲内の半透明画素は不透明送信の制約上、背景色と混ざった RGB になる。また、範囲の中で元絵が完全に透明だった画素は復元時に元のアルファ 0 へ戻すため、範囲内に描かれた絵は表示上見えない）。
- **付属アダプタ（標準ライブラリのみ、依存追加なし）**:
  - `scripts/image_standin.py`（代役・無送信、`sends_data: false`）: テストと手元の確認用。
  - `scripts/image_gemini.py`（Gemini Nano Banana 3・送信あり、`sends_data: true`）: 環境変数 `GEMINI_API_KEY` のみから鍵を読み、鍵を付ける接続先を `https://generativelanguage.googleapis.com` のみに限定し `@` / `\` を含む URL や 3xx 転送を拒否する。HTTP 200 の返答は解析前に `<packet>/response_raw.json` へ保存し、異常時は生返答を保持、正常時は base64 を除いた構造控えに置き換える。Interactions API（v1beta）へ PNG 指定・既定 `store: false` で送る。`edit` は公式 `annotations`（`base_image` / `mask`）と切り出しサイズに応じた `image_size`（1K/2K）を付与、`upscale` はテキスト・`aspect_ratio` なしで既定 `2K`、`layers`・`cutout`・`depth`・`normal` は入力比に最も近い公式縦横比と既定 `2K`（`layers`・`depth`・`normal` は既定 `thinking_level: "high"`）。HTTP 4xx/5xx は常に `failed` とし、API が内容拒否を明示したときのみ `status: "blocked"` を記録する。料金は書かずトークン数と秒だけを残す。
  - `scripts/image_gemini_batch.py`（Gemini Batch API・送信あり、`generateContent` batch）: 複数の `mv handoff request` パケットをまとめて非同期投入（`submit`）・状態確認（`status`）・各パケットへの `image-job-result/0.1` 回収（`collect`）・中止（`cancel`）を行う補助スクリプト。`submit` / `cancel` は `--allow-send` 必須（`--dry-run` は無送信）。18 MiB 以下は inline、超過時または `--mode file` は JSONL の File API 再開可能アップロードを使い、すべての通信先を `https://generativelanguage.googleapis.com` に限定・3xx 転送を拒否する。既存の `ok` / `blocked` パケットはスキップし、回収時の上書き前は `history/run_NNN/` へ退避する。バッチでの `edit` は元絵とマスクを別画像として送り、回収後に `mv handoff check --job --restore` で範囲外を復元する。超解像は 4K まで送れる（8K は `scripts/image_gemini.py`）。`--mask-mode structured` を付けると、マスクを文章でなく公式の `imageMetadata.referenceType` で渡す（既定は従来の文章。実 API は未確認）。`collect --wait 秒` で終わるまで待って回収できる。SVG 出力の接続は Orpheus に SVG レンダラが無いため対象外。
    - 既定モデルは `gemini-nano-banana-3`。Google の Batch API ガイドでも画像生成に使われている。`--model` で別の対応モデルを指定する場合、旧 `gemini-3-pro-image-preview` は 2026-06-25 に提供が終了している。[Google の Batch API ガイド](https://aistudio.google.com/docs/batch-api)・[モデルの提供終了日](https://aistudio.google.com/docs/deprecations)

    - 送信ごとに新しい `--state` ファイル名を指定する。通信が途切れて `SUBMITTING` のままなら、再送する前に記録された `display_name` で Google 側の受付状況を確認する。バッチ ID が記録されていれば、同じファイルで `status`・`collect` を再実行できる。

## 3. レイヤー分解・切り抜きの受け取りと数値計測（`unpack`）

```sh
uv run mv handoff unpack PACKET_OR_JOB [--out DIR] [--alpha-threshold 16] [--hole-margin 12]
```

完了済みの `kind: "layers"` / `kind: "cutout"` / `kind: "upscale"` / `kind: "depth"` / `kind: "normal"` パケット（`run` または `take` で得た `result.json`）から、下流の `fx-shot/0.4` や `mv fx masks`・`mv fx quick` で使える素材・確認用画像・機械計測記録（`unpack_report.json`、`image-job-unpack/0.1`）を書き出す。合否や絵の良し悪しは判定せず、数値と確認画像だけを出力する（`cv2` 不要、Pillow と NumPy のみ）。

- **`layers`**:
  - `layer_00` が不透明な背景層（`alpha >= 240` が 98% 超）のときは、前景層マスクの和集合を `--hole-margin` 画素だけ膨張させた穴の領域だけ `layer_00` を入れ、**穴の外は元の `base` の画素をビット単位で残した `background_plate.png`** を書き出す（`fx-shot/0.4` の `assets.background` にそのまま渡せる）。全層が透過 RGBA（キャラのパーツ分解など）のときは `layer_00_is_background: false` と記録し、`background_plate.png` は作らず全層をマスク展開する。
  - 各前景層の 8 bit アルファマスク（`mask_layer_NN.png`、`--alpha-threshold` 未満を 0 に除去）と和集合マスク（`mask_foreground_union.png`）、および色分け重なり図＋全層一覧の確認画像（`layers_preview.png`）を書き出す。
  - 計測値: 層ごとの面積・不透明割合・半透明割合・低アルファごみ割合・bbox、前景層同士の重なり、順方向・逆方向それぞれの再合成差（`mae` / `median` / `p95` / `max`）、背景層の前景外ドリフトと位置ずれ（`best_shift_px`）。
- **`cutout`**:
  - `--alpha-threshold`（既定 16）未満の低アルファごみを 0 に切った透過 PNG（`cutout_clean.png`）、`base` 寸法の 8 bit アルファマスク（`mask_cutout.png`、`mv fx masks` や `fx-shot/0.4` 向け）、市松背景の確認画像（`cutout_preview.png`）を書き出す。
  - 計測値: 面積・半透明割合・除去画素数（`cleaned_pixels`）・bbox、不透明領域（`alpha >= 240`）での元絵との色差と位置ずれ（`best_shift_px`）。
- **`upscale`**:
  - 入力が 1 枚ならその画像、入力が複数なら唯一の `base` を、出力 1 枚と比較する。複数の元絵や出力の対応関係を指定できないため、そのような束の展開はエラーになる。
  - 64 px 刻みの丸め等で縦横比が元絵とずれた出力を、元絵の比率を目標に偶数寸法にそろえた `upscaled_aligned.png` と、中央部を出力の原寸で切り出した比較画像（`upscale_preview.png`）を書き出す。EXIF の向きと透過を反映し、比率補正が不要なら拡縮しない。
  - 計測値: 倍率（`scale_x` / `scale_y`）、縦横比誤差（`aspect_error_fraction`）、`fx` 1% 互換判定、元解像度へ面積平均（`BOX`）で縮め戻したときの元絵との差（`mae` / `median` / `p95` / `p99` / `max`）と位置ずれ（`best_shift_px`）。
- **`depth`**:
  - 色で塗った RGB またはグレースケールの深度マップを `base` 寸法の 16 bit グレースケール PNG（`depth_16bit.png`、手前 = 白 = 65535、`fx` の `assets.depth` へそのまま渡せる）へ復号し、比較画像（`depth_preview.png`）を書き出す。
  - カラーマップは既定で Turbo（手前が赤）。`--depth-colormap turbo|viridis|plasma|jet|metric-rainbow` か、依頼の `settings.depth_colormap` で選ぶ（依頼に書くと、付属アダプタの既定の指示文もその色を頼む）。`metric-rainbow` は公式文書の距離の色（0 m 黒 → 赤 → 黄 → 緑 → 青 → 無限遠 白）。濃い側が手前の絵は `--depth-near low`。
  - 選んだ曲線と色が合わないときは `warnings` に、近いカラーマップか「どれとも合わない」を書く。`colormap_fit_rgb` は各曲線からの色の距離の平均。別のカラーマップへ自動では切り替えない。
  - 計測値: 符号化種別（`turbo_rgb`・`viridis_rgb`・`grayscale` など）、選んだ曲線からの残差と復号困難画素割合（`undecodable_fraction`）、深度値域（`min` / `p02` / `p50` / `p98` / `max` / `span_p02_p98`）。
- **`normal`**:
  - カメラ空間法線マップ（`[-1, 1] → [0, 255]`）の単位ベクトル長（`mean` / `p05` / `p50` / `p95` / `within_015_fraction`）と `z > 0` 割合を計測し、再正規化した `base` 寸法の `normal_unit.png` と簡易 Lambertian 陰影の確認画像（`normal_preview.png`）を書き出す。

## 4. 動画の依頼の束（`video-job`）

画像と同じ `request` / `run` / `take` で、生成動画の依頼と結果を受け渡す。

```json
{"schema_version": "video-job/0.1", "prompt": "Locked camera, subtle wind.",
 "inputs": [{"role": "start_frame", "path": "start.png"}],
 "settings": {"duration_s": 5, "resolution": "1080p", "aspect_ratio": "16:9"}}
```

- 入力の役割は `start_frame`・`end_frame`（各 1 枚まで）・`reference`。画素だけの PNG に書き直し、透過は灰色の上に重ねて送る。
- Gemini の 3 つのアダプタ（動画、画像の単発とまとめ送り）は、束の入力画像を `request.json` の sha256 と照らし、違えば送らずに止まる。
  直接 `--request` で動かすときも同じ。sha256 の欄が無い手書きの束は、まとめ送りは止まり、動画と単発の画像は照合せずに送る。`mv handoff run` は、送る前に束を作り直す。
- `duration_s` の `5.0` は `5` と同じ依頼として扱う（束には `5` と書く）。端数のある秒は束には残り、受け付けない送信先のアダプタが送る前に断る。
- 結果は `video-job-result/0.2`。動画の sha256・バイト数に加えて、FFmpeg で読んだ大きさ・fps・コマ数・尺・音の有無（`media`）を残す。
  依頼の設定と違う所は、要約の `differences` に並べる（合否は決めない）。
- アダプタは `scripts/video_gemini_omni.py`（送信あり。[設定の範囲](video-gemini-omni.md)）と、手元の確認用の `scripts/video_standin.py`
  （ffmpeg で静止画から作る。送信なし）。生成が長いときは、アダプタの設定の `timeout_s` を延ばす。時間切れでも、受け付け済みなら
  次の実行で続きを取る。
- `check --job` と `unpack` は画像の束だけ。動画の検品は [`mv inspect`](inspect.md)。

## 5. 次の工程へ登録する（`register`）

```sh
uv run mv handoff register PACKET --assets-json assets.json --id hero --dest stills/hero.png      # contracts の assets.json
uv run mv handoff register PACKET --world world.json --id night --era before --subject lamp       # mv story propose の入力
uv run mv handoff register PACKET --fx-shot shot.json                                             # fx ショットの assets
```

- 出力を写して 1 件足すだけ。同じ id・同じ枠・同じ置き場所に別の物があれば、`--replace` か `--dest` を付けるまで変えない。
  `--world` と `--fx-shot` で作り直した絵を `--replace` すると、前の絵は消さずに、新しい名前で置く（要らなくなった前の絵は自分で消す）。
  `--dest` で名指した場所に別のファイルがあれば、`--replace` を付けても上書きしない。
- `--world`: 画像は `image`、動画は `clip`。特徴（`features`）は空、確認済み（`verified`）は `--verified` を付けたときだけ。差し替えると、前の絵の
  特徴と確認の記録は消える。採用は `mv story propose` と `review` で行う。
- `--fx-shot`: 先に `mv handoff unpack` を済ませる。`layers` は `background` とマスク、`cutout` はマスク、`depth` は `depth`、`upscale` と
  `generate` は `base` に入る。`background` には `fx-shot/0.4` 以上が要る。深度の領域など、既にある設定は残す。描き方（`layers` など）は足さない。
  `edit` の結果は、`check --job --restore` で範囲の外を戻した絵を自分で指定する。

## 確かめたこと

- CI では、合成の絵で、範囲の中だけの変化（`pass`）・範囲の外の変化（`fail` と箱。`--max-changed` まで許す）・範囲の座標の伸ばし・大きさの違い
  （`fail`、`--allow-resize` で `warn`）・範囲の中が変わらない（`warn`）・戻した絵（範囲の外は元の絵、範囲の芯は届いた絵）・終了コード、
  縮める処理とぼかしが OpenCV（`erode`・`GaussianBlur`）と同じ値になること（OpenCV があるとき）を確かめた。
- 同じく合成の絵と `scripts/image_standin.py`・`scripts/image_gemini.py`（モック HTTP）で、`request` / `run` / `take` / `check --job`、
  4096²・4096×1024 の切り出しと貼り戻し、透過元絵の `--restore` における範囲外 RGBA の完全保持、入力 PNG の `tEXt` 除去、`request.json` の絶対パス非混入、
  `sends_data: true` の `--allow-send` 必須ガード、アダプタ別キャッシュ（`ok`/`blocked`）と `history/run_NNN/` 退避、元絵 sha256 変更検知、
  許可外ホスト `uri`・3xx リダイレクト拒否、マスク編集 `annotations`、`upscale` 制約を確かめた（**`mv.handoff.check --job` の実素材での通し検証は未確認で、実制作検証済みの範囲外**）。
- 2026-12-22 に、合成素材と偽の応答で、5 つのカラーマップの復号（`viridis`・`plasma`・`jet` は OpenCV の表と一致、距離の色は公式文書の表の 6 点と 2% 以内）、束の移動、途中の送信の再開、動画の束、登録を確かめた。実 API と実制作では未確認。
- 2026-12-10 に、`scripts/image_gemini.py`（`gemini-nano-banana-3`）で 6 種・計 7 回の実 API 送信と `check --job --restore`・`unpack`・`fx-shot/0.4` 接続を単発計測した（[効果の記録](evaluations.md) `eval.external_image.nb3_trial.2026-12-10`）。
- 2026-12-12 に、リポジトリ外の長尺 MV 1 作品（4:40・80 カット）の制作で、`mv handoff run` + `scripts/image_gemini.py`（`kind: "generate"`、複数設定画参照、16:9・2K・`thinking_level: "high"`）を 38 パケット・39 実行（`--force` による `history/run_NNN/` 退避 1 回を含む）実 API へ投入し、38/38 パケットが `ok`（失敗 0）で 2K PNG を返却した。所要時間は最小 34.2 秒・中央値 61.5 秒・最大 102.5 秒、総トークン数は最小 8,290・中央値 12,339・最大 16,304（[効果の記録](evaluations.md) `eval.external_image.nb3_full_mv.2026-12-12`、運用レシピは [docs/recipes/external-video-nb3-gemini.md](recipes/external-video-nb3-gemini.md)）。この実制作確認は `kind: "generate"` の範囲に限り、`edit`・`layers`・`upscale`・`take`・`check --job`・Batch API の長尺通し確認は含まない。
- 2026-11-17 に、リポジトリ外の 2 作目の VRM のダンスの台本（表情の差分の絵を検査して範囲の外を戻す台本。OpenCV）と、届いた 2 枚（微笑み・閉じ目。
  1254 画素）で比べた（実測）。範囲の外と中の数（差が 8 を超える画素、差の最大と平均、箱）が台本と同じ。戻した絵は、台本をかけ直したものとも、
  制作で使った絵とも画素まで同じ。2 枚とも `pass`（範囲の外の差の最大は 1 と 0）。

## 限界

- 位置合わせはしない（届いた絵が元の絵と同じ構図で描かれている前提）。範囲の外の差が出たら、ずれか描き足しかは絵で見る。
- 絵の中身（頼んだ表情になっているか、線の太さなど）は判定しない。
- 8 ビットの RGB だけ（16 ビットの PNG・アルファは見ない）。
