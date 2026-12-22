# 外部動画生成アダプタ（Gemini Omni 1.2 Flash、`scripts/video_gemini_omni.py`）

Orpheus 本体はネットワークを呼ばない。`scripts/video_gemini_omni.py` は、利用者が `--allow-send` を明示したときのみ Gemini Interactions API（v1beta、`gemini-omni-1.2-flash`）へ静止画と指示文を送信し、1080p / 720p の MP4 クリップを保存する、標準ライブラリだけの補助スクリプト。

- **成熟度**: 外部補助スクリプト（モック HTTP・実ローカル 3xx 転送拒否の単体テスト済み。設定の範囲と非同期の手順は 2026-12 の公式文書に合わせた。実 API 送信の接続確認は利用者側の鍵と環境で行う）。
- **セキュリティ・安全設計**（`scripts/image_gemini.py` と共通）:
  - API キーは環境変数 `GEMINI_API_KEY` のみから読む（ログ・JSON・引数へ書かない）。
  - 鍵付き通信先を `https://generativelanguage.googleapis.com`（ポート 443）のみに固定し、`@` / `\` を含む URL・許可外ホストの `uri`・3xx 転送をすべて拒否する。
  - `--dry-run` は一切送信せずにペイロード構成だけを確認できる。送信には `--allow-send` が必須。
  - HTTP 402（残高不足）および日次レート上限（RPD 超過）は致命エラーとしてリトライせず即停止する。バッチ投入（`--manifest`）時も致命エラー検知で残りの投入を打ち切る。
  - 生成要求の送り直しは、受け付け前に断られたと分かる 429・503 と、接続できなかったときだけ。500 や、送った後の通信の途切れでは送り直さない（二重の課金を避ける）。`Retry-After` を守る。上限と累計の台帳は [外部 API の予算・台帳・再試行](external-api.md)。
  - 動画の取得だけが失敗した場合は、同じコマンドをもう一度実行すると、生成を繰り返さずに続きを取る。
  - 並列処理で致命エラーを検知すると、送信待ち・再試行待ちの生成要求を止める。すでに送った要求の取り消しはできない。受け付け済みの動画の取得は続ける。
  - 既定は `store: false`。MP4 は一時ファイル経由の原子的置換で保存し、`<out>.result.json`（`video-job-result/0.1`）に経過秒・SHA-256・バイト数・トークン数（`usage`）を残す（料金は記録しない）。

## 使い方

```sh
# 1. 無送信でペイロード構成だけ確認
uv run python scripts/video_gemini_omni.py --image projects/work/start.png --prompt "Locked camera, subtle wind." --out projects/work/clip01.mp4 --duration 5s --dry-run

# 2. 明示許可を付けて実送信（入力画像を 1080p JPEG に縮小送信）
uv run python scripts/video_gemini_omni.py --image projects/work/start.png --prompt "Locked camera, subtle wind." --out projects/work/clip01.mp4 --duration 5s --resize-1080p --allow-send

# 3. 生成直後に 8 コマ QA シートを作成して目視確認
uv run mv sheet projects/work/clip01.mp4 --out projects/work/clip01_qa8.jpg --count 8 --brief
```

- 設定の範囲（公式文書）: 尺は 3〜15 秒の整数（始点と終点の 2 枚を渡すときは 10 秒まで）、縦横比は 16:9 / 9:16、解像度は 360p / 720p / 1080p / 4k。
  `--reference`（6 枚まで）は見た目の参照で、始点・終点の画像とは併用しない。範囲の外は送る前に止まる。
- `--resize-1080p` は、横の絵を 1920×1080、縦の絵を 1080×1920 の枠に収める。
- `--delivery uri`（既定）は、公式文書では履歴の保存（`--store`）が要るとされている。HTTP 400 で断られたら `--store` か `--delivery inline` を選ぶ。

## 既にある動画の扱い

依頼の指紋（モデル・指示文・入力画像の中身・出力設定・縮小の有無）を `<out>.result.json` に残し、次に同じ出力先で実行したときに比べる。
ファイルがあるだけでは使わず、変わっていても勝手には作り直さない。

| 出力先の状態 | 既定 | 選べる指定 |
| --- | --- | --- |
| 同じ依頼の動画 | 送らずに使う（`skipped_existing`） | `--force` で作り直す |
| 依頼が変わった | 理由を出して止まる（`changed_existing`、終了コード 1） | `--regenerate-changed` か `--force` |
| 記録が無い・後から中身が変わった | 理由を出して止まる（`unverified_existing`、終了コード 1） | `--adopt-existing`（今の依頼の動画として記録。送信なし）か `--force` |

作り直しに成功したら、前の動画と記録は `history/` へ移す。失敗したら、前の動画をそのまま残す。
指紋を残す前の版で作った動画は、指示文を比べられないので「記録が無い」と同じ扱いになる。`--dry-run` は、送らずに照合の結果（`existing`）も出す。

## 時間のかかる生成と再開

```sh
uv run python scripts/video_gemini_omni.py --prompt "..." --out clip.mp4 --store --background --no-wait --allow-send   # 受け付けだけ
uv run python scripts/video_gemini_omni.py --prompt "..." --out clip.mp4 --store --background --allow-send             # 続きを待って保存
```

- `--background` はサーバーの裏で動かし、受け付け番号で終わりを待つ（公式仕様で `--store` が要る）。待つ上限は `--poll-timeout`（既定 1800 秒）。
  時間切れは `pending`（終了コード 1）で、同じコマンドで続きを待てる。
- 途中の状態は `<out>.job.json` に残る。受け付けられたか分からないまま通信が切れた依頼は `uncertain` で止まり、`--force` を付けるまで送らない。

## 束から使う（`mv handoff run`）

`video-job/0.1` の束のアダプタとしても動く。書き方は [handoff](handoff.md#4-動画の依頼の束video-job)。アダプタの設定の `argv` には
`--allow-send` も書く（無ければ、このスクリプトは送らずに止まる）。送ってよいかは、`sends_data: true` の設定に対する `mv handoff run --allow-send` で
その都度決める。`--dry-run`・上限の引数（`--max-calls` など）は、束の形でも同じに効く。`--force`・`--prompt` など、束で使わない引数は断る。

```json
{"tool": "gemini-omni", "version": "1.2-flash", "sends_data": true, "timeout_s": 1800,
 "argv": ["/absolute/path/to/python", "/absolute/path/to/Orpheus/scripts/video_gemini_omni.py", "--allow-send",
          "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"]}
```

## マニフェスト並列投入（`--manifest`）

```json
[
  {
    "id": "V01_action",
    "image": "start01.png",
    "duration": "5s",
    "prompt": "Locked camera. ..."
  }
]
```

```sh
uv run python scripts/video_gemini_omni.py --manifest projects/work/jobs.json --out-dir projects/work/clips --workers 2 --stagger-s 6 --resize-1080p --allow-send
```

- 出力先に `<id>.mp4` が既にあるジョブは、上の表のとおり 1 件ずつ照合する。送らないジョブは投入の間隔を待たない。
- 同じ出力先を二重に生成しないよう、各 `id` は重複しないファイル名にする。ディレクトリは `--out-dir` で指定する。
- 並列数は 1〜4 に制限（既定 2）、投入間に `--stagger-s` 秒（既定 6.0 秒）の間隔を空ける。
- `end_image` で終点の画像、`references` で参照画像の配列を指定できる。
