# 外部動画生成アダプタ（Gemini Omni 1.2 Flash、`scripts/video_gemini_omni.py`）

Orpheus 本体はネットワークを呼ばない。`scripts/video_gemini_omni.py` は、利用者が `--allow-send` を明示したときのみ Gemini Interactions API（v1beta、`gemini-omni-1.2-flash`）へ静止画と指示文を送信し、1080p / 720p の MP4 クリップを保存する標準ライブラリ単体の補助スクリプト。

- **成熟度**: 外部補助スクリプト（モック HTTP・実ローカル 3xx 転送拒否の単体テスト済み。実 API 送信の接続確認は利用者側の鍵と環境で行う）。
- **セキュリティ・安全設計**（`scripts/image_gemini.py` と共通）:
  - API キーは環境変数 `GEMINI_API_KEY` のみから読む（ログ・JSON・引数へ書かない）。
  - 鍵付き通信先を `https://generativelanguage.googleapis.com`（ポート 443）のみに固定し、`@` / `\` を含む URL・許可外ホストの `uri`・3xx 転送をすべて拒否する。
  - `--dry-run` は一切送信せずにペイロード構成だけを確認できる。送信には `--allow-send` が必須。
  - HTTP 402（残高不足）および日次レート上限（RPD 超過）は致命エラーとしてリトライせず即停止する。バッチ投入（`--manifest`）時も致命エラー検知で残りの投入を打ち切る。
  - サーバーが一時的な 5xx または日次上限以外の 429 を返したときは同じ処理を再試行する。生成要求の通信が途切れ受け付けの有無が分からないときは自動再送しない。動画の取得だけが失敗した場合は同じ URI から再取得し、応答の解析や保存の失敗でも生成は繰り返さない。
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

- 出力先に `<id>.mp4` が既にあるジョブは既定でスキップする（上書きは `--force`）。
- 同じ出力先を二重に生成しないよう、各 `id` は重複しないファイル名にする。ディレクトリは `--out-dir` で指定する。
- 並列数は 1〜4 に制限（既定 2）、投入間に `--stagger-s` 秒（既定 6.0 秒）の間隔を空ける。
- `end_image` を指定すると始点・終点 2 枚参照のトランジション生成にも対応する。
