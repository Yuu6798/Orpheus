# 外部 API の予算・台帳・再試行（`scripts/external_api.py`）

`scripts/image_gemini.py`・`scripts/image_gemini_batch.py`・`scripts/video_gemini_omni.py` が共通で使う、課金を伴う送信の決まり。
自分では通信しない。標準ライブラリだけで動く。成熟度は実験的（偽の応答と、同時に動く 4 プロセスの台帳で確認。実 API は未確認）。

## 上限と台帳

```sh
uv run python scripts/video_gemini_omni.py --manifest jobs.json --out-dir clips --allow-send \
  --ledger ../ledgers/film.sqlite --budget film --max-calls 40 --max-tokens 400000
uv run python scripts/external_api.py --ledger ../ledgers/film.sqlite --budget film     # 累計を表示（送信しない）
```

- 上限（`--max-calls`・`--max-tokens`・`--max-cost`）に達する送信は、**送る前に**止まる。複数の依頼をまとめて投入するときは、残りも止まる。
- `--ledger`（環境変数 `ORPHEUS_API_LEDGER` でもよい）を渡すと、累計を SQLite の 1 ファイルに残し、上限を累計で見る。渡さなければ、その 1 回の
  実行の中だけで数える。`--budget` で、同じ台帳の中の累計を作品などの単位に分ける。台帳はリポジトリの外か `projects/` に置く（ほかは断る）。
- 送る前に 1 件を予約してから送るので、複数のプロセスが同じ台帳を使っても上限を越えない。
- 数えるもの: 受け付けられた送信と、受け付けられたか分からない送信。断られた送信（4xx・503）は数えない。
- トークン数は応答の `usage` の値。まだ分からない送信には、同じモデルの過去の最大を当てる（初めてのモデルでは 0。最初の 1 回は、
  トークンと費用の上限で止められない）。予約の時点の見込みなので、応答を待つ間の実際の値が上限を少し越えることはある。
- 台帳には、時刻・道具・モデル・依頼の sha256・回数・トークン数・動画の秒数だけを書く。指示文・鍵・画像・ファイル名は書かない。

## 費用（単価は利用者が渡す）

Orpheus は料金を持たず、推定もしない。`--max-cost` には、利用者が送信先の料金表を見て作った単価表が要る。

```json
{"currency": "通貨の名前", "models": {"モデル名": {"per_million_input_tokens": 0, "per_million_output_tokens": 0}}}
```

使える項目は `per_call`・`per_million_input_tokens`・`per_million_output_tokens`（思考を含む）・`per_output_second`。
単価表に無いモデルは、`--max-cost` を付けると送らない。結果は単価表と `usage` の掛け算で、請求額そのものではない。

## 送り直しの決まり

| 起きたこと | 生成（課金あり） | 状態の確認・取得 |
| --- | --- | --- |
| 429・503 | 待って送り直す | 待って送り直す |
| 408・500・502・504 | **送り直さない**（裏で生成が進んでいる恐れ） | 待って送り直す |
| 接続できない（拒否・名前解決の失敗） | 待って送り直す | 待って送り直す |
| 送った後に通信が切れた | **送り直さない** | 待って送り直す |
| 400・402・403・404、1 日の上限 | 送り直さない | 送り直さない |

- 待ちは 2 秒から倍に増え、最大 60 秒（最大 25% のずれを足す）。サーバーの `Retry-After` と `retryDelay` より早くは送らない。300 秒より長く待てと
  言われたら、送り直さずに終わる。回数は `--retries`（既定 2）。
- 生成を送る前に「送信中」の控えを書く（画像は束の `pending.json`、動画は `<out>.job.json`、Batch は `--state` のファイル）。
  受け付け番号が返った依頼は、もう一度実行すると送り直さずに続きを待つ。受け付けられたか分からない依頼は、`--force` を付けるまで送らない。
  先に送信先の履歴で、受け付けられていないことを確かめる。
