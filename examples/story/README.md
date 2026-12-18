# 絵コンテを確認し、別案を作る

リポジトリ直下で、`analysis` と `fx` を使います。ほかの追加機能を併用中なら、最初の行にその `--extra` も指定します。以下は合成した8秒の作例です。保存先は毎回新しいフォルダーにします。いずれも実験用で、既存作品への反映や外部サービスへの送信は行いません。

```sh
uv sync --locked --extra analysis --extra fx
uv run --no-sync python examples/story/run.py projects/light --adaptive
uv run --no-sync mv story check projects/light/ledger projects/light/adaptive/board --brief
uv run --no-sync mv fx draft projects/light/material projects/light/sheet --sheet-only --brief
```

- `projects/light/board/index.html` で元の絵コンテ、`projects/light/adaptive/index.html` で同じカット数の別案を比較できます。カット数も変えて比べるには [標準・余韻・律動の 3 案を試す](../../README.md#絵コンテを比べる) を参照してください。
- `check` の `errors` は矛盾、`unknown` は確認が必要な項目の数です。未採用のカットがあると `ready` は `false` です。時期や人物の特徴は、台帳に登録した情報をもとに照合します。
- 作例の `material` には元の絵コンテから作った仮のカット表や歌詞、音声、画像があります。`adaptive/board` の内容で試写する場合は、そちらを `mv story draft` に渡し別の場所へ出力します。
- 旧設定の動作は維持しています。曲の構造・場面配分、演出指定、台帳、部分修正については [mv story の手順](../../docs/story.md) を参照してください。Mondo との照合は任意です。[接続の手順](MONDO.md)もあります。

## 切替を強調する拍を変える

```sh
uv run --no-sync python examples/story/cut_beat.py projects/light/ledger projects/light/adaptive/board projects/light-beat --beat 2
uv run --no-sync python examples/story/cut_beat.py projects/light/ledger projects/light/adaptive/board projects/light-bars --bar-at 2 --bar-at 4
```

`--beat` には拍番号を1から指定します。1なら元のままです。音楽の時計や小節頭を動かさず、映像の切替候補に対する加点だけを変えます。`--bar-at` は既知の小節頭を秒で指定する別の方法です。拍の記録が必要です。指定した各時刻に最も近い拍が80ミリ秒以内かつ周囲の拍間隔の20％以内にあり、それぞれ異なる拍で同じ拍番号になる場合だけ受け付けます。`review.json` で変更の有無を確認できます。

## 指定済みの中間画を補う

```sh
uv run --no-sync python examples/story/sequence.py LEDGER BOARD PANEL FIRST LAST OUT --same-count
```

上は書式例です。`LEDGER` は台帳、`BOARD` は音楽を含む元の絵コンテ、`PANEL` はパネルID、`FIRST` と `LAST` は直接切り替わる前後の原画ID、`OUT` は新規の出力先です。上の8秒の例には中間画がないため、別途パネルの素材一覧で前後の間に原画を指定し、最後の絵の開始を固定した計画を用意します。

`--same-count` で総数を保つ場合、同じ静止画が続く区間から安全にまとめられる切替を探します。動きや効果が変わる統合を明示して許す場合だけ `--allow-motion` を併用します。総数を増やせるなら両指定を省きます。順序の曖昧さ、保護したカットとの衝突、尺不足などで安全な提案ができないときは停止します。

いずれも元の絵コンテは保持します。新しい `board.json` と `check.json` を参照し、指定や未確認の原画を点検してください。変更時の `delta.json` は差分です。画面の見え方や採否は制作者が確認します。
