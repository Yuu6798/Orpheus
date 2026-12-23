# JSON の形式の一覧と移し方

Orpheus が読み書きする JSON は、中身の形式と版を自分で名乗る。どんな形式があり、どこが書いてどこが読むかは `orpheus formats` で引く。
版の付いた形式を新しく書いて、登録し忘れるとテストが落ちる。

```sh
uv run orpheus formats                          # 一覧（名前・版・名乗る欄・使われ方・互換の扱い・JSON Schema の有無）
uv run orpheus formats fx-shot                  # 1 つの形式の、書く所・読む所・JSON Schema の場所
uv run orpheus formats story-board --schema     # JSON Schema そのもの
uv run orpheus formats --key schema             # 名乗る欄で絞る
uv run orpheus formats --check                  # 登録簿とソースを突き合わせる（ソース一式だけ。数秒かかる）
```

正典は `src/orpheus_catalog/formats.json`。人が書くのは使われ方（`role`）・説明・注意だけで、版・欄・書く所・読む所・JSON Schema の場所は
ソースから拾う。

## 名乗る欄

| 欄 | 使う所 |
|---|---|
| `schema_version` | 標準。新しい形式はこれを使う |
| `schema` | 絵コンテ（`story-*`）と、退避・振付の一部 |
| `format` | 作業データの退避（`orpheus-archive` など）と曲の履歴 |
| なし | `gate.json`・`cuts.json` など。渡す場所かファイル名で決まる。一覧の `unversioned` にある |

古い欄のファイルも読めるままにする。3 つの欄を読む共通の口は `mv_pipeline.format_id`。2 つの欄が別の形式を名乗るファイルは止める。
今は、絵コンテを読む所が `schema` と `schema_version` のどちらでも受け取る。退避の索引は SHA-256 で一式と結び付いているので、欄を変えない。

## 今の版の写しを作る（`mv formats`）

```sh
uv run mv formats identify P/spec.json P/board.json      # 名乗る形式と、移せるかどうか
uv run mv formats migrate P/spec.json --out P/spec-new.json
```

- 元のファイルは書き換えない。出力先が既にあれば止める。
- `fx-shot`・`fx-timeline`・`dance-shot` は、古い版を今の版へ移す。実際の読み込みを元と写しの両方に通し、読んだ後の値が 1 つでも変わるなら、
  その欄を示して止める。設定の中の相対パスが切れないよう、同じフォルダーへ書く。
- 絵コンテの記録は、`schema` を `schema_version` にそろえて封（`digest`）をし直す。
- 写しで失われるもの・変わるものは `not_round_trippable` に出る。絵コンテなら、元の `digest` を指す親や差分とは結び付かなくなる。
- 次のものは移さず、理由を出して止める。実行の記録と SHA-256 で結び付いた記録（書き換えると証拠でなくなる）、
  `terpsichore-job`（版を上げると動きが変わる）、版の無い設定、知らない版。

`dance-shot/0.1` の合成例では、元と写しの動画がバイト単位で同じだった（2026-12-23）。実制作の古い設定では、まだ試していない。

## 互換の約束

`orpheus formats` の `compatibility` は、読む側の今の扱いを示す。

| 値 | 意味 |
|---|---|
| `reads-older` | 一覧にある古い版も読む |
| `exact` | その版だけを読む。違う版は止める |
| `unread` | Orpheus の中に読む側が無い。人か外部の道具が読む報告など |

形式を変えるときの決まり:

1. 書いていない項目の意味を変えるとき、必須の項目を足すとき、項目を消すときは版を上げる。省ける項目を足し、省いた結果が前と同じなら上げなくてよい。
2. 人が渡す設定（`role` が `input`）の版を上げたら、同じ変更で古い版を読めるようにするか、`mv formats migrate` の変換を足す。
3. 変換は、元と写しを実際に読んだ値で比べるテストを付ける。戻せない欄は報告に出す。
4. 実行の記録は、書いた時の版のまま残す。新しい版の記録が要るなら、流し直す。

ここに書いたのは形式の扱いだけで、ある操作を安定契約にしたという意味ではない（[昇格の準備状況](maturity.md#昇格の準備状況を確かめる)）。

## JSON Schema

人が渡す設定の多くと、道具の間の主な受け渡しにある。契約（`contracts/`）の外の JSON Schema は、使う道具の隣に置く。
JSON Schema で分かるのは形だけで、曲・設定資料・素材との食い違いや、SHA-256 の照合は、それぞれの命令が見る。
`story-board`・`orpheus-workflow`・`orpheus-fx-evidence` は、壊した入力を JSON Schema と実際の検証の両方に通し、答えが一致することをテストしている。

## 新しい形式を足す

1. 名前を `名前/版`（例 `fx-mix/0.1`）とし、`schema_version` に書く。
2. `src/orpheus_catalog/formats.json` の `formats` に、`name`・`role`・`summary` だけの行を足す。
3. `ORPHEUS_UPDATE_GOLDEN=1` を付けて `uv run pytest tests/test_formats.py` を流すと、残りの欄が埋まる。
4. 人が渡す設定なら、JSON Schema も同じ変更で足す。
