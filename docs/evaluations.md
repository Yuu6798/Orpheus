# 効果の記録（道具を使うと何が変わったか）

Orpheus を使うと、作業の重さや出来がどう変わったかを測った記録。
正典は [`src/orpheus_catalog/evaluations.json`](../src/orpheus_catalog/evaluations.json)。読むときは `uv run orpheus evaluations`（道具で絞るなら `--target ID`）。
`uv run orpheus show ID` にも、その道具を対象にした記録が出る。

PR の本文だけに書いた結果は、資料を読んで動くエージェントには見えない（2026-11-28 の比較は、2026-12-01 まで PR の本文にしか無く、ロードマップには「未測定」と残っていた）。

## 記録の一覧

| id | 日付 | 何を比べたか | 結果の要点 | 対象 |
|---|---|---|---|---|
| `eval.one_image.with_without.2026-11-28` | 2026-11-28 | 一枚の画像から短い動画を作る依頼で、Orpheus を使う側と使わない側 | トークン 0.65 倍・時間 0.25 倍・ツール呼び出し 0.44 倍（3 組の平均）。判定役は 3 組とも Orpheus を使った側を選んだ | `workflow.one_image`・`mv.fx.quick` |

## まだ測っていないこと

- MV 本編・Shorts・3D の道筋での、Orpheus を使う側と使わない側の比較
- 検品（`mv inspect`）の見落とし率（人が時刻付きで指摘した傷のうち、検品が先に拾えていた割合）
- 手戻り 1 回あたりの重さ（時間・トークン）

## 測り方（2026-11-28 の比較を型にする）

1. 問い・比べ方・合格の条件を、試す前に書いて固める。
2. 同じ依頼文・同じモデルで、Orpheus を使う側と使わない側を同時に走らせる。組は 3 回以上。
3. 素材は、道具の調整に使っていないものにする。
4. 出来を比べるときは、作り手を伏せ、組ごとに A・B を入れ替える。
5. トークン・時間・ツール呼び出し・不具合を測り、平均だけでなく組ごとの値も残す。
6. 限界（素材の数、判定役が何を見たか）と、測っていないことを書く。

## 記録のしかた

- `evaluations.json` に 1 件足し、上の表に 1 行足す。表の「結果の要点」は `headline` と同じ文にする（テストが照らし合わせる）。
- `targets` には、カタログの ID（`mv.`・`model3d.`・`workflow.` で始まる）か、この CLI のコマンド（`orpheus.docs` など）を書く。`uv run orpheus show ID` と `uv run orpheus evaluations --target ID` に出る。
- `kind` は、エージェントを走らせて比べたものが `paired_agent_run`、走らせずに数えた代理の指標が `static_proxy`。
- `uv run orpheus validate` と `uv run pytest tests/test_evaluations.py` を通す。
- 作品名・素材・費用・個人のパスは書かない（[AGENTS.md](../AGENTS.md)）。
- 推定と実測を分ける。エージェントを走らせずに数えた代理の指標（読む字数など）は、そうと書く。
