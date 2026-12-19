# 保護枠と明るさから字幕の初期位置を選ぶ

[歌詞付き MV の下書き](lyric-mv-draft.md)で、原画に保護枠や透過部分があるときに使えます。

```sh
uv run --no-sync mv fx draft MATERIAL CHOICES --sheet-only --placement-pages --auto-place --brief
uv run --no-sync mv fx draft MATERIAL VIDEO --layout CHOICES/auto-layout.json --review --brief
```

明示されていない行だけを対象にする実験的な機能です。`--layout` の保護枠・位置と `--place-lines` を維持します。
初期案は `auto-layout.json` に残ります。確認後、行ごとの位置を直接編集したり、次の試写で `--place-lines` を指定したりできます。
`--compare-layouts` は別の実行で使います。

- 比較シートと同じ下・上・右縦・左縦について、実際の書体・字幕の移動範囲と、表示中の全カットにある保護枠・透過画像の前景（アルファ非ゼロ）の重なりを測ります。パン・ズームによる通過範囲とクロスフェード中の前の絵も含みます。保護枠全体を通過範囲に広げるため、実際より広めに保護することがあります。
- 文字の塗りと背景の平均相対輝度から [W3C のコントラスト比](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html)を求めます。動く区間の先頭・中央・末尾、静止区間の先頭を調べ、重なりがなく、全サンプルで `--min-contrast`（既定 4.5、範囲 1〜21）を満たす候補だけを使います。条件を満たす組合せの中で行間の位置変更が少ないものを優先します。画面全体の見やすさや規格適合は判定しません。
- `placement.json` に行ごとの `samples`（コマ番号）、`max_overlap`（字幕矩形に対する重なり面積の最大比）、`swept_overlap`（前景の通過）、`min_contrast`（最小比）、候補と理由が残ります。`selected` は初期選択、`manual` は指定を保持、`review` は要確認です。要約の `auto_placement.review_ids` と `--brief` に要確認の行 ID を先頭36件まで表示します。`--sheet-only --placement-pages --show-lines 行ID …` で抜粋できます。
- 不透明な原画に枠がない場合、透明なだけで前景がない場合、条件に合う候補がない場合は従来の配置を保ちます。保護枠に重なる場合もあるため `review` と警告を確認してください。顔の自動検出は行いません。原画単位の枠を [story の台本](../story.md#演出と配役の指定) に登録しておくと、同じ原画を使うカットに引き継げます。
