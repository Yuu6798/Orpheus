# 保護枠と明るさから字幕の初期位置を選ぶ

[歌詞付き MV の下書き](lyric-mv-draft.md)で、原画に保護枠や透過部分があるときに使えます。

```sh
uv run --no-sync mv fx draft MATERIAL CHOICES --sheet-only --placement-pages --auto-place --brief
uv run --no-sync mv fx draft MATERIAL VIDEO --layout CHOICES/auto-layout.json --review --brief
```

表示位置が未指定の行だけを対象にします。[実曲3曲の確認](../production-checks.md#字幕配置と試写)では、保護枠との重なりを調べ、候補が足りない行は絵や時刻を見直しました。`--layout` の保護枠・位置と `--place-lines` を維持します。
初期案は `auto-layout.json` に残ります。確認後、行ごとの位置を直接編集したり、次の試写で `--place-lines` を指定したりできます。
`--compare-layouts` は別の実行で使います。

- 比較シートと同じ下・上・右縦・左縦について、実際の書体・字幕の移動範囲と、表示中の全カットにある保護枠・透過画像の前景（アルファ非ゼロ）の重なりを測ります。パン・ズームによる通過範囲とクロスフェード中の前の絵も含みます。保護枠全体を通過範囲に広げるため、実際より広めに保護することがあります。
- 文字の塗りと背景の平均相対輝度から [W3C のコントラスト比](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html)を求めます。動く区間の先頭・中央・末尾、静止区間の先頭を調べ、重なりがなく、全サンプルで `--min-contrast`（既定 4.5、範囲 1〜21）を満たす候補だけを使います。各行で採用できる候補の中から、行間で上下や読み方向が変わる回数を最小にします。たとえば上中央と左上は同じ上段として扱い、同点なら左右の位置もそろう組合せを優先します。画面全体の見やすさや規格適合は判定しません。
- `placement.json` に行ごとの `samples`（コマ番号）、`max_overlap`（字幕矩形に対する重なり面積の最大比）、`swept_overlap`（前景の通過）、`min_contrast`（最小比）、候補と理由が残ります。`selected` は初期選択、`manual` は指定を保持、`review` は要確認です。要約の `auto_placement.review_ids` と `--brief` に要確認の行 ID を先頭36件まで表示します。`--sheet-only --placement-pages --show-lines 行ID …` で抜粋できます。
- 不透明な原画に枠がない場合、`--auto-place` は手元の OpenCV だけで人物・顔らしい範囲を自動推定し、`source_avoid` の候補にします。`placement.json` の `estimated_source_avoid` に `kind: automatic_estimate` と `confirmed: false` を残します。これは人の確認前の推定で、手で描いた枠とは区別します。推定できない不透明な原画、透明なだけで前景がない場合、条件に合う候補がない場合は従来の配置を保ちます。保護枠に重なる場合もあるため `review` と警告を確認してください。原画単位の枠を [story の台本](../story.md#演出と配役の指定) に登録しておくと、同じ原画を使うカットに引き継げます。

### 保存した保護枠を使い直す

`auto-layout.json` には、未確認の枠があるときだけ `estimated_source_avoid` が付きます。`--layout` で読み直すと、同じカットの `source_avoid` に同じ座標が残っている枠について、未確認の警告が再び出ます。別の場所にコピーしても `placement.json` は不要です。

手で追加した枠と推定枠が混在するカットは `draft.evidence.json` の `source_avoid_origin` が `mixed` になります。枠を描き直すと、古い座標の推定情報は新しい枠には付きません。確認のうえ元の座標をそのまま使う場合は、`source_avoid` の座標を残し、`estimated_source_avoid` から該当するカットの記録を削除します。推定情報のない従来の配置ファイルは引き続き入力指定として扱います。

## 画面の形や明るさに合わせて候補を増やす

```sh
uv run --no-sync mv fx draft MATERIAL CHOICES --sheet-only --placement-pages --auto-place --caption-rescue fit-panel --brief
uv run --no-sync mv fx draft MATERIAL VIDEO --layout CHOICES/auto-layout.json --review --brief
```

まず通常の4方向を試し、条件を満たす場所がない行だけに追加候補を使います。`--caption-rescue` は `--auto-place` と一緒に使います。`mv story prepare` と `mv story compile` でも同じ指定ができます。いずれも歌詞、表示時刻、手動の配置を保ちます。

| 指定 | 追加する候補 |
| --- | --- |
| `fit` | 横書きの四隅に加え、縦長画面では小さめの文字と移動幅、横長・正方形では2段組みを試す。縦長・正方形では左右に分けた縦書きも使える。 |
| `panel` | 四隅も含む通常サイズの候補で、輝度だけが問題なら字幕の移動範囲に暗い帯を敷く。 |
| `fit-panel` | 両方を許可する。縦長画面では小さめの文字も試してから帯を検討する。横長・正方形では通常の配置に帯を加えても収まらない行だけ、字組みを変える。 |

- 縦長画面の小さめの文字は、最小の実高を画面幅の8%（`chorus` は12%）にします。通常は画面の高さが基準です。横書きの折り返しでは空白を優先し、行頭の小さいかなや長音符をできるだけ避けます。空白で2句に分かれるときは、右に先の句、左に次の句を同時に縦書きする `top-pair` と `bottom-pair` も候補になります。左右は個別に測り、中央の空間を保ちます。
- 横長・正方形で、改行のない1行が空白で2句に分かれる場合は、空白で折り返し、縁を含む幅を画面の3分の1以内に抑えた横書き2段（`third`）を試します。通常の字高、余白、動きを保ちます。横幅は各段で最大20％まで詰めます。正方形ではこれも収まらない場合に限り、同じ字高で左右二列を試します。
- 縦長・正方形でほかの候補がすべて外れ、改行のない1行が空白で3句に分かれるときは、左右に振り分けた縦書きも試します。`top-pair` と `bottom-pair` は先の2句を右側に、`top-pair-left` と `bottom-pair-left` は後の2句を左側に置きます。読む順はどちらも右から左です。列の透明な余白だけを詰め、文字は縮めません。
- 暗い帯も保護範囲を避けます。元の画素値の20%に12を加えて表示します。`min_contrast` は帯を敷く前の値です。帯を使う場合は白い背景と最も暗い文字色から求めた `panel_contrast_floor` でしきい値を確認します。縁取り・出入りの半透明部分や圧縮後の全画素に対する保証はありません。
- `auto-layout.json` の `line_placements` に位置、必要な行だけ `line_styles` に `portrait`、`third`、`panel`、`portrait-panel`、`third-panel` のいずれかが入ります。両者を一緒に残すと再現できます。左右分割には縦長または正方形の画面と `portrait` 系の指定が必要です。行全体に四隅または左右分割を選んだ場合、その行を含む比較ページには選択結果を示す5列目が付きます。
- `review` の行は `placement.json` で `missing` と各候補の `review_at` を調べます。`overlap` と `contrast` は問題が大きいサンプルのカットとコマ（0始まり）、`sweep` は前景の通過範囲に入ったカットと原画です。左右分割では `columns` に左側・右側の順に記録します。通常サイズの横書きが収まらない場合に限り、試写用の代替位置が `preview` に残ることがあります。`review` のままなので必ず見直します。どの文字組みでも描けない場合は歌詞を分けてください。

**保護範囲を作るときは**、人物に加えて、残したい題字や発光文字も含めます。題字が途中で消えるなら、その時刻でカットを区切り、題字のない絵に切り替えます。自動推定は肌色や中央の輪郭の塊を使う機械的な候補で、顔の確定や装飾の認識ではありません。

## 連続する歌詞の暗帯を揃える

暗い帯が1行だけ現れるのを避けたいときに使います。`--auto-place` と `--caption-rescue panel` または `fit-panel` を指定したうえで、次のどちらかを選びます。`mv story prepare` と `mv story compile` でも同じ指定ができます。

| 指定 | まとめる条件 |
| --- | --- |
| `--panel-section` | 歌詞の `section` が同じ名前で連続する行。空欄や名前のない行は除く |
| `--panel-gap-s 1.5` | 前の字幕の終了から次の字幕の開始までの空きが、表示コマに換算して1.5秒以内の行。名前のない行同士も対象。0なら空白コマがない行のみ |

```sh
uv run --no-sync mv fx draft MATERIAL GROUPED --sheet-only --placement-pages --auto-place --caption-rescue fit-panel --panel-gap-s 1.5 --brief
uv run --no-sync mv fx draft MATERIAL VIDEO --layout GROUPED/auto-layout.json --review --brief
```

同じ組で1行でも帯が必要なら、ほかの行にも帯を敷きます。楽節名の変化、手動の指定、要確認行、帯を敷いたときのコントラスト下限が不足する行で区切ります。位置や改行、2段組み、文字の大きさは変えません。行の隙間には帯を描きません。指定がなければ従来どおり行ごとに決めます。

`placement.json` の `panel_grouping` で統一した組数 `groups` と追加行数 `added` を確認できます。追加した行の `panel_from` は帯が必要だった最初の行 ID、`panel_skip` は楽節名なしやコントラスト不足で対象外にした理由です。空きの上限を広げると長い区間がつながります。[33行の実曲での比較](../evaluations.md#字幕と振付と時刻の受け渡し)では、帯を増やす量と、切り替えを減らす効果に差がありました。

| まとめ方 | 帯付きの行 | 曲全体で帯の有無が変わった回数 |
| --- | ---: | ---: |
| 指定なし | 12 | 7 |
| `--panel-section`（推定した区間名を仮に入力） | 13 | 6 |
| `--panel-gap-s 1.5` | 25 | 2 |
| `--panel-gap-s 2` | 33 | 0 |

楽節単位で揃えると、この例では帯を1行追加して同じ楽節内の切り替えがなくなりました。曲全体で帯の出入りを減らしたければ、空き時間を少しずつ広げて比較します。
