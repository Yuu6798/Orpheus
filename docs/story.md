# 世界観と演出から絵コンテを作る（`mv story`）

[実曲3曲で確認したローカル機能](production-checks.md#原典の改訂と再使用)です。作品ごとの作業フォルダーと、複数作品にまたがる世界の台帳を分けます。演出の原文、台帳の版、曲の解析記録を絵コンテに残し、画像・カメラ・テイクをショット単位で直せます。利用に外部サービスやAPIキーは要りません。

## 8秒の合成例を試す

リポジトリ直下で実行します。出力先には存在しないフォルダーを指定してください。`uv sync` はこの作業用環境を同期します。ほかの extra を併用中ならそれも指定します。

```sh
uv sync --locked --extra analysis --extra fx
uv run --no-sync python examples/story/run.py projects/light
uv run --no-sync mv story check projects/light/ledger projects/light/board
uv run --no-sync mv fx draft projects/light/material projects/light/sheet --sheet-only --brief
```

`projects/light/board/index.html` をブラウザーで開くと、消灯、1秒の静止、点灯の順で確認できます。合成した原画・音・台本・台帳・下書き用素材も同じフォルダーに残ります。次の例では合図の前に点灯した原画を選び、変更版の `bad/check.json` に時期と点灯状態の矛盾が出て終了コード1になります。

```sh
uv run --no-sync mv story revise projects/light/ledger projects/light/board projects/light/wrong.json projects/light/bad --note "点灯時刻の負例"
```

## `mv story prepare` で初稿を字幕配置まで作る

採用済みの世界設定、原画候補と時刻付き歌詞を持つ台本、PCM WAV、書体から1案を作ります。必要な追加機能は `analysis` と `fx` です。ひとつ上の合成例を作った後なら次の2段階で試せます。出力先は毎回新しい名前にしてください。

```sh
uv run --no-sync mv story prepare projects/light/ledger projects/light/brief.json projects/light/song.wav projects/first --grid projects/light/grid.json --font projects/light/caption.ttf --refine both --place-lines top a --provisional
```

- 新しい曲では `--grid` を外すと曲の解析から始めます。既定は30 fps。構造に沿ったカット割りを使うなら `--profile balanced` を加えます。音源が同じ2回目からは `--analysis projects/first/music.json` で解析を再利用できます。`--grid` や `--fps` との併用はできません。構造が必要な場合は構造を含む解析を指定します。
- `--refine both` で演出文と連続静止を見直します。必要なら `--hints`、採用済みショットの維持には `--keep`、静止区間で字幕も固定する場合は `--freeze-frame` を指定できます。未確認や仮割りを含む初稿には `--provisional` を明示します。設定矛盾や原音・素材の不一致は許可できません。
- `board/index.html` で演出と選択を見て、`board/check.json` で未確認箇所を確認します。`unknown` は検査の未確認件数、`deferred` は保留した演出の件数です。`material/story-receipt.json` に元の台帳版、カットの再読込結果、静止や歌詞の丸めの記録が残ります。漢字候補の採用、FX の適用、採否の決定は行いません。
- `sheet/layout.jpg` と `sheet/layout.*.jpg` は配置の抜粋です。`unsampled_count` がある場合、端末には省略した行の先頭12件までを返します。`sheet.txt` に `fx draft --brief` 相当の一覧（先頭36行）、`sheet.json` に全行の区間と配置、抜粋から漏れた行を保存します。顔の位置や歌唱との同期は目で確認します。処理が失敗すると、途中まで作った一式は出力先に残りません。詳しく調べる場合は `story plan` と `story check` を個別に使えます。

配置を確認したら、次のコマンドで初めて動画を書き出します。`--place-lines` の指定は `layout.json` に保存されます。配置だけ変える場合は、同じ `material` を使って `mv fx draft` を実行できます。

```sh
uv run --no-sync mv fx draft projects/first/material projects/first-video --layout projects/first/layout.json --review --cut-sheet --brief
```

カット表と歌詞表がすでにある場合は直接 [mv fx draft](recipes/lyric-mv-draft.md) から始められます。

## 世界と素材を登録する（`mv story propose`）

`world.json` は世界全体のスナップショットです。画像はJSONの置き場所からの相対パスで指定します。以下の `night.png` は上の合成例にもあります。

```json
{
  "id": "station",
  "title": "夜の停留所",
  "source": "設定集 第1版",
  "entities": [
    {"id":"lamp","kind":"item","name":"灯り","status":"confirmed","description":"合図で点灯する","source":"設定集 p.4"}
  ],
  "rules": [
    {"id":"off","subject":"lamp","era":"before","field":"lit","op":"is","value":false,"source":"設定集 p.4"}
  ],
  "assets": [
    {"id":"night","kind":"image","path":"night.png","eras":["before"],"subjects":["lamp"],"features":{"lamp":{"lit":false}},"verified":true,"source":"原画01"}
  ]
}
```

- `entities` の種別は `law character place ritual custom item faction thread event work state` です。人物の知識は項目IDの配列 `knowledge`、出現時期は `era` で記録できます。確定 `confirmed`、未決 `open`、仮説 `hypothesis` を分けます。未決や仮説を必須の設定規則にすることはできません。
- `rules` は時期ごとの必須値 `is` または禁止値 `not` を指定します。`*` は全時期です。値には真偽値・整数・文字列が使えます。`false` と `0` を区別します。根拠のない値は素材の `features` に書きません。
- `assets` は `image sheet costume palette expression model rig motion recipe clip reference depth normal mask plate` に対応します。原画はPNG・JPEG・WebPです。`depends` に依存素材のIDを並べます。たとえば画像→モデル→リグとたどって時期と登録属性を検査します。モデルやリグを実行する処理はありません。`verified` は登録者による確認の記録です。
- ID は1〜100文字で、文字と数字、`_`、`-`、`.` が使えます。単独の `.` と `..` は予約済みです。入力の未知のキー・同じキーの重複・台帳外の参照・依存の循環は拒否します。

```sh
uv run --no-sync mv story propose ledger world.json --note "設定集の改訂を反映"
```

素材の実体を内容のSHA-256ごとにローカル保管し、提案イベント番号と変更項目を返します。未決の提案や棄却した素材も残るので、空き容量と権限に注意してください。

### 動画クリップをカットに使う

`kind` が `clip` の動画は、`--measure-clips` を付けて登録するとカットに使えます。全編を復号して fps・コマ数・寸法・コマの間隔を測り、素材の `media` に記録します。付けない登録は従来どおり記録だけで、パネルの候補には使えません。

```sh
uv run --no-sync mv story propose ledger world.json --note "動画を追加" --measure-clips
```

演出表では画像と同じように `panels[].assets` に動画の ID を書きます。使う範囲は `clips` で決めます。

```json
{"clips": {"run": {"start": 12, "end": 132, "speed": 0.5, "play": "continue", "fit": "strict"}}}
```

| 項目 | 意味 |
|---|---|
| `start`・`end` | 元動画のコマ番号。`end` は含みません。既定は全体です。 |
| `speed` | 再生の速さ（0.05〜20）。 |
| `play` | `restart` はカットごとに `start` から、`continue` は前に同じ動画を使ったカットの続きから（`hold` なら、使い切ったあとも最後のコマを見せ続けます）。 |
| `fit` | 足りないとき、`strict` は矛盾として止める、`hold` は最後のコマで待つ、`loop` は範囲を繰り返す（`crossfade_frames` で継ぎ目を混ぜる）。 |

1カットだけ変えるときは `mv story revise` の `changes` に `"clip": {"start": 40}` を書きます。`null` で取り消します。`check` は使う範囲を `clip_range`、不足を `clip_too_short`、コマの間隔が一定でない動画を `clip_variable_rate`、間隔を確かめられない動画を `clip_rate_unmeasured`（未確認）として示します。`continue` の動画で前のカットを変えて採用済みのカットのコマがずれる場合は、そのカットの採用を外して知らせます。`compile` は fx timeline の動画ショットを書き、`draft` は使う範囲だけを絵コンテの fps に並べ直した無音の動画を渡します。範囲は `clips.json` に残ります。`still` の区間は動画の1コマを止めて使います。口の座標（`geometry` の `mouth`）は画像専用です。

### 隠れている特徴の根拠

見えているものを記録する `features` とは別に、確認済み原画の `depictions` に制作指示と可視範囲を記録できます。
同じ人物の同じ属性を両方に重ねられません。各要素の `subject, era, field, value` は指示した人物・時代・特徴・値です。
`image_sha256` を原画に、`record` と `record_sha256` を同じ人物・時代の確認済み `reference` に対応させ、
`quote` で指示本文の一部を引用します。画像や指示書のSHA-256、引用、指示の対象を照合します。
指示書は4 MiB以下のUTF-8で、JSONなら原画の `id`、本文の `prompt`、派生元があれば `refs` が必要です。

`reviewer`、`note` に観察者と見えた範囲を記入します。`visibility` が `partial` なら `observation` は
`consistent` または `conflict`、`hidden` なら `unseen` だけを受け付けます。派生元を示す `parent` には
原画の `id`、`image_sha256`、その根拠の `claim_sha256` が必要です。参照元も依存資料として検査します。

世界設定と制作指示が一致しても、見えない特徴の `actual` は `null` です。承認がなければ
`depiction_review` として残り、採用への変更は保留されます。矛盾はエラーで、承認では打ち消せません。
人が根拠を確認した場合のみ、新しい台帳案に `approval` として `by`、`note`、対象の `claim_sha256` を加えます。
指紋は `depictions.claim_hash` で承認欄を除いて計算します。指紋照合が証明するのは内容の対応で、
承認者の本人性や隠れた形状は別途確認が必要です。合成例は `tests/test_story_depictions.py` にあります。

## 差分・承認・履歴（`mv story diff`、`mv story review`、`mv story history`）

```sh
uv run --no-sync mv story diff ledger --proposal 1
uv run --no-sync mv story review ledger 1 accept --note "設定集と原画を照合"
uv run --no-sync mv story history ledger
uv run --no-sync mv story diff ledger --base 0 --revision 1
```

`review` の番号は提案イベントです。採用に `accept`、棄却に `reject` を使います。提案後に別の版が採用された場合は最新の設定に変更を反映し直してください。採用・復元のたびに世界の版が進みます。履歴には変更理由、前のイベントの指紋、提案・棄却・使用記録が残ります。ハッシュは変更検出のためのもので、電子署名や外部バックアップの機能はありません。

## 復元と持ち出し（`mv story restore`、`mv story export`）

```sh
uv run --no-sync mv story export ledger copy --revision 1
uv run --no-sync mv story restore ledger 1 --note "前の設定に戻す"
```

復元は過去の設定を新しい版として追加します。書き出しは指定版の `world.json`、`revision.json`、`assets/` です。再登録は `propose` に `copy/world.json` を渡します。素材を差し替える際は別の相対パスを用意し、その項目の古い `sha256` を外します。台帳を丸ごと引き継ぐ場合はイベントと保管素材を一緒に保全してください。

## 差分で保存する台帳と検証（`mv story migrate`、`mv story verify`）

既定の台帳（形式 1）は、イベントごとに世界設定の全体を保存し、開くたびに全件を読みます。長い履歴では、差分と控え点で保存する形式 2 を選べます。

```sh
uv run --no-sync mv story migrate ledger ledger2
uv run --no-sync mv story verify ledger2
uv run --no-sync mv story propose new-ledger world.json --note "最初の登録" --ledger-format 2
```

`migrate` は新しいフォルダーへ書き、元の台帳を変えません。版の番号・設定の指紋・使用記録はそのまま引き継ぐので、移行前の絵コンテもそのまま使えます。形式 1 の台帳は今後も同じコマンドで読み書きできます。形式 2 は 32 件ごとに全体、間は差分を `log/` に、64 件ごとに控え点を `checkpoints/` に置きます。控え点は作り直せる写しで、壊れていれば履歴から読み直します。

ふだんの起動は控え点の後だけを確かめます。`verify` はどちらの形式でも、履歴の鎖・全版の設定の指紋・控え点・保管素材を全件読み直します。保管場所を移した後や、共有の前に使ってください。

合成の履歴（300 項目、書き込みの同期なし、1 台の Windows PC）では、2,000 件の起動が 28.8 秒から 0.03 秒、保存量が 111.9 MB から 4.0 MB になりました。移行は 46 秒、全件の検証は 6 秒でした。各 1 回の計測で、実素材の台帳では測っていません（`eval.story.ledger-compact.2026-12-22`）。

## 分岐と合流（`mv story branch`、`mv story merge`）

形式 2 の台帳では、採用版から分岐を作り、別案の設定を並行して採用できます。

```sh
uv run --no-sync mv story branch ledger2 night --revision 3 --note "夜の案"
uv run --no-sync mv story propose ledger2 night.json --note "夜の衣装" --branch night
uv run --no-sync mv story review ledger2 9 accept --note "確認"
uv run --no-sync mv story merge ledger2 --branch night --note "夜の衣装を取り込む" --out conflicts.json
uv run --no-sync mv story merge ledger2 --branch night --note "夜の衣装を取り込む" --choices conflicts.json
```

`branch` は名前を省くと一覧を出します。`merge` は分かれた版・取り込む版・合わせる先の最新版の3つを、欄ごとに比べます。片方だけが変えた欄と、両方が同じに変えた欄は合わせます。違う内容に変えた欄は衝突として並べ、台帳には何も書かずに終了コード1を返します。`--out` の JSON の `choices` に、欄ごとに `"ours"`（合わせる先）、`"theirs"`（取り込む側）、`{"value": …}` のどれかを人が書き、`--choices` で渡します。素材の指紋と画像の特徴は一組で選び、別の画像に古い特徴を付けません。結果は新しい提案になり、採用には通常の `review` が必要です。

`--proposal` は、採用版が進んで取り残された提案を最新版に合わせ直します。こちらは形式 1 でも使えます。

## 音を解析する（`mv story analyze`）

```sh
uv run --no-sync mv story analyze song.wav music.json --fps 30
```

8 kHz以上のPCM WAV、1〜120の整数fpsを使います。サンプル数とサンプルレートから映像尺を一度だけ四捨五入（ちょうど中間は偶数へ）し、端数も記録します。最後のサンプル位置は原音の末尾です。既存の `mv audio grid` の結果を使うには `--grid grid.json` を指定します。音源のSHA-256が違う格子は使えません。

格子がない場合の探索は初期値60〜180 BPMです。上下限は `--bpm-min` と `--bpm-max` で指定できます。無音・短い音では推定を省きます。拍は切替候補です。原音や指定済みのコマは動かしません。以後の修正は `music.json` の拍・小節頭・フレームごとの音量と立ち上がりを再利用できます。

### 楽曲の転換と三つの演出案（`mv story compare`）

```sh
uv run --no-sync mv story analyze song.wav rich.json --structure
uv run --no-sync mv story plan ledger brief.json rich.json balanced --profile balanced
uv run --no-sync mv story compare ledger brief.json rich.json alternatives
```

`--structure` は拍・小節頭に加え、最大毎秒4点の短時間スペクトルから12音の強さ、長短三和音候補、
分離の度合い、音量、重心、250 Hz・2 kHzで分けた帯域の比率、平坦度を記録します。三和音の根拠が
弱いときは `N` とします。`confidence` は候補間の差による目安で、正答確率ではありません。
`transitions` は前後約1秒の変化、`sections` は約4秒の変化も加味した区間です。
`repeat_of` は区間を4分割して音色・和声などの推移が似た先行区間の番号（0始まり）です。
`--passages` を指定すると構造解析に加え、16拍ずつ比較した別の類似候補が要約に出ます。
1拍単位で循環させた場合より元の順序で近いものを最大3組示します。構造区間やカットを動かしません。
反復が不明なら `null`。歌詞の区分名や物語の意味は推定しません。従来方式では構造解析も重要度も省略でき、既存の
`music.json` を使う計画と修正はそのまま実行できます。

`--profile` を指定すると場面の目標尺・累積位置・楽曲の転換・拍を一緒に評価します。
固定した開始の間ごとに順序を守って候補を絞り、合法な経路を動的計画法で比較します。
1境界あたり上位24候補と実現可能な両端を残し、歌詞照合があればその近傍も補います。
保護範囲の内側に切替は入れません。候補を絞るため、全コマの組合せでの最適性は保証しません。

| パネルの任意項目 | 解釈 |
|---|---|
| `start` | 指定コマを固定。同じ区間の他の場面だけを再配分します。 |
| `weight` | 既存の相対重み。目標尺に対する比で、重要度より優先します。 |
| `importance` | 整数1〜5。既定は比率です。演出表の `importance_mode` を `"soft"` にすると3を基準に ±20% の範囲で調整します。 |
| `role` | `setup / bridge / build / reveal / turn / climax / resolution` のいずれか。比率や重要度のない場面で使います。 |

未指定なら場面を示す語、文節、動作の種類を小さな補正として使います。判定理由と目標尺・実際の尺は
`panels[].allocation` に残します。単位は重みの100分の1です。役割は作者の指定を優先します。
配分をそのまま固定したい場合は `start` を使ってください。

時刻付き `lyrics` のある演出表で `"link_lyrics": true` を指定すると、演出文のかぎ括弧・引用符内の
文言が一つの歌詞行と一つの場面に絞れる場合に、その行が当該場面に収まる候補を優先します。
文字種・空白と記号を正規化し、日本語2文字・ASCII3文字未満、重複、該当なしは保留。
行の時刻を使い、単語の発音時刻は推測しません。固定指定を優先し、外れた引用は
`lyric_outside` として未確認にします。この機能と重要度・役割の指定には構造解析を使います。

`compare` の出力先で `index.html` を開きます。`balanced`（標準）、`linger`（余韻）、
`pulse`（律動）は間隔・カメラの動きをつける音量変化・アクセントのしきい値が異なります。
各候補は絵コンテ・素材・時代・固定条件を検査します。内容の重複は除き、違反のない案のうち未確認の
種類と対象の組が少ない案を優先します。次に音楽との一致40%、目標場面尺25%、共通の基準間隔20%、
急な寄り引きや連続アクセントの少なさ15%で比較します。測れない軸は配点の半分です。
`comparison.json` に全案と仮推薦を記録します。完成版を参照せず、自動採用しません。
適合案がなければ仮推薦を空にして終了コード1を返します。

## 和音・転調・区間名の候補（`mv story harmony`）

```sh
uv run --no-sync mv story harmony song.wav music.json harmony.json --lyrics lyrics.json --labels labels.json
```

解析記録とは別のファイルに、7度を含む和音、転回形、調と転調の候補、区間の名前の候補を書きます。解析記録・カット割り・絵コンテは変わりません。すべて音からの推定で、`score`・`margin`・`confidence` は候補を比べる目安です。確率ではありません。

- 和音は長・短・属七・長七・短七・半減七・減の 7 種類です。`Am7`、`G/B` のように書き、転回形は低い音が6割以上そろう時だけ付けます。sus・テンション・omit は近い和音に寄ります。
- 調は前後4秒の平均から求め、8秒より短い範囲には分けません。`relation` は移った半音数、`relative` は平行調です。平行調は同じ音を使うため、転調とは限りません。
- 区間の名前（Intro / Verse / Chorus / Bridge / Interlude / Outro）は、似た区間の反復・音量・位置・歌の有無だけから付けます。決め手が無い区間は `null` です。
- 人が決めた名前は推定より優先します。`--labels` の `{"labels": [{"start_s": 30.0, "end_s": 48.5, "name": "サビ"}]}`、次に歌詞の `section` を使い、`source` に残します。推定は `estimate` に並べて残ります。区間の半分（歌詞の `section` は4分の1）に届かず、どの区間の名前にも使わなかった指定は `unplaced_names` に並びます。
- 歌の有無は `--lyrics` の行の時刻で見ます。行の無い歌詞表は「歌が無い曲」として扱います。

合成音（7 種類の和音 60 個を 8 条件）では、根音と低音は全て、和音の種類は倍音が弱い6条件で 59〜60 個、強い2条件で 48〜49 個が一致しました。実曲の精度は測っていません（`eval.story.harmony-synthetic.2026-12-22`）。

## 自動カット割りと演出（`mv story plan`）

```sh
uv run --no-sync mv story plan ledger brief.json music.json board --revision 1
```

作成時に `--refine both` を加えると、最初の割りを残したうえで演出文と連続静止の両方を見直せます。`--refine intent` と `--refine continuity` で片方だけを試せます。指定を省くと従来の割りです。

`brief.json` の最小例です。上の台帳と30 fps、8秒の音を想定しています。`--revision` を省くと最新の採用版を固定します。

```json
{
  "id":"evening","world_id":"station","title":"合図を待つ",
  "size":[1280,720],"cadence_s":3,
  "panels":[
    {"id":"wait","intent":"静かに明かりを待つ","era":"before","subjects":["lamp"],"required":["lamp"],"assets":["night"],"tags":["寄り","無発光"]}
  ],
  "anchors":[{"id":"first","frame":30,"intent":"一拍置いて寄る","panel":"wait","asset":"night","move":"push_in"}],
  "ranges":[{"id":"pause","kind":"still","start":90,"end":120,"intent":"光も止める","panel":"wait","expect":{"lamp":{"lit":false}}}],
  "lyrics":[{"id":"line","start_s":0.5,"end_s":2.75,"text":"Wait"}]
}
```

- コマ番号は0始まりで、終了は含みません。`panels` は物語の順です。`start` で開始コマを固定できます。未指定部分では正整数の `weight` を長さの比に使い、固定点に入るパネルを確保してから曲に合わせます。`subjects` は登場してよい対象、`required` は画に必要な対象です。`expect` に書いた対象も必須です。`refs` にはモデル等の参照素材IDを指定します。
- 1パネルに複数ショットを置けます。`cadence_s` は目安の秒数です。音量が上がると目標間隔が短くなり、目標からの距離、拍、小節頭、歌い出し、低音の立ち上がりから切替位置を選びます。各区間の中点がパネルのどの位置にあるかで順序付き `assets` から原画を仮選択します。素材がなければ未選択です。
- `anchors` は必ずカットを始めるコマ、`ranges` は両端を固定する区間です。`still` は区間全体を静止・FXなしの1ショットにし、`lock` は1ショットに固定、`state` は指定した状態のまま分割を許します。`panel asset move expect` で対象も固定できます。区間・時点の指定をパネル全体の候補より優先します。分割禁止区間内の切替や同時刻に両立しない指定は拒否します。
- `intent` の日本語原文はそのまま残します。明示した `tags` または原文全体が「静止」「寄り」「引き」「左へ」「右へ」「上へ」「下へ」「発光」「無発光」「余韻」の場合に対応します。未知のタグは未確認です。動きの明示がなければ音量から静止・寄り・引きを提案します。文章の解釈や演技の採点は行いません。
- 歌詞は秒で指定し、各端点以降の最初のコマから表示・非表示にします。重なる行は受け付けません。サビには `"section":"chorus"` が使えます。
- 指定点のすぐ隣に短いカットを作らないように、自動の境界は指定点に重ねるか、原則として目安の4分の1（最大0.5秒）以上離します。この間隔より指定位置を優先します。固定の原画を早めに使うときは、前後の自動選択が順序を逆にたどらないようにします。明示された同じ絵への戻りは残します。
- カメラの自動案は冒頭と末尾の各3分の1の平均音量を比べます。上昇は寄り、下降は引き、変化が小さい・静か・極端に短いときは静止です。自動の強調候補はカット冒頭約0.12秒の強い立ち上がりに、拍・歌い出し・音量上昇のいずれかが重なった場合に絞ります。閾値は提案用で、曲ごとに確認してください。
- 切替を発生させずに目線や字幕などのメモを付けるには `"notes":[{"id":"gaze","start":94,"end":102,"text":"目線を確かめる","source":"台本 p.2"}]` を使います。終了を省くとそのコマのみです。画面の「演出メモから探す」で重なるショットを表示します。該当する固定点・区間と目視が必要な内容を `check.json` の `notes` に記録します。

### 演出と配役の指定

既定の計画方法は変わりません。下の例では `brief.json` に `director` を置き、パネルごとに `cast` を指定します。
台帳に登録済みの ID に置き換えてください。場面の時期、登場可能な対象、必要な対象、衣装や表情の特徴は、既存の
`era`、`subjects`、`required`、`expect`、台帳の `rules` で照合します。

```json
{
  "id": "evening", "title": "夜の駅", "world_id": "station",
  "director": {"eras": {"before": {"moves": ["hold", "push_in"], "hooks": []}}},
  "panels": [{
    "id": "wait", "intent": "駅に立つ二人を交互に映す", "era": "before",
    "subjects": ["a", "b"], "assets": ["a_coat", "b_coat"],
    "cast": {"mode": "rotate", "references": "all",
             "refs": {"a_coat": ["a_sheet"], "b_coat": ["b_sheet"]}}
  }],
  "geometry": {
    "a_coat": {"faces": [[0.32, 0.10, 0.61, 0.42]], "mouth": [0.47, 0.35, 0.07, 0]},
    "b_coat": {"source_avoid": [[0.26, 0.40, 0.70, 0.72]]}
  }
}
```

`"director": {}` で次の上限を使います。音量帯は解析済みの各コマの `rms` のショット平均です。

| 音量帯 | 平均値 | カメラ | FX 候補 | 許可する部品名 |
|---|---|---|---|---|
| low | 0.20 未満 | hold | none | なし |
| mid | 0.20 以上 0.55 未満 | hold・push_in・pull_out | none・fade | sky |
| high | 0.55 以上 0.85 未満 | 上記と上下左右のパン | none・fade・glow・accent | sky・accent・particles |
| peak | 0.85 以上 | high と同じ | high と同じ | high に fire を追加 |

- `director.bands.low` などの音量帯と `director.eras.before` などの時期で `moves`、`fx`、`hooks` をさらに絞れます。指定した全条件の共通部分を使います。`hold` と `none` は残してください。パネルの `hooks` は部品名の照合用です。Python ファイルの読込み・実行や自由文の意味検査は行いません。
- 範囲外の自動提案を静止・効果なしに戻します。タグ、固定点、手修正による違反はエラーとして残ります。`check.json` の `directions`、絵コンテの画面、`mv story check ledger board --window 0 90` で対象カットだけを確認できます。
- `cast.mode` の `fixed` は候補の先頭、`rotate` はパネル内の順番、`section` はカット開始時の楽曲区間番号で候補を循環し、同じ区間の同じ候補列を固定します。`story prepare` は `section` があれば初回に区間も解析します。解析記録を渡すときは `story analyze --structure` で作成してください。区間境界でカットを増やす操作はしません。`{"mode":"seeded","seed":7}` はパネル ID と開始コマと整数シードで選びます。
- 固定点や区間の原画指定が優先です。候補外の画像は使えません。`rotate` と `seeded` では候補内の手修正も可能です。`refine` は宣言した配役を並べ替えません。共通資料はパネルの `refs`、衣装・表情別の資料は `cast.refs` に画像 ID ごとに書きます。`references` は既定で `selected` です。`all` では全候補についてキャラクターごとの参照資料を求めます。未確認の原画は参照資料を付けても未確認のままです。
- `geometry` は EXIF 回転後の原画を基準にした任意の座標です。`faces` と `source_avoid` は左・上・右・下を 0〜1 で表した矩形の配列です。両方を字幕から保護し、顔だけを FX の推定顔枠にも渡します。`sha256` を指定すると原画との一致も必須です。`mouth` は横位置・縦位置・原画幅に対する口幅・角度（度）です。顔の位置を自動推定しません。
- これらの設定を使うと `draft` の素材に `bindings.json` が加わり、各カットの画像 ID と参照先を確認できます。口の座標が全カットで使えるときだけカメラを反映した `mouth-track.json` を出力します。口元が画面外、幅が範囲外、座標が不足、クロスフェードで重なる場合には `mouth.review` に理由を残し、使えるカットだけの `mouth-track.partial.json`（残りは口を描かない区間）を書きます。口の座標が写すのはカットのカメラだけなので、`mouth` のある画像では、`stage.camera` と `effects` の押し込み・視差・深度の動き・緩急と、`stage.layers.planes` の視差（`parallax`）・流れ（`drift_px`）を外し、外したものを `compile.json` の `effects.not_applied` に残します。

### 深度・光・層・色と、名前付きの演出

`stage` に、画像 ID ごとの深度や光を書けます。ファイル名の代わりに、台帳に登録した素材（`kind` は `depth`・`normal`・`mask`・`plate`）の ID を使います。

```json
{
  "stage": {
    "a_coat": {
      "assets": {"depth": {"asset": "a_depth", "near": "white"}, "masks": {"hero": "a_cutout"}},
      "lights": [{"id": "lamp", "position": [0.7, 0.3], "radius": 0.4, "color": [255, 220, 180]}],
      "camera": {"depth_shift": [[0, 0], [12, 0]], "pivot": 0.35}
    }
  },
  "effects": {
    "strike": {"transition": {"type": "flash", "strength": 0.5}},
    "swell": {"punch": {"amount": 0.05, "duration_s": 0.4}}
  },
  "look": {"vignette": {"amount": 0.2}},
  "auto_moves": ["hold", "push_in", "pull_out", "pan_left", "pan_right"]
}
```

- `lights`・`layers`・`look` の中身は [fx の書き方](fx.md)と同じです。fx が読める版が増えれば、ここでも使えます。`depth_shift` と `dolly` は `[始め, 終わり]` です。
- パネルの `stage` は `assets` 以外を場面ごとに上書きし、`false` で使わない指定になります。静止区間では、動く層・深度のカメラ・明滅を外し、`look` の色をカットの始めの色に、粒を 1 枚の模様に固定します。全体の `look` は区間ごとに止められないので、静止区間の中で動く設定（`grain.frames` が 2 以上など）なら書き出しを止めて知らせます。
- `effects` は名前を付けた演出です。`panels[].fx`、`anchors[].fx`、`mv story revise` の `fx`、`director` の許可表で使えます。中身は `lights`・`effects`・`look`・`punch`・`transition`（flash / black / burn）です。
- `auto_moves` は自動で選ぶカメラの候補です。省略時は従来の静止・寄り・引きです。
- `mv story compile` が描画用の設定に変えます。字幕下書きには入りません。実際に入った演出と、入らなかった理由は `compile.json` の `effects` に残ります。従来の `glow`・`accent`・`fade` は、中身を `effects` に書かない限り提案のままです。

### 場面の長さと切替の密度を分ける

最初に合成例を試す場合は `uv run --no-sync python examples/story/run.py trial --adaptive` を実行し、
`trial/adaptive/index.html` で推定時刻の差と `trial/adaptive/board/index.html` で仮割りを確認します。
`trial` は新しい出力先です。元の8秒の例も同じフォルダーに残ります。

`--structure` で解析して `--profile balanced` などを選んだ場合は、演出表の最上位に `pacing` を追加できます。
省略時は従来の処理です。全体の再計画を始める前に、採用済みの版を残してください。

| `pacing` | 対象 | 使いどころ |
|---|---|---|
| `scenes` | 場面の開始だけを再配分 | 台本と曲の構成を合わせたいとき |
| `cuts` | 従来の場面境界を保って間のカットを再配分 | 場面の長さがすでに決まっているとき |
| `adaptive` | 両方を順に再配分 | 長さも切替も試すとき |

`cuts` と `adaptive` は `shot_count` で全体のカット数を指定できます。開始位置の個数に先頭を含みます。
省略時は同じ解析とプロファイルで従来の分割数を求め、必須境界と分割可能な範囲に収めます。明示した本数が
両立しないときはエラーです。明示があれば元の本数を推定する処理も省略します。固定開始、指定点、保護区間、
採用済みカットを優先し、間隔のばらつきと音の立ち上がり、拍、小節、フレーズの変化を合わせて評価します。
候補を絞るため全配置の最適性は保証しません。部分再計画は範囲外を固定する従来の方法が優先です。

```json
{
  "id": "evening", "world_id": "station", "title": "合図を待つ",
  "pacing": "adaptive", "shot_count": 6, "importance_mode": "accent",
  "section_cues": true, "lyric_cuts": false,
  "panels": [
    {"id":"wait","intent":"灯りを待つ\n楽節　A1","era":"before","subjects":["lamp"],"assets":["night"],"importance":2},
    {"id":"answer","intent":"合図で点灯\n楽節　サビ1","era":"after","subjects":["lamp"],"assets":["light"],"importance":4}
  ],
  "lyrics": [
    {"id":"a","section":"Verse 1","start_s":0.5,"end_s":2.75,"text":"Wait"},
    {"id":"b","section":"Chorus 1","start_s":4,"end_s":7.75,"text":"The light"}
  ]
}
```

- `intent` の独立した行を `楽節　Intro／A1／B1` などとすると、各部分の一般的な長さを目安に使います。
  実際の小節数は曲ごとに違います。比率が決まっていれば `weight`、開始が決まっていれば `start` を指定します。
- `importance_mode: "accent"` は `adaptive` 専用です。`weight` がないときに重要度3を基準に、
  1段階ごとにカット配分の重みを8％、尺の重みを楽節名ありで1％、なしで2.5％だけ変えます。
  実際の本数・秒数は他の場面と固定点にも依存します。従来の `ratio` と `soft` も選べます。
- `section_cues: true` は時刻付き歌詞と `scenes` または `adaptive` が必要です。
  台本の先頭の楽節と、歌詞の `section` が同じ連続区間の先頭を照合します。`A1` と `Verse 1`、
  `B1` と `Pre-Chorus 1`、`ラスサビ` と `Final Chorus` は同義とします。番号の不足、重複、逆順、
  前半・後半などの曖昧な記述には対応を強制しません。対応時も軟らかい目安で、時刻を固定しません。
  `panels[].allocation.section_cue` に行IDと候補のコマを、`start` に実際の開始を記録します。
- `lyric_cuts: false` は時刻付き歌詞と `cuts` または `adaptive` が必要です。カットの行頭加点だけを外します。
  歌詞の時刻と字幕、`link_lyrics` の引用照合、場面の候補は維持します。省略時は行頭も加点します。

### 任意の拍を別案として検証する

```sh
uv run --no-sync mv story analyze song.wav base.json --structure
uv run --no-sync python examples/story/pulse_grid.py song.wav base.json local
uv run --no-sync python examples/story/pulse_grid.py song.wav base.json guided --bpm 120 --beats-per-bar 4 --downbeat 2.0
uv run --no-sync mv story plan ledger brief.json guided/music.json proposed --profile balanced
uv run --no-sync python examples/story/pulse_compare.py ledger brief.json base.json review --grid local/grid.json --grid guided/grid.json
```

`pulse_grid.py` は元の解析と同一のPCMを確認し、20ミリ秒ごとの帯域変化から拍の揺れと原速・倍速・半速の
候補を比較します。`--bpm` は50〜220で既存候補の速度を絞るヒントです。候補の速さは指定値の前後10％、
小節の拍数は2〜12で既定は4です。任意の `--downbeat` は既知の小節頭1個の秒位置です。最寄りの拍まで
80ミリ秒以内かつ隣接間隔の20％以内のときだけ、小節頭の割当を変更します。拍を増やしたり音を伸縮したりしません。
原音の根拠が弱い場合や指定に合わない場合は `summary.json` の `source` が `unchanged` となり、元の
`music.json` だけを解析結果として残します。その場合は存在しない `grid.json` を比較に渡さないでください。
手動の拍や他の候補を入れた解析は上書きできません。

`pulse_compare.py` は `adaptive` または `cuts` を指定した同じ台本、同一の台帳版と本数で各候補を別に計画し、
`index.html`、絵コンテJSON、`times.csv` と `report.json` を新しいフォルダーに作ります。
差が大きい拍や小節を確認する目安です。候補の優劣や実際の編集との一致は判定しません。
Mondoの候補を用意済みなら `--grid` で加えます。比較コマンドはMondoを起動しません。

### Mondo の予定時刻を候補にする（任意）

[接続例](../examples/story/mondo_timing.py)は、ローカルに保存した Mondo v1.12.6 の
`preview_production` の応答を使います。通常の `mv story plan` に外部サービスやモデルは要りません。
ここでは Mondo の実行、生成、送信は行いません。

1. プレビューに使った原音の SHA-256 を、そのときの実行記録から取り出してください。
   プレビュー応答だけから音源の同一性を判別することはできません。
2. `quote.json` に、`segments` と `storyboard` を持つ応答本体を保存します。
   各パネルの `direction` と Orpheus の `intent` は、改行も含めて同じ文を同じ順に並べます。
3. `AUDIO_SHA256` を記録した64桁の小文字の値に置き換えて実行します。

```sh
uv run --no-sync python examples/story/mondo_timing.py --pack quote.json AUDIO_SHA256 timing.json --fps 24
uv run --no-sync python examples/story/mondo_timing.py ledger brief.json music.json timing.json with-advice --gain 0.23
uv run --no-sync mv story check ledger with-advice
```

記録には絵コンテと予定ショットの記述も含みます。素材と同じ扱いで保管してください。
`trim_frames` で使われる長さを積み、絵コンテの割り当てと照合します。
音源のハッシュ、尺、パネル文、順番、境界の連続性が合わない場合は止まります。
時刻は計画側のコマに最も近い位置へ丸めます。同距離では偶数のコマを選びます。

元の自動分割が選んだ位置から、両時計で前後0.25秒以内にある同じパネルの候補だけを加点します。
`--gain` は0〜0.46です。同じコマに重なっても加点は1回です。0なら単体と同じ絵コンテを出します。
固定点、保護範囲、パネルの開始、`--keep` の採用ショットは動かしません。
外部のカメラ文や素材を自動で使うこともありません。`--revision` と `--keep` は通常の計画と同じです。

`board.json` の `timing_advice` に元記録のハッシュと候補の採否が残ります。
`native_here` は、その段階で加点しない場合の位置です。前の変更が後続に及ぶことがあるため、
絵コンテ全体の差は別の出力先で単体版を作って照合します。
[実曲1曲での測定](evaluations.md#絵コンテの時刻候補の比較)では、連携による主要境界の一致数の増加は確認できませんでした。

`examples/story/mondo_live.py` で `--repair-clock` を明示すると、24 fpsのプレビューで短い欠落があったとき、
Mondoに楽節の先頭だけを変えて最大2回再照会します。元の入力に `score_edits` がある場合は使えません。
原音の長さ、演出、分析結果、各カット、継ぎ目を検査します。通常は欠落1個が24コマ未満のときだけです。
末尾に限り、もとの楽節の終了、拍列、分割候補が一つに絞れる場合に、連続した2個の短い欠落も扱えます。
返ってきた全尺の計画を使います。足りない絵やコマの補間は行いません。

保存済みのプレビューから拍だけを検討できます。フォルダーには `session.json`、`preview.json`、`verified.json`、
再照会した場合の `request-1.json`、`retry-1.json` 等を保存します。`storyboard` の元入力も照合します。

```sh
uv run --no-sync python examples/story/pulse_grid.py song.wav base.json from_mondo --saved preview --request request.json
```

実際にローカルのMondoを起動する場合は `--saved preview` の代わりに
`--mondo REPO --python PYTHON --laya LAYA --writer GGUF` を指定します。
`--request` は時刻が未指定で同じ音源のリクエストです。実接続の制約と再利用は
[ローカル接続の手順](../examples/story/MONDO.md)を確認してください。
拍だけの比較には `--probe` を使いません。`--probe` が省けるのはカット位置の小さな補正だけです。

### 照合済みの時刻を再利用する

```sh
uv run --no-sync python examples/story/mondo_timing.py --pack quote.json AUDIO_SHA256 ticks.json --compact
uv run --no-sync mv story compare ledger brief.json rich.json assisted --timing ticks.json --gain 0.23
```

`--compact` は応答を検証した後、場面番号・使用コマ数・照合用指紋だけを残します。外部時刻は
`plan`、`compare`、`replan` の `--timing` で使えます。これらのコマンドは保存済みの時刻だけを読みます。
元の応答、指示の原文、認証情報をAIに渡す必要はありません。ローカル接続と一括処理の条件は
[Mondo の限定プレビュー](../examples/story/MONDO.md)を参照してください。

## 演出と連続静止の見直し（`mv story refine`）

```sh
uv run --no-sync mv story refine ledger board retake
uv run --no-sync mv story check ledger retake --brief
```

元の絵コンテと同じフレーム境界で、原画とカメラの変更案を別のフォルダーに作ります。`retake/index.html` で変更理由と保留を開き、該当カットに移動できます。変更前は `before.json`、提案後は `board.json`、差分は `changes.json`、検査結果は `check.json` です。手動修正済み、採用済み、アンカーや範囲指定があるカットは維持します。記録や採用は自動では行いません。

- `--only intent` は、冒頭や終幕の指示、演出文に引用した歌詞の頭と語尾を手掛かりにします。人物、時期、特徴と確認状況を台帳で照合し、候補が絞れないときは保留します。画像の内容そのものは判読しません。「語尾で止める」はそのコマを含むカット全体を止めます。正確な長さが必要なら `still` の範囲を指定してください。
- `--only continuity` は、同じ画像が続く所で条件と順序を保てる別の原画を探します。適した候補がないときは、ゆっくり引いてから静止する、静止から寄るなど、境界で倍率の合う動きを検討します。明示した静止は尊重します。原画の反復自体が残る場合があります。
- 既定の `--only both` はこの順で両方を実行します。`--start 90 --end 210` とすると、90 コマ目以上 210 コマ目未満に全体が収まるカットだけが変更対象です。

引用した歌詞の「冒頭」「最後」はその行の時刻を参照します。「二人を同じ画面に」と「二人を交互に」を区別し、後者は手動で原画を指定できるよう保留します。人物の動きとカメラ操作を区別できない場合、複数の操作が競合する場合、画像のラベルと人物・属性が食い違う場合も、該当する提案を保留します。対応する文型は限られるため、結果は必ず絵コンテで確認してください。

`--hints hints.json` は演出の見直し用です。`plan --refine intent` と `plan --refine both` でも使えます。確認済み原画の手掛かりを `labels` に書き、繰り返す引用については候補として挙がった行から `links` で選びます。ID と引用は手元の設定に合わせてください。

```json
{
  "labels": {"art-2": ["草原"]},
  "links": [{"panel": "p2", "quote": "白い夜", "line": "l4"}]
}
```

## 歌詞の表記と漢字候補（`mv story kanji`）

```sh
uv run --no-sync mv story kanji lyrics.txt words
uv run --no-sync mv story kanji brief.json review --font caption.ttf --protect なまえ
```

UTF-8 のテキスト、`lines` を含む歌詞表、`lyrics` を含む演出表を渡します。JSON は各行の `text` が必要です。出力先には新しいフォルダーを指定してください。台帳や音源は不要です。

`index.html` を開き、原文と反映案を見比べてください。初期状態では一文字も変わりません。時間、行 ID、読みと候補の根拠を確認し、採用する箇所だけを選んで「選択を保存」を押します。`report.json` には元の歌詞も入ります。どちらもローカルで保管してください。

標準は小さな内蔵語彙で、かな、漢字かな交じり、同音語や表記の揺れを探します。幅広い日本語の候補が必要なときは、既存の追加機能も指定して任意の辞書を導入します。

```sh
uv sync --locked --extra analysis --extra fx --extra japanese
uv run --no-sync mv story kanji brief.json review-jp --extended --reference reference.txt --font caption.ttf
```

- `--extended` は Janome の単語と品詞のつながり、wordfreq の日本語の頻度、同じ原稿での表記を組み合わせ、最大 5 候補を表示します。導入後の解析は端末内で完結します。歌唱の読みや作者の意図は確認が必要です。
- `--reference` は別の正書がある場合だけ指定します。JSON 同士では行 ID、それ以外では空でない行の順で比べ、読みが一致する表記を優先します。
- `--protect` と `--font` は繰り返せます。残したいかなや固有名詞は保護します。書体を渡すと、原文の字形、補正する全角空白、候補の欠けを調べ、変更後の全文を表示できる書体を示します。
- `--dictionary words.json` で作品の読み、優先する表記、保護する語句を指定できます。

```json
{"entries":{"あると":["或人","有都"]},"preferred":{"あると":"有都","うた":"唄"},"protect":["きみの街"]}
```

- `--user-dictionary FILE` で、手元の辞書を足せます（繰り返し可）。形式は次の3つで、UTF-8 か BOM 付き UTF-16 です。誤りは行番号で示します。

| 形式 | 1 行の例 |
|---|---|
| IPADIC 形式の CSV（13 列） | `月読殿,1288,1288,4000,名詞,固有名詞,一般,*,*,*,月読殿,ツクヨミデン,ツクヨミデン` |
| 簡易 CSV（表記,品詞,よみ） | `月読殿,固有名詞,ツクヨミデン` |
| 日本語入力の書き出し（よみ・表記・品詞をタブで区切る） | `つくよみでん	月読殿	固有名詞` |

- 1語として探す長さは12文字までです。自分の辞書に長いよみがあれば、そこまで自動で広がります。`--max-span 20` で指定もできます（12〜60。`--extended` か `--reference` と一緒に使います）。
- 使った辞書のファイル名・SHA-256・件数と、Janome・wordfreq・内蔵の IPADIC の版は `report.json` の `dictionaries` に残ります。辞書の中身は入れません。`#` などで飛ばした行の数（`comment_lines`）と、活用を扱えず名詞として読んだ品詞の名前（`read_as_noun`）も残ります。候補は作品の辞書、自分の辞書、内蔵の例の順に 5 件までです。辞書を足さないときも残すには `--record-versions` を付けます。内蔵の IPADIC は 2007 年の版なので、新しい語は自分の辞書で補ってください。

`index.html` では選択を取り消し・やり直しでき（Ctrl+Z・Ctrl+Y）、途中の選択は同じ提案に限ってこのブラウザに残ります。時刻のある歌詞では、手元の音声を開いて行ごとに再生できます。原稿に音源の指紋が無いため、同じ音源かどうかは確かめられません。

## 選んだ表記の適用（`mv story apply-kanji`）

選択ファイルを作業ディレクトリに置きます。最初の引数には一覧を作ったときと同じ原稿を、出力には未使用のファイル名を指定してください。

```sh
uv run --no-sync mv story apply-kanji brief.json review/report.json kanji-choices.json proposed.json
```

原稿の指紋と提案の版、位置、候補、書体を照合します。JSON の時刻や他の項目は保持し、整形は書き直します。テキストの空行、元の改行と BOM は保持します。語や文字の区切りと時刻を含む行は、元の編集ツールで調整してください。

選択中に演出文と歌詞の対応が変わると、画面に更新案を表示します。別の行にも同じ表記がある場合は該当する行 ID と「同期保留」を表示します。選択ファイルは保存できます。競合が残っている場合は、歌詞だけを別原稿に反映し、引用を個別に確認してください。

通常は歌詞だけを変更します。歌詞と演出文の引用がずれるときは `quotes_to_review` と `quote_updates` を確認してください。対応する演出文も変更したい場合は、同じ入力に別の出力名と `--sync-quotes` を渡します。完全一致する元の引用が一意で、変更後も同じ行を指せる場合に限り、引用符の内側だけを変更します。競合があれば保存を中止します。元の原稿と台帳はどちらの場合も維持します。反映後は演出表から計画を作り直し、字幕の幅や歌詞の照合結果も見直してください。

## 部分再計画（`mv story replan`）

```sh
uv run --no-sync mv story replan ledger balanced revised-brief.json patch-1 --start 60 --end 120 --note "この区間だけ間を広げる" --profile linger
uv run --no-sync mv story check ledger patch-1
```

開始は含み、終了は含みません。指定範囲に重なる元カットの両端まで一度だけ広げ、
`change.requested` と `change.expanded` に両方を記録します。元の演出表を渡せば同じ範囲でカット間隔や動きを
変えられます。指示を追加する場合は、元の表を複製し、指定範囲内の `anchors`、`ranges`、`notes` を
足してください。元の文・歌詞・素材候補・時代・指示の変更や削除はできません。
範囲外の仮割り、範囲内の採用済み・手動編集・テイクのあるカットは行全体を維持します。
場面の境界をまたいだ追加が難しい場合は競合を返し、範囲を勝手に広げません。
外部時刻を使うときは改めて `--timing` を指定します。親の証跡は旧版に残ります。

`board.json` に変更理由、親の指紋、追加・削除・変更行と範囲外の指紋を記録します。
`changes.json` はカット列向けの小さい差分です。`story.changes.restore(projection(parent), patch)`
で時刻・場面・素材・動き・効果・状態・テイクの列に戻せます。採用記録には完全な絵コンテが必要です。

必要なカットだけを確認するには `mv story check ledger patch-1 --window 60 120` を使います。
`--brief` は全体の集計のみ、`--out details.json` は全件の検査記録を新規ファイルに出します。
表示範囲を絞っても台帳・全カットの検査と終了判定は省きません。

## 絵コンテの修正（`mv story revise`）

`board/index.html` はオフラインで使えます。候補画像の縮小見本、歌詞、演出、判定理由を含むため共有範囲に注意してください。変更案を保存すると、ブラウザーが `edits.json` をダウンロードします。原案の検査結果は再検査まで変わりません。

編集は取り消し・やり直しができます（Ctrl+Z・Ctrl+Y）。途中の編集は、絵コンテの版の指紋ごとにこのブラウザに自動で残り、同じ版を開き直すと戻ります。残すのは変えた項目と画像の ID・テイク名だけで、画像・歌詞・音は入りません。別の版には使いません。残るのは新しい順に 30 版（ほかの確認ページと合わせて）です。同じ版を2つのタブで開くと、後から編集したタブのものが残ります。その場合は画面で知らせます。

「再生」で、現在のカット・画像・歌詞を時刻どおりに切り替えられます。原音と動画のファイルを開くと、SHA-256 が絵コンテと一致したものだけを使います。ファイルは送信も保存もしません。カメラの動きと FX は付かないので、仕上がりは描画した試写で確認してください。

```sh
uv run --no-sync mv story revise ledger board edits.json board2 --note "原画の時期とカメラを再確認"
uv run --no-sync mv story plan ledger brief.json music.json board3 --keep board2
```

変更案は `{"base":"元のboard.jsonのdigest","changes":[{"id":"s00000000","asset":"night","take":"T01","status":"accepted"}]}` の形です。`move`、`fx` も個別変更できます。採用にはテイク名と変更理由が必要です。矛盾・未確認のあるショットの採用は保留され、`deferred` と終了コード1が返ります。ほかの正常な変更は新しい版に残ります。採用を明示しない再変更は仮割りに戻ります。

`--keep` は台帳版・案件・解析記録・パネル順と境界を保ち、採用済みのショットを固定して残りを再計画します。採用部分にかかる歌詞・指示・画面サイズ・パネル内容と、そのカットに効いている `stage`・`look`・`effects` の定義が変わる場合は保持を中止します。

## 照合と採用記録（`mv story check`、`mv story record`）

```sh
uv run --no-sync mv story check ledger board2 --out findings.json --strict
uv run --no-sync mv story record ledger board2 --note "採用済みの素材とテイクを記録"
```

通常の `check` は矛盾があれば終了コード1になります。`--strict` では未確認・仮割り・未選択も1になります。`check.json` の `findings` で対象、コマ、期待値、実際の登録値、出典を追えます。画像に写らない特徴を参照資料だけで確定することはできません。`ready` は明示採用と登録情報の照合の結果です。映像の品質や物語の伝わり方は人が確認します。`record` は全カット採用かつ矛盾・未確認ゼロの版のみ、台帳に使用素材・依存先・カメラ・提案FX・テイクを記録します。

`mv --response-json story check` を呼ぶ場合、`ok` は処理を実行できたかを示します。終了コードは `exit_code`、採用状態は `result.ready` を確認します。

## 既存の下書きへ渡す（`mv story draft`）

```sh
uv run --no-sync mv story draft ledger board2 song.wav material --font caption.ttf --provisional
uv run --no-sync mv fx draft material layout --sheet-only --placement-pages --brief
```

原音と画像の指紋を照合し、音源・フォント・原画をコピーします。`cuts.json` と `lyrics.json` を既存の読み手に戻し、コマ境界とカメラを照合します。歌詞と全ショットの画像指定が必要です。仮割りや未確認を含めた試写に限って `--provisional` を明示します。矛盾はこの指定でも通りません。FX候補は `story-receipt.json` に残り、自動適用しません。

`mv fx draft` から始める場合は、素材の歌詞表を直接確認できます。`uv run --no-sync mv story kanji MATERIAL/lyrics.json words --font MATERIAL/fonts/caption.ttf` の書体名は手元のファイル名に合わせてください。演出表があれば、先に演出表から歌詞と引用を確認します。

`story-receipt.json` の `spelling_review` に標準の表記候補数を記録します。表示の際に字形が欠ける全角空白は、横書きでは 1 字幅の透明な余白、縦書きでは空きマスにします。他の欠けは行と位置を確認して、対応する書体に替えてください。

`still` は通常、カメラを止めます。字幕も含めた静止が必要な場合は、1 カット全体に一致する `still` の ID ごとに `--freeze-frame ID` を追加します。全区間に掛かる字幕は動きを止め、一部だけ掛かる字幕は下書きの表示区間を境界まで短くします。字幕全体が消える設定は拒否します。変更前の歌詞、区間の重なり、秒からコマへの丸めの違いは出力の記録で確認できます。

`cuts.json` を直接書く場合は、`move` が `hold` でフェードのないカットに `"freeze_frame": true` を指定します。字幕の開始や終了がその途中にある場合は、先に表示区間をそろえます。

## `mv story compile` で実行用ファイルを作る

採用版または試写用の仮割りを新規フォルダーに書き出します。[実制作で照合した範囲](production-checks.md#絵コンテと拍の変換)は、画像のカット、拍と打点の受け渡し、[既存モデルへの振付移植](production-checks.md#振付と実モデルの受け渡し)です。以下は冒頭の合成例を `projects/story` に作成した場合の例です。

```sh
uv run --no-sync mv story compile projects/story/ledger projects/story/board projects/story/song.wav projects/story/jobs --grid projects/story/grid.json --font projects/story/caption.ttf --dance --xfade-frames 3 --provisional
uv run --no-sync mv fx timeline plan projects/story/jobs/timeline.json
uv run --no-sync mv fx timeline render projects/story/jobs/timeline.json
uv run --no-sync mv fx draft projects/story/jobs/material projects/story/captioned --sheet-only --placement-pages --brief
```

| 出力 | 役割 |
|---|---|
| `timeline.json` と `shot-*.json` | 原音と画像を参照する FX 用のカメラ・つなぎ。字幕は含めません。元のカット境界をコマ単位で再読込して照合します。 |
| `material/` | 原音・画像・カット表。`--font` と時刻付き歌詞があれば、字幕付きの `mv fx draft` 用に書体と歌詞表も加えます。 |
| `sync.json` | カットと拍、小節頭、指定した打点、振付の切出し区間。開始を含み終了を含みません。 |
| `compile.json` | 絵コンテと世界設定の版、仮割りの有無、警告、出力の SHA-256。 |
| `job.json` | `--dance` または `--dance-target` を指定したときだけ作る Terpsichore の振付生成ジョブ。 |

原音・画像の指紋が違う、未選択の画像がある、矛盾が残る場合は出力しません。未確認の試写に限って `--provisional` を指定します。
同じ出力先の上書きや、レンダリング、外部への送信は行いません。境界を拍に丸め直したり、仮割りを採用したりしません。

- `--fx-version` で書き出す fx-shot の版を選べます。既定は 0.3、`auto` はショットごとに、その設定を書ける最も古い版です。新しい版が要る設定を既定のまま使うと、必要な版を示して止まります。`--crf 14` は圧縮の指定（0〜51、既定 18）です。
- EXIF の回転や透過がある画像は、字幕下書きと同じ向きと黒背景の `plate-*.png` を FX 用に用意します。`material` には登録した元の画像をそのまま残します。
- 拍は絵コンテにある解析を使います。`--grid` と `--hits` は同じ音源の `mv audio grid` と `mv audio hits` の記録です。打点ファイルに格子の指紋があればその `--grid` も必要です。補正で曲末を越えた打点は記録された補正量の範囲内に限り `excluded` に分けます。
- `--render-seed 7` は描画用のシードだけを変えます。`--xfade-frames 3` は固定区間に触れないつなぎで、次のカットの先頭から3コマだけ直前の最終姿勢を重ねます。
- `--accent-pulse 0.01` を付けると、強調候補の拍に FX タイムラインで最大1%のズームを加えます。打点ファイルも指定した場合は、前後100ミリ秒以内かつ同じカット内の重なりが終わった後に強打がある拍だけです。静止指定、固定区間、重なり中、口の座標がある画像、寄りが許可されていない箇所を除きます。結果は `sync.json` の `pulses` で確認できます。字幕下書きは元のカメラを使います。発光などの意味が一意に決まらない FX は提案として残します。
- `--font` と `--auto-place` を併用すると [保護枠と明るさによる字幕配置](recipes/auto-place.md)の `auto-layout.json` と `placement.json` を出力します。`mv fx draft` に `--layout projects/story/jobs/auto-layout.json` を渡して試写します。`mv story prepare --auto-place` の場合は従来の `layout.json` に反映し、`sheet/placement.json` に測定値を残します。どちらも `--caption-rescue fit` で四隅と画面に合わせた字組み（縦長画面での縮小や横長画面での2段組みなど）、`panel` で四隅と暗い帯、`fit-panel` で両方を許可できます。

### 編集するファイルと単位

配置を微調整したいときは、採用する配置を `--layout` に渡します。`prepare` は配置案を `layout.json` 一つにまとめます。従来の保存済み `sheet/auto-layout.json` もそのまま読めます。`compile` の出力は `compile.json` に指紋が残るため、手直しする配置は出力先の外へコピーして使います。

| 直したいもの | 編集する入力 | 出力で確認するもの |
| --- | --- | --- |
| 登場人物・画像の取り違え | `world.json` の修正を台帳に提案し、採用する版を選ぶ | `material/bindings.json` のカット ID、画像 ID と依存先。参照情報がある場合に出力 |
| 演出・カット・歌詞の時刻 | `brief.json` または `edits.json` で計画を作り直す | `sync.json` の `shots` と `events`、`material/cuts.json` と `timeline.json` |
| 字幕の位置と暗帯 | `prepare` の `layout.json`、`compile` と `fx draft` の `auto-layout.json`。`line_placements` と `line_styles` は一緒に扱う | `placement.json` の測定値と未決定の理由。`prepare` では `sheet/placement.json` |
| 振付と画角 | 拍表や `target.json` を修正して別の場所へ再変換 | `job.json` は振付の実行用。`sync.json` の `dance.take_frames` は編集に使う区間。`compile.json` は変換時の入力と出力の照合用 |

- **時間**　`beats_s` と `downbeats` は原音の先頭からの秒。映像は0始まりで開始を含み終了を含みません。カットや拍の目印は最近接コマに丸め、ちょうど中間なら偶数側を選びます。`events` はその時刻を含むコマに記録します。例えば30 fps の2.05秒は61.5コマなので、目印は62、所属は61です。新しい拍の目印と振付の強調位置には JSON から読み込んだ秒の十進表記を使います。保存済みの拍と小節頭が両方とも旧版の丸めにだけ一致する場合は、旧版の位置で再現します。字幕は開始秒・終了秒の両方をコマに換算して切り上げます。曲末で目印が映像尺を越える場合は採用せず、端数部分のイベントは最終コマに対応させます。
- **画像**　`faces` と `source_avoid` は EXIF 回転後の原画、`avoid` は出力画面の左・上・右・下を0〜1で示します。原画幅 `W` に対する比率 `u` は、画素中心が整数の座標で `u × W − 0.5` です。`mouth-track.json` の先頭列は出力コマ番号、その後は出力の中心 x・y と幅（px）、角度（度）です。正規化した幅に0.5画素の補正は加えません。
- **暗帯**　`--caption-rescue panel` または `fit-panel` と一緒に、同名の楽節で揃える `--panel-section` か、表示の空きで区切る `--panel-gap-s` を指定できます。[暗帯を揃える手順](recipes/auto-place.md#連続する歌詞の暗帯を揃える)を参照してください。

[境界の回帰テスト](../tests/test_story_boundaries.py)で、回転原画からの字幕・FX・口元の位置、秒からコマへの変換、出力を読み直した配置を照合します。振付の[合成ジョブ](../tools/terpsichore/tests/data/story_job.json)は、書き出す側で値を比較し、受け取る側で実行します。

### 振付の生成と切出し

```sh
uv run --project tools/terpsichore terpsichore run projects/story/jobs/job.json projects/story/take
uv run --project tools/terpsichore terpsichore verify projects/story/take
```

`--dance` には 40〜220 BPM の一定テンポと拍が必要です（テンポが変わる曲は、下の `--dance-tempo measured`）。小節頭があればその位相を使い、拍ごとの立ち上がりや近くの打点から強度を置きます。整数拍の全体を生成し、`sync.json` の `dance.take_frames` にある開始コマ以上・終了コマ未満を元映像と対応させます。拍のずれが半コマを超える場合や全体が 3〜36,000 コマに収まらない場合は変換を中止します。FX だけ作るときは `--dance` を省けます。[Terpsichore](terpsichore.md) は別環境です。実写の観測や衣装の検査は別工程です。

**曲末の減速や拍子変更がある場合**　振付では一定の時計で再現できる範囲を先に確認します。生成側の `job.json` は整数拍です。例えば30 fps、120 BPM、240コマ、先頭の小節頭が0.25秒なら、20拍分の300コマを生成し、`[52, 292)` を使います。

- 拍が半コマを超えてずれると、最初の拍番号（1始まり）、原音の秒、カット ID、最大のずれを表示します。小節頭の位置が拍子に合わない場合は、最初に矛盾する小節頭を示します。どちらも画像の複製や字幕配置の前に停止します。
- 任意の `period_s` は1拍の秒数、`phase_s` は最初の拍の秒数です。BPM からの周期、先頭の拍とのずれをそれぞれ半コマ以内にします。`downbeat_phase` は拍番号を0から数え、`beats_per_bar` で割った余りです。小節頭を毎小節記録できない場合は、その区間の拍子変更を検証できません。
- 等間隔で生成した推定格子では実演の速度変化が分かりません。`estimated: true` や小節頭が疎な場合の注意点は CLI の `dance_notes` と `compile.json` の `warnings` に残ります。変化がある箇所は `--dance-tempo measured` を使うか、音源を一定テンポ・同じ拍子の区間に分け、各区間の先頭から測った拍表と絵コンテで再変換します。FX を先に作る場合は `--dance` と `--dance-target` を省きます。自動分割や音源の伸縮はしません。

**測った拍に付いて行かせる（`--dance-tempo measured`、実験的）**　実演のテンポの揺れや、曲の途中・終わりの加速と減速があるときは、一定の BPM の代わりに、`beats_s` の秒をそのまま `job.json` の `beat_times` に渡します。`--dance` か `--dance-target` と一緒に指定します。省けば `constant`（これまでと同じ出力）です。

```sh
uv run --no-sync mv story compile projects/story/ledger projects/story/board projects/story/song.wav projects/story/measured --grid projects/story/grid.json --dance --dance-tempo measured --provisional
```

- 振付は小節頭から始めます。最初の拍より前と、最後の拍より後は記録がないので、端の拍の間隔で延ばします。足した拍の数は `sync.json` の `dance.tempo.extended_beats`（前・後）と `dance_notes` に出ます。
- ずらす量は整数コマなので、拍の秒は丸めません。`bpm`・`period_s`・`phase_s` は使いません（拍の秒だけを見ます）。
- 拍の間隔が 40〜220 BPM の外なら、その拍を示して止めます。前後の間隔が 1.5 倍以上違う所は、拍の抜けか余りかもしれないので注意に出します。拍子の途中の小節頭は、一定テンポのときと同じく止めます。
- 測った拍の細かい揺れにも、そのまま付いて行きます。拍の検出が正しいかは、ここでは確かめません。曲中で拍子が変わる曲は区間に分けてください。
- 確かめたこと: 合成の拍表（途中で速まり、終わりで遅くなる 16 拍）で変換し、その[ジョブ](../tools/terpsichore/tests/data/story_job_measured.json)を Terpsichore で実行して、どの拍も書いた秒に来ることを数値で見た。実曲では未確認です。

移植先のリグが用意できているときは `--dance-target` を使います。`--dance` を含む指定です。

```sh
uv run --no-sync mv story compile projects/story/ledger projects/story/board projects/story/song.wav projects/story/rig-job --grid projects/story/grid.json --dance-target projects/story/rig/target.json --provisional
uv run --project tools/terpsichore terpsichore run projects/story/rig-job/job.json projects/story/rig-take
uv run --project tools/terpsichore terpsichore verify projects/story/rig-take
```

`target.json` の例です。数値は作例です。対象のリグと画角に合わせて設定してください。

```json
{
  "bind": "bind.npz",
  "profile": "profile.json",
  "camera": [2900, 0.87, 959.5, 539.5, 3.65],
  "pixels": [1080, 1920]
}
```

- `bind` と `profile` はこの設定ファイルのあるフォルダーからの相対パスです。`bind_sha256` と `profile_sha256` でファイルを固定できます。基本42骨と `followers`・`panels` の追加骨、静止位置、足裏、プロファイルを確認します。[移植の入力仕様](../tools/terpsichore/README.md)を参照してください。
- `profile.json` の `wrist_alignment` を `camera` にした場合は `camera` と `pixels` が必須です。画角は焦点距離（px）、高さ（m）、地平線 y（px）、光軸中心 x（px）、距離（m）の順です。`pixels` は絵コンテと同じ幅・高さです。映像からの推定は行いません。`world` と `none` では両方省略できます。
- `target/bind.npz` と `target/profile.json` をジョブの横に複製し、`sync.json` の `dance.target` に指紋を記録します。リグを含む出力一式は非公開で保管します。変換はここまでで `executed` は `false` です。実行後の数値は移植先の `report.json`、衣装は[別の全コマ検査](terpsichore.md)で確かめます。

### 腕や袖が見切れるとき

鎖骨の補正を有効にし、校正済みのカメラを使うときは、`target.json` に次のような `framing` を加えると、移植後にカメラの調整案が出ます。

```json
{"framing": {"margin_px": 27, "threshold_px": 1}}
```

`margin_px` は関節中心と画面端の間に残したい余白です。`threshold_px` はその余白を何 px 超過したら提案を出すかを表します。省略すると0です。上の値は[1体で試した例](evaluations.md#字幕と振付と時刻の受け渡し)です。衣装に合わせて調整してください。

実行後に `report.json` の `retarget.wrist_alignment.framing.advice` を開きます。`whole_edit` は曲の範囲に共通の案、`shots` は調整や確認が必要なカットです。`zoom_out` の焦点距離と地平線を組で使うか、`move_back` の距離に変更するかを選びます。自動適用はありません。袖や指先の外形は画角の計算に含まれません。[再計算と確認の手順](terpsichore.md#画角を変えて試す)に従って実際のモデルでも確認してください。

## 映像を測る（`mv story evidence`）

```sh
uv run --no-sync mv story evidence ledger board reference.mp4 observations.json --scope reference
```

比較用の既存版は `reference`、この計画から描いた映像は `render` と明示します。全コマを復号して公称fpsと総コマ数を確認し、静止指定区間で隣接コマのRGB絶対差の平均を記録します。圧縮の影響や可変フレームレート、人物、演出意図、同期の判断は別途必要です。

## 確かめたこと

動画のカット、`stage`・`effects`・`look`・`auto_moves`、形式 2 の台帳と分岐・合流、`harmony`、自分の辞書、確認ページの取り消し・自動保存・再生は、合成素材と1台の Windows PC の Edge だけで確かめました。実制作では使っていません。

合成例で登録・提案・差し戻し・版の復元、カット割り、矛盾検出、下書きへの受け渡しを検証できます。非公開の1曲でも演出位置と原画を指定した計画、既存の下書き形式への再読込、既存映像の指定区間の測定を確認しました。追加の比較では、最初の試験で参照位置のある3曲の場面境界の平均ずれが13.62秒から8.26秒に縮まりました。
別の3曲でも台本ありで6.10秒から4.84秒に縮まりました。細部の切替は曲により悪化し、原音から拍を
追跡した案は追加3曲で1勝1分1敗でした。原画の確認資料は発行できますが、見えない特徴の承認は人が行います。
[比較条件と限界](evaluations.md#楽節と拍を使った場面配分と切替の比較)を参照してください。
