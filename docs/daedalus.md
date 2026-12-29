# Daedalus で設定画から動く 3D キャラクターを作る

`workflow.daedalus` は実験段階です。縮尺を決めた設定画と断面表を基準に、顔と髪、服、塗りと線、骨と揺れを組み立てます。出力した単一の HTML で、設定画と同じ枠に戻してから直す場所を決めます。

## まず合成人形を動かす

Orpheus のルートで、Python 3.13 と uv を使います。出力先は毎回、新しい名前か空のディレクトリを指定します。

```sh
uv sync --locked --project tools/daedalus
uv run --no-sync --project tools/daedalus daedalus demo projects/doll --detailed
uv run --no-sync --project tools/daedalus daedalus verify projects/doll/take --spec projects/doll/spec.json
uv run --no-sync --project tools/daedalus daedalus replay projects/doll/spec.json projects/doll/take projects/doll/replayed
```

1. `projects/doll/take/viewer.html` を WebGL2 対応のブラウザーで開きます。通信は要りません。正面・横顔・斜めから、目の位置と前髪の隙間、肩や袖の重なりを見ます。「自動回転」を入れると、手を離したまま一周を見られます。
2. 設定画の濃さを上げると正射影の基本姿勢に戻ります。色、影、線幅、法線、ウェイト、形の順に表示を切り替えます。再生中の肩ではヤコビアン法線の有無も比べます。
3. `*_over.png` と `notes.json` の上位の行を開きます。断面や毛束を 1 か所直し、`build projects/doll/spec.json projects/doll/v2` で新しい版を作ります。前の版と同じ角度で見比べてください。

`demo` は合成設定画、マスク、塗膜と設計書も作ります。ファイルの指定方法、組立例とコマンド一覧は [単体版の手引き](../tools/daedalus/README.md) にあります。

## 手元の設定画を使う

頭から始めるなら、設定画をレイヤーに分けた絵から一作目を作る [`daedalus head`](daedalus-drawn.md) が近道です。髪の束・顔・目・角・飾りの線と色を読み、設計書まで書き出します。組むと、まばたきと髪の揺れも付きます。体と服、細部の作り込みは、次からの手順で足します。

元の画像の縮尺、中心、床を先に決めます。読み方は [作り方の部品（craft）の「読み方」](daedalus-craft.md#読み方) にあります。行ごとの幅と前後を測った JSON は断面の入力に、部品ごとの面を持つ NPZ は形の入力にできます（書き方は [単体版の手引き](../tools/daedalus/README.md#座標と断面)）。設定画と層マスクを塗りに転用せず、顔の陰影やレースには作者が用意した仕上げ用 PNG を `materials` の `texture` に指定します。元の解像度で貼り、透かす穴は `alpha_cutoff` で指定します。

- 頭は断面の上に `sculpt` で眼窩、頬、鼻筋、顎の変化を足します。目や眉にも同じ面を指定します。
- 頭頂は `scalp` または `dome`、前髪や外ハネは独立した `strand` を使えます。閉じた断面の幅・厚さ・ねじりと曲線を別々に変えられます。
- 設定画と外形が合っても人形に見えるときは、髪の束・目・布・飾りを [作り方の部品（craft）](daedalus-craft.md) で描き込みます。作る順番、設定画の読み方、見えた物からの直し方をまとめています。全関数の引数・座標規約・推奨初期値は 1 ページの [API 早見表](daedalus-api.md) に集約しています。
- 髪と布の揺れ、立つ・歩く・走る、補助の骨、ついて来る光は、立ち姿と重みができてから [動かす](daedalus-craft.md#動かす) の順で足します。動く例は `tools/daedalus/examples/move_spec.json` です。
- 組んだ絵を見て「なんとなく変」としか言えないときは、[見方の文書](daedalus-method.md) の順に、部品の名前と原因を絞ります。
- 笑顔や怒り、まばたき、母音の口は、立ち姿ができてから [表情を付ける](daedalus-craft.md#表情を付ける) の順で足します。動く例は `tools/daedalus/examples/face_spec.json` です。
- 重ねる服は同じ高さの骨対応を使い、`rig.layer_checks` に検査する頂点の対応を指定します。裾と脚のように頂点が対応しない部品は [面の組を指定](../tools/daedalus/README.md#裾と脚のように頂点が対応しない面) し、`measure TAKE DIR --model3d 実行ファイル` で検査します。`surfaces.json` に `check.penetration` の結果がコマごとに残ります。
- 不透明な紙や横顔の特徴点は `measure TAKE DIR --model3d 実行ファイル` で既存の `check.sheet_match` と `check.face_profile` に渡します。方向ごとの結果と失敗理由を別々に残します。

実素材、設計書、組立コードと出力は Git 管理外の `projects/` に置きます。`take/source` と凍結した一式には入力のコピーが、HTML には比較画像・塗膜・モデルが入ります。これらの共有範囲を先に決めてください。`build.py` は通常の Python として実行されるので、内容を確認できるものだけを指定します。

## 造形、振付、撮影の分担

Daedalus は形・塗り・リグ・揺れと、立つ・歩く・走る、確認用ポーズを担当します。[Terpsichore](terpsichore.md) に `bind.npz` を渡し、生成された `target.npz` を元の設計書の `motion` に戻すと、その骨格で再生できます。`motion.npz` と `motion.bvh` も読めます。ダンスの生成とリグ移植は Terpsichore で行います。
踊る人物を景色の中で動画にするまでの順番は[譜面から、計算だけで動画を描く](recipes/laplace-film.md)にあります。

[model3d](model3d.md) の環境は別に用意します。すでに他の extra も使っている環境では、その指定を残してください。

```sh
uv sync --locked --extra model3d
uv run --no-sync --project tools/daedalus daedalus recipe projects/doll/spec.json projects/doll/recipe.json
uv run --no-sync model3d run projects/doll/recipe.json
```

`external.run` が独立した Python で組み立てます。結果は run の `character/model.glb`、`character/take`、`RunRecord` に残ります。VRM の利用条件を設計書に明記した場合は `check.vrm` も通ります。入力・環境・コードが変わったら新しい工程表を作ります。

## Blender の試写

```sh
uv run --no-sync --project tools/daedalus daedalus blender projects/doll/take projects/doll/light --executable "/path/to/blender" --views all
```

Blender は指定した実行ファイルを別プロセスで起動します。標準では `look.json` を model3d の `look.toon` と `look.lit` に渡します。部位別の線幅と色、肌の影、顔に影を落とす部品、髪のハイライトを設計書から調整できます。別に導入した model3d には `--model3d` で実行ファイルを指定します。

- `model.blend` を開き直した構造と骨の差は `structure.json`、EEVEE の試写は `eevee*.png` です。
- `comparison.html` で「EEVEE と比較」を開くと、その端末の WebGL2 で描いた結果と EEVEE の絵、輪郭の差が並びます。
- `--frame 40` を加えると、ビューアー表示の 41 コマ目を同じ姿勢で比べられます。動作中、顔と横顔の枠は頭の移動に追従します。斜めの顔にも使う場合は対象の枠に `"follow_head": true` を指定します。設定画との比較は常に基本姿勢の固定枠です。
- `comparison*.png` と `blender.json` は既定で CPU の確認画像との比較です。ビューアーで基本姿勢の正面を PNG 保存し、`--viewer-image` に指定すると、その正面を基準にできます。

## 確かめたこと

合成素材でメッシュ、リグ、塗膜、確認画像、HTML、GLB・VRM を含む take を別ディレクトリに再構築し、ファイルをバイト単位で比較しました。配布用 wheel から作った合成人形の設計とコードを凍結し、場所と仮想環境を変えて再生成しました。Python と JavaScript の揺れの比較は 30 fps と 60000/1001 fps の合成例で各 245 コマ、許容差は 0.00002 mm 未満です。

別プロセスの連携は `tools/daedalus/tests/interop.py` で、合成 4 拍を 120 コマで再生し、model3d の受け渡し、再生成照合、Blender 5.2.4 の読み戻しと EEVEE の描画まで確認しました。ローカルの複数の設計でも同じ構成が使えた帯と縁取りだけを共通部品にしました。実素材はテストや配布物に含みません。

2026-12-24 に、作り方の部品（craft）・表情・動きを入れる前の実装（Windows・Blender 5.2.4 LTS・`model3d run`）で、リポジトリ外の異なる体格・髪型・衣装の実キャラクター 3 体（4 ケース）について `build`・`verify`・`measure`・`replay`・`freeze`・`blender`（および `render` エイリアス）・`recipe` → `model3d run` を一貫実行し照合しました（元フォルダーは非改変）。今の実装で同じことを通した記録は、まだありません。craft・表情・動きで確かめた範囲は [作り方の部品の手引き](daedalus-craft.md#確かめたこととまだ無い物) にあります。

- **実キャラ 1（体格 1・ロング髪・ドレスと帯・73 パーツ・827,364 三角形・68 ボーン）**: `measure` 正面 overlap 0.9321（平均 2.89 px）・左 0.9303・背面 0.9171、`replay`・`freeze` とも `identical: true`、Blender EEVEE 試写 `silhouette_iou` 0.9780（`rgb_mae` 7.07、`max_vertex_mm` 0.000061 mm）、`recipe` → `model3d run` 成功かつ GLB バイト完全一致。
- **実キャラ 2（体格 2・短髪・コートとマフラー・33 パーツ・71,710 三角形・68 ボーン）**: `measure` 正面 overlap 0.9555（平均 2.46 px）・左 0.9672・背面 0.9553、`replay`・`freeze` とも `identical: true`、Blender EEVEE 試写 `silhouette_iou` 0.9814（`rgb_mae` 2.70、`max_vertex_mm` 0.000060 mm）、`recipe` → `model3d run` 成功かつ GLB バイト完全一致。キャラ 1・2 共通で帯部品を `daedalus.parts.waistband` へ統合する制作時修正を実施。
- **実キャラ 3・振付 120 コマ・修正前後 A/B 案（体格 3・ロング銀髪・和装着物とペプラム・172 パーツ・270,460 三角形・76 ボーン）**: 基本姿勢＋120 コマ振付（121 姿勢で脚・スカートの交差 0 件・判定不能 0 件）と横顔起伏の修正（B 案で鼻周り `face_forward` が −52.1 → −16.3、`subnasal` が −88.5 → −27.1 に改善。下唇の自動検出点は顎寄りのため目視判断に残す）を比較。両案とも `verify`（88 ファイル）・`replay`・`freeze` が `identical: true`、`blender`（A 案）および `render`（B 案）の frame 40 playback EEVEE 試写で `silhouette_iou` 0.9894（`max_pose_mm` 0.000375 mm・4 コマ抽出）、`recipe` → `model3d run`（`vrm_check` 含む）成功かつ GLB バイト完全一致を確認。
- **実測した限界**: Windows では 260 文字パス上限（`MAX_PATH`）に近い深い出力先で `model3d run` 内の二重一時展開（`.daedalus-*/take/.daedalus-*/take/source/...`）がファイル作成に失敗することがあるため、短い出力パスを使う必要があります。

同じ入力と実行環境でのバイト一致は take が対象です。GPU、ブラウザー、Blender による試写と外部の実行記録は別に比較します。重ね着は指定した対応点での順序、接地は足と床の距離を検査します。任意の面同士の交差や衣装の自然さは目視で確認します。数値は崩れを探す手掛かりです。すべての検査を通っても `accepted` は常に `false` で、作品の採否は人が決めます。

## ボーンごとの距離場で接触を補正する

`daedalus contact` は姿勢を確定した後、独立した鎖と衣装を身体の外に押し出す。
受け側の閉じた三角形メッシュをボーンに固定し、最初に符号付き距離と法線を格子に記録する。
実験段階の機能で、絵の採否は判定しない。

```sh
uv run --no-sync --project tools/daedalus daedalus contact take contact.json corrected --cache fields --jobs 2
uv run --no-sync --project tools/daedalus daedalus preflight take report --surface-plan contact.json --poses corrected/poses.npz --cloth corrected/cloth.npz --camera camera.json --beats beats.json
uv run mv gate preflight report/preflight.json --poses corrected/poses.npz --cloth corrected/cloth.npz --surface-plan contact.json --strict
```

合成リグに合わせた接触計画 `contact.json` の例

```json
{
  "schema_version":"daedalus-contact/0.1",
  "grid_mm":2, "clearance_mm":1.5, "join_mm":2,
  "receivers":{"body":{"parts":["body"],"bone":"Chest"},"arm":{"parts":["upper"],"bone":"UpperArm.L"}},
  "groups":{"sleeve":{"parts":["fabric","lining"],"receivers":["body","arm"],"chains":["cuff"]}}
}
```

- `parts` は `model.npz` の部品名。受け側には法線の向きが外向きの閉じた立体を使う。
  開口部がある場合に限り、受け側に `"enclosure":"two_axes"` を明記すると、直交する 3 軸のうち
  2 軸以上で外向きの三角形に挟まれた格子点を内部とみなす。平板だけでは距離場を作れない。
  重なった複数の皮膜を 1 つの外殻として扱う場合には `"enclosure":"outer_shell"` を選べる。
  有限な 2 軸の最外面を使うので、離れた部品をまとめると空隙まで埋める場合がある。受け側は関節ごとに分ける。
- 受け側が複数の骨に追従する場合は、例えば `"skin_step_mm":4` で静止時の代表頂点の間隔を指定する。
  変形後に最も近い代表点から局所変換を近似して格子を引く。剛体の場合に比べて最近傍の検索が増える。
  衣装の群に `"panel":true` を記すと接触帯で各辺の中点と面の重心も調べ、圧力を頂点へ戻す。
  細い物が面を通り抜ける場合には独立の実表面検査で間隔を狭めて確かめる。
- 布の一部が胴体の中心を越えてしまい、隣接頂点が反対側へ押される場合は、
  その群の受け側の先頭に胴体を置き、`"panel":true` に `"panel_axis":[1,0,0]` のような
  非零ベクトルを加える。先頭の受け側の骨に合わせて静止時の方向を回し、
  距離場の接触帯に入った頂点だけを同じ側へ逃がしてから、通常の法線と面の補正を行う。
  方向は布の取り付け位置に合わせる。指定がない群は従来通り。
  深い貫通で布の伸びや形が変わる可能性があり、補正後の面検査と目視確認は必要。
- 鎖は `skeleton.json` の `chains` または `sway` から選ぶ。鎖を省くと頂点のみを補正する。
  鎖・頂点が重複する群や、別の群を動かす鎖はエラーになる。
- 格子間隔は 1〜2 mm。三線形補間で距離と押し出し方向を求め、隣接する受け側は `join_mm` の範囲だけ滑らかにつなぐ。
  有界な格子の外側を延長しない。`--cache` は任意で、剛体の形状と格子間隔に応じた NPZ を検証して使う。
- `--poses` は補正前の姿勢。既定はテイクの姿勢。`--jobs` の既定は 1 で、骨数の多い群から割り当て、
  空き物理メモリの 6 割と論理 CPU 数で制限する。出力順は群名で固定する。
  `poses.npz` は補正後の骨行列、`cloth.npz` は頂点番号 `ids` とスキニング後に加える `offsets`（コマ数×頂点数×3、m）。
  `contact.json` の距離は格子での近似値。布同士の接触、織り目の伸縮と時間方向の滑らかさは別に確認する。

### 面補正の計算方法

`--backend numpy` が既定。`--backend numba` を選ぶと、格子の 8 点の値と勾配を一度に読み、
隣の骨との結合まで単一スレッドで処理する。曲げた関節では、静止時に並べた支点を囲む箱を
各コマで更新する。箱は近い支点を探すためにだけ使い、貫通の深さは有限の距離場から求める。

```sh
uv sync --locked --project tools/daedalus --extra fast
uv run --no-sync --project tools/daedalus daedalus contact take contact.json corrected --backend numba --cache fields --jobs 2
```

- 初回はコンパイル時間が加わる。追加依存がなければエラーになる。
- 補正方法や Numba と llvmlite の版が変わると `--reuse` による引き継ぎを止める。
  格子の保存形式は共通。補正方法を揃えて並列数を変えたときの全ファイル一致を検査している。
- 支点が等距離なら高速版は元の番号が小さい方を選ぶ。標準版との間では
  同距離の支点や丸めの影響があるため、切り替え時は変形面の検査をやり直す。

### 動作の差し替えと時間窓ごとの再計算

動作ファイルを差し替える場合は、モデルと接触計画を固定して前回の出力を参照する。
姿勢を直接渡す `--poses` と `--motion` は同時には使えない。

```sh
uv run --no-sync --project tools/daedalus daedalus contact take contact.json first --motion motion.npz --cache fields --jobs 2
uv run --no-sync --project tools/daedalus daedalus contact take contact.json revised --motion changed.npz --reuse first --cache fields --jobs 2
uv run --no-sync --project tools/daedalus daedalus contact take contact.json bound --motion target.npz --motion-fps 24 1 --jobs 2
```

- 動作側が持つ毎秒コマ数を使う。時刻情報のない `target.npz` には分子と分母を渡す。
  揺れ骨がある場合は、数値で再構成できる `recast.json` が必要。動作の修正やリターゲットは上流で済ませる。
- 結び目、同じ布、髪と布の間の拘束でつながる鎖は同じ群にする。群ごとに 1 秒の出力に対して
  3 秒の助走と後続 1 秒を読む。先読みは各区間でリセットし、上限を超えた群だけで候補を調べる。
  直前の窓の補正を持ち越さないため、連続通しの揺れと同じ結果は保証しない。
  身体→揺れ→面補正の順で計算し、面補正はその区間の姿勢と受け側が変わった群に限る。
- `contact.json` の `relay` に動作の各コマ、各群が読む骨の変換と時間窓の SHA-256 を記録する。
  区間は先頭を 0 として、助走開始 `warm`、出力 `[first, stop)`、参照終了 `end` で表す。
  再積分があるときは `integration.npz` に面補正前の行列も保存する。
  前回の出力はマニフェストと照合し、不一致なら処理を中止する。
  実装、動作環境、モデル、骨の定義が変わると全計算に戻る。再利用した区間数は標準出力だけに表示する。
- 変更のたびに描画前の検査を新しい姿勢と頂点補正で行い、時間窓の継ぎ目も確認する。
  自動採否は行わない。手順は [動作の変更から中割りまで](parallel-rendering.md) を参照。

### 実表面で補正結果を検査する

`preflight --surface-plan` はバー検査を変形後の三角形との距離検査に切り替える。
`--cloth` を渡すと頂点補正を虹彩検査にも反映する。距離場のキャッシュは使わず、
点が有限な面に囲まれるかを調べて最近接三角形までの距離を測る。5 mm 超の貫入は失敗とする。
既定では頂点と面中心を調べ、`--sample-mm` で三角形の最長辺に応じて標本を追加できる。
標本の間は未検査で、密にすると所要時間が増える。

既定の `--surface-backend numpy` は追加依存を使わない。大きなメッシュでは
`uv sync --locked --project tools/daedalus --extra fast` の後に
`--surface-backend numba` を指定できる。三方向への面の投影を格子で索引化し、
同じ標本の内外と最近接面を単一スレッドで調べる。初回はコンパイルの時間がかかる。
指定した高速版がない場合は中止する。使用した方式は `surface_contacts.metrics.backend` に記録する。
高速版で使う NumPy と Numba は本体や Aether と同じ版に固定した。
旧版の凍結データを再現する場合は同梱のロックを使う。
版を更新する試験では新しい格子の保存先を用意し、補正結果と検査値を再確認する。

このモードでは無支持が 1 コマでもある場合と、死に時間も失敗とする。
関節の局所角速度（`--max-deg-s`、既定 2160 度/秒）と、関節位置の速度の二乗平均の半分
（`--max-energy`、既定 50 J/kg）を調べる。各関節を等質量とした指標なので筋力や実際の体重は推定しない。

## 描画前の骨格と揺れの検査（`daedalus preflight`）

重い再計算や本描画の前に、衝突、キメの虹彩、接地、中割りの危険なコマを数値で調べます。実験段階です。
組立コード、画像、描画、先読みの候補探索を使わず、渡された軌道を一度検査します。姿勢も予定キーも書き換えません。
絵の好みや作品の採否は判定しません。報告の `accepted` は常に `false` です。

合成デモで試すには、次の 3 ファイルを作業フォルダーに用意します。時刻は軌道の先頭から、コマ番号は 0 から数えます。

| ファイル | 合成例 |
| --- | --- |
| `camera.json` | `{"size":[480,552],"origin":[240,18],"scale":1.5}` |
| `beats.json` | `{"frames":[0,12,24,36,48],"accent_frames":[0,12,24]}` |
| `keys.json` | `[0,10,20,35,50,59]` |

```sh
uv run --no-sync --project tools/daedalus daedalus demo projects/probe
uv run --no-sync --project tools/daedalus daedalus preflight projects/probe/take projects/check --camera camera.json --beats beats.json --keys keys.json
uv run mv gate preflight projects/check/preflight.json --poses projects/probe/take/poses.npz --keys keys.json --strict
```

入力は `build` の出力、または `demo` の出力内の `take` です。出力先は入力の外の JSON ファイルかフォルダーです。
後者には `preflight.json` を書きます。使用する数値ファイルだけをマニフェストと照合します。全ファイルの検査には `verify` を使います。

- `--poses` に NPZ か JSON を渡すと、指定した軌道を使います。`matrices` はコマ数 × 骨数 × 4 × 4、骨の順は `skeleton.json` の `names` 順です。静止時の頂点に掛ける剛体行列で、単位は m、上は +Z、正面は −Y です。任意の `names` は骨順と照合します。省略時は収録済みの `poses.npz`、収録がなければ静止 1 コマです。`--fps`、軌道の `fps`（数値または分子と分母の配列）、30 の順に採用します。
- `--camera` は固定の正投影か透視投影です。例の正投影では設計書の縮尺と床の行を使い、原点を `origin` だけずらします。`view` の既定は `front`。直接 `pixels_per_m` を書く場合は `origin` が世界原点の画素位置になります。透視投影の例は `{"size":[400,500],"eye":[0,-4,1],"target":[0,0,1],"focal_px":900}` です。視点と注視点は m、焦点距離は px、主点は既定で画面中央です。カメラがなければ虹彩と中割りは未実施です。
- `--beats` の `frames` は打点、`accent_frames` は虹彩を調べるコマです。コマの配列を直接渡すか `frames` だけなら両方に使います。秒単位なら `{"beats_s":[0,0.5,1],"downbeats":[0]}`、足を選ぶなら `{"beats":[{"frame":0,"foot":"R","accent":true},{"time_s":0.5,"foot":"L"}]}`。秒は最寄りのコマへ丸め、ちょうど中間なら後のコマにします。
- `--keys` は予定している直接描画のコマの配列、または `{"keys":[0,5,9]}` です。未指定なら推奨だけを `info` として出します。指定した場合は推奨コマのうち予定に含まれないものが 1 枚でもあれば警告、`--strict-keys` 併用で不合格です。

### 4 項目の読み方

1. `collision_bars` は `rig.chains` の隣接点を結ぶ線分全体と `rig.capsules` の距離を測ります。数値リグ `recast.json` では、鎖の終端、指定した衝突相手と隙間、両端で半径が違うバーも使います。鎖ごとと全体で最大値と超過コマ数を集計し、重なったコマは全体で 1 回だけ数えます。`--bar-limit-mm`（既定 0.5）超は警告、`--bar-fail-mm`（2）超は不合格です。衝突形状を残していない組立コードは実行しません。
   設計書の `rig.preflight_guides` に例えば `[{"part":"coat","chains":["sideL"]}]` を指定すると、鎖の両端と中点で、変形した部品を Y 軸方向に貫く前後の面に挟まれた範囲への貫入も調べます。単一の閉じた部品に使い、三角形の実幅を越えて外挿しません。全衣装の面同士を調べる機能ではありません。
2. `iris_occlusion` は左右の `iris.L`・`iris.R` が、髪や袖を除いたときに見える範囲を 1 画素あたり 8×8 点で測り、その手前に遮蔽物が来た割合を出します。両眼をサンプル数で加重した率が 0.5% 超、または片眼が 1% 超なら不合格です。部品名や材質名による自動抽出を変えるには、設計書の `rig.preflight` に `{"iris":{"L":["iris.L"],"R":["iris.R"]},"blockers":["sleeve.L","sleeve.R","cap"]}` のように部品名を指定します。透過塗膜の濃さは評価しません。露出がない目は 0% 扱いにしません。
3. `grounding_and_motion` は足とつま先の重みの合計が半分を超す頂点を使います。打点で指定足（未指定なら近い足）の最低点が床から `--ground-limit-mm`（4）を超えて離れるか、両足とも 3 コマ以上続けて支持がなければ不合格です。隣り合うコマで接地し続けた同じ頂点の水平移動を平均し、両足で積み上げます。`--scrub-limit-mm`（100）超は警告です。主要関節の平均位置を重心の近似とし、速さが 30 mm/s 未満、関節角速度の中央値が 10°/s 未満、90 パーセンタイルが 30°/s 未満の 3 区間以上の連続も警告します。
4. `interpolation_risk` は手首、体幹、鎖の先端などの位置を画面に投影します。`key_plan.recommended_direct_frames` は次の規則の和集合、`unkeyed_risk_frames` は予定にない推奨コマ、`events` はその根拠です。区間 i はコマ i から i+1 までです。

| 規則 | 推奨するコマ |
| --- | --- |
| `fast_run` | 45.714 px/コマ以上の各区間の両端 |
| `speed_peak` | 40 px/コマ以上で、同じ点の直前・直後の速さより 4 px/コマ以上速い区間の終点 |
| `predicted_reach` | 直近 3 区間の最大速度と最寄りの予定キーまでのコマ数の積が 80 px 以上のコマ。予定キーがあるときだけ |
| `settling` | 高速区間の後、全点が 16 px/コマ未満の状態が 2 区間続くまでの各終点 |
| `depth_reversal` | 投影した部位の円が重なり、前後が逆転して深度差 8 mm 以上、移動 8 px 以上となる終点 |

報告は `daedalus-preflight/0.1` です。`inputs` にファイルの相対名と SHA-256 を残し、時刻は入れません。
`technical_pass` は不合格行がないことだけを表します。未実施は合格に数えません。不合格なら `fail`（終了コード 1）、材料不足や一部未測定なら `incomplete`、警告だけなら `pass_with_warnings`、それ以外は `pass` です。後の 3 状態は終了コード 0 です。
合成データで、線分の途中の貫入、実幅の外、左右で露出が異なる目、接地の途切れ、停止、投影速度と前後逆転、同じ入力での JSON のバイト一致を確認しました。実制作で残像がなくなることまでは確認していません。

## 原画から歩行を中割りする

固定した正投影の短いカットで `daedalus inbetween TAKE PLAN DIR` を使う。
`build` 済みのフォルダーのファイル一覧とハッシュを確認し、入力の組立コードは実行しない。
例として `tools/daedalus/examples/move_spec.json` の歩行を次の `walk.json` で切り出す。

```json
{
  "schema_version": "daedalus-inbetween/0.1",
  "keys": [20,28,36,44,52,60,68,76,84],
  "view": "oblique", "size": [540,700], "origin": [270,42], "scale": 1.85,
  "px_to_m": 0.0045, "floor_row": 346, "omega": 10.5, "damping": 0.58
}
```

```console
uv run --no-sync --project tools/daedalus daedalus build tools/daedalus/examples/move_spec.json walk
uv run --no-sync --project tools/daedalus daedalus inbetween walk walk.json steps
```

`keys` は元の映像の 0 始まり、両端を含む昇順の 2〜128 枚で、最初と最後の差は 900 コマまで。
`coords` の縮尺と床の行はモデルに合わせる。向きや移動が折り返す瞬間を指定する。
指定した姿勢だけで、関節・鎖と部品ごとの三角形を投影する。
一枚の原画の中で手前の腕に隠れた服も、袖を動かすために別の層で保持する。
画面外は最大 420 画素を使う。中間は原画の頂点の単調三次補間と部品別の 4 画素格子で左右から逆引きする。
格子が裏返ると優先度を 0.5 下げる。頭と腰の相対移動に対する遅れは鎖の重みがある部分だけに掛かる。
原画の時刻で遅れが消えるように、離散化したばねのインパルス応答から外力の二乗和を最小にする。
角振動数と減衰比の既定値は 8 rad/s と 0.6。全間隔が 5 コマ以下なら遅れを省く。

出力は元コマ番号の透過 PNG `frames/`、背景を −1 とする原画の部品番号 `masks/`、
画面座標と親子辺・鎖・揺れ量の `pins.npz`、設定・入力と出力の照合値を持つ `inbetween.json`。
原画自体は補間せず、採否は常に `accepted: false`。
頭・腰の原画での向きの幅か、任意指定の `turn_deg` が 15 度を超えたら 3D 描画に戻す。
原画間で一回転して向きが戻る場合は自動判定できない。
カットをまたぐ映像や、どの原画からも見えない面には使わない。動きが速い足先は追加の原画で確かめる。
回転を含むカットや、原画のコマを決めかねるときは[次の節](#原画のコマをエンジンに決めさせる)の書き方を使う。
[歩行の画素差の測定](evaluations.md#歩行の原画と中間の画素差)も参照。

## 原画のコマをエンジンに決めさせる

take には全コマの姿勢（動きの楽譜）が入っている。`daedalus-inbetween/0.2` は途中のコマの姿勢も使い、原画が要るコマをエンジンが決める。
向きの幅の制限は無く、一回転を含むカットにも使える。原画のコマ番号の代わりに、最初と最後のコマを書く。次は `gaps.json` の例。

```json
{
  "schema_version": "daedalus-inbetween/0.2",
  "first": 20, "last": 84,
  "view": "oblique", "size": [540,700], "origin": [270,42], "scale": 1.85,
  "px_to_m": 0.0045, "floor_row": 346
}
```

```console
uv run --no-sync --project tools/daedalus daedalus inbetween walk gaps.json steps
```

各コマで見えている面の点を原画に投影し、同じ部品が同じ奥行きに写っている画素だけから色を取る。手前の腕の色や、袖の裏と表の色は混ざらない。
同じ部品が 2 画素ほどの隙間で折り重なる所だけは見分けられず、手前の面の色を拾うことがある。
コマを順に進み、次のどれかが上限を超えたら、そこで原画の候補を 1 枚頼む。頼む間隔は動きによって変わる。
最後まで進んだら前後どちらの原画も使えるものとして、ほかの原画で足りる候補を外す。

| `limits` | 人物の画素のうち、数える物 | 既定の上限 |
|---|---|---:|
| `unseen` | どの原画にも写っていない面 | 3% |
| `stretched` | どの原画から取っても 3 倍を超えて引き伸ばす面 | 25% |
| `face` | 材質の `group` が `face` の面だけで数えた、写っていない面 | 3% |

顔は人物の数 % しか無く、半分が欠けても全体の割合にはほとんど出ないので、分けて数える。人物の画素の 0.5% より小さい顔は見ない。
`keys` に書いたコマは、検算の結果に関係なく原画にする。
前後の原画は、時刻の近さと、面がどれだけ正面を向いているかで混ぜる。どの原画にも写っていない所は、同じ部品の最も近い画素の色で埋め、`unseen` に数える。
画面の端に小さく見えるだけで、どの原画にも写っていないコマは、原画の平均の色で塗って同じように数える。

出力は、全コマの `frames/`、頼んだ原画の `drawings/` と `inbetween.json`。`asked` が頼んだコマ、`checks` が上の表の順に並べたコマごとの割合、`over` が上限を超えたコマ。
原画を選ぶ計算は縮小した絵の点を使うので、最後に等倍で数え直した値を記録する。採否は常に `accepted: false`。

### 描いた絵を渡す

take の塗りをそのまま使うなら、全コマを 3D で描く方が速い。この経路は、手描きや別の描画など 1 枚の手間が大きい絵を使い、枚数を減らすためにある。
1 回目の `drawings/` を下絵にして、同じ寸法の PNG を同じ名前（`000030.png` など）でフォルダーに置き、もう一度実行する。頼むコマは絵の中身では変わらない。足りない絵があれば、名前を並べて止まる。

```console
uv run --no-sync --project tools/daedalus daedalus inbetween walk gaps.json painted --drawings drawn
```

輪郭線を描いた絵には、1 回目から `"line": {"width": 4, "ink": "#28181e"}` を足す（幅は画素）。
輪郭は面ではなく見る向きに付くので、原画の輪郭の近くは色に使わず、各コマの輪郭に線を引き直す。その分、頼む原画は少し増える。
リボンのように、どこも線より少し太いだけの材質は、真ん中の画素だけを色に使う。
透明な画素は、写っていない面として数える。

面の外にはみ出した毛先や飾りは、間のコマに残らない。表情と視線は take の姿勢に入らないので動かない。正投影だけで、遠近の付いたカメラには対応しない。
[枚数と画素差の測定](evaluations.md#原画を頼むコマをエンジンが決めたときの枚数と画素差)も参照。

### 透視投影の原画計画を描画前に決める

`daedalus-inbetween/0.3` は 3D 描画に渡す撮影時刻と投影点を作る。絵や見本映像を読まず、
`--drawings` を受け付けない。合成リグでの検証段階で、画質や採否を判定しない。

```json
{
  "schema_version": "daedalus-inbetween/0.3",
  "camera": "cameras.json",
  "poses": "simulation/poses.npz",
  "keys": [],
  "reach_px": 60,
  "view_deg": 20,
  "bend_px": 4,
  "turn_deg": 25
}
```

```sh
uv run --no-sync --project tools/daedalus daedalus inbetween take project.json curve
```

- 入力は計画のフォルダー内に置く。`poses` を省くと take 内の `poses.npz` を照合する。
  カメラは `model3d-cameras/0.1`、単位は m。撮影時刻 `T` は 1 始まりで、姿勢と同じ
  毎秒コマ数の連続した 2〜901 コマ。先頭と末尾、`shot_id` または `x_shot_id` の変わり目の
  両側、任意の必須時刻 `keys` は必ず残す。カメラの後方に投影点がある場合は中止する。
- 体幹や頭が 1 コマで `turn_deg` 以上回る区間の両端を固定する。残りを最長
  `max_gap`（既定 2.5 秒の切り上げ、上限 120 コマ）に区切る。
  各関節が `reach_px` 以内で、カメラから見た向きが `view_deg` 以内なら近い原画で
  覆えるとみなす。0.2 と同じ選択と間引きで全体の 97% 以上と頭・首を覆う。
  投影点の軌道が両端の直線から `bend_px` を超えて離れる箇所を分割し、速度・静定・
  奥行き逆転の検査が求める時刻も加える。頂点の可視面積や生成画像の誤差は測らない。
- 既定の `"window":"cover"` に対して、`"window":"adjacent"` は、実際に中割りに使う
  直前・直後の原画だけで同じ範囲を覆えるか調べる。必須時刻と速度・静定・奥行き逆転の
  時刻を先に固定し、区切った窓ごとに投影軌道の許容差を守る最少枚数の経路を選ぶ。
  同数なら規格化した軌道誤差の二乗和、次に直前の時刻が小さい経路を選ぶ。
  予測移動距離で原画が増えたら、追加で分かれた区間も再検査する。
  `adjacent` では省略時の `reach_px`、`view_deg`、`bend_px` は順に 80、30、16。
  頭と首とその補助点は `bend_px` を最大 4 px に抑える。両方式の比較では同じ上限を明記する。
  全カットの最少枚数や、衣装の実際の露出を保証するものではない。
- `curve/keys.json`（`aether-key-plan/0.1`）に撮影時刻、寸法、毎秒コマ数、入力と投影点の
  SHA-256 を残す。`curve/anchors.npz` の `anchors` は各コマの各点の画面 x・y（px）と
  正の奥行き（m）。`bones` は各点の骨番号で、関節のほか、数値リグの鎖の先端や
  頭・胴の回転を追う補助点を含む。補間には途中の全コマの軌跡を渡す。
  全姿勢に対応するカメラを使う場合、描画前検査にも同じカメラとこのキー計画を渡せる。
  カメラ・モデル・姿勢・投影点・骨格の照合値と、数値リグの有無と照合値を確認し、
  先頭を 0 とする検査番号に変換する。骨の静止位置や鎖の先端が変わったら原画計画を作り直す。
  従来の番号一覧は引き続き 0 始まり。

```sh
uv run --no-sync --project tools/daedalus daedalus preflight take checks --poses simulation/poses.npz --camera cameras.json --keys curve/keys.json --strict-keys
uv run mv gate preflight checks/preflight.json --poses simulation/poses.npz --keys curve/keys.json
```

描画側の使い方は [部位の重なりと線の太さを保つ](aether.md#部位の重なりと線の太さを保つ) にある。

## 多方向の設定画で演技する

`uv run --no-sync --project tools/daedalus daedalus perform plan.json out` で
コマごとの PNG、`motion.npz` と `performance.json` を作る。
撮影済みの参考動画や組立コードは読まない。素材はすべて設計書のあるフォルダー以下の相対パスで指定する。
設計書の `schema_version` は `daedalus-performance/0.1`。寸法は画素、原点は左上、コマ番号は 0 から。
`tools/daedalus/tests/test_performance.py` の `score` が、設定画を含む最小の実行例。

| 項目 | 指定 |
| --- | --- |
| `size`, `frames`, `fps` | [幅, 高さ]、2〜916 コマ、毎秒 1〜120 コマの整数 |
| `poses` | 先頭と最終を含む昇順の 2〜128 キー。各キーに `frame`、必要な制御値だけを指定。省略した成分はゼロ |
| `shots` | `start`、`view`、背景の `bg`、人物の高さ `height`、靴底 `sole_y` を持つ昇順のカット。先頭は 0 |
| `front`, `side`, `spin` | カットで使用する設定画だけを登録。各項目に `file` が必要 |
| `beats` | 任意の UTF-8 CSV。`time_s,type` の秒数と種別、任意の `label,strength`。拍と区間、キックの表裏、スネアと最後の打点（`final_hit`）を記録し、強さ 0〜1 で光を制御 |
| `opening`, `blinks` | 開眼までのコマ数、[中心コマ, 半幅] の列。上まぶたを下ろす。口角はカットの `smile` で指定 |

30 fps で 30.5 秒の映像は `frames: 915`、最後の姿勢は `frame: 914`。
拍表の 29.900 秒は 897 コマ目に入る。30.500 秒の打点は映像の終了時刻なので含まない。
その打点自体も表示して検査する場合は 916 コマにし、最後の姿勢を 915 に置くと 1 コマ分長くなる。
`final_hit` はキックのないコマにも指定できる。同じコマにキックがあれば、
その表裏を反映した後の強さと `final_hit` の強さの大きい方を使い、光を二重に加えない。

姿勢は `shift` が骨盤の移動、`leg.L` と `leg.R` が足首の移動で、単位は m。
`hips`、`spine`、`neck` は [ヨー, ピッチ, ロール]、
`arm.L` と `arm.R` は [上げ, 前出し, 肘曲げ]、単位は度。連続する一回転は 0 から 360 まで角度をほどいて書く。
3D の姿勢と足首 IK を解き、呼吸（`breath_s`、既定 3.6 秒、0 で停止）を加味する。
長髪 5 束と両耳の房の計 7 鎖を標準人形の胴体に対して解く。
`lookahead` の設定と `rate` は揺れの計算と共通で、本計算には 240 Hz 以上を使う。
`wind` は終了を含まない `range` と 2 成分の `velocity` の列。
`motion.npz` の `xyz` は関節位置、`tips` は頭に対する鎖末端の初期値からの変位、
`lag` は原画に着地するばねの画面方向の変位で、単位は m。

- 正面は A ポーズの透過画像。`joints` は `Hips` から `Head` の体幹と左右の肩・肘・手・脚・足先の登録点。
  `sleeves` は L と R 各々の袖と手の輪郭多角形。`top`、`sole` は頭頂と靴底の行、`pivot` は中心列。
  必要に応じて背面の髪の `backing` に `polygon` と色見本の矩形 `swatch`、
  消す輪郭の `trim` と肩の補填用 `shoulders`（多角形 `box` と転写元の行 `row`）を指定する。
  肘をまたぐ接線角を積分して腕の幅を保ち、手の 3D の奥行きで左右を重ねる。
- 横は白い紙から一人を切り出す `box` を [左, 上, 右, 下] で指定。
  正面と横の `face`、`eyes` の各楕円は [中心 x, 中心 y, 半径 x, 半径 y] で横は切り出し後の座標。
  髪の揺れは顔の楕円内で切る。
- 回転は正面から 45 度ずつ並べた 8 個の `boxes`。
  頭頂付近とブーツの中心で登録し、円筒の短縮、輪郭と局所的な輝度差から双方向の変位を求める。
  折り返しを抑えて切り替える。大きな遮蔽変化では近い向きの絵を優先する。
- カットの `centre_x`、`height`、`sole_y`、`zoom`、`pan`、`tilt` は固定値か開始・終了の 2 値。
  `foreground` に追加の `file`、`outline`、`width`、`x`、`y` を指定すれば人物の足場を置ける。
  `fx` は任意で `rain` または `petals`。手前の粒は瞳のマスク（回転中は頭部の帯）を全画素で除外する。

`performance.json` には素材と出力の照合値、全コマの RGB を順に連結した SHA-256、揺れの検査、
保護領域と除去した画素数を記録する。音声は出力に含めない。必要なら本体の動画書き出し段階で利用可能な音声を付ける。
3D の数値は標準人形に対する検査で、描いた袖や隠れた手足の正しさは人が検収する。
[5 カットの検査記録](evaluations.md#多方向の設定画による五カットの検査)も参照。

## 別衣装の動作と接写を再生成する

```sh
daedalus recast TAKE LEDGER BODY PROFILE CAST
```

信頼できるモデルの設計書に `"recast": true` を加えて `daedalus build` すると、
鎖、衝突棒と揺れの係数を数値だけで保存する。Python の関数を呼んで衝突を求める
モデルには使えない。再演時には保存済みの骨組みとメッシュを使い、組立コードを実行しない。
`BODY` は [terpsichore recast](terpsichore.md#演出台帳を新しい体格に合わせる) の出力。
同じ台帳、モデル、[設定](decompile.md#衣装と体格を替えて全カットを再演する)を渡す。

- `collisions` の各項に、モデルで宣言した `bar`、検査する衣装の部品名の配列
  `cloth`、衝突棒を作るときに足した余白 `clearance_m`（m）を指定する。
  棒の半径から引く量なので、実際の身体の半径まで削らない。裾飾りも別部品なら列挙する。
  三角形の頂点、辺、面内部を、端から端へ半径が線形に変わるカプセルと照合する。
  検査対象は指定した組と出力コマに限り、コマ間や自己衝突は対象外。
- 別のカットの速度や補正値を引き継がず、各カットの中で先読みする。
  基準の物理演算で侵入を見つけた区間で 120 Hz の軌道と 27 通りの応答を調べる。
  上位 3 案を 240 Hz の軌道で評価し、必要なら制約付き最小二乗と局所的な細分化
  （480 / 960 Hz）を使う。応答の評価では保存した軌道を共用する。未解消なら出力を止める。
  補正を弱めるときに別のコマで侵入したら、そのコマまで補正を保って前後を再検査する。
  カット内の最初の対象を `frames`、追加した対象を `expanded_frames` に記録する。
  解消できないときは台帳でのコマ番号（0 始まり）、衝突棒とボーンの名前をエラーに示す。
- 登録した衝突棒について、布の面の侵入と、揺れ物の鎖が余白に入った量を別々に検査する。
  `max_mesh_inside_mm` は補正後の面の侵入量、`max_chain_inside_mm` は補正後の鎖の値。
  面は 0 mm（数値許容差 1e-8 mm）、鎖は `lookahead.limit_mm`（既定 0.5 mm）以内が必要。
  `sway.lookahead` は衣装の補正に入る前の記録なので、補正後の値と異なることがある。
  `hair_chains` で揺らす毛束、`spin_shots` で広がりを評価するカットを選べる。
- `physical.npz` は物理姿勢、`poses.npz` は末端の遠近を誇張した描画姿勢。
  身長比を反映した `cameras.json` と、接地・貫通・補正の記録 `recast.json` を出す。
  `closeup_25d` は `portrait.layers` の各 `parts` をモデルから正面投影して
  RGBA と奥行きを揃え、カットごとの表情と角度を渡す。登録した瞳や顔が空のときは
  部品名、画像の大きさ、原点と縮尺を確認する。

## 少数の顔の原画から中割りを作る

```sh
daedalus drawings closeup.json OUT
```

顔の寄りのように見えている面がほぼ変わらない **1 カット** 用です。静止画の置き場所と
目印を渡します。中間コマや動画を入力する場所はありません。全身の回転や大きく
視点が変わるカットには `perform` の多方向の設定画や 3D の描画を使います。
Daedalus のモデルから点や輪郭を自動投影する場合は `inbetween` を使えます。

下は 160×120 の原画 2 枚を使う例です。文字、手、閉眼、毛束は省略できます。

```json
{
  "schema_version": "daedalus-drawings/0.1",
  "fps": 24, "last": 12,
  "strands": [{"radius_px": 6, "gain": 1.1, "pendant": true}],
  "keys": [
    {"frame": 0, "image": "drawing-a.png",
     "head": [[56,40],[97,40],[76,53],[68,62],[84,62],[76,74]],
     "body": [[76,82],[34,104],[120,104]],
     "strands": [[[115,30],[117,48],[116,70]]]},
    {"frame": 12, "image": "drawing-b.png",
     "head": [[65,42],[106,44],[85,56],[76,65],[92,66],[84,77]],
     "body": [[81,84],[38,105],[125,106]],
     "strands": [[[124,34],[122,52],[120,74]]]}
  ]
}
```

- 設定ファイルからの相対パスで、同じ画面に位置を合わせた原画を 2〜96 枚指定します。
  番号は昇順で、先頭は任意の非負整数です。最後の原画から `last` までは絵を保ちます。
  1〜120 fps、最長 901 コマ。座標は原画の左上を原点に右と下が正の画素単位です。
- `head` の順は画面左・右の目、鼻、左・右の口角、あご先です。`body` は首元や両肩など
  全原画で順序と個数の揃った目印です。`outline` には人物の輪郭の多角形を指定できます。
  体に対する頭の移動でばねを動かし、全原画でずれがゼロになるよう外力を逆算します。
  `omega` の既定は 8 rad/s、減衰比 `damping` は 0.6。5 コマ以下の間隔では遅れを加えません。
- `strands` には毛束ごとの影響範囲と遅れの倍率を指定します。各原画に対応する
  根元から先への点列を同じ点数で置きます。`pendant: true` の房飾りは根元・中間・先端の
  3 点です。投影長を補間し、ばねのずれを加えたあと元の長さに戻します。
- 閉眼の原画に `"closed": true` を付けます。開閉の時刻を絞るには最上位に
  `"transitions": [[8,12]]` のように 1 組の原画内の範囲を指定します。
  `hand` は手の輪郭の多角形です。手のない原画を 1 枚以上用意します。指を動かすときは
  両方の原画の `hand_pins` に手首、指の関節、指先などの対応点を同じ順で指定できます。
  `"fingers": [[2,3,4],[5,6]]` のように最上位で指ごとの点番号を根元から順に
  0 始まりで指定すると、節の投影長を保ちながら短い側の角度を通って指が伸びます。
- 焼き付いた文字を消す原画には `"erase": [左,上,右,下]` を指定します。
  右と下は範囲外です。先頭の絵は文字を消した状態で用意します。前の原画を
  体に合わせて逆引きし、矩形の外周だけで衣装の線を照合して位置と色のずれを
  内側へ滑らかに伝えます。衣装が隠れたまま
  の場合などは描き足しの調整が必要です。新しい文字は最上位の
  `"captions": [{"image":"title.png","xy":[32,84],"start":8,"rise":3}]`
  のように透過画像で重ねます。明転には `"fade":{"start":10,"stop":12,"level":255,"power":1.7}`
  を指定できます。
- 顔を保護して 4 px 間隔のメッシュで逆引きします。`match: false` で濃淡による微調整を
  省略できます。画面の端や重なる指は推定を含むので目視してください。
  出力は 1 始まりの `frames/*.png`、最後の原画までの位置と遅れ `anchors.npz`、
  入力と全出力のハッシュ、コマと原画番号の対応、両側とも届かず補った画素数を含む
  `drawings.json` です。`accepted` は人による採否の確認まで `false` です。

## 両袖と足裏を合わせる

旋回を含む一つのカットを扱う実験用の経路。まず振付側で `daedalus.physics.drape` の
`turn_patch` と `free_elbow` を必要な側に使う。前者は太腿から爪先までのローカル回転を
接地中の足裏に合わせ、後者は肘が胸の前を横切る時に鎖骨と腕を動かして手首の位置を保つ。
回転は xyzw、距離は m。支持する足の裏の点・爪先の重み・回転区間や関節の位置は振付側で渡す。
足先が届かない場合は動作を見直す。勝手に脚の長さを変えない。

次に主カットの `ctx.sway(...)` の後で、役割を割り当てる関数を登録する。
`profile` は下記の `Profile`、`probes` は同じメッシュから作った
`daedalus.recast.probes.IrisPair`（前髪の障害物名は `fringe`）。
`beats` は両目を検査する 0 始まりのコマ番号を重複なしの昇順で渡す。

```python
from daedalus.physics.drape import Plan

def fit(skeleton, sway, mesh, fps):
    return Plan(profile, camera=probes, beats=tuple(beats))

ctx.sway_drape(fit)
```

- `Profile` の左右には `Side` を 1 件ずつ置く。袖の鎖は片側 8 列、根元から各 4 リンクを骨順に連続させる。
  表・裏の袖と、腕・上腕の面を分ける。片側に 3 リンク以上の横髪を 2 束、こめかみに 1 束を割り当てる。
  前髪は 1 束 2 リンクまで。後ろ髪、裾、脚、胴の担当名も指定する。異なる部品にまたがる三角形は使えない。
  配列の順と部品の対応は `tools/daedalus/src/daedalus/physics/drape/profile.py` にある。
- 無風、1 周、物理 240 Hz、1 コマが物理の整数ステップ、主カットは 2 コマ以上。
  歩行の風、髪の波、`sway_clearance` との併用はできない。初めに指定した身体の動作を固定し、
  前髪、左右の袖、長髪、下半身の候補を部位ごとに絞る。体の動作も固定したまま補正したい場合は、
  振付側の足裏・肘の変更を省く。別の体格には関節と表面の対応を合わせ直す。
- `poses.npz` には骨の動きが入る。表面の補正は `cloth.npz` の整数頂点番号 `ids` と
  `offsets[コマ, 番号の位置, 3]`。スキニング後の世界座標に m 単位で 1 回だけ足す。
  GLB や骨だけではこの差は表現できない。試行と補正後の瞳の測定は `drape.json`
  （`sway-drape/0.1`）に残る。`accepted` は常に `false`。
- 同じ処理を配列で使う入口は `drape(sk, sw, model, fps, body, plan)`。
  数値ループは通常の Python でも動く。`build(specialize)` で手元の数値コンパイラを指定する場合は
  演算の並べ替えを切り、同じ環境で再生成を照合する。大きいメッシュは時間がかかる。
  `daedalus.recast.lattice.Lattice(mesh, garment, shell)` に調べる側と相手の部品名の組を渡す。
  `sample(matrices[t], offsets=(ids, offsets[t]))` で各コマの動いた三角形を標準 5.5 mm 間隔で調べ、
  0.3 mm を超えた箇所の周りを 1 mm に細分する。開いた面、検査点の間、コマの間にある交差は見逃し得る。

顔の寄りを別に作るには `daedalus.drawings.frontal.insert` に正面の原画、マスク、顔・髪・胴の投影点、
`fps`、出力の `size` とコマごとの閉眼量 `closure`（0 から 1）を渡す。投影点の先頭 1 行は位置合わせ用。
明るい肌と暗いまつ毛を使ったほぼ水平な両目を想定している。向きを大きく変えるカットは 3D で確認する。
