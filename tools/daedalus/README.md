# Daedalus

Orpheus 用のローカル造形ツールです。成熟度は `experimental`、配布名は `orpheus-daedalus` です。設定画の画素を基準に、メッシュ、塗膜、骨、揺れ、比較画像と WebGL2 ビューアーを同じ設計から作り直せます。

## 試す

ここでは `tools/daedalus` で実行します。Python 3.13 と uv を使います。基本依存は NumPy、SciPy、Pillow です。新しい出力先か空のディレクトリを指定します。

```sh
uv sync --locked
uv run --no-sync daedalus demo ../../projects/doll --detailed
uv run --no-sync daedalus verify ../../projects/doll/take --spec ../../projects/doll/spec.json
uv run --no-sync daedalus replay ../../projects/doll/spec.json ../../projects/doll/take ../../projects/doll/again
```

`take/viewer.html` を WebGL2 対応のブラウザーで開きます。ネット接続は要りません。ドラッグで回転、ホイールで拡大、スペースで再生・停止、数字の 1〜8 で表示モードを選べます。「息づかい」で立ち姿が息をし、「自動回転」で 12 秒に 1 周します。設定画の濃さを変えると基本姿勢の正射影に戻ります。絵は、設定画の枠の外も、窓の端まで描きます。重ねる設定画と、保存する PNG は、枠のままです。影や線、法線補正、揺れを切り替えて原因を切り分けてください。

- `demo` は合成設定画と目・まつ毛などの層マスクも生成します。`--detailed` で高精細塗膜、透かし模様、顔の起伏、自由曲線の髪、左右の斜めカメラを加えます。
- ソース一式には小さな [設計書](examples/spec.json) と [組立コード](examples/build.py) もあります。`uv run --no-sync daedalus build examples/spec.json ../../projects/mini` で外部素材なしに組み立てられます。この例は紙の照合を省いています。
- 髪・目・布・飾りを描き込んだ見本は [設計書](examples/craft_spec.json) と [組立コード](examples/craft_build.py) です。`uv run --no-sync daedalus build examples/craft_spec.json ../../projects/craft-doll` で 40 秒ほどかかります。使っている部品は [作り方の部品](#作り方の部品craft) にあります。
- 表情 8 つと母音 5 つ、まばたきを付けた粗い頭は [設計書](examples/face_spec.json) と [組立コード](examples/face_build.py) です。`uv run --no-sync daedalus build examples/face_spec.json ../../projects/face-doll` で 10 秒ほどかかります。ビューアーの「表情」の欄で切り替わり、`uv run --no-sync python -m daedalus.craft.stills ../../projects/face-doll ../../projects/face-doll.png` で全部の顔が 1 枚に並びます。
- 髪と袖と裾を揺らして歩く人形は [設計書](examples/move_spec.json) と [組立コード](examples/move_build.py) です。`uv run --no-sync daedalus build examples/move_spec.json ../../projects/move-doll` で 30 秒ほどかかります。補助の骨を全部付け、光がついて回るビューアーで開きます。
- 組立コードをブロックに分け、粗い殻で動きを決めてから細部を入れる見本は [設計書](examples/block_spec.json) と [組立コード](examples/block_build.py) です。`uv run --no-sync daedalus look examples/block_spec.json ../../projects/block-look --ledger ../../projects/block-ledger` で影の付いた絵が並び、コードを直して別の出力先でもう一度回すと、変わったブロックだけを作り直します。
- 設定画をレイヤーに分けた絵から頭を読む見本は [架空のキャラの絵](examples/layers.py) です。`uv run --no-sync python examples/layers.py ../../projects/toy`、`uv run --no-sync daedalus head ../../projects/toy/kit.json ../../projects/toy-design`、`uv run --no-sync daedalus build ../../projects/toy-design/spec.json ../../projects/toy-take` の順で、合わせて 2 分ほどかかります。できた頭は、まばたきをし、髪が揺れます。
- 実際のキャラの素材と設計、生成物は Orpheus の Git 管理外の `projects/` に置きます。`take/source` と `freeze` は入力一式を含みます。単一 HTML にも設定画の比較枠、モデル、塗膜と動きが入ります。

## コマンド

以下の `SPEC` は設計書、`KIT` はレイヤーの場所を書いた `kit.json`、`TAKE` と `REF` は `manifest.json` のある完成ディレクトリです。コマンドの前に `uv run --no-sync daedalus` を付けます。

| 引数 | 用途 |
|---|---|
| `demo DIR [--detailed]` | 合成入力と `DIR/take` を作り、照合して検査する |
| `build SPEC DIR [--ledger LEDGER]` | 入力を保存し、設計書の指定に従って `DIR` に組み立てる。`--ledger` を付けると、変わったブロックだけを作り直す（できるファイルは同じ） |
| `look SPEC DIR [--ledger LEDGER] [--views front …] [--poses rest tour main:40 …] [--height 720]` | 影と輪郭線のある絵を、姿勢ごとに描く。画素ごとの部品名と、設定画からはみ出した所・空いた所にある部品名も出す（[手引き](../../docs/daedalus.md#変わった部位だけ作り直す)） |
| `crops KIT DIR` | 設定画から正面・横顔・目を切り出し、レイヤー分解の依頼文（`image-job/0.1`）を `DIR` に書く。送信はしない |
| `head KIT DIR` | レイヤーに分けた絵から頭を読み、設計書・表・確認用の絵を `DIR` に書く。続けて `build DIR/spec.json` で、まばたきと髪の揺れまで付いた頭を組む（[手引き](../../docs/daedalus-drawn.md)） |
| `inbetween TAKE PLAN DIR [--drawings DIR]` | 少ない原画から間のコマを描く。原画のコマを指定するか、検算が通らない所だけエンジンに頼ませる。`--drawings` で、頼まれたコマに自分で描いた絵を渡せる（[手引き](../../docs/daedalus.md#原画から歩行を中割りする)）。[陰の付いた絵](../../docs/daedalus.md#陰の付いた絵を渡す)は、光の向きを逆算して陰を付け直す |
| `score PLAN DIR` | [合成例](examples/score.json)のように揺れの観測点から編集用の `score.json` を作る。1.0 では因果前進射撃・確定境界 `settled_until`・保護ピン辞書外検知と任意の 3 枝控えソルバにも対応する（[手引き](../../docs/daedalus.md#接触を考慮して譜面を推定する)）。実験用で、姿勢の置き換えや立体接触検査は行わない |
| `measure TAKE DIR [--model3d PATH]` | 設定画と重ねて `*_over.png` と `notes.json` を作る |
| `verify TAKE [--spec SPEC]` | 設計コードを実行せず、保存した入力、エンジン、環境、成果物と形・骨・重ね着を検査する。凍結先のフォルダーも指定できる。`--spec` は元ファイルも照合する |
| `replay SPEC REF DIR [--model3d PATH]` | 新しい場所に組み直し、マニフェストを含む全ファイルを比較する |
| `freeze SPEC REF DIR` | 再生成の一致を確認してから、入力・完成品・ソース・ロック・環境記録を移動できる形に固定する |
| `blender TAKE DIR --executable PATH [--model3d PATH] [--views all] [--frame N]` | 新しい Blender プロセスで読み込み、線と影を付けた `model.blend` を開き直して EEVEE で試写する。`render` と `--blender` も使える |
| `recipe SPEC OUT.json` | model3d の `external.run` から、現在の独立環境を使う工程表を生成する。既存ファイルは上書きしない |

通常の結果は JSON です。正常終了は 0、`replay` の食い違いや計測の部分失敗は 1、入力・実行エラーと、`verify` が見つけた食い違いは 2 です。採否の欄は常に `accepted: false` です。輪郭や色の差の大小で人の判断を置き換えません。

## 設計書と入力

`schema_version` は `daedalus-spec/0.1` です。`coords`、`materials` と、`parts` または `recipe` を用意します。ファイルはすべて設計書のディレクトリ以下に置き、`/` 区切りの相対パスを使います。`files` に名前とパスを登録すると、断面表・設定画・マスク・動きなどを名前で参照できます。`recipe` と `texture` は相対パスも直接指定できます。設計書の保存名 `spec.json` は入力名として予約されています。

```json
{
  "schema_version": "daedalus-spec/0.1",
  "coords": {"px_to_m": 0.004, "floor_row": 360},
  "sections": {
    "bell": [[105, 18, 14, -14], [154, 35, 24, -22], [210, 54, 34, -33]]
  },
  "materials": {
    "cloth": {"group": "body", "color": "#184562", "marks": [
      {"shape": "band", "at": [0.87, 0.95], "color": "#ffaf41"}
    ]}
  },
  "parts": [
    {"type": "loft", "id": "coat", "section": "bell", "material": "cloth",
     "options": {"rows": 32, "sides": 48, "thickness_px": 1.0}}
  ]
}
```

`recipe` を指定すると `assemble(ctx)` が部品の列を返します。`ctx.spec` は設計書、`ctx.coords` は座標変換、`ctx.section(name)` は補間した表、`ctx.make(description)` は低水準の組立、`ctx.skeleton` は基本姿勢の骨格、`ctx.picture(name, pixels)` は組立コードで塗った絵の登録です。辞書と `PartMesh` を混在させられます。設計書の `parts` も使う場合は `yield from ctx.spec["parts"]` を書きます。

**組立コードは信頼できるローカル Python に限ります。** `build`、`replay`、`freeze`、生成した工程表の実行は Python コードを実行します。素材は `ctx.design.file(key)` で参照し、入力はすべて `files` に登録します。時刻、外部ファイル、乱数やネットワークに依存するコードの再現性は保証できません。

### 座標と断面

- 点は `[across, forward, row]` です。キャラの左、正面、下が正です。メートル座標は `[across, -forward, floor_row-row] × px_to_m` で、上は +Z です。設定画に上余白がある場合は `rig.crown_row` に実際の頭頂の行を入れます。
- `sections` の値は `[row, half, front, back, cheek?, center_x?]` の昇順の表、またはヘッダーなし CSV の登録名です。`back` は前後軸の符号付き座標です。幅は半幅、`cheek` の既定値は `front`、`center_x` は 0 です。PCHIP で補間し、表の外では端の値を使います。
- 行ごとに測った JSON を `files` に登録すると、`{"reading":"登録名","start":90,"end":150,"span":0}` で断面にできます。`body.views.front` に `row` と、行ごとの `[左, 右]` の区間を並べた `spans`、`body.views.left` に `row`・`left`・`right` を書きます。`span` は何番目の区間かです。この JSON を画像から作る道具は付いていません。頭の拡大図は `coords.register_head` で目と顎の高さから倍率と原点を決められます。

### 組立

部品の `id` は一意で空白なしです。`material` は `materials` のキー、`options` は各関数の追加引数です。例は `demo --detailed` が書き出す `spec.json` でも確認できます。

| `type` | 指定と挙動 |
|---|---|
| `solid` | `options.primitives` に `section` と `table`、`ellipsoid` と `center/radii`、`capsule` または `round_cone` と `a/b/radius/end_radius` を指定。`blend` は滑らかにつなぐ幅。`bounds` は形を囲う 2 点、`step_px` は格子間隔。Surface Nets で取り出した形に体積の関数を保持する |
| `loft` | `section` を `rows` 段、`sides` 分割で張る。`thickness_px` は法線の内側だけに付ける。`uv_layout` は `split` で表・裏・縁を分離、`shared` で両面に同じ UV を使う。`rim` の `radius_px`、`material`、`end`（`top` か `bottom`、既定は `bottom`）で縁に細管を加える |
| `plate` | `layer` のアルファかグレーマスクから境界を取り、`section` の肌に沿わせる。`options.box` は `[左, 上, 右, 下]`、`lift_px` は浮かせる量、`dome_px` は丸み、`mirror_x` は枠内の左右反転。`uv_layout` は輪郭に合わせる `shape` と、余白込みで仕上げ用の塗膜を配置する `box` を選べる。網目の細かさは `resolution`（長い辺のマス数。既定 40、上限 256）。線がちぎれるときは、絵の画素の細かさまで自動で細かくする。太さが 1 画素の線は残せないので、エラーになる。図の色は貼らない |
| `hair` | `section` と `hem` でガイド面を張り、`locks` で閉断面の束を加える。`hem` は正面を 0 度とした `[角度, 終端の行]` の列。両端は −180 度と 180 度で同じ行。重なりを考慮して AO と線幅を調整する |
| `scalp` / `dome` | `scalp` は頭の `section` に `clearance_px` だけ隙間を設けた、断面が楕円の下地。`power` が 2 より大きい頭や、髪の下に起伏がある頭が突き抜けるときは、エラーが出なくなるまで `clearance_px` を増やす。`dome` は `dome.center_px`、`radii_px`、任意の `back_radius_px` と `hem` で単一頂点の丸い頭頂を作る |
| `strand` / `strands` | `curve` か `curves` に、ガイドに拘束されない曲線の束を指定。複数形では隣接する束の AO と埋没線を計算する |
| `kit` | `file` に `vertices`・`uv`・`faces` と、部品ごとの面の番号 `part_部品名` を持つ NPZ（線幅の `line` は省ける）、`source` に部品名を指定。選んだ面の形、UV と線幅を使い、塗りは別に指定する。UV は部品ごとに 0〜1 へ広げる。全部の部品で 1 枚の絵を使うなら `options` に `"keep_uv": true` |
| `waistband` | `section` に沿う帯。`thickness_px`、断面の `power`、前後の軸 `axis_px`、縁の `trim_px` と `trim_material` を指定できる |

組立コードで `geometry.loft.surface` を直接使う場合、`flip=True` で UV の並びを保って面の向きを変えられます。共通の高水準部品は複数の異なる設計で同じ作り方を確認してから `parts/` に追加します。`craft/` は実験中の部品で、どこまで確かめたかを手引きに書いてあります。

### 顔の起伏

次は `sections` に入れる例です。`skull` は別に用意した頭の断面表です。

```json
{
  "face": {
    "base": "skull",
    "sculpt": {
      "power": 2.15, "mid_shift_px": -0.4, "jaw": [60, 87, 0.18],
      "bumps": [
        {"at": [15, 46], "radii": [8, 5], "offset_px": -1.3, "mirror": true},
        {"at": [18, 59], "radii": [9, 6], "offset_px": 1.2, "mirror": true}
      ],
      "ridges": [
        {"profile": [[38, 0], [54, 2], [59, 3], [64, 0]], "width_px": 3}
      ]
    }
  }
}
```

`power` は前面の超楕円の指数、`jaw` は絞り始め・終わり・半幅の縮小率です。`bumps` で目のくぼみと頬、`ridges` で鼻や口の縦の変化を作ります。`width_px`、`center_px`、`power`、`mid_shift_px` は定数か `[行, 値]` の列です。`at` の横と `center_px` は、その行の断面の中心から測ります。起伏は 1 つの `sculpt` にまとめます。起伏のある `sculpt` をほかの `sculpt` の `base` にするとエラーです。同じ面をロフト、浅皿、体積に使えます。顔の部品に `"front_uv":{"box":[-40,8,40,90],"rear_uv":[0.01,0.99]}` を付けると、正面の塗膜を指定範囲に置き、後頭部には指定位置の色を使います。

### 自由曲線の髪

```json
{
  "id": "curl.L", "type": "strand", "material": "hair",
  "curve": {
    "points": [[10, 8, 6], [33, 21, 29], [38, 24, 55], [32, 24, 77], [44, 20, 83]],
    "width_px": [1.2, 7, 6, 4, 0.1], "depth_px": [1, 3, 2.5, 1.5, 0.1],
    "normal": [0.5, 1, 0], "roll_deg": [0, 8, 15, -6, -16],
    "section": "lens", "back_scale": 0.5, "taper": false
  },
  "options": {"rows": 48, "sides": 14}
}
```

幅と厚さは半径です。曲線は `interpolation` に `spline`、3n+1 点の `bezier`、または `rows` と点数の等しい `sampled` を指定します。`normal` は根元の外向きか、各点での向きです。`section` は `ellipse` と `lens` から選べます。細い毛先、頬に沿う S 字、外ハネを同じ曲線で制御できます。

部品に `dome` を追加すると埋まった線を消せます。曲線に `root_blend_px` を付けると根元の切断面をそのドーム内に収め、指定した長さで元の中心線に戻します。組立時に `Dome.clear_front` または `Guide.clear_front` で額の下地に埋まる前髪だけ前に出せます。

側頭部や後ろ髪には `x, f = dome.clear_radial(x, f, row, gap_px=0.4, release_px=16)` を使えます。高さと方位角を保って埋没点を外に出し、髪の下地の縁から `release_px` 下で元の曲線に戻します。先にこの補正をしてから `Strand` へ渡すと、根元の埋め込みも使えます。

### 塗膜と描き方

`materials` の例です。`files` に登録した名前と相対パスはどちらも使えます。

```json
{
  "iris": {"kind": "painted", "group": "face", "texture": "maps/iris.png", "unlit": true},
  "face": {"kind": "skin", "group": "face", "texture": "cheek",
           "skin": {"depth": 0.8, "red": 1, "sheen": 0.25, "edge": 0.8}},
  "lace": {"group": "body", "texture": "maps/lace.png", "alpha_cutoff": 0.5, "width_mm": 0.7},
  "hair": {"group": "hair", "texture": "maps/hair.png", "shadow_only": true,
           "shade": [0.65, 0.6, 0.74], "band": [0.28, 0.4], "ink": "#3a2e46", "width_mm": 0.8},
  "metal": {"kind": "matcap", "group": "hair", "texture": "maps/silver.png"},
  "brow": {"kind": "over", "group": "face", "color": "#573020", "width_mm": 0}
}
```

- `texture` は作者が仕上げた静止画を直接 UV に対応させます。8 bit sRGB の RGB / RGBA PNG を推奨します。各辺最大 16,384 px、総画素数は 8,192² 以下で、表示上限は GPU にも依存します。色数制限とタイルの縮小はかかりません。入力の SHA-256 で同一ファイルをまとめ、メタデータを除いた `texture-NNN.png` に書き出します。元画像は `source` に保存します。
- `picture` は、組立コードが `ctx.picture(name, pixels)` で渡した絵を名前で使います。`pixels` は 0〜255 の RGB の `(高さ, 幅, 3)` で、1 行目が UV の上端（v=1）です。1 枚を複数の材質で使えます。透かしが要る絵には `texture` を使います。どの材質も使わない絵や、同じ名前を 2 回渡したときはエラーです。
- RGBA の服やまつ毛は `alpha_cutoff` で切り抜きます。既定値は 0.5 です。連続的な半透明や重なる透過布の並べ替えは対象外です。`matcap` は不透明画像を使います。組立時の確認用 PNG は絵と AO だけで描くので、影と `matcap` の映り込みはビューアーか Blender で確かめます。
- 手続き塗りは `color` と任意の `marks` を使います。`oval` は `[中心x, 中心y, 横半径, 縦半径]`、`band` と `stripe` は `[開始, 終了]` で、左上原点の 0〜1 で指定します。`atlas` の `size`、`margin`、`max_colors` の既定値は 128、4、96 です。`texture` と `marks` は併用せず、設定画や層のピクセルを仕上げ用画像に指定しません。
- `look.face_blockers` に顔に影を落とす前髪・飾りの部品 ID を列挙します。顔の影を使うときはこれを指定します。空なら顔の塗りに自己影を付けず、材質の `skin` の数も効きません。`look.directions` で `face`、`hair`、`body`、`legs` ごとに角度の対を度で指定し、`look.lights` で各群の `angle_deg`、`resolution_m`、`filter_px`、`blockers` を設定できます。
- `look.finish` は `"full"` か、`follow`（光がカメラについて回る）、`soft_deg`（影の縁が、落とす物から遠いほどぼける。0〜60）、`samples`（止まった絵を重ね描きする回数）、`smooth`（寄っても離れても絵がなめらか）、`coarse_from`（この枚数を超える面は、動く間だけ影と線を軽い形で描く）、`dusk`（夕暮れのボタン）のうち要る物を並べます。`viewer.html` だけに効きます。
- 材質の `gloss` は、`matcap` の材質を塗りの上に重ねます。`{"material": "satin", "how": "screen", "amount": 0.7}` の形で、`screen` は明るく、`multiply` は暗くします。`look.finish` が要ります。
- `look.outlines` は部品 ID ごとに `width_mm`・`ink`・`sink_mm` を上書きできます。線の太さには各頂点の `line_width` が掛かります。`sink_mm` は、ビューアーの輪郭線を面より奥に置く距離です。髪のように重なる部品で、線を外まわりにだけ残します。`over` は眉や目尻のための正射影向けの重ねです。`look.brow_distance_m`、`brow_alpha`、`turn_deg` を設定できます。

#### 暗転のリムと瞳の発光

`look.chiaroscuro_rim` を指定すると、WebGL2 の通常表示と仕上げ表示の両方で陰を落とし、輪郭に暖色の光を加えます。合成デモでの指定例です。

```json
{"shadow_fill_threshold":0.82,"rim_intensity":2.4,"iris_emission_gain":3.5,"iris_parts":["iris.L","iris.R"]}
```

発光の対象は最大 2 枚の虹彩専用パーツか、動く眼球のうちまぶたから見える虹彩です。白目や顔全体を指定しないでください。線形 RGB で計算します。設定を省いた時の表示、診断用の色、GLB の材質は変わりません。`look.npr.chiaroscuro_rim` で同じ明暗を CPU 上でも計算できます。髪の多束制御は [造形の手順](../../docs/daedalus-craft.md#長髪の束ごとに風への応答を変える) を参照してください。

### 作り方の部品（craft）

`daedalus.craft` は、組立コードから呼ぶ描き込みの部品です。髪型も衣装も違う 2 体を作ったコードから、キャラを選ばない作り方を抜き出し、数はすべて引数に出しました。作る順番、設定画の読み方、見えた物からの直し方は [手引き](../../docs/daedalus-craft.md) に、組んだ絵を見て「変な所」を部品の名前で言えるようにする手順は [見方の文書](../../docs/daedalus-method.md) にあります。

| ファイル | 中身 |
|---|---|
| `shell`、`tresses`、`locks`、`hairpaint` | 頭と髪を合わせた面。読んだ 2 本の縁から作る閉じた束。重なりの影、つやの帯、濃い髪と白い髪の塗り |
| `eyes`、`pen`、`tint` | まつ毛の帯、瞳、閉じた目の形。位置を知っている絵への塗り。髪の下とくぼみの赤み |
| `forms`、`cloth` | 断面の輪、袖、ひだ、フリル、手、耳。布の展開図、柄、しわ、厚みと裏地 |
| `trims` | 縄、玉、金具、花びら、房と、その絵 |
| `lids`、`mouth`、`gaze` | 表情の形。動いた線から作り直すまぶた・まつ毛・眉、肌を切って開く口と口の中、場所と大きさの数で動く瞳と涙 |
| `moods` | 表情の表。形の組み合わせ、替わる順と速さ、まばたきと母音、頬の赤み。`viewer/faces.js` と同じ計算 |
| `stills` | 全部の表情と、その途中の形を、ブラウザー無しで 1 枚に並べる（`python -m daedalus.craft.stills`） |
| `weights` | 行と関節からの重み、下の面からの写し、脇の伸びのならし、束の骨 |
| `proxy` | 厚みのある粗い殻。揺れの鎖と重みを殻で決めておくと、殻の中へ後から入れた細部が、同じ動きを受け継ぐ |
| `sway` | 髪・袖・裾・飾りの揺れ。体と床に当たり、となりの鎖とそろい、手足は袖と裾の外へ出ない |
| `gait`、`steps` | 床を押す力から解く、立つ・歩く・走ると、その間。すべらず、床にもぐらない足 |
| `breath` | 立っている間の息づかい。胸・肩・頭がわずかに動き、そよ風が吹く。腰と脚は動かない |
| `posing`、`tries` | 「腕を何度上げる」「足をどこに置く」からの姿勢。壊れる所を見る 13 の姿勢 |
| `viewing` | 組んだ結果を、どの向き・どの姿勢でも描く。部品を隠す、色分けする、1 点に重なる部品を挙げる、1 コマだけ飛ぶ骨を探す（`python -m daedalus.craft.viewing`） |
| `pieces`、`curves`、`raster`、`patch` | 点・四角形・絵の番地から部品への変換、曲線とむら、画素の計算、網目の張り直しと描いた線の消し込み |
| `reading` | 設定画を目盛りつきで拡大する。違う大きさで描かれた図をそろえる。読んだ線を設定画に重ね、まだ読んでいない線をピンクで示す。描いた絵を設定画と並べる（`python -m daedalus.craft.reading`） |

`Frame.part(piece, id, material, shares=..., moves=...)` は、線の太さ、UV の継ぎ目、点ごとの重み、表情ごとに動く量が付いた `PartMesh` を返します。動く量を付けたときは、`ctx.expressions(cast)` で表も渡します。

## 骨と動き

`rig.joints` の位置は画素で指定します。基本 52 本に、ひじとひざの曲げ、前腕とすねのねじりを分け持つ補助の骨 16 本が付きます。`rig.helpers: "full"` で、肩・股・手首・足首・指を加えた 78 本になり、`false` で補助を省けます。

```json
{
  "rig": {
    "groups": {"torso": {"rows": [[108, "UpperChest"], [135, "Chest"], [160, "Spine"], [180, "Hips"]]}},
    "bindings": {
      "head": "Head", "coat": "torso", "lining": "torso",
      "sleeve.L": {"step_px": 2, "seeds": [
        {"bone": "UpperArm.L", "a": [33, 0, 110], "b": [45, 0, 130], "radius": 6},
        {"bone": "Forearm.L.f50", "a": [52, 0, 145], "radius": 4},
        {"bone": "Forearm.L", "a": [65, 0, 168], "radius": 6}
      ]},
      "curl.*": {"rows": [[26, "Head"], [44, "side.00"], [68, "side.01"], [90, "side.02"]]}
    },
    "chains": {"side": {"parent": "Head", "points": [[39, 5, 35], [44, 0, 64], [43, -3, 92]]}},
    "capsules": [{"bone": "Head", "a": [0, 0, 34], "b": [0, 0, 61], "radius": 37}],
    "layer_checks": [{"inner": "lining", "outer": "coat", "count": 792}]
  }
}
```

部品の完全一致を優先し、次にワイルドカードを使います。複数のパターンに当たる指定はエラー、未指定は `rig.default`（既定 `Hips`）です。1 つの指定から自動で増える部品（`ID.rim`、`ID.upper`、`ID.000` など）は、自分の指定が無ければ元の部品 `ID` の指定に従います。組立コードが `PartMesh.shares`（骨の名前と、頂点ごとの割合）を付けた部品は、それを使います。同じ名前を `bindings` にもそのまま書くとエラーです。ワイルドカードに当たるだけなら、`shares` を使います。`seeds` は解析的な体積がある部品専用です。内部の連結成分ごとに最低 1 個の種が必要です。脇や内股が格子上でつながる場合は `step_px` を下げてください。重ねた層は同じ `rows` を参照し、`count` で同じ順の先頭 N 点、または `pairs` で部品内の対応頂点を指定します。`verify` はこれらの対応点の法線方向の順序を基本姿勢と全コマで検査します。

### 裾と脚のように頂点が対応しない面

まず袖と袖飾り、脚と靴下などで高さごとの骨の割り当てをそろえます。動作中に交差しては困る部品は、次のように `rig` の中に指定します。

```json
{
  "surface_checks": [
    {"mesh":["leg.L","leg.R"],"collider":["skirt"],"frames":[-1,0,20,40]}
  ]
}
```

`measure TAKE DIR --model3d PATH` が変形後の面を既存の `check.penetration` に渡します。上の例は基本姿勢（-1）と 0 始まりの 3 コマです。`frames` を省くか `"all"` にすると基本姿勢と全コマを検査します。各側には重複しない部品 ID を指定します。`tolerance` はメートルで既定 0.000001 です。まず少数のコマで試し、最終確認では全コマを選びます。

`surfaces.json` に指定の組ごと、コマごとの結果が入ります。`worst` は `model.npz` の両側の面番号と深さ（m）です。開いた面の内外など判定できない場合は `unresolved` に数え、失敗とともに終了コード 1 にします。生成時や `--model3d` なしでは面検査は保留になり、`notes.json` にその旨を記録します。指定のない部品どうしの安全性や作品としての採用は判定しません。

種のカプセルが空隙越しに別の部位へ届いたときは、カプセルの中で中心に最も近い連結領域だけを固定します。表面への転送も、各格子セルの中で面を共有する角だけを補間します。内側で両脚や肩がつながる領域の重みは、種の置き方に応じて滑らかに混ざります。

5 番目を差し引いた上位 4 本を正規化し、最大剰余法で整数和を `4095` にします。上位 5 本が完全同値の場合は元の順序で選びます。`rig.skinning` の細分化ステンシルは位置と密なウェイトに共用できます。`rig.jacobian.deform(mesh, matrices, corrected=True)` は WebGL2 の Transform Feedback と同じ接平面の勾配を使う CPU 側の照合用です。

- `pose` は `pose`・`step`・`tour` です（`motion` があると、そちらが使われます）。確認用ポーズはビューアーで再生できます。`tour` は、腕・胴・脚を順に大きく動かす 13 の姿勢で、ビューアーの一覧から 1 つずつ選べます。
- 揺れは 2 通りあります。設計書の `chains` は、鎖 1 本ずつの簡単な揺れです。120 Hz で解き、鎖ごとに `stiffness`、`drag`、`acceleration` を調整します。`chains` の `parent` と `capsules` の `bone` には、揺れない骨を指定します。となりの束とそろえる、裾に脚を通さない、髪を布の外に置くときは、組立コードで `ctx.sway` を使います（[手引き](../../docs/daedalus-craft.md#髪と布を揺らす)）。結果は `sway.json` に出ます。
- `"motion": {"fps": [60, 1], "gait": ["stand", "start", "walk", "walk", "stop", "stand"]}` で、立つ・歩く・走ると、その間の動きを作ります（[手引き](../../docs/daedalus-craft.md#歩く走る止まる)）。結果は `gait.json` に出ます。
- `"motions": [{"label": "走る", "gait": ["run", "run"]}]` のように足すと、ビューアーの下に動きのボタンが並びます（[手引き](../../docs/daedalus-craft.md#動きを切り替える)）。1 つに `gait`・`file`・`pose` のどれかを書きます。ほかの出力は、`motion` の 1 本だけです。
- 本番の振付とリグ移植は Terpsichore 側で行います。`take/bind.npz` を Terpsichore の job の `inputs.bind` に指定できます。`map.json` は骨名の対応です。
- 生成されたファイルを設計書のディレクトリに置き、`"files":{"dance":"target.npz"}` と `"motion":{"file":"dance","fps":[60000,1001]}` を指定します。`target.npz` は同じ bind で作り、生成時と同じフレームレートを明示します。Terpsichore の `motion.npz` と `motion.bvh` も直接読み込めます。動きを指定した GLB には振付を入れ、VRM は基本姿勢で出力します。

## 比較と受け渡し

`views` は `front`、`left`、`right`、`back`、`portrait`、`face`、`oblique`、`oblique_right` から選びます。`face` は横顔、`portrait` は正面顔です。各枠の `size` は出力の幅と高さ、`origin` は画素座標のゼロを置く出力位置、`scale` は出力画素数を設計画素数で割った倍率です。`sheet` に設定画、必要なら `crop` に切り出す矩形、`mask` に輪郭マスクを登録します。`resize: true` でも縦横比は維持します。

- 登録済みのアルファまたはマスクがあれば、組立時に輪郭距離、重なり、共有部分の色差を計算します。横顔の `marks` には `{"nose":63,"lip":72,"chin":83}` のように行を指定できます。`fix` は設計画素で離れが大きい順に並び、`line_px` を超える行に `priority` が付きます。
- 不透明な紙、案内線、色の領域、横顔の目印を扱う場合は各枠の `model3d` に既存の `check.sheet_match` または `check.face_profile` の設定を置き、`measure ... --model3d PATH` で呼びます。横顔では `sheet`、`render` の両方に `eye` が必要です。`box`、`edge`、`line_width`、`skin` も指定できます。`eye` と `box` は切り出し・拡大後の枠内の画素です。`summary.face_forward` はこの経路では目と顎下端の距離を 1000 とした量、通常は設計画素です。成功した方向と失敗した方向の `issues` が同じ記録に残ります。
- `recipe` は現在の Python、入力、コード、環境を記録します。Orpheus のルート側で `uv run --no-sync model3d run OUT.json` を実行します。`character/glb` が受け渡し用のキーです。モデル、材質と、`materials.json` が指す画像は全部同じフォルダーに並び、表情の表を含む一式は `character/take` に入ります。`replay ... --model3d PATH` では既存の `check.rebuild` による照合も行います。別パッケージの Python モジュールは読み込みません。
- `blender` は標準で model3d の `look.toon` と `look.lit` を通します。Orpheus のルートにある `.venv` を探すか、`--model3d PATH` を指定します。`--views portrait,oblique` などで正面にカメラを追加できます。`--look gltf` は GLB の素の材質を確認する指定です。`comparison.html` で実際の WebGL2 と EEVEE を比較できます。`comparison.png` と `blender.json` の正面は既定で CPU 画像、`--viewer-image PNG` を渡すと保存したビューアー画像との比較です。
- 基本姿勢以外を比べるには `--frame N` を指定します。0 始まりで、例えば `--frame 40` はビューアー表示の 41 コマ目です。振付を含む GLB ではそのコマの骨を読み戻して比較します。静止 GLB なら検証用ポーズと揺れを .blend 内に適用します。どちらでも同じコマを CPU、WebGL2、EEVEE で照合します。
- 動作中のカメラは `portrait` と `face` で頭の移動に追従します。各枠の `follow_head` で変更できます。斜めの顔アップには `true`、位置ずれを調べたい枠には `false` を指定します。設定画の比較と基本姿勢では元の画素枠を維持します。

### 主なファイル

| ファイル | 内容 |
|---|---|
| `model.npz`、`model.obj` | 位置と三角形、UV と法線。NPZ には `part`、`line_width`、`ao`、`joints`、`weights`、`weight_levels`、`aU`、`aV` と隣接する骨の勾配も保存。表情があれば `move_names`、`move_index`、`move_vertex`、`move_offset` に、形ごとの動く量も入る |
| `paint.png`、`texture-*.png`、`picture-*.png`、`materials.json`、`look.json` | 手続き塗りの帯と余白、個別塗膜、組立コードが塗った絵、画像と矩形の対応、線と照明の指定 |
| `model.glb`、任意の `model.vrm` | 埋め込み PNG とスキンを持つモデル。`vrm` に `name`、`authors`、`licenseUrl` を明示した場合に VRM 1.0 の人型とメタ情報を生成。標準材質だけで固有の NPR がすべて再現されるわけではありません。表情は、形だけが GLB の形のキーと VRM の表情に入ります。動きは GLB だけに入ります。VRM には揺れの鎖の骨が入りますが、揺れの設定（spring bone）は付けないので、ほかのアプリで揺らすときは、そこで付けます。VRM の基本姿勢は設定画の姿勢のままです。VRM 1.0 は T ポーズを求めるので、腕を下げた設定画から作った VRM は、ほかのアプリで腕の向きがずれることがあります |
| `faces.json`、`faces.png` | 表情の表（形の組み合わせ、時間、瞳の数）と、瞳・白目・頬の絵。表情がある設計だけ |
| `skeleton.json`、`bind.npz`、`map.json`、`poses.npz` | 骨の階層と基本姿勢、振付の受け渡し、毎コマの変形行列 |
| `sway.json`、`gait.json` | 揺れの報告（体にもぐった深さ、となりとの離れ、折れの角度、いちばん低い点）と、歩きの報告（足のすべり、床との離れ、ひざ、歩幅）。使った設計だけ |
| `motions.json` | ビューアーに足した動きのボタンの文字・コマ数・出どころ。`motions` を書いた設計だけ |
| `contact.json`、`layers.json`、`normals.json` | 足底、重ねた面の対応点、斜めの確認画像で見えた裏面 |
| `viewer.html`、`clay_oblique*.png`、`*_over.png`、`notes.json` | オフラインの確認画面、無彩色の立体確認、設定画を登録した方向の重ね合わせと直す位置 |
| `source/`、`manifest.json` | 入力のコピー、コード・入力・出力の SHA-256、環境と構造の記録 |

## 再現と検査

```sh
uv run --no-sync daedalus freeze ../../projects/doll/spec.json ../../projects/doll/take ../../projects/frozen
uv run --no-sync daedalus verify ../../projects/frozen
uv sync --locked --no-dev --project ../../projects/frozen
uv run --no-sync --project ../../projects/frozen daedalus replay ../../projects/frozen/take/source/spec.json ../../projects/frozen/take ../../projects/restored
```

移動先でも同じ Python のパッチ版、OS、CPU アーキテクチャとロック済みの依存を使います。凍結には依存の配布物や Blender は含まれません。`verify` は入力と結果の一致、`replay` は再生成も確認します。異なるファイルや NPZ の差、実行環境の違いは区別して報告します。GPU で描いた画素、外部プロセスのログや `.blend` はバイト比較の対象外です。

ソース一式での検査には Node.js も必要です。

```sh
uv run --no-sync pytest -q
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv run --no-sync python ../../.github/check-daedalus.py
uv run --no-sync python tests/interop.py --terpsichore /path/to/terpsichore --model3d /path/to/model3d --executable /path/to/blender
uv run --no-sync python tests/webgl_check.py
```

最後のコマンドは合成例だけをループバックで公開します。表示された `/check` で GPU の頂点と法線の CPU との差が読めます。`--terpsichore`、`--model3d` と `--executable` も指定すると振付と EEVEE の比較画面 `/compare` が加わります。確認後は Ctrl+C で終了します。

## 足裏と両袖の調整を含む主カット

無風の 240 Hz で部位ごとの先読みと衣装の補正を使うときは、組立側で `sway_drape` を登録する。
対応する鎖の配列、瞳の指定、`cloth.npz` の座標と検査の限界は [両袖と足裏を合わせる](../../docs/daedalus.md#両袖と足裏を合わせる) を参照。
