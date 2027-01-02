# Aether で背景と人物を描く

## 描画方式の選び方

| 作りたいもの | 使う命令 | 次の工程 |
| --- | --- | --- |
| 人物を別に描き、手前にある背景の物体で人物を隠す（パターン2） | `aether stage` で背景と遮蔽深度を作る | 人物の色と深度を加えて `mv dance passes` |
| 背景・人物・光や霧を同じ空間で描く（パターン3） | `aether bake` で人物を粒子に変え、`aether render` で一緒に描く | 連番と `finish.json` を `mv dance finish` に渡す |
| 踊る人物と夜の水辺を、素材なしで計算だけから描く（[光の予測](#光を前後から言い当てて描く)） | `aether laplace` で、人物を面のまま、景色と一緒に描く | 連番と `finish.json` を `mv dance finish` に渡す |
| 稲妻・水面波・突風・効果音を 1 枚のきっかけ表から連動させて描く（[嵐の舞台と効果音](#きっかけの表から嵐の舞台と効果音を描く)） | `aether storm` で 3 層舞台・線光源・48 kHz 効果音を出す | 連番と `sound/mix.wav` を確認して仕上げへ渡す |

立体を組まずに、描いてある絵を動かすときは Daedalus を使います。少ない原画の間を描く [`daedalus inbetween`](daedalus.md#原画から歩行を中割りする) と、正面・横・8 方向の設定画を演技させる [`daedalus perform`](daedalus.md#多方向の設定画で演技する) があります。

振付を直してから同じカットを描き直すときは、[描画前の検査、区間の再利用と並列数の確認](parallel-rendering.md) を参照してください。

ソース一式と uv 0.13.5 以上が必要です。Aether は専用の Python 3.13 環境で CPU を使います。
以下の例はリポジトリ直下で実行し、デモの素材を使います。出力には新規か空のフォルダーを指定します。
自分の素材を使うときは [設計書と各入力の仕様](../tools/aether/README.md)を参照してください。
`aether-spec/0.1` のパスは設計書と同じフォルダーを起点に `/` で区切ります。

## 合成素材で両方式を試す

```sh
uv sync --locked --project tools/aether
uv run --no-sync --project tools/aether aether demo projects/aether-demo
```

`projects/aether-demo/render/aether_viewer.html` を開き、左右の仕切りを動かして色と深度を比較します。
光球が人物の前後を通る 16 コマです。視点を変えるときは `cameras.json` を編集して描き直します。
`demo.json` の `checks` には背景、人物の粒子化、単一空間の描画を検証し、再生成した結果が残ります。

本体の環境も用意済みなら、次の 2 行で両方式を動画にできます。
`--directory` で各設計書の置き場所から `mv` を起動し、照合対象の外へ書き出します。

```sh
uv run --no-sync --directory projects/aether-demo mv dance passes dance.json --out ../aether-passes
uv run --no-sync --directory projects/aether-demo/render mv dance finish finish.json --out ../../aether-finish
```

## 背景と遮蔽深度を書き出す

```sh
uv run --no-sync --project tools/aether aether stage projects/aether-demo/spec.json projects/aether-stage
```

`room` は背景の色、`room_depth` は手前が白の 16bit PNG、`stage_light.json` は照明の候補です。
`stage_passes.json` の背景要素に人物の `char` と `char_depth` を加え、カメラ・コマ番号・`depth_range_m` を揃えます。
`dance.json` に `depth_occlusion` を指定すると、両方の深度があるコマで人物の見える割合が距離差に応じて変わります。
デモの `passes.json` と `dance.json` が設定例です。

カメラの真横や真下にあり、ぼけを含めても視野に届かない近接粒子は自動で除きます。
さらにカメラの手前を横切る物を消したいときは、設計書の `lens` に `"near_clip_m": 0.3, "near_fade_m": 0.1` などを加えます。
この例では各コマで 30 cm より近い粒子を除き、40 cm で元の不透明度に戻します。深度を記録する `depth_range_m` は変わりません。人物や霧にも効くため、実際の画角で距離を調整します。

## 人物の粒子を作る

```sh
uv run --no-sync --project tools/aether aether bake projects/aether-demo/spec.json projects/aether-demo/rebake
```

`take/model.npz` と `materials.json`、塗膜から `splats_static.npz` を作ります。
上の例で新しく作った粒子を使うには、同じ場所に設計書を複製し、`splats_static` を `rebake/splats_static.npz` に変えます。
デモの元の設計書は `bake/splats_static.npz` を参照します。この項目を省くと描画時に粒子を作ります。

試写では `bake.preview` に `{"part_prefixes": ["hair_back."], "density_scale": 0.25}` などを指定し、別の出力先にベイクできます。
部位名の先頭が一致する面のうち、開いた境界辺を持つ面とフェザーは元の密度を保ちます。試写用の粒子を使うと `render.json` に `preview: true` が残ります。

## 原画と顔の起伏を接写する

`aether render` または `aether preview` の設計書で、`take` の代わりに `closeup25d` を指定します。背景の `stage` と `cameras` は共通です。出力は通常の色・深度・検証記録と、原画から変換した `splats_closeup_25d.npz` です。入力の原画・マスク・演技・深度も `source/` に複製されるので、公開範囲に注意してください。

```json
{
  "schema_version": "aether-spec/0.1", "accepted": false,
  "cameras": "cameras.json", "stage": "room.npz",
  "lens": {"aperture_f": 2.8},
  "closeup25d": {
    "relief": "relief.npz", "acting": "acting.npz",
    "width_m": 0.36, "center_m": [0, 0, 1.5], "density_cm2": 128,
    "yaw_deg": 5, "pitch_deg": 0, "breath_px": 2, "hair_sway_px": 3,
    "layers": [
      {"part": "skin", "kind": "face", "rgba": "face.png"},
      {"part": "iris.R", "kind": "iris", "rgba": "right.png"},
      {"part": "iris.L", "kind": "iris", "rgba": "left.png"},
      {"part": "lashes", "kind": "lid", "rgba": "lid.png",
       "lines": [{"move": "blink", "a": [90, 104], "b": [220, 104],
                  "delta_px": [0, 9], "sigma_px": 30}]},
      {"part": "lip", "kind": "mouth", "rgba": "mouth.png"},
      {"part": "fine", "kind": "strand", "rgba": "hair.png", "sway_px": 4}
    ]
  }
}
```

1. 全レイヤーを同じ解像度・位置で用意します。原画の中心は `center_m`、正面は −Y、上は +Z です。画面座標は左上から右と下が正です。1 枚の RGB 画像にレイヤーごとの濃淡画像 `mask` または起伏データの整数 `part_id` を掛ける指定も使えます。動かした部分の裏に見える肌や髪は先に描き足します。
2. `relief.npz` の `z_relief_m` は基準面から手前を正とする m 単位の値です。全体に共通の高さ×幅、またはレイヤー数×高さ×幅です。個別に `offset_m` を足せます。省略時は配列の先頭から 0.5 mm ずつ手前に置きます。物理幅から格子を作り、境界 1 画素で格子が拾わなかった細い毛も追加します。上限は全 400 万粒です。
3. `acting.npz` は任意です。`fps=[分子,分母]`、文字列配列 `move_names`、0〜1 の `morph_track[コマ,名前]` を読みます。`blink` で `eye` と `iris` を閉じ、`lid` を下ろします。`mouth_open` は `mouth` を開きます。指定した線に近いほど大きく動かす `lines` は同じ名前の既定動作に優先し、局所の変形を共分散にも反映します。`hair`、`fringe`、`strand` は根元を残して揺らします。`collar`、`paint`、`face` は呼吸や首の動きに追従します。
4. `yaw_deg` と `pitch_deg` は定数または T=1 からの配列です。カメラ位置から呼吸を反映した原画中心へ向かう方向を原画の座標系に戻し、左右と上下が各 ±15 度以内かを検査します。カメラの向きだけを変えても、この角度は変わりません。新しく裏側が見えるターンは立体モデルへ切り替えてください。既定では原画の色を保ちます。`relight: true` で背景からの照明を受けます。
5. 花びら・玉ボケ・霧も同じ奥行き順で合成します。既定の `protect_eyes: true` は、動かした虹彩の全粒子を投影し、露光とレンズを含む 4σ の全範囲で手前の効果を抑えます。左右の虹彩は別レイヤーにすると抑える範囲が小さくなります。前髪やまぶた、背景モデルによる遮蔽は残ります。動作の確認には `preview --layers materials film`、全コマの照合には `verify` と `replay` を使えます。

Daedalus 側で深度を準備する場合は、同じパッケージ内で `render.closeup_layers` にメッシュ、`Atlas.load(take)`、座標、画面サイズ、原点、倍率、部品名のグループを渡します。各グループ単独の RGBA と起伏を返します。部品の重なりで裏が欠けないよう、最終色の合成前に書き出します。Aether とはファイルだけを受け渡します。

## 画角と余白からカメラを作る

[デモ](#合成素材で両方式を試す)の `projects/aether-demo/` に、次の内容で `shot.json` を作ります。
胸から上の画角から全身へ移る間に、人物の周りを左から右へ回り込みます。

```json
{
  "schema_version": "aether-shot/0.1",
  "accepted": false,
  "take": "take",
  "resolution": [384, 288],
  "frames": 16,
  "ease": "smoothstep",
  "keys": [
    {"u": 0, "framing": "bust", "yaw_deg": -28, "pitch_deg": 2, "lens_mm": 45},
    {"u": 0.68, "framing": "knee", "yaw_deg": 14, "lens_mm": 36},
    {"u": 1, "framing": "full", "yaw_deg": 28, "lens_mm": 28, "margin_top": 0.08, "margin_bottom": 0.08}
  ]
}
```

```sh
uv run --no-sync --project tools/aether aether shot projects/aether-demo/shot.json projects/aether-demo/orbit.json
```

出力先は新しいファイルです。画角は `closeup`、`bust`、`waist`、`knee`、`full` から選びます。
`u` は最初を 0、最後を 1 とした位置で、重複できません。上下の余白は画面の高さに対する割合です。
`frames` の代わりに `duration_s`（省略時は 5 秒）も使えます。コマ数は `poses.npz` にある分が上限です。
例えば 30 fps の 60 コマの素材に 5 秒を指定した場合、出力は 60 コマ、2 秒です。
高さの基準は静止時のモデルです。腕や裾が動いたときの収まりは試写で確認します。

歩く・踊る人物をカメラが追うには、設計に `"follow": {"bone": "Hips", "smooth_s": 0.5}` を加えます。
指定した骨の床の上の位置に、`target_x_m`・`target_y_m` を足した所が画面の中心になります。`smooth_s` は細かい揺れを除く強さ（秒）で、0 なら骨と同じだけ動きます。
骨の名前は Daedalus の `skeleton.json` から読みます。カットは変えません。

## 代表コマで背景・塗膜・合成を比べる

```sh
uv run --no-sync --project tools/aether aether preview projects/aether-demo/spec.json projects/aether-preview --frames 4
```

`preview_sheet.png` の列は左から背景（`scene`）、照明を加える前の人物（`materials`）、仕上がり（`film`）です。
`preview.json` には描いたコマ番号、画面に残った粒子数、深度が手前に集中する割合、白飛びの候補、人物が上下端にかかったかを記録します。
各項目は対応する列を描いたときだけ確認できます。警告が出たら、そのコマの PNG で意図した構図や光かを確認してください。

[カメラの例](#画角と余白からカメラを作る)を試したら、`projects/aether-demo/edit.json` に次の差分を書きます。

```json
{
  "cameras": "orbit.json",
  "lens": {"shutter_angle_deg": 180},
  "look": {"ink_strength": 0.6, "ink_threshold": 0.3, "highlight_rolloff": 0.75}
}
```

```sh
uv run --no-sync --project tools/aether aether preview projects/aether-demo/spec.json projects/aether-quick --overlay projects/aether-demo/edit.json --t 1 8 16 --scale 0.5 --layers film
```

`--t` はカメラに記録された T を指定します。`--frames` とは併用できません。`--scale 0.5` は縦横を半分にし、`--layers film` は合成だけを描きます。
`--overlay` は複数回指定できます。元の設計書を保ったまま、指定順に項目を重ねます。`fields` などの配列は丸ごと置き換えます。
差分内の素材パスも元の設計書からの相対パスです。試写の出力には再生成用に素材と差分のコピーも含まれます。
本描画には、反映したい項目を同じ場所に複製した設計書へ書き込みます。

## 同じ空間で描画する

本番は `key_plan` と `key_layers` を含まない設計書で全コマを 3D で描きます。
[試写](#原画と深度から中割りする)で使った姿勢・布・カメラはそのまま使えます。

```sh
uv run --no-sync --project tools/aether aether render projects/aether-demo/spec.json projects/aether-render
```

`frames_beauty` に仕上げ用の RGB 連番、`frames_depth` に遮蔽深度、`aether_viewer.html` に両者の比較画面ができます。
`finish.json` は描画先のフォルダーで使います。仕上げの動画は検証対象の外へ書き出してください。

顔の手前だけ光粒を抑えるには、`fields` の `bokeh_motes` に `"face_guard": {"part": "head", "radius_m": 0.135, "fade_m": 0.07}` などを設定します。
部位名は実際の素材に合わせます。変形後の部位の重心を追う円の中で、手前の光粒の不透明度を下げるため、深度も変わる場合があります。
人物側のハイライトは設計書直下の `"character_light": {"highlight_knee": 0.85}` で圧縮できます。背景と光粒の明るさは保たれます。

[試写の設定例](#代表コマで背景塗膜合成を比べる)の `look` で人物の主線とハイライト、`lens.shutter_angle_deg` で動きに沿ったぼけを指定できます。
光粒を人物の周りから遠ざけるには、効果ごとに `keepout_radius_m` と `keepout_offset_m` を指定します。
[設定範囲・処理順・制限](../tools/aether/README.md#主線と光と動きの設定)も確認してください。

### 高速版を使う

通常は NumPy で描きます。人物の変形と粒子の重ね合わせに Numba を使う場合は、次のように実行します。

```sh
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/aether aether render projects/aether-demo/spec.json projects/aether-fast --backend numba
```

初回はコンパイルの時間が掛かります。再生成は `render.json` と `manifest.json` に記録した実装を使います。高速版で凍結した出力の復元時も `uv sync` に `--extra fast` を付けてください。

### 姿勢などを直したコマだけ描き直す

```sh
uv run --no-sync --project tools/aether aether render projects/aether-demo/spec.json projects/aether-edited --reuse projects/aether-render
```

前回の出力を作ったあと、元の設計書や姿勢を編集して実行します。前回の出力内にある `source` は残しておきます。出力先には別の空のフォルダーを指定します。

### 中間の PNG を作らずにコマを渡す

Python から `aether.api.stream_render_frames` を使うと、各コマの描画バッファーを直接受け取れます。次は本体と Aether を同じ Python 3.13 環境に導入し、合成デモの全16コマを無音の MP4 にする例です。

```python
from pathlib import Path

from aether.api import stream_render_frames
from mv_pipeline.encode import write_video

scene = Path("projects/aether-demo")
packets = stream_render_frames(scene / "spec.json", cas_dir="projects/aether-cache")
write_video("projects/preview.mp4", (p.rgb for p in packets), (384, 288), 12, 18, 16)
```

`FramePacket` にはカメラの `T`・`fps`・`size`（幅、高さ）、`rgb`（高さ×幅×3、uint8）、入力の指紋 `input_sha256` と再利用の有無 `reused` が入ります。`include_depth=True` で `depth`（高さ×幅、uint16）も受け取れます。`key_plan` がある場合は選択されたコマだけが返ります。`key_layers` を使う場合や台帳・ビューアーも必要な場合は通常の `aether render` を使います。

`cas_dir` または環境変数 `ORPHEUS_CAS_DIR` で専用の保存先を指定します。両方あれば引数が優先され、両方とも省略するとキャッシュしません。色と深度を非圧縮で別々に保存し、それぞれ直近の `cas_max_entries` 件（既定512件）を残します。深度を後から初めて要求した場合や、サイズ・内容の検査に失敗した場合は再描画します。

`previous=Path("projects/aether-render")` を渡すと、キャッシュにないコマを検証済みの描画結果から読み取れます。保存先は前回の結果の外に置いてください。カメラや姿勢だけでなく、残像やシャッターで参照する近接コマの変更も再計算の対象になります。

### 描画を並列にする

```sh
uv run --no-sync --project tools/aether aether render example/spec.json first --jobs 2
uv run --no-sync --project tools/aether aether render example/spec.json edited --jobs 2 --reuse first
```

`--jobs` の既定は 1。撮影順に 4 コマずつ組にして、再利用できたコマを除いた組をワーカーに渡す。
組の境界は並列数によって動かない。各ワーカーの数値計算を 1 スレッドに制限し、
静止粒子・姿勢・表情・頂点補正の配列は読み取り専用のメモリマップで共有する。
空き物理メモリの 6 割を見積もり上の上限にし、CPU 数と未処理の組数も考慮して並列数を下げる。
メモリが不明な場合は直列になる。メモリ消費は画角や重なりで変わるため、これは上限の保証ではない。
実際の並列数 `workers` と再利用数 `reused` は端末の結果にだけ出る。台帳は `T` の昇順で、
`--jobs 1` と `--jobs 2` の全ファイルの一致を合成素材で照合する。

設計書に `"cloth": "corrected/cloth.npz"` を足すと、
[部位別の補正](daedalus.md#ボーンごとの距離場で接触を補正する)を同じテイクの骨行列と合わせて使える。
補正後の `poses.npz` を使い、粒子を焼いたときと同じ `model.npz` をテイクに置く。
`ids` は頂点番号、`offsets` はスキニング後に足すワールド座標の移動量（コマ数×対象頂点数×3、m）。
三角形内の位置で補間し、表面の向きと粒子の広がりにも反映する。接写専用の平面には使えない。

同じ実装と環境で検証できた `render` の出力またはその凍結先を使います。`render.json` の各コマの `input_sha256` が一致すると、カラーと深度を一緒に写します。人物の粒子、姿勢、表情、頂点補正、カメラ、背景、光学・照明と効果の設定が判定に入ります。`ribbon_trail` がある場合は、同じカットで軌跡の長さに応じた過去の位置と、その補間に必要な直前の位置までを照合します。シャッター角を指定して動きをぼかすときは、前後のカメラ、姿勢、表情、背景粒子の位置も照合します。写した数は実行結果の `reused` に出ます。指定しても作品の出力や再生成の手順は変わりません。

NPZ の配列を行優先から列優先へ変えると、同じ数値でも浮動小数点の加算順序が変わり、深度の丸めに影響する場合があります。判定には数値と配列のメモリ配置を含めます。

`aether shot` の設計に `shot_id`（整数または文字列）を入れると、カメラの各行に `x_shot_id` として出力します。Aether で直接読むカメラ行では `shot_id` とも書けます。同じ行に両方は指定できません。値が変わるたびに光の帯の位置履歴を切り、`lens.shutter_angle_deg` の計算もカット内に限ります。カットの両端では片側だけを使い、1コマならぶれを加えません。省略を続ける間は1つのカットです。

### 人物の動きにぶれを付ける

設計書に `"motion_blur": {"shutter_angle_deg": 180}` を加えると、1コマの半分の時間を露光します。角度は0～360度です。省略時と0度では人物の曲線ぶれを付けません。カットの最初と最後、カメラ表の欠番の前後はシャッターを閉じた扱いにします。人物とカメラの相対運動や背景も含めて画面上の直線移動でぼかす場合は `lens.shutter_angle_deg` を選びます。両方を同時に正の角度にはできません。

前後の姿勢と表情を反映した粒子の位置から、速度と曲がり方を計算します。各粒子を平均位置へ動かし、広がりと明るさを調整して1回で描きます。人物だけが対象です。大きな弧は1つの楕円で近似します。ぶれを付けるコマでは `--reuse` も前後の姿勢と表情を照合します。

### 髪や布と同じ風で空間の粒子を動かす

Daedalus と Aether に同じ内容の `wind_field.json` を置きます。世界座標の単位は m、時刻の単位は秒です。1コマ目が時刻0で、カットが変わっても時計は進みます。座標は +Z が上です。

```json
{
  "schema_version": "wind-field/0.1",
  "accepted": false,
  "base_mps": [0.08, 0.0, 0.01],
  "gusts": [
    {"origin_m": [0, 0, 1.4], "direction": [1, 0, 0],
     "start_s": 0.4, "duration_s": 1.2, "propagation_mps": 6, "peak_mps": 0.8}
  ],
  "waves": [
    {"k_rad_m": [1, 2, 0], "direction": [0, 1, 0],
     "amplitude_mps": 0.06, "frequency_hz": 0.8, "phase_rad": 0.2}
  ]
}
```

- `base_mps` は定常風の XYZ 速度です。`gusts` と `waves` は省略できます。風向の `direction` はゼロ以外のベクトルを単位長にそろえます。
- 突風は原点 `origin_m` で `start_s` に始まり、風向へ `propagation_mps` で進みます。各点で `duration_s` の間に余弦曲線で風速が0から `peak_mps` まで上がって0に戻ります。上の例では原点から +X 方向に1.8 m 進んだ点で0.3秒遅れます。
- 進行波は最大3本まで指定できます。各成分は `amplitude_mps × sin(k_rad_m · 位置 − 2π × frequency_hz × 秒 + phase_rad)` です。初期位相は省略すると0です。

Aether の設計書に `"wind": "wind_field.json"` を追加します。霧、光粒、光の帯、オーラには、風を受ける前の各点で時刻0から現在までの風速を積分した変位を加えます。各効果の `wind_coupling` は0以上の倍率で既定は1です。人物に固定したい効果は0にします。風の指定が無い場合は倍率も省きます。ファイルの中身を変えると再利用を解除します。等倍試写の `film` と本描画では、風で動かした後に `keepout_radius_m` を適用します。`lens.shutter_angle_deg` で参照する前後の粒子も、それぞれの時刻で風を受けます。

### 花びらの通り道を指定する

`fields` に `falling_petals` を加えます。下の例は30 fpsの61コマ目（2秒）に、1枚を手元の狙った座標へ通します。残り31枚は周囲で世代を入れ替えながら舞います。

```json
{
  "kind": "falling_petals",
  "count": 32,
  "targets": [{"T": 61, "position_m": [0.42, -0.22, 1.12]}],
  "offset_m": [0, 0, 0.3],
  "radius_m": 1.4,
  "height_m": 1.8,
  "fall_mps": 0.42,
  "sigma_m": 0.014,
  "speed": 1.0,
  "color": [1, 0.53, 0.44]
}
```

- `T` は1からの絶対コマ番号、`position_m` は世界座標の XYZ です。1項目につき1枚が、その1秒前から1秒後まで舞い、両端の0.18秒で滑らかに現れて消えます。途中のコマだけを描くときも同じ一覧を与えます。
- 目標を持つ花びらは切れ込みと反りのある曲面で、`position_m` はその中心が通る点です。周囲の花びらは1粒の薄い楕円で描きます。`render.json` の `samples[].count` は曲面を構成する粒を含むシーン全体の描画粒数です。
- `count` は目標を含む枚数で、省略時は目標の数、目標が無ければ128です。余りの花びらは `offset_m` を底の中心とする半径 `radius_m`、高さ `height_m` の円柱に、1秒分の落下を見込んで配置します。踊り手の動きに追従しません。
- `speed` は回転の倍率です。移動には花びらの位置での風速に `wind_coupling` を掛け、下向きに `fall_mps`（既定0.42 m/s）を加えます。風を省くと鉛直に落下します。顔の前で薄くするには光粒と同じ `face_guard` を指定します。
- 目標から1秒戻って出発点を求め、そこから進め直した軌道を描きます。120 Hz で往復し、別の細かい刻みでも到達誤差を調べます。どちらかが0.05 mmを超えた花びらだけ240 Hz、次に480 Hzでやり直します。届かない場合や検算に毎秒65,536回を超える刻みが必要な場合は、描画前に停止します。
- `keepout_radius_m` を指定したときは、避けたい球の中心に近づくほど花びら1枚全体を薄くします。通過点は動きません。`lens.shutter_angle_deg` の計算は同じ花びらの前後の位置を使い、同じ番号で次に舞う花びらへはつなぎません。
- `render.json` と `film` 試写の `preview.json` の `petal_targets` に、効果と花びらの番号（0始まり）、出発時刻と位置、目標と順算での到達点、描画用の `hz` と `error_mm`、検算用の `check_hz` と `check_error_mm` を残します。風速が一定のときは式で検算するので `check_hz` は0です。誤差は花びらの中心の世界座標で測ります。画面外や遮蔽物の奥に置いた場合の見え方は、色と深度の連番で確認します。

## 原画と深度から中割りする

**表面投影で試写する**

[本番の全コマ描画](#同じ空間で描画する)は色と深度を残す。試写には本番用の設計書（`aether-spec/0.1`）に
`"key_plan":"curve/keys.json"` を足した `preview.json` を使う。

```sh
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/aether aether keyflow preview.json filled
uv run --no-sync --directory filled mv dance finish finish.json --out ../movie
```

試写は実験段階。メッシュの `take` と、同じ姿勢・カメラで
[`daedalus inbetween` が確定した原画計画](parallel-rendering.md)を使う。
モデル、骨格、姿勢、カメラ、投影点のハッシュを描画前に照合する。先頭と末尾を含む連続した
1 カットごとに実行する。初回は Numba のコンパイル時間がかかる。

- 全時刻の変形した表面に投影点を置く。布の変位や表情を反映し、顔の目印が揃えば顔を保護する。
  揺れ鎖があれば各原画区間を独立に解くゼロ固定ばね（`e(k)=0, de/dt(k)=0`）で追従し、全コマの投影点から決めた
  端点速度を使うため、別の区間に原画を追加・修正しても変更のない区間は変わらない。`keyflow.json` に各処理の有無が残る。
- 計画した原画だけを 3D で描く。`key_layers` が残っていても層を分けず、原画の RGB と 16 bit 深度、
  点の軌道をメモリ上で中割りに渡す。`--jobs` は原画描画の並列数の上限。中割りは時刻順に進む。
- 画像は完成した `frames_beauty` の各コマを一度だけ保存する。原画の別コピー、層別 PNG、
  深度 PNG、投影軌道の中間ファイルは作らない。`frames.json` と `finish.json` で仕上げに渡す。
  `keyflow.json` に原画番号や未補完画素数、`manifest.json` にハッシュを記録する。`accepted` は常に `false`。
- `--inspect-tiles` を付けると、画像を書き換えずに 16×16 タイル単位の読み取り専用検査ログ `tiles.json`
  （`aether-tile-inspection/0.1`、`accepted: false`）を書き出す。1920×1080 のように 16 の倍数でない解像度は
  端を反射せず境界複製でパディングし、ワープ変位が 0.25 画素未満の静止タイルを除外してから
  面積 5% 相当の上位タイルを選ぶ。`--reuse` で引き継いだ区間もそのまま照合・再利用できる。
- 再試写は別の出力先に `--reuse filled` を指定する。原画の描画入力と区間内の全時刻の投影・追従が
  同じ区間では保存済みの色連番を照合して使う。変更区間は必要な両端の深度も描き直す。
- 単色の `background_rgb` の前の人物を想定する。両端で隠れた面、細線や動く背景は崩れ得る。
  中間深度を必要とする合成や最終確認には全コマ描画を使う。

**保存済みの原画と深度を使う**

既存の `aether-keyflow/0.1` を渡す場合は、保存した原画の位置と途中の全コマの投影点を使い、
色と深度の両方を出力する。以下の `flow.json` はこの経路で使う。

```sh
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/aether aether keyflow flow.json filled --jobs 2
uv run --no-sync --project tools/aether aether keyflow flow.json revised --jobs 2 --reuse filled
uv run --no-sync --directory filled mv dance finish finish.json --out ../movie
```

`flow.json` の例

```json
{"schema_version":"aether-keyflow/0.1","render":"source/render.json",
 "keys":[1,4,7],"anchors":"track.npz","background_rgb":[0,0,0]}
```

- `render` は `aether-render/0.1`。昇順の `keys` の `T` だけが必要で、ほかのコマの画像は読まない。
  `samples` の `file` は RGB PNG、`depth` は同じ大きさの 16 ビットグレー PNG。深度 0 は背景で、近いほど値が大きい。
  設計書のパスは設計書から、画像は `render.json` からの相対パスで指定する。
- NPZ の `anchors` は先頭から末尾の原画まで両端を含む `(コマ数, 点数, 3)` の数値配列。
  同じ列は全コマで同じ点を指す。左上画素中心を (0.5, 0.5) とする右・下方向の座標（px）と、
  カメラから前方への深さ（m）を入れる。近い 4 点で各画素を動かし、前後で隠れ方が違う所は手前を残す。
  両端で隠れた背景には `background_rgb`（各 0〜255、既定は黒）を使う。大きな回転には原画を足す。
- `--jobs` は既定 1。原画区間を固定し、空き物理メモリの 6 割と CPU 数を上限に分配する。
  メモリが不明なら直列で処理する。実際の並列数は端末にだけ表示する。
  1 と 2 で色・深度・台帳を含む全ファイルの一致を CI で確認する。速度向上は入力と環境による。
  原画区間を最大 4 組ずつまとめ、隣り合う区間の同じ層に限って、境界の距離場と近傍点の計算を共有する。
  深度の縮尺が変われば近傍点は再計算する。再利用で区間が飛んだ場合、計算結果を持ち越さない。
  [合成例での時間と出力の比較](evaluations.md#隣り合う原画の計算と並列数)を参照。
- 原画はバイト列を維持する。`frames.json` と `finish.json` は仕上げへの受け渡しに使える。
  差し替え後の出力先には新しいディレクトリを使う。前回のフォルダを `--reuse` に渡すと、
  両端の色と深度、端を含む全時刻の投影点、出力条件、実装と実行環境が一致する区間だけ
  既存の中割りを引き継ぐ。参照した区間の色と深度をそれぞれ前回の記録と照合し、不一致なら
  公開前に停止する。原画は今回の入力から複写する。再計算区間数と再利用区間数は標準出力にだけ残す。
  `keyflow.json` に原画と点、区間ごとの入力ハッシュ、`manifest.json` に出力ファイルの SHA-256 を記録する。
  自動採否は行わず `accepted` は常に `false`。

### 部位の重なりと線の太さを保つ

`aether render` の設計書には次の 3 項目を個別に追加できる。
`poses` は元のモデルに適用する補正済みの剛体変換。指定しないときは従来どおり take の姿勢を使う。
`key_plan` は描画前に決めた 1 始まりの撮影時刻 `T` の一覧。最初と最後を含む。
Daedalus で投影した計画では、描画前に骨格と数値リグも照合する。鎖の先端を変えたり、
リグを加えたり外したりしたときは、モデルと姿勢が同じでも再投影する。
`key_layers` はスプラットを部品名で重複なく分ける。省略した `body` には残りが入る。

```json
{
  "poses": "simulation/poses.npz",
  "key_plan": "curve/keys.json",
  "key_layers": {"back": ["cape"], "front": ["hand.L", "hand.R"]}
}
```

`aether-key-plan/0.1` の `accepted` は false、`images_opened` は 0。
`resolution` と `fps`、昇順の `keys`、同じフォルダーからの相対名 `anchors` を持つ。
`sha256` の `camera`、`poses`、`anchors` と、記録があれば `model` を描画前に照合する。
原画だけを出すときは `frames.json` の `missing` に未描画の番号を残す。全コマが揃うまで
仕上げ指示書は生成しない。

部位を分ける場合も、原画の色と深度は通常の全体描画で保存する。同じ変形と投影を使って
奥・胴体・手前の 3 組の RGBA と 16 ビット深度を書き出す。
奥に人物の部品を置いた場合は、背景と場の効果を別の `scene` に書き出す。奥が空ならその枠を背景に使う。
旧版で奥の部品と背景を同じ画像に描いた原画は、分けて描き直す。
中割りの指示書には描画に使った計画を指定する。

```json
{"schema_version":"aether-keyflow/0.1", "render":"source/render.json",
 "key_plan":"curve/keys.json", "sharp":true, "ink_threshold":64}
```

- 投影点と各層はスキニングの骨番号で対応する。複数の点を同じ骨に付ける場合、NPZ の
  `bones` は点ごとの骨番号。登録した寄りの原画は部品番号を使う。層が決まっている場合は
  点ごとの整数 `layers`（奥から 0, 1, 2）を優先する。動く部品に対応する点がなければ停止する。
- 3 組を独立にワープし、画素ごとに遠い面からアルファ合成する。層内は原画両端の焦点距離と点の奥行きから投影倍率の中央値を取り、2 画素分の実寸を 5〜25 mm に収めて深度差の許容幅にする。層どうしの深度比較には許容幅を使わない。同じ深度では背景・奥・胴体・手前の順。
  各層と背景の照合値も区間ごとの再利用条件に含める。
- 背景には人物の動きや線の補正をかけない。両端が同じならそのまま使い、異なる場合は画面上で
  透明度を考慮して色と深度を補間する。カメラの移動や粒の軌道は復元しないので、大きく動く場面では原画を増やす。
- `sharp` の既定は false。true では不透明部分の輪郭と、明るさが `ink_threshold`
  （0〜255、既定 64）未満の線を符号付きユークリッド距離に変換してから運び、境界を復元する。
  単層の RGB と深度にも使える。暗い塗りを含む絵では線の扱いを原画と見比べる。
- 同じ層の中の前後関係や、どの原画にも写らない面は復元できない。両端で背景の静止画が
  変わる区間は分割する。交差や速い回転は直接描画とも見比べ、仕上げに使うかは人が判断する。

## 光を前後から言い当てて描く

`aether laplace` は、Daedalus の人物が動く場面を 1 画素ずつ計算で描きます。空・月・水面・花畑・花びら・光の粒も数式から作るので、背景の素材は要りません。
少ない所だけを測り、間を前後から予測して検算する「ラプラス予測描写」のうち、光と景色を受け持つ部品です。描くコマを減らす中割りと、髪や布の先読みは別の道具にあります（[つなぎ方](#ほかの道具とのつなぎ方)）。
Blender、画像生成、学習した重みは使いません。人物は粒子に変えず、面のまま描きます。

譜面から動画まで 1 回で試すには [譜面から、計算だけで動画を描く](recipes/laplace-film.md) を使います。自分の `take` とカメラがあるときは、次の 3 行です。

```sh
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/aether aether laplace projects/night/film.json projects/night/film --proof 4
uv run --no-sync --directory projects/night/film mv dance finish finish.json --out ../video
```

`film.json` に必ず書くのは 3 つです。`take` は `daedalus build` の出力、`cameras` は [`aether shot`](#画角と余白からカメラを作る) の出力で、設計書のあるフォルダーからの相対パスにします。

```json
{
  "schema_version": "aether-laplace/0.1",
  "take": "take",
  "cameras": "cameras.json"
}
```

[接触を補正した](daedalus.md#ボーンごとの距離場で接触を補正する)ときは、同じ `film.json` に
`"poses": "contact/poses.npz"` と `"cloth": "contact/cloth.npz"` を足します。
各ファイルはまず `take/` の中を探し、そこになければ設計書のあるフォルダーから解決します。
省略時の姿勢は常に `take/poses.npz` で、布の補正は省略できます。元のテイクの中にファイルを追加する必要はありません。

### どこを予測し、どこを測るか

人物の場所と向き、カメラ、背景は、全部のコマで計算します。予測するのは、主な光と後ろの光が表面のどこに届くかです。影を作る相手を全部調べるので、姿勢やまわりの光の計算よりずっと重い所です。

1. 2/15 秒ごと（60 fps なら 8 コマごと）に、表面の全部の点で光を測ります。
2. その間は 1/30 秒ごとに、過去に測った光と未来に測った光を今の姿勢の点に当て、画面での色を比べます。まわりから届く柔らかい光は、このときに計算します。
3. 差が 6/255 以下の点は、間の値を使います。超えた点は、その瞬間の光を測ります。測った値は、次に比べるときの新しい端になります。
4. 間だけに来て去る影は、過去と未来を比べても分かりません。粗い影の絵も描き、予想と違う所を測ります。
5. 比べ終えた瞬間どうしの間（60 fps なら 1 コマ）は、まっすぐつなぎます。

端の値を決めると間がいちばん滑らかに決まるのがラプラス方程式の解で、時間のような 1 本の線の上では直線になります。合わない所で測った値を端に足して解き直すのが、この描き方です。
カットの切れ目（コマの欠番と `shot_id` の変わり目）はまたぎません。

### 場所・光・レンズを変える

`film.json` に `place`（場所）、`light`（光）、`film`（レンズとシャッター）、`predict`（予測）を足します。書かない項目は既定の値です。

```json
{
  "schema_version": "aether-laplace/0.1",
  "take": "take",
  "cameras": "cameras.json",
  "place": {
    "moon": {"right_deg": 6, "up_deg": 12, "size_deg": 9, "color": "#ff5a48", "shade": "#b3201c", "glow": "#d8304a"},
    "sky": {"high": "#0a0206", "low": "#3a0d18", "clouds": "#8a2438", "ridge": "#120409"},
    "flowers": {"density": 1.4, "kinds": [["#5c0510", "#e8202c", "#ff7a6a", "#2c3a20"]], "shares": [1]},
    "petals": {"colors": ["#e0202c", "#ff8a80"]},
    "gusts": [[2.5, 1.0]]
  },
  "light": {"behind": "#ff8a7a", "follow": 0.7},
  "film": {"samples": 8, "shutter_deg": 180, "soft": 1.0}
}
```

花は、人物が通る所とカメラの前には生えません。足が水面に触れると波紋が広がります。位置と大きさは人物の身長に合わせて決まります。
水面は高さ 0 にあります。カメラは、いちばん低いコマでも身長の 5% より上に置きます。
全部の項目と範囲は [Aether の README](../tools/aether/README.md#光を前後から言い当てる描画) にあります。

### 回転の速い腕や、途中だけ通る影を描く

次の設定はそれぞれ独立に試せます。省略すると従来の描き方になります。例の骨名と頂点番号は手元の `take` に合わせてください。

```json
{
  "film": {"joint_pivots": true},
  "predict": {
    "capsules": [{"start": "Forearm.R", "end": "Hand.R", "radius_m": 0.055}],
    "sweep_step": 4,
    "transport": [
      {"layer": "shadow", "vertices": [12, 13, 14, 15]},
      {"layer": "rim", "vertices": [80, 81, 82, 83], "base": 0.2}
    ]
  }
}
```

- **回転**　`joint_pivots` は、各骨の付け根を世界座標でまっすぐ動かし、向きを最短の回転でつなぎます。シャッターを開けている間の見本ごとに姿勢を計算し直すので、計算は増えます。布のずれは姿勢を決めた後に足します。途中で折り返す動きも拾うため、露光の前半と後半の速いほうに合わせて見本の数を決めます。花が手前に重なる範囲には、各時刻の腕の弧や布のずれも含めます。拡縮・せん断・鏡映を含む骨行列には使えません。大きく回る方向が曖昧になる半回転付近では、間の姿勢も与えてください。
- **影**　`capsules` は二つの関節を結ぶ線分に太さを持たせ、影が通る場所を指定します。光ごと、カプセルごとに区間内の全コマを囲い、各コマで光に向けて見た線分との距離と奥行きを調べます。受け側の動きも含め、通過直前と直後を含む候補点で実際の面の影を測り直します。`check` の合間にも働きます。指定した太さからはみ出す髪や袖、コマの間だけの動きは保証できません。従来の `watch` も併用できます。候補が広いと全計算に戻ります。
- **光の移動**　`transport` は柄を塗る前の影や逆光だけを、頂点列に沿って運びます。移動方向に沿うほぼ等間隔の点を、同一部品のつながった辺の順に並べます。層ごとに同じ点は 1 回だけ使えます。逆光は `base` から明るくなった分と暗くなった分を別々に運びます。滑らかな環境光は従来どおりです。測り直した点が列にあるか、前後の測定時刻が点ごとに異なるときは、その列の輸送を見送ります。光が交差する所や列の外から入る所では、間で光を測ってください。

関節を使う二つの設定には `skeleton.json` の `rest`（骨ごとの付け根、m）が必要です。`poses.npz` に `names` がある場合は骨の順序も照合します。光の設定を比べるには同じシャッター設定で `--proof` を付け、測った割合と人物の画素差の両方を確認してください。

### 結果を確かめる

- `laplace.json` の `summary` に、全部の点を測ったコマ数 `whole` と、測った点の割合の平均 `measured` が残ります。`light` にはコマごとの割合があります。`asked` が 1 なら全部、0 なら前後からの値だけで描いたコマです。
- `--proof 4` は、全部を測らなかったコマから 4 枚を選び、全部の光を測った絵と人物の画素で比べます。`over_8` は 8/255 を超えて違う画素の割合、`p999` は 99.9% の画素が収まる差です。
- `--against 前回の出力` は、同じ設計書を描き直した結果と前回の全ファイルを照合します。前回のファイルも読み直すので、壊れたり消えたりした物も見つかります。違いがあれば終了コード 1 です。
- `--frames 1 60 120` は、そのコマだけを描きます。前後のコマも計算するので、全編を描いたときと同じ絵になります。
- 途中で止まったときは、同じ命令でもう一度実行すると続きから描きます。入力・実装・環境・`--frames` が同じときだけ続けます。

基準にしたいときは `"predict": {"every": 1}` とします。予測をせず、全部のコマで全部の点を測ります。

### 変更のない区間を再利用する

`ORPHEUS_CAS_DIR` に保存先を指定すると、光を測る区間ごとに入力を照合して、同じコマの PNG と光の測定値を再利用します。
Python からは `LaplaceRequest` の `cas_dir` が優先されます。両方とも未指定なら無効です。
保存先はテイクや描画結果の外に置きます。`cas_max_entries` の既定値は 512 コマです。

姿勢、布の頂点番号と変位、表情、カメラの前後のコマ、水面の接触に加え、実装・実行環境と実際の花畑などの配置を照合します。
カメラを一部しか動かしていなくても、花の配置が変われば全区間を描き直します。
再利用したコマ数は実行結果の `reused`、新しく描いた数は `painted` です。中断から復帰したコマは別扱いです。
実行時間と再利用数は `laplace.json` に含めません。`--proof` の検算は再利用した絵でも実行します。

### ほかの道具とのつなぎ方

`aether laplace` が受け持つのは、人物に当たる光と景色です。踊り・揺れ・描く枚数を決める道具は別にあります。

| したいこと | 使う道具 | `aether laplace` で描くとき |
| --- | --- | --- |
| 譜面から踊りを作る | [`terpsichore dance`](terpsichore-dance.md) | そのまま描けます（[手順](recipes/laplace-film.md)） |
| 急な動きの手前で、髪や布の揺れを直しておく | [`ctx.sway` の `lookahead`](daedalus-craft.md#急な動きの手前で髪や布を調整する) | そのまま描けます。直した揺れは `poses.npz` に入ります |
| 髪や布に、場所と時刻で変わる風を当てる | [`wind-field/0.1`](#髪や布と同じ風で空間の粒子を動かす) | 髪と布には効きます。花・花びら・光の粒は `place.gusts` の風で動き、このファイルを読みません |
| 花びらを狙った所へ通す | [`falling_petals`](#花びらの通り道を指定する) | 使えません。`aether render` で描きます |
| 描くコマを減らす | [`daedalus inbetween`](daedalus.md#原画のコマをエンジンに決めさせる) | つながっていません。`aether laplace` は全部のコマを描きます。`inbetween` は正投影だけで、遠近の付いたカメラの絵は扱えません |

### 時間と限界

- 計算は CPU だけです。`--extra fast`（Numba）が要ります。初回はコンパイルの時間が掛かります。
- 予測で減るのは光の計算だけです。1 コマの時間の多くは人物・花・水面を何回も重ねて描くのに掛かり、全体では 1 割ほどしか速くなりません。予測した絵と全部を測った絵の差は[評価の記録](evaluations.md#光を前後から言い当てた絵と全部を測った絵)にあります。
- 場所は夜の水辺だけです。3DGS・4DGS の背景や、部屋・昼の景色は描けません。
- 1 回の実行で描く人物は 1 人です。人物どうしの影や接触は扱いません。
- レースやまつ毛のように、透明な所で形を切り抜く塗り（`alpha_cutoff` を使う絵）は描けません。始める前に、その絵の名前を出して止まります。
- 袖や裾の内側が見えている所は、前後を比べる検算に入りません。全部を測ったコマの値をまっすぐつなぎます。
- 人物の動きは、骨（`poses.npz`）と形で動く表情（`acting.npz`）から読みます。布の点を 1 つずつ動かした結果は受け取れません。
- 目と口は、形で動く表情だけです。Daedalus の `faces.json` にある、絵を描き替える目と口は読みません。
- 技術検査だけで、動きや絵の良し悪しは判定しません。`accepted` は常に `false` です。

## 出力を照合する

```sh
uv run --no-sync --project tools/aether aether verify projects/aether-demo/render --spec projects/aether-demo/spec.json
```

`manifest.json` のある工程の出力か、`freeze.json` のある凍結先を指定します。
`--spec` を付けると元の設計書と入力も照合します。検査結果は標準出力の JSON で確認します。
作品の採否は人が決めます。マニフェストとレポートの `accepted` は常に `false` です。

## 別の場所に再生成する

```sh
uv run --no-sync --project tools/aether aether replay projects/aether-demo/spec.json projects/aether-demo/render projects/aether-replay
```

元の出力と同じ工程を実行し、マニフェストを含む全ファイルをバイト単位で比較します。
同じ実装と環境で照合してください。終了コードは成功で 0、再生成の差異で 1、入力・検証エラーで 2 です。

## 入力と結果を凍結する

```sh
uv run --no-sync --project tools/aether aether freeze projects/aether-demo/spec.json projects/aether-demo/render projects/aether-frozen
```

再生成が一致したときだけ、`take` に結果と入力の控え、`src/aether` に実装を保存します。
依存パッケージは `uv.lock` から復元します。凍結先を移したら、そのフォルダーで `uv sync --locked --no-dev`、
`uv run --no-sync aether verify .` の順に実行します。

## 再演する瞳の全密度検査

`aether render` と `aether preview` の入力に `recast` を指定できる。
[再演コマンド](decompile.md#衣装と体格を替えて全カットを再演する)が各カットの
`face`（顔の表面）、`irises`（瞳の部品名の配列）、`occluders`（検査する前景部品名の配列）、
`stage_recipe`（台帳の背景）を設定する。顔と虹彩と遮蔽物には別の部品を割り当てる。

投影・露光・焦点処理の後、虹彩に寄与する粒子をすべて使い、画素単位の深度範囲を得る。
虹彩の手前の顔表面だけで透過率が 0.5 以下になる画素は裏側と見なし、保護しない。
対象の前景、舞台、霧や花弁が可視の瞳より手前か同じ深度にあるとき、その画素への
寄与を落とす。Numba でも該当タイルは共通の NumPy 経路で深度順に合成する。
合成直前に残った正の寄与を数え、`samples[].recast` に `iris_pixels`、
`hidden_by_face_pixels`、`suppressed_samples`、`remaining_samples` を残す。
粒子と画素の組の数と画素数は別の指標。瞳のない背面や閉眼もあり、残数ゼロだけでは
表情や構図の良さは決められない。未登録の衣装部品は検査しない。

## 袖の表面補正と旋回の試写

Daedalus の主カットで `sway_drape` を使ったら、同じテイクの `poses.npz` と `cloth.npz` を組にする。
`take` に `figure` を指定し、その下に布を置いた場合は、次のように指定する。

| コマンド | 指定例 | パスの起点 |
| --- | --- | --- |
| `aether render` | `"cloth": "figure/cloth.npz"` | 設計書のフォルダー |
| `aether laplace` | `"cloth": "cloth.npz"` | `take` の中を優先し、なければ設計書のフォルダー |

別の頂点順や別の長さの動きと混ぜない。`closeup25d` との併用はできない。
`render` は面上の粒子の位置と接線を一度だけ補正し、その結果から向きと広がりを求める。
検証した主カットでは接触する部品を `feather_steps=0` でベイクした。
`laplace` は頂点に適用し、露光の両端も同じカットに収める。
布を省くと従来どおり骨だけで描く。布の入力を変えたら直前の結果をそのまま使わず、再描画で確認する。

通常の試写は [表面投影で試写する](#原画と深度から中割りする) を参照。
配列から個別に試す場合は Python から `aether.keyflow` を使える。カットごとに初期化する。
`anchors` は 0 と最終コマを含む昇順の原画番号、`turn_end` はその中の回転終了コマ。
`sensors` は手首、袖先などをそれぞれ `[コマ, 点, 3]` の列にした辞書。
各点は画面の x, y（px）と正の奥行き（m）。`targets` は頭や胸の中心の列と横・縦半径（m）の組を名前ごとに渡す。

```python
from aether.keyflow.reserve import reserve
from aether.keyflow.preview import preview

keys, stamp = reserve("keys.json", anchors, sensors, width=width,
                      focal=focal_px, fps=fps, last_turn=turn_end, targets=targets)
for drawing in preview(keys, read, tracks, face, parts,
                       background=background, near=near_m, far=far_m):
    save_rgb(drawing.frame, drawing.rgb)
```

`reserve` は回転直後の揺れの収まり、速度の山、次の原画までの移動量と前後関係の逆転を調べる。
描画前に原画の一覧、理由と入力列の照合値を `aether-exposures/0.1` に記録し、既存ファイルとの違いはエラーにする。
理由はコマ番号と種類、同じ種類では内容を表す JSON の順で記録する。辞書の挿入順を変えても同じ記録になる。
別の実行で `expected=stamp` を渡すと記録そのものの SHA-256 も照合する。
`read(i)` は選んだコマだけを直接描き、不透明 RGB8 と背景 0、近いほど大きい線形深度 uint16 を返す。
`tracks` は全追跡点の投影列、`parts` は点ごとの部位番号、`face` は保護する顔の 6 点の画面座標。
中割りは色だけで、`z16` は `None` になる。新しい面や細い線が崩れることがあるため、
深度合成、納品、誤差の参照には全コマを直接描く。接写用の `aether.portrait.Details` は
`Binding` で渡した顔の部品と `Landmarks` の位置に合わせ、輪郭、髪、装飾などを描き分ける試作である。

## きっかけの表から嵐の舞台と効果音を描く

`aether storm SPEC DIR` は、1 枚のきっかけ表（`cues/0.1`）を唯一の時刻源として、3 層ハイブリッド嵐舞台（`stage/0.1`）、モーメント保存で最大 64 本に圧縮した稲妻の線光源、UV 格子 XPBD 布の突風応答、および 7 層 48 kHz ステレオ物理効果音をまとめて生成し、指定コマまたは全コマを描画します。実験的（`experimental`）な操作であり、出力レポート `storm_report.json`（`aether-storm-run/0.1`）の `accepted` は常に `false` です。

```sh
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/aether aether storm spec.json out/storm --frames 0 12 24
```

- `--backend auto`（既定）はヘッドレス OpenGL 3.30（ModernGL）が使えれば `--backend opengl` を選び、使えない環境では `--backend cpu`（決定論 CPU 試写経路）へ自動で切り替わります。
- `--frames 0 12 24` のように 0 始まりのコマ番号を渡すと、そのコマだけを描きます。前コマの状態を引き継がない純粋関数として評価するため、途中コマからの単発描画と先頭からの連続描画で同じ結果になります。
- 設計書に `"sound": false` を書くと、`sound/mix.wav`・`sound/oto.json`・`sound/oto.png` の合成を省きます。

### 設計書ときっかけ表の因果指定

`spec.json`（`aether-storm/0.1`）は同じフォルダー内の相対パスで `cues`・`camera`・`stage` を参照し、任意で `character`・`poses`・`cloth`・`resolution`・`fps` を受け取ります。

```json
{
  "schema_version": "aether-storm/0.1",
  "resolution": [1920, 1080],
  "fps": 60,
  "cues": "cues.json",
  "camera": "camera.json",
  "stage": "stage.json"
}
```

- **相対時刻と拍への吸着**: 各行は `time_s` の直書きのほか、`"after": "親ID", "dt_s": 0.08` で親イベントからの相対時刻を書けます。表の最上位に `"beats_s": [0.5, 1.0, ...]` を置き、行に `"snap_beat": true` を付けると最寄りの拍へ吸着します。未知のキー、存在しない `after`、循環参照、未登録の `origin_m` 名は読み込み時にエラーで止まります。
- **描く稲妻・鳴らす稲妻・揺らす稲妻の分離**: 連続落雷の `kind: "storm"` では、`"heard_s": [[秒, 強さ], ...]` で鳴らす代表落雷だけを選び、`"cracks": 2` などで枝と低空幹の裂ける音の本数を渡せます。残りの稲妻は `voice: 0` として光と映り込みだけを描きます。着地（`body: true`）直後の静寂ダッキングは `voice > 0` の稲妻が来るまで維持されます。カメラの揺れは行に `shake` や `shake_deg` を書かない既定では、重なった稲妻を足し算せず最も強い 1 本分だけを適用し、時間とともに減衰させます。
- **来歴ハッシュによるキャッシュ保護**: 布キャッシュ（`cloth.npz`）と音束（`sound/oto.json`）には、正規化後のきっかけ表の `cues_sha256` を記録します。表を直したあと古い布や音を混ぜようとすると `verify_cloth_provenance` / `verify_sound_provenance` が不一致で停止します。
- **3 層ハイブリッド舞台と人物設定**: `stage/0.1` は近景の石畳・水面・灯籠に加え、中遠景の湾曲樹冠層（`canopy`）・紅葉樹（`maple_tree`）・手続き生成テクスチャ（積乱雲ドーム・樹冠シルエット・濡れ石法線）をシード固定で組み立てます。GPU シェーダーでは `if` / `discard` 分岐の前に画面微分を取り `textureGrad` でサンプルし、被写界深度は 1 パスの `textureLod` を使うことでドライバー依存の非決定性を避けています。人物を使う場合、顔の基準高さ（`FaceLandmarks`）は静止メッシュから自動推定またはメタデータで上書きでき、肌陰色と白飛び圧縮（`CharacterPalette` の `skin_shadow`・`skin_knee`）も非紫の中立既定値を持ちます。

### まだ無い音と未収録の周辺道具

現在の `aether.storm.sound` は 7 層（`thunder`・`arc`・`charge`・`impact`・`water`・`cloth`・`ambience`）の骨格だけを収録しており、以下の音と周辺道具はまだ入っていません。また、出力音声は波形エネルギーと BS.1770 ラウドネス（`-16 LUFS` 目標・`-1 dBTP` 上限）の機械検査のみを行っており、耳での試聴確認は別途必要です。

| 層・分類 | まだ無い音・機能 |
| --- | --- |
| `charge` | `gather` でだんだん高くなる倍音うなり、`fall` の落下風切り音（出来事 `fall` は現在無音） |
| `impact` | 体着地の 3 回の当たり（片足・もう片足・手）、靴が石畳を叩く板共鳴、石のきしみ、飛散した小石、落雷時の湯気 |
| `water` | 大きな泡、放物線で飛んで落ちる水滴、広がる波の石洗い、`step` の踏む水音、`float` の浮遊小石の接触と滴（出来事 `float` は現在無音） |
| `cloth` | 衣ずれの細かい折れ粒、`rise` と `turn` の動きによる鳴り分け |
| `ambience` | 遠い雷のうなり、水際の泡のゆらぎ、針葉樹の葉の高い風音 |
| `arc` | まばらな強い放電粒、極短の細かい粒、短い火花が放電ごとに一斉に鳴る成分 |
| 周辺道具 | 楽曲の速度や高さを変えずに雷鳴・着地の間だけ少し引く曲重ね合わせ、および 2 本の映像を途中でつなぐ汎用遷移ツール |
