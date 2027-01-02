# Aether

Orpheus 用の CPU ガウシアン描画ツール（試作版、PolyForm Strict License 1.0.0）。Python 3.13 と uv 0.13.5 以上を使います。
本体・人物の制作ツールとは別の環境で動作します。受け渡しはファイルだけです。

## まず両方式を試す

リポジトリ直下で実行します。出力には新規か空のフォルダーを指定してください。

```sh
uv sync --locked --project tools/aether
uv run --no-sync --project tools/aether aether demo projects/aether-demo
```

`projects/aether-demo/render/aether_viewer.html` をブラウザーで開きます。合成人物の前後を光球が回る16コマです。
「左右比較」で仕切りをドラッグすると、同じコマのカラーと遮蔽深度を見比べられます。
再生・停止はスペース、コマ送りは左右キーでも操作できます。HTML はオフライン用で、色と深度の PNG を全コマ埋め込みます。
視点は記録されたカメラで固定です。自由回転はできません。別の角度を試すには `cameras.json` を変更して、別の出力先へ `aether render` を実行します。カメラだけの変更なら `splats_static.npz` は再利用できます。パターン2では背景と人物を同じカメラで描き直してください。
長尺では連番の容量に応じて HTML も大きくなります。

`demo.json` の `checks` に、`stage`・`bake`・`render` の検証と再生成の結果を記録します。
デモは2種類の mv 用設計書も作ります。Orpheus 本体の環境が用意済みなら、PowerShell で次のように両方を動画にできます。
`directory` が `.` のため、それぞれの設計書のある場所で mv を起動します。検証対象の外を出力先にします。

```powershell
$mv = (Resolve-Path .venv/Scripts/mv.exe).Path
Push-Location projects/aether-demo
& $mv dance passes dance.json --out ../aether-preview/passes
Set-Location render
& $mv dance finish finish.json --out ../../aether-preview/finish
Pop-Location
```

- パターン2 は `stage/room` と `stage/room_depth` を、デモ用に別描画した `char`・`char_depth` と重ねます。人物の外縁ではわずかな被覆にも深度を残すため、人物側の到達しきい値だけ 0.5/255 にしています。
- パターン3 は背景・人物・4種類の効果を一緒に描きます。色の透過や散乱を粒子ごとに計算するので、2つの映像は同一にはなりません。

## 記録と再生成

### 描画を高速化する

標準の `--backend numpy` は追加のインストール不要です。標準版も高速版も本体の解析環境と同じ NumPy を使います。人物の変形とタイル内の合成に CPU の複数コアを使うときは、任意の依存を追加します。

```sh
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/aether aether render projects/aether-demo/spec.json projects/aether-fast --backend numba
```

初回は機械語にコンパイルする時間が掛かります。並列数を指定する場合は起動前に環境変数 `NUMBA_NUM_THREADS` を設定します。奥行き順と加算のまとまりは並列数に依存しません。色の丸めや遮蔽深度の境界に近いタイルは NumPy で再計算します。

使った実装を `render.json` の `backend` に、追加の依存の版を `manifest.json` に残します。`--reuse` で異なる実装のコマを混ぜることはありません。`replay` と `freeze` は記録した実装を使います。高速版の凍結先で環境を作り直すときも `uv sync --locked --no-dev --extra fast` を使ってください。

以下の `aether` は上の `uv run --no-sync --project tools/aether aether` を省略したものです。
設計書中のパスはすべて設計書の親フォルダーを起点に、区切りを `/` で書きます。
絶対パス、親への移動、フォルダー外へのリンク、実行コードは使いません。

| コマンド | 処理 |
| --- | --- |
| `aether demo DIR` | 合成素材を作り、背景・ベイク・一括描画の検証と再生成を実行 |
| `aether shot SHOT CAMERAS` | [画角と余白](#カメラと試写)から新しいカメラ表を 1 ファイルに出力 |
| `aether stage SPEC DIR` | 背景の RGB、16 bit 遮蔽深度、照明と要素表を出力 |
| `aether bake SPEC DIR` | メッシュと塗膜から変形前のガウシアンを作成 |
| `aether preview SPEC DIR` | [代表コマ](#カメラと試写)の背景・塗膜・合成結果と確認用の一覧を出力 |
| `aether keyflow SPEC DIR [--reuse PREVIOUS] [--jobs N] [--inspect-tiles]` | [試写の色連番](#表面投影の試写)を作成。既存の原画と深度を入力した場合は色と深度を中割り。`--inspect-tiles` で読み取り専用の動きゲート付き検査ログ `tiles.json` を追加出力 |
| `aether render SPEC DIR [--reuse PREVIOUS] [--backend BACKEND]` | 人物・効果・背景を同じ空間で描き、連番・仕上げ用ファイル・ビューアーを出力 |
| `aether laplace SPEC DIR [--proof N] [--against REF] [--frames T …]` | [光を前後のコマから予測して検算しながら](#光を前後から言い当てる描画)、人物と夜の水辺を面のまま描き、連番・仕上げ用ファイル・コマごとの記録を出力 |
| `aether storm SPEC DIR [--frames T …] [--backend BACKEND]` | [1 枚のきっかけ表から](#嵐の舞台と物理効果音) 3 層ハイブリッド嵐舞台・線光源・48 kHz 効果音を描き、連番と記録を出力 |
| `aether verify DIR [--spec SPEC]` | 出力か凍結先を読み、入力・成果物・実装・環境を照合。指定時は元の設計書と入力も照合 |
| `aether replay SPEC DIR NEW` | DIR と同じ工程を NEW で再実行し、マニフェストも含む全ファイルを比較 |
| `aether freeze SPEC DIR BUNDLE` | 再生成が一致したときだけ、実装・依存ロック・入力・出力をまとめて保存 |

`stage`・`bake`・`preview`・`render` の各工程の `manifest.json`（`aether-manifest/0.1`）は、その工程が読む入力と実装の SHA-256、Python・OS・CPU 種別・ライブラリの版と依存ロックの SHA-256、環境情報自体の SHA-256、これらをまとめた `context_sha256` と全出力の SHA-256 を記録します。
入力の控えは `source/spec.json` とその横の相対パスに残ります。同じ実装・環境での再生成を照合します。
他の CPU や OS での浮動小数点演算・PNG 圧縮のバイト一致は保証しません。
技術検査の結果と作品の採否は別です。マニフェストとレポートの `accepted` は常に `false`。
終了コードは成功時に 0、再生成の差異で 1、入力・検証エラーで 2 です。

凍結先を移動したら、その中で以下を実行できます。依存パッケージそのものは同梱していません。

```sh
uv sync --locked --no-dev
uv run --no-sync aether verify .
uv run --no-sync aether replay take/source/spec.json take ../restored
```

## パターン2　背景・遮蔽深度・照明

`aether stage spec.json stage` に渡す設計書の例です。ワールド座標と距離の単位はメートルです。

```json
{
  "schema_version": "aether-spec/0.1",
  "stage": "room.ply",
  "transform": {"translate_m": [0, 0, 0], "rotate_deg": [0, 0, 0], "scale": 1},
  "cameras": "cameras.json",
  "depth_range_m": [0.1, 12],
  "tau_occ": 0.5,
  "light_probe_radius_m": 3,
  "lens": {"aperture_f": 2.8, "sensor_width_mm": 36},
  "background_rgb": [0, 0, 0]
}
```

- `stage` はファイル名か `{"file":"room.ply"}`。コマ別の変形を別ファイルで渡す場合は `{"frames":[{"T":1,"file":"a.ply"},{"T":2,"file":"b.ply"}]}`。各コマの T がカメラと一致するようにします。
- `transform` は正の倍率（1 数か XYZ の 3 数）、固定軸 X → Y → Z の回転（度）、平行移動の順です。省略すると等倍・回転なし・移動なし。向きを変えると共分散と SH の参照方向も変わります。
- `cameras.json` は `model3d-cameras/0.1`。全体に `resolution: [幅,高さ]`、`fps`（省略時は stage で 30、render でポーズの値）、`frames`。各行に 1 始まりの `T`、カメラから世界への 4×4 行列 `matrix`、`focal_px`、`principal_px`、`distance_m`、`dancer`（世界座標）が必要です。カメラの −Z が前、+Y が上、画素中心は左上から 0.5 です。
- `aether shot` の設計に `shot_id`（整数または文字列）を指定すると、カメラ各行に `x_shot_id` として書き出します。Aether で直接読む行には `shot_id` も使えます。同じ行で併記はできません。隣り合う行で値が変わるたびに `ribbon_trail` の位置履歴を切り、`lens.shutter_angle_deg` の参照も同じカット内に限ります。`1` と `"1"` は別のカットです。全行省略なら連続した1カットとして扱います。
- 人物の動きにぶれを付けるには設計書の最上位で `"motion_blur": {"shutter_angle_deg": 180}` を指定します。0～360度で、0または項目を省くと無効です。画面上の動きに対する `lens.shutter_angle_deg` と同時に正の角度は指定できません。カメラ表の先頭と末尾、欠番の前後、`shot_id` が変わる両隣のコマもぶれを付けません。
- 変形と表情を適用した前後の粒子の世界座標から、等加速度運動を仮定した露光中の平均と共分散を求めます。投影面積の変化に応じ、錯乱円の効果と合わせて不透明度を調整します。カメラだけの動きや背景、演出の粒子は対象外です。大きく曲がる軌道も1つの楕円で近似します。
- `lens.aperture_f` 指定時は `distance_m` に合焦。実焦点距離はカメラ行の `lens_mm` を優先します。無ければ `focal_px × sensor_width_mm / 幅` を使います。センサー幅を省いた場合、カメラに `sensor_height_mm` があれば高さと画面の行数から計算し、どちらも無ければ幅 36 mm とします。錯乱円と画素フィルターで広がる面積に応じて不透明度を下げます。レンズ指定を省くと錯乱円を加えません。
- 床や壁の粒子がカメラの真横から画面全体に広がるのを防ぎます。最大軸の標準偏差の4倍を半径とする球がカメラ面まで届く場合、視野の外にある粒子を投影前に除きます。錯乱円と画素フィルターの幅を見込み、通常距離ではこれまでどおり投影後の楕円で判定します。
- 手前の物や霧を意図的に消すには、例えば `"lens": {"near_clip_m": 0.3, "near_fade_m": 0.1}` を使います。`stage` と `render` は各コマの投影前に、中心がカメラの前方 0.3 m 未満にある粒子を除きます。ほかのコマの粒子や照明プローブは変えません。
- `near_clip_m` の省略時は距離だけでは除きません。`near_fade_m` は `near_clip_m` から奥へ不透明度を滑らかに戻す幅で、上の例では 0.3 m で透明、0.35 m で半分、0.4 m で元の値です。両方とも正のメートル値です。幅を省くと境界で切り替わります。近くを横切る人物や前景も対象なので、残したい被写体までの距離より手前で調整してください。
- `room/0001.png` などは表示色 RGB、`room_depth/0001.png` などは 16 bit グレースケールです。各画素で手前から累積不透明度が `tau_occ`（既定 0.5）に初めて達したカメラ軸方向の距離を使います。`depth_range_m`（既定 [0.1, 100]）の手前を 65535、奥を 0 に線形変換し、範囲外を端に丸めます。未到達は 0 です。この範囲は深度の記録専用で、投影する距離には影響しません。
- `stage_light.json`（`aether-stage-light/0.1`）は踊り手の周囲（既定 3 m）の SH から見積もった環境色と主な逆光の方向・色をコマ別に記録します。`light_tint` は dance passes の `figure`（`shade` が必要）、`rim_light` は `rim` にそのまま使える秒単位のキーです。局所的な光の近似です。粒子の無い範囲は等倍・逆光なしです。

### 背景入力の形式

| 形式 | 配列と値 |
| --- | --- |
| 3DGS PLY | ASCII、バイナリの両エンディアン。先頭の vertex に x, y, z、f_dc_0..2、任意の f_rest_0..（RGB チャンネル順、SH 0〜3 次）、opacity（logit）、scale_0..2（対数）、rot_0..3（wxyz） |
| `.splat` | 1 粒子 32 バイト。位置 XYZ と標準偏差 XYZ の計 6 個の little-endian float32、RGBA の 4 バイト、wxyz の 4 バイト（128 を引き正規化） |
| `.splat4d` | 以下の NPZ、またはこの版の軽量列。先頭 8 バイトが ASCII `SPLAT4D1`、以降は little-endian uint32 の T と上記 32 バイトの組を粒子ごとに並べる |
| `.npz` | `positions[N,3]`、`scales[N,3]`（正の標準偏差）、`opacity[N]`（0〜1）、`colors[N,3]`（非負の有限 RGB、1 超も可）または `sh[N,1/4/9/16,3]`。任意の `rotations[N,4]` は wxyz。静止画にも動画にも対応 |

NPZ の版を記す場合はスカラー文字列 `schema_version="aether-stage/0.1"` を使います。
各属性に個別に先頭の時間軸 F を加えられます。`offsets[F,N,3]` は位置への加算です。
任意の整数配列 `T[F]` でコマを指定でき、省略時の行番号は T−1 です。pickle は読み込みません。

### mv dance passes に渡す

`stage_passes.json` は `model3d-passes/0.1` の背景側の要素表です。人物を含む表の `passes` に `room` と `room_depth` を加え、同じカメラで描いた `char`（ストレート RGBA）と `char_depth`（共通の深度範囲の 16 bit PNG）をそろえます。
全要素の `file` は共通の `directory` からの相対パスに合わせ、PNG の SHA-256 を保持してください。
要素表・連番表にはファイルのバイト数 `bytes` とカメラの元の動作コマ `f`（省略時は T）も残します。ポーズの参照は常に T です。
これらは `mv dance` 用に `accepted: false` と深度要素を追加した受け渡し表です。元の `model3d validate` の厳密なスキーマにはこの拡張が含まれていません。
`directory` が相対パスの場合は mv を起動する場所が起点です。`outside` に指定したコマは従来どおり扱います。

```json
{
  "schema_version": "dance-passes/0.1",
  "passes": "passes.json",
  "depth_occlusion": {"depth_range_m": [0.1, 12], "feather_m": 0.015}
}
```

`mv dance passes dance.json` は両方の深度があるコマだけ、部屋と人物の距離差が −0.015 m から +0.015 m の間で人物の可視率を滑らかに 0 から 1 にします。同距離は 0.5。幅は正の値で、既定は片側 0.015 m です。設定を省いた場合と `null` の場合は深度を使いません。

## パターン3　ベイク・変形・単一空間の描画

同じ設計書を複数工程に渡せます。次の例では `take/`、`cameras.json`、`stage.npz` を設計書と同じフォルダーに置きます。
このフォルダーで `aether bake spec.json bake` を実行し、続いて `aether render spec.json render` を実行します。

姿勢を直したあとに `aether render spec.json next --reuse render` とすると、検証済みの前回の結果から入力が同じコマのカラーと深度を写します。前回の出力は変更せず、新しい出力先を用意してください。コマごとの入力の SHA-256 は `render.json` の `samples[].input_sha256` に、写した数は実行時だけ `reused` に出ます。`ribbon_trail` を使うときはカメラ表全体を比較します。
`splats_static` を省いた場合は、render の中で同じベイクを行います。ベイク設定や塗膜を変えたら、再ベイクした先を指定します。

```json
{
  "schema_version": "aether-spec/0.1",
  "stage": "stage.npz",
  "cameras": "cameras.json",
  "take": "take",
  "depth_range_m": [0.5, 8],
  "lens": {"aperture_f": 2.2},
  "bake": {
    "density_per_cm2": {"default": 0.25, "thin_cloth": 0.45},
    "alpha_cutoff": 0.02,
    "feather_steps": 2,
    "feather_step_m": 0.002
  },
  "splats_static": "bake/splats_static.npz",
  "fields": [
    {"kind": "aura_shell", "count": 120},
    {"kind": "ribbon_trail", "count": 110, "trail_s": 0.8},
    {"kind": "mist_volume", "count": 75, "offset_m": [0, 0, -0.73]},
    {"kind": "bokeh_motes", "count": 82, "sigma_m": 0.016}
  ]
}
```

### 人物の入力とサンプル

- `take/model.npz` は Daedalus が出力するメートル単位の三角形メッシュです。`vertices`、`normals`、`faces`、`uv`、`part`、`part_names`、`line_width`、`joints`、`weights`、`tangent`、`aU`、`aV`、`gradient_extra`、`gradient_range` を使用します。任意の `seam` で UV の継ぎ目を外周判定から外し、`move_names`・`move_index`・`move_vertex`・`move_offset` の疎な差分を粒子に写します。
- `take/materials.json` は素材名から設定への対応表です。部位の素材名はモデルの `materials`、省略時は唯一の素材または部位名で決まります。各設定の `image`（既定 `paint.png`）は take からの相対パス。通常の塗膜は左下原点の UV で RGBA をバイリニア補間し、完全透明または素材と `bake` の `alpha_cutoff` の大きい方を下回る点を除きます。
- `kind: "matcap"` には不透明な球面環境画像を使います。専用の `image` または `paint.png` 内の `rect`（左上原点、右端・下端を含まないピクセル範囲）をベイクに同梱します。変形後の法線をコマごとにカメラ座標へ移し、向きに応じて金属の映り込みを引きます。
- 頂点ごとの `ao`（0〜1）があれば、重心補間した値を通常の塗膜と MatCap の両方の RGB に掛けます。不透明度には影響しません。以前の `splats_static.npz` も読めますが、この陰影と視点に追従する MatCap を使うには元の take からベイクし直してください。
- 面積が 1e-12 m² 未満の面はサンプルと外周の計算から外します。有効な面が1枚もなければ入力エラーです。残った面の面積を cm² に換算し、密度 ρ から各面を `m = max(1, ceil(sqrt(2 × 面積 × ρ)))` に分割します。重心規則格子は1面につき `m(m+1)/2` 点。`density_per_cm2` は単一の正数または対応表で、部位名 → 素材の `group` → `default` → 0.25 の順で解決します。表のキーは実在する部位名・グループ名を使います。
- 面内の標準偏差は `sigma_scale`（既定 0.78）× √(面積 m² / 点数)、厚みは `eps_n_m`（既定 0.0006 m）。外周に足す粒子は既定で髪・布の素材グループ（`hair`、`thin_cloth`、`cloth`）および名前が `hair`、`thin_cloth` で始まる部位が対象です。`feather_parts` に部位名またはグループ名の配列を指定すると上書きできます。`feather_steps` は既定 2、0 で無効です。境界から外向きに既定 2 mm 間隔で K 段、k 段目の不透明度は元の `(1 − k/(K+1))²` 倍です。
- `splats_static.npz`（`aether-static/0.1`）には位置、色、不透明度、半径、部位、UV、元の面と重心座標、接線基底、各粒子で和が 4095 の整数重みとヤコビアン用勾配、モーフ差分を保存します。面の3頂点にある最大12本のボーンを残し、重みがなく微分だけに寄与する隣接ボーンは別表で保持します。

### 試写で特定の部位だけ密度を下げる

試写用の設計書では、例えば `bake` に `"preview": {"part_prefixes": ["hair_back.b", "hair_back_inner"], "density_scale": 0.25}` を足します。
指定した文字列で名前が始まる部位だけ、設定済みの密度に倍率（0 より大きく 1 以下）を掛けます。各接頭辞は実在する部位に合わせてください。重複しても倍率は 1 回だけです。
UV の継ぎ目をつないだ後の開いた境界辺を持つ面とフェザーは元のままです。カメラによって見える輪郭や、布・髪の重なりの見え方は変わり得ます。
選択は静止時のメッシュで固定し、面ごとの分割数と粒子半径を再計算するため、粒子数や描画時間は倍率どおりにはなりません。

`aether bake` は試写用に別の出力先を使ってください。`splats_static` の指定時、`render` はベイク済みの密度をそのまま使います。
試写用の粒子には `preview=true` が記録され、`render.json` にも引き継がれます。本番では `bake.preview` を省き、元の粒子に戻します。

### 時刻とモーフ

`take/poses.npz` の `matrices[F,B,4,4]` は各コマのボーン変換、`fps` は `[分子,分母]` です。カメラ列の T は1始まりで連続した区間を指定し、行 T−1 の変換を使います。
カメラに fps を明記する場合はポーズにそろえます。ポーズの平行移動とカメラ・背景の位置は同じワールド座標です。モーフの優先順は次のとおりです。

1. `take/acting.npz` があれば、その `morph_track[F,M]`（または `weights`）を使います。任意の `move_names` によって列を対応させ、`fps` があればポーズと照合します。存在するファイルが壊れている場合は入力エラーです。
2. 無ければ、設計書の `"morph_weights": "weights.json"` が指す JSON を使えます。例は `{"schema_version":"aether-morph-weights/0.1","frames":[{"T":2,"weights":{"blink":0.5}}]}`。名前はモデル内のものに合わせ、記載のないコマ・モーフはゼロです。
3. 両方が無ければ全モーフをゼロにします。`render.json` の `morph_source` で使用した経路を確認できます。

### 効果と出力

`fields` は省略可能で、指定が無ければ効果は空です。花びらは世界座標、ほかの効果は `dancer` を基準に、Z を高さとして発生します。時刻は `(T−1)/fps`。
`count`（既定 128）、`offset_m`、`radius_m`、`height_m`、`sigma_m`、`speed`（既定 1）、`opacity`（0〜1）、`color`（非負の有限 RGB）を指定できます。

光粒を強く発光させるには `{"kind":"bokeh_motes","color":[6,2.5,1.2]}` のように指定します。効果の `color` と背景 NPZ の `colors` は 1 を超える明るさを保持したままレンズのぼけと透過を計算し、最後に 0〜1 にクリップして 8 bit RGB の PNG に書き出します。出力は SDR です。光の強さだけを変えても遮蔽深度は変わりません。

| kind | 動き |
| --- | --- |
| `aura_shell` | 黄金角のフィボナッチ格子で楕円体の殻を回転 |
| `ribbon_trail` | 踊り手の位置履歴と曲線に沿った軌跡。`trail_s`（既定 1.1 秒）を指定可能 |
| `mist_volume` | ハルトン列で分布させた扁平な霧を移動 |
| `bokeh_motes` | ハルトン列で分布させた光粒が上下に循環 |
| `falling_petals` | 回転しながら風に乗って降る花びら。時刻と通過点を指定可能 |

髪や布と同じ風で動かすには、設計書に `"wind": "wind_field.json"` を加えます。定常風だけの例は `{"schema_version":"wind-field/0.1","base_mps":[0.08,0,0]}` です。突風と進行波の例はリポジトリの `docs/aether.md` にあります。花びら以外の4種は元の点での風速を0秒から積分した分だけ動きます。各効果で `wind_coupling`（既定1、0で無効）を指定できます。

花びらの例は `{"kind":"falling_petals","count":32,"targets":[{"T":61,"position_m":[0.42,-0.22,1.12]}]}` です。1枚が61コマ目に世界座標の指定点を通り、残り31枚が周囲で舞います。目標1つに1枚を使います。目標を持つ花びらは切れ込みと反りのある曲面、周囲の花びらは薄い楕円で描きます。`count` を省くと目標の枚数、目標なしでは128枚です。移動は風場と下向きの `fall_mps`（既定0.42 m/s）、回転は `speed` で決まります。1秒前の出発点を逆算し、順方向での到達誤差を `render.json` の `petal_targets` に残します。描画用と検算用の両方で0.05 mm以内に届くことを確かめてから描きます。

人物はモーフを反映し、スキニングと1近傍の勾配から変形接線と補正法線を求めます。伸縮を含む2本の接線と厚み方向の外積行列の和で共分散を作ります。
変形接線の外積の長さが 1e-15 未満になった点だけ、ボーン回転を重み付けした法線と標準偏差 `eps_n_m` の等方ガウシアンに切り替えます。そのコマの点数を `render.json` の `samples[].collapsed_tangents` に記録します。
背景の SH から縁の逆光とフェザーへの前方散乱を加え、人物・効果・背景をまとめて奥行き順にタイル描画します。
同距離では配列の順を保ちます。レンズと遮蔽深度の計算はパターン2と共通です。
投影は入力順の小さな塊に分け、タイルを分割するときは親に重なる粒子だけを調べます。
RGB 出力では、遮蔽深度が確定し、残る透過率と全粒子の最大輝度から見て 8 bit の値が変わらない画素の合成を終えます。
奥の強い光もこの上限に含めます。透明な人物プレートは最後まで透過率を求めます。

- `frames_beauty/0001.png` などが仕上げ用の RGB 連番、`frames_depth/0001.png` などが全粒子の遮蔽深度です。
- `frames.json` は `model3d-frames/0.1`、`finish.json` は `dance-finish/0.1`。出力フォルダーで `mv dance finish finish.json --out ../finished` とすれば連番の変換は不要です。
- `render.json` は各コマのファイル名や粒子数と設定の控え、`aether_viewer.html` は単体で開ける確認用のファイルです。

### 手前の光粒と人物のハイライトを別々に調整する

顔の上を通る光粒や花びらを抑えたいときは、対象の `bokeh_motes` または `falling_petals` に `face_guard` を設定します。
人物の塗りや逆光そのものが明るすぎるときは、設計書の直下に `character_light` を足します。どちらも省略できます。次は設計書の抜粋です。

```json
{
  "character_light": {"highlight_knee": 0.85, "rim_gain": 1, "forward_gain": 1},
  "fields": [
    {
      "kind": "bokeh_motes", "color": [4.5, 2.8, 1.4], "opacity": 0.75,
      "face_guard": {"part": "head", "radius_m": 0.135, "fade_m": 0.07, "strength": 1}
    }
  ]
}
```

- `part` と `radius_m` は必須です。各コマで、指定した部位の変形後の粒子（フェザーを除く）の重心を追い、その奥行きで半径を画素に換算します。部位名は素材の `part_names` に合わせます。重心からずらすには `face_guard.offset_m` にワールド座標での差 [X, Y, Z] を指定します。これは顔の輪郭を検出する機能ではありません。
- 円の内側で、中心より手前の光粒の不透明度を `strength` の割合だけ減らします（0〜1、既定 1）。`fade_m` は円の縁から外側と、中心からカメラ方向への移行幅です。どちらの距離も正のメートル値で、幅の既定は半径の半分です。中心より奥、円と移行幅の外、別の効果には影響しません。ぼけの一部だけが円内に入る場合も画素ごとに効きます。不透明度が変わる場所では遮蔽深度も変わり得ます。
- `rim_gain` は人物の縁の逆光、`forward_gain` はフェザーの前方散乱の非負の倍率です（既定は両方 1）。`highlight_knee` は人物の RGB の最大値を滑らかに圧縮し始める値です（0 以上 1 未満、省略時は圧縮なし）。色の比率を保ち、人物の不透明度、背景や光粒の HDR 値、深度を変えません。

## 主線と光と動きの設定

`aether-spec/0.1` の次の項目は省略できます。設定の抜粋です。

```json
{
  "look": {"ink_strength": 0.6, "ink_threshold": 0.3, "highlight_rolloff": 0.75},
  "lens": {"aperture_f": 2, "shutter_angle_deg": 180},
  "fields": [
    {"kind": "bokeh_motes", "color": [4.5, 2.8, 1.4],
     "keepout_radius_m": 0.18, "keepout_offset_m": [0, -0.08, 0.04]}
  ]
}
```

- `ink_strength` は主線の強さ（0〜1、既定 0）。0.5〜0.65 を起点に試せます。視線と面の法線が直角に近いほど、材質の `ink` の色を濃くします。幅は `ink_threshold`（0 より大きく 1 以下、既定 0.32）と頂点の `line_width` で調整します。フェザーと線幅が 0 の点には主線を加えません。
- ベイク時に `#RGB`・`#RRGGBB` の色を部位ごとの `part_ink` に保存します。色がない場合や以前の粒子ファイルを使う場合は、塗膜を暗くした色を使います。材質の主線色を使うにはベイクし直します。
- `highlight_rolloff`（0〜1、既定 0）は明るい塗膜への逆光の加算を抑え、主線を混ぜた後に明るい色をチャンネルごとに圧縮します。`character_light.highlight_knee` もある場合は、最後に色の比率を保つ圧縮がかかります。背景や光粒は対象外です。
- `shutter_angle_deg`（0〜360、既定 0）。180 は 1 コマの半分の露光です。人物・効果・背景の前後の位置を、それぞれのコマの焦点距離と主点で画面に投影します。露光中の移動を現在の奥行きでの変位 `d` に戻し、3D 共分散に `d dᵀ / 12` を加えます。移動で投影面積が広がった分だけピークの不透明度を下げ、絞りによる補正と合わせて粒子の光量を保ちます。カメラの手前と背後をまたぐ粒子には動きぼかしを加えません。カメラ面にかかる粒子の画角判定には、ぼかす前の形を使います。最初と最後は片側の差分だけを使います。カメラが 1 コマだけの場合は変化しません。`stage` の背景にも適用します。動く背景は同じ粒子が同じ順に並ぶ前提で、粒子数が変わる区間はカメラの移動分だけを反映します。急な方向転換や露光中の遮蔽の変化は近似です。
- `keepout_radius_m` は正の半径、`keepout_offset_m` はカメラ表の `dancer` からのずれ（m、既定はゼロ）です。球内の効果粒子を境界まで押し出し、中心に近いほど薄くします。`falling_petals` では通過点と形を保つため、位置を変えずに1枚全体を薄くします。`bokeh_motes` と `falling_petals` では手前から球に重なる光も画素ごとに弱めます。`face_guard` が指定されている場合、画面上の保護はそちらの部位を追います。

## 光を前後から言い当てる描画

`aether laplace` の設計書は `aether-laplace/0.1` です。`take`・`cameras`・`schema_version` が必須で、ほかは省略できます。知らない項目があると止まります。使い方と仕組みは [docs/aether.md](../../docs/aether.md#光を前後から言い当てて描く) を参照してください。

| 項目 | 内容（既定、範囲） |
| --- | --- |
| `take` | `daedalus build` の出力。`model.npz`・`materials.json` とその画像・`look.json`・`skeleton.json`・`poses.npz` を読む。`acting.npz` があれば表情も動かす。透明な所のある絵は使えない |
| `poses` | 動き（省略時は `take` の中の `poses.npz`）。fps はカメラと同じにする |
| `cloth` | 補正した布の頂点番号と変位。外部の姿勢と組にする場合は `"poses": "contact/poses.npz", "cloth": "contact/cloth.npz"`。どちらも `take` の中を優先し、なければ設計書からの相対パスを使う |
| `cameras` | `model3d-cameras/0.1`。画面の縦横は偶数で 16 以上。水面（高さ 0）から身長の 5% より上に置く |
| `place.seed` | 花・雲・星・花びらの散らばり方（1） |
| `place.moon` | `right_deg`（世界の +Y から右へ、−9）・`up_deg`（高さ、9）・`size_deg`（見かけの半径、5.6）・`color`・`shade`（模様の色）・`glow`（まわりの光の色）・`glow_strength`（1、0〜5） |
| `place.sky` | `high`・`low`（上と地平線の色）・`clouds`・`ridge`（遠くの山）・`stars`（0.9、0〜3） |
| `place.water` | `color`・`shine`（真上から見たときの映り込みの強さ、0.40、0〜1。浅い角度ほど強く映る）・`haze`（もや、0.036、0〜1） |
| `place.flowers` | `density`（1、0〜4。0 で無し）・`clear_m`（人物のまわりに空ける距離、0.75。身長 1.6 m のときの m で、身長に合わせて伸び縮みする）・`kinds`（1 種類ごとに花びらの暗い色・明るい色・しべ・茎の 4 色）・`shares`（種類の割合）。花びらの色は、低い所からの照り返しとして人物にも届く |
| `place.petals` | `count`（130、0〜5000）・`colors` |
| `place.sparks` | `count`（110、0〜5000）・`color`・`strength`（2.6、0〜30） |
| `place.gusts` | 突風の `[秒, 強さ]` の並び（無し、強さ 0〜3）。その時の人物の位置から広がる |
| `light` | `front`・`around`・`behind` の色と、`front_strength`（1）・`around_strength`（1）・`behind_strength`（2.4）。`follow` は正面の光がカメラの回り込みについて行く割合（0.7、0〜1）、`turn_deg` は光の向きのずれ（0） |
| `film` | `samples`（1 コマに人物を重ねて描く回数の下限、8、1〜64。速く動くコマは最大 4 倍に増える）・`shutter_deg`（180、0〜360）・`soft`（人物と距離の違う物のぼけ、1、0〜10）・`glow`（光のにじみ、1、0〜10）・`corner`（四隅の減光、0.22、0〜1） |
| `predict` | `every`（全部を測る間隔のコマ数。0 は 2/15 秒ごと、1 は毎コマ）・`check`（前後を比べる間隔のコマ数。0 は 1/30 秒ごと）・`allowed`（許す差、6/255）・`watch`（粗い影での見張り、`true`） |
| `film.joint_pivots` | 各露光サンプルで関節位置を直線補間し、回転を最短弧で補間してから頂点を動かす（`false`）。剛体の骨行列と `skeleton.rest` が必要 |
| `predict.capsules` | 影の測り直しを追加する骨の組（既定は空の配列）。各要素に `start`・`end`（骨名）と `radius_m`（正の半径、m）。同じ骨なら球。骨の位置は `skeleton.rest` から求める |
| `predict.sweep_step` | 影の候補を絞る箱を何コマ間隔で分けるか（4、1〜4）。区間内の各コマでカプセルまでの距離も調べる |
| `predict.transport` | 照明を運ぶ点列（既定は空の配列）。各要素は `layer`（`shadow` または `rim`）と `vertices`（同じ部品の辺をたどる頂点番号、0 始まり、2 点以上）。`rim` だけ `base`（基準の光、0〜1、既定 0）を指定できる |

`laplace.json` は `aether-laplace-run/0.1` です。入力と実装の SHA-256、Python とライブラリの版、使った値、コマごとに測った点の割合（`asked`）と前後が食い違った点の割合（`differ`）、全出力の SHA-256 を持ちます。
`ORPHEUS_CAS_DIR` を指定すると、同じ入力の区間の PNG と光の記録を再利用します。保存先とコマ数の扱いは[区間の再利用](../../docs/aether.md#変更のない区間を再利用する)を参照してください。
指定した機能に応じて、中間コマにカプセルで測定対象になった点の割合（`swept`）と、輸送に使えた点列の数（`transported`）も残ります。`swept` は `asked` に含まれます。
並列の数を変えても画素は変わりません。他の CPU や OS でのバイト一致は保証しません。
ほかの重い作業と同時に動かしても待ち合わせで止まらないように、Numba のスレッドのしくみは `workqueue` を使います。環境変数 `NUMBA_THREADING_LAYER` を指定したときは、そちらに従います。

## 表面投影の試写

本番の `full.json` は `key_plan` と `key_layers` を省いて全コマを 3D で描きます。
試写の `preview.json` には同じ描画設定に、描画前に確定した
`"key_plan":"curve/keys.json"`（`aether-key-plan/0.1`）を追加してください。
単色背景のメッシュ人物を連続した 1 カットで扱います。`--extra fast` が必要です。

```sh
aether keyflow preview.json filled
aether keyflow preview.json revised --reuse filled
aether render full.json final --backend numba
```

試写は原画の色・深度と投影軌道をメモリで渡し、完成した色だけを `frames_beauty` に保存します。
揺れ鎖の追従には原画両端でずれ・速度誤差をゼロに固定する区間分離ばねを使い、原画の追加や別区間の修正が未変更区間に波及しません。
原画の間で新しく見える面や細線は崩れることがあります。`--reuse` では両端の描画入力と
区間の軌道を照合し、再利用する画像のハッシュを確認します。`--inspect-tiles` を付けると画像を書き換えずに 16×16 タイル単位の動きゲート付き検査ログ `tiles.json`（`aether-tile-inspection/0.1`、`accepted: false`）を書き出します。保存済みの原画から色と深度の
両方を出す従来の入力形式 `aether-keyflow/0.1` も使えます。

## カメラと試写

`aether shot SHOT CAMERAS` は `take/model.npz` の静止時の高さと `take/poses.npz` のコマ数・fps を読み、`model3d-cameras/0.1` の新しい JSON を書きます。
`aether-shot/0.1` の必須項目は `take`、`resolution`、`keys` と `schema_version` です。
`sensor_width_mm` の既定は 36。キーは `u`（0〜1）で並べ、区間外は端の値を保ちます。`ease` は `smoothstep`（既定）、`linear`、`smootherstep` から選びます。
各キーの `yaw_deg` は回り込みの角度、`pitch_deg` はカメラの上下の角度（±80 度以内、正で見下ろす）、`lens_mm` は焦点距離です。`target_x_m`・`target_y_m` は注視する鉛直線の位置、`margin_top`・`margin_bottom` は上下の余白（各 0〜0.4、既定 0.08）です。
`follow` を省くとカメラは人物を追いません。`{"bone": "Hips", "smooth_s": 0.5}` とすると、`take/skeleton.json` の骨の床の上の位置を標準偏差 `smooth_s` 秒でならし、各コマの注視する鉛直線に足します。どちらの項目も省略できます（既定はこの例の値）。
出力の `distance_m` はカメラからこの鉛直線上の注視点までの距離で、ぼかしのピントに使います。照明や光粒の基準点 `dancer` の X・Y は追う位置（追わないときは 0）、Z は静止時の最低点から身長の 86% の高さです。
`full` は静止時の足元から頭頂までをこの鉛直線上で合わせます。体の幅や手足の動き、手前に張り出す部分の収まりは別に確認してください。

```sh
uv run --no-sync --project tools/aether aether preview projects/aether-demo/spec.json projects/check --t 1 8 16 --scale 0.5
uv run --no-sync --project tools/aether aether verify projects/check --spec projects/aether-demo/spec.json
uv run --no-sync --project tools/aether aether replay projects/aether-demo/spec.json projects/check projects/check-again
```

- `--frames 4`（既定）はカメラ列から等間隔に選びます。`--t` は実際のコマ番号を表示順に指定します。ぼけの計算には選択前の隣のコマを使います。`--scale` は縦横の倍率（0 より大きく 1 以下、既定 1）です。
- `--layers scene materials film`（既定）のうち必要な列だけを指定できます。`scene` は背景と深度、`materials` は照明・主線・シャッターを加える前の人物の RGBA、`film` は一括描画の色と深度です。`--layers scene` だけなら人物、`--layers materials` だけなら背景を省けます。
- `--overlay FILE` を指定した順に辞書を再帰的に重ね、配列や値は入れ替えます。素材パスは元の設計書からの相対パスです。入力と差分を `source/` に複製し、順序、コマの選び方、倍率、対象の列も記録します。移動後も保存した差分で再生成できます。保存済みの粒子を使う場合はそのコピーの容量も見込んでください。
- `preview_sheet.png` で並べ、`preview.json` は描いた列だけを記録します。深度値 65500 以上が画面の 25% を超えた場合、RGB のいずれかが 254 以上の画素が 5% を超えた場合、人物のアルファが 8 を超える部分が上下端 1% にかかった場合などに確認箇所を示します。寄りの構図や発光でも表示されます。採否は判定しません。

## 開発時の検証

```sh
uv sync --project tools/aether
uv run --no-sync --project tools/aether ruff check tools/aether
uv run --no-sync --project tools/aether ruff format --check tools/aether
uv run --no-sync --project tools/aether pytest tools/aether/tests -q
uv run --no-sync --project tools/aether python .github/check-aether.py
```

最後の検査では、直接ビルドと sdist 経由の wheel の両方で同梱物を照合し、作業中の素材が混入しないことを確かめます。別環境へインストールしてデモを実行し、凍結先を移動してから再構築と再生成も確認します。

## 布のずれを含む主カット

`cloth` は `render` では設計書から、`laplace` では `take` からの相対パスで指定する。
[袖の表面補正と旋回の試写](../../docs/aether.md#袖の表面補正と旋回の試写) に準備と制約を記載した。
原画から中割りした試写には直接描画していないコマの深度がない。

## 嵐の舞台と物理効果音

`aether storm` の設計書は `aether-storm/0.1` です。`cues`（`cues/0.1`）・`camera`（`camera/0.1`）・`stage`（`stage/0.1`）を同じフォルダーからの相対パスで指定し、任意で `character`・`poses`・`cloth` を渡します。
1 枚のきっかけ表から閃光・64 本モーメント保存線光源・水面波・布の突風・7 層 48 kHz 効果音（`sound/mix.wav`・`sound/oto.json`・`sound/oto.png`）を連動させ、`cues_sha256` で古い布・音キャッシュの混入を防ぎます。
GPU（OpenGL 3.30）が無い環境では `--backend auto` が決定論 CPU 試写へ切り替わります。未収録の細部音（「まだ無い音」）と周辺道具の範囲は [docs/aether.md](../../docs/aether.md#きっかけの表から嵐の舞台と効果音を描く) を参照してください。
