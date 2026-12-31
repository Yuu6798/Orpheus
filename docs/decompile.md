# 動画を演出台帳にする

`mv decompile` は自作映像や利用許諾のある短い動画から、カットとキメの候補、背景の色と構図を抜き出す実験機能です。入力の映像や音声は台帳に含めません。動画の作者や利用条件を確認してから使ってください。無許諾の第三者作品の転用はできません。

```sh
uv sync --locked --extra fx
uv run --no-sync mv decompile own.mp4 --category self_rendered --creator-signature "作成者の署名" --out projects/ledger
```

- `--category` は自作の映像 `self_rendered`、自作の生成絵コンテ `self_ai_storyboard`、利用許諾を得た資料 `licensed_reference` のいずれかです。署名は作成者の自己申告です。電子署名や許諾の真偽を機械的に証明する機能はありません。
- `--starts 0 30 72` のように先頭のコマ番号を昇順に渡せます。境界には 0 始まり、両端を含む区間を使います。指定した場合は `segmentation.origin` が `supplied` になります。自動検出した列は別に `detected_starts` へ残ります。
- `--beats beats.json` に昇順の秒数の配列、または `{"times_s":[0.3,0.8]}` を渡せます。省略した場合は音声の立ち上がりを拍の候補にします。無音でも動きの折り返しを探します。

新しい出力先に `video_ledger.json`（`orpheus-video-ledger/0.1`）と `key_anchors.npz` を作ります。入力の SHA-256、権利区分、署名、fps、コマ数、解像度を `source_provenance` に記録します。NPZ にはショット番号、コマ番号、ポーズ ID、画面幅と高さで正規化した中心部のフローが入ります。`full_3d` の `unmeasured` は未計測の仮置きです。採否は人が決め、`accepted` は常に `false` です。

## 抽出と確認

一定 fps の動画を表示順に復号し、16×16 の色相・彩度ヒストグラムの非相関度と輝度の平均絶対差を 6 対 4 で比較します。前後の構造と色が戻る 1〜2 コマの変化は `impact_flash` に分け、外周の色の入れ替わりから徐々に切り替わる背景も探します。背景の指定は `graphic_split`、`chiaroscuro_rim`、`volumetric_bokeh` のいずれかです。線の角度や網点の周期を測れない場合は `null` にします。

各区間から、両端を 1 コマ内側へ寄せた位置と、拍に近く動きが弱まった位置を優先して 1〜3 枚を選びます。選んだ位置を `mv sheet` や元映像で確認してください。背景にかぶさった人物や大きな動き、明滅をカットと誤認することがあります。検出結果を確認してから始点を指定し直せます。可変 fps の映像は先に一定 fps に変換してください。解析用の縮小画像の合計は 768 MiB までです。

## 関節を確認してからカメラを推定する

`uv sync --locked --extra fx --extra analysis` で SciPy を含め、上と同じコマンドに `--marks landmarks.json` を追加します。別の出力先を使います。人が印を付けたキメや独立した検出器の結果を読みます。全ショットに各 1〜3 枚、動画全体で昇順に指定します。コマは 0 始まりです。下は 1 ショットの場合の形です。

```json
{
  "source_sha256": "実際の動画のSHA-256に置き換える",
  "height_m": 1.65,
  "anchors": [{
    "frame": 4,
    "focal_px": 1000,
    "joints_px": {
      "Head": [640, 110], "Hips": [640, 345],
      "UpperArm.R": [565, 170], "UpperArm.L": [715, 170],
      "Thigh.R": [600, 335], "Thigh.L": [680, 335],
      "Shin.R": [594, 503, 0.8], "Foot.R": [590, 670]
    },
    "area_px2": {"Foot.R": 39000},
    "reference_area_m2": {"Foot.R": 0.018},
    "contacts": ["L"]
  }]
}
```

- `joints_px` は元解像度の左上を原点に、右と下を正とした画素座標です。3 番目の値は任意の信頼度（0〜1、既定 1）です。見えない点は省略するか 0 を指定します。人物自身から見た左右を R・L とします。
- `Hips Spine Chest UpperChest Neck Head` と両側の `Clavicle UpperArm Thigh` から一直線上にない 4 点以上が必要です。追加の `Forearm Hand Shin Foot` で肘・手首・膝・足首を解きます。隠れた側の奥行きは一意に決まりません。キメごとの `core_rms_px`、`max_mark_error_px`、`behind_camera` と NPZ の `confidence` を確認してください。
- 既知の `focal_px` は固定し、省略時は画面幅を事前値に推定します。`yaw_deg pitch_deg roll_deg` はカメラの初期角です。身長（既定 1.65 m）から標準骨長を固定し、コアでカメラを求めてから四肢を最小二乗で合わせます。手足の投影面積はカメラの推定に含めません。
- `body_yaw_deg` は世界座標での身体の向きです。骨格をその向きに回してからカメラを求めます。台帳のカメラは世界座標、`joints_m` は身体と共に回る局所座標です。身体の向きを省略した場合、正面を基準に相対回転をカメラで表します。
- 頭と身体の左右角の和や、カメラ位置から頭部への視線を原画に対して測った上下・左右角が 15 度を超えたら全身の 3D 描画に切り替えます。カメラ位置と表情は補間の仕方が違うため、原画の間も全コマ確認します。差し替え後は Aether が呼吸を反映した実際の原画中心でも検査します。
- 手・足の見かけ面積 `area_px2` を、正面換算面積 `reference_area_m2 × (focal_px / 奥行き)^2` で割ります。標準身長での既定面積は手 0.009、足 0.018 m² です。向きや靴の形に応じて実測値を指定できます。比が 1.5 以上なら平方根を描画倍率とし、12 倍を超える入力はエラーにします。Daedalus の `rig.foreshorten.envelope` はショット内だけで前後 0.4 秒の余弦窓を作り、近いキメ間は滑らかにつなぎます。`apply` でカメラ面内だけを拡大した行列を `rig.jacobian.deform` に渡します。接地・物理には元の行列を使います。
- 誇張のあるショットは `foreshortened_3d` です。それ以外で全キメの顔・胸像の画面高比 `face_height_ratio` が 0.45 以上、`head_yaw_deg` と `head_pitch_deg` が ±15 度以内、カメラ各軸と身体 `body_yaw_deg` の振れ幅が各 15 度以内なら接写の候補です。
  全コマで身体と頭の左右角の和と、原画に対するカメラの上下・左右の角度が ±15 度以内なら `closeup_25d` です。範囲を外れるときや、顔比や頭の左右角が不明なときは `full_3d` にします。
  `expression`、`blink`、`mouth_open` と接地足 `contacts` も記録できます。
- `yaw_deg` は舞台に対するカメラの角度、`body_yaw_deg` は身体の回転です。台帳の `joints_m` は身体の回転を掛ける前の座標です。再演時に回転を一度だけ掛けます。
- 出力は台帳のほかに `model3d-cameras/0.1` 形式の `cameras.json`（T は 1 始まり、`x_shot_id`、カット内のみ球面補間）と `key_anchors.npz` の `joint_names rest_m joints_m confidence` です。座標は m、+Z が上で −Y が正面です。関節表のハッシュも台帳に残します。

## 追跡点から揺れの譜面を作る

`mv decompile-score` は演出台帳と [1 カットの追跡点または編集点](terpsichore.md#揺れの譜面用に観測点を変換する)
から、髪や袖の 1 軸の動きを編集用に推定します。入力の台帳、元の演技、原画の指定は変更しません。

```sh
uv sync --locked --project tools/terpsichore
uv sync --locked --project tools/daedalus
uv run --no-sync mv decompile-score projects/ledger track.json --out projects/sway-fit --jobs 2 \
  --terpsichore "$PWD/tools/terpsichore/.venv/bin/terpsichore" \
  --daedalus "$PWD/tools/daedalus/.venv/bin/daedalus"
```

両コマンドは信頼できる実行ファイルの絶対パスで指定します。PATH にあれば省略できます。
Windows では各 `.venv` の `Scripts` にある実行ファイルを使います。

1. Terpsichore が点を `input/plan.json` に変換し、Daedalus が [譜面](daedalus.md#接触を考慮して譜面を推定する)
   `fit/score.json` と軌道 `fit/preview.npz`、検査報告 `fit/report.json` を作ります。
2. 根元の駆動、各節の位置・速度・制御加速度、終端の状態の 5 配列がそろい、
   形が指定どおりで全要素が有限かを確かめます。
   変換した点列と保存軌道から編集点・保留点・未来の誤差と終端を含む壁の深さを検算します。
   保存した係数を使って 1 並列で再計算し、譜面・軌道の SHA-256 と検査結果を照合します。
   一致した場合に限り新しい出力先へ `score_ledger.json` とともに残します。
3. 編集点と壁の検査を通り、観測区間の保留点で線形補間と PCHIP の両方より RMSE が小さい場合だけ
   `recommendation` が `review_candidate` になります。保留点がない場合も含め、ほかは `keep_source` です。
   未来の比較値は別に確認します。編集点や壁の許容差を超える場合は診断を残して終了コード 1 を返します。

この段階で映像は出力しません。`accepted` と `contacts_tested` は常に偽です。
`mv --response-json decompile-score` では `ok` は結果が返ったことを示します。検査に通ったかは
`exit_code` が 0 で `result.technical_pass` が真かを照合し、候補の扱いは `result.recommendation` で確認します。
演技に使う前に [実物での誤差](evaluations.md#接触を含む譜面の保留点と編集点)と実際の姿勢を確認してください。

## 衣装と体格を替えて全カットを再演する

`mv decompile-recast LEDGER TAKE PROFILE --out OUT` は、確認済みの演出台帳、
別の Daedalus モデル、再演設定を使って、全カットをひとつの無音の映像にします。
入力映像や音楽の再配布を伴いません。出力の `accepted` は常に `false` です。

1. 上記の `mv decompile --marks` で作ったフォルダーを `LEDGER` に指定します。
   自動検出の結果を見直し、画面から外れた手足や接地足を確認してください。
   キメとカメラのない候補台帳では実行できません。
2. 信頼できるモデルだけを使います。付属の人形を試すには
   `tools/daedalus/examples/move_spec.json` と同じ場所にある `move_build.py` を
   両方とも新しい作業フォルダーにコピーし、設計書の最上位に `"recast": true` を
   追加して `daedalus build move_spec.json TAKE` を実行します。
   **build は組立コードを実行します**。再演では数値化した鎖を使います。
3. [付属の設定例](../examples/recast/profile.json)は 16:9、160×90 の試写用です。
   `resolution` は元と同じ縦横比で幅・高さとも偶数にします。省略時は元の解像度です。
   実際の部品に合わせて `face`、`irises`、`occluders`、`collisions` を指定します。
   例の余白は脚に加えた 5 px × 0.0045 m/px で、検査対象はスカートと脚です。
   接写のある映像では `portrait` の部品、瞳の画面高の比率 `eye_line` と密度を調整します。
4. 3 ツールを PATH 上に置くか、`--terpsichore`、`--daedalus`、`--aether` で
   各実行ファイルの絶対パスを指定してください。出力先は新規フォルダーです。
   ワークベンチではインストール済みのコマンド名を使います。実行ファイルの変更は CLI だけで指定できます。

```sh
mv decompile-recast LEDGER TAKE examples/recast/profile.json --out OUT
```

- [Terpsichore](terpsichore.md#演出台帳を新しい体格に合わせる) が骨長と質量に合わせて
  `body/` に動作を作り、[Daedalus](daedalus.md#別衣装の動作と接写を再生成する) が
  `cast/` に衣装、物理姿勢、描画姿勢とカメラを作ります。
- Aether は 3D の静止粒子を 1 回焼き、各カットの頭で露光履歴を切り替えます。
  `lens`、`motion_blur`、`bake`、`character_light`、`look`、
  `depth_range_m` を渡せます。`fields` はカット番号を文字列にしたキーで指定します。
  花弁の目標の `T` はカット内で 1 始まりです。`wind_field` に共有風場の値を入れると
  髪と花弁が同じ風の設定を使います。既定は NumPy、任意の高速版は `--backend numba` です。
- `frames_beauty/` と `frames_depth/` に 1 始まりの RGB と 16 bit 深度の PNG、
  `recast.mp4` に試写映像、`recast.json` に接地・衣装・[瞳の遮蔽](aether.md#再演する瞳の全密度検査)
  とハッシュが残ります。台帳の `frame` は 0 始まりです。入力の取り違え、未解決の侵入、
  残存する遮蔽、コマ欠落やハッシュ不一致がある場合は、完成フォルダーを作りません。

手足が画面外のときは推定を含みます。接地の精度、指定した衣装の侵入量、瞳の検査だけで
演技や画質を判定できないため、試写してから採否を決めてください。

開発時はルート環境に `analysis` と `fx` を入れ、`tools/daedalus`、
`tools/terpsichore`、`tools/aether` でそれぞれ `uv sync --locked` を実行します。
`uv run --no-sync pytest -q tests/recast_smoke.py` は合成した 2 カットについて、
3 つの実行ファイルを 2 回ずつ呼び出し、映像・深度を含むすべての出力の SHA-256 を比較します。
独立環境を用意しない通常のルートテストでは、コマ番号、画像形式、残存遮蔽と改変検出を検査します。
