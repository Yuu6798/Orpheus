# Terpsichore

Orpheus とファイルで連携するローカルのモーション処理ツール。Python 3.13、uv 0.13.5 以上を使用する。実験的な機能。動作の復元と見た目の評価を分け、推定した値の由来を残す。

## 単体で試す

このディレクトリから実行する。新規または空の出力先を選ぶ。制作物は Git 管理外の場所に置く。

```sh
uv sync --locked
uv run --no-sync terpsichore demo ../../projects/steps --bpm 120 --beats 8 --fps 60000/1001
uv run --no-sync terpsichore verify ../../projects/steps/take
uv run --no-sync terpsichore replay ../../projects/steps/job.json ../../projects/steps/take ../../projects/replay
uv run --no-sync pytest -q
```

動画のアダプターも試す場合は `uv sync --locked --group video` の後に `uv run --no-sync pytest -q tests_video` を実行する。推定器の出力を代用し、合成動画の実デコード、時刻、前後方向のフロー、キャッシュからの再計算を照合する。重みはテストに使わない。

`review.html` は単体で開ける。関節を原本と移植後で切り替え、正面・側面・解析時の画角から比較できる。`motion.bvh` は cm、Y 上向き、ZXY 順の回転。再計算の原本は `motion.npz`。`joints.csv` と `report.json` に位置と誤差が残る。

## コマンド

下表の各行は `uv run --no-sync terpsichore` に続ける。設定内のパスは設定ファイルのディレクトリ基準。シェルから渡すパスは現在の作業ディレクトリ基準。

| コマンド | 用途 |
| --- | --- |
| `demo DIR` | 8 拍または 16 拍を基に `job.json`、`take`、`recipe.json` を作る。任意の `--audio` で拍の強弱を読む |
| `observe OBS.json DIR [--keep-cache]` | ローカル動画または検出配列から `marks.npz` と `observations.json` を作る |
| `run JOB.json DIR [--frames]` | 動作を計算する。`--frames` は model3d 形式の連番を追加 |
| `verify DIR` | 観測結果、または動作と対応する報告書・出力の整合性を検査。衣装は未検査 |
| `handoff TAKE MESHES CLIP.mp4 OUT` | 移植後の両腕と衣装を全コマで検査する。交差がある場合は記録だけを残し、終了コード1を返す（実験的、video グループ） |
| `replay JOB.json REFERENCE DIR` | 入力を全照合し、再計算した配列・BVH・CSV を基準と比較 |
| `freeze JOB.json REFERENCE DIR` | 照合済みの入力、移動可能な `job.json`、環境情報をまとめる |
| `blender TAKE DIR --executable PATH` | Blender 5.2 で中立骨格を保存、再読込し `extracted.npz` と再生用 `job.json` を作る |
| `recipe JOB.json OUT.json [--audio PATH]` | 現在の Python を別プロセスで起動する model3d 工程表を作る |

再現用のフォルダーを移動したら `run 移動先/job.json 新しい出力先`。`freeze` は入力として宣言したファイルをそのままコピーする。自由記述や付随配列が含まれることがある。非公開で保管し、入力素材の条件を別途確認する。`recipe` は移動先の実行環境で作り直す。

## 動作ジョブ

```json
{
  "schema_version": "terpsichore-job/0.3",
  "mode": "generate",
  "fps": [60, 1],
  "score": {"bpm": 120, "beats": 8, "travel_m": 0.105, "reach": 0.96},
  "mass_kg": 60
}
```

- `fps` は正の整数 2 個からなる分数で、範囲は 1～240 fps。外向きのフレーム番号は 1 始まり。フレーム T の時刻は `(T - 1) × 分母 / 分子` 秒。NPZ の配列添字と補正トラック内のキーは 0 始まり。1 テイク 3～36,000 コマ、`solve` は区間全体の最適化のため 6,000 コマまで。
- `generate` は 40～220 BPM、正の整数拍。左右の移動量は 0～0.22 m、腕の伸ばし方は 0.55～1.10。体格と合わせて届かない場合はエラーにする。`score.arrangement` は `study`（8 拍の反復）、`phrase`（16 拍で左右が応答）から選ぶ。省略時は 16 拍以上で `phrase`。以前の `terpsichore-job/0.1` と `terpsichore-job/0.2` は旧計算のまま再計算できる。
- `score.accents` は拍ごとの 0～1 のリスト。`demo --audio hits.wav --bpm 130 --beats 16` で 1 拍目から始まる 16/24/32-bit 整数 PCM WAV の直前 40 ms の平均と冒頭 100 ms のピーク（20 ms ごとの実効値）の増分を最強拍で正規化する。腕の伸びと腰の沈みに反映し、試写には同じ音声を使う。テンポと拍数を指定し、先頭の無音は事前に取り除く。
- `solve` は観測点、カメラと体格から体幹・脚と腕を順に解き、`fit.npz` と `arms.npz` を追加する。`capture` はその 2 点を `inputs.fit` と `inputs.arms` で渡して最適化を省く。どちらも `inputs.marks`、`camera`、`pixels` が必要。`inputs.observations` を渡すと元の観測記録も照合する。`inputs.controls` は手足や骨盤の補正。
- `replay` モードは `inputs.actor` に `motion.npz` を指定する。同じ時刻を使い、体格を変更しない。既存の動きに他の `bind` を試すときにも使う。`replay` コマンドはどのモードでも使える。
- `body` の長さは m。`hip_radius`、`thigh`、`shank`、`ankle_height`、`trunk`、`sternum`、`collar`、`upper_arm`、`forearm` を指定できる。撮影からの復元は足裏の近似に合わせ `ankle_height` を 0.112 m に固定。体格が異なるモデルの靴底は移植時に指定する。
- `source_sha256` は参照映像の SHA-256。`expected_states` には既知の `actor`、必要なら `target` の数値ハッシュを指定する。`frozen` は `freeze` が設定、入力ハッシュ、配列と表を固定する欄。

## 動画を使う例

以下は書式例。モデルや映像は同梱しない。元映像、同じ版の重み、解析設定、補正は手元で保管する。`uv sync --locked --group video` で CPU 用の任意依存を導入する。ローカルに用意した信頼できる RTMPose-m（17 点、192 × 256）と RTMW3D-x（133 点、288 × 384）の ONNX を指定する。推定器は 1 名、固定カメラ、一定のフレームレートを前提とする。カットをまたいで解かない。

```json
{
  "schema_version": "terpsichore-observe/0.1",
  "fps": [30, 1],
  "frames": 120,
  "pixels": [360, 640],
  "inputs": {"video": "local.mp4", "body_model": "body.onnx", "whole_model": "whole.onnx"}
}
```

`observe observe.json tracks --keep-cache` で解析する。解析サイズは元と同じ縦横比で 4 の倍数。正方画素を想定。フレームの提示時刻を読み、勝手な補間や時刻の丸めを避ける。通常と左右反転の 4 パスは同じカメラからの推定。左右の体・手・足を揃え、関節の前後移動と速度・曲率の制約を合わせる。顔の詳細点は使わない。双方向フローは測定条件を揃えるため品質 96 の JPEG をメモリ内で往復させてから計算する。

`--keep-cache` で保存した `detections.npz` と `fields.npy` があれば `inputs` を `{"detections": "tracks/detections.npz", "flow": "tracks/fields.npy"}` に替える。映像用パッケージや重みなしで統合をやり直せる。フローの容量は約 `(N - 1) × 幅 × 高さ / 2` バイト。`expected_inputs` に入力名と SHA-256 の組、`expected_marks` に観測配列のハッシュを指定できる。

```json
{
  "schema_version": "terpsichore-job/0.3",
  "mode": "solve",
  "quality_weight": 1,
  "quality_mode": "discontinuity",
  "fps": [30, 1],
  "pixels": [360, 640],
  "camera": [390, 0.85, 319, 179.5, 2.0],
  "inputs": {"marks": "tracks/marks.npz", "observations": "tracks/observations.json"}
}
```

`run solve.json take` で動作を作る。`camera` は解析画面での焦点距離 px、カメラの高さ m、地平線 y px、光軸中心 x px、原点までの奥行き m。値は例なので映像ごとに合わせる。初期値なしでは正面向きの姿勢を出発点にする。単眼では奥行き、手首のひねり、隠れた指、支持点が一意に決まらない。旋回、床に膝をつく動き、遮蔽は特にガイドと人の確認が必要。

## 配列と単位

速い動きでは `quality_mode` を `discontinuity` にすると、画像上の速度変化が大きい点に品質補正を絞る。画像幅とフレームレートから決めた目安を用い、短い補間区間では両端の変化を見る。滑らかに続く誤検出は見落とし得る。省略時は `flow` で、従来の補正を再現する。`solve.adjusted_landmarks` は画像座標を変更した延べ点数で、重みだけの変更を含まない。

`solve` では `quality_weight`（0～1、既定 1）で双方向フローの一致度を反映する。0 で従来の当てはめに戻せる。品質 0.5 未満で前後を品質 0.5 以上の観測が挟む 0.25 秒以内の区間は、線形補間と観測を混ぜる。長い欠落と両端は外挿せず、重みだけを落とす。`priors` の明示的な `image_sigma`、`elbow_sigma`、`wrist_sigma` はそれぞれ自動設定より優先する。元の観測値は `tracking.csv` に残る。

N はコマ数、J は関節数。数値は有限値で、名前は固定長 Unicode。NPZ は `allow_pickle=False` で読む。骨格は右手系で Z 上向き、画面右が +X、カメラから遠ざかる向きが +Y。正面を向くとき演者の右は −X。通常の左右順は **R, L**。COCO の左右順と、力学の足裏の左右順は **L, R**。

| 入力 | 主な配列 |
| --- | --- |
| `detections` | `raw[4,N,17,4]` は体の通常・反転、全身の通常・反転の順。`full[2,N,133,4]` は全身 2 パス。最後の軸は解析画像 x, y、モデルの深度、信頼度。体・手・足は反転を戻した値 |
| `flow` | NPY の int16、形は `[N-1,2,H/4,W/4,2]`。順方向・逆方向の x,y 変位を 1/32 px 単位で保存 |
| `guides` | `observe` の任意入力。`boxes[N,2,4]` は通常・反転画像上の矩形 x0,y0,x1,y1。`bias[4,17,2]` はパスごとの観測補正 px。`confidence[N,17]` は信頼度の倍率 0～1 |
| `guides` の手動キー | `upper` は添字、右手首・左手首・右肘・左肘の順に x,y。`lower` は同様に足首と膝。`body` は添字と両目の中点 x,y。各表は 2 行以上で先頭列は昇順の整数。補間は PCHIP。任意の末尾列は補助情報として保持 |
| `marks` | `xy[N,17,2]` は COCO 順の画像位置。0 番は両目の中点。`quality[N,17]` は前後の移動量の整合（0～1）。`full[P,N,133,4]` は 1～8 パスの手を含む推定。いずれも実測の 3D 正解ではない |
| `fit` | `P,S[N,3]` は骨盤と上体の基準点。`H,A[N,2,3]` は股関節と足首。`hip,chest,head[N,3,3]` と `Q,R[N,2,3,3]` は体幹・頭と大腿・下腿の回転。`foot[N,2,2]` はヨーとピッチ rad、`stamps[N,2]` は足首の固定 ID |
| `arms` | `clav[N,2,3,3]`、`u,v[N,2,3]` は鎖骨の回転、上腕と前腕の単位方向。任意で `E,W[N,2,3]` に肘と手首の照合点 |
| `controls` | `pelvis[N,3]` の変位 m、`palm,pointing[N,2,4]` の方向と重み、`directions[K,N,2,4]` の手の補正、`curl,foot_lock[N,2]` の曲げと固定の比率。各配列は省略可。重みは 0～1 |
| `actor` | `names,parent[J]`、`rest,tips[J,3]`、`points[N,J,3]`、`rotations[N,J,3,3]`、`support[N,2]`、`fps[2]`。`tips` は先端までの相対ベクトル。回転は静止姿勢から見たワールド空間の回転。`height[N,2]` は移植に必要な足首の基準高 |
| `bind` | `names[J]`、静止時の関節位置 `rest[J,3]`、`R,L[K,3]` は足首に対する靴底の y,z と爪先への重み。任意の `pelvis_edits[K,4]` は添字と xyz の変位 m |
| `audit` | UTF-8 CSV。`frame,landmark,visual_x,visual_y`。1 始まりの番号、`wrist.L` や `ankle.R` などと手で確認した画像座標 px。肩、肘、腰、膝も指定可。見えない箇所は行ごと省く |

`solve` の調整は `inputs.priors` の NPZ で指定する。`terpsichore.priors.defaults(xy, body, camera, fps)` が体格・カメラごとの出発点。変更する配列だけ渡す。`angles[N,9]` は腰のヨー・ロール、胸のヨー、体幹の横傾きと前傾、肩のロール、頭の Z,Y,X 角（rad）。`root_depth[N]` と `foot_depth[N,2]` は奥行き m。`stamps[N,2]` の 0 は固定なし、正の整数は区間ごとに固有とする。`contact[N,2]` は重み、`anchors[N,2,3]` は固定位置 m。`initial_body[N,20]` と `initial_arms[N,16]` は同一テイクの以前の解を初期値に使うときだけ渡す。測った関節と人が指定した制約を混同しない。

## 移植と力学

`capture` と `solve` で足首の固定後に脚が伸び切る場合は、腰の追加補正を前後に分散する。足首の位置の許容誤差は 0.2 mm。腰の明示的な変位があるコマは変更しない。`report.json` の `reach_recovery` に `overextended_frames`（追加補正前に届かなかったコマ、1 始まり）、`max_excess_mm`（超過量）、`max_additional_drop_mm`（追加で下げた量の最大値）が出る。水平方向に届かない配置はエラーになる。

`0.3` の移植では脚が届く範囲を前後約 0.1 秒で見積もり、伸び切る手前で腰を下げる。旧形式のジョブは従来の補正を使う。`report.json` の `retarget.pelvis` はそれぞれ `anticipated`、`legacy`。`mass_kg` も指定した場合は `dynamics.target` で移植先に必要な鉛直成分を確認できる。質量配分と接地の区間は元の骨格と共通。足裏の荷重配分は移植先には流用しない。

`report.json` の `dynamics` で `min_vertical_N` と `min_vertical_frame` を確認する。`negative_vertical_frames` は下向きの外力を必要とするコマ、`negative_supported_frames` はそのうち足に接地記録があるコマ。いずれも先頭は 1。質量や支持条件、他の外力と併せて見直す。

- 対応する骨の定義は `skeleton.Body.bones`。移植先は `UpperChest` を除いて `Root` を足す。肘と膝の骨長、靴底と爪先の重みを個別に使う。`profile` は JSON で、`followers` は頭の追従骨名と遅延コマ数、`panels` は腰回りの順序付き骨名、`pivot` は足ごとの `frames` 2 点と `y_m`、`arm_edits` は `bone,axis,angle,frames` の配列。角度は度、`frames` は入り・保持開始・保持終了・戻りの 4 添字。補正は当該テイクのデータに保管する。
- `target.npz` の `mat[N,J,4,4]` は静止時の点をワールド空間の姿勢へ写す変換。`points` は移植後の関節。Blender のローカル回転へ直接代入できない。リグごとのレスト変換、制約、シェイプキーを考慮して書き戻す。衣服・手指の干渉や表情は別途確認する。
- `mass_kg` を指定すると 15 体節の重心と必要外力・モーメントを `dynamics.npz` に記録する。`loop` は前後が繋がる周期運動だけで有効にする。`inputs.contacts` の `points[N,2,4,3]` は **左、右** 各 4 点の接触位置 m、`shares[N,2]` は非負で左右の和が 1 の支持配分。ここまで指定した場合のみ、足裏の力、残差、関節トルクと負荷の目安を出す。摩擦係数 `friction` の既定は 0.78、能力倍率 `strength` は 1。実際の筋力や床反力の測定値ではない。両足が浮く、膝や手で体重を支える区間にはこの足裏配分を使わない。

## 再現性の範囲

`run.json` は最後に書く。入力と出力のファイル SHA-256 に加え、論理配列の名前・形・型・値を照合する。`state_sha256` は従来の名前と値の比較用。HTML、画像描画、圧縮形式、Blender の丸めは数値配列の一致と区別する。`verify` は記録と出力の整合検査で、署名や権利証明の機能はない。基準ファイルを別途保管する。実行環境が変わって差が出たら記録の Python とライブラリの版、補正入力、観測点、体幹、腕、移植後の順に調べる。

本体とは `external.run` と `render.assemble` を介して連携する。プロジェクトの `docs/terpsichore.md` に試写と受け渡しの手順がある。3D の既存の 70 点系列とは関節の定義が違うため、点の並びをそのまま渡さない。

## 腕の長さが異なる場合の手首の補正

`inputs.profile` で指定する JSON に `wrist_alignment` を追加できる。既存の追従骨や衣装の設定も同じファイルに残す。

| 値 | 目標 | 必要な情報 |
| --- | --- | --- |
| `none`（既定） | 原本の腕の向きを使う | 従来と同じ |
| `world` | 原本の手首の三次元位置 | `bind` の左右の腕の骨長 |
| `camera` | 原本の手首を通る視線に垂直なずれを優先して減らす | 上記に加えてジョブの `camera` と `pixels`。`mode: replay` で原本に `cam` があれば `pixels` だけでもよい |

通常は肩の位置と腕の長さを固定し、上腕と前腕の補正量の時間差分を抑えながら両者の向きを求める。各骨の自動補正は元の向きから 45 度未満。肘が逆に折れる向きに罰則を与える。周期運動では `loop` が有効なら両端の近傍も使う。手指定の `arm_edits` はこの後で適用し、手と指も前腕の補正に追従する。視線方向のずれを許す `camera` では別角度からも確認する。指先の接触や衝突の回避は解いていない。

補正時の `report.json` の `retarget.wrist_alignment.from_actor.R` と `.L` は、手指定も含む最終位置と動作原本の距離の中央値・最大値（mm と、カメラがある場合は px）、最大のフレーム番号（1 始まり）を記録する。`beyond_reach_frames` と `beyond_ray_reach_frames` は肩から目標点、または目標の視線までの距離が上腕と前腕の長さの和を超えるフレーム数。関節可動域を加味しないため、範囲内でも完全に一致するとは限らない。`audit` の点は補正に使わない。

肩にも動きを許すときだけ、プロファイルに `clavicle_limit_deg` を加える。数値は書式例。`arm_clearance` は寸法が分かるリグだけに付ける。

```json
{
  "wrist_alignment": "camera",
  "clavicle_limit_deg": 10,
  "arm_clearance": {
    "chest_spheres": [[0, -0.02, 0.14, 0.18]],
    "upper_start": 0.45,
    "hand_radius_m": 0.04
  }
}
```

- `clavicle_limit_deg` は 0（既定）で固定、0.01〜15 で `camera` または `world` の自動補正が動かせる鎖骨の角度の上限。骨長を保ち、鎖骨・上腕・前腕の向きを両腕同時に求める。`from_actor` に左右別の `max_clavicle_deg` が加わる。手動の `arm_edits` は自動調整の後に適用する。
- `arm_clearance` には鎖骨の補正が必要。`chest_spheres` は最大 16 個の `[x, y, z, 半径]`（m）。静止時の軸で Chest からの相対位置（各 ±2 m 以内）を指定し、半径（0.0001〜1 m）には袖の厚みを含める。胸に追従し、上腕と前腕の線分との距離を取る。肩の縫い目などを除く場合は `upper_start`（上腕のどこから測るか。肩 0〜肘 1、既定 0）も指定する。
- 左右の手を離す場合は `hand_radius_m`（0〜0.2 m、既定 0）を指定する。左右の各指の第2ボーンの根元同士、全 25 組で半径の2倍を目安にする。胸の球か手の半径の一方だけでも使える。
- `retarget.wrist_alignment.clearance_guides` に手指定後の最小すき間 `minimum_gap_mm` と不足コマ数 `negative_frames` を記録する。距離は目標値なので不足することがある。実際の肌や衣装の形、指先、布同士の接触はメッシュで別に確認する。

`clavicle_limit_deg` が正でカメラがある場合は `retarget.wrist_alignment.framing` も確認する。動作原本（`actor`）と移植後（`target`）それぞれに、両手首（`wrists`）と左右各指の2関節（`fingers`）を分けて記録する。画面外に出たコマ数 `outside_frames` は同じコマの複数の点を1回と数える。`first_frame` は最初のコマ（1始まり、該当なしは null）、`max_overflow_px` は縦横で最も大きいはみ出し量。各画素の中心が整数座標で、範囲は横が [-0.5, 幅−0.5)、縦が [-0.5, 高さ−0.5)。投影できない点を含む組は `unavailable` とする。カメラは書き換えない。関節が収まっても、指先や袖の外形が切れることがある。最終画角でメッシュを確認する。

## 手と衣装の全コマ検査

`run` と `verify` の動作確認では `garment_status` は `not_checked`。骨格だけでは指と袖の厚み、揺れる布の位置が分からない。衣装付きの映像は `inputs.bind` を使った動作から描画し、次の手順でローカルの確認用コピーを作る。検査は実験段階。

描画時に物理計算、補正、スキニングを反映した同じ頂点を保存する。下記の `faces` と `world_frames` は描画側で用意する。カメラ座標へ投影する前の共通のワールド座標を m 単位で渡す。

```python
from pathlib import Path
from terpsichore.garment import record_surfaces

# faces[name] は部位ごとの (三角形数, 3) の整数配列。全体の頂点番号は 0 始まり。
topology = {
    "arm_L": faces["left_hand_fingers_and_sleeve"],
    "arm_R": faces["right_hand_fingers_and_sleeve"],
    "cloth_jacket": faces["jacket"],
    "cloth_hem": faces["hem"],
}
# world_frames は (1 始まりのコマ番号, そのコマの全頂点 V × 3) を順に渡す。
record_surfaces(Path("take"), Path("clip.mp4"), Path("meshes"), topology, world_frames)
```

両腕と少なくとも1組の `cloth_英数字` が必須。対象の全パーツを列挙し、腕と胴が縫い合わさる部分は比較範囲から切り分ける。意図した接触も検出する。頂点の並びと三角形の接続は全編で固定し、使わない頂点は除く。頂点は float32 または float64。新しい `meshes` に `topology.npz`（三角形と連続した `frames`）、`poses.npy`（コマ数 × V × 3）、最後に `surfaces.json`（フレームレート、コマ数、動作記録・動画・配列の SHA-256）を書く。NPY の容量は float32 なら約 12 × V × コマ数バイト。

```sh
uv sync --locked --group video
uv run --no-sync terpsichore handoff take meshes clip.mp4 checked
```

出力先は毎回新しくする。動画を復号して提示時刻とコマ数を照合し、全コマで左右それぞれと各衣装、左右の腕同士を調べる。開いた布の両面、同一平面の重なり、閉じた成分への包含を調べ、1組につき各コマで最初の接触例を記録する。`contacts.json` の `intervals` は両端を含む。三角形番号はそれぞれの面配列の行番号。交差や欠落があれば動画は出力しない。`clear` のときだけ `checked.mp4` ができる。`accepted` は常に false。

画像から自動でメッシュを復元する機能はない。描画側の部位分けや動画と頂点の意味上の対応、コマ間の動き、面と交差せず開いた布の裏にある手、同じ腕の中での接触は判定範囲外。正面・斜めからの確認と直し方は[利用ガイド](../../docs/terpsichore.md#手が衣装に入る)を参照。

## 移植で生じた差を調べる

ソース一式から `uv run --no-sync python examples/retarget_delta.py TAKE delta.json`。`audit` と `bind` を使った実行が対象。原本にカメラが保存されていない場合は `--job JOB.json` も指定する。

`actor_px` と `target_px` は各段階と観測点との距離。`between_px` は同じカメラでの移植前後の距離。`along_shift_px` は肩（脚は股関節）の位置、上腕（大腿）の投影ベクトル、前腕（下腿）の投影ベクトルの変化を、末端が動いた向きに沿って分けた値。負の値は打ち消し、和は `between_px`。差が 0 なら各項も 0 とする。体格、ポーズ、遠近の影響を含むので、推定誤差や原因の割合として読まない。
