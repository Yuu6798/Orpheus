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
| `dance demo DIR [--bpm N] [--fps N]` | 18 拍の見本の譜面から `dance.json`、`job.json`、`take`、`recipe.json` を作る（約 2 分） |
| `dance new DIR [--sheet FILE] [--bpm N] [--fps N]` | 譜面とジョブを作る。計算はしない |
| `dance draft JOB.json DIR` | 拍ごとの申告表 `declared.md` と、重さを解く前の `review.html` を作る |
| `dance words` | 譜面に書ける技・手の形・動き方と既定値を JSON で出す |
| `observe OBS.json DIR [--keep-cache]` | ローカル動画または検出配列から `marks.npz` と `observations.json` を作る |
| `sam3d KEYPOINTS.npz DIR [--source FILE] [--bind FILE]` | SAM 3D Body の `keypoints.npz`（MHR70）から `solve` 用の `marks.npz`・`priors.npz`・`observations.json`・`job.json` を作る |
| `run JOB.json DIR [--frames]` | 動作を計算する。`--frames` は model3d 形式の連番を追加 |
| `match JOB.json DIR [--movie] [--edits FILE]` | 指定区間の復元と同期比較。保存済みの観測点や別の描画からでも使える |
| `verify DIR [--garment OUT]` | 観測結果、動作、同期比較と対応する報告書・出力の整合性を検査。衣装は、`handoff` の結果を渡したときだけ照合する |
| `handoff TAKE MESHES CLIP.mp4 OUT [--declared FILE] [--between N]` | 移植後の両腕と衣装を全コマで検査する。交差がある場合は記録だけを残し、終了コード1を返す（実験的、video グループ） |
| `replay JOB.json REFERENCE DIR` | 入力を全照合し、再計算した配列・BVH・CSV を基準と比較 |
| `freeze JOB.json REFERENCE DIR` | 照合済みの入力、移動可能な `job.json`、環境情報をまとめる |
| `blender TAKE DIR --executable PATH` | Blender 5.2 で中立骨格を保存、再読込し `extracted.npz` と再生用 `job.json` を作る |
| `rig probe BLEND DIR --executable PATH [--map FILE]` | 既存の人型の骨格から、対応表 `map.json` と移植用の `bind.npz` を作る |
| `rig apply TAKE BLEND DIR --map FILE --executable PATH [--distal R]` | `target.npz` を骨格の複製に書き、保存後に全コマを読み戻して照合する |
| `rig surfaces TAKE APPLIED CLIP.mp4 PARTS.json MESHES --executable PATH` | 書き戻した骨格から、`handoff` に渡す腕と衣装の面を全コマで取り出す |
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
- `score.accents` は拍ごとの 0～1 のリスト。`demo --audio hits.wav --bpm 130 --beats 16` で 1 拍目から始まる 16/24/32-bit 整数 PCM WAV の直前 40 ms の平均と冒頭 100 ms のピーク（20 ms ごとの実効値）の増分を最強拍で正規化する。腕の伸びと腰の沈みに反映し、試写には同じ音声を使う。先頭に無音がある曲は `--lead`、途中でテンポが変わる曲は `--tempo` か `--beat-times` を付ける（次の項）。
- テンポの変化は `score.tempo`（`[[0, 120], [16, 96]]` のような `[拍, BPM]`。その拍から先に効く）か、測った時刻の `score.beat_times`（各拍の開始と最後の拍の終わりの秒。`beats` + 1 個）で渡す。`bpm` とは同時に使わない。拍と拍の間は単調な曲線でつなぎ、どの拍も指定した秒に当てる。`score.lead_s`（0～60 秒）は 1 拍目までの無音。踊り手は両足を着けた姿勢で待ち、直前の 1 拍で動き始める。`beat_times` の先頭が 0 より後ろなら、同じように待つ。
- `demo` では `--tempo 0:120 16:96`、`--beat-times beats.json`、`--lead 秒`。`--lead auto --audio 曲.wav` は先頭の無音の長さ（最大音量から 40 dB 下を初めて超える 5 ms）を測る。**それが 1 拍目かどうかは判定しない**ので、弱起や効果音で始まる曲は秒を指定する。音源の先頭は切らなくてよい。
- `score.arrangement` に、両足を着けたまま重心を移す `groove`、横へ出て寄せる `step_touch`、1 拍ごとに膝を上げる `march`（いずれも 8 拍の繰り返し）がある。
- `score.pattern`（`demo --pattern 型.json`）で型を自分で書ける。`beats`（2～64 の偶数）、`right`・`left`（拍ごとの手の位置。`LOW` `FOLD` `OPEN` `HIGH` `CUT` `GUARD` `OUT`、または腕の長さを 1 とした `[外, 前後（手前が負）, 上]`）、`steps`（`foot`、着地する `beat`、`to` = `travel_m` を 1 とした `[外, 前]`、任意の `lift` と `take`）、任意の `sway`（拍ごとの重心。右足 -1、左足 1）。両足が同時に浮く型（跳躍）、同じ足の歩が重なる型、`take` が型の `beats` より長い歩は受け付けない。
- `score.hands` は手の形。`[{"hand": "L", "beats": [4, 8], "shape": "point"}]`。形は `open` `relaxed` `fist` `point` `peace` `thumb`。
- `choreograph` は拍ごとの譜面（`terpsichore-dance/0.1`）を `inputs.dance` で受け取り、腕の重さと足の支えまで解く。24～120 fps、6,000 コマまで。`score` と `loop` は使えない。`inputs.bind` と `inputs.profile` を渡すと、その体の寸法と靴で解き、任意の `inputs.character`（`terpsichore-character/0.1`）で服の厚みなどを足せる。踊り手の脚がその体に合わないときは、体の寸法に合わせ直す（使った長さは `choreography.legs_m`）。`profile` の `wrist_alignment` は使えない（手の場所はもうその体で解いてある）。`dance demo` と `dance new` には `--bind`・`--profile`・`--character`・`--mass-kg` も付けられる。譜面の書き方、中の計算、限界は [docs/terpsichore-dance.md](../../docs/terpsichore-dance.md)。
- `choreograph` の `report.json` は `choreography` に、接地ごとのずれ（`contacts`）、重心の支点が靴底の外へ出たコマ（`support.failed_frames`）、床を押す力の範囲（`vertical_force_body_weights`、体重を 1 とする）、釣り合いのために腰が動いた最大の距離（`pelvis_moved_by_balance_mm`）を残す。どれも計算上の値で、踊りの良し悪しは表さない。
- `choreograph` で `"keep_state": true` と書くと、続きを解くのに要る配列が `state.npz` に残る。次の版のジョブでそれを `inputs.before` に渡すと、譜面の変わった所の前後だけを解き、離れたコマの骨の位置と向きは前の版と 1 ビットも変わらない。前後の秒数は `lookahead` の `lead_s`（手前）と `warmup_s`（後）で、どちらも 0.1～10、省略時は 1.5。`report.json` の `choreography.again` に、変わったコマの割合（`changed`）、解いた割合と秒の範囲（`solved`・`solved_s`）、区切りごとの段階（`pieces`）を残す。結果は前の版にも左右されるので、`freeze` は `before` も固める。`dance new --after 前の take` が、この 3 つを書いたジョブを作る。
- `solve` は観測点、カメラと体格から体幹・脚と腕を順に解き、`fit.npz` と `arms.npz` を追加する。`capture` はその 2 点を `inputs.fit` と `inputs.arms` で渡して最適化を省く。どちらも `inputs.marks`、`camera`、`pixels` が必要。`inputs.observations` を渡すと元の観測記録も照合する。`inputs.controls` は手足や骨盤の補正。
- `replay` モードは `inputs.actor` に `motion.npz` を指定する。同じ時刻を使い、体格を変更しない。既存の動きに他の `bind` を試すときにも使う。`replay` コマンドはどのモードでも使える。
- `body` の長さは m。`hip_radius`、`thigh`、`shank`、`ankle_height`、`trunk`、`sternum`、`collar`、`upper_arm`、`forearm` を指定できる。撮影からの復元（`capture`・`solve`）では `ankle_height` を 0.08～0.16 m で指定できる。足裏の近似は 0.112 m で作ってあり、差の分だけ底の厚みを変える（足の長さと、足首からつま先の関節までの高さは変えない）。映像から高さは推定しないので、測った値か衣装の値を渡す。体格が異なるモデルの靴底は移植時に指定する。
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

## 参照区間の照合

`match` は実験的な端末内処理。原本を残して、新規または空の出力先を渡す。[最小例と再計算の手順](../../docs/terpsichore.md#参照と同じ動きを比較する) も参照。次は 30 fps の動画の 1 秒地点を第 3 拍とし、そこから 4 拍を取り出す書式例。ファイルは設定からの相対パスか絶対パスで指定する。映像の利用範囲を確認し、出力フォルダーごと非公開で扱う。

```json
{
  "schema_version": "terpsichore-match/0.1",
  "inputs": {"video":"dance.mp4", "body_model":"body.onnx", "whole_model":"whole.onnx"},
  "source": {
    "url":"https://example.org/reference",
    "fps":[30,1], "pixels":[360,640],
    "beats":{"first":3, "count":4, "bpm":120, "start_s":1.0}
  },
  "camera":[390,0.85,319,179.5,2.0],
  "stage":"actor",
  "calibration":[30,36],
  "events":[
    {"id":"step", "signal":"ankle.L.y", "kind":"return", "window":[36,49], "min_excursion_px":7},
    {"id":"knee", "signal":"knee.R", "kind":"min", "window":[46,61], "tolerance":3},
    {"id":"reach", "signal":"wrist.R.x", "kind":"max", "window":[58,78], "tolerance":2}
  ]
}
```

**時刻と画角**　`source.url` は記録だけに使い、外部にアクセスしない。動画の先頭表示コマを 0 とする。`beats` の `start_s` は選んだ最初の拍の時刻で、`first` は表示上の拍番号。開始・終了境界を個別に最近傍フレームへ丸め、等距離なら後を取る。拍を使わない場合は `beats` の代わりに `"window":[30,90]` を指定する。すべての窓は参照の絶対フレーム番号で、先頭を含み終端を除く。3～6000 コマ、固定画角、正方画素、一定 fps の一人分。解析用の幅・高さは元の縦横比を保ち、8～4096 の 4 の倍数にする。映像を読むときは先頭から指定区間末までの表示時刻を検査する。可変 fps や別の縦横比は拒否する。切り出し前の全編を推定する必要はない。

**復元の入力**　前節の動画用依存と同じ 2 種の推定器、通常・反転の計 4 パス、双方向フローを使う。`camera` と必要な `body` は `solve` と同じ。任意の `inputs.guides`、`inputs.priors`、`inputs.controls` は選択区間に合わせた配列を渡す。元動画の絶対番号は CSV 側で使い、これらの配列は区間内の 0 番から始まる。途中から実行する場合は以下の入力を選べる。

| 入力 | 使い方 |
| --- | --- |
| `inputs.marks` | `marks.npz` とカメラから解く。重み、`guides` は不要。任意の `inputs.observations` でハッシュ・fps・画面サイズを検証。動画検出の記録と映像を両方使う場合は、検出した映像全体を 0 番から指定する。記録がないとき、ファイルと区間の対応は利用者の申告。 |
| `inputs.marks` と `inputs.take` | その観測ファイルを使った `solve` または `capture` の `run.json` を指定。復元済みのカメラを使うため `camera`、`body`、編集用の入力は外す。元の出力と観測点のハッシュを検査する。 |
| `inputs.bind` と任意の `inputs.profile` | 復元と移植を一緒に実行。`stage` は既定の `actor` が復元直後、`target` が移植後。指定がなければ目は Head から頭部ローカル座標の `[0,-0.087,0.098]` m。リグに合わせて `eye_offset_m` を設定する。 |

**外部の対応点同士**　`inputs` に `{"reference":"observed.csv","model":"projected.csv"}` を使えば、手作業で確認した点や外部の描画に合わせた点からも比較できる。`camera`、`stage` など復元用の設定は外す。必要なら最上位に `"model":{"first_frame":0,"fps":[60,1],"pixels":[720,1280]}` を追加する。モデルの fps は参照と同じか整数倍に限る。既定は 0 番からで参照と同じ fps・寸法。参照区間の先頭から i コマ目に対応するモデルの番号は `first_frame + i × (モデル fps / 参照 fps)`。モデル表にはこの番号の行だけを渡す。間のフレームは採点や補間に使わない。`--movie` には `inputs.video` を追加し、描画済みの右側を使う場合は `inputs.render` も追加する。

```csv
frame,landmark,method,x_px,y_px,reason
30,eye,visible,166.2,103.6,
30,ankle.R,visible,140,550,
30,ankle.L,visible,186,551,
30,sole.R,proxy,,578,shoe_edge
30,wrist.L,occluded,,,sleeve
```

- 座標は左上画素の中心が (0,0) で右が +x、下が +y。L/R は演者の左右。重複行、区間外、非有限値を拒否する。省略した点は欠測。両目の中点 `eye`、左右の `shoulder`、`elbow`、`wrist`、`hip`、`knee`、`ankle` を使える。外部表では `neck` と左右の `toe`、`sole`、`thigh` も使える。靴底 `sole` は y のみでもよく、動作時刻にだけ使う。股関節の代わりに腿の輪郭を使う場合は両側で同じ定義にして `"leg_root":"thigh"` を指定する。
- `visible` は人が確認した点、`proxy` は袖口などの代用点、`tracked` は追跡値、`projected` はモデルの投影。いずれも画面上の比較用。`occluded`、`missing`、`inferred`、`weak`、`outside` は数値が残っていても集計から外す。末尾に `quality,confidence` が付く場合はそれぞれ元のフロー整合度と検出の信頼度。可視性を保証しない。
- 復元時の自動点は `min_quality`（既定 0.5）、記録があれば `min_confidence`（既定 0.25）未満の点を比較から外す。手修正は `inputs.edits` または `--edits` で上の CSV のうち修正行だけを指定。`visible` は当てはめ前に座標を差し替える。`occluded`、`missing`、`inferred` は座標を空にし、解く際の重みを下げ、比較対象から除く。推定器は前後の観測や姿勢の制約を使って動きをつなぐ。手修正を含む入力に対する残差から独立の推定精度は分からない。

**手修正の感度を確かめる**　任意で最上位に `"sensitivity":{"jitter_px":2,"trials":128,"seed":17}` を付ける。参照側の各座標を独立に ±2 px の一様乱数で動かす例。必要ならこのオブジェクトに `"landmarks":["wrist.L","wrist.R"]` のように対象を指定する。基準の点も動かす場合は毎回 O と B を求め直す。可視範囲、時刻、モデルを固定し、位置差と角度の絶対差の中央値を試行ごとに計算する。`metrics.json` の `sensitivity.median_p05_p50_p95` は試行間の 5、50、95 パーセンタイル。手で置いた点のずれへの感度を見る目安で、実際の誤差分布や信頼区間を示さない。推定器の再実行やイベント判定の変更はしない。

**読み出す数値**

| 出力 | 単位・意味 |
| --- | --- |
| `match.json`、`sync.csv` | 由来、ハッシュ、選んだ区間、実際の開始・終了秒、参照・モデルの 0 始まりのコマ番号と各映像上の時刻。BVH と Blender の区間内の先頭は 1。 |
| `reference.csv`、`model.csv` | 対応点、手法、除外理由と各解析面上の座標。画面サイズが違えば別々の画素単位。 |
| `positions.csv` | `calibration` で目と両足首が双方に揃う 2 コマ以上を使用。左右の足首の中点の平均 O と、中点 y から目 y を引いた値の中央値 B を参照とモデルで別々に固定する。`100 × (点 − O) / B` の差と距離を %B で記録。基準には直立に近い姿勢を選ぶ。各コマで追い直さない。 |
| `angles.csv` | 膝・肘の投影内角、下向き鉛直からのすね、上向き鉛直からの腰の中点→目の傾き。画面右を正として傾きの差は ±180° に折り返す。投影長が消えた角は欠測。 |
| `events.csv`、`signals.csv` | 動作窓と時系列、参照とモデルの検出時刻・コマ、モデル − 参照の差（参照コマ、ms）。`model_on_source_frame` は参照の番号、`model_frame` はモデル固有の番号。差の分解能は参照 1 コマ。 |
| `metrics.json`、`comparison.html` | 比較できた件数、誤差の中央値・90 パーセンタイル・最大と該当コマ、除外情報、時系列グラフ。採否は人が決める。 |

`events` の `id` は一意にし、項目ごとに `window` を指定する。`min` と `max` は `wrist.R.x` のような座標、左右の足首の x 差（L − R）`spread`、または `knee.R`、`elbow.L`、`shin.R`、`torso` の投影角に使う。同値なら最初のコマを採り、極値から `tolerance` 以内の連続範囲を併記する。閾値の単位は参照画素または度。モデルの座標系列は参照の画素格子に換算する。

`return` は足首か靴底の y の最小から末尾 3 点の中央値までが `min_excursion_px` 以上のとき、変位の 80% に連続 2 コマ以上達した最初のコマを拾う。65% と 90% に変えたときの候補も記録する。幅の両端は参照のコマ番号で、両端を含む。動作窓に欠測があるとき、変位不足、角度の折り返しなどでは時差を空欄にする。画面上の足の戻りから実際の荷重・接地力・奥行きは決められない。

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
| `marks` の手修正 | 任意の `manual_visibility[N,17]` は 0 が未指定、1 が手修正、−1 が集計外。1 は当てはめ用の `quality` を 1、−1 は 0 にする。−1 は軌道が滑らかなときも弱い手掛かりにする。元の品質と除外理由は `reference.csv` に残る。 |
| `fit` | `P,S[N,3]` は骨盤と上体の基準点。`H,A[N,2,3]` は股関節と足首。`hip,chest,head[N,3,3]` と `Q,R[N,2,3,3]` は体幹・頭と大腿・下腿の回転。`foot[N,2,2]` はヨーとピッチ rad、`stamps[N,2]` は足首の固定 ID |
| `arms` | `clav[N,2,3,3]`、`u,v[N,2,3]` は鎖骨の回転、上腕と前腕の単位方向。任意で `E,W[N,2,3]` に肘と手首の照合点 |
| `controls` | `pelvis[N,3]` の変位 m、`palm,pointing[N,2,4]` の方向と重み、`directions[K,N,2,4]` の手の補正、`curl,foot_lock[N,2]` の曲げと固定の比率。指ごとに変えるなら `digits[N,2,5]`（右、左 × 親指から小指。`curl` の代わりに使う）。各配列は省略可。重みは 0～1 |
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
- `mass_kg` を指定すると 15 体節の重心と必要外力・モーメントを `dynamics.npz` に記録する。`loop` は前後が繋がる周期運動だけで有効にする。`inputs.contacts` の `points[N,2,4,3]` は **左、右** 各 4 点の接触位置 m、`shares[N,2]` は非負で左右の和が 1 の支持配分。ここまで指定した場合のみ、足裏の力、残差、関節トルクと負荷の目安を出す。摩擦係数 `friction` の既定は 0.78、能力倍率 `strength` は 1。実際の筋力や床反力の測定値ではない。両足が浮く区間には使わない。膝や手で体重を支える区間は次の項の指定を足す。
- 足裏以外の接地（手・前腕・膝やすね・腿・腰）は、同じファイルに `extra_points[N,K,4,3]`、`extra_shares[N,K]`、`extra_segments[K]`（`Hand.L` `Forearm.R` `Shin.L` `Thigh.R` `Hips` など）を足す。左右の足と合わせた配分の合計を 1 にする。力は指定した配分で割り振るだけで、どこが実際に触れているかは推定しない。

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

### 編集範囲に対する画角の提案

`terpsichore-job/0.3` の `generate` で、カメラと移植先を指定し、手首と鎖骨の補正を有効にした場合だけ使える。`mv story compile --dance-target` では [移植先の設定](../../docs/story.md#腕や袖が見切れるとき)に余白としきい値を渡せば、残りをカットから埋める。単独で使うときは `job.json` の最上位に次のような `framing` を追加する。

```json
{
  "framing": {
    "margin_px": 12,
    "threshold_px": 1,
    "offset_frames": 4,
    "shots": [{"id": "verse", "frames": 48}, {"id": "hook", "frames": 24}]
  }
}
```

例の2カットは生成テイクの `[4,52)` と `[52,76)`。`offset_frames` は0始まり、`frames` は正の整数の長さで、ID は一意にする。全カットの終端が生成コマ数を超えると停止する。`margin_px` は0以上、短辺の画素数から1を引いた値の半分以下。`threshold_px` は0〜65,536。

移植先の上腕・前腕・手・指の計26関節中心を全コマ再投影し、指定した余白を `threshold_px` より深く侵すと `report.json` の `retarget.wrist_alignment.framing.advice` に提案を残す。`threshold_px` が0なら開区間側の端に触れた場合も含む。全体は `whole_edit`、該当カットは `shots`。`zoom_out` は傾きを維持して焦点距離を短くする案、`move_back` は関節ごとの奥行きから求めた後退案。姿勢は固定した試算で、自動適用しない。投影できない場合や中心が余白の中にある場合は該当案を省く。両案が出ない場合は `unavailable` を確認する。[別案として再実行する手順](../../docs/terpsichore.md#画角を変えて試す)も参照。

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

両腕と少なくとも1組の `cloth_英数字` が必須。対象の全パーツを列挙し、腕と胴が縫い合わさる部分は比較範囲から切り分ける。意図した接触も検出する（次の節の宣言で区別する）。頂点の並びと三角形の接続は全編で固定し、使わない頂点は除く。頂点は float32 または float64。新しい `meshes` に `topology.npz`（三角形と連続した `frames`）、`poses.npy`（コマ数 × V × 3）、最後に `surfaces.json`（フレームレート、コマ数、動作記録・動画・配列の SHA-256）を書く。NPY の容量は float32 なら約 12 × V × コマ数バイト。

```sh
uv sync --locked --group video
uv run --no-sync terpsichore handoff take meshes clip.mp4 checked
```

出力先は毎回新しくする。動画を復号して提示時刻とコマ数を照合し、全コマで左右それぞれと各衣装、左右の腕同士を調べる。開いた布の両面、同一平面の重なり、閉じた成分への包含を調べ、1組につき各コマで、面の交差の最初の例と、包含の有無を別々に記録する（交差があっても包含は必ず調べる）。部品が開いた面に囲まれていて、中に入っているかを決められないコマは `containment_not_checked` に残し、報告書と結果の `containment` が `not_checked` になる（交差がなくても、包含が無いとは言えない）。切れた継ぎ目（同じ位置に分かれた頂点）はつないで見る。`contacts.json` の `intervals` は両端を含む。三角形番号はそれぞれの面配列の行番号。交差や欠落があれば動画は出力しない。`clear` のときだけ `checked.mp4` ができる。`accepted` は常に false。

### 意図した接触

裾をつまむ、手を合わせるなど、狙いどおりの接触は設定に書いて `handoff … --declared contacts.json` で渡す。

```json
{
  "schema_version": "terpsichore-contacts/0.1",
  "contacts": [
    {"pair": ["arm_L", "cloth_hem"], "frames": [48, 96], "kinds": ["surface"], "reason": "左手で裾をつまむ"}
  ]
}
```

組・コマの範囲（1 始まり、両端を含む）・種類・理由がそろった接触だけを、失敗から外して `declared: true` として残す。種類の既定は面どうしの交差（`surface`）だけで、片方がもう片方の内側に入りきった状態（`containment`）は明記したときだけ外す。宣言した接触だけなら `garment_status` は `declared_contacts` になり、動画も出る。使われなかった宣言は `unused_declarations` に番号が残る。めり込みの深さは測らないので、宣言した区間は目で確かめる。

`--between N`（0～8）は、コマとコマの間を頂点ごとの直線で補った姿勢を N 個足して調べ、速い動きのすり抜けを拾う。実際の軌道ではなく推定なので、結果は `between` に分けて記録する。宣言は前後のコマが両方とも範囲に入るときだけ効く。

検査が済んだ動作は `verify TAKE --garment checked` で、動作・報告書・動画の対応を照合したうえで `garment_status` を示す。`--garment` を付けない `verify` は従来どおり `not_checked`。

画像から自動でメッシュを復元する機能はない。描画側の部位分けや動画と頂点の意味上の対応、コマ間の動き、面と交差せず開いた布の裏にある手、同じ腕の中での接触は判定範囲外。正面・斜めからの確認と直し方は[利用ガイド](../../docs/terpsichore.md#手が衣装に入る)を参照。

## 移植で生じた差を調べる

ソース一式から `uv run --no-sync python examples/retarget_delta.py TAKE delta.json`。`audit` と `bind` を使った実行が対象。原本にカメラが保存されていない場合は `--job JOB.json` も指定する。

`actor_px` と `target_px` は各段階と観測点との距離。`between_px` は同じカメラでの移植前後の距離。`along_shift_px` は肩（脚は股関節）の位置、上腕（大腿）の投影ベクトル、前腕（下腿）の投影ベクトルの変化を、末端が動いた向きに沿って分けた値。負の値は打ち消し、和は `between_px`。差が 0 なら各項も 0 とする。体格、ポーズ、遠近の影響を含むので、推定誤差や原因の割合として読まない。
