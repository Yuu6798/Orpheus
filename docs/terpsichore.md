# Terpsichore で振付を作り、動きを照合する

Terpsichore（テルプシコラー）は Orpheus のリポジトリにある独立したモーション処理ツール。Python 3.13 の別環境で動く。振付、体格、カメラ、手足の補正を入力として固定し、再計算した関節の値まで比較できる。成熟度は **実験的**。

斬る・当たる・着地する時刻から戦う動きを作るときは、[Athena](athena.md) を使う。
技・手の形・止まる所を拍ごとに書いて 1 曲分の踊りを作るときは、[譜面から踊りを作る](terpsichore-dance.md)から始める。この頁の `demo` は、決まった型を繰り返す短い振付。

## 最初の 8 拍

ソース一式のルートで実行する。出力先は新規か空のフォルダーを使う。既存の素材、音源、モデル、Blender、外部 API は不要。

```sh
uv sync --locked --project tools/terpsichore --python 3.13
uv run --no-sync --project tools/terpsichore terpsichore demo projects/step --bpm 120 --beats 8 --fps 60
uv run --no-sync --project tools/terpsichore terpsichore verify projects/step/take
uv run --no-sync --project tools/terpsichore terpsichore replay projects/step/job.json projects/step/take projects/step/repeated
```

1. `projects/step/take/review.html` をブラウザーで開く。回転して、足を軸に腰がどう動くか、手先が肘をどう追うかを見る。
2. `motion.bvh` は Blender の BVH インポート用。長さを cm で出すので、1 単位を 1 m とする場合の倍率は 0.01。時間を合わせる際はシーンのフレームレートも確認する。原本は `motion.npz`。
3. `job.json` のコピーで `score.bpm` か `score.travel_m` を変え、`terpsichore run コピー先.json projects/variant` を試す。再計算の比較用に最初の設定は残す。

`demo` は 16 拍未満では 8 拍の練習用振付（`study`）、16 拍以上では左右の腕が交代し、後半で膝の上げ方も変わる振付（`phrase`）を使う。同じ長さで比較するには `--arrangement study` または `--arrangement phrase` を付ける。

## 16 拍に強弱を付ける

```sh
uv run --no-sync --project tools/terpsichore terpsichore demo projects/phrase --beats 16 --bpm 130 --fps 60
uv run --no-sync --project tools/terpsichore terpsichore demo projects/hits --beats 16 --bpm 130 --fps 60 --audio hits.wav
```

2 行目では 1 拍目から始まる手元の 16/24/32-bit 整数 PCM WAV（モノラルまたはステレオ、8～192 kHz）を使う。先頭から指定拍数分の長さが必要。各拍の直前と出だしの音量差を相対値にして腕の伸びと腰の沈みに反映する。テンポと拍頭は自分で合わせる。試写のレシピは音声を参照し、動きの再計算には `job.json` の `score.accents` だけを使う。手で指定する場合は拍数と同じ個数の 0～1 の値を並べる。

新規ジョブの形式は `terpsichore-job/0.3`。旧版の `0.1` と `0.2` は固定済みの動きを復元するため従来の計算を使う。旧版を試し直すときは、固定前のジョブのコピーで形式を変更し、出力先を分ける。

`mass_kg` があるとき、`report.json` の `dynamics` に必要外力の鉛直成分の最小値（`min_vertical_N`）、そのコマ、負値の全コマと接地中の該当コマ（`negative_supported_frames`）を 1 始まりで記録する。接地中の負値は、通常の床だけでその姿勢を支えられるか調べる手掛かりになる。力は重心加速度からの推定値で、他の接触や外力も含み得る。

## テンポの変わる曲・無音で始まる曲・別の型

```sh
uv run --no-sync --project tools/terpsichore terpsichore demo projects/change --beats 32 --tempo 0:120 16:96 --lead 1.5 --arrangement step_touch
uv run --no-sync --project tools/terpsichore terpsichore demo projects/song --beats 16 --bpm 128 --lead auto --audio song.wav --arrangement groove
uv run --no-sync --project tools/terpsichore terpsichore demo projects/measured --beats 32 --beat-times beats.json --pattern steps.json
```

- `--tempo 拍:BPM …` は指定した拍から先のテンポ、`--beat-times` は測った拍の秒（拍数 + 1 個の JSON の配列）、`--lead` は 1 拍目までの秒。踊り手は両足を着けて待ち、直前の 1 拍で動き始める。
- `--lead auto` は音源の先頭の無音の長さを測るだけで、最初の音が 1 拍目かどうかは判定しない。
- 型は `study`、`phrase` のほかに、足を着けたまま重心を移す `groove`、横へ出て寄せる `step_touch`、1 拍ごとに膝を上げる `march`。手の位置と歩を書いた JSON を `--pattern` で渡せる。手の形（`score.hands`）と合わせて[ソースの README](../tools/terpsichore/README.md#動作ジョブ)に書式がある。跳躍は扱わない。
- 省略したときの結果は従来と同じ。新しい項目は `terpsichore-job/0.3` だけで使える。

## Blender で編集可能な動きにする

`BLENDER_EXE` を手元の Blender 5.2 の実行ファイルに置き換える。別のバックグラウンドプロセスで空のシーンを開く。作業中のシーンは変更しない。

```sh
uv run --no-sync --project tools/terpsichore terpsichore blender projects/step/take projects/bake --executable BLENDER_EXE
uv run --no-sync --project tools/terpsichore terpsichore run projects/bake/job.json projects/readback
```

`projects/bake/actor.blend` に動作原本の中立骨格と編集可能なキーを保存する。保存後に開き直し、全コマで全ボーンの始点、終点、回転を照合する。`blender.json` の最大誤差は Blender との往復に限る。`extracted.npz` は読み戻した座標と回転で、骨格定義、接地の記録、時刻は原本から引き継ぐ。既存のリグへ書き戻すときは次の節の `rig` を使う。

## 既存の VRM などの骨格を踊らせる

VRM を Blender に読み込んで保存した `.blend` など、人型の骨格がある手元のファイルを移植先にする。元のファイルには書かず、複製に保存する。VRM Add-on は要らない。

```sh
uv run --no-sync --project tools/terpsichore terpsichore rig probe character.blend projects/rig --executable BLENDER_EXE
uv run --no-sync --project tools/terpsichore terpsichore run projects/rig-job.json projects/rig-take
uv run --no-sync --project tools/terpsichore terpsichore rig apply projects/rig-take character.blend projects/rig-out --map projects/rig/map.json --executable BLENDER_EXE
```

1. `rig probe` は骨の名前（VRM Add-on、VRoid、Mixamo の付け方）から対応表 `map.json` を推測し、静止姿勢の関節と靴底を `bind.npz` にする。シーンの Unit Scale が 1 でない `.blend` は、長さを取り違えないよう止める。推測できない骨は空のまま `missing_joints` に出る。空欄を書き足して `--map` で渡し直す。つま先と指は省ける（中立の体格から補い、`filled_joints` に残る）。
2. ジョブの `inputs.bind` に `rig/bind.npz` を渡して計算する。`generate` でも `solve` でもよい。
3. `rig apply` は世界座標の回転を骨ごとの局所の回転に直してキーを打ち、保存したファイルを開き直して全コマの位置と回転を照合する。位置 0.5 mm、回転 0.02 度を超えたら失敗にする。`--distal 0.6` で指先の節も第 2 節に合わせて曲げる。元の動きは消さずに外す。

骨格は Z が上、正面が -Y、左手が +X を向いて立っていること。物体の回転と均一な拡縮（センチメートルの骨格など）は扱う。別の体格用に計算した動き、縦横で違う拡縮、対応する骨に掛かったコンストレイントは止まる（最後の 1 つは `--mute-constraints` で外せる）。揺れもの・表情・視線・補助の骨は動かさない。骨の位置が合うことと、皮膚や衣装がきれいに曲がることは別なので、描いて確かめる。

衣装を付けて描いたら、`rig surfaces TAKE projects/rig-out CLIP.mp4 parts.json MESHES --executable BLENDER_EXE` が、腕と衣装の変形後の面を全コマで取り出し、[衣装の検査](#手が衣装に入る)の `handoff` にそのまま渡せる形にする。`parts.json` は `{"arm_L": {"object": "Body", "bones": ["hand.L", "lower_arm.L"]}, "arm_R": …, "cloth_skirt": {"object": "Skirt"}}` のように、メッシュと頂点グループで部位を書く。面は 1 組の三角形で全コマを表すので、途中のコマで頂点の数や面のつなぎが変わるメッシュは止める。大きく曲がった四角形などで、Blender の三角形への分け方が途中で変わるときも止めるので、描く前に Triangulate（Fixed）で分け方を決めておく。取り出すのは描画と同じ形で、モディファイアの効き方と細分化の段数がビューポートと違えば描画の側にそろえ、そろえた物を `matched_to_render` に返す（`actor.blend` は変えない）。ビューポートで隠した物、ドライバーで食い違う物、ジオメトリーノードの Is Viewport を使う物は、描いた形を取り出せないので止める。

## Orpheus で試写する

`demo` が作った `recipe.json` で [model3d](model3d.md) の `external.run` が Terpsichore を別プロセスで起動し、`render.assemble` が関節の確認用連番を MP4 にする。両ツール間の依存はファイルとコマンドだけ。MV 本体のインポートや安定契約の追加は不要。以下の本体の同期では、ほかに使っている extra も残す。

```sh
uv sync --locked --extra model3d
uv run --no-sync model3d run projects/step/recipe.json
```

表示された `run_dir` を以下の `RUN_DIR` に入れる。`RUN_DIR/assemble/preview.mp4` は関節を描いた確認動画。キャラクターの仕上げには別途リグへの書き戻しとレンダリングが必要。

```sh
uv run --no-sync --project tools/terpsichore terpsichore verify RUN_DIR/motion
uv run --no-sync model3d handoff RUN_DIR assemble/video projects/step/handoff.json
```

ほかのジョブでは `terpsichore recipe JOB.json RECIPE.json` で工程表を新規作成する。許可のある音声を足すときは `--audio PATH` を付ける。音源との同期は別途試写する。工程表にはローカルの絶対パス、実行環境、入力のハッシュが入る。移動、依存更新、補正の変更後は作り直す。信頼できる自分の環境で生成した工程表だけを実行する。

## 復元から移植まで

| 必要な作業 | ジョブの `mode` | 入力 |
| --- | --- | --- |
| 新しい振付を試す | `generate` | テンポ、拍数、任意の体格・動きの幅 |
| 拍ごとの譜面から踊りを作る | `choreograph` | `inputs.dance`（譜面）。任意で `bind`・`profile`・`character`（[書き方](terpsichore-dance.md#譜面)）と、直す前の版の `before`（[前後だけを解き直す](terpsichore-dance.md#仕上げた踊りを直す)） |
| 観測点から体幹・脚と腕を解く | `solve` | `marks.npz`、カメラ、任意の初期値、体格、接地・奥行きの手掛かり |
| 解析をやり直さず骨格を構成する | `capture` | 当てはめ済みの体幹・脚、腕、観測点、カメラ、必要に応じて補正 |
| 既存の動きで別の体格を試す | `replay` | `inputs.actor` に以前の `motion.npz`、同じ `fps` |

すべてのモードで `inputs.bind` に対応骨格と靴底を渡すと、動作原本を保ったまま `target.npz` が追加される。`profile` はリグ固有の追従骨や時間指定の補正。`replay` **コマンド**は基準フォルダーを指定して同一入力から再計算する操作で、`mode` とは独立している。配列と単位の仕様はソースの `tools/terpsichore/README.md` を参照。

## 手元の動画から始める場合

1. 固定カメラの一人分を用意し、解析する画角、フレーム数、正確な fps、被写体の範囲を決める。映像を扱える範囲、モデルと重みの利用条件は制作側で確認する。ソースの `tools/terpsichore/README.md` に設定例がある。
2. `observe` でフレーム時刻を検査し、通常・左右反転の体と全身の計 4 パスを一つの画像座標系に揃える。前後両方向の画像の移動量で、遮蔽や誤検出の影響を抑える。検出済みデータがあればモデルなしで統合からやり直せる。
3. `solve` に `marks.npz` と `observations.json` を渡し、カメラ、体格、足の固定区間、必要な奥行きの手掛かりを設定する。時刻・解像度・入力の同一性を照合し、全区間の位置、速度、加速度を考慮して骨格を当てはめる。`fit.npz` と `arms.npz` は `capture` で再利用できる。
4. `review.html` に解析時の動画を読み込み、画角を固定して手足の重なりを見る。ファイルは端末内で開く。ハッシュを記録した場合、対応ブラウザーで 256 MiB までのファイルの一致も表示する。異なる映像でも同じ尺・縦横比なら比較できるため、画面の警告を見る。

```sh
uv sync --locked --project tools/terpsichore --group video
uv run --no-sync --project tools/terpsichore terpsichore observe projects/shot/observe.json projects/shot/tracks --keep-cache
uv run --no-sync --project tools/terpsichore terpsichore verify projects/shot/tracks
uv run --no-sync --project tools/terpsichore terpsichore run projects/shot/solve.json projects/shot/take
uv run --no-sync --project tools/terpsichore terpsichore freeze projects/shot/solve.json projects/shot/take projects/shot/frozen
uv run --no-sync --project tools/terpsichore terpsichore run projects/shot/frozen/job.json projects/shot/rebuilt
```

### SAM 3D Body の `keypoints.npz` から始める場合

[Colab で抽出した SAM 3D Body の `keypoints.npz`（MHR70）](model3d-sam3d-colab.md) があるときは、ローカルの ONNX 推定器（`observe`）を使わずに `sam3d` で Terpsichore の `solve` 入力（`marks.npz`・`priors.npz`・`observations.json`・`job.json`）へ直接変換できる。`--bind` にキャラクターの `bind.npz`（必要なら `--profile` も）を渡すと、中立骨格（`actor`）での正規化と移植（`target.npz`）まで 1 回の `run` で通せる。

```sh
uv run --no-sync --project tools/terpsichore terpsichore sam3d projects/shot/keypoints.npz projects/shot/s3d --source projects/shot/source.json --bind projects/char/bind.npz --profile projects/char/profile.json
uv run --no-sync --project tools/terpsichore terpsichore verify projects/shot/s3d
uv run --no-sync --project tools/terpsichore terpsichore run projects/shot/s3d/job.json projects/shot/take
uv run --no-sync --project tools/terpsichore terpsichore verify projects/shot/take
```

`sam3d` は MHR70 の 3D 座標・カメラ内部行列から床の水平化、体格、接地区間、腕奥行きの事前情報を作る（実験的。合成 MHR70 データの回帰試験および既存の MHR70 実ダンスデータから実モデル白夜 60 関節への通し移植までローカルで動作確認済み。Colab ノートブックの GPU 通し実行と、空中動作時の足首可動域の詰めは未完了）。奥行き移動が少ない動画で床の傾きを明示したいときは `--pitch-deg` を渡す。

`freeze` は指定したジョブと基準出力を照合し、再計算に必要な入力だけを相対パスでまとめる。実行環境、入力、設定、数値配列、BVH と CSV のハッシュを記録する。`solve` からの再現では元動画・音源・重みがなくてもよい。検出からやり直すには別途、解析設定、元動画、同じモデル、切り抜き、ガイドも保管する。固定した一式には動作や手作業の補正が含まれるので非公開で保管する。元映像・音源・重み・個別の補正・キャラクターデータは Git や配布物に含めない。

## 参照と同じ動きを比較する

`match` は固定カメラで撮った一人の連続区間を扱う実験的なコマンド。復元した骨格と、別の体格に移植した骨格を分けて確認できる。振付や画角が違うと、ずれの原因を動作だけに絞れない。先に左右、向き、開始コマを目で合わせておく。

### 素材なしで試す

リポジトリのルートから次を実行する。重み・映像・ネット接続は計算に不要。合成した 4 拍を投影し、左手首の 3 コマを意図的に不確かにした例で、推定・集計外の点・再計算を試せる。

```sh
uv sync --locked --project tools/terpsichore
uv run --no-sync --project tools/terpsichore python tools/terpsichore/examples/reference_match.py projects/match-example
uv run --no-sync --project tools/terpsichore terpsichore match projects/match-example/match.json projects/match-example/review
uv run --no-sync --project tools/terpsichore terpsichore verify projects/match-example/review
uv run --no-sync --project tools/terpsichore terpsichore match projects/match-example/review/recompare.json projects/match-example/recalculated
```

`review/comparison.html` を開き、左右キーで 1 コマずつ、スペースで再生・停止する。関節を選んでグラフを押すと両側が同時に移動する。動作の行を押すと、その判定に使った系列、区間とピークを見られる。`swing` の比較欄が空くのは、判定区間で左手首の観測が欠けているため。ピークが判定窓の端にある場合は、前後の映像も見て窓を決め直す。

### 別の動画を取り込む

1. 手元の動画と 2 種の ONNX を用意する。解析サイズ、カメラ、拍の境界、基準姿勢、動作ごとの判定窓を映像ごとに設定する。[設定例とデータ形式](../tools/terpsichore/README.md#参照区間の照合) を参照。
2. まず `stage` を `actor` にして下のコマンドを実行する。新規の出力先を使う。`--movie` を指定した場合だけ、元映像の該当区間と、あればその音声を含む `comparison.mp4` を作る。右側は骨格の投影。対応する描画済み映像を `inputs.render` に指定すれば右側にその映像を使う。映像と座標が同じカメラ・動作に由来するかは目で確かめる。
3. `comparison.html` の「参照点を確認・修正する」で追跡の弱いコマに移動できる。停止して関節を選び、参照側の位置を押すか、見えない箇所を「遮蔽」にする。「修正を保存」で得た `edits.csv` を手元に置き、別の出力先に再計算する。修正前の動画と数値は変わらない。
4. 移植も調べる場合、同じ観測点・修正・区間で `inputs.bind`、必要な `inputs.profile`、頭部に合わせた `eye_offset_m` と `stage: "target"` を指定する。両段階で差の大きいコマは観測点とカメラから、移植後だけ増えたコマは骨の対応や腕の長さから調べる。体格ごとに基準高が異なるので、両段階の数値を単純に引いて原因の大きさとはしない。
5. `take/motion.bvh` と `take/motion.npz` は編集用の復元骨格。`take/target.npz` は移植を指定した場合の出力。Blender への書き戻しには `take` を使う。衣装との干渉は別途、描画時のメッシュで `handoff` を実施する。

```sh
uv sync --locked --project tools/terpsichore --group video
uv run --no-sync --project tools/terpsichore terpsichore match projects/shot/match.json projects/shot/a --movie
uv run --no-sync --project tools/terpsichore terpsichore match projects/shot/a/refit.json projects/shot/b --edits projects/shot/edits.csv --movie
uv run --no-sync --project tools/terpsichore terpsichore verify projects/shot/b
```

`refit.json` は元の観測と動画等のハッシュを固定し、再検出を省いて骨格を解き直す。修正ファイルは差分の追加ではなく、その時点で使う修正の全件を渡す。前回の修正を含む場合、画面で取り消した点は元の追跡結果に戻る。新しく解いた動きに古い描画を重ねないよう、再推定用設定に `render` は引き継がない。

`recompare.json` は保存済みの対応点から数値表だけを再計算し、比較結果のハッシュを照合する。再検出・再推定・動画の再生成は行わない。入力、映像、補正、出典 URL、HTML、再計算用の設定も制作資料として非公開で扱う。

## 誤差を切り分ける

### 移植すると手が顔や胸から離れる

まず同じ時刻の動作原本と移植先を比較する。原本では合っていても腕の長さや肩の位置が異なると、肘の向きをそのまま写した手首はずれる。`inputs.bind` を使うとき、`inputs.profile` が指す JSON に `"wrist_alignment": "world"` を加えると、原本の手首の三次元位置に近づける。通常は両腕の骨長と肩の位置を保ち、上腕と前腕の向きを調整する。

撮影画角での位置が大事なら `"camera"` も試す。カメラから原本の手首へ向かう線に近づけるため、横から見ると奥行きの差が大きくなる場合がある。解析用のカメラが必要。既定の `"none"` では補正しない。

肩を固定したままでは届かない場合は、リグの可動範囲を確認してから `profile.json` に `"clavicle_limit_deg": 10` などを指定する。`world` または `camera` と組み合わせる。0 で従来どおり固定し、0.01〜15 度で鎖骨の向きの変化を制限する。骨長を保ち、両腕を一緒に調整する。肩や手の加速度も比べる。画角があるときは `retarget.wrist_alignment.framing` に手首と指関節が画面外に出るコマ数と位置の手掛かりが残る。指先や袖の外形は実際の試写でも確認する。

衣装の厚みが分かるときは [`arm_clearance` の設定例](../tools/terpsichore/README.md#腕の長さが異なる場合の手首の補正) を参照。胸と袖、左右の指の間隔は近似なので、すき間が正でも衣装の全コマ検査を省かない。[絵コンテから生成する場合](story.md#振付の生成と切出し) は `--dance-target` で同じプロファイルを渡せる。

`report.json` の `retarget.wrist_alignment.from_actor` で左右別のずれと最大のコマを調べる。腕を伸ばし切っても届かないコマの数は三次元目標が `beyond_reach_frames`、撮影画角での目標が `beyond_ray_reach_frames`。原本の推定がずれていれば補正後もずれるため、目視記録との比較には別に `audit` を使う。手の重なり、肘と衣装の干渉も確認する。

### 画角を変えて試す

`mv story compile --dance-target` の [`framing` 設定](story.md#腕や袖が見切れるとき)を使うと、移植後の `report.json` に `retarget.wrist_alignment.framing.advice` が加わる。`take_frames` は元の振付の先頭を0とする半開区間。曲の前後の余りを除いた範囲だけで求める。`whole_edit` を使えばカットごとの急な画角の変化を避けられる。`shots` は変更が必要な箇所を探すときに使う。

既存の `framing.target.wrists.first_frame` などは、余りを含むテイク全体で1から数えた位置。編集上のコマ番号は `first_frame − 1 − take_frames[0]` で求める。例えば `[52, 292)` を切り出す場合、テイクの53コマ目が編集の0コマ目、292コマ目が239コマ目。最初の見切れが切り出しの外にあれば、編集範囲での見切れは `advice.whole_edit` で確認する。

| 試す案 | `target.json` の `camera` に入れる値 | 注意点 |
| --- | --- | --- |
| `zoom_out` | 1番目の焦点距離を `focal_px`、3番目の地平線を `horizon_px` に置き換える | カメラの傾きを保つため、両方を一緒に変更する。`percent` は焦点距離の短縮率 |
| `move_back` | 5番目の距離を `distance_m` に置き換える | `extra_m` は元の位置からの後退量。距離の変更で手首の目標線が変わり、再計算すると姿勢も変わり得る |

片方ずつ別の出力先で再変換・実行し、画面端と衣装を確認する。`outside_frames` は画面外、`unsafe_frames` は指定余白への侵入も含む。`max_excess_px` がしきい値以下なら調整案は出ない（しきい値0のときは右端・下端ちょうどの点も調整対象）。`unavailable` があれば中心位置や投影面を確認する。計算対象は移植した上腕・前腕・手と指の関節中心のみ。画角を決めたら背景、字幕、袖、ほかの人物を含めて試写する。

### 手が衣装に入る

カメラから見ると手首が合っていても、奥行きが違えば指先が裾を通り抜ける。骨格の `verify` が成功しても衣装は未検査（`garment_status: not_checked`）。`camera`、`world`、`none` のすべてで、衣装付きの MP4 を渡す前に次の手順を使う。

1. 描画側で、指先を含む両手と袖、上着、ベルト、裾などを選ぶ。骨の回転、布の変形、手直しを反映した最終頂点を、出力順に全コマ分記録する。[描画側の接続例と配列](../tools/terpsichore/README.md#手と衣装の全コマ検査) を参照。
2. `tools/terpsichore` で `uv run --group video terpsichore handoff TAKE MESHES CLIP.mp4 OUT` を実行する。同期時に依存を固定する場合は先に `uv sync --locked --group video`、以降は `uv run --no-sync` を使う。出力先は新しいディレクトリにする。
3. 交差が1コマでもあれば終了コードは1。動画は複製されない。`OUT/contacts.json` の `pairs` で部位、`intervals` で区間（1始まり、両端を含む）、`hits` で該当コマと三角形番号を確認する。欠番、片腕の欠落、動画・頂点・動作記録の取り違えも停止の対象。古い結果は流用しない。
4. 該当コマを正面と斜めから確認する。手がどちらを通るかを先に決め、前後の肩・肘・手首の向きを連続させる。描画と頂点記録をやり直し、同じ範囲を再検査する。全コマで該当がなければ `checked.mp4` と記録が残る。

裾をつまむなどの意図した接触は、組・コマの範囲・理由を書いた JSON を `--declared` で渡すと、記録に残したまま失敗から外せる。`--between 1` などで、コマの間を直線で補った姿勢も調べる。交差を宣言しても、まるごと中に入った部品は別の種類（`containment`）として失敗に残る。結果の `containment` が `not_checked` なら、開いた面に囲まれて中かどうかを決められない部品がある。済んだ検査は `verify TAKE --garment OUT` で照合する。書式は[ソースの README](../tools/terpsichore/README.md#意図した接触)。

判定範囲は申告した面と各コマの時刻（`--between` を付けたときは補った姿勢も）。接触だけでも確認対象になる。面の選び忘れ、コマ間だけの通過、開いた布の奥に交差せず隠れた手、距離の余裕、演技の良し悪しは判定しない。映像と頂点の対応は描画側で保証する。検査は自動修正や作品の採用を行わない。

### 速い手振りと観測の途切れ

`solve` で速い腕の軌道が直線になったら、ジョブ直下に `"quality_mode": "discontinuity"` を指定して、同じ観測点をもう一度解く。`0.2` 以降で使用できる。追跡の前後が一致しにくい区間で、画像上の速度の変化も大きい点に補正を絞る。短い区間の補間は入口と出口の両方に急変がある場合に使う。既定の `flow` は従来どおり追跡の一致度を使う。`report.json` の `solve.adjusted_landmarks` は座標を変えた点の延べ数。再投影の誤差と実演の軌道を併せて比べる。

### 移植先の急回転や急移動を抑える

`inputs.bind` を使うジョブで、`inputs.profile` が指す JSON に次の欄を追加する。既にある追従骨や衣装の設定は残す。

```json
{
  "motion_limits": {
    "max_deg_s": 2160,
    "max_energy": 50,
    "safety": 0.98
  }
}
```

`motion_limits` を省略すると従来どおり。空のオブジェクト `{}` を指定すると上記の既定値で有効になる。Python の `retarget` では `max_deg_s` または `max_energy` のキーワード引数でも有効になり、対応する設定を上書きする。

各コマで親から見た関節の回転を制限し、順運動学で求めた関節位置から、全関節を同じ質量とみなした平均の比運動エネルギーを計算する。上限はそれぞれ正の有限値（度/秒、J/kg）。`safety` は両方の上限に掛ける係数で、0.1〜1 の範囲。移植先だけを補正し、動作原本とコマ数は変えない。

`report.json` の `retarget.motion_limits` に補正した区間数と、保存精度で再計算した最大値を記録する。厳しい上限は手先や足の位置を変えることがある。`retarget.max_ankle_goal_error_m` や手首の誤差、実際の接地も確認する。Daedalus の検査には同じ骨順・親子関係・静止位置・fps と上限を使う。

### 接地と骨格の違い

`capture` と `solve` では、足を固定した後に脚の長さが足りなくなると、膝の計算と同じ上限から腰の高さを再計算する。追加補正が必要なときは `report.json` の `reach_recovery` に該当コマと補正量が残る。届かない場合はエラーに表示されるコマ（1 始まり）と左右を見て、体格、接地の範囲、腰の手動補正を確認する。

移植前後の動きを比べる。新規の `0.3` ジョブでは、左右の脚の長さと足首の目標から前後約 0.1 秒の範囲を使って腰の下げ幅を決める。`0.2` の振付と観測の扱いを引き継ぐ。手で指定した腰の補正はこの計算の後に加わる。

`bind` と `mass_kg` を指定した場合、`report.json` の `dynamics.target` に移植後の鉛直成分を記録する。元の骨格と同じ質量配分を仮定し、接地の区間も元の骨格から引き継ぐ。衣装の重量や移植先の足裏の接触は推定していない。足首が目標に届いたかは `retarget.max_ankle_goal_error_m`、接地中の滑りは `target_anchors` で別途確認する。

`0.2` 以降の `solve` は双方向の追跡が一致しない点の影響を弱める。前後に手掛かりのある 0.25 秒以内の短い区間だけ補間も使う。ジョブ直下の `quality_weight` は 0～1（既定 1）。同じ入力で 0 を指定すると品質による補正を止められる。`tracking.csv` は補正前の観測と投影結果を比較する。追跡の一致度が高くても別の人や別の関節を追っている可能性はある。

- **同じ時刻で見る。** 先頭はフレーム 1 の 0 秒。`60000/1001` のような時刻は分数で保持する。映像の先頭、末尾、方向転換の前後で同期を確認する。可変フレームレートの素材は上流で対応表を作る。
- **同じカメラで見る。** 解析時の画角に固定し、見える関節だけを `audit` に登録する。`markers.csv` で動作原本と移植後を別々に測る。フレームごとの位置合わせで誤差を消さない。`tracking.csv` は推定器との整合で、手で確認した位置とは別の指標。
- **足を区間で見る。** `report.json` の左右別の接地候補区間と最大変位を確認し、足首、踵、爪先の違いを見る。足首が動いても爪先を軸に回っている場合がある。体格差は骨長と靴底を変えてから再検証する。
- **数値と見た目を分けて判定する。** 単眼での重なりは奥行き、隠れた手指、関節のねじれを保証しない。側面と低速でも見る。重心、必要外力、支持配分に基づく負荷は推定値。手で床を支える区間などは足裏だけのモデルの適用外。

`audit` と `bind` を渡した場合、ソース一式から `uv run --no-sync --project tools/terpsichore python tools/terpsichore/examples/retarget_delta.py TAKE delta.json` で移植前後の位置の差を調べられる。手首なら肩の位置、上腕、前腕の投影の違いに分け、足首なら股関節、大腿、下腿に分ける。観測点からの誤差同士を引いただけではこの差は分からない。

## 確かめたこと

譜面から作る踊り（`choreograph`）は[別の頁](terpsichore-dance.md#確かめたこと)にまとめた。

参照との同期比較は、保存済みの対応点を使い、従来の試作と位置・投影角の差を全行で照合した。数値のある行の最大差は基準高を 100 とした位置で 2 × 10⁻¹⁴ 未満、角度で 7 × 10⁻¹³ 度未満。集計外の行、踏み替え候補とピーク計 11 項目のコマ番号・判定不能・幅も一致した。参照点の置き方に対する感度も同じ乱数条件で照合し、比較した 36 個の分位点の差はそれぞれの単位で 4 × 10⁻¹³ 未満。これは同じ点からの計算の再現性を示す。

別の振付の描画済み映像では、指定区間の検出、骨格の復元と移植、修正後の再推定、比較表の再計算と復元骨格の Blender 読み戻しを確認した。合成動画では識別模様で別 fps の左右の対応を、短い音で区間の切り出しを検査した。実写の別撮影での精度、実際の床反力や運動の質は未評価。

合成振付で生成、順運動学、BVH の読み戻し、観測点の統合、初期値なしの当てはめ、再計算、改変検知、Blender の保存と再抽出、別プロセスからの試写と受け渡しを検査する。テストには個別の制作素材を使わない。

既存の骨格への書き戻しは、合成の人型だけで確かめた。VRM 1.0 の合成の骨格（指 3 節、揺れもの、表情つき）で 135 コマを書き戻し、読み戻しとの差は関節の位置が最大 0.0004 mm、回転が最大 0.00004 度（Blender 5.2.4）。複製を VRM Add-on で開き、人型の割り当て・揺れもの・表情が残って VRM に書き出せることも見た。センチメートルで寝かせて物体の回転で起こした骨格（つま先なし、胸と首の間に補助の骨、向きがばらばらの骨）でも、4.5.15 と 5.2.4 で同じ結果（0.0006 mm、0.00002 度）。実際のキャラクターでは確かめていない。

足首の高さを 0.09 m と 0.14 m にした合成の投影では、復元した接地中の足首が指定した高さから 0.6 mm 以内に収まった。映像から高さは分からないので、誤った値を渡しても残差には表れない。

別途、手元の単一の制作例では、保存した前処理と補正を含めて再計算し、移植前後の数値配列がそれぞれ保存基準と一致した。BVH、関節表、再投影表も照合した。書き戻し後の確認はそのリグについてのみ。他の映像、体格、環境での一致や、実際の被写体の三次元動作との一致は未確認。

`verify` は記録された出力の整合性、`replay` は入力と再計算結果の同一性を調べる。検査に通っても `accepted` は `false` のまま。別環境で数値が変わる場合は記録した実行環境と配列ごとの相違を調べ、元の基準を上書きしない。

## 揺れの譜面用に観測点を変換する

`terpsichore sway LEDGER TRACK DIR` は [動画の演出台帳](decompile.md)と
[追跡点の JSON](../src/orpheus_catalog/schemas/terpsichore-sway-track.schema.json) を読み、
指定した 1 カットを `DIR/plan.json` に変換します。追跡点や編集点は自分で用意します。
台帳の出所、原画 NPZ の照合値、カットの連続性と点の範囲を確かめます。変換だけなら次を使います。

```sh
uv run --no-sync --project tools/terpsichore terpsichore sway projects/ledger track.json projects/converted
```

例は最初のカットが 0〜29 コマを含む場合です。`source_sha256` を `video_ledger.json` の
`source_provenance.source_sha256` に置き換えてください。

```json
{
  "schema_version": "terpsichore-sway-track/1.0",
  "source_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "shot_id": 1,
  "limit_m": 0.1,
  "observed_until": 20,
  "observations": [[0, -1, 0.04], [10, -1, -0.02], [20, -1, -0.02]],
  "pins": [[25, -1, 0.02]],
  "check": [[5, -1, 0.02], [29, -1, 0.0391]],
  "frequencies_hz": [1.00]
}
```

- `shot_id` は 1 始まり。点は `[動画全体でのコマ番号, 節番号, 変位 m]`。コマは 0 始まりで、
  節は根元の駆動が −1、根元側から毛先が 0〜7 です。カット先頭を時刻 0 とし、元の fps を分数にして
  最も近い 240 Hz の時刻に換算します。1 カットの長さは換算後 2〜14,400 刻みです。
- 画素で記録する場合は全点を `[コマ, 節, x, y, 基準点 x, 基準点 y]` にし、
  `"projection": {"axis_xy": [1, 0], "metres_per_pixel": 0.001}` のように単位方向と縮尺を指定します。
  同一コマ内の基準点からの差を換算します。奥行きやカメラ移動を推定する機能はありません。
- `observed_until` は観測に使う最後のコマを含みます。以降の点は編集点 `pins` か比較用の `check`
  に分けます。推定に 2 時刻以上必要です。比較するコマは全節を推定から外し、観測区間内なら
  同じ節の前後の点も用意します。
- 関節を確認した台帳なら `"joint": {"name": "Head", "axis_xyz": [1, 0, 0]}` で、選んだカットの
  キメの関節位置と静止位置の差を根元の編集点に加えられます。未観測の関節や同じ時刻・節の重複は拒否します。
- `wall` の移動を指定する場合、折れ点の時刻だけは [譜面の入力形式](daedalus.md#接触を考慮して譜面を推定する)
  と同じカット内の 240 Hz 単位で、終端まで指定します。

変換から再生照合まで行う場合は [mv decompile-score](decompile.md#追跡点から揺れの譜面を作る) を使います。

## 演出台帳を新しい体格に合わせる

```sh
terpsichore recast LEDGER TAKE PROFILE BODY
```

`mv decompile --marks` で作った確認済みの台帳、Daedalus の新しいモデル、
[再演用の設定](decompile.md#衣装と体格を替えて全カットを再演する)から、
`BODY/motion.npz` と `BODY/retarget.json` を作る。署名、関節名、台帳・モデル・
カメラのハッシュを検査する。入力の実行可能なレシピは読み込まない。

- 新しい静止姿勢から主要 22 関節の骨長と靴底の高さを測り、脚長比で歩幅を変える。
  `body_yaw_deg` で骨盤を中心に手足を回してから、接地点を舞台上に固定する。
  支持足は接地区間で水平位置と高さを保ち、膝と肘を二節の逆運動学で解く。
  足が届かないときは停止し、手先の到達距離の制限量は `max_wrist_clamp_mm` に残す。
- 0.3〜1.2 秒間隔のキメは、質量 `mass_kg`（1〜800 kg）と慣性モーメント
  `inertia_kg_m2`（0.01〜400 kg m²）から予備動作の深さとタイミングを決める。
  逆方向への引きとキメへの到達に、端点の速度・加速度をゼロとした五次曲線を使う。
  腕を引く間は、上腕と前腕の長さを最初のキメに合わせ、向きの変化から手首の目標を求める。
  それ以外の間隔では引きを加えない。各カットの先頭と末尾は最寄りのキーで保つ。
- `support` に左右の接地 ID、`u_ant` に引きの大きさを記録する。切り替わりで
  前のカットの接地や位相を持ち越さない。画面外から推定した足の数
  `inferred_foot_keys` と靴底の検査結果は別に扱う。元映像の隠れた動きの
  正しさや、重心運動の物理的な一意性は保証しない。

独立コマンドをまとめて実行するには `mv decompile-recast` を使う。
