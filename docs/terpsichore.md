# Terpsichore で振付を作り、動きを照合する

Terpsichore（テルプシコラー）は Orpheus のリポジトリにある独立したモーション処理ツール。Python 3.13 の別環境で動く。振付、体格、カメラ、手足の補正を入力として固定し、再計算した関節の値まで比較できる。成熟度は **実験的**。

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

`demo` は左右の踏み出し、戻し、腕の通り道と指の開閉を組んだ 8 拍の練習用振付を繰り返す。テンポの自動検出や任意の曲に合わせた振付の選択は行わない。

## Blender で編集可能な動きにする

`BLENDER_EXE` を手元の Blender 5.2 の実行ファイルに置き換える。別のバックグラウンドプロセスで空のシーンを開く。作業中のシーンは変更しない。

```sh
uv run --no-sync --project tools/terpsichore terpsichore blender projects/step/take projects/bake --executable BLENDER_EXE
uv run --no-sync --project tools/terpsichore terpsichore run projects/bake/job.json projects/readback
```

`projects/bake/actor.blend` に動作原本の中立骨格と編集可能なキーを保存する。保存後に開き直し、全コマで全ボーンの始点、終点、回転を照合する。`blender.json` の最大誤差は Blender との往復に限る。`extracted.npz` は読み戻した座標と回転で、骨格定義、接地の記録、時刻は原本から引き継ぐ。任意の既存リグへの直接の書き込みは対象外。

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

`freeze` は指定したジョブと基準出力を照合し、再計算に必要な入力だけを相対パスでまとめる。実行環境、入力、設定、数値配列、BVH と CSV のハッシュを記録する。`solve` からの再現では元動画・音源・重みがなくてもよい。検出からやり直すには別途、解析設定、元動画、同じモデル、切り抜き、ガイドも保管する。固定した一式には動作や手作業の補正が含まれるので非公開で保管する。元映像・音源・重み・個別の補正・キャラクターデータは Git や配布物に含めない。

## 誤差を切り分ける

- **同じ時刻で見る。** 先頭はフレーム 1 の 0 秒。`60000/1001` のような時刻は分数で保持する。映像の先頭、末尾、方向転換の前後で同期を確認する。可変フレームレートの素材は上流で対応表を作る。
- **同じカメラで見る。** 解析時の画角に固定し、見える関節だけを `audit` に登録する。`markers.csv` で動作原本と移植後を別々に測る。フレームごとの位置合わせで誤差を消さない。`tracking.csv` は推定器との整合で、手で確認した位置とは別の指標。
- **足を区間で見る。** `report.json` の左右別の接地候補区間と最大変位を確認し、足首、踵、爪先の違いを見る。足首が動いても爪先を軸に回っている場合がある。体格差は骨長と靴底を変えてから再検証する。
- **数値と見た目を分けて判定する。** 単眼での重なりは奥行き、隠れた手指、関節のねじれを保証しない。側面と低速でも見る。重心、必要外力、支持配分に基づく負荷は推定値。手で床を支える区間などは足裏だけのモデルの適用外。

`audit` と `bind` を渡した場合、ソース一式から `uv run --no-sync --project tools/terpsichore python tools/terpsichore/examples/retarget_delta.py TAKE delta.json` で移植前後の位置の差を調べられる。手首なら肩の位置、上腕、前腕の投影の違いに分け、足首なら股関節、大腿、下腿に分ける。観測点からの誤差同士を引いただけではこの差は分からない。

## 確かめたこと

合成振付で生成、順運動学、BVH の読み戻し、観測点の統合、初期値なしの当てはめ、再計算、改変検知、Blender の保存と再抽出、別プロセスからの試写と受け渡しを検査する。テストには個別の制作素材を使わない。

別途、手元の単一の制作例では、保存した前処理と補正を含めて再計算し、移植前後の数値配列がそれぞれ保存基準と一致した。BVH、関節表、再投影表も照合した。書き戻し後の確認はそのリグについてのみ。他の映像、体格、環境での一致や、実際の被写体の三次元動作との一致は未確認。

`verify` は記録された出力の整合性、`replay` は入力と再計算結果の同一性を調べる。検査に通っても `accepted` は `false` のまま。別環境で数値が変わる場合は記録した実行環境と配列ごとの相違を調べ、元の基準を上書きしない。
