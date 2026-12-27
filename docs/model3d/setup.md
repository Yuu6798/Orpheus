# 初期モデルと外部ツール

[model3d の目次](../model3d.md#目的別の分冊)  /  [操作の索引](../model3d.md#操作の索引)

初期生成、Blender・VRM Add-on の準備、検査の前提。

## 入出力の一覧

| 操作 | 入力 → 出力 | 内容 |
|---|---|---|
| `generate.prepare_reference` | image → prepared, metadata | 設定画（RGBA）を前景の矩形で切り出し（互換のため最後の行と列は含まない）、正方形の中央に置き、`foreground_ratio`（既定 0.85）で余白を足し、アルファを灰色 0.5 に合成した RGB の PNG にする |
| `generate.initial_model_views` | front・left・back などの絵 → mesh, record | 何枚かの視点の絵から初期モデルを作る |
| `generate.initial_model` | image → mesh, record, prepared | 前処理 → `backend`（生成器の設定）の別プロセス → OBJ を読む → 検査 → 記録。`resolution`・`density_threshold`・`seed` を渡す。**常に needs_review**。再利用しない |
| `generate.inspect_initial_model` | mesh → report | 頂点・三角形・有限・bounds・連結成分・閉じているか・巻き方・頂点色・実寸の校正。[独立照合の条件](verification.md#実素材による独立照合の確認2026-11-27)を参照。 |
| `scene.gather` | キャラごとの .blend（名前は自由） [, stage] → blend, report | 何人ものキャラを 1 つの場面に集める（[何人も同じ場面に置く](#何人も同じ場面に置くscenegather)） |
| `model.export_glb` | blend → glb, report | キャラや物を、骨・動き・表情の形ごと GLB（glTF 2.0）に書き出し、読み直して元の形と比べる（[GLB に書き出す](#glb-に書き出すmodelexport_glb)） |

## 設定画から初期モデルを生成する

設定画（RGBA 1 枚）から初期モデルを作る工程。2026-11-03 の検証（ユーザーの環境、CPU。Drive の検証記録と再現 zip）で、固定した
公開 TripoSR（MIT）のネットワークと重みを使い、**前処理・ジョブの入出力・密度場からメッシュへの処理の再構成・元の実装との比較・
記録を自作**した構成に実行上の裏付けが得られた。前処理は実設定画 1 件と合成 6 件で原本の関数と画素単位で一致し、形状は元の抽出と
座標・向き付き三角形・RGBA が許容差 0 で一致した（記録の値）。この repo に入れたのはその自作の部分で、ニューラルネットと重みは入れない。
合成 6 件の記録（sha256）は `tools/model3d/tests/data/prepare_reference_cases.json` に取り込み、移植した前処理をテストで照合している。

```
設定画 (RGBA) → generate.prepare_reference（自作）→ 生成器（別プロセス。backends/）→ OBJ → generate.initial_model が検査して記録
```

- **入力**: RGBA の設定画 1 枚、`foreground_ratio`、生成器の設定（`backend`: `tool`・`version`・`argv`・`outputs.obj`、任意で
  `license`・`weights`・`kind`）、`density_threshold`（既定 25.0）、`resolution`（既定 128）、`seed`。
- **出力**: 頂点色付きの mesh（JSON）と OBJ（生成器が書けば GLB も）、入力と前処理済み PNG の sha256、前処理の条件、幾何と構造の検査、
  生成器の素性（版・重みの sha256・ライセンス・実行ファイルの sha256・argv・終了コード・秒）、`model3d-initial-model/0.1` の記録。
- **採用の条件**: 生成が終わっただけでは採用しない。工程は常に `needs_review` で、正面・側面・背面を人が見てから、分離・形状修正・
  リトポロジーへ渡す（`model3d accept` は run 全体の判定）。
- **座標**: 生成器の正規化した空間のまま（実寸は未校正。`checks.scale_calibrated` が false）。preset の身長に合わせる換算は
  `mesh.transform` で別工程として行う。
- **生成器は別プロセスの交換可能な部品**: TripoSR は単一視点。何枚かの視点から作る生成器は、次の節の `generate.initial_model_views` から同じ設定の
  形（`kind: multi_view`）で呼ぶ。InstantMesh の既定カメラ（6 視点・仰角 ±）に直交三面図をそのまま差し替えられるとは判定しない。
- **環境**: TripoSR の環境（Python 3.12・torch CPU・trimesh・torchmcubes MPL-2.0・重み約 1.68 GB）は別の仮想環境に作る。手順と固定した
  版・sha256 は `tools/model3d/backends/README.md`。この環境（CI）では代役の生成器だけが動き、本物の生成器は**未検証**。

```sh
uv run model3d generate prepare 設定画.png prepared.png            # 前処理だけ（人が見る）
uv run model3d generate inspect initial_model.obj --out report.json  # 生成物の検査だけ
uv run model3d mesh compare a.obj b.obj                            # 頂点番号と面の列挙順の違いを除いて同じか
uv run model3d mesh parts parts.npz --normals normals.npz          # 部品ごとの npz の一覧と法線の確かめ（見つけたことがあれば終了コード 1）
uv run model3d frames compare 左のフォルダ 右のフォルダ --view view.png  # 2 つのコマの並びの画素の違い（--max-differing-pixels 0 などで合否）
```

実証したのは正面 1 枚で、背面・側面は入力から拘束していない。記録の生成物は顔・指・衣装の模様が粗く、連結成分が複数で閉じていない
（記録の値）。リグ・ウェイト・表情・衣装物理は無い。

### 何枚かの視点から作る（`generate.initial_model_views`）

正面・横・背面のように、水平に回しただけの同じ姿勢の絵（背景が透明の RGBA）を 2 枚以上渡し、`kind: multi_view` の生成器に作らせる。

```json
{"id": "initial", "operation": "generate.initial_model_views",
 "inputs": {"front": "$inputs.front", "left": "$inputs.left", "back": "$inputs.back"},
 "parameters": {"backend": "multi_view.json", "resolution": 128}, "outputs": {"mesh": "initial.json", "record": "initial_record.json"}}
```

- **視点の向き**は入力の名前で決まる: `front` 0°・`left` 90°（**キャラの左**の側から見た絵）・`back` 180°・`right` 270°。ほかの名前は `azimuths` に度で書く。正面は必須。
- **手前の処理**: 前景の高さをそろえ、同じ大きさの正方形の真ん中に置く。`views/views.json` に向きと絵のパスを書き、`{views}` で生成器に渡す
  （ほかの置き換えは `{out_dir}`・`{resolution}`・`{threshold}`・`{seed}`・`{work}`）。
- **照合**: 向かい合う絵（正面と背面、左と右）は、片方を裏返して輪郭の重なりを測る。できた形は、同じ向きから正射影で見た輪郭を入力と重ねる。`min_overlap`（既定 0.85）より低ければ要確認に書き、
  裏返した方が合うときは「左右か向きの取り違え」と書く。左右の対称な絵どうしの取り違えは、輪郭では分からない。遠近の付いた絵では一致が下がる。
- 生成器の座標が上 +Z・正面 -Y でないときは、設定に `"axes": {"up": "+Y", "forward": "+Z"}` のように書く。
- 記録は `model3d-initial-model-views/0.1`（視点ごとの入力と前処理の sha256・生成器の素性・照合の数値）。常に `needs_review`。

生成器は `tools/model3d/backends/` の 2 つ（設定の例は `multi_view_example.json`）:

| script | 中身 | 確かめた範囲 |
|---|---|---|
| `visual_hull_initial_model.py` | 学習モデルを使わず、輪郭の外を升目から削る。重みもダウンロードも要らない | 合成の箱の人（左右と前後で形の違うもの）で、4 視点の輪郭の一致 0.93〜0.98（升目 96）。閉じた面。**輪郭に出ないへこみは作れず**、体積は本当の約 1.2 倍になった |
| `hunyuan3d_mv_initial_model.py` | 利用者が用意した Hunyuan3D-2mv を呼ぶ口。同意の印（`--license-accepted`）と重みの sha256 が合わなければ何も読み込まない | **偽物の hy3dgen だけ**。本物の推論・座標の向き・左右の約束は未検証 |

実際の設定画では、どちらも確かめていない。

## 検査と判断基準（設計 §10 のうち実装したもの）

| 検査 | 実装 |
|---|---|
| 構造 | `check.structure`: 必須骨・循環・非有限値・ウェイトの正規化。mesh 入力ありの場合は頂点数・topology との整合も必須。rig だけの検査ではメッシュとの対応を保証しない |
| 衝突 | `check.penetration` / `collision.push_out`: 貫通の数と深さ。許容値超過は `needs_review` か `failed` で、未解決のまま成功にしない |
| 連続性 | `check.continuity`: 急跳び。点の列は外部（Blender や姿勢の推定）が書く |
| ちらつき | `check.jitter`: 布などの頂点が前後のコマの中間からずれる量（骨から見た座標）。Blender で読む |
| 体の太さ | `check.body_size`: 腕・脚の直径と胴の幅・厚み（初期姿勢）。測るだけで合否は出さない。Blender で読む |
| ねじれ | `check.twist`: 骨の軸のまわりのねじれの角（コマごと）。`max_twist_deg` を渡したときだけ合否。Blender で読む |
| 再実行 | 同じ資産・設定・環境なら同じ key で再利用され、違えば再実行される（RunRecord で比べる） |
| 作業量 | `model3d edit` で手修正の内容・回数・時間を残す |
| 外見・動作・書き出し（再読み込み） | 外見の採否は人（`accept`）。合成の OBJ の形状・頂点色の読み戻しは確認済み。骨・材質・アニメの往復は未実装。別試作の採用区間は 147 フレーム／30 fps（4.9 秒）で、30 秒の動作検査は未実施 |

数値のしきい値は基準ケースで校正してから別メッシュに使う。点の検査の結果を全表面の無貫通へ広げない。

## Blender・生成器・リギング・REA

- **Blender**（`model3d blender observe --blender EXE --blend FILE --out obs.json`）: `blender_adapter/observe.py` を Blender の中で動かし、
  オブジェクト・骨・ウェイトの要約・modifier・シェイプキーを Observation3D に書く。`model3d blender script` で任意のスクリプトを呼ぶ。
  観測の `space` は `rest` のみ。骨は armature-local の rest 座標、`matrix_world` は現在の object-local→world 変換として意味を分けて記録する。
  world／pose の骨座標や動作フレームは評価しない。
  起動では、次の 2 つを渡す。
  - `--factory-startup`: 利用者の設定・アドオン・起動用 .blend を読まず、PC ごとの差を結果に入れない。
  - `--python-exit-code 1`: `--python` より前に置く。

  起動の argv・版の記録・観測の整形は、代役のプロセスでテストした。
  アドオン（VRM Add-on など）が要るときは `--addon` と `--extensions`（下の「Blender 5.2 と VRM Add-on」）。

  2026-11-06 に、Windows の Blender 4.5.15 で次を確かめた（実測）。
  - スクリプトの実行（終了コード 0）、例外での終了コード 1、UTF-8 のログ（日本語も）、版の記録。
  - 既定のシーン（Camera・Cube・Light）の観測。
  - Blender の Python は環境変数を見ない（ignore_environment）。Windows でも UTF-8 モードで動く。

  2026-11-06 時点では、骨やウェイトのあるキャラの観測は未確認だった。後述の 2026-11-16 の実 VRM の観測では、131 骨を含む 242 件を契約に通している。確認範囲は各日付の記録を読む。
  Windows で `model3d` の CLI の出力をファイルへ回すと、cp932 で書かれる（別件）。
- **生成器・リギング**（`external.run`）: 設定 JSON（`docs/adapters.md` と同じ約束。`tool`・`version`・`argv`、任意で `license`・`weights`）。
  **設定の argv はローカルで実行するプログラム**なので、recipe が参照する設定は自分で中身を確かめたものだけを使う（シェルは通さず、
  実行ファイルは存在する絶対パスに限る）。Hunyuan3D-2mv・TRELLIS.2・SkinTokens などの候補は、この接続口で別プロセスとして呼ぶ想定。
  本体はこのリポジトリに入れない。timeout で止めたときも、そこまでの出力は `external.log` に残る。
- **REA**（`model3d rea report analysis_report.json out.json` / `model3d rea summary summary.json out.json` /
  `model3d rea pyc evidence-summary.json out.json`）: REA 6.4.0（commit `a56f7bb6…`）の解析報告と実験の集計、6.8 系の
  parsePythonPyc の根拠（TripoSR の 8 ファイル・84 code object の記号と位置）を、工程の `evidence`（observed / inferred / unknown /
  unavailable）に写す。pyc の根拠は、REA が確かめた記号（rea）と人が原本を読んだ契約（oss）を分けて写す。
  coverage が unknown のグラフは unknown のまま。集計に比較の結果（`final_all_pass` か `passed`/`total`）が無いツールの比較は
  unknown にし、観測にしない。REA の JS/TS 意味解析と 6.8 系 Python code object の構造解析は区別する。3D 専用の provider は無く、
  この CLI は保存済みの解析結果を変換する入口であり、REA 本体の解析実行や制作工程の自動回復は行わない。
- 2026-11-03 の再構成の実験一式（Blockbench の原本・再構成コード・REA の生出力）は**リポジトリに入れない**。Blockbench 由来の部分が
  GPL-3.0-or-later で、このリポジトリの LICENSE（PolyForm Strict License 1.0.0）での配布と両立しないため。JSCAD（MIT）の原本出力の合成部品だけをテストに取り込んだ。

## 何人も同じ場面に置く（`scene.gather`）

```json
{"operation": "scene.gather", "inputs": {"stage": "$inputs.stage", "first": "$steps.a.blend", "second": "$steps.b.blend"},
 "parameters": {"characters": [
   {"input": "first", "name": "左の人", "location": [-0.6, 0, 0]},
   {"input": "second", "name": "右の人", "location": [0.6, 0, 0], "turn_deg": 180}]},
 "outputs": {"blend": "scene.blend", "report": "scene.json"}}
```

- キャラごとの .blend は、動きを付けた後の物でよい（`motion.retarget`・`vrm.apply_motion`・`vrm.bake_springs` の出力）。1 人ずつ仕上げてから集める。
- `stage` があればそれを土台にし、光・カメラ・床はそこから取る。無ければ最初のキャラの .blend が土台になる。取り込む側の光やカメラは持ち込まない。
- アーマチュアの名前は `name` に、ほかの物は `name:元の名前` になる。後の工程（`motion.*`・`vrm.*`・`check.*`・`cloth.*` の `armature`、
  [`check.contacts`](motion.md#面どうしの突き抜けを調べるcheckcontacts)）で 1 人ずつ選べる。
- 置き場所は、いちばん上の物の親にした空の物（`name:place`）で決める。骨とアーマチュアの物体に付いた動きのキーは変えない。
  元の .blend でアーマチュアに親が付いていても、親ごとの位置・高さ・向きを保つ（その人だけの親は一緒に取り込む。ほかの物も付いた親からは、今の位置を
  保って付け替える。その親が動く・骨に付いているときは止める）。
- 保存する前に、取り込む前と後のアーマチュアの世界の行列を、その人の最初と最後のコマで比べ、動いた量が指定と違えば止める。報告の `location`・`turn_deg`・
  `scale` は**測った値**（指定は `requested`、アーマチュアの世界の位置は `armature_at`）。
- 置き場所の指定と報告は m。1 Blender 単位が 1 m でない場面（cm の場面など）でも、その場面の単位に直して置く。単位が土台と違う .blend は混ぜずに止まる。
- fps が違うキャラは混ぜずに止まる（`plan.retime` などでそろえる）。コマの範囲は全員の範囲を合わせたもの。
- `scale` を 1 以外にすると、m で測る検査（`check.animation` など）は止まる。大きさは先に `mesh.transform` などで直す。

合成の人型 2 人（同じ .blend を 2 回）で、Blender 4.5.15 と 5.2.4 LTS の両方を通した。合成の VRM 1.0（人型の骨 54 本・表情 5 つ・
揺れもの 2 本と当たり 1 つ。Blender 5.2.4 と VRM Add-on 4.10.5）を 2 人にしたときは、人型の割り当て・表情の結び先・当たりが 1 人ずつの物に付いたまま残り、
`vrm.bake_springs` を `armature` で 1 人ずつ焼いた結果も、1 人だけの .blend で焼いたものと骨の行列の差が 0.006 mm 以下だった（向きを 180° 変えた人も同じ）。
実際のキャラ 2 人の踊りではまだ確かめていない。

描く工程は、`render.stage` の `armature` と `hips_bone` で、カメラが追う人を選ぶ（省くと最初の 1 人）。`look.toon`・`look.lit` は、1 人ずつ集める前に当てるか、`meshes` に全員のメッシュを挙げる。

## GLB に書き出す（`model.export_glb`）

.blend のキャラや物を、ゲームエンジンやブラウザーで読める GLB にする。VRM として渡すなら `vrm.export` を使う（VRM の設定は GLB に入らない）。

```json
{"id": "glb", "operation": "model.export_glb", "inputs": {"blend": "$steps.dance.blend"},
 "parameters": {"armatures": ["L"], "frames": [1, 240], "tolerance_mm": 1}, "outputs": {"glb": "hero.glb", "report": "glb.json"}}
```

- `armatures`（骨の物の名前）: その骨で動くメッシュを一緒に書く。`objects` で書く物を名指しできる。どちらも省くと、レンダーに出る全部のメッシュと全部の骨。
- 動きは、1 コマごとの値にして 1 つのアニメーションにまとめる（拘束・ドライバーの結果も入る）。`frames` で範囲、`animation: false` で形だけ。表情の形は `morphs: false` で外せる。
- 書いた GLB を空のファイルに読み直し、`samples`（既定 3。0 で比べない）コマで、頂点（メッシュごとに 4,000 点まで）の位置を元と比べる。最大の差が `tolerance_mm`（既定 1）を超えれば要確認。
- 報告には、GLB の中身（骨・重み・形・アニメーションの数と秒）、5 本以上の骨が付く頂点の数（GLB は重い 4 本だけ）、見た目の移らない材質（出力に Principled BSDF が直接つながっていないもの。セル調の塗りなど）、当てていないモディファイアを書く。
- 布の追従・押し出し・輪郭線のような、コマごとに形を作るモディファイアの結果は入らない（GLB の骨と形状キーでは表せない）。`apply_modifiers: true` は、動かないモディファイア（鏡像・細分）を当てる指定で、形状キーのあるメッシュとは一緒に使えない。

**確かめたこと**（2026-12-23、合成の素材だけ）: 骨 62 本・形状キー 5 個・40 コマの人型を Blender 5.2.4 で往復して最大 0.0006 mm、2 人の場面から 1 人・途中の 16 コマだけを選んで 0.0008 mm、骨 5 本の人型を 4.5.15 で 0.0003 mm。裾の追従のモディファイアが付いた物では 205 mm の差を見つけて要確認になった。ほかのアプリでの読み込みは確かめていない。

## Blender 5.2 と VRM Add-on

2026-11-16 に、ユウが 3D の道筋の基準を **VRM と Blender 5.2** に決めた（これまでの制作で、VRM と Blender 5.2 で作った 2 作目の
VRM のダンスの成果物がいちばんよかったため）。キャラは VRM（人型の骨の割り当て・MToon の材質・揺れもの）で持ち、Blender 5.2 と
VRM Add-on で動かす。今ある Blender の工程は 4.5.15 で確かめたもので、5.2 で確かめたものは下に書いたものだけ。

**アドオンを有効にして起動する**:
- CLI は `model3d blender observe|script` の `--addon MODULE`（くり返し可）と `--extensions DIR`。
- 工程は `blender.run_script` の `addons`（モジュール名の並び）と `blender_extensions`（recipe からの相対パスも可。
  `model3d run --tool blender_extensions=DIR` でも渡せる）。
- 利用者の設定は読まない（`--factory-startup` のまま）。.blend を読む前に、前置き（`--python-expr`）で挙げたアドオンだけを有効にする。
  有効にならなければ、.blend を読む前に終了コード 1 で止まり、工程は失敗する。
- 拡張機能（Blender 4.2 以降）のモジュール名は `bl_ext.<リポジトリ>.<id>`。手元のフォルダに入れた VRM Add-on は `bl_ext.user_default.vrm`
  （`<フォルダ>/user_default/vrm/`）。フォルダは環境変数 `BLENDER_USER_EXTENSIONS` で Blender に渡す。
- 記録（工程の観測と CLI の出力）に、アドオンのモジュール名・版・ライセンス（拡張機能の `blender_manifest.toml` から読む）と、
  拡張機能のフォルダが残る。

**確かめたこと**（Windows の Blender 5.2.4 LTS と VRM Add-on 4.10.5、2026-11-16。実測）:
- 前置きで VRM Add-on が有効になり、VRM のキャラの .blend（骨 131 本）で人型の骨の割り当て（`vrm_addon_extension.vrm1.humanoid`）が
  読めた。同じ .blend の観測（`model3d blender observe`。骨とウェイトのあるキャラを本物の Blender で観測したのは初めて）は 242 件の事実で、
  Observation3D の契約に通った。
- 無いアドオンを挙げると、.blend を読む前に終了コード 1 で止まった。
- 利用者の設定のファイル（userpref.blend）は書かれなかった。拡張機能のフォルダには、Blender が `.cache/compat.dat` を書く。
  共有の設定のフォルダを指さず、写しを指す。
- Blender の起動引数 `--addons` でも有効にはなるが、利用者の設定の一覧に載らないので、VRM Add-on の読み込みの後の処理が
  「No add-on preferences for bl_ext.user_default.vrm」のエラーを出した。前置きで有効にするのはそのため。
- `motion.retarget` を、2 作目の VRM のダンスと同じ入力（720 コマ・骨 131 本。骨の名前を Mixamo 式に付け替えた作業コピー）と
  同じ設定で、Blender 5.2.4 で回した。Blender 4.5.15 で作った採用版と、pose の npz の骨の行列（全コマ・全部の骨）と基本の姿勢
  （rest・tail）はバイト単位で同じ、直したコマ（27）と検査の要約も同じだった。world と frames は値が同じで型だけが違う
  （5.2.4 では float32 と int64。4.5.15 では float64 と int32。Blender に入っている numpy の版の違い）。アドオンは要らない。
  かかった時間は約 9 分（同時に別の検査を回していたので、4.5.15 と速さは比べていない）。

**版の違い**（Blender 5.2.4 で確かめた）:
- EEVEE の名前は `BLENDER_EEVEE`（4.2〜4.5 は `BLENDER_EEVEE_NEXT`。5.2.4 で `BLENDER_EEVEE_NEXT` を入れると TypeError）。
- 合成は `scene.compositing_node_group`（`scene.node_tree` は無い）。
- アクションの F カーブは層（`layers` → `strips` → `channelbags`）からだけ読める（`Action.fcurves` は無い）。
- `render.stage` は、4.5 と 5.x のどちらでも描ける（EEVEE の名前と合成の API の違いは工程が吸収する）。ただし同じ .blend でも、床の反射などで
  絵は変わる（[版による絵の差](stage.md#blender-の版エンジン書き出し)）。1 つの作品の中では版を替えない。
  5.2 で舞台ごと描くときは `render.show`（[演出版を 1 回で描く](show.md#演出版を-1-回で描くrendershow)）、要素別に描くときは簡易描画の `render.passes`（[要素別に描く](passes.md#要素別に描く)）を使う（どちらも 5.2.4 で確かめた）。

短尺の VRM ダンス制作では、`motion.retarget`・`motion.ground_feet`・`motion.push_hands`・`motion.twist_split` に 4.5.15 を使い、
`vrm.apply_motion` と `vrm.bake_springs` は VRM Add-on 用の拡張機能フォルダを渡して 5.2.4 で実行した。段ごとに実行ファイルを指定できるので、
前半で作った .blend を後半に渡せる。版を変える場合は、各工程の実行記録と下見で確認する。

**ライセンス**: VRM Add-on 4.10.5 のライセンス表記は MIT と GPL-3.0-or-later の両方（`blender_manifest.toml`）。model3d は外の道具として
Blender の中で呼ぶだけで、アドオンのコードは写さない（このリポジトリは PolyForm Strict License 1.0.0）。アドオン本体もリポジトリに入れない。
