# レシピの準備と実行

[model3d の目次](../model3d.md#目的別の分冊)  /  [操作の索引](../model3d.md#操作の索引)

入力の形式、部位名、実行計画、再実行と採否。

## 3D キャラクターを作る（`workflow.character_3d`）

設定画から形を自分のコードで書き下ろす場合は、[別のレシピ](../recipes/sheet-to-model.md)（`workflow.sheet_to_model`）を使う。ここでは、絵から形を作る生成器か、すでにあるモデルから始める。

設定画から始める場合と、すでにあるモデルを直す場合では最初の工程が異なる。どちらも、用途、素材、キャラクター固有の preset を用意する。最初は [合成素材のデモ](../model3d.md#5-分で試す合成素材) で、入力と実行記録の関係を確認できる。

1. **入力を決める。** 設定画なら [初期モデルの生成](setup.md#設定画から初期モデルを生成する) で前処理と候補の検査を行う。生成するプログラム、外部通信、候補の採否は人が確認する。付属デモは生成器の代役を使う。既存モデルなら生成は省き、[メッシュ](mesh.md) や [VRM](vrm.md) の該当箇所から始める。
2. **部位と骨を対応付ける。** [役割の語彙](guide.md#役割の語彙) を基に対応表を作り、`model3d semantic check` でモデルの版を確かめる。面領域は `model3d semantic preview` の結果を見てから `model3d semantic confirm` で確認済みにする。
3. **レシピを確認して実行する。** [実行計画](guide.md#実行前に工程を確認するmodel3d-plan) で操作の順序や外部プログラムを調べ、[レシピと実行](guide.md#レシピと実行) に沿って入力のハッシュと設定を用意する。次の例はローカルの合成素材だけで試せる。

   ```sh
   uv run model3d demo projects/model3d-demo
   uv run model3d plan projects/model3d-demo/recipe.json
   uv run model3d run projects/model3d-demo/recipe.json
   ```

4. **修正前後を比べる。** [体形](shape.md)、[表情](expression.md)、[目と視線](eyes.md) など直す部位を選び、同じ条件で測り直す。[動きの検品](motion.md) で見つけたコマは映像でも確認する。対応が未確認のときや `needs_review` の結果は、そのまま採用しない。
5. **描画して渡す。** [舞台](stage.md) か [要素別の描画](passes.md) で必要な絵を作る。動画は必要に応じて `mv inspect check` で検品し、区間ごとに描いた場合は `mv deliver join` でまとめる。[受け渡し](finish.md) では採用した出力と実行記録を揃える。作品への採用は、機械検査の結果と別に人が判断する。

## 外部処理の入出力

| 操作 | 入力 → 出力 | 内容 |
|---|---|---|
| `external.run` | 任意 → 任意 | 設定 JSON の argv で別プロセスを呼ぶ（`{入力名}`・`{出力名}`・`{work}`）。版・ライセンス・重み・実行ファイルの sha256 を記録。シェルは使わない。任意の `review_note`（空でない文字列）は `unresolved` に残して `needs_review` にする。再利用しない |
| `blender.run_script` | 任意 → 任意 | `blender --background --factory-startup [blend] --python script -- args…`（利用者の設定・アドオンが要るときだけ `factory_startup: false`）。再利用しない。実 Blender 5.2.4 で実素材に対する recipe の成功・失敗を確認済み（2026-11-27） |

## 設計と記録の範囲

- **再現性**: 内部のメッシュ演算は同じ入力・設定・コード版で同じ数値結果を出す。外部 worker は入力・版・出力を記録して比較する。
  Blender や動画の全バイト一致、環境をまたぐ全画素一致までは保証しない。制作工程から LLM やネットワークは呼ばない。
- **採点しない**: 検査は構造と数値（`pass`）。見た目の採否は人の判定（`model3d accept`）で、RunRecord の `adopted` に別に残る。
- **検査は開発原則の例外**: AGENTS.md の「生成物の開発中は検査を足さない」に対し、このツールは `mv gate` と同じ例外（2026-11-03 ユーザー承認）。設計が実装単位に `validation` を含み §10 で検査を求めるため。単独の検査（`generate inspect`・`mesh compare`・`mesh parts`・`frames compare`・`check`）も構造と数値の報告だけで、採否は決めない。
- **固有の値を持たない**: 部品番号（`part_3`）や特定サービスの骨名（`mixamorig:Hips`）は preset で役割（`garment.sash.front`・`hips`）に
  対応付け、共通処理は役割だけを参照する。実キャラの preset・素材・動画・重み・鍵は Git に入れない。
- **推定を実測扱いしない**: 入力の sha256 が宣言と違えば実行しない。役割の対応表が無い・未確認、観測不足は `unresolved` に残して
  `needs_review` にし、成功扱いにしない。未実施の検査は合格ではない。
- **設定形式**: データ契約（下記）は `tools/model3d/src/model3d/schemas/`（`contracts/` の外）で版を管理する。操作の実制作確認とは別に、`contracts/` への昇格はユーザー承認が要る。
- 合成素材（`model3d demo`）と JSCAD の原本出力との照合に加え、非公開の既存制作 worker を
  `model3d dance-recipe` で接続する。[実素材の再構築・描画と検証範囲](../model3d-dance.md)を参照。
  汎用 Blender 観測・本物の生成器・別メッシュへのリギングは、それぞれ別の検証範囲として扱う。

設計の元は 2026-11-03 の設計たたき台 v0.3（ユーザーのクラウド）。その後の v0.5 とも照合し、別試作の実績とこの実装の実績を分けている
（[実行確認と残作業](../model3d-review.md)）。実装単位は `core`・`ops`・`adapters`・`blender_adapter`・`rea_bridge`・
`presets`・`validation`（`checks.py`）。M0〜M1 の土台（資産一覧・SemanticMap・レシピ実行器・検査・記録）は初期監査時の位置づけである。
その後、VRM・動作・布・描画・確認の部品を実制作から持ち帰った。現在の実装と実素材の確認範囲は各操作の節と成熟度の記録を正とする。
当初の M3（30 秒の検査・観測接続・候補比較・再開）や、任意の別メッシュへの適用が一括で完了したとは扱わない。

## データ契約（`model3d validate KIND FILE`）

| 契約（`schema_version`） | 中身 |
|---|---|
| AssetManifest `model3d-asset-manifest/0.1` | 入力の参照と sha256・大きさ・種類、部品 ID、メッシュの頂点構成のハッシュ（`topology_sha256`）と形のハッシュ、単位、軸、変換行列、資産の版 |
| SemanticMap `model3d-semantic-map/0.1` | 部品 → 役割、骨 → 役割（親・レスト行列）、面領域 → 役割（面番号を部品の名前と頂点構成のハッシュに結び付ける。別の部品や構成の違うメッシュには当てない）、根拠（preset / user / inferred）、確認状態（confirmed / unconfirmed / rejected）、未対応と必須の欠落、履歴 |
| CorrespondenceMap `model3d-correspondence/0.1` | 転送元と転送先の版と頂点構成、対応点（面と重心座標）、距離と曖昧さ、未対応の役割。空間的に近いだけの対応は作らない（`mesh.correspond` で作り、`mesh.transfer` で値を移す） |
| RecipeGraph `model3d-recipe/0.1` | 入力（パスと任意の sha256）、工程（操作・入力の参照・パラメーター・出力・依存・前提・座標系・適用する役割・面領域の選択 `select`・根拠） |
| Observation3D `rea-3d-observation/0.1` | 観測対象、取得方法、座標系、事実（facts）、出自（evidence: observed / inferred / unknown / unavailable）、範囲（coverage）、限界と未解決。推定値は facts に混ぜない |
| RunRecord `model3d-run/0.1` | 入力・設定・環境（Python・numpy・コードの指紋・道具）、工程ごとの状態・key・生成物の sha256・観測・未解決・再利用元、候補、人の判定、手修正、警告 |
| mesh `model3d-mesh/0.1` | 頂点・面（多角形）・頂点ごとの uv・面の集合 parts・頂点の selection・単位・軸。OBJ と相互変換（`model3d mesh convert`）。面積・体積・衝突のための三角形化は、凸な面は扇形、凹んだ四角形は凹んだ頂点を通る対角線、凹んだ n 角形は耳切り |
| rig `model3d-rig/0.1` | 骨（名前・親・head/tail・レスト行列）と頂点ウェイト（骨ごとの [頂点番号, 重み]）。weights.topology_sha256 は任意だが、メッシュとの整合検査・結合時のウェイト移し替えでは必須 |
| preset `model3d-preset/0.1` | キャラごとの対応表と値（`tools/model3d/presets/README.md`） |
| stage track `model3d-stage-track/0.1` | `render.stage` と `render.passes` が描くコマの並び（書き出す T と動きのコマ f。f は小数でもよく、前後のコマの間の時刻を描く）と、コマごとのカメラ（位置・狙う点・レンズ）・舞台の模様・壁・輪郭光・光の柱・塗りの共有グループの値 |
| frames `model3d-frames/0.1` | 描いたコマのフォルダとファイル（T・f・sha256・大きさ）、fps・解像度、描いていない T |
| stage plan `model3d-stage-plan/0.1` | `plan.stage` の段取り表: 時刻の印（秒か拍）と色の名前、カメラ（区間ごとの方位・距離・高さ・レンズ・狙う点と動き、寄りと揺れ、骨の通り道のならし方）、舞台の模様の区間、光（色・強さ・拍と印の信号・落とす区間・光ごとの係数） |
| light keys `model3d-light-keys/0.1` | 曲の音の帯ごとの強さ（low・mid・high。コマごとに 0〜1）と拍の格子（period・k0_time）、fps とコマの数。`plan.light_keys` が曲の音から作る |
| light plan `model3d-light-plan/0.1` | `plan.lights` の光の段取り表: 値の名前と既定の値、区間ごとの区間の中の名前（let）と上書き（set）と閃光、色や位置の名前、時刻の印、拍の hit の減り方。値は数・3 つの並び・小さな式（[光の台本](camera.md#光の台本planlights)） |
| light track `model3d-light-track/0.1` | `plan.lights` が書く、コマごとの光の値（名前 → 数か 3 つの並び）と区間の番号、fps と拍の格子。閃光の強さと色・暗転で掛ける割合（flash・flash_color・fade）はどのトラックにもある |
| bone path `model3d-bone-path/0.1` | 動きのコマごとの骨の付け根の位置（世界の座標、m）、シーンの scale_length、アーマチュアの名前 |
| passes `model3d-passes/0.1` | `render.passes` が要素ごとに描いたコマのフォルダとファイル（T・f・sha256・大きさ）、要素ごとの形式と透け、fps・解像度、描いていない T |
| cameras `model3d-cameras/0.1` | 要素別の描画のコマごとのカメラ（世界の行列・焦点距離と主点の画素・レンズ・ずらし）と踊り手の点・距離、画面の大きさ。`render.passes` の出力で、入力にも渡せる |
| handoff `model3d-handoff/0.1` | Orpheus へ渡す成果物 1 つの控え（run・レシピ・成果物の sha256） |
| initial model `model3d-initial-model/0.1` | 設定画から生成した初期モデルの記録: 入力のハッシュ、前処理の条件、生成器の素性（版・重みの sha256・ライセンス・実行ファイルの sha256）、パラメーター、生成物のハッシュ、幾何と構造の検査。review は常に needs_review |

未知の鍵は拒否し、`x_` で始まる鍵はどの階層でも許す（記録には残る）。

## 役割の語彙

`tools/model3d/src/model3d/semantic.py` の `PART_ROLES`（`body.leg.upper.L`、`hair.front`、`garment.sash.front`、`collider.leg.upper.L` など）と
`BONE_ROLES`（`hips`、`spine`、`leg.upper.L`、`cuff.L`、`sash.1` など）。左右は `.L` / `.R`。語彙に無いものは `x.` で始めれば通る。
Mixamo 風の `mixamorig:Hips` は接頭辞を外して `Hips` とも照合する。
- 指の骨は `finger.<指>.<節>.<左右>`（指は thumb・index・middle・ring・pinky、節は付け根から 1・2・3、4 は先の位置だけを持つ骨。例 `finger.index.1.L`）。つま先の先は `toe.tip.L` / `toe.tip.R`。
- `MIXAMO_ROLES` は、Mixamo の標準の骨の名前（接頭辞を外したもの）から骨の役割への対応表（指とつま先の先を含む、65 本）。
  - `semantic.mixamo_bones(prefix)` は、それに接頭辞を付けた表を返す。preset の `bones` の元に使う。
  - `motion.retarget` が要る骨（`REQUIRED_BONES`）と、あれば使う骨（`OPTIONAL_BONES`。指の 1〜3 節とつま先）は、どれもこの表にある（テストで確かめる）。

```sh
uv run model3d semantic build preset.json semantic_map.json --asset-id ASSET --parts part_1,part_2 --rig rig.json
uv run model3d semantic confirm semantic_map.json --kind parts --key part_1 --state confirmed --by NAME
```

未対応（`unmapped`）と必須の欠落（`required_missing`）は出力に残る。確認していない対応がある run には警告が付く。

### 面領域（部位分けの無いメッシュの役割）

生成器の出力のように部位分けの無いメッシュは、面領域で役割を面に結び付ける。

```sh
uv run model3d semantic components mesh.obj --out components.json --obj components.obj   # 連結成分の一覧と、成分ごとの g を付けた OBJ
uv run model3d semantic add-region semantic_map.json mesh.obj --key body --role body --component 0 --basis inferred --by NAME
uv run model3d semantic check semantic_map.json mesh.obj                     # このメッシュ版に当たるか（bound / other / stale / invalid）
uv run model3d semantic preview semantic_map.json mesh.obj preview.obj       # 面領域ごとの g と ~unassigned を付けた OBJ
uv run model3d semantic confirm semantic_map.json --kind regions --key body --state confirmed --by NAME
uv run model3d semantic remap semantic_map.json weld/vertex_mapping.json semantic_map_welded.json --by NAME
```

- 面の選び方は、連結成分（`--component`。番号は `semantic components` の `component`）、面番号の JSON（`--faces`。Blender で選んだ面など）、
  メッシュの面集合（`--mesh-part`。OBJ の `g`）、重心が入る軸に沿った箱（`--box`。ほかの選び方と併用すると、その中で箱に入る面だけ）。
  選び方とメッシュの sha256 は `history` に残る。成分の一覧には面・頂点の数、面積、bounds、面積で重みを付けた重心、閉じているか、
  頂点色の平均が入る（役割を人が決める材料で、役割の推定ではない）。
- 面領域は、追加したメッシュの名前（`part`。model3d-mesh の `name`。OBJ は model3d が書いた見出しの名前か、無ければファイル名）と
  頂点構成（`topology_sha256`）の両方に結び付き、状態は `unconfirmed`。名前の無いメッシュには作れない。`--basis` は人が選んだら `user`、
  成分の大きさなどから選んだ候補なら `inferred`。人が `preview` の OBJ を見てから `confirm` する。色・形・骨からの自動の部位分割はしない。
- 名前の違うメッシュには、頂点構成が同じでも当てない（左右に写した袖など。`check` は `other` と報告し、`select` の工程は止まる）。
  同じ形の部品は別の名前にする（同じ名前で同じ頂点構成の別のメッシュは区別できない）。
- 同じ部品で頂点構成の違うメッシュには当てない（古い対応。`check` が `stale` と報告し、`select` の工程は止まる）。位置だけを変える工程
  （`mesh.transform`・`collision.push_out`。名前も引き継ぐ）の後はそのまま当たる。結合のように構成を変えた後は、その工程の mapping の正確な面の対応
  （`face_old_to_new`）で `remap` する（元の対応表は残し、別のファイルに書く）。付け替えるのは対応の source と同じ部品（`source_name`）・
  同じ頂点構成の面領域だけで、頂点構成が同じ別の部品の面領域は変えない。面が消えた領域は `unconfirmed` に戻す。
  近い面を探して付け替えることはしない（部品のラベルを別のメッシュへ近さで移す `mesh.transfer_parts` は、面領域とは別の工程で、
  面領域の対応は変えない）。

## 実行前に工程を確認する（`model3d plan`）

`model3d plan` はレシピのファイルだけを読みます。付属の 2 本で違いを確認できます。

```sh
uv run --no-sync model3d demo projects/plan-demo
uv run --no-sync model3d plan projects/plan-demo/recipe.json
uv run --no-sync model3d plan projects/plan-demo/recipe_generate.json
```

- `steps` は依存順です。`depends_on` には入力が参照する工程も含みます。操作名や参照先、循環、面選択の宣言に不備があるときはエラーで止まります。
- `external_process_review` は外部プログラム、`network_review` は通信について確認が必要な工程です。設定によって使う場合や動作が未申告の場合も含みます。2 本目ではどちらにも `generate` が出ます。付属の代役はローカルで動きますが、別の生成器に替えると通信する場合があります。
- `parameter_issues` には、設定が定義と合わない工程が並びます。不一致があると終了コードは 1 です。該当工程の `parameters.issues` で場所と規則を、同じ順の `parameters.hints` で直し方を確認してください。たとえば `["push", 0, "groups", 0, "offset_mm"]` は 1 番目の `push` の 1 番目のグループの `offset_mm` です。配列の位置は 0 から数えます。整数は `3` のように小数点なしで指定します。
- `parameters_unchecked` は設定の形式を自動で確認できなかった工程です。追加した独自操作などで表示される場合は、その設定を個別に確認してください。この一覧にあるだけでは終了コードは 1 になりません。
- `render.show` は `hooks` で Python を実行できる操作なので、指定がないときも確認対象に含めます。Blender の `addons` を設定に列挙した工程も確認対象です。省略時のアドオン、端末に入れた拡張と実行環境は別に確認してください。
- `mesh.*` の全 12 操作で引数の形を調べます。例えば `mesh.transform` の拡大率が 0、上下と前の軸が同じ方向、`mesh.fill_holes` の辺数が負なら、その工程を示します。部品名が実際の素材にあるかは別途確認します。
- `external.run` は `config` に設定そのものを書くと `tool`・`version`・`argv` の形を調べます。パスだけを書くときはファイルの中身を調べません。`blender.run_script` は `script` の指定や `addons` の名前を調べます。どちらも実行ファイル、引数の意味や送信先は確認しません。
- `executed` は常に `false` です。入力素材、プリセット、対応表、工程から参照する設定やスクリプトは開きません。成果物や実行記録も作りません。実行できるか、送信が発生するか、素材の利用条件を満たすかは別に確認してください。

## レシピと実行

```json
{
  "schema_version": "model3d-recipe/0.1", "name": "sash-fix", "preset": "preset.json", "semantic_map": "semantic_map.json",
  "inputs": {"sash": {"path": "inputs/sash.json", "sha256": "…"}, "leg": {"path": "inputs/leg.json"}},
  "steps": [
    {"id": "weld", "operation": "mesh.weld", "inputs": {"mesh": "$inputs.sash"}, "parameters": {"distance": 1e-6},
     "outputs": {"mesh": "sash_welded.json"}, "applies_to": ["garment.sash.front"]},
    {"id": "push", "operation": "collision.push_out", "inputs": {"mesh": "$steps.weld.mesh", "collider": "$inputs.leg"},
     "parameters": {"clearance": 0.004}, "outputs": {"mesh": "sash_fixed.json", "deltas": "deltas.json", "report": "push.json"},
     "preconditions": ["closed:collider", "role:garment.sash.front", "units:m"], "space": "pose",
     "evidence": [{"source": "record", "ref": "2026-11-02 の制作記録", "state": "observed"}]},
    {"id": "after", "operation": "check.penetration", "inputs": {"mesh": "$steps.push.mesh", "collider": "$inputs.leg"},
     "parameters": {"strict": true}, "outputs": {"report": "after.json"}}
  ]
}
```

- 入力の参照は `$inputs.<名前>`、前の工程の出力は `$steps.<id>.<出力名>`。依存順は参照と `depends_on` から決める（循環は拒否）。
- `inputs` の `path` を相対パスで書くときは、レシピと同じフォルダか、その下に置く。`..` や、レシピのフォルダの外を指すシンボリックリンクは使えない。
  外にあるベース .blend は、レシピの下へ写すか絶対パスで指定する。.blend が別のファイルを相対パスで読む場合は、その位置関係も保つ。
- 前提 `preconditions`: `closed:<入力名>`（閉じたメッシュ）、`role:<役割>`（対応表にある）、`units:<単位>`。コロンを含まない文は説明として記録だけする。
  `applies_to` と `role:` で使用する役割が未確認なら `unresolved` に残して `needs_review` とし、その工程は成功キャッシュから再利用しない。
  使用しない役割の未確認状態は警告だけに残す。
  **`applies_to` は役割の存在・確認状態の宣言であり、メッシュの部分選択ではない。**
- 選択 `select`: `{"<入力名>": "<役割>"}`。実行器は対応表から、その入力メッシュの名前と頂点構成に結び付いた面領域と、対応表の部品 ID と
  同じ名前の面集合（`mesh.parts`）を選んで操作に渡し、記録の `observations` に選んだ面・頂点の数と出どころを残す。別の部品の面領域しか
  無い、古い対応（構成の違う面領域しか無い）、当たる面の無い役割では工程を止め、メッシュ全体へ黙って当てない。`select` の役割は使用する役割に数え、未確認なら
  `needs_review`。受け付けるのは `mesh.weld`・`collision.push_out`・`check.penetration`・`mesh.extract_region`・`texture.project_reference` で、ほかの操作に書くか、
  recipe に `semantic_map` が無いと実行前に止まる。パラメーターの `selection` / `use_selection` と同時には使えない。
  1 つのレシピの中で構成を変える工程（結合）の後に `select` するには、役割を面集合（`mesh.parts`）として持たせる（結合が一緒に付け替える）。
  面領域は工程の中では自動で付け替えない（run の間で `semantic remap`）。
- 工程の状態は `pending / running / succeeded / needs_review / failed`。検査に通らない工程は `needs_review`（`strict: true` なら `failed`、
  `report_only: true` なら測るだけ）。材料が無くて未実施の検査（点の無いコマなど）も `needs_review` で、`strict` なら `failed`。
  工程の `space`（座標系）は記録と生成物（`collision.push_out` の deltas）に写る。失敗した工程でレシピは止まり、後ろは `pending` のまま。run の状態は、失敗が 1 つでもあれば `failed`、
  `needs_review` があれば `needs_review`、全部通れば `succeeded`。`needs_review` の工程は `candidates` に残り、再利用の索引には載らない。
- 再利用: 工程の key（操作・パラメーター・入力の sha256・コードの指紋・numpy と Pillow の版・preset と対応表の sha256）が一致し、前の成功した生成物が
  sha256 まで揃っているときだけ写して `reused_from` に残す。ファイルがあるだけでは再利用しない。`--force` で全部やり直す。
  recipe の入力（`$inputs`）は工程の前後で読み込んだときの sha256 と比べ、変わっていればその工程を止める
  （変わった中身で作った結果を、古い sha256 の名で記録・再利用しない）。
  - 工程の実行中も、その工程の recipe の入力を 2 秒おきに見張る（大きさと更新時刻。変わったら sha256 で確かめる）。中身が変わったか消えたら、すぐ `run.log`・画面・記録の `warnings` に「この工程は、終わっても失敗になります」と知らせる（入力ごとに 1 回。触っただけで中身が同じなら知らせない）。
    外のプロセス（Blender など）が既に元の入力を読み終えた可能性があるため、処理自体は続ける。変更を検知した工程は、終了時に入力が元の内容に戻っていても失敗にして、再利用の索引に載せない。出力は工程のフォルダに残し、失敗の文に場所を書く。確認の間に変更と復元の両方が起きると検知できないことがある。
  - 4 作目の 3D のダンスで分かったこと: `render.show` で 1 時間ほど描いている間にフックを書き換え、描き終えてから失敗になって、後ろの動画の工程が回らなかった（絵は書き換える前のフックの正しい絵だった）。描いている間は、入力（フック・カメラ・光・.blend）に触らない。新しい仕掛けは別のファイルに書き、試し用のフックの写しで試す。
  - 入力として宣言していないファイル（フックが読む隣のファイルなど）の書き換えは、見張りでも見つからない（`render.show` の値は入力 `hook_config` にできる）。
  - 確かめたこと: CI では、外のプロセスの工程が自分の入力を書き換えると、工程が終わる前に `run.log` に知らせが出ること、触っただけでは出ないこと、入力ごとに 1 回・消えた入力も知らせること、終わったあとは今までどおり失敗で索引に載らないことを確かめた。2026-11-23 に Windows の Blender 5.2.4 の `render.show`（合成の場面・8 コマ）で、始めて 8.0 秒にフックを書き換えると、9.0 秒に知らせが出て、描き終えた 17.5 秒に工程が失敗になった（8 コマは工程のフォルダに残った）。
  `external.run` と `blender.run_script` は設定が参照する実行ファイルや素材（隠れた入力）を知らないので、再利用せず毎回実行する。
- 記録: `<out>/<run_id>/run_record.json`・`run.log`・`recipe.json`（写し）・`<工程 id>/<出力>`。`<out>/index.json` が再利用の索引。
  実行中に止まった run は次にロックしたとき `failed` に直す。
- 人の記録: `model3d accept RUN --decision accepted|rejected|hold --by NAME`（採否）、`model3d edit RUN --by NAME --what … --minutes N`（手修正の内容・回数・時間）。

```sh
uv run model3d run recipe.json [--out DIR] [--force] [--preset P] [--tool blender=/path/to/blender] [--quiet]
```
