# model3d（自作の 3D モデリングツール・Orpheus の外部ツール）

キャラクター改訂の確認は [立ち絵・修正前後の6方向比較と配布GLBの読み戻し](character-review.md) を参照。

成熟度は操作ごとに、実制作検証済みと実験的を分ける。2 作目・3 作目の VRM のダンスなどから持ち帰った
現行実装の照合範囲は [機能の成熟度](maturity.md) と `orpheus show model3d.OPERATION` で確認する。

設定画または既存モデルから、**部位・骨の対応 → 加工レシピの実行 → 形状と動作の検査 → 書き出し**を、レシピと記録で進める道具。
Orpheus（`mv dance` など）とは**出力ファイルと制作記録（RunRecord）だけで接続**し、既存の 2D ダンス工程に 3D 固有のデータ契約は混ぜない
（統合位置は試作の後に決める）。コードは `tools/model3d/`、import 名は `model3d`。`mv_pipeline` とは互いに import しない。

既存モデルの振付、カメラ、要素別描画と音声付き映像への受け渡しは[実曲での確認範囲](production-checks.md#既存モデルから舞台映像まで)を参照。原画からの新規生成は別の経路として扱う。

## どこから読むか

- [Terpsichore で拍から振付を作る・関節の動きを復元する](terpsichore.md) は別環境の CLI。動きは BVH として保存し、既存の `external.run` と `render.assemble` で関節の試写を作る。

- 初めて使うときは [準備](#準備) を済ませ、[合成素材のデモ](#5-分で試す合成素材) を試す。
- 持ち込み素材なら [3D キャラクターを作る](model3d/guide.md#3d-キャラクターを作るworkflowcharacter_3d) で、必要なものと判断する順番を確認する。見た目の採否は人が決める。
- 設定画だけがあり、形をコードで書き下ろすときは [設定画から書き下ろすレシピ](recipes/sheet-to-model.md) に進む（合成の人形で、作る・重ねる・測る・直すを 1 分ほどで試せる）。
- 操作名が分かるときは `uv run orpheus docs model3d.check.animation --text` のように指定すると、該当する説明だけを読める。設定の形式は `uv run model3d ops check.animation` で調べる。
- カタログの ID を探すときは [目的別の分冊](#目的別の分冊) と [操作の索引](#操作の索引) を使う。

## 準備

```sh
uv sync --locked --extra analysis --extra fx --extra model3d    # model3d extra を足す（uv sync は指定外の extra を外す）
uv run model3d --version
```

依存は numpy・jsonschema・Pillow（ルートと同じ版）。Blender（r6 の再現では 4.5.15 を固定）・生成器・リギングは別プロセスで、
`--tool blender=PATH` や設定 JSON の argv で渡す。VRM の道筋は Blender 5.2 と VRM Add-on が基準
（[Blender 5.2 と VRM Add-on](model3d/setup.md#blender-52-と-vrm-add-on)）。

**開発者へ**: `tools/model3d/tests` のテストは `--extra model3d` で同期していない環境では `importorskip` で**黙って skip され、緑のまま終わる**。
model3d に触れたら必ず `--extra model3d` の環境で `uv run pytest` を回す（CI は extra あり）。

## 5 分で試す（合成素材）

2 本のデモで使う操作は、たとえば `uv run orpheus show model3d.collision.push_out` の
`parameters.schema` で必須の引数、単位や既定値を調べられる。`uv run model3d ops` にも同じ情報がある。
対象は工程の `parameters`。入力ファイルの中身、`select` との併用条件、座標系や形の整合は実行時に確かめる。
`generate.initial_model` は `backend` に書かれたプログラムを実行する。通信やデータの扱いはそのプログラム次第なので、
実行前に `generator.json` の `argv` を確認し、信頼できる設定だけを使う。付属デモはローカルの代役だけで動く。

```sh
uv run model3d demo projects/model3d-demo                     # 合成素材・preset・対応表・リグ・recipe.json
uv run model3d run projects/model3d-demo/recipe.json          # 実行して run を書く（projects/model3d-demo/model3d_runs/<run_id>/）
uv run model3d handoff projects/model3d-demo/model3d_runs/<run_id> push/mesh projects/model3d-demo/handoff.json
uv run model3d accept projects/model3d-demo/model3d_runs/<run_id> --decision accepted --by NAME
```

デモは、八角柱（左の大腿の代役）に中ほどが入り込んだ薄い帯（2 枚の板を継ぎ目で重ね、継ぎ目の頂点は二重）と、ねじった六角柱の袖、
Mixamo 風の骨名のリグ。レシピは **押し出し → 結合（継ぎ目 7 組）→ 貫通の測定（15 頂点が中）→ 補正（余裕 4 mm）→ 貫通の検査（0）
→ 構造の検査 → OBJ 書き出し** の 9 工程で、`status` は `succeeded`。結合では旧→新頂点対応と 35 頂点用のリグも書き、
構造の検査は補正後メッシュとそのリグを照合する。素材はすべてプログラムで作った合成物で、実キャラの素材は使わない。
デモ自身が定義した部位と骨の対応だけを、合成素材の出自を付けて確認済みにする。利用者の資産を確認・採用する処理ではない。
`projects/` は `.gitignore` 済み。

```sh
uv run model3d run projects/model3d-demo/recipe_generate.json   # 合成の設定画 → 前処理 → 代役の生成器 → 検査 → 記録（status は needs_review）
```

`recipe_generate.json` は、合成の設定画 1 枚（頭の円・胴の四角・帯の横帯）を前処理し、**生成器の代役**（`backends/standin_initial_model.py`。
前景の輪郭の箱を書くだけで生成ではない）を別プロセスで呼び、検査と記録（`model3d-initial-model/0.1`）を書いて OBJ に出す。
生成の工程は常に `needs_review` なので run の `status` も `needs_review`（`candidates` は `["generate"]`）。本物の生成器は
[設定画から初期モデルを生成する](model3d/setup.md#設定画から初期モデルを生成する)を参照。

合成素材の検査が通ることは、実素材で同じ処理が成立することを保証しない。実素材では、まず対応表の確認（`semantic confirm`）と
入力のハッシュの宣言から始める。

## 目的別の分冊

| 目的 | 読める内容 |
|---|---|
| [レシピの準備と実行](model3d/guide.md) | 入力の形式、部位名、実行計画、再実行と採否 |
| [メッシュと部品](model3d/mesh.md) | 面の加工、結合、部位の移し替え、交差の検査 |
| [テクスチャと投影](model3d/textures.md) | 画像の抽出と差し替え、色合わせ、設定画の投影 |
| [初期モデルと外部ツール](model3d/setup.md)<a id="blender-52-と-vrm-add-on"></a> | 初期生成、Blender・VRM Add-on の準備、検査の前提 |
| [キャラクターの組み立て](model3d/character.md) | 体と顔の候補、組み立て、マテリアル、元絵との比較 |
| [VRM の動作と出力](model3d/vrm.md)<a id="胸や頭に寄った袖を垂らすvrmdrape_sleeves"></a><a id="揺れものを焼くvrmbake_springs"></a><a id="vrm-を書き出すvrmexportと中身を確かめるcheckvrm"></a> | モーション、揺れもの、袖、VRM への書き出し |
| [衣装の動き](model3d/cloth.md) | 布のシミュレーションと衣装の動きの検品 |
| [設定画との照合](model3d/sheet-match.md) | 描いた絵を設定画に重ね、輪郭と色のずれ、横顔の鼻先・唇・顎先、直す場所を測る |
| [体形と関節](model3d/shape.md) | モデルの修正方針、体形、補助骨、腕の細り |
| [斜め顔と横顔](model3d/face-sections.md) | 鼻先と頬を別々に直し、横顔と斜めの輪郭を同じ高さで見比べる |
| [材質・肌・髪の調整](model3d/surface.md) | 塗り替え、柄のつなぎ、顔の比率と法線 |
| [表情と口](model3d/expression.md)<a id="本番カメラから顔の遮りを調べるcheckface_occlusion"></a> | 絵の差し替え、閉じ目、表情の形、口の奥、顔の遮り |
| [目の構造と視線](model3d/eyes.md) | 目の診断、動く瞳、アトラス、台本、通し確認 |
| [動きの計測と検品](model3d/motion.md)<a id="推定した-3d-の点を整える"></a> | 点の前処理、動きの量、姿勢の破綻と直すコマの特定 |
| [振付の部分修正](model3d/dance-anchors.md) | 決めと接地を残し、指定した区間の腕・脚だけを滑らかにする |
| [手の返し](model3d/hand-turn.md) | 出力コマと動きのコマを照合し、手首の曲がり、掌と甲の切り替わり、指先の間隔を測る |
| [骨への転写と接触](model3d/retarget.md) | 動きの接続、ねじれ、接地、腕の干渉、骨の揺れ |
| [舞台と照明](model3d/stage.md) | セル画調、照明を受ける塗り、舞台、部屋とカメラ |
| [衣装の貫通補正](model3d/collision.md) | 押し出しの準備、骨に沿った補正、布の重なりの測定 |
| [要素別の描画と照合](model3d/passes.md)<a id="要素別に描く"></a> | パス別出力、入力の控え、コマ・台本・シーンの比較、作り直した物の照合 |
| [ステージ演出](model3d/show.md) | 演出をまとめて描く方法とフックで追加する効果 |
| [カメラと段取り](model3d/camera.md)<a id="絵コンテのカメラを-3d-に写すplanshots"></a> | 被写体の追跡、構図、カット、速度、光の台本 |
| [合成・動画化・受け渡し](model3d/finish.md)<a id="区間を選んで合成し顔を効果から守るrendercomposite_fx"></a> | 題字、顔の保護、パネル、動画の検査、Orpheus への接続 |
| [検証範囲と制約](model3d/verification.md) | Blender の補助処理、未検証の範囲、実素材で照合した内容 |

## 操作（`model3d ops`）

まず `uv run model3d ops --brief` で操作名と短い説明を確認します。分類が分かっていれば、次のように対象を絞れます。

```sh
uv run model3d ops render --brief
uv run model3d ops render.stage
```

1 行目は描画に関する操作だけを 1 操作 1 行で表示します。2 行目は `render.stage` の入出力、設定の形式、必要なツールを表示します。分類は `render` と `render.` のどちらでも指定できます。操作名は完全一致です。

`--brief` では操作名をキー、短い説明を値とする JSON オブジェクトを返します。省略時は従来と同じ詳細の配列です。全件の設定定義が必要な場合は、引数を付けずに `uv run model3d ops` を使ってください。

`capability.network_mode` は通信、`capability.external_process_mode` は別のプログラムを起動する条件です。`never` は同梱の処理では行わず、`always` は通常の実行時に使用し、`opt-in` は指定したときだけ使用します。
`recipe-defined` のときは外部のプログラムと設定を確認してください。通信先の調査や安全性の判定をする機能ではありません。
`render.show` で `hooks` を指定すると、Blender がその Python ファイルを読み込んで実行します。`build` や `frame` の呼び出しの前にも台本の処理が走るため、読み込むコード全体を確認してください。
例えば `check.colors` は比較に動画を含めた場合だけ FFmpeg を使い、`check.video_frames` は必ず使います。Blender に追加するアドオンや生成したノートブックの実行先も別に確認してください。

## 操作の索引

`model3d.` に続く操作名を掲載。`workflow.` は複数の操作をつなぐ手順。個々の入出力と設定は `uv run model3d ops 操作名` で確認できる。

| 分冊 | 操作名・手順 |
|---|---|
| [レシピの準備と実行](model3d/guide.md) | `blender.run_script`、`external.run`、`model3d.plan`、`model3d.run`、`workflow.character_3d` |
| [メッシュと部品](model3d/mesh.md) | `check.continuity`、`check.penetration`、`check.structure`、`check.uv_stretch`、`collision.push_out`、`mesh.correspond`、`mesh.export_obj`、`mesh.extract_region`、`mesh.extrude_profile`、`mesh.fill_holes`、`mesh.import`、`mesh.import_parts`、`mesh.list_parts`、`mesh.remesh`、`mesh.smooth_normals`、`mesh.smooth_part_normals`、`mesh.split_parts`、`mesh.transfer`、`mesh.transfer_parts`、`mesh.transform`、`mesh.unwrap`、`mesh.weld` |
| [テクスチャと投影](model3d/textures.md) | `texture.apply_to_blend`、`texture.draw_mask`、`texture.extract_glb`、`texture.project_reference`、`texture.project_views`、`texture.render_view`、`texture.view_parts` |
| [初期モデルと外部ツール](model3d/setup.md) | `generate.initial_model`、`generate.initial_model_views`、`generate.inspect_initial_model`、`generate.prepare_reference`、`model.export_glb`、`scene.gather` |
| [キャラクターの組み立て](model3d/character.md) | `check.assembly`、`check.body_image`、`check.candidate`、`check.face_image`、`check.illustration`、`check.three_view`、`model.auto_rig`、`model.neck_junction`、`texture.face_length`、`vrm.color_factor`、`vrm.materials_mtoon`、`vrm.mtoon_params` |
| [VRM の動作と出力](model3d/vrm.md) | `check.vrm`、`check.vrm_roll`、`vrm.apply_motion`、`vrm.bake_springs`、`vrm.drape_sleeves`、`vrm.export`、`vrm.expressions`、`vrm.hair_colliders`、`vrm.motion_rig`、`vrm.write_springs` |
| [衣装の動き](model3d/cloth.md) | `check.jitter`、`cloth.skirt_proxy`、`cloth.smooth`、`render.part_colors`、`texture.cylinder_map` |
| [設定画との照合](model3d/sheet-match.md) | `check.face_profile`、`check.sheet_match` |
| [体形と関節](model3d/shape.md) | `check.arm_pinch`、`check.body_size`、`check.twist`、`model.body_shape`、`model.twist_bones`、`motion.bake_roll` |
| [斜め顔と横顔](model3d/face-sections.md) | `check.face_sections` |
| [材質・肌・髪の調整](model3d/surface.md) | `model.clean_skin`、`model.crown_normals`、`model.face_normals`、`model.face_shape`、`model.recolor`、`model.recolor_part`、`model.remove_parts`、`model.smooth_skin`、`model.split_material` |
| [表情と口](model3d/expression.md) | `check.drawn_mark`、`check.face_occlusion`、`check.mouth`、`check.view_point`、`model.closed_eye_key`、`model.export_mesh`、`model.face_shapes`、`model.mouth_bag`、`model.shape_keys`、`motion.lipsync`、`render.face_sheet`、`render.mtoon_preview`、`texture.closed_eye_line`、`texture.mouth_inside`、`texture.warp_mouth` |
| [目の構造と視線](model3d/eyes.md) | `check.eyes`、`model.eye_build`、`model.eye_keys`、`model.eye_rig`、`motion.eye_plan`、`render.eye_captions`、`render.eye_sheet`、`texture.eye_emissive_mask`、`texture.iris_atlas`、`vrm.look_at`、`workflow.eye_rebuild` |
| [動きの計測と検品](model3d/motion.md) | `check.animation`、`check.contacts`、`check.motion`、`motion.check_s3d`、`motion.inject_faults`、`motion.preflight_s3d`、`motion.prepare_keypoints` |
| [振付の部分修正](model3d/dance-anchors.md) | `motion.smooth_keypoints` |
| [手の返し](model3d/hand-turn.md) | `check.hand_turn` |
| [骨への転写と接触](model3d/retarget.md) | `check.arm_overlap`、`motion.edit_keypoints`、`motion.ground_feet`、`motion.join_clips`、`motion.push_hands`、`motion.retarget`、`motion.ribbon_bones`、`motion.separate_hands`、`motion.sleeve_bones`、`motion.spring_bones`、`motion.twist_split` |
| [舞台と照明](model3d/stage.md) | `look.lit`、`look.toon`、`render.box_room`、`render.stage` |
| [衣装の貫通補正](model3d/collision.md) | `check.cloth_layers`、`check.cloth_over`、`check.pushout_moves`、`cloth.follow`、`cloth.lining_gap`、`cloth.patch_lining`、`cloth.pushout`、`cloth.smooth_weights`、`collision.cuff_pushout`、`render.prepare_push` |
| [要素別の描画と照合](model3d/passes.md) | `check.blend_match`、`check.frames`、`check.rebuild`、`check.track_match`、`render.passes` |
| [ステージ演出](model3d/show.md) | `check.on_screen`、`plan.motion_marks`、`render.show` |
| [カメラと段取り](model3d/camera.md) | `check.motion_amount`、`motion.bone_offset`、`motion.bone_path`、`plan.light_keys`、`plan.lights`、`plan.orbit`、`plan.retime`、`plan.scout`、`plan.shots`、`plan.stage`、`plan.stills` |
| [合成・動画化・受け渡し](model3d/finish.md) | `check.colors`、`check.video_frames`、`render.afterimage`、`render.assemble`、`render.composite_fx`、`render.panels`、`render.title` |

別冊の操作は [motion.extract_s3d_colab](model3d-sam3d-colab.md)、[motion.resample_keypoints](model3d-keypoint-resampling.md)、[vrm.avoid_hair_arm](model3d-hair-arm.md) を参照。
