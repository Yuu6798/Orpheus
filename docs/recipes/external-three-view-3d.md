# 外部画像エンジンで 3D 用三面図・MV 素材を作り確認する（レシピ）

外部画像エンジン（Gemini Nano Banana 3 など）の参照つき生成（`kind: "generate"`）または手作業で作った画像を、`mv handoff` で記録・控え化したうえで以下へつなぐ手順。

1. **3D キャラ初期モデル向け**: 立ち絵から三面図を生成し、`model3d` の確認地点（`check.three_view`・`check.illustration`・`check.body_image`・`check.face_image`）で比率と顔の一致を数値確認してから `generate.prepare_reference` へ渡す。
2. **MV 素材（`assets.json`）向け**: 完了済みパケットから `contracts/assets.schema.json`（v0.1）準拠のエントリを書き出し、`mv import-assets` へ渡す。

- 作った三面図から、生成器を使わずに形をコードで書き下ろすときは [設定画から書き下ろすレシピ](sheet-to-model.md) へ進む。
- **原則**: 3D のレシピ（`external.run`）の中から直接 API 送信を行わない。`external.run` は再実行のたびに動くため、先に `mv handoff` で生成・控え化した絵（`sha256` 固定）をレシピの入力にする。
- **採点しない**: `model3d` の `check.*` は高さ比率や構造の数値を出すだけで、合否・好み・採用は人が決める。素材・生成画像・モデル・鍵は Git に入れない。

## ルート A: 立ち絵から三面図を生成し、3D 確認地点で点検する

1. **参照つき生成の依頼 JSON（`job_three_view.json`）を書く**（キャラ参照画像は 1〜4 枚まで）:
   ```json
   {
     "schema_version": "image-job/0.1",
     "kind": "generate",
     "inputs": [
       {"role": "reference", "path": "standing_ref.png", "label": "character_standing"}
     ],
     "prompt": "Create a clean orthogonal front, side, and back character turnaround sheet on a plain neutral background matching the reference character's face, hairstyle, proportions, and outfit exactly.",
     "settings": {"image_size": "2K", "aspect_ratio": "16:9"}
   }
   ```
2. **送信前に束を確認し、実行する（または手作業を取り込む）**:
   ```sh
   uv run mv handoff request job_three_view.json --out pkt_three_view
   ```
   `pkt_three_view/request.json` と `inputs/` を確認する。Gemini を使う場合は `GEMINI_API_KEY` を環境変数に設定し、次の形で `adapter_gemini.json` を作る。先頭 2 つのパスは使う Python とリポジトリ内のスクリプトの絶対パスに置き換える。
   ```json
   {
     "tool": "gemini", "version": "1", "sends_data": true,
     "argv": ["/absolute/path/to/python", "/absolute/path/to/Orpheus/scripts/image_gemini.py",
              "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"]
   }
   ```
   外部生成は次の `run`、手作業で作った PNG は `take` のどちらかを使う。
   ```sh
   uv run mv handoff run job_three_view.json --adapter adapter_gemini.json --out pkt_three_view --allow-send
   # 手作業で作った絵を取り込む場合:
   # uv run mv handoff take job_three_view.json --from manual_three_view.png --out pkt_three_view
   ```
3. **3D の確認地点で高さ・比率・顔を数値で確かめる**:
   - `pkt_three_view/result.json` の `status` が `ok` なら、`outputs[].file` にある画像を開く。各向きの全身を切り出し、背景・ラベル・影を透明にした RGBA PNG を `front.png`・`side.png`・`back.png` として保存する。中立色の背景のままでは人物の境界を取り出せない。
   - 次の `recipe_three_view.json` を 3 枚の隣に保存し、`uv run --extra model3d model3d run recipe_three_view.json` を実行する。`sheet.png` は全高・足裏をそろえた比較図、`heads.png` は目盛りつきの頭部拡大。`three_view.json` に人物の全高や最大幅の行が出る。肩・腰・膝は図で比較し、衣装の色などから特定できる部位には `marks` を設定すると高さの割合も出る。
     ```json
     {
       "schema_version": "model3d-recipe/0.1", "name": "three-view",
       "inputs": {"front": {"path": "front.png"}, "side": {"path": "side.png"}, "back": {"path": "back.png"}},
       "steps": [{
         "id": "compare", "operation": "check.three_view",
         "inputs": {"front": "$inputs.front", "side": "$inputs.side", "back": "$inputs.back"},
         "parameters": {"mask": "alpha"},
         "outputs": {"report": "three_view.json", "sheet": "sheet.png", "heads": "heads.png"}
       }]
     }
     ```
   - より詳しく見るときは、`check.illustration` に立ち絵と測る行（`rows`）、`check.body_image` に元絵と正面の全身図、`check.face_image` に元の顔と比較する顔、および瞳の色または両目の座標を渡す。設定例は `uv run --extra model3d orpheus docs model3d.check.illustration model3d.check.body_image model3d.check.face_image --text` で確認する。
4. **多視点生成器への下ごしらえ**:
   - 採用した各視点の RGBA PNG を 1 枚ずつ `generate.prepare_reference` の `image` に渡す。たとえば正面なら、上のレシピの `steps` に次の工程を追加して再実行する。人物のアルファ境界から余白をそろえ、灰色背景の正方形 PNG と切り出し条件を記録する。
     ```json
     {"id": "prepare_front", "operation": "generate.prepare_reference", "inputs": {"image": "$inputs.front"},
      "outputs": {"prepared": "front_prepared.png", "metadata": "front_prepare.json"}}
     ```
   - 表情差分やテクスチャの局所手直しが必要になったら、[外部画像編集・レイヤーレシピ](external-image-layers.md) のルート A（`edit` → `check --job --restore`）で範囲外を保護して戻し、`model3d.texture.project_reference` へ渡す。

## ルート B: 生成結果を `assets.json`（`contracts/assets.schema.json`）へ登録する

完了済みパケットの依頼文は `prompt`、依頼のハッシュは `generation_params.request_sha256` に入る。画素のハッシュ・モデル名・トークン数は控えにあるものを記録する。

`mv import-assets` はプロジェクトの素材一覧全体を入力ファイルで置き換える。既存の `projects/my_mv/assets.json` がある場合は、その最新版を新しい作業用ファイル `projects/my_mv/assets_generated.json` にコピーしてから追記する。最初の登録なら作業用ファイルは自動で作られる。下の例はルート A で採用した PNG を MV 素材としても使う場合。

```sh
uv run python -m mv_pipeline.handoff_assets pkt_three_view --asset-id three_view --dest-rel assets/three_view.png --project-dir projects/my_mv --assets-json projects/my_mv/assets_generated.json
uv run mv import-assets projects/my_mv projects/my_mv/assets_generated.json
```

- 出力された `assets_generated.json` は `contracts/assets.schema.json`（v0.1）で自動検証される。
- MV 側の参照関係を残すときは、作業用一覧に登録済みの ID を `--ref char_ref_01` のように指定する。手描きの素材を登録するときは `--source imported` を付ける。
- 同じ `asset_id` を差し替える場合は `--replace` を明示する（未指定なら上書きせず止まる）。

## 罠

- **seed を指定できない**: 同じ依頼を再送すると別の三面図になる。気に入らない箇所が小さいなら全体を再生成せず、該当部位だけ `kind: "edit"`（マスク編集）で直す方が崩れにくい。
- **参照枚数の上限**: 参照画像は合計 14 枚まで（うちキャラ参照は 4 枚までが目安）。
- **C2PA と画素ハッシュ**: `handoff_assets` はファイル全体の `sha256`（契約の必須項目）に加え、`generation_params.pixel_sha256` に画素ハッシュも控えるため、C2PA チャンクの有無と独立に照合できる。
- **詳細リファレンス**: `mv handoff` は [docs/handoff.md](../handoff.md)、`model3d` の確認地点は `uv run orpheus docs model3d.check.three_view model3d.generate.prepare_reference --text` を参照。
