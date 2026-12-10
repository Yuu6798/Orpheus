# 外部画像エンジンで 3D 用三面図・MV 素材を作り確認する（レシピ）

外部画像エンジン（Gemini Nano Banana 3 など）の参照つき生成（`kind: "generate"`）または手作業で作った画像を、`mv handoff` で記録・控え化したうえで以下へつなぐ手順。

1. **3D キャラ初期モデル向け**: 立ち絵から三面図を生成し、`model3d` の確認地点（`check.three_view`・`check.illustration`・`check.body_image`・`check.face_image`）で比率と顔の一致を数値確認してから `generate.prepare_reference` へ渡す。
2. **MV 素材（`assets.json`）向け**: 完了済みパケットから `contracts/assets.schema.json`（v0.1）準拠のエントリを書き出し、`mv import-assets` へ渡す。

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
   uv run mv handoff run job_three_view.json --adapter adapter_gemini.json --out pkt_three_view --allow-send
   # 手作業で作った絵を取り込む場合:
   # uv run mv handoff take job_three_view.json --from manual_three_view.png --out pkt_three_view
   ```
3. **3D の確認地点で高さ・比率・顔を数値で確かめる**:
   - 正面・横・後ろを切り出した 3 枚を `model3d.check.three_view` へ通し、`sheet`（全高・足裏をそろえた横線つきシート）と `heads`（頭部拡大・目盛りつき）で頭身・肩・腰・膝の高さずれを目視・数値確認する。
   - 立ち絵の輪郭・全身比率・顔の整合は `model3d.check.illustration`・`model3d.check.body_image`・`model3d.check.face_image` で確認する（詳しい引数は `uv run orpheus show model3d.check.three_view` 等を参照）。
4. **多視点生成器への下ごしらえ**:
   - 採用した図を `model3d.generate.prepare_reference` へ渡し、余白・灰色背景をそろえた正方形 PNG を入力として固定する。
   - 表情差分やテクスチャの局所手直しが必要になったら、[外部画像編集・レイヤーレシピ](external-image-layers.md) のルート A（`edit` → `check --job --restore`）で範囲外を保護して戻し、`model3d.texture.project_reference` へ渡す。

## ルート B: 生成結果を `assets.json`（`contracts/assets.schema.json`）へ登録する

`contracts/` の契約を変えずに、完了済みパケットの `request_sha256`・`pixel_sha256`・`prompt`・`model`・トークン数を `generation_params` へ記録した `assets.json` エントリを作れる。

```sh
uv run python -m mv_pipeline.handoff_assets pkt_cut01 \
  --asset-id cut01_bg \
  --dest-rel assets/cut01_bg.png \
  --project-dir projects/my_mv \
  --assets-json projects/my_mv/assets_generated.json \
  --ref char_ref_01
```

- 出力された `assets_generated.json` は `contracts/assets.schema.json`（v0.1）で自動検証される。
- そのまま `uv run mv import-assets projects/my_mv projects/my_mv/assets_generated.json` の入力として取り込める。
- 同じ `asset_id` を差し替える場合は `--replace` を明示する（未指定なら上書きせず止まる）。

## 罠

- **seed を指定できない**: 同じ依頼を再送すると別の三面図になる。気に入らない箇所が小さいなら全体を再生成せず、該当部位だけ `kind: "edit"`（マスク編集）で直す方が崩れにくい。
- **参照枚数の上限**: 参照画像は合計 14 枚まで（うちキャラ参照は 4 枚までが目安）。
- **C2PA と画素ハッシュ**: `handoff_assets` はファイル全体の `sha256`（契約の必須項目）に加え、`generation_params.pixel_sha256` に画素ハッシュも控えるため、C2PA チャンクの有無と独立に照合できる。
- **詳細リファレンス**: `mv handoff` は [docs/handoff.md](../handoff.md)、`model3d` の確認地点は `uv run orpheus docs model3d.check.three_view model3d.generate.prepare_reference --text` を参照。
