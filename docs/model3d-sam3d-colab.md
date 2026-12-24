# Colab で SAM 3D Body の点を抽出する

`motion.extract_s3d_colab` は、Google Colab で動画を SAM 3D Body にかけるための `.ipynb` を書く工程。
ローカルのレシピ実行はファイルの生成まで。GPU での推定と重みのダウンロードは、利用者が Colab でノートブックを実行したときに行う。

```json
{
  "schema_version": "model3d-recipe/0.1",
  "name": "extract-keypoints",
  "inputs": {},
  "steps": [
    {
      "id": "notebook",
      "operation": "motion.extract_s3d_colab",
      "outputs": {"notebook": "extract-keypoints.ipynb"}
    }
  ]
}
```

0. [渡す前の動画の検査](#渡す前に動画を検査するmotionpreflight_s3d)を手元で済ませる。
1. このレシピを `model3d run` で実行し、出力したノートブックを Colab に開く。
2. [Hugging Face のモデルページ](https://huggingface.co/facebook/sam-3d-body-dinov3) で利用条件を確認し、重みへのアクセスを得る。Colab のシークレット `HF_TOKEN` にアクセストークンを登録し、このノートブックからのアクセスを許可する。未設定なら実行中に入力できる。
3. GPU を選び、Google Drive に置いた動画のパスと出力フォルダを設定する。固定カメラ・固定フレームレートで、画面に主役が 1 人いる素材を使う。背景が無地なら前景から枠を取り、難しい背景では画面全体を使う設定も選べる。
4. 前半のセルを実行し、試しのコマの枠と 2D の点を確認してから最後のセルを実行する。Drive に途中の推定が残る。入力と設定が同じなら途中から再開できる。
5. 出力の `keypoints.npz` と `source.json` を作業側に移し、[受け取りの検査](#受け取った点を検査するmotioncheck_s3d)を通してから、[点の下ごしらえ](model3d/motion.md#推定した-3d-の点を整える) の `keypoints` へ渡す。
   `pred_keypoints_3d` と `pred_cam_t` のほか、fps・時刻・枠・焦点距離・全画面の枠を使ったコマを記録する。
   Terpsichore の中立骨格で正規化してからキャラクターへ移植する場合は、[Terpsichore の `sam3d`](terpsichore.md#sam-3d-body-の-keypointsnpz-から始める場合) へ直接渡せる。

SAM 3D Body・DINOv3・MoGe・utils3d と重みのリビジョン、およびノートブックがインストールする Python パッケージの版を固定する。CUDA 対応の PyTorch や数値計算のライブラリは、Colab ランタイムの同梱版を使う。実際の Python、CUDA、主要パッケージの版を再開の判定と `source.json` に使う。
この工程のレシピ実行、セルの構文と枠の処理はローカルで確認した。生成されたノートブックでの Colab GPU の通し実行は未確認。

## 渡す前に動画を検査する（`motion.preflight_s3d`）

Colab の GPU を使う前に、ノートブックの前提（固定フレームレート・固定カメラ・主役 1 人）に合わない動画を手元で見つける。ffmpeg だけを使う。

```json
{"id": "preflight", "operation": "motion.preflight_s3d", "inputs": {"video": "$inputs.video"},
 "parameters": {"box_mode": "plain_background"}, "outputs": {"report": "preflight.json", "sheet": "preflight.png"}}
```

- 動画を最後まで復号し、コマ数・コマの間隔（固定か）・場面の切り替わり・画面のふちの明るさの変わり方（カメラや背景の動き）を調べる。
- `count` コマ（既定 12。両端を含む等間隔）で、ノートブックの `plain_background` と**同じ計算**の枠を取り、`sheet` に重ねる。枠が取れない・前景が大きく 2 つに分かれる（2 番目が 25 % 以上）・前景が画面の端に触れるコマを知らせる。**枠を調べるのはこの `count` コマだけ**（切り替わりとフレームレートは全部のコマ）。調べた数と全部の数は `report` の `box_frames`。短い間だけ切れる動画では `count` を増やす。
- 見つかった所は要確認に書くだけで、止めない。白い背景に白い服のように色の近い所や、床の影は、枠の絵を見て確かめる。人物の検出はしない。

## 受け取った点を検査する（`motion.check_s3d`）

```json
{"id": "received", "operation": "motion.check_s3d",
 "inputs": {"keypoints": "$inputs.keypoints", "source": "$inputs.source", "video": "$inputs.video"},
 "outputs": {"report": "received.json", "sheet": "received.png"}}
```

- **止める**（受け取らない）: 配列の不足・形の違い・非有限の値・`fps` がない・コマの抜け・時刻の食い違い。`source`（`source.json`）を渡せば、設定の sha256 とフォルダー名・コマ数・カメラの行列、
  `video` も渡せば動画の sha256・コマ数・fps の食い違い（別の動画や、別の実行のファイルが混ざった場合）。
- **知らせる**: 腰が 1 コマで `max_step`（既定 0.5 m）を超えて動くコマ、左右が入れ替わったように見えるコマ、点の 1 割を超えて枠の外に出るコマ、画面全体を枠にしたコマ、体の大きさの揺れ。
- **測る**: 3D の点を `cam_int_fixed` で投影した位置と、2D の点の差。上限は `max_reprojection_px` を渡したときだけ見る。
- `sheet` は 2D の点を動画に重ねた絵（左は赤、右は黄）。推定が合っているかは人が見て決めるので、常に要確認。

確かめたこと（2026-12-23、合成の素材だけ）: 枠の計算は、ノートブックの関数（OpenCV）と乱数の絵 60 枚で一致。2 人・端で切れる・切り替わり・動く背景・可変フレームレートの動画と、壊した 6 種類の npz・別の動画・別の実行の控え・左右の入れ替わり・跳びを、それぞれ見つけた。
Colab が書いた本物の `keypoints.npz` では、まだ確かめていない。
