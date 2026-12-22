# 外部画像エンジンで部分編集・背景補完・切り抜きをつなぐ（レシピ）

外部の画像編集・分解エンジン（Gemini Nano Banana 3 など）またはアプリ・手作業で作った画像を、`mv handoff` を経由して `fx-shot/0.4`・`mv fx masks`・3D テクスチャ修正へ安全につなぐ手順。

- **成熟度**: `mv handoff request` / `run` / `take` / `unpack` および `fx-shot/0.4` の `assets.background` は実験的（合成素材中心の確認。[成熟度一覧](../maturity.md)）。
- **Orpheus 本体はネットワークを呼ばない**: 送信は明示したアダプタ（`sends_data: true`）＋ `--allow-send` 指定時のみ。API キーは環境変数 `GEMINI_API_KEY` のみから読み、設定・記録・ログに書かない。
- **採点しない**: 出力される数値は機械計測だけで、絵の良し悪しや採用は人が確認して決める。素材・動画・生成結果は Git に入れない（作業用ディレクトリは `projects/` 配下の ASCII パスにする）。

## アダプタ設定の準備（API を使う場合）

手作業（Gemini アプリ・Flow・外部担当）だけで進める場合は不要で、各ルートの `run` の代わりに `take --from DIR_OR_IMG` を使う。

リポジトリ直下で次のコマンドを実行すると、この環境の Python とアダプタの絶対パスが JSON 配列で表示される。下の `argv` の先頭2項目をその値に置き換え、設定を作業フォルダの `adapter_gemini.json` に保存する。

```sh
uv run python -c "import json, sys; from pathlib import Path; print(json.dumps([sys.executable, str(Path('scripts/image_gemini.py').resolve())]))"
```

```json
{
  "tool": "gemini-nano-banana-3",
  "version": "0.1",
  "argv": [
    "/absolute/path/to/python", "/absolute/path/to/Orpheus/scripts/image_gemini.py",
    "--request", "{request}",
    "--output", "{output}",
    "--outputs-dir", "{outputs_dir}",
    "--timeout", "600"
  ],
  "sends_data": true,
  "timeout_s": 660
}
```

オフラインの疎通確認には `tool` を `image-standin`、スクリプトを `scripts/image_standin.py` の絶対パス、`sends_data` を `false` にした設定を使う。`argv` 末尾の `"--timeout", "600"` を外し、以下の `run` は `--allow-send` を省いて実行できる。

## ルート A: 範囲を決めた部分描き直し（`edit` → `check --job --restore`）

表情差分、3D テクスチャの部分修正、検品で見つかった 1 コマの修正などに使う。

1. **依頼 JSON（`job_edit.json`）を書く**（元絵が 2048 px 超のときは `regions` の周囲を公式縦横比へ自動切り出しする）:
   ```json
   {
     "schema_version": "image-job/0.1",
     "kind": "edit",
     "inputs": [{"role": "base", "path": "base.png"}],
     "regions": [[390, 555, 870, 700]],
     "prompt": "Change only the expression inside the mask to a gentle smile."
   }
   ```
2. **送信前に束を確認する（無送信）**:
   ```sh
   uv run mv handoff request job_edit.json --out pkt_edit
   ```
   `pkt_edit/inputs/` の元絵と白黒マスク、および出力 JSON の `crop_box`・`sends_count` を確認する。
3. **実行する（または手作業の結果を取り込む）**:
   ```sh
   # アダプタで送る（控えがあれば再送しない。再送は --force で前回を history/ へ退避）
   uv run mv handoff run job_edit.json --adapter adapter_gemini.json --out pkt_edit --allow-send

   # 手作業で作った画像を取り込む場合
   uv run mv handoff take job_edit.json --from manual_out.png --out pkt_edit
   ```
4. **検査し、範囲の外を元絵へ戻す**:
   ```sh
   uv run mv handoff check --job pkt_edit --restore restored.png
   ```
   マスク境界外にわずかな色変化が入っていても、`restored.png` は範囲外を元絵へ戻した可逆 PNG になる。これを下流（`texture.project_reference`・`replace_frames` 等）へ渡す。

## ルート B: レイヤー分解・切り抜き → `fx-shot/0.4` 外部背景板

大きな視差移動で前景の裏側が露出するショットで、従来の TELEA 穴埋めの破綻を避ける手順。

1. **レイヤー分解（`layers`）と切り抜き（`cutout`）の依頼 JSON を書く**:
   ```json
   {
     "schema_version": "image-job/0.1",
     "kind": "layers",
     "inputs": [{"role": "base", "path": "base.png"}],
     "settings": {"image_size": "2K", "aspect_ratio": "16:9", "thinking_level": "high"}
   }
   ```
   `cutout` は `"kind": "cutout"`（`thinking_level` は省略可）で同様に作成する。
2. **束の確認 → 実行（または取り込み）**:
   ```sh
   uv run mv handoff request job_layers.json --out pkt_layers
   uv run mv handoff request job_cutout.json --out pkt_cutout
   uv run mv handoff run job_layers.json --adapter adapter_gemini.json --out pkt_layers --allow-send
   uv run mv handoff run job_cutout.json --adapter adapter_gemini.json --out pkt_cutout --allow-send
   ```
3. **展開して確認画像・背景板・マスク・数値記録を出す**:
   ```sh
   uv run mv handoff unpack pkt_layers --out unpacked_layers
   uv run mv handoff unpack pkt_cutout --out unpacked_cutout
   ```
   - `unpacked_layers/layers_preview.png` を目視し、どの層番号がどの要素かを確かめる（外部エンジンは層名を付けない）。
   - `unpacked_layers/unpack_report.json` で順/逆順の再合成差や、背景層の前景外ドリフト・位置ずれを確認する。
   - 先頭の層が不透明な背景と判定されたときに `unpacked_layers/background_plate.png` が出力される。前景の穴だけに補完背景を使い、外側は元の `base.png` の画素を残す。全層が透過パーツのときは、次の設定例から `assets.background` を省く。
   - `unpacked_cutout/cutout_clean.png` は低アルファごみ（既定 `alpha < 16`）を除去済みで、`mv fx masks` の `op: "image"` にそのまま渡せる。
4. **`fx-shot/0.4` の `assets.background` に渡して描画・比較する**（既にある設定へは `uv run mv handoff register pkt_layers --unpacked unpacked_layers --fx-shot spec.json` で書き込める。`pkt_cutout` も同じ）:
   ```json
   {
     "schema_version": "fx-shot/0.4",
     "output": {"width": 1920, "height": 1080, "fps": 24, "crf": 18},
     "duration_s": 4.0,
     "assets": {
       "base": "base.png",
       "background": "unpacked_layers/background_plate.png",
       "masks": {"subject": {"path": "unpacked_cutout/mask_cutout.png", "feather_px": 1.5}}
     },
     "camera": {
       "keys": [
         {"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5]},
         {"t": 4.0, "zoom": 1.15, "center": [0.58, 0.47], "ease": "in_out"}
       ]
     },
     "layers": {
       "background": {"parallax": 0.25, "inpaint_px": 6},
       "planes": [{"id": "subject", "mask": "subject", "z": 2, "parallax": 1.0}],
       "effects": []
     }
   }
   ```
   `uv run mv fx stills spec.json --times 0 2 4` で最大視差時刻の静止画を確認し、問題なければ `uv run mv fx render spec.json` で書き出す。

## 罠

- **seed を指定できない**: 同じ依頼を再送すると別の絵になる。失敗時は `result.json` と `response_raw.json` の原因を読む前に `--force` で再送しない。枚数の多い制作では、アダプタの `argv` に累計の[上限と台帳](../external-api.md)を足す。
- **マスク編集の境界外変化**: ハードマスク付きでも境界付近の数百画素がわずかに動くことがある。必ず `mv handoff check --job --restore` を通して範囲外を元絵へ戻す。
- **透過元絵の `edit`**: 不透明背景へ合成して送るため、範囲内の半透明画素は背景色と混ざる。範囲外の RGBA 4 チャンネルは `--restore` で元絵とビット単位で一致するが、範囲内で元絵が完全透明だった画素は復元時にアルファ 0 へ戻る。
- **レイヤーの並び順と層名**: 外部エンジンの分解層には名前が付かず、手前→奥・奥→手前の並び順も入力により変わりうる。必ず `layers_preview.png` と `recomposition` の数値を確認する。
- **背景層の全面使用は避ける**: 分解の 0 枚目は画面全体を描き直すため、前景の外でも数階調ほど動くことがある。`unpack` の `background_plate.png` と `fx-shot/0.4` の `assets.background` の両方とも「前景の穴だけ補完背景を使い、外は元の `base` を残す」前提で使う。
- **低アルファごみ**: 切り抜き PNG には目に見えにくい `alpha = 1..15` の画素が残りやすい。`unpack`（既定 `--alpha-threshold 16`）で除去してから `mv fx masks` へ渡す。
- **日本語パス**: Windows 環境の OpenCV は非 ASCII パスを読めないため、`fx` へ渡す作業ディレクトリとファイル名は ASCII にする。
- **詳細リファレンス**: `mv handoff` の仕様は [docs/handoff.md](../handoff.md)、`fx-shot/0.4` の仕様は [docs/fx.md](../fx.md) を参照。
