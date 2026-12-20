# 既存の動画を背景にして仕上げ直す

**正しい BT.601 系または BT.709 の行列で記録された通常の SDR 映像なら、元の MP4 を直接使う。** 色タグを統一するためだけの中間 MP4 を作ると、余計に一度圧縮される。

この例は既存の映像に 5.2 秒から 0.4 秒だけ光の輪を足す。カットが多くても、再生順を変えなければ動画は **1 ショット** でよい。全編を仕上げるときと、変更区間の外を保つときの手順を下で分けた。

## 1. カットの位置と色タグを調べる

作業フォルダー `P` に元動画のコピー `source.mp4` を置く。動画は設定ファイルと同じフォルダーか、その下に置く。カット抽出と座標一覧は基本環境だけで使える。
描画や色変換には `fx` が必要。未導入ならリポジトリのルートで `uv sync --locked --inexact --extra fx` を実行する。`--inexact` で他の用途のパッケージを残す。
配布版では `uv run --no-sync mv` を `orpheus-mv` に読み替える。

```sh
uv run --no-sync mv inspect cuts P/source.mp4 --out P/cuts.json
uv run --no-sync mv sheet P/source.mp4 --cuts P/cuts.json --guides --units norm --out P/centers.png
```

- `cuts.json` の `video` に元の `width`・`height`（回転後）、表示時刻から求めた `fps` と `frames`、色タグがある。`method.size` は検出用の縮小寸法。`cuts[].frame` は次のカットの最初のコマ（0 始まり）、`time_s` は秒。候補は `centers.png` で確かめる。緩い切り替えは見逃し、閃光も拾う。
- 明滅や激しい動きで 1〜2 コマの候補が多すぎるときは、`uv run --no-sync mv inspect cuts P/source.mp4 --min-frames 6 --out P/cuts.json` で最小ショット長を 6 コマにしてから、上の `mv sheet` に `--cuts P/cuts.json` を渡す。意図した短いカットも省かれうるので、絞り込んだ候補を一覧で確認する。
- 座標だけ見たい場合は `uv run --no-sync mv sheet P/source.mp4 --cuts auto --guides --out P/centers.png` でもよい。中央と演出の時刻で被写体が動くときは `--cuts auto` を `--at 5.2 5.4` に替える。
- `video.matrix` が `smpte170m` / `bt470bg` は BT.601 系、`bt709` は BT.709。前者は OpenCV、後者は FFmpeg に行列を指定して読む。行列と原色・伝達特性は別。タグなし・誤記・HDR などは見た目や素材の仕様を先に確認する。`null` や `unknown` は判定できなかった値。
- 可変 fps で抽出できない、または別途 BT.709・固定 fps の中間素材が必要な場合は [mv fx clips](../fx.md#クリップの下ごしらえmv-fx-clips) の `normalize_bt709` を検討する。SDR の YUV 用で映像だけを変換する。**変換後の動画でカットを取り直す**。元と同じ秒でもコマ番号や SHA-256 は変わりうる。

## 2. 動画を直接指定する

次を `P/timeline.json` として保存。例は 1280 × 720、30 fps、450 コマ。`output` の寸法と fps は `video` から、`duration_s` は `shots` の最後の `end_s`（コマ数 ÷ fps）から写す。端数を丸めず、効果は尺の中に置く。

```json
{
  "schema_version": "fx-timeline/0.2",
  "output": {"width": 1280, "height": 720, "fps": 30, "crf": 16},
  "duration_s": 15,
  "shots": [{"start": 0, "video": {"path": "source.mp4"}}],
  "cues": [{"at": 5.2, "duration_s": 0.4, "kind": "ring", "pos": [0.5, 0.92]}]
}
```

`pos` は出力画面の左上が [0, 0]、右下が [1, 1]。この例は拡縮・移動なしなので元の目盛りを使える。パンやズームを掛けたら、描画後の座標で合わせ直す。`mv fx timeline new` は静止画用のショット設定を受け取るため、ここでは使わない。

```sh
uv run --no-sync mv fx timeline plan P/timeline.json
```

## 3. 全編を書き出すか、区間で保存するかを選ぶ

**A. 全編をまとめて仕上げる**。描画結果の `technical_pass` と `warnings` を読み、`video` に表示されたファイルを下の `FULL/timeline.mp4` に当てる。比較用の `--at` は動画内の秒。`timeline.json` は入力と描画先で役割が違うので上書きしない。

```sh
uv run --no-sync mv fx timeline render P/timeline.json --quiet
uv run --no-sync mv sheet P/source.mp4 --with FULL/timeline.mp4 --at 5.1 5.3 5.5 5.7 --out P/check.png
```

**B. 後から 5〜6 秒だけ差し替えたい**。初版から同じ境界で別々に描き、3 本と設定を保存する。例は 30 fps で [0, 150)、[150, 180)、[180, 450)。境界はコマに合わせ、`--start` は先頭コマ ÷ fps、`--duration` は区間のコマ数 ÷ fps。最後は `--duration` を省くと曲末まで。演出の `at` は全編での秒のまま。

```sh
uv run --no-sync mv fx timeline render P/timeline.json --start 0 --duration 5 --quiet
uv run --no-sync mv fx timeline render P/timeline.json --start 5 --duration 1 --quiet
uv run --no-sync mv fx timeline render P/timeline.json --start 6 --quiet
```

修正時は入力を `P/revised.json` に複製して `pos` などを変更し、中央の 1 本だけ描き直す。`HEAD` と `TAIL` は初版の前後、`MID` は描き直した区間の `run_dir` に置き換える。パスに空白があれば引用符で囲む。

```sh
uv run --no-sync mv fx timeline render P/revised.json --start 5 --duration 1 --quiet
uv run --no-sync mv deliver join HEAD/timeline.mp4 MID/timeline.mp4 TAIL/timeline.mp4 --out P/revised.mp4
uv run --no-sync mv sheet P/revised.mp4 --at 4.97 5 5.3 5.97 6 --out P/seams.png
```

この例のように個別の `timeline.mp4` を渡すときは、前後の順序、寸法、fps、符号化条件、各区間と合計のコマ数を自分でも確認する。ファイル名による連続範囲の検査は `seg_最初_終わり.mp4` 用。余韻やフェード、カメラ移動が境界をまたぐなら、影響する区間をすべて描き直す。

## 4. 音と比較の基準を確認する

`video.path` は映像だけを使う。音も必要なら A の映像 1 本または B の 3 本を [mv deliver join](../deliver.md) に渡すときに `--audio P/music.wav` を付け、全体に一度だけ音を付ける。元動画に音声があれば `--audio P/source.mp4` も使える。音は AAC で再符号化され、既定では頭と末尾にフェードが掛かる。既に音を処理済みなら `--fade-in 0 --fade-out 0` を検討する。

| 比較するもの | 変わる範囲 |
| --- | --- |
| 符号化前の同じタイムラインで、この輪だけを変更 | 効果の有効範囲内。例では 156〜167 コマ。光量や丸めにより差がないコマもありうる |
| A の変更前後を H.264 にして復号した画素 | 予測や圧縮量の配分で、変更した範囲の前後にも差が出うる。差の広さは映像と設定次第 |
| B の同じ分割で中央を交換し、映像を再符号化せず結合した前後の復号画素 | 独立に符号化した互換な前後の区間をそのまま再利用すれば、その区間の画素を保持できる。中央の同じ区間内では輪の外にも差が出うる |

比較元は **同じ分割で作った初版**。任意の完成 MP4 を秒で切るだけでは独立に復号できるとは限らない。元動画そのもの、通しで作った版、音声やコンテナを含むファイル全体の一致は保証しない。目視用の一覧だけでは全コマ一致の証明にもならない。
