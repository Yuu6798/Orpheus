# 既存の動画を背景にして仕上げ直す

**行列が正しい BT.601 系・BT.709 の SDR 動画は直接使う。** 色タグを揃えるだけの再圧縮を省ける。

例では 5.2 秒から 0.4 秒間、光の輪を足す。再生順が同じなら、何カットあっても **1 ショット** でよい。

## 1. カットの位置と色タグを調べる

動画を設定と同じフォルダーかその下にコピーする（例 `P/source.mp4`）。カット抽出と一覧作成は基本環境で動く。
描画・色変換用の `fx` がなければルートで `uv sync --locked --inexact --extra fx` を実行する（他のパッケージも残る）。
配布版では `uv run --no-sync mv` を `orpheus-mv` に読み替える。

```sh
uv run --no-sync mv sheet P/source.mp4 --cuts auto --cuts-out P/cuts.json --guides --out P/centers.png --brief
```

- カット表と一覧は同じフォルダーに別名で保存。`--brief` と `cuts.json` の `video` に回転後の元寸法、fps、コマ数、色タグが出る。`method.size` は検出用の縮小寸法。
- `cuts[].frame` は次のカットの先頭（0 始まり）、`time_s` は秒。閃光の誤検出や緩い切り替えの見逃しは `centers.png` で確認。被写体が動くなら `--cuts auto --cuts-out P/cuts.json` を `--at 5.2 5.4` に替える。
- `video.matrix` の `smpte170m` / `bt470bg` は BT.601 系（OpenCV）、`bt709` は BT.709（FFmpeg で行列指定）。原色・伝達特性は別。未判定（`null`、`unknown`）、誤記、HDR は素材の仕様と見た目を確認する。
- 可変 fps で抽出できない場合や規格統一が必要な場合は [mv fx clips](../fx.md#クリップの下ごしらえmv-fx-clips) の `normalize_bt709` を検討する（SDR の YUV 映像のみ）。コマ番号や SHA-256 が変わりうるので **変換後にカットを取り直す**。

明滅や激しい動きで 1〜2 コマの候補が多い場合だけ、最小ショット長で絞る（例は 6 コマ）。意図した短いカットも省かれうるので一覧で確認する。

```sh
uv run --no-sync mv inspect cuts P/source.mp4 --min-frames 6 --out P/cuts.json
uv run --no-sync mv sheet P/source.mp4 --cuts P/cuts.json --guides --out P/centers.png
```

クロスフェードや黒をはさむ切り替え、色の近い切り替えが落ちるときは、`cuts` に `--method context` を付けて比べる
（[違いと実測](../inspect.md#前後の文脈を見る方式--method-context)。余計な候補が増える素材もあるので一覧で確かめる）。

## 2. 動画を直接指定する

次を `P/timeline.json` に保存。`output` に `video` の寸法と fps、`duration_s` に最後の `shots[].end_s`（コマ数 ÷ fps）を丸めず写す。演出は尺内に収める。

```json
{
  "schema_version": "fx-timeline/0.2",
  "output": {"width": 1280, "height": 720, "fps": 30, "crf": 16},
  "duration_s": 15,
  "shots": [{"start": 0, "video": {"path": "source.mp4"}}],
  "cues": [{"at": 5.2, "duration_s": 0.4, "kind": "ring", "pos": [0.5, 0.92]}]
}
```

`pos` は出力の左上が [0, 0]、右下が [1, 1]。元の目盛りを使い、パンやズーム時は描画後に合わせ直す。静止画用の `mv fx timeline new` は不要。

```sh
uv run --no-sync mv fx timeline plan P/timeline.json
```

## 3. 全編を書き出すか、区間で保存するかを選ぶ

**A. 全編を仕上げる**。`technical_pass` と `warnings` を確認し、`FULL/timeline.mp4` に `video` の値を使う。`--at` は動画内の秒。出力の `timeline.json` で入力を上書きしない。

```sh
uv run --no-sync mv fx timeline render P/timeline.json --brief
uv run --no-sync mv sheet P/source.mp4 --with FULL/timeline.mp4 --at 5.1 5.3 5.5 5.7 --out P/check.png
```

**B. 5〜6 秒だけ差し替える**。初版から 3 区間と設定を保存する。境界はコマに合わせる（例は 30 fps、450 コマ）。`--start` は先頭コマ ÷ fps、`--duration` はコマ数 ÷ fps（省略で曲末まで）。演出の `at` は全編の秒を保つ。

```sh
uv run --no-sync mv fx timeline render P/timeline.json --start 0 --duration 5 --quiet
uv run --no-sync mv fx timeline render P/timeline.json --start 5 --duration 1 --quiet
uv run --no-sync mv fx timeline render P/timeline.json --start 6 --quiet
```

入力を `P/revised.json` に複製して `pos` を直す。`HEAD` と `TAIL` には初版の前後、`MID` には修正版の `run_dir` を使う。空白を含むパスは引用符で囲む。

```sh
uv run --no-sync mv fx timeline render P/revised.json --start 5 --duration 1 --quiet
uv run --no-sync mv deliver join HEAD/timeline.mp4 MID/timeline.mp4 TAIL/timeline.mp4 --out P/revised.mp4
uv run --no-sync mv sheet P/revised.mp4 --at 4.97 5 5.3 5.97 6 --out P/seams.png
```

順序、寸法、fps、符号化条件、各区間と全体のコマ数を確認する。名前からの連続性検査は `seg_最初_終わり.mp4` 用。余韻・フェード・カメラ移動が境界をまたげば、影響する全区間を描き直す。

## 4. 音と比較の基準を確認する

`video.path` は映像のみ。音は [mv deliver join](../deliver.md) で A の 1 本か B の 3 本にまとめて付ける。`--audio P/music.wav`（元の音なら `--audio P/source.mp4`）で AAC に再符号化する。既定の前後フェードが不要なら `--fade-in 0 --fade-out 0`。

| 比較するもの | 変わる範囲 |
| --- | --- |
| 符号化前に輪だけを変更 | 156〜167 コマの範囲内。光量や丸めで差がないコマもある |
| A を H.264 で再符号化して復号 | 予測や圧縮量の配分で前後にも差が出うる。広さは映像と設定次第 |
| B の中央を交換し、再符号化せず結合して復号 | 独立に符号化した互換な前後の区間を再利用すれば、その画素を保てる。中央の区間内は輪の外にも差が出うる |

B の比較元は **同じ分割で作った初版**。完成 MP4 の秒指定の切り出しは独立に復号できないことがある。元動画や通し版、音声・コンテナまでの一致は保証しない。一覧だけでは全コマ一致も証明できない。
