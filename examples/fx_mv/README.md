# fx の歌詞付き MV を最後まで通す例

```sh
uv sync --locked --extra fx
uv run --no-sync python examples/fx_mv/run.py projects/fx-mv-example
```

8 秒・320×180・12fps の合成素材を使い、次を実行します。出力先は新規か空のフォルダに限ります。

1. 120 BPM の強弱を付けた合成音・2 枚の幾何学画像・架空の歌詞を作る。
2. `mv init` → `gate lines` → `apply-edits` → `export remotion-props` で歌詞の入力と時刻を用意する。
3. `mv fx quick` → `timeline new` → 既知の拍格子 → `plan` で 2 カットの映像を組む。
4. Pillow で行ごとの透過 PNG を描き、`gate timeline` で実際に見える時刻を測る。
5. `timeline render` → `overlay` → `deliver join` で音声付きの `master.mp4` を作る。
6. `gate check`・`sheet` → `workflow check` で、現在の入力と出力のつながりを確かめる。

依存の導入後、例の実行には外部スキル・Node・ブラウザー・ネットワークは不要です。Remotion で歌詞層を描く場合はNode・Remotionの依存・ブラウザーとloopback通信を別途用意します。実素材での作り方は [公開レシピ](../../docs/recipes/lyric-mv.md) を参照してください。

縦の同じ接続を確かめるには、別の出力先で `--width 180 --height 320` を付けます。全尺・原寸・欠番なしの外部PNGを無変形で重ねる範囲です。overlay 側で足す影・縁・光・板と一定の不透明度は `workflow check` でも使えますが、この例では通していません。拡縮・時刻移動・フェードは完了になりません。

## 出力

| パス | 内容 |
|---|---|
| `master.mp4` / `master.deliver.json` | 音声付き動画と結合の記録 |
| `workflow.json` / `fx-evidence.json` | fx の計画と照合対象の実ファイル |
| `work/workflow-check/workflow_report.json` | 現在の入力に対する工程の完了確認 |
| `sheet.jpg` | 4 コマを並べた閲覧用画像 |
| `gate_report/` | 未実施の検査も残した機械的な確認 |
| `work/example/` | 実行順、CLI の出力、合成素材の時刻の根拠 |

`--prepare-only` は描画前で止め、工程は `incomplete` になります。完成後にspecが参照する素材・歌詞 PNG・出力を変えたり欠落させたりすると、同じ `mv workflow check PATH/workflow.json` で完了扱いにできなくなります。quickは画像をshotフォルダへコピーするため、この例の描画入力は `shots/01/image.png` などです。入力を直したら関連する段を再実行し、証拠の参照を更新します。`complete` を作るために不足した検査を実施済みと書き換えないでください。

## この例で評価しないこと

音源に歌唱はありません。拍は合成音の既知の強弱、歌詞の確認値は既知の合成表示区間で、人の試聴や自動推定の結果ではありません。`gate lines` は `estimate` のまま残し、`fixture-review.json` に `human_review: not_performed` と `accepted: false` を記録します。PNG の文字の出入りは実測しますが、実曲の同期精度・見た目の良さ・制作速度の改善は評価しません。PNG は外部連番の接続例であり、Remotion 層を検証した実績にも数えません。

出力は Git に入れず、送信・公開もしません。CI も合成素材を一時フォルダで描き、動画をアップロードしません。
