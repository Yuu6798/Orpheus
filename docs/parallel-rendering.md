# 動作を直してから描画と中割りをやり直す

実験段階の機能を組み合わせる場合の手順です。各コマンドは別々に起動します。
動作の編集や [時間と部位ごとの統合](dance.md#動作と衣装とカメラの変更を統合する) が済んだら、
[補正と実表面の検査](daedalus.md#ボーンごとの距離場で接触を補正する) をやり直します。
検査が失敗したときや未実施の項目があるときは、描画へ進まず、入力と報告を確認してください。

ここではリポジトリ直下から実行し、合成リグ用の入力を `projects/trial/` に用意したとします。
[カメラの設定と部品ごとの描画](aether.md#部位の重なりと線の太さを保つ) も参照してください。
入力名は例です。各 JSON 内のパスはその JSON がある場所からの相対名です。

| 入力 | 同じ時刻とモデルに揃える項目 |
|---|---|
| `take/`、`motion.npz` | 同じ骨の定義を持つモデルと、体格に合わせて調整した [動作](terpsichore.md)。時刻を持たない `target.npz` の場合は `--motion-fps` に分子と分母も渡す。 |
| `contact.json`、`beats.json` | 受け側と補正する鎖・衣装、接地と虹彩を検査する時刻。虹彩の部品などが不足したら未実施になる。 |
| `project.json` | `daedalus-inbetween/0.3`。全時刻の `"camera":"cameras.json"` と `"poses":"simulation/poses.npz"` を設定する。 |
| `full.json` | 本番用の設計書。`"take":"take"`、`"cameras":"cameras.json"`、`"poses":"simulation/poses.npz"`、`"cloth":"simulation/cloth.npz"` を設定し、`key_plan` と `key_layers` は省く。 |
| `preview.json` | 試写用の設計書。`full.json` に `"key_plan":"curve/keys.json"` を加える。 |

次は 2 ワーカーを試すシェルの例です。事前にルート環境を同期し、仕上げに必要な FFmpeg を用意します。
`set -e` で検査の終了コードが 0 以外なら停止します。描画前の報告だけを確認するときは
[単体の検査](gate.md#描画前の報告を照合するmv-gate-preflight) を使えます。

```sh
set -e
p=projects/trial
uv sync --locked --project tools/daedalus --extra fast
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/daedalus daedalus contact "$p/take" "$p/contact.json" "$p/simulation" \
  --motion "$p/motion.npz" --cache "$p/fields" --backend numba --jobs 2
uv run --no-sync --project tools/daedalus daedalus inbetween "$p/take" "$p/project.json" "$p/curve"
uv run --no-sync --project tools/daedalus daedalus preflight "$p/take" "$p/check" \
  --poses "$p/simulation/poses.npz" --cloth "$p/simulation/cloth.npz" --surface-plan "$p/contact.json" \
  --camera "$p/cameras.json" --beats "$p/beats.json" --keys "$p/curve/keys.json" --strict-keys --surface-backend numba
uv run --no-sync mv gate preflight "$p/check/preflight.json" --strict --fail-on-warn \
  --poses "$p/simulation/poses.npz" --cloth "$p/simulation/cloth.npz" \
  --surface-plan "$p/contact.json" --keys "$p/curve/keys.json" --anchors "$p/curve/anchors.npz" \
  --take "$p/take" --camera "$p/cameras.json" --beats "$p/beats.json"
uv run --no-sync --project tools/aether aether keyflow "$p/preview.json" "$p/filled" --jobs 2
uv run --no-sync --directory "$p/filled" mv dance finish finish.json --out ../movie
```

試写では [表面投影](aether.md#原画と深度から中割りする) に原画と深度をメモリで渡します。
本番も同じ補正と検査を済ませ、全コマを 3D で描きます。

```sh
uv run --no-sync --project tools/aether aether render "$p/full.json" "$p/draw" --backend numba --jobs 2
uv run --no-sync --directory "$p/draw" mv dance finish finish.json --out ../final
```

[合成 120 コマの照合結果](evaluations.md#接触補正から動画までの照合) と、
[背景を分けた後の比較](evaluations.md#背景と動く衣装を分けた場合) では、動作に `--motion "$p/target.npz" --motion-fps 30 1` を使いました。

初回の結果を残し、次の試行は別のフォルダーで行います。動作を直したら、上の順序のまま
使うコマンドに対応する `--reuse` を追加します。原画計画と検査は毎回新しく作ります。
動作の修正時刻 `t` から揺れの出力候補をコマ単位で拾うときは、**2 秒前〜4 秒後** を取り、先頭・末尾で切ります。
現行の 1 秒チャンクは [入力の参照区間](daedalus.md#動作の差し替えと時間窓ごとの再計算) で判定します。
この範囲は揺れ計算に対するものです。原画計画やカメラを変えた際の描画の再利用範囲は、各コマンドで改めて確認します。

| コマンド | 前回の参照先 | 再計算する範囲 |
|---|---|---|
| `daedalus contact` | `--reuse projects/trial/simulation` | 助走・先読みの範囲に変更がある鎖と、受け側や姿勢が変わった群の面補正 |
| `aether render` | `--reuse projects/trial/draw` | カメラ、姿勢、布、照明、効果の履歴などが変わった本番コマ |
| `aether keyflow` | `--reuse projects/trial/filled` | 両端の描画入力や区間内の投影点、顔の保護、揺れの追従、設定が変わった区間 |

時間を測る際は、通常の描画、原画だけを描く場合、前回の引き継ぎを別々に記録します。
`accepted` は常に `false` です。数値の一致だけで絵の採否や中割りを使える範囲は決まりません。

## 並列数を増やす前の確認

既定は 1 ワーカーです。`--jobs` は希望する上限です。空き物理メモリの 60% とワーカーごとの
見積もり、CPU 数、独立した仕事の数で減らします。空き容量が分からない場合は直列です。
比較には端末の `workers` で実際の並列数を確認します。入力を固定し、順番を入れ替えて測ります。
実行時間は成果物の外に記録し、ファイルの相対名と SHA-256 をマニフェストも含めて比較します。

| 試す並列数 | 推奨する前に確認する条件 |
|---|---|
| 2 | 1 と全ファイル一致。描画と中割りの両方で 1 ワーカーの時間を 2 ワーカーの時間で割った値が 1.70 以上になる。目安は 1.70〜1.90 倍。 |
| 4 | 上の条件を満たし、2 と全ファイル一致。スワップを発生させず、1 に対して 3.10 倍以上。目安は 3.10〜3.70 倍。 |
| 6〜8 以上 | 先の条件を満たし、読み取り専用の共有配列を使っても結果が一致する。メモリ帯域の競合で速度が下がらない。 |

[描画の合成試験](evaluations.md#描画の四コマ分割と検証付き再利用) と
[中割りの合成試験](evaluations.md#隣り合う原画の計算と並列数) では短縮率に差がありました。
現時点ではどの入力にも一律に並列数を増やすことは推奨していません。
