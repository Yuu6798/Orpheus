# 譜面から、計算だけで動画を描く

拍ごとに書いた譜面から、踊り、人物、カメラ、景色、動画までを 1 回で作る手順です。
Blender、画像生成、動画生成、モーションキャプチャーは使いません。動きも絵も、このリポジトリの中の計算だけで決まります。成熟度は **実験的** です。

## まず見本を通す

ソース一式と uv 0.13.5 以上が必要です。Python 3.13 の環境を 3 つと、本体の環境を用意します。

```sh
uv sync --locked --extra fx --extra model3d
uv sync --locked --project tools/terpsichore --python 3.13
uv sync --locked --project tools/daedalus --python 3.13
uv sync --locked --project tools/aether --python 3.13 --extra fast
uv run --no-sync python examples/laplace_film/run.py projects/laplace-film --frames 120
```

`projects/laplace-film/video/<run_id>/dance.mp4` ができます。毛糸の髪の人形が、夜の花畑の水の上で踊り始める 2 秒です。
`--frames 120` を外してもう一度実行すると、見本の譜面の全部（18.2 拍、約 9 秒）を描きます。
見本では最後の静止を、両腕を開いて戻す動きに替えています。`--sheet` で指定した譜面や、すでに手で直した譜面は変更しません。
参考までに、描画前後の検査を加える前は、6 コア 12 スレッドの PC でほかの重い作業と同時に動かして、動きと人形ができるまでに約 13 分、全部の 546 コマを描くのに 13〜21 分掛かりました。

| 順番 | 道具 | 作る物 |
| --- | --- | --- |
| 1 | `daedalus build` | 人形の骨格 `plain/bind.npz` |
| 2–3 | `terpsichore dance new` と `run` | 譜面 `dance/dance.json`、運動制限 `dance/profile.json`、骨の動き `motion/target.npz` |
| 4 | `daedalus build` | 髪・袖・裾を揺らし、局所角速度と運動エネルギーを制限した人形 `take/` |
| 5 | `daedalus contact` | 髪と胴の接触を補正した `contact/poses.npz` と `contact/cloth.npz` |
| 6 | `aether shot` | 踊り手について行くカメラ `cameras.json` |
| 7–8 | `daedalus preflight` と `mv gate preflight --strict` | 検査と入力ファイルの照合結果 `gate_preflight/gate_summary.json` |
| 9 | `aether laplace` | 全部のコマ `film/frames_beauty/` と記録 `film/laplace.json` |
| 10 | `mv dance finish` | `video/` の MP4 |
| 11–12 | `model3d` の `check.video_frames` と `mv gate final --strict` | 元の絵と復号したコマの照合結果、動画全体の検査表 `gate_final/report/final_report.json` |

既定の `--gate` ではカメラのコマ数に合わせた姿勢・布の先頭区間、同じ接触計画・カメラ・拍・原画番号とテイクを照合します。
未計測、入力の不一致、検査の失敗があれば描画前に停止します。警告は検査表に残ります。
`--look` は指定したコマだけの下見です。`--no-gate` は前後の検査を省く試作専用で、どちらも検査済みの動画にはなりません。

## 直して、もう一度描く

次のファイルは、手で直したあとは上書きされません。書き換えて同じ命令をもう一度実行すると、変わった所から先だけを作り直します。書き出しと動画の検査は毎回行います。

- `dance/dance.json`: 拍ごとの足・手・腰・止まる所。書き方は [譜面から踊りを作る](../terpsichore-dance.md)。
- `dance/profile.json` で振付の運動制限を、`surface_plan.json` で[接触の補正](../daedalus.md#ボーンごとの距離場で接触を補正する)を調整できます。
- `shot.json`: 画角、回り込み、寄り引き。書き方は [画角と余白からカメラを作る](../aether.md#画角と余白からカメラを作る)。
- `film.json`: 月・空・花・光・レンズ。書き方は [場所・光・レンズを変える](../aether.md#場所光レンズを変える)。
- `finish.json`: 曲の位置と書き出しの画質。書き方は [完成コマに仕上げを掛ける](../dance.md#完成コマに仕上げを掛けるmv-dance-finish)。

自分の譜面と曲を使うときは、最初の実行で渡します。`--offset` は、最初のコマが曲の何秒目かです。

```sh
uv run --no-sync python examples/laplace_film/run.py projects/my-film --sheet my-dance.json --song song.wav --offset 12.0 --size 1080 1920
```

描く前に、全編のうち選んだコマだけを確かめられます。`look/` にできる絵は、全編を描いたときと同じです。

```sh
uv run --no-sync python examples/laplace_film/run.py projects/my-film --look 1 240 480
```

- `--frames 120` は短い試しです。カメラの道も 120 コマに縮むので、本番の構図は `--look` で見ます。
- `shot.json` を手で直したあとは、大きさと長さもその中の `resolution`・`frames` で変えます。
- `film/` と `look/` は、描き直すと前の絵を消します。動画は `video/` の中に実行ごとに残ります。
- `ledger/` にビルドの台帳と接触の距離場を、`cas/` に Laplace の絵と光の測定値を保存します。同じ条件の区間は下見からも再利用できます。道具を更新したあとは、新しいフォルダーで作り直します。

## 自分のキャラクターで描く

[Daedalus](../daedalus.md) の設計書に、動きのファイルを 2 か所で書きます。

```json
"files": {"dance": "target.npz"},
"motion": {"file": "dance", "fps": [60, 1]}
```

1. 自分のキャラクターを 1 回作り、できた `bind.npz` で踊りを作る（`terpsichore dance new … --bind bind.npz`、`terpsichore run`）。
2. `target.npz` を設計書の隣に置き、上の 2 か所と `"recast": true`、`rig.motion_limits`、`rig.preflight` を設定して `daedalus build` で作り直す。瞳・遮蔽物と接触計画の部品名は自分のモデルに合わせる。
3. 上表の 5 以降を順に実行する。見本の骨と部品名は人形専用なので、自分の設定に置き換える。接触補正した [姿勢と布を同じ組で渡す](../aether.md#光を前後から言い当てて描く)。

## できたかどうかを見る

- `motion/report.json` の `choreography.support.failed_frames` が空なら、全コマで靴底の上に体を支えられています。
- `film/laplace.json` の `summary.proof` に、予測で描いたコマと、全部の光を測って描いた絵との差があります。比べる枚数を `--proof 24` などに変えると、保存済みの絵を再利用し、比較用の光は計算し直します。
- [書き出しの表](../gate.md#3d-で描いた動画の書き出しの表mv-gate-final)で終了コード 0 と `status: pass` を確認します。無音の見本には自動で `--no-audio` を付けます。
- 同じ設計書でもう一度描いて `--against` を付けると、全部のコマが同じになるかを照合できます（[結果を確かめる](../aether.md#結果を確かめる)）。
- 動きが踊りとして成り立っているか、絵が良いかは、動画を見て人が決めます。数値の検査に通っても採用を意味しません。

## できないこと

- 目と口は、絵を描き替える表情を読みません。形で動く表情だけです。
- レースやまつ毛を絵の透明で切り抜いた人物は描けません。始める前に止まります。
- 景色は夜の水辺の 1 種類です。色・月・花・風は変えられます。
- 1 本のカットだけを作ります。カットを分けるときは、`shot.json` に別の `shot_id` を付けて別々に描き、[mv deliver join](../deliver.md) でつなぎます。
- 人物は 1 人です。
