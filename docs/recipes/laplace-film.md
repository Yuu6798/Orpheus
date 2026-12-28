# 譜面から、計算だけで動画を描く

拍ごとに書いた譜面から、踊り、人物、カメラ、景色、動画までを 1 回で作る手順です。
Blender、画像生成、動画生成、モーションキャプチャーは使いません。動きも絵も、このリポジトリの中の計算だけで決まります。成熟度は **実験的** です。

## まず見本を通す

ソース一式と uv 0.13.5 以上が必要です。Python 3.13 の環境を 3 つと、本体の環境を用意します。

```sh
uv sync --locked --extra fx
uv sync --locked --project tools/terpsichore --python 3.13
uv sync --locked --project tools/daedalus --python 3.13
uv sync --locked --project tools/aether --python 3.13 --extra fast
uv run --no-sync python examples/laplace_film/run.py projects/laplace-film --frames 120
```

`projects/laplace-film/video/<run_id>/dance.mp4` ができます。毛糸の髪の人形が、夜の花畑の水の上で踊り始める 2 秒です。
`--frames 120` を外してもう一度実行すると、見本の譜面の全部（18.2 拍、約 9 秒）を描きます。
6 コア 12 スレッドの PC で、ほかの重い作業と同時に動かしたときは、動きと人形ができるまでに約 13 分、全部の 546 コマを描くのに 13〜21 分掛かりました。

| 順番 | 道具 | 作る物 |
| --- | --- | --- |
| 1 | Daedalus | 人形の骨格（`plain/bind.npz`） |
| 2 | Terpsichore | 譜面 `dance/dance.json` と、全部の骨の動き `motion/target.npz` |
| 3 | Daedalus | 踊る人形 `take/`。髪・袖・裾の揺れもここで決まる |
| 4 | `aether shot` | 踊り手について行くカメラ `cameras.json` |
| 5 | `aether laplace` | 全部のコマ `film/frames_beauty/` と記録 `film/laplace.json` |
| 6 | `mv dance finish` | `video/` の MP4 |

## 直して、もう一度描く

次の 4 つは、手で直したあとは上書きされません。書き換えて同じ命令をもう一度実行すると、変わった所から先だけを作り直します。

- `dance/dance.json`: 拍ごとの足・手・腰・止まる所。書き方は [譜面から踊りを作る](../terpsichore-dance.md)。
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
- 道具を更新したあとは、新しいフォルダーで作り直します。

## 自分のキャラクターで描く

[Daedalus](../daedalus.md) の設計書に、動きのファイルを 2 か所で書きます。

```json
"files": {"dance": "target.npz"},
"motion": {"file": "dance", "fps": [60, 1]}
```

1. 自分のキャラクターを 1 回作り、できた `bind.npz` で踊りを作る（`terpsichore dance new … --bind bind.npz`、`terpsichore run`）。
2. `target.npz` を設計書の隣に置き、上の 2 か所を足して `daedalus build` で作り直す。
3. `aether shot`・`aether laplace`・`mv dance finish` の順に実行する。命令は台本が画面に出すものと同じ。

## できたかどうかを見る

- `motion/report.json` の `choreography.support.failed_frames` が空なら、全コマで靴底の上に体を支えられています。
- `film/laplace.json` の `summary.proof` に、予測で描いたコマと、全部の光を測って描いた絵との差があります。比べる枚数は `--proof 24` のように変えられます。変えると、全部のコマを描き直します。
- 同じ設計書でもう一度描いて `--against` を付けると、全部のコマが同じになるかを照合できます（[結果を確かめる](../aether.md#結果を確かめる)）。
- 動きが踊りとして成り立っているか、絵が良いかは、動画を見て人が決めます。数値の検査に通っても採用を意味しません。

## できないこと

- 目と口は、絵を描き替える表情を読みません。形で動く表情だけです。
- レースやまつ毛を絵の透明で切り抜いた人物は描けません。始める前に止まります。
- 景色は夜の水辺の 1 種類です。色・月・花・風は変えられます。
- 1 本のカットだけを作ります。カットを分けるときは、`shot.json` に別の `shot_id` を付けて別々に描き、[mv deliver join](../deliver.md) でつなぎます。
- 人物は 1 人です。
