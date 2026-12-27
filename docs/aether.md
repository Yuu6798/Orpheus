# Aether で背景と人物を描く

## 描画方式の選び方

| 作りたいもの | 使う命令 | 次の工程 |
| --- | --- | --- |
| 人物を別に描き、手前にある背景の物体で人物を隠す（パターン2） | `aether stage` で背景と遮蔽深度を作る | 人物の色と深度を加えて `mv dance passes` |
| 背景・人物・光や霧を同じ空間で描く（パターン3） | `aether bake` で人物を粒子に変え、`aether render` で一緒に描く | 連番と `finish.json` を `mv dance finish` に渡す |

ソース一式と uv 0.13.5 以上が必要です。Aether は専用の Python 3.13 環境で CPU を使います。
以下の例はリポジトリ直下で実行し、デモの素材を使います。出力には新規か空のフォルダーを指定します。
自分の素材を使うときは [設計書と各入力の仕様](../tools/aether/README.md)を参照してください。
`aether-spec/0.1` のパスは設計書と同じフォルダーを起点に `/` で区切ります。

## 合成素材で両方式を試す

```sh
uv sync --locked --project tools/aether
uv run --no-sync --project tools/aether aether demo projects/aether-demo
```

`projects/aether-demo/render/aether_viewer.html` を開き、左右の仕切りを動かして色と深度を比較します。
光球が人物の前後を通る 16 コマです。視点を変えるときは `cameras.json` を編集して描き直します。
`demo.json` の `checks` には背景、人物の粒子化、単一空間の描画を検証し、再生成した結果が残ります。

本体の環境も用意済みなら、次の 2 行で両方式を動画にできます。
`--directory` で各設計書の置き場所から `mv` を起動し、照合対象の外へ書き出します。

```sh
uv run --no-sync --directory projects/aether-demo mv dance passes dance.json --out ../aether-passes
uv run --no-sync --directory projects/aether-demo/render mv dance finish finish.json --out ../../aether-finish
```

## 背景と遮蔽深度を書き出す

```sh
uv run --no-sync --project tools/aether aether stage projects/aether-demo/spec.json projects/aether-stage
```

`room` は背景の色、`room_depth` は手前が白の 16bit PNG、`stage_light.json` は照明の候補です。
`stage_passes.json` の背景要素に人物の `char` と `char_depth` を加え、カメラ・コマ番号・`depth_range_m` を揃えます。
`dance.json` に `depth_occlusion` を指定すると、両方の深度があるコマで人物の見える割合が距離差に応じて変わります。
デモの `passes.json` と `dance.json` が設定例です。

カメラの真横や真下にあり、ぼけを含めても視野に届かない近接粒子は自動で除きます。
さらにカメラの手前を横切る物を消したいときは、設計書の `lens` に `"near_clip_m": 0.3, "near_fade_m": 0.1` などを加えます。
この例では各コマで 30 cm より近い粒子を除き、40 cm で元の不透明度に戻します。深度を記録する `depth_range_m` は変わりません。人物や霧にも効くため、実際の画角で距離を調整します。

## 人物の粒子を作る

```sh
uv run --no-sync --project tools/aether aether bake projects/aether-demo/spec.json projects/aether-demo/rebake
```

`take/model.npz` と `materials.json`、塗膜から `splats_static.npz` を作ります。
上の例で新しく作った粒子を使うには、同じ場所に設計書を複製し、`splats_static` を `rebake/splats_static.npz` に変えます。
デモの元の設計書は `bake/splats_static.npz` を参照します。この項目を省くと描画時に粒子を作ります。

試写では `bake.preview` に `{"part_prefixes": ["hair_back."], "density_scale": 0.25}` などを指定し、別の出力先にベイクできます。
部位名の先頭が一致する面のうち、開いた境界辺を持つ面とフェザーは元の密度を保ちます。試写用の粒子を使うと `render.json` に `preview: true` が残ります。

## 同じ空間で描画する

```sh
uv run --no-sync --project tools/aether aether render projects/aether-demo/spec.json projects/aether-render
```

`frames_beauty` に仕上げ用の RGB 連番、`frames_depth` に遮蔽深度、`aether_viewer.html` に両者の比較画面ができます。
`finish.json` は描画先のフォルダーで使います。仕上げの動画は検証対象の外へ書き出してください。

顔の手前だけ光粒を抑えるには、`fields` の `bokeh_motes` に `"face_guard": {"part": "head", "radius_m": 0.135, "fade_m": 0.07}` などを設定します。
部位名は実際の素材に合わせます。変形後の部位の重心を追う円の中で、手前の光粒の不透明度を下げるため、深度も変わる場合があります。
人物側のハイライトは設計書直下の `"character_light": {"highlight_knee": 0.85}` で圧縮できます。背景と光粒の明るさは保たれます。

### 高速版を使う

通常は NumPy で描きます。人物の変形と粒子の重ね合わせに Numba を使う場合は、次のように実行します。

```sh
uv sync --locked --project tools/aether --extra fast
uv run --no-sync --project tools/aether aether render projects/aether-demo/spec.json projects/aether-fast --backend numba
```

初回はコンパイルの時間が掛かります。再生成は `render.json` と `manifest.json` に記録した実装を使います。高速版で凍結した出力の復元時も `uv sync` に `--extra fast` を付けてください。

### 姿勢などを直したコマだけ描き直す

```sh
uv run --no-sync --project tools/aether aether render projects/aether-demo/spec.json projects/aether-edited --reuse projects/aether-render
```

前回の出力を作ったあと、元の設計書や姿勢を編集して実行します。前回の出力内にある `source` は残しておきます。出力先には別の空のフォルダーを指定します。

同じ実装と環境で検証できた `render` の出力またはその凍結先を使います。`render.json` の各コマの `input_sha256` が一致すると、カラーと深度を一緒に写します。人物の粒子、姿勢、表情、カメラ、背景、光学・照明と効果の設定が判定に入ります。`ribbon_trail` がある場合は軌跡のためにカメラ全体を照合します。写した数は実行結果の `reused` に出ます。指定しても作品の出力や再生成の手順は変わりません。

NPZ の配列を行優先から列優先へ変えると、同じ数値でも浮動小数点の加算順序が変わり、深度の丸めに影響する場合があります。判定には数値と配列のメモリ配置を含めます。

## 出力を照合する

```sh
uv run --no-sync --project tools/aether aether verify projects/aether-demo/render --spec projects/aether-demo/spec.json
```

`manifest.json` のある工程の出力か、`freeze.json` のある凍結先を指定します。
`--spec` を付けると元の設計書と入力も照合します。検査結果は標準出力の JSON で確認します。
作品の採否は人が決めます。マニフェストとレポートの `accepted` は常に `false` です。

## 別の場所に再生成する

```sh
uv run --no-sync --project tools/aether aether replay projects/aether-demo/spec.json projects/aether-demo/render projects/aether-replay
```

元の出力と同じ工程を実行し、マニフェストを含む全ファイルをバイト単位で比較します。
同じ実装と環境で照合してください。終了コードは成功で 0、再生成の差異で 1、入力・検証エラーで 2 です。

## 入力と結果を凍結する

```sh
uv run --no-sync --project tools/aether aether freeze projects/aether-demo/spec.json projects/aether-demo/render projects/aether-frozen
```

再生成が一致したときだけ、`take` に結果と入力の控え、`src/aether` に実装を保存します。
依存パッケージは `uv.lock` から復元します。凍結先を移したら、そのフォルダーで `uv sync --locked --no-dev`、
`uv run --no-sync aether verify .` の順に実行します。
