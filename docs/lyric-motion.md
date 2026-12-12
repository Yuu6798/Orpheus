# リリックモーション（mv lyric-motion）

一文字ずつの歌い出しに合わせて、横組み・縦組みの歌詞を透過 PNG 連番に描く。
指定した秒の座標を Python から引き、独自の描画に渡すこともできる。実験的な操作。

## 同じ台本で口と文字を動かす

[合成例](../examples/lyric-motion/timing.json) は表示が 5 文字、歌唱が 6 モーラ。「空」を一度だけ表示し、
口は「そ」「ら」の順に動かす。口と文字の数や開始時刻は一致しなくてよい。
次の例は 640×360、24 fps、60 コマ。日本語を収録した手元のフォントのパスを指定する。

```sh
uv run mv lyric-motion examples/lyric-motion/timing.json --font path/to/Japanese.ttf --size 640 360 --fps 24 --frames 60 --out projects/letters
uv run mv lipsync examples/lyric-motion/timing.json --mouth 640 360 481 220 70 --fps 24 --frames 60 --out projects/song
uv run --extra fx mv overlay --base face.png --layer projects/song/mouth --layer projects/letters --fps 24 --out projects/song-runs
```

下絵は口を描いていない正面の顔を用意し、左右の口角の中点に合わせて (481, 220) と基準幅 70 を決め直す。
文字だけなら 1 行目だけを使う。出力先は新規フォルダ。休符も含め 0 始まりの連番を全尺にわたって作る。
別の出力を混ぜないため、作り直しは別名で実行する。音声の合成や工程の確認は[歌詞付き MV](recipes/lyric-mv.md)を参照。

## 台本と演出

JSON 配列の 1 要素が 1 フレーズ。上に書いた順に重ねる。フレーム n の時刻は n / fps 秒。
歌い出しの少し前から文字が入り、指定の終了に向かって消える。時刻の自動推定は含まない。

| キー | 意味 |
|---|---|
| text, glyphs | 表示文字列と、空白を除いた各文字の時刻（秒、同時可、昇順）。句読点も数える |
| stop | 表示の終了秒。省略時は end を使用。最後の音を読ませたい長さまで確保する |
| x, y, size | 行の中心位置と基準文字サイズ（px）。既定は画面中央、画面高の 1/10。size は文字別の配列も可 |
| mode | 下表の動き。既定は float |
| angle, vertical, spacing, arc | 反時計回りの角度、縦組みの有無、字送り倍率、行端を下げる量（px）。既定は 0、false、1、0 |
| lead, bpm, beat_origin | 出をさらに早める秒数、テンポ、拍の基準秒。既定は 0、120、0 |
| color, outline, trail_color | 文字・縁・残像の色を #RRGGBB で指定。color は文字別の配列も可 |
| trail | 残像がある動きで表示するか。既定は true |
| mora, start, kana | [口形](lipsync.md)用の発音や行の情報を同居させられる。文字の時刻には使わない |

| mode | 動きと使いどころ |
|---|---|
| float / rain | ゆっくり浮く、上から降る。縦の列を交互に出す場面に |
| surge / impact | 横からせり出す、拡大して着地する。繰り返す語では 2 回目の中心をずらす |
| breath / spark | 小さく息づく、粒のように上がる。囁きや語尾に |
| split / tune | 交互に分かれる、ダイヤルのような弧を描く |
| echo | 拍で弾み残像を引く。impact と echo は bpm と beat_origin で拍を調整できる |

## 縦画面などで歌詞を顔から離す

合成前に `--avoid-faces` を付ける。出力画面で避けたい顔の範囲と時間帯を
[`mv gate faces`](gate.md) の `faces.json` で渡す。次は2つの区間の[合成例](../examples/lyric-motion/faces.json)。

```sh
uv run mv lyric-motion examples/lyric-motion/timing.json --font path/to/Japanese.ttf --size 640 360 --fps 24 --frames 60 --avoid-faces examples/lyric-motion/faces.json --out projects/adjusted
```

- 画角を変えたときは新しい画角で投影し直す。枠は左・上・右・下の順で0〜1の画面座標。
  `start` 以上 `end` 未満の秒で有効。顔の時刻と台本は同じ0秒を基準にする。区間を抜くときは両方を同じ分だけずらす。
  `main` と `other` を両方使う。推定枠や手で指定した目・口の枠も対象。自動検出はしない。
- 画面端、顔、先に配置した別の行から取る余白は短辺の4%（整数pxに丸める）。`--face-margin 12` のように変更できる。
  文字の縁と残像も含む行全体の外接枠をコマごとに調べる。全コマに共通で、元の位置から最短の整数移動を選ぶ。
  このため顔が動いても歌詞が回避のために往復しない。
- そのまま置けない場合だけ縦組みと横組みを切り替えて再試行する。文字サイズ、色、時刻、動きの種類、発音は維持する。
  入力順に置くので、全体では空きがあっても収まらないことがある。両方で置けなければ行番号を示して停止する。行の順番、分割、余白などを調整する。
- 出力先の `timing.json` は再配置後の台本。通常の `mv lyric-motion` で再描画できる。
  返り値の `layout.moves` に変更した行（0始まり）と移動量、新しい組み方向を残す。`protected_frames` は有効な枠があったコマ数。
  PNG を `mv overlay` で重ね、`mv gate check` と目視で確認する。配信画面の操作ボタンや文字の読みやすさは別途確認する。

## 別の描画へ渡す

```python
from mv_pipeline.lyric_motion import LyricMotion

line = LyricMotion("空へ", [0.25, 0.75], stop=1.4, x=180, y=180,
                   size=[100, 60], mode="surge", angle=8)
for glyph in line.sample(0.8):
    print(glyph.char, glyph.index, glyph.x, glyph.y, glyph.size, glyph.angle, glyph.opacity, glyph.trail)
```

描画順の値を返す。残像は本文の直前。座標は右・下が正、角度は反時計回りが正。
表示時刻を前後に移動しても同じ値になる。座標は作画サイズ基準のため、解像度を変えるときは位置と大きさを見直す。

## 制作で効いたこと

- 語単位の推定時刻は音源を聴いて直す。発音の粒度と書き言葉のまとまりを切り分け、助詞も意識して置く。
- 長文は短いフレーズに分ける。繰り返しの語は字の拡大と残像で拍を見せ、伸ばす母音では画面に字を残して読める時間を取る。
- 顔や手の動く範囲と文字の重なりを、最大に拡大するコマでも見る。背景と同系色の字は縁を明るくする。
- 字数は Unicode コードポイント単位。合字、ルビ、縦組みの約物の向き、禁則処理は別に設計する。結合文字は事前に正規化する。
  ASCII 以外はフォント指定が必須。空の字形や標準の欠落字形と同じものは検出するが、フォント独自の代替表示までは判別できない。

## 確かめたこと

非公開の歌唱映像 1 本の台本（19 行、182 文字）と同じ位置・テンポ・時刻・演出を与え、全 2,651 コマで
試作と Python API を比較。残像を含む 9,083 回の描画指示について、文字と順序、位置、大きさ、角度、不透明度が一致した。
同じ原画・フォント・描画器で、口形の重みと文字の変形だけを両 API に差し替えた場合は、圧縮前のフル HD 全コマで画素差が 0 だった。
CLI は独立の Pillow 描画。簡易口形や CLI の文字描画と作品の画素一致、歌詞の読みやすさの自動判定は含まない。
別途、合成素材で上の例の口と歌詞を別々に描き、既存の overlay で 60 コマを合成した。

実制作の原画を静止させ、4句を横から縦（540×960）へ移した比較では、画面左の目の推定枠と文字の
重なりが126コマ中93コマから0コマになった。すべてのコマで歌詞を表示し、出力台本だけからの再描画でも
126枚の PNG が一致した。1つの構図での照合で、動く顔や他作品の可読性を保証するものではない。
