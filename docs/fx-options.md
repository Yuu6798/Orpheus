# fx の追加の選択（形式・色・動く素材・粒・並列・音のミックス）

fx-shot/0.7 と fx-timeline/0.3 で足した項目、書き出しの形式、区間の並列と使い回し、音のミックスをまとめる。
**どれも書かなければ、絵も書き出しもこれまでと同じ**（0.6 までの spec と 0.2・0.1 の timeline は、版を書き換えずにそのまま読める）。
確かめたのは合成の素材だけで、実作品では通していない（この文書の機能はすべて実験的）。基本の使い方は [fx.md](fx.md)。

| したいこと | 書く所 | 節 |
| --- | --- | --- |
| 直したショットだけ描き直す・何本か同時に描く | `--reuse-shots`・`--jobs` | [区間の使い回しと並列](#区間の使い回しと並列) |
| HEVC・AV1・ProRes・DNxHR・10 bit・HDR の入れ物・EXR・GPU の符号化 | `--format`・`--encoder`・`--color` | [書き出しの形式](#書き出しの形式) |
| LUT・CDL・Lift/Gamma/Gain・トーンカーブ | `look.color` | [色の仕上げ](#色の仕上げlookcolor) |
| 動画を下地にして、マスク・光・深度・字を重ねる | fx-shot の `assets.video` | [動く素材](#動く素材動画の下地マスク深度) |
| 雨・雪・火の粉・煙・光の粒 | `emitter` | [放出する粒](#放出する粒emitter) |
| 被写界深度・動きのぶれ・残像・光彩・回転・揺れ | fx-shot の `camera`・`motion_blur`・`post` | [カメラと画の効果](#カメラと画の効果) |
| セリフの間だけ曲を下げる・音の大きさをそろえる | `mv fx mix`、timeline の `mix` | [音のミックス](#音のミックスmv-fx-mix) |

## 区間の使い回しと並列

`mv fx render`・`mv fx timeline render`・`mv dance render`・`mv overlay` に共通:

```sh
uv run mv fx timeline render P/timeline.json --reuse-shots          # 前回と同じ区間は描かずに使う
uv run mv fx timeline render P/timeline.json --jobs 4               # 4 本の別プロセスで描く（auto も書ける）
```

- `--reuse-shots` は、可逆（FFV1）の区間を `<out>/segments/` に残し、指紋の変わった区間だけを描き直す。指紋に入るのは、その区間に映る
  ショットの設定と素材の sha256・その区間に効くつなぎ・拍・look・cues と、描画に使うコードとライブラリの版。
  曲・crf・ほかのショットの変更では描き直さない。前のショットが xfade や残像で見える区間は、前のショットを変えても描き直す。
- 最後の書き出しは、どの場合も全部のコマを 1 本の符号化器へ順に渡す。だから**結合した動画は、1 本で描いたものと同じバイト列**になる
  （同じ PC・同じライブラリで、`--encoder` がソフトウェアのとき。ハードウェアの符号化は、渡すコマが同じでもバイト列は保証しない）。
- hooks の Python が読むファイルの中身は指紋に入らない（hooks のファイルそのものは入る）。`--force` は動画を作り直すが、`--reuse-shots` と
  一緒なら残っている区間は使う。全部描き直すには `--reuse-shots` を外すか、`<out>/segments/` を消す。
- 区間は、設定ファイルと版ごとに直前の 2 回ぶんだけ残る。1080p の可逆の区間は大きい（絵によって 1 秒あたり数十〜百数十 MB）。壊れた区間は描き直す。
- `--jobs auto` は、CPU の数・空きメモリの 6 割に収まる見積もり・区間の数のいちばん小さいもの。数を書いたときはその数で描くので、
  メモリの少ない PC では小さい数から試す（1 本ごとに素材とライブラリを読み直す）。
- `--hooks` つきの timeline は、hooks が前後のショットも読めるので、どこかを変えたら全部の区間を描き直す（並列は使える）。

Windows の PC で合成のデモ（1920x1080・6 秒・24 fps・4 区間）を 1 回ずつ測った時間。ほかの作業も動いていたので目安。動画はどの組も
1 本で描いたものとバイト単位で一致した。

| 描き方 | 秒 |
| --- | --- |
| 1 本（既定） | 128 |
| `--jobs 4` / `--jobs auto` | 61 / 63 |
| `--reuse-shots` の 1 回目（区間を残す分だけ遅い） | 155 |
| 1 つのショットを変えた後の 1 本 / `--reuse-shots`（1 区間だけ描き直し） | 117 / 41 |

## 書き出しの形式

```sh
uv run mv fx encoders                                                # この PC で実際に符号化できた形式の一覧
uv run mv fx timeline render P/timeline.json --format prores-hq
uv run mv fx timeline render P/timeline.json --format hevc-10 --color pq
uv run mv fx timeline render P/timeline.json --encoder auto          # 使えるハードウェアがあれば使う
```

timeline は `output.format`・`output.encoder`・`output.color` にも書ける（コマンドの引数が優先）。

| `--format` | 中身 |
| --- | --- |
| `h264`（既定） | 8 bit 4:2:0 の MP4。これまでの書き出しそのもの |
| `h264-10`・`h264-422-10`・`h264-444` | 10 bit 4:2:0 / 10 bit 4:2:2 / 8 bit 4:4:4 |
| `hevc`・`hevc-10`・`hevc-422-10` | x265 |
| `av1`・`av1-10` | libaom（遅い） |
| `prores-hq`・`prores-4444` | MOV。4444 はアルファつきで書ける |
| `dnxhr-hqx`・`dnxhr-444` | MOV。10 bit |
| `vp9-alpha` | WebM。アルファつき |
| `ffv1` | MKV。16 bit RGB の可逆 |
| `exr` | half float・線形の連番（音は入らない） |

- 10 bit 以上の形式では、最後の 8 bit への切り捨てをせず、float の画を 16 bit に丸めて渡す。ショットとショットをつなぐ前の 8 bit も
  避けるときは、timeline に `"precision": "float"` を書く。
- `--encoder` は `software`（既定）・`auto`・`nvenc`・`amf`・`qsv`・`videotoolbox`。小さな絵を実際に符号化して使えるか確かめ、
  使えないものを名指したら理由を出して止まる（黙って切り替えない）。ハードウェアは h264・hevc・av1 の 4:2:0 だけで、
  `crf` の目盛りは符号化器ごとに違う。同じ入力でもバイト列が同じとは限らない。
- **HDR の対応範囲**: `--color pq`（HDR10 の入れ物）と `hlg` は、SDR の絵を HDR の入れ物へ正しく写すもの（白 = 203 cd/m²、原色は BT.2020）。
  engine の中の絵は表示の 0〜1 に収まる SDR なので、**白より明るいハイライトは作られない**。HDR の素材の読み込み・動的メタデータ・
  Dolby Vision・表示装置に合わせた調整は無い。`p3` は原色だけを Display P3 へ移す。使えるのは `hevc-10`・`hevc-422-10`・`av1-10`。
- 技術検査（`technical_pass`）は、頼んだ画素の形と色のタグになっているかを復号して確かめる。画質は判定しない。

## 色の仕上げ（`look.color`）

`look` は fx-shot・fx-timeline・動画のショット（0.3）・dance で同じ。`color` は `grade` の前に、書いた順に掛ける。

```json
"look": {"color": [
  {"op": "cdl", "slope": [1.05, 1.0, 0.95], "offset": 0.0, "power": 1.0, "sat": 1.1},
  {"op": "lgg", "lift": 0.02, "gamma": 1.05, "gain": [1.0, 1.0, 0.97]},
  {"op": "curve", "rgb": [[0, 0], [0.25, 0.2], [0.75, 0.8], [1, 1]]},
  {"op": "lut", "path": "looks/film.cube", "amount": 0.7}
]}
```

- `space` は `display`（既定。sRGB で符号化した 0..1）か `linear`。`amount` は元の色との混ぜ具合。
- LUT は `.cube` の 1D と 3D（3D は 8 点の線形補間、`DOMAIN_MIN/MAX` つき）。ファイルの sha256 が指紋に入る。LUT が前提にする色の
  決まり（Log など）は変換しない。
- CDL の彩度と `grade.luma: "bt709"` は BT.709 の係数（0.2126・0.7152・0.0722）。`grade` の既定は従来の BT.601 の係数のまま。
- `assets.icc: "convert"` は、色の画像に入っている ICC プロファイルを sRGB へ変換する。既定（`ignore`）は従来どおり値をそのまま使い、
  sRGB でないプロファイルがあれば注意を出す。深度・マスク・法線は変えない。
- timeline の `compositing: "linear"` は、xfade の重ねを光の量（線形）で計算する。既定は従来どおり表示の値で混ぜる。

## 動く素材（動画の下地・マスク・深度）

`assets.base` の代わりに `assets.video` を書くと、動画の時刻ごとのコマが下地になり、レイヤー・光・深度・マスク・字・look・hooks が
静止画と同じように掛かる（timeline の `{"video": …}` のショットより重いが、できることが多い）。

```json
{"schema_version": "fx-shot/0.7", "duration_s": 4, "output": {"width": 1920, "height": 1080, "fps": 24},
 "assets": {"video": {"path": "clip.mp4", "speed": 0.5, "interpolate": "flow"},
            "masks": {"face": {"video": "face_mask.mp4", "fps": 12},
                      "sign": {"shape": {"type": "polygon", "keys": [
                        {"t": 0, "points": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5], [0.1, 0.5]]},
                        {"t": 4, "points": [[0.5, 0.2], [0.7, 0.2], [0.7, 0.5], [0.5, 0.5]]}]}}}},
 "layers": {"planes": [{"id": "glow", "image": "glow.png", "blend": "screen", "matte": {"mask": "sign", "space": "plate"}}]}}
```

- マスクは `path`（1 枚）・`video`・`frames`（連番）・`shape`（`rect`・`ellipse`・`polygon`・`bezier` を `keys` で動かす）のどれか。
  `channel` と `invert` で使う値を選ぶ。動画の `auto`（既定）は、透けた所が 1 コマでもあれば全部のコマでアルファ、無ければ明るさ
  （透過の ProRes 4444・VP8／VP9 も読む）。連番の `auto` は 1 枚ごとに決まり、透け方が一様な絵は明るさになるので、何も写らないコマの
  ある連番には `"channel": "alpha"` を書く。マスクの追跡（動画から自動で形を追うこと）はしない。
- 下地の `speed`・`fps`・`loop` は、動画のマスク・深度には効かない。上の例は 24 fps の動画を半分の速さで流すので、同じ動画から作った
  マスクに `"fps": 12`（元の fps × `speed`）を書いて合わせる。書き忘れは注意に出る。
- `matte` は、その層を別のマスクの中だけに出す（トラックマット）。`blend` は 13 種類の描画モード、`blend_space` は計算する値。
- `interpolate` はコマとコマの間の作り方。`blend`（既定）・`nearest`・`flow`（オプティカルフロー。推定なので、隠れた所や速い動きは崩れる）。
- **可変フレームレート**: 動画のショットは既定でコマの番号 ÷ fps で引くため、可変の動画では時刻がずれる（注意が出る）。
  timeline の動画のショットは `video.timing: "timestamps"` で、コマの時刻どおりに引ける（`loop`・`fps` とは使えない）。
  一定の fps へ書き直すなら `mv fx clips` の `normalize_bt709`。

## カメラと画の効果

| 項目 | 書く所 | 内容 |
| --- | --- | --- |
| 回転 | `camera.keys[].rotate` | 度。正で絵が時計回り |
| 揺れ | `camera.shake` | `amp_px`・`rotate_deg`・`hz`・`seed`。`level` は強さの折れ線 |
| 画面の端 | `camera.edge` | `stretch`（既定）・`mirror`・`zoom`（はみ出さない分だけ寄せる） |
| 被写界深度 | `camera.focus` | ピントの深さ（折れ線にできる）・ぼけない幅・最大のぼけ。`assets.depth` が必要 |
| 動きのぶれ | `motion_blur` | `shutter_deg` の間の `samples` 個の画を線形で平均する。描く時間も `samples` 倍 |
| 残像・光彩 | `post.echo`・`post.bloom` | look の前。timeline 全体に掛けるなら `effects` |

なめらかなキーのつなぎ（`curve: "smooth"`）は dance の `camera` にも書ける。
timeline の動画のショットの `camera` でも `rotate`・`shake`・`edge` を使える。被写界深度は 1 枚の深度からの近似で、物の後ろに隠れた所は
作れない。

## 放出する粒（`emitter`）

fx-shot の `layers.effects` か、timeline の `effects.emitters`（つないだ後の画の全体）に書く。

```json
"effects": {
  "emitters": [{"id": "rain", "type": "emitter", "preset": "rain", "rate": 900, "gravity": [0, 0.4]},
               {"id": "embers", "type": "emitter", "preset": "embers", "drive": {"audio": "onset", "gain": 1.5}}],
  "echo": {"count": 4, "step_s": 0.08}, "bloom": {"threshold": 0.7, "strength": 0.6}}
```

- `preset` は `rain`・`snow`・`embers`・`sparks`・`smoke`・`dust`・`glow`。値を書けば上書きする: `rate`（毎秒の数）・`lifetime_s`・
  `area`（生まれる範囲）・`velocity`・`spread`・`gravity`・`turbulence`・`size_px`・`grow`・`streak_s`・`color`・`color_end`・`opacity`・
  `fade`・`flicker`・`shape`・`blend`・`start_s`・`end_s`・`prewarm`。
- `drive` は、出る量か濃さを、折れ線（`keys`）か音（`audio`: bass・mid・high・rms・onset。`features` が必要）で動かす。
- 粒は seed と番号から決まり、前のコマを覚えない。どの時刻から描いても同じ絵になる。粒どうし・床との衝突は計算しない。
- 従来の `particles`（等速で画面を回る粒）と `fog` はそのまま使える。

## 音のミックス（`mv fx mix`）

```sh
uv run mv fx mix P/mix.json P/song_mix.wav        # .wav（24 bit）か .flac。隣に測った値の .json
```

```json
{"schema_version": "fx-mix/0.1",
 "tracks": [
  {"id": "music", "path": "music.wav", "duck": {"by": ["voice"], "db": -9}, "keys": [{"t": 0, "db": -20}, {"t": 2, "db": 0}]},
  {"id": "voice", "path": "voice.wav", "start_s": 4.2, "eq": [{"type": "highpass", "hz": 90}], "compressor": {}},
  {"id": "room", "path": "ambience.flac", "loop": true, "gain_db": -18, "fade_out_s": 2}],
 "master": {"lufs": -14, "true_peak_db": -1}}
```

- 順番: 切り出し → 48 kHz → `eq` → `compressor` → `reverb` → 音量（`gain_db` + `keys`）・`pan`・フェード → `duck` → 足し算 →
  `master`（`eq` → `compressor` → `gain_db` → `lufs`）。モノラルは左右に同じ大きさで置く。
- `duck` は、`by` のトラックが `threshold_db` を超えて鳴っている間だけ `db` 下げる（`attack_s`・`hold_s`・`release_s`）。
- `lufs` は、EBU R128 の測定値（ffmpeg の loudnorm）へ全体を同じ倍率で合わせる。`true_peak_db` を超えるときだけリミッターを掛け、
  書いた後に測り直して記録する。届かなければ注意を出す。書かなければ大きさは変えない。
- `reverb` は決まった seed の人工の響き（場所の響きの再現ではない）。
- timeline では、`audio` の代わりに同じ `tracks`・`master` を `mix` に書く。`{"id": "talk", "shot": 2}` は、その番号の動画のショットの音
  （`speed` 1・`loop` なしだけ）。run に `mix.wav` と測定値（`manifest.json` の `mix`）が残る。

## 3D へ渡すカメラの縮小

[`mv fx timeline camera3d`](recipes/image-to-stage.md#手元のタイムラインから変換だけ行う) は、1 台の 3D カメラに移せないものがあると止まる。
移せる範囲へ縮めて書き出すときだけ、何を落とすかを名指す:

| 引数 | すること |
| --- | --- |
| `--allow overlap` | xfade・burn を、入ってくるショットの始まりのカットにする |
| `--allow images` | 同じ大きさの別の画像を、同じ面に置く |
| `--allow video` | 同じ大きさの動画のショットの枠を、同じ面とみなす |
| `--allow depth` | 深度の視差を落とし、基準の面だけを写す |
| `--bake-shake` | cues の `shake` を、位置と寄りのキーに焼き込む（基準の面では落ちるものがない） |

落としたものは結果の `reduced` に並ぶ。カメラの回転（`rotate`）は `roll` になる。

## 透過の重ねだけを書き出す

```sh
uv run mv overlay --transparent --layer lyrics/ --fps 24 --format prores-4444       # 編集ソフトで重ねる素材
```

土台を使わず、重ねるものだけをアルファつき（`prores-4444`・`vp9-alpha`）で書く。別の画に straight α で重ねると、直に重ねたものと
同じになる。`style.glow` のように下の画を明るくする仕上げは、1 つのアルファで近似する。黒の上では直に重ねたものと
同じ光になり、明るい画の上では光が弱くなる（白の上では、直なら白く飛んで見えない色つきの光が、薄い色として残る）。正確な光が要るなら、
土台の上に直に重ねる。`--jobs`・`--reuse-shots` とは使えない。

## 確かめたことと限界

- 既定の経路: リポジトリの出力の金型（fx・fx timeline・dance のデモの全コマ・設定・ffmpeg の引数）が、記録を書き直さずに一致した。
- 使い回しと並列: 合成のショットで、`--jobs`・`--reuse-shots` の動画が 1 本で描いたものとバイト単位で一致した（変えたショットの後も）。
- 形式: 上の表の形式は、同梱の ffmpeg で符号化・復号し、色とタグを確かめた。ハードウェアは Windows の AMD の内蔵 GPU（amf）だけで
  確かめた。nvenc・qsv・videotoolbox は、使えない PC で理由つきのエラーになることだけを確かめた。
- 描く所は CPU だけ（GPU で描く経路は無い）。ハードウェアは符号化だけに使う。
- 粒・揺れ・ぼけ・LUT・ミックスの良し悪しは判定しない。絵と音は人が確かめる。
