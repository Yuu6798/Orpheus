# fx（演出エンジン）

成熟度は操作ごとに、実制作検証済みと実験的を分ける。[確認範囲と残条件](maturity.md) / `orpheus show ID` を参照。

1 枚絵（と任意の深度・マスク）から、**カメラ・空間レイヤー・局所光**で動画を作る。同じ素材・同じ区間で
「現行版 / レイヤー / 局所光 / 両方」を並べて比べるための道具で、CLI と設定ファイルだけで動く。
仕上げに、実制作と同じ式の**色調整・周辺減光・粒状感（look）**を全版に掛けられる（任意。[look](#look色調整周辺減光粒状感)）。
いくつものショットは **fx-timeline** でカット・クロスフェード・黒から上げる・フラッシュ・焼け抜けでつないで 1 本にできる（[timeline](#timeline複数のショットをつなぐfx-timeline02)）。
炎・刃の火・火の粉・灯の点灯・稲光・雨・暖色の光・形に集まる光の粒・山場の火花と衝撃の輪など、作品ごとの演出は、timeline の **hooks** で掛ける部品（`fx.fire`・`fx.sky`・`fx.accent`・`fx.particles`・`fx.impact`）がある（[演出の hooks](#演出の-hooks火空と天気明かり)）。
一枚絵からすぐ描ける一式（spec・timeline・hooks・plan.md）は `mv fx quick` が組む（実験的。手順と罠は [一枚の画像から動画](recipes/one-image.md)）。

- **深度とマスクは任意**: 必須の素材は基準画像（`assets.base`）だけ。深度やマスクが無いと、それを使う機能（深度視差、plane、受光マスクつきの局所光）が使えないだけで、カメラ・look・timeline・hooks はそのまま動く。
- 決定論: 同じ spec・seed・環境（ライブラリ版）なら同じフレーム。LLM もネットワークも使わない。
- **設定形式**: 設定スキーマ `fx-shot/0.3`（`fx-shot/0.2`・`fx-shot/0.1` の spec もそのまま読める）は `contracts/` の外（`src/mv_pipeline/fx/`）にある。実制作の確認状況とは別に版を管理する。`contracts/` への昇格はユーザー承認が要る。
- **採点しない**: `technical_pass` は構造検査、`accept` は人間の判定。fx は絵の良し悪しを自動判定しない。
- 既存の `mv init / render / verify …`（Remotion 経路）は変えない。fx は別系統で、`project` 引数も `project_lock` も持たない。

## 準備

```sh
uv sync --locked --extra fx        # opencv-python-headless を追加（fx 系コマンドだけが使う）
uv sync --locked --extra analysis --extra fx    # analysis も使うなら両方（uv sync は指定外の extra を外す）
```

**開発者へ**: fx のテスト（render / light / layers / runs / compare / demo ほか）は opencv が前提で、`--extra fx` で同期していない環境では
`pytest.importorskip("cv2")` で**黙って skip され、緑のまま終わる**。fx に触れたら必ず `uv sync --locked --extra analysis --extra fx` の環境で `uv run pytest` を回す（CI は `--extra fx`）。

fx が要るもの: opencv（上記 extra）、ffmpeg（PATH のもの、無ければ imageio-ffmpeg 同梱版。**ffprobe は不要**）。
extra が無いと fx 系コマンドは「`uv sync --locked --extra fx` を実行してください」で止まる（`fx accept` と `fx legacy` は opencv 不要）。

## 5 分で試す（合成素材）

```sh
uv run mv fx demo projects/fxdemo                     # 素材と spec.json を作る（960x540・10 秒・24fps）
uv run mv fx stills projects/fxdemo/spec.json --times 0 5 9.5       # 行=時刻・列=版の静止画シート（速い）
uv run mv fx render projects/fxdemo/spec.json         # 4 版の MP4 + 2x2 グリッド。projects/fxdemo/fx_runs/<run_id>/
uv run mv fx accept projects/fxdemo/fx_runs/<run_id> --variant both --decision accepted --by NAME
```

デモは暗い夜景に白い炎を掲げた人物。炎は手の上にあり（`emitter.attach = subject`）、光は対象物ごとに違う当たり方をする: 手・袖・顔・肩の炎側が明るく、人物の反対側や遠い裾は暗いまま、輪郭光が炎側の縁に出て、地面には炎の真下に縦長の反射が出る。霧は人物の後ろ、火の粉は前、カメラはゆっくり寄る。深度の人物の境界は人物マスクの羽根と同じなだらかさ（それより広げない。硬い段差だと深度視差で手や袖の輪郭が二重に見える）。
素材はすべてプログラムで描いた合成物（実作品の素材は使わない）。`projects/` は `.gitignore` 済みなので、素材も動画も Git に入らない。
既定のデモ spec には look を入れない（光とレイヤーの見え方をそのまま確かめるため）。`mv fx demo DIR --look` で夜向けの look の例を足した spec を作れる（素材は同じ）。

## 版（variants）

| 版 | 内容 |
|---|---|
| `base` | カメラ + 深度視差のみ。実制作の z/c/par 型ショット（現行版）に相当 |
| `layers` | base + plane（マスクで切った人物など）と effects（霧・火の粉）。光なし |
| `light` | base + 局所光。plane / effects なし |
| `both` | 全部 |

spec に `layers`（plane も effects も空）や `lights` が無ければ、その機能はどの版でも無効。版名と MP4 は残り（グリッドの枠も固定）、
manifest に `"empty": true` と理由が記録され、グリッドのラベルに `[no-op]` が付く（base と同じ映像であることを読み違えないため）。
spec に `look` があれば**全 4 版に同じ look が掛かる**（版は増えない）。base は「カメラ + 実制作の調色」に近づき、`features` に `look` が載る。

## spec（fx-shot/0.3）

素材パスは **spec ファイルのあるディレクトリ基準の相対パス**（`io.safe_path` で逸脱を拒否）。検証は JSON Schema 2020-12
（`src/mv_pipeline/fx/fx_shot.schema.json`）。トップレベルは未知の鍵を拒否するが、**`x_` で始まる鍵はどの階層でも許す**（作品ごとの試行用。描画には使われない）。

0.3 は 0.2 にカメラの視野の取り方（`camera.frame`・`clamp`・`punch`）と顔の枠（`faces`）を足した版（[カメラの視野と顔の枠](#カメラの視野と顔の枠fx-shot03)）。
0.2 は 0.1 に深度視差の項目（[深度視差](#深度視差fx-shot02)）を足した版。`"schema_version": "fx-shot/0.2"`・`"fx-shot/0.1"` の spec はその版の schema
（`fx_shot_0_2.schema.json`・`fx_shot_0_1.schema.json`）で検証してから 0.3 の正規形にそろえ、新しい項目は既定値（元の版と同じ絵になる値）で埋める。
0.1 の spec の絵は 0.2 の実装でもバイト単位で同じ（合成素材と段階 1 の実素材の 80 コマで確認）。0.2 と 0.1 の spec とデモの絵は、0.3 の実装でもバイト単位で同じ
（合成素材 4 つと段階 1 の実素材の 0.1・0.2 の spec の 96 コマ、fx-timeline のデモの 29 コマで確認）。新しい版の項目を古い版の spec に書くと、未知の鍵として拒否する。

```json
{
  "schema_version": "fx-shot/0.3",
  "output": {"width": 1920, "height": 1080, "fps": 24, "crf": 18},
  "duration_s": 10.0, "seed": 7,
  "audio": {"path": "audio.wav", "offset_s": 0.0},
  "assets": {"base": "base.png", "depth": {"path": "depth.png", "near": "white"},
             "masks": {"subject": "mask_subject.png", "ground": {"path": "mask_ground.png", "feather_px": 6}}},
  "camera": {"keys": [{"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5]},
                      {"t": 10.0, "zoom": 1.08, "center": [0.52, 0.48], "ease": "in_out"}],
             "parallax_px": 12, "parallax_dir": [1, 0]},
  "layers": {"background": {"parallax": 0.4, "inpaint_px": 8},
             "planes": [{"id": "subject", "mask": "subject", "z": 2, "parallax": 1.0, "drift_px": [0, 0]}],
             "effects": [{"id": "fog", "type": "fog", "z": 1, "color": [170, 175, 200], "opacity": 0.35, "scale": 0.25, "drift": [0.01, 0.0], "parallax": 0.6},
                         {"id": "embers", "type": "particles", "z": 3, "count": 140, "color": [255, 170, 80], "size_px": [1.5, 4.0], "velocity": [0.0, -0.06], "flicker": 0.4, "parallax": 1.3}]},
  "lights": [{"id": "white_flame", "type": "point", "position": [0.64, 0.42], "color": [230, 236, 255], "radius": 0.45,
              "intensity": [{"t": 0.0, "v": 0.0}, {"t": 1.0, "v": 1.2}, {"t": 10.0, "v": 0.9}],
              "flicker": {"amount": 0.12, "hz": 5.0}, "emitter": {"size": 0.03, "glow": 0.6, "attach": "subject"},
              "receivers": [{"mask": "subject", "gain": 1.0, "rim": 0.5}, {"mask": "ground", "gain": 0.6, "reflection": 0.5}],
              "depth": 0.7, "depth_falloff": 0.25}]
}
```

- 必須は `schema_version`・`output.width/height`・`duration_s`・`assets.base`。他は任意（未指定の機能は無効）。出力寸法は偶数。
- `overlays`（任意）: 描画の中で重ねる透過レイヤー（歌詞の連番・題字のカード）。[spec の中で重ねる](#spec-の中で重ねるoverlays)。無ければ従来とバイト単位で同じ出力。
- `look`（任意）: 最終フレームの色調整・周辺減光・粒状感。0.1 のときに版番号を上げずに足したので、0.1 の spec でも使える。座標規約は上の元画像基準ではなく**出力画面基準**（下の look 節）。無ければ従来とバイト単位で同じ出力。
- 座標（`light.position`・`camera.center`）は**元画像（基準画像）の正規化座標**（0..1）、長さ（`light.radius`・`emitter.size`）は**元画像の幅**が基準。
  出力と縦横比が違うときは cover で中央に合わせて切るが（切った割合は warnings に残る。黙って切らない）、座標は切った後の画面ではなく元画像で解釈して出力画素へ写す。
  そのため同じ spec を 16:9 と 9:16 で描いても、光やカメラの中心は元画像の同じ画素・同じマスクに対する同じ位置に乗る（半径も元画像の幅の同じ割合）。カメラが動いても光と対象は一緒に動く。
- `emitter.attach`（任意）: 光点が載る層。`layers.planes` の id か `"background"`。未指定なら**光点の影響半径（`size`×4）内に不透明部分（alpha > 0.5）を持つ plane のうち z が最も前のもの**
  （z が同じなら宣言の後ろ）、なければ背景。載った層と同じカメラ変換で動き、その層の画素の上に描かれる（自分の層には隠れず、その層より後ろの霧や火の粉にも覆われない。
  手前の plane や z が前の effects には覆われる）。plane に載った光点も `light` 版と同じソフトニーを通すので、`light` 版と `both` 版で芯の見え方がそろう（受光と光点が重なる画素も、受光と合わせて 1 回のソフトニーで作る。二重に掛けない）。`"background"` は予約語で plane の id に使えない。
- 時間は秒で、**ショット時刻**（spec の時間軸）。`--start` で区間を切って描いても、同じ時刻は同じ絵になる。色は sRGB 0〜255。`ease` は `linear | in | out | in_out`。
- 光の `intensity` のキーは、曲の打点から `mv audio keys` で作れる（稲妻の明滅。その光のキーだけを置き換えた spec を隣に書く。[audio](audio.md#光の強さのキーmv-audio-keys)）。
- マスクとデプスは基準画像と同じ縦横比（誤差 1%）。RGBA のマスクは alpha が一定でなければ alpha、一定なら輝度を使う（切り抜き PNG をそのまま使える）。深度は 2〜98 パーセンタイルで正規化（外れ値で潰れない）。`near` は白が手前か黒が手前か。**ほぼ一定の深度画像は情報が無いので使わない**（warnings に記録し、深度視差も `light` の `depth` ゲートも無効になる。警告と描画が一致する）。
- 整数の項目（`output.width/height/crf`・`seed`・particles の `count`・look.grain の `size_px/frames/seed`）は `120.0` のように小数部が 0 の数も受け付けて整数にそろえる（`120` と同じ正規形・同じキャッシュ key）。小数部があれば拒否。
- 参照切れ・id 重複・キーの `t` が昇順でない・奇数の出力寸法は拒否。`depth` を指定したのに `assets.depth` が無い等は無視して warnings に記録する。

## 描画モデル

合成はすべて線形光の float32 で行い、最後に 1 回だけ sRGB の uint8 へ戻す（spec に look があるときだけ、その直前で float の sRGB に符号化して [look](#look色調整周辺減光粒状感) を掛ける）。

**カメラ** — keys を補間して zoom・center（元画像の座標）を得る（区間の曲線は到達側キーの `ease`）。plane ごとに視差 p を取り、
`zoom_p = z0·(zoom(t)/z0)^p`（対数空間。常に正）、`center_p = c0 + (center(t) − c0)·p`（z0・c0 は最初のキー）、さらに `drift_px × t`。最初のキーの状態では全 plane が重なる。
p=1 はカメラそのもの、p=0 は z0 のまま。zoom を線形に p 倍する式（`z0 + (zoom − z0)·p`）はズームアウトで p > 1 の plane のスケールが 0 や負になり、plane が潰れて反転するため使わない（両者の差が小さいのは zoom の変化が小さいときだけ: デモの 1.0→1.08 で最大約 1.2px。1→2 で p=0.4 だと背景の倍率は 1.40 から 1.32 に変わるので、ズームの大きい spec は見た目が変わる）。
深度視差（`parallax_px > 0` かつ深度あり）は `parallax_px × (W/1920) × s(t) × (D − pivot) × parallax_dir` の変位で、s(t) は **0→1 を in_out で**（t=0 で恒等。ショット全体の振れ幅は `parallax_px × (D − pivot)`。pivot の既定は 0.5）。このため t=0 では、`parallax_px > 0` でも base 版は元画像どおりで、layers 版（光なし）とほぼ一致する（人物の背後の穴埋めの帯を除く）。
0.2 では keys の `depth_shift`・`dolly` で、始まりから動いている視差や寄り・引きも書ける（[深度視差](#深度視差fx-shot02)）。

**レイヤー** — background は全 plane マスクの和集合（`inpaint_px` で膨張）を cv2.inpaint（TELEA）で埋めた板。plane は基準画像 × マスク。
z の小さい順に背面から合成し、effects も z で挟む（霧 z=1 は人物 z=2 の後ろ、火の粉 z=3 は前）。
霧は seed から作った周期ノイズを drift とカメラ移動でずらして重ねる。火の粉は位置を `(x0 + velocity·t + カメラ移動·parallax) mod 1` でフレームごとに状態なしで計算し、加算で描く。

**局所光**（基準画像空間・カメラの前） — 光の場 `L = color × I(t) × flicker(t) × falloff(r)`。`r` は光源からの距離を元画像の幅で割ったもの、
`falloff = 1/(1+(r/(0.25R))²) × clamp(1−(r/R)⁴, 0, 1)²`（`r ≥ R` で厳密に 0）。受光マスク `M` の内側だけが照らされる。

| 項 | 内容 |
|---|---|
| diffuse | `基準画像 × L × gain × M × 4.0`（面の明るさに比例するので全体の明るさ変更にならない） |
| rim | マスクの内側の輪郭帯 × `L × rim` × 光源の向きの重み。輪郭に光が回る |
| reflection | 縦に潰した距離（dy×0.10）・半径 0.18R の鋭い falloff。光源の真下に出る**縦長の筋**の照り返し（霧の塊のように広がらない） |
| emitter | 光源位置のガウスの光点と裾（半径 4×size で厳密に 0）。layers のある版では `attach` の層に載る（上の `emitter.attach`） |
| depth | `exp(−((D−depth)/depth_falloff)²)` を受光に掛ける（光と同じ奥行きの面だけ） |
| flicker | `1 + amount × (0.6 sin(2π·hz·t+φ1) + 0.4 sin(2π·hz·2.37·t+φ2))`、φ は seed から。負にしない |

最後に 0 未満を切り、0.8 以上を緩やかに圧縮する（ソフトニー `x − d²/(d+0.2)`、d = max(x−0.8, 0)）。
**局所性の保証**: 受光マスクが 0 で emitter の影響半径の外の画素は、光なしの版と**ビット単位で同じ**値になる。

**plane と背景への振り分け**（layers がある版） — plane は**すべての受光**を受ける。背景は plane のマスクを除いた受光だけを受ける
（人物の形の光が、視差でのぞいた背景に残らない）。このため、**受光マスクどうしが重なる画素は両方の受光が足される**
（例: 地面マスクが人物の足元に重なると、光の版では人物の足元が二重に照らされる）。マスクは重ねない作り方を勧める
（デモの地面マスクは人物の輪郭の内側で 1→0 に落としてある）。

## カメラの視野と顔の枠（fx-shot/0.3）

```json
"camera": {"keys": [{"t": 0, "zoom": 1.66, "center": [0.5, 0.9]}, {"t": 1.46, "zoom": 1.7, "center": [0.5, 0.9], "ease": "in_out"}],
           "frame": "source", "clamp": true, "punch": {"amount": 0.1, "duration_s": 0.4}},
"faces": [{"box": [0.455, 0.574, 0.553, 0.744]}]
```

- `camera.frame`（既定 `cover`）: 視野をどこから取るか。
  - `cover` は 0.2 までと同じで、出力の縦横比で元画像の中央を切った範囲の上をカメラが動く。縦の出力に横の絵を使うと、左右は中央の帯の外へ出られない。
  - `source` は元画像の全体が板で、`center`（元画像の正規化座標）を縦にも横にも端まで動かせる。縦の出力で横の絵を左右に追うときに使う。
  - zoom 1 はどちらも「元画像に収まる、出力の縦横比のいちばん大きい視野」。`source` は実制作の縦のレンダラの視野の取り方と同じ。
  - `source` の板は元画像そのもの。出力より大きい元画像は、zoom 1 の視野が出力と同じ画素になるまで先に縮める（縮める warp で荒れないように）。zoom 1 でも出力より小さい元画像は、拡大の注意を出す。
  - `source` は `layers`（planes・effects）と `lights` とは一緒に使えない（今は。平らな描画と深度視差だけ）。
  - 深度視差の[画面の端の検査](#深度視差fx-shot02)も、板（元画像の全体）の端で比べる。視野の外でも板の中を引くなら注意は出さず、板が出力より狭い向きでは、板の端の外を引けば注意を出す。
- `camera.clamp`（既定 false）: 視野を画像の中に止める（`center` を内側へ寄せる。実制作と同じ）。止めないと外は端の画素を伸ばして埋め、注意を出す（0.2 まで）。
- `camera.plate`（既定 `fit`。`frame: source` のときだけ書ける。2026-11-27 に足した）: 板の細かさ。
  - `fit` は上のとおり、出力より大きい元画像を zoom 1 の視野が出力と同じ画素になるまで縮めた板。寄るとその板を引き伸ばすので、寄りは元画像の細かさを使えない（zoom 2 なら縮めた板の 2 倍）。
  - `full` は元画像の画素のままの板。寄りは元画像の画素から引く（元画像の 1 画素が画面の zoom × cover 画素）。視野が出力より広いコマ（倍率 < 1）は、そのコマの倍率まで面積平均（`cv2.INTER_AREA`）で縮めてから平行移動だけで写す（双線形で縮めると細かい模様がちらつくため）。倍率 1 の前後で絵は跳ばない。
  - 視野・`clamp`・`punch`・顔の枠・hooks の `view` の写し方は `fit` と同じ（合成の絵で `view.point` の差 0.75 画素以内）。深度も同じ倍率で縮めて使う。
  - `plate` を書かない spec と `fit` の spec は正規形に `plate` を残さないので、絵もキャッシュ key も以前と同じ。`fx-shot/0.2`・`0.1` には書けない。確かめたのは合成の絵だけ（`tests/test_fx_plate_full.py`）。
- `camera.curve`（既定 `ease`。2026-11-28 に足した）: keys のつなぎ方。`ease` は今までどおり区間ごとに到達側のキーの `ease` で直線に補う。
  `smooth` は `ease` を使わず、zoom の対数と `center` を、すべてのキーを通って速さが続く曲線（`timeline.SmoothCurve`。区間ごとの 3 次 Hermite）でつなぐ。
  - zoom は前後で増減が変わるキーで傾き 0（キーの値を越えないので、寄りの上限を守る）。`center` はキーを前の点から次の点への平均の速さで通って角を丸め（遅い方の区間の速さの 2 倍まで）、向きが 150 度より大きく返るキーでだけ止まる。
  - 段の境で速さが急に変わったり、向きが急に返ったりしない（`mv fx quick` が使う）。`curve` を書かない spec と `ease` の spec は正規形に残さないので、絵もキャッシュ key も以前と同じ。確かめたのは合成の値だけ（`tests/test_fx_smooth_camera.py`）。
- `camera.punch`: 入りの押し込み。0 秒から `duration_s` の間、zoom に `1 − amount·(1 − ease_out(t/duration_s))` を掛ける（`ease_out(x) = 1 − (1 − x)³`）。少し引いた所から ease-out で keys の寄りへ戻る。zoom は 1 より小さくしない（実制作と同じ）。
- `clamp`・`punch` があるときは、層の視差の基準（最初のキーの状態）も、止めた・押し込んだ後の 0 秒の状態にする（どの層も最初のコマで重なる）。
- `faces`（任意）: 顔の枠。元画像の正規化座標 `[x0, y0, x1, y1]`、`role`（`main`・`other`。既定 main）、`estimated`（既定 true。目で測った推定）。
  - 描画には使わない。fx-timeline の run が、カメラで画面へ写して `faces.json` に書く（[timeline](#timeline複数のショットをつなぐfx-timeline02)）。
  - 写し方は camera の層（深度視差は入れない。実制作と同じ）で、画面の外に出た所は切る。
- 実制作との比較: 実制作の縦のレンダラの視野（`cam` と `crop_M`。拍の脈は除く）と顔の写し方（`Geo.pt`）を写した関数と比べた（`tests/test_fx_camera_frame.py`）。
  - 縦 1080×1920 に横 1672×941 を写す 5 つのショット（実制作の設定の寄り・中心・押し込みの 4 つと、左右の端まで動かす 1 つ）で、全コマの視野が 1e-6 画素以内、zoom が 1e-12 以内で同じだった。
  - 顔の枠の画面の位置も 0.02 画素以内で同じだった。
  - 実制作は出力の画素の番号をそのまま元画像の画素の番号へ写すので、画素の端の座標で写すこちらとは、絵の画素の取り方が最大で半画素ずれる。視野と顔の枠は端の座標なので、このずれは無い。
  - 実制作の縦のレンダラは、山場の区間で拍ごとに寄りを 0.6% 脈打たせていた（拍の脈）。これはまだ入れていない。

## 深度視差（fx-shot/0.2）

段階 1 の課題（FX-PIVOT-1: 公開版は動かない深さ 0.35 相当、fx は 0.5 固定）に応える項目。実制作の 2.5D の式（動かない深さ・始まりと終わりのずらし・寄りと引き・平らな領域・深度の下ごしらえ）を、そのまま spec に書ける。

```json
"assets": {"base": "base.png",
           "depth": {"path": "depth.png", "near": "white", "normalize": "none", "resolution": "base", "blur_px": 3,
                     "regions": [{"quad": [[0.42, 0.31], [0.54, 0.32], [0.53, 0.53], [0.41, 0.52]]}]}},
"camera": {"keys": [{"t": 0.0, "zoom": 1.12, "depth_shift": [10, 0]},
                    {"t": 5.375, "zoom": 1.0, "depth_shift": [-10, 0], "ease": "in_out"}],
           "pivot": 0.35}
```

出力画素ごとに `k = D − pivot` とし、`変位 = (shift + (画素 − 画面の中心) × dolly) × k`（出力画素。内容がこの向きへ動く）で入力をずらして引く。

- `shift` は keys の `depth_shift`（1920 幅換算の px）を補間して W/1920 を掛けたもの。+x で手前が右、+y で手前が下へ動き、奥は逆へ動く。
- `dolly` は深さの差 1 あたりの拡大率。正で寄り（手前ほど大きく）、負で引き。画面の中心は (W/2, H/2)（画素の番号で数える。実制作と同じ）。
- D は出力側の深度（元の深度を camera と同じ変換で写したもの）。pivot の深さの面は動かない。
- `depth_shift` と `dolly` は zoom・center と同じ keys に書き、同じ ease で補間する（区間の曲線は到達側のキーの ease）。keys の各キーは完全な状態で、省いた項目は既定値（`depth_shift` [0, 0]、`dolly` 0）。前のキーの値は引き継がない。
- `parallax_px` は「0 から `parallax_px × parallax_dir` へ in_out で動く `depth_shift`」の省略形で、0.1 の式のまま計算する。keys の `depth_shift` と一緒には書けない（エラー）。`dolly` とは一緒に使える。

| 項目 | 既定 | 内容 |
|---|---|---|
| `camera.pivot` | 0.5 | 動かない深さ 0..1（1 = 手前）。数か、`{"mask": id}`（マスクの 0.5 を超える画素の深度の中央値）か、`{"box": [x0, y0, x1, y1]}`（元画像の正規化座標の箱の中の深度の中央値）。マスクと箱は、下ごしらえと切り出しの後の描画サイズの深度で数える。決まった値は manifest と `stills` の結果の `depth`（`pivot`・`pivot_from`・`motion`）に残る |
| `camera.keys[].depth_shift` | [0, 0] | 深さが pivot から 1 違う面の変位（1920 幅換算の px） |
| `camera.keys[].dolly` | 0 | 深さが pivot から 1 違う面の拡大率（−1〜1） |
| `assets.depth.normalize` | percentile | `percentile` は 2〜98 パーセンタイルを 0..1 に伸ばす（0.1 と同じ）。`none` は伸ばさず、16 bit なら 65535、8 bit なら 255 で割るだけ（float の画像はそのままで、0..1 に収まっていること）。実制作の pivot の値は `none` の尺度 |
| `assets.depth.resolution` | depth | 下ごしらえ（`regions`・`dilate_px`・`blur_px`）を掛ける解像度で、px もこの画素で数える。`depth` は深度画像のまま、`base` は先に基準画像の大きさへ線形補間で合わせる |
| `assets.depth.regions` | [] | 深度を平面（`mode: "plane"`）か一定の値（`mode: "value"` と `value`）に置きかえる凸の四角形。`quad`（元画像の正規化座標の四隅。画像の外にはみ出してよい）か `box`。plane は四隅を重心へ `inner`（0.92）倍に縮めた範囲の深度に最小二乗の平面を当て、`grow`（1.03）倍に広げた範囲へ書く。縁は `blur_px`（σ、既定 4）でなじませる。画面に合成するモニターの文字を歪ませない、遠景を止める（value 0 と pivot 0）などに使う。並びの順に掛ける |
| `assets.depth.dilate_px` | 0 | 手前を太らせる楕円の直径（奇数。0 で無効）。手前の物の縁が背景ごと動き、輪郭が裂けにくくなる |
| `assets.depth.blur_px` | 0 | 太らせた後に掛けるガウスぼかしの σ（0 で無効） |

**下ごしらえの順番**: 割る（`none`）→ 基準画像の大きさへ（`base`）→ 伸ばす（`percentile`。統計は cover で切る範囲の中で取る）→ 向き（`near`）→ `regions`（並びの順）→ 太らせ → ぼかし → cover で切って描画サイズへ（描画より小さい深度は 3 次補間で拡大するので、段差の行き過ぎを 0..1 に切る。0.1 の経路と同じ）。
下ごしらえを 1 つも使わなければ 0.1 と同じ経路（切り出してから正規化）で、値もビット単位で同じ。下ごしらえした深度は、light の `depth`（受光を同じ深さの面に絞る）にも使う。
ほぼ一定かは、下ごしらえの後の深度（cover で切る範囲）で見る。一定の深度画像に `regions` の `value` で書いた差は捨てない（`none` のとき。`percentile` は元の深度に幅が無いと伸ばせないので、その時点で使わない）。下ごしらえで画面の全部が 1 つの値になれば、使わない。

**画面の端の検査**（FX-BND-1 の深度の部分）: 深度視差の変位で画面の端が画像の外を参照する時刻があれば、camera の視野のはみ出しを超えた分の最大を warnings に残す（1920 幅換算の px。0.5 出力画素までは残さない）。
平らな版（camera と同じ変換）と、layers のある版の背景（`background.parallax`）の両方で数える。変位の上限より内側の画素は端より外を引けないので、端の帯だけを調べる（画面全体で数えた値と一致することを試験で確かめた）。
見る時刻は、ショットの等間隔の 41 時刻と、`camera.keys` の時刻（ease は単調なので、`depth_shift`・`dolly` の山と谷はキーの時刻にある。キーの間の短い動きも飛ばさない）。
0.1 の spec でも、zoom 1 のまま `parallax_px` を掛けると、この警告が出るようになった（絵は変わらない）。

**実制作の 2.5D の設定の移し方**
1. ショットの par（始め → 終わり。1920 幅換算の px）は、最初と最後のキーの `depth_shift` に書き、最後のキーの ease を `in_out` にする（実制作は smoothstep で補間する）。寄りと引き（dolly）も同じ。
2. pivot はそのまま `camera.pivot` に書く（実制作の既定は 0.35 で、0.1 の 0.5 とは違う）。
3. 深度は `normalize: "none"` にする（実制作の pivot は /65535 の尺度）。深度を基準画像の大きさに合わせてからぼかす描画なら `resolution: "base"` と `blur_px: 3`、深度画像のままで平面・太らせ・ぼかしを掛ける描画なら `resolution: "depth"` と `regions`・`dilate_px: 7`・`blur_px: 2.5`。四隅の画素は、深度画像の幅と高さで割って正規化座標にする。

**実制作との違い**（段階 1 の 1 カットで確かめた）
- 深度の下ごしらえは同じ値になる。段階 1 の深度で、基準画像の大きさで σ3 を掛ける経路と、平面・太らせ・σ2.5 の経路の両方がビット単位で一致した。変位の式も、同じ深度を渡せばビット単位で同じ（試験で確認）。
- ショット全体の変位の差は、平均 0.006px 以下、最大 0.36px（深度の段差の所）。fx は深度を描画サイズへ縮めてから camera で写し、実制作は基準画像の大きさの深度を直接写すため。
- 実制作は camera の変換をした後の画像を、変位でもう一度引く（2 回の補間）。境界は折り返す（BORDER_REFLECT）。fx は 1 回の補間で、境界は端の画素を引き伸ばす。画像の外を参照する所（段階 1 の 1 カットでは最大 6.3px）は見え方が違う。
- 実制作は画素の角、fx は画素の中心で座標を数えるので、camera の位置が出力の半画素ずれる。
- 実制作は 2 倍の静止画から直接引くが、fx は先に描画サイズへ縮めた絵を引くので、寄った所は少し柔らかい（0.1 からの違いで、この版では変えていない）。

## look（色調整・周辺減光・粒状感）

段階 1 の課題「公開版の見た目に揃えるには色調整・周辺減光・粒状感が必須」に応える仕上げの層。**実制作レンダラと同じ式・同じ順番・同じ既定値**で実装してあり、
実制作の設定値（`grade_keys`）をそのまま移せることを最優先にした。線形光での「物理的に正しい」調色ではない（やっていない）。

```json
"look": {
  "grade": {
    "keys": [[0.0, 0.85, [0.95, 1.0, 1.07], 0.12],
             {"t": 3.0, "sat": 1.12, "gain": [1.06, 0.94, 1.08], "con": 0.18}],
    "blend_s": 1.2,
    "time_offset_s": 0.0
  },
  "vignette": {"amount": 0.38, "start": 0.55, "power": 1.6, "floor": 0.55},
  "grain": {"sigma": 2.0, "size_px": 2, "frames": 6, "seed": 7}
}
```

`look` も、その子（`grade` / `vignette` / `grain`）も任意。無い子は無効で、`look` 自体が無ければ従来の経路（`to_srgb8`）を通り**出力は従来とバイト単位で同じ**。
`x_` の鍵はどの階層でも許す。

**子が全部無効の look は「look なし」と同じ出力にならない**: `look` を書いたのにどの子も無いとき（`look: {}`）や、`grade` が無く `vignette.amount` 0・`grain.sigma` 0 のように
効く段が無いときも、look の経路（float の sRGB 符号化 → 切り捨て）を通る。色・減光・粒の調整は何も変わらないが、look なしの `to_srgb8`（丸め）に対して切り捨てになるので、
**値の一部が 1 段階暗くなる**（明るくなる値は無い。線形値を一様にばらまいた 960x540 で値の約半分、8bit から戻した値では 1 割ほど）。キャッシュ key も look なしとは別になる。
look なしと同じ出力にしたいときは `look` を外す（比較には `--no-look`）。`look: {}`（子が 1 つも無い）のときだけ、この旨が warnings に残る。

| 項目 | 既定 | 範囲 | 内容 |
|---|---|---|---|
| `grade.keys` | （必須・1 個以上） | `t` は昇順（厳密） | 区間 `[t, 次のキーの t)` の色。下の配列形かオブジェクト形 |
| `grade.keys[].sat` | 1 | 0〜3 | 彩度（各画素自身の輝度が基準） |
| `grade.keys[].gain` | [1,1,1] | 各 0〜4 | RGB ゲイン |
| `grade.keys[].con` | 0 | 0〜1 | S 字コントラスト。0 で恒等、1 で完全な smoothstep |
| `grade.blend_s` | 1.2 | 0〜10 | 次のキーの時刻の何秒前から次の色へ移るか。0 なら段差 |
| `grade.time_offset_s` | 0 | −1e6〜1e6（秒） | 評価時刻 τ = 時刻 + この値 |
| `vignette.amount` / `start` / `power` / `floor` | 0.38 / 0.55 / 1.6 / 0.55 | 0〜2 / 0〜2 / 0.1〜8 / 0〜1 | 周辺減光 |
| `grain.sigma` | 2.0 | 0〜50 | 標準偏差（0..255 の単位）。0 で無効 |
| `grain.size_px` / `frames` / `seed` | 2 / 6 / 7 | 整数 1〜8 / 1〜64 / 0 以上 | 粒の一辺（出力画素）/ パターンの枚数 / 乱数の seed |

**計算順**（光・レイヤーの**後**、文字の前。fx には文字が無い）: 光とレイヤーを合成した線形 RGB（ソフトニーまで済み）を、正確な sRGB 伝達関数で float の 0..1 に符号化（0..1 に切る）→
**grade** → ×255 → **vignette**（乗算）→ **grain**（加算）→ 0..255 に切って uint8 に**切り捨て**（丸めない。実制作と同じ）。
どの段も画素ごとの演算で、近傍も画面統計も見ない。全 4 版に同じ関数を掛けるので、「受光マスクの外の画素は光なしの版とビット一致」の保証は look があっても保たれる。
粒状感は vignette の後に足す（減光の影響を受けない）。

**表示用の値の上で計算する**: grade・vignette・grain はすべてガンマ符号化した 0..1（表示用の値）に対する演算で、線形光への乗算ではない。実制作と同じ数値で同じ見え方になることを優先した結果で、
同じ `amount` でも線形光に掛けた周辺減光とは強さが違う（表示用の値に 0.5 を掛けると、線形光に 0.5 を掛けるより強く暗くなる）。

**grade**
- キーは実制作と同じ配列形 `[t, sat, [r, g, b], con]` か、オブジェクト形 `{"t", "sat", "gain", "con"}`（混在可。正規化でオブジェクト形に揃うので同じ key になる）。
  オブジェクト形で省いた項目は中立（sat 1・gain [1,1,1]・con 0）。
- 区間 `[a, b)` は a の色を保持し、b の時刻の `blend_s` 秒前から b へ移る: `f = smoothstep(clamp((τ − (b.t − blend_s)) / blend_s, 0, 1))`、sat・gain の各 ch・con を同じ f で線形補間する。b の時刻ちょうどに b の色になる。
  b が 62.4 秒なら τ = 61.2 → f 0、61.5 → 0.156、61.8 → 0.5、62.1 → 0.844、62.4 → 1。
  キー間隔が `blend_s` より短いと区間の頭で色が段差になるので、警告を出す。
- 最後のキー以降は最後のキーのまま（外挿しない）。**最初のキーより前は最初のキー**（実制作はこの場合に最後のキーになる癖があるが、ここは直した）。
- 式: `lum = 0.299R + 0.587G + 0.114B`（Rec.601）、`x = lum + (x − lum)·sat`、`x = clip(x·gain, 0, 1)`、`x = x·x·(3 − 2x)·con + x·(1 − con)`。
  sat > 1 で 0..1 の外に出た値は、ゲインの直後のクリップで初めて切る。

**vignette** — 出力画面の座標で `r = √(((x − W/2)/(W/2))² + ((y − H/2)/(H/2))²)`（各軸を自軸の半幅で割った楕円距離。辺の中点が 1、角が √2。画素は整数座標のまま）、
ゲイン `= clip(1 − amount·max(r − start, 0)^power, floor, 1)` を 3ch に同じ値で乗算する。既定では r=1 で 0.894、角（√2）で 0.699。
下限 0.55 に届くのは r ≈ 1.66 以降で、角でも r = √2（縦横比によらない）なので、既定値では下限は実質効かない。**出力画面基準**（cover の切り出しやカメラ・元画像の座標に引きずられない）で、形は準備時に 1 回だけ作る。

**grain** — `numpy.random.default_rng(seed)` から、`(H//size_px, W//size_px)` の正規乱数（平均 0・標準偏差 `sigma`）を `frames` 枚順に引き、各軸 `size_px` 倍の最近傍反復で H×W に広げる
（割り切れない端数は端の行・列を反復して埋める）。コマ番号 `n = floor(τ·fps + 0.5)`（四捨五入。ちょうど半コマは切り上げ）で `n % frames` 枚目を 0..255 の値にそのまま加算する。
モノクロ（R・G・B に同じ値）・輝度依存なし。暗部は 0 で切れるので負の半分が消える。パターンは準備時に 1 回だけ作り、フレームごとに乱数を引かない
（順方向・逆方向・`--start` で切っても同じ時刻は同じ粒）。`--start` や `time_offset_s` で `τ·fps` がちょうど半コマに当たっても、
出力フレームが 1 つ進むごとに粒が 1 枚ずつ進む（半コマを偶数へ寄せる `round()` だと、連続する 2 フレームが同じ粒になり別の粒が飛ぶので、切り上げに固定している）。**seed は `look.grain.seed` だけで決まり、spec の `seed` にも版にも依らない**（版が違っても受光マスク外の画素がビット一致するため）。
粒の大きさは出力画素で数え、解像度に比例しない（`--scale` で縮小した下見は粒の見かけが変わる）。`stills` に非整数のコマ位置の時刻を渡したときは最寄りのコマの粒になる。

**time_offset_s** — 評価時刻は `τ = t + time_offset_s`（t はショット時刻）。キーの `t` と grain のコマ番号（`τ·fps` の四捨五入）は τ で数える。実制作の `grade_keys` は曲の絶対秒なので、
**区間（ショット）の曲上の開始秒を `time_offset_s` に入れる**と、キーを書き換えずに移せる（例: ショットが曲の 62.4 秒から始まるなら `time_offset_s: 62.4`、spec の 0 秒が grade の 62.4 秒に当たる）。`time_offset_s` は `grade` の中にあるので、`grade` が無いとき grain のコマ番号は τ = t で数える。

**実制作の調色設定の移し方**
1. 実制作の `grade_keys` をそのまま `look.grade.keys` に貼る（配列形のまま使える）。
2. `look.grade.time_offset_s` にショットの曲上の開始秒を入れる。
3. `blend_s`・`vignette`・`grain` は既定のままでよい（実制作もコード直書きの同じ値: blend 1.2 秒・減光 0.38/0.55/1.6/0.55・粒 σ2.0/2px/6 枚/seed 7）。
4. 縦画面向けの実制作の値は `"vignette": {"amount": 0.34, "floor": 0.58}`、`"grain": {"sigma": 1.8}`（他は既定）。

**実制作との違い**
- 最初のキーより前は最初のキー（実制作は最後のキー）。ブレンド秒を設定できる（実制作は 1.2 秒固定）。
- 全 4 版に同じ look を掛ける（版を seed に混ぜない）。
- fx には、ショットごとの brighten・ビート脈動・最後の暗転・歌詞や題名の文字が**無い**（歌詞の合成は別課題）。光と火の粉が grade より前に合成される（演出の色も調色を通る）点は同じ。
- 実制作は 0..255 の float で合成するが、fx は線形光で合成してから符号化する。look の式・順番・既定値が同じというだけで、同じ設定から同じ絵が出るわけではない。
  式は実制作レンダラの読み取りと同じにしたが、実制作のフレームとの画像比較はまだしていない（テストは、式を独立に書き写した参照実装と合成フレームで一致することまで）。

**`--no-look` と `demo --look`**
- `mv fx render` / `mv fx stills` に `--no-look` を付けると、spec から look を外して描く（look 有り無しの比較用）。外した有効 spec でキャッシュ key を作るので、look 有りの run とは key が分かれ（`stills` のファイル名も分かれる）、
  spec に look が無いときは付けても付けなくても同じ key になる。manifest の `look` に `applied`（描いた）/ `disabled`（`--no-look` で外した）/ `absent`（spec に無い）を記録する。
- `mv fx demo DIR --look` は夜向けの look の例を足した spec を書く。`--look` を付けない既定のデモ spec は変わらない。
  上の JSON と同じ色の組だが、デモは 2 つ目のキーを長さの 60%（10 秒なら 6.0 秒）に置き、`blend_s` は `min(1.2, その秒)` にする。上の JSON の `t: 3.0` は一般的な書き方の例で、デモが書く値そのものではない。

## 限界

- 単一画像からの照明は**画像空間の近似**。面の向き・材質・影は推定しない（隠れた面は光らず、他の物が落とす影は出ない）。
  rim の向き重みと reflection は見た目のための近似で、物理的に正しい反射ではない。
- 背景の穴埋めは TELEA の単純な補間。人物の背後が複雑な絵だと、**大きな移動（視差が大きい・カメラを大きく動かす）で破綻が見える**。
  まず `stills` で端の時刻（移動が最大の時刻）を確認する。
- 光の影響範囲は半径 R で切れる。受光マスクの質（縁の粗さ・欠け）がそのまま絵に出る。
- `parallax_px > 0` でカメラが zoom 1 のままだと、ショットの終わりで画像の端が最大 `parallax_px/2`（1920 幅換算）引き伸ばされる（端の画素の複製）。0.2 からは、深度視差の変位で端が画像の外を参照すれば warnings に残る（[深度視差](#深度視差fx-shot02)）。plane の parallax と drift_px によるはみ出しは、まだ警告しない。
- 派生ズームは `z0·(zoom/z0)^p` なので、zoom の変化が大きいときに p を大きくすると指数的に増減する（例: zoom 1→8 で p=4 は 4096 倍、zoom 2→1 で p=4 は z0 の 1/16、つまり派生ズーム 0.125）。壊れはしないが、plane が画面外へ飛ぶ・点になる絵になりやすい。まず `stills` で端の時刻を確認する。
- light 版（レイヤーなし）では光点が**光点の位置の深度**で深度視差を受けるため、手など別の深度の対象から少しずれることがある（both 版の光点は所属する層に付く）。
- **look は見た目の仕上げで、光やレイヤーの計算には影響しない**（光を足し終えた結果にだけ掛かる。look の有無で光の加算量や局所性は変わらない）。表示用の値の上で計算するので、線形光での調色ではない。
  look の実制作との突き合わせ（フレーム画像の比較）と、実素材での見え方は未確認。
- 動作確認は合成素材のみ。実作品の素材（マスクの品質・深度の質）での挙動は、素材のある環境で実測すること。
- 性能の目安（4 コア・実測）: 960x540 の `both` は 1 枚約 0.1 秒、デモ（10 秒・24fps）の 4 版 + グリッドで約 1 分。1920x1080 の `both` は約 0.36 秒/枚。look を掛けると 1920x1080 で 1 枚あたり約 +0.05 秒（`to_srgb8` 約 0.035 秒 → look 約 0.085 秒、4 コア・numpy 単独の実測）、準備に 0.15〜0.35 秒（2 回の実測の幅）。粒があると MP4 は同じ crf で 3〜6 倍ほど大きくなり、書き出しもその分遅くなる（デモの 4 版 + グリッドで約 +40%）。

## マスクの用意

fx はセグメンテーションモデルを持たない。マスクは次のどれかで用意する（基準画像と同じ縦横比の PNG）。

- 手描き（ペイントソフトで人物を塗る。縁は `feather_px` でぼかす）
- rembg など既存の切り抜きツールの出力（RGBA の alpha をそのまま使える）
- 既存の切り抜き素材（別レイヤーのアルファ）
- 深度のしきい値（手前の物体だけを白にする。縁が粗くなりやすいので `feather_px` を大きめに）
- 受光マスクと plane マスクが重なると light 版（レイヤーなし）では光が漏れて見える（layers のある版は plane ごとに振り分ける。デモの地面マスクは人物の内側を帯に絞り、地平線付近もなだらかに立ち上げてある）。

深度画像は 8/16bit の PNG。外部の深度推定ツールの出力をそのまま置ける。

### マスク作り（`mv fx masks`）

切り抜きツールの出力の欠け（刃先・足元など）を多角形で補い、GrabCut で縁を詰め、地面から人物を抜く、といった手順を計画ファイル（`fx-masks/0.1`、`src/mv_pipeline/fx/fx_masks.schema.json`。`contracts/` の外）に並べて、マスクを作る。
rembg などの学習モデルはここでは動かさない（外で動かし、出力を `image` で受け取る）。計画には作品ごとの多角形が入るので、素材の隣に置いて Git に入れない。

```json
{
  "schema_version": "fx-masks/0.1",
  "base": "base.png",
  "size": [1672, 941],
  "units": "norm",
  "masks": [
    {"id": "subject", "steps": [
      {"op": "image", "path": "mask_subject_rembg.png"},
      {"op": "polygon", "points": [[0.50, 0.30], [0.67, 0.10], [0.68, 0.10], [0.51, 0.32]], "blur": 1.0},
      {"op": "islands", "keep": "share", "share": 0.02, "threshold": 127, "grow_px": 9}]},
    {"id": "ground", "steps": [
      {"op": "polygon", "points": [[0, 1], [0, 0.94], [0.29, 0.675], [0.71, 0.675], [1, 0.94], [1, 1]]},
      {"op": "cut", "mask": "subject", "threshold": 40, "grow_px": 11}],
     "blur": 5.0, "exclusive_of": ["subject"]}
  ]
}
```

```sh
uv run mv fx masks masks.json                 # 計画のフォルダに mask_subject.png・mask_ground.png・masks_preview.png・masks_record.json
uv run mv fx masks masks.json --out trial/    # 別のフォルダに書く（今のマスクと見比べる）
```

- マスクは並びの順に作る。各マスクは `steps` を順に掛けてから、`blur`（仕上げのぼかしの σ）と `exclusive_of`（先に作ったマスクと重ねない: `min(このマスク, 255 − そのマスク)`）を掛ける。値は 8 bit の 0..255。
- `size` は作るマスクの大きさ（省けば基準画像の大きさ。基準画像は縦横比が同じなら縮尺する）。`units` が `norm` なら座標は 0..1、`px` ならその大きさの画素。

| 手順（op） | 内容 |
|---|---|
| `image` | 外で作ったマスクを読む。RGBA でアルファが一定でなければアルファ、16 bit は 257 で割る（16 bit かは画素の値ではなく画像の形式で決める）、それ以外は輝度。大きさが違えば縮尺する |
| `polygon` | 多角形を 255 で塗り、`blur`（σ）でぼかして合わせる |
| `grabcut` | 多角形の内側を `band_px` 縮めた所を前景、`band_px` 広げた所の外を背景と決め、間を基準画像の色で詰める（`iterations`、乱数は `seed` で固定） |
| `close` | 楕円の直径 `px`（奇数）で穴とすき間を閉じる |
| `islands` | `threshold` を超える画素の塊のうち、`largest` は最大だけ、`share` は最大の `share` 倍以上を残し、その範囲を `grow_px` 広げた外を 0 にする |
| `cut` | 先に作ったマスクの `threshold` を超える所を `grow_px` 広げて 0 にする。`before_blur` なら、そのマスクの仕上げのぼかしの前を使う |
| `blur` | 途中でぼかす（`sigma`） |

- `image`・`polygon`・`grabcut` は `combine`（`max` 足す / `min` 共通部分 / `subtract` 引く / `replace` 置きかえる。既定は `max`）で今のマスクと合わせる。
- 既にあるマスクの中身が違えば、上書きせずに止める（手で直したマスクを守るため。上書きするなら `--force`）。同じ中身なら書き直さない。
- マスクの書き出し先（`out`）が、確認用の絵（`masks_preview.png`）・記録（`masks_record.json`）の名前か、ほかのマスクと同じファイル（`./` などで綴りが違っても）なら、何も書く前に止める（`--force` でも）。
- 出力（マスク・確認用の絵・記録）が入力（計画・基準画像・`image` の画像）と同じファイルになるときも、何も書く前に止める（入力を壊さない。計画のフォルダーに書くとき、計画を `masks_record.json` と名付けた場合や、`image` が id の既定の書き出し先 `mask_<id>.png` を読む場合など）。入力の名前を変えるか、`--out` で別のフォルダーに書く。
- 確認用の絵（`masks_preview.png`）は、基準画像 × 0.6 に、マスクを赤・緑・青の順に × 0.45 で足し、GrabCut の多角形を水色の線で描いたもの。
- 記録（`masks_record.json`、`fx-masks-record/0.1`）には、計画と入力の sha256、各マスクの面積（127 を超える画素）、マスクどうしの重なり（両方が 20 を超える画素）、GrabCut が変えた画素の数、OpenCV の版を残す。数は残すだけで、合否は出さない。
- 実制作の 2 つのマスク作りの台本を計画に書き直して確かめた。段階 1 の切り抜き + 多角形の計画は、段階 1 で使ったマスク 2 枚と画素まで同じだった。GrabCut の計画は、同じ基準画像から作った台本の出力と、マスクも確認用の絵も画素まで同じだった。どちらも同じ OpenCV が前提で、GrabCut は版が違うと結果が変わりうる。

## 繰り返し物の位置（`mv fx points`）

同じ形の小物がたくさん並ぶ絵（俯瞰の広場に並ぶ灯の皿など）で、数個の例（種）を指すと、残りの位置を拾って表にする。
hooks の部品（`sky.lamps` など）に渡す位置を、1 つずつ手で打たずに済ませるための下ごしらえ。**実験的**で、計画の書式 `fx-points/0.1`
（`src/mv_pipeline/fx/fx_points.schema.json`）は `contracts/` の外にある。計画には作品ごとの位置が入るので、素材の隣に置いて Git に入れない。

```json
{
  "schema_version": "fx-points/0.1",
  "image": "base.png",
  "seeds": [[0.147, 0.942], [0.868, 0.173], [0.661, 0.192], [0.261, 0.183]],
  "patch_px": 15,
  "threshold": 0.75,
  "min_distance_px": 8,
  "refine": 1,
  "include": [{"ellipse": {"center": [0.5, 0.5], "rx": 0.38, "ry_ratio": 0.55, "r_min": 0.16}}],
  "exclude": [{"box": [0.4, 0.0, 0.6, 0.3]}, {"polygon": [[0.0, 1.0], [0.0, 0.42], [0.55, 1.0]]}]
}
```

```sh
uv run mv fx guides base.png --out guides.jpg --crop 0.1 0.1 0.4 0.4 --step 0.01   # 種の位置（正規化座標）を目盛りで読む
uv run mv fx points points_plan.json                # 計画のフォルダに points.json・points_preview.jpg・template.png
uv run mv fx points points_plan.json --out trial/   # 別のフォルダに書く（しきい値や範囲を変えて見比べる）
```

- **手順**（乱数を使わない）:
  1. 種の周りを `patch_px` 四方で切り抜き、1 枚ずつ平均 0・分散 1 にそろえ、画素ごとの中央値で型紙を作る。
  2. 画像の輝度（8 bit）と型紙の正規化相互相関（`cv2.matchTemplate` の `TM_CCOEFF_NORMED`。点数は −1〜1）を取る。同じ値の画素だけの窓は 0 点にする。
  3. `threshold` 以上の極大を、点数の高い順に拾う。先に拾った点から `min_distance_px` より近いものは捨てる。
  4. `refine` 回、点数の高い検出（上位半分。3 個は下回らない）の切り抜きから型紙を作り直し、2 と 3 をやり直す。
- 座標はどれも元画像の正規化座標（0..1。`mv fx guides` の目盛りで読む）。`_px` の付く値は元画像の画素。上の JSON の値は合成素材（テストの場面）のもので、素材ごとに決める。

| 項目 | 内容 |
|---|---|
| `image` | 探す画像（計画のフォルダーからの相対パス）。16 bit は 8 bit に直し、アルファは見ない（`mv fx guides` と同じ読み方） |
| `seeds` | 例の中心 `[u, v]`。3 個以上。どの種も、周りの `patch_px` 四方が画像に収まること |
| `patch_px` | 型紙の 1 辺（奇数）。物 1 つと、その周りが少し入る大きさにする |
| `threshold` | 拾う点数の下限。省けば 0.75（**仮の値**。下の「しきい値」） |
| `min_distance_px` | 検出どうしの最小の間隔。省けば `patch_px` の半分（切り上げ） |
| `refine` | 型紙の作り直しの回数。省けば 1。0 なら種の型紙だけで拾う |
| `include`・`exclude` | 探す範囲と除く範囲。検出の中心が、`include` のどれかに入り（省けば画像の全体）、`exclude` のどれにも入らないものを拾う |

- **範囲**の書き方は 3 つ。`box` と `ellipse` は、画素の中心が入るかで決める。
  - `{"box": [x0, y0, x1, y1]}`: 矩形（画像の中。x0 < x1、y0 < y1）。
  - `{"polygon": [[u, v], …]}`: 多角形（3 点以上。画像の外の頂点も −16〜16 の範囲で書ける）。`mv fx masks` の `polygon` と同じ塗り方で、頂点を画素に切り捨てて塗る（縁の画素を含む）。
  - `{"ellipse": {"center": [u, v], "rx": 0.38, "ry_ratio": 0.55, "r_min": 0.16}}`: 楕円の輪。俯瞰でつぶれて見える円い広場などに使う。
    - 中心からの距離を r = √(Δx² + (Δy / `ry_ratio`)²) / 画像の幅 と数え（Δx・Δy は中心からの画素）、`r_min` ≤ r ≤ `rx` の所。
    - `rx` は外側の横の半径、`r_min` は内側を抜く横の半径。どちらも画像の幅を 1 とするので、目盛りの u の差でそのまま読める。`r_min` を省けば内側を抜かない。
    - `ry_ratio` は縦の半径 / 横の半径（画素で数える。省けば 1 で、画素の上の円）。
- **出力**（計画のフォルダー。`--out` で変える）:
  - `points.json`（`fx-points-result/0.1`）: 点の一覧 `points`（`{"u", "v", "score"}`。上から・左からの順）、件数 `count`、使ったしきい値 `threshold`、
    型紙の大きさと作るのに使った切り抜きの数 `template`、回ごとの検出の数 `rounds`、種の位置（種を含む画素の中心）とその点数 `seeds`、画像と計画の sha256、fx と OpenCV の版、注意 `warnings`。
    `u`・`v` は検出の画素の中心で、hooks の `view.point(u, v)`・`view.points(...)` にそのまま渡せる。位置は画素の単位（それより細かくは合わせない）。
  - `points_preview.jpg`: 画像に、検出の丸と番号（水色。`points` の並びの 0 からの番号）、種の十字（桃）、範囲の線（`include` は緑・`exclude` は赤）を重ねた閲覧用の絵。
  - `template.png`: 最後の型紙（最小〜最大を 0〜255 に伸ばした閲覧用。照合に使う値そのものではない）。
- **採点しない**: 合否を出さない。点数としきい値を報告するだけで、0 個でも終了コードは 0。どの点を使うかは、人が `points_preview.jpg` を見て決める
  （要らない点は `exclude` で除くか、表から番号で外す）。
- **しきい値**: 既定の 0.75 は合成素材で決めた**仮の値**で、実素材に合う値ではない。素材ごとに `--out` で別のフォルダーに書いて見比べ、決める。
  - 決めた場面は、石畳のような背景に小さな輪 60 個と形の違う点 20 個を置いたもの（`tests/test_fx_points.py`）。
    3 通りの場面で、輪の点数は 0.86 以上、形の違う点と背景は 0.66 以下で、既定はその間に置いた。
  - `seeds` の点数は種の位置そのものの点数。手で読んだ種は物の中心から外れるぶん、近くの検出より低く出る。
  - `min_distance_px` の既定と、作り直しに使う検出の割合（上位半分）も、同じ合成素材で確かめただけの仮の値。
- 出力は毎回書き直す（`mv fx masks` と違い、既にあるファイルを守らない）。手で直した表は別の名前で持つ。
  出力（と、絵の書き出しの一時ファイル `<名前>.tmp`）が入力（計画・画像）と同じファイルになるときは、何も書く前に止める
  （計画を `points.json` と名付けて計画のフォルダーに書く場合など。計画の名前を変えるか、`--out` で別のフォルダーに書く）。
- 同じ計画・同じ画像・同じ環境（fx と OpenCV の版）なら、3 つの出力はバイト単位で同じ（`points.json` に時刻と絶対パスを入れない）。
- 何も書く前に止める計画: 種が 2 個以下・`patch_px` が偶数・画像の外の種・切り抜きが画像からはみ出す種・同じ画素を指す種・周りが同じ値の画素だけの種・
  逆向きか画像の外の `box`・`rx` 以上の `r_min`・探す範囲が残らない `include` と `exclude`。
  `threshold` 以上の極大が 20 万個を超えたときも止める（しきい値が低すぎて画面じゅうを拾っている）。
- `warnings` に残すだけのもの: 探す範囲の中の種の近く（`min_distance_px` 以内）に検出が無い、検出が 3 個に満たず型紙の作り直しをやめた、検出が 0 個。

hooks へ渡す例。表から `sky.lamps` の灯を作り、輪の内側から順に点くように、点く時刻を中心からの距離で決める（`ellipse_radius` は範囲の `ellipse` と同じ r）。

```python
import json
from pathlib import Path

from mv_pipeline.fx import points, sky

TABLE = json.loads(Path(__file__).with_name("points.json").read_text(encoding="utf-8"))
SIZE = TABLE["image"]["size"]                                # 元画像の [幅, 高さ]。基準座標にする
CENTER, RATIO, R_IN, R_OUT = [0.5, 0.5], 0.55, 0.16, 0.38    # 輪の中心・つぶれ・内と外の半径（計画の ellipse と同じ値）
LAMPS = {"lamps": []}
for p in TABLE["points"]:
    r = float(points.ellipse_radius(p["u"], p["v"], CENTER, RATIO, SIZE))
    LAMPS["lamps"].append({"x": p["u"] * SIZE[0], "y": p["v"] * SIZE[1], "r": 5,
                           "on": 1.0 + 3.0 * (r - R_IN) / (R_OUT - R_IN)})      # 内側の縁が 1.0 秒、外側の縁が 4.0 秒に点く


def shot(img, t, view):
    sky.lamps(img, view.base(*SIZE), t, LAMPS)
    return img
```

- run のキャッシュ key に入るのは hooks のファイルの sha256 だけで、hooks が読む `points.json` は入らない。表を変えたら `--force` で描き直すか、点の一覧を hooks のファイルに書き写す。
- **限界**:
  - 大きさと向きが種と同じものしか拾えない。奥ほど小さく写る絵では、近い所と遠い所で計画を分ける（範囲と `patch_px` を変える）。
  - 輝度だけを見る。色の違いは見分けない。
  - 画像の端から `patch_px` の半分より近い物は拾えない（切り抜きが画像からはみ出すため）。
  - 重なった物・半分隠れた物は点数が下がる。`min_distance_px` より近く並ぶ物は 1 つにまとまる。
  - しきい値が低すぎて誤検出が検出の半分を超えると、作り直した型紙が誤検出に寄り、物の点数が下がって誤検出が増える（合成素材のしきい値 0.4 で、輪の点数の下限が 0.87 → 0.63、検出が 475 → 654 個）。
    まず `refine: 0` で `points_preview.jpg` を見て、しきい値を決めてから作り直す。
  - 1 枚の絵の上の位置を出すだけ。カメラの動きは hooks の `view` が写す。動画の中で動く物は追わない。
- **実素材での確認状況**: 2026-11-10、リポジトリの外の試作で、1672×941 の俯瞰の絵から 217 個を拾い、重ねた絵の目視で大きな誤検出は無かった。
  そのときの種は円検出で拾った 55 個で、手で打った数個の種からこの道具で拾う手順は実素材では未確認。この実装そのものを通したのは合成素材だけ。
  - そのときのしきい値は 0.34 だった（型紙は 55 個の種の中央値）。既定の 0.75 は合成素材で決めた仮の値で、実素材では `points_preview.jpg` を見ながら下げる必要がありそう（1 例だけの観察）。

## クリップの下ごしらえ（`mv fx clips`）

生成した動画（静止画から作った動画など）を、使う前に整える。**揺れ止め**（1 コマ目に合わせてカメラの流れを打ち消す）と、
**色のゲイン**（1 コマ目を元の静止画の色に合わせる）。どちらも実制作の 2 つの下ごしらえの台本と同じ OpenCV の演算（同じ順・同じ型）。
出来たクリップは、fx-timeline の動画のショットなどで使う。

```sh
uv run mv fx clips projects/xxx/clips.json                # clips の各 out と clips_record.json（計画のフォルダー。--out で変える）
uv run mv fx clips projects/xxx/clips.json --only V01,V05  # 一部だけ
```

```json
{"schema_version": "fx-clips/0.1", "crf": 12,
 "clips": [{"id": "V01", "source": "i2v/V01.mp4", "out": "prepared/V01.mp4",
            "stabilize": {"mask": "masks/E03_mask.png", "dilate_px": 25, "smooth_frames": 1.5},
            "color": {"reference": "stills/E03.png"}},
           {"id": "V02", "source": "vsr/V02_1080.mp4", "measure_from": "i2v/V02.mp4", "out": "prepared/V02.mp4", "stabilize": {}}]}
```

- **揺れ止め**（`stabilize`）の手順:
  - 測る大きさ（幅 `measure_width`。既定 640、高さは縦横比から。1280×720 も 1920×1080 も 640×360）に縮めて灰色にし、σ1 でぼかす。
  - 背景で、1 コマ目への ECC（回転 + 移動。200 回・1e-6・gaussFiltSize 5）を測る。
    背景は、`mask` の白（人物など動くもの。`dilate_px`（既定 25、測る大きさの画素）の楕円で太らせる）の外。`mask` が無ければ画面全体で測る。
    各コマの初期値は前のコマの値で、収束しなかったコマは前のコマの値のまま（記録と注意に残す）。
  - 移動 x・y と回転を `smooth_frames`（σ。既定 1.5 コマ。0 でならさない）のガウスでならし（端は端の値。scipy の `gaussian_filter1d` と同じ計算）、1 コマ目の値を引く。
    1 コマ目は生成したままなので、元の静止画とつながる。
  - 2 コマ目からは、ならした動きを逆に掛ける（INTER_CUBIC・端の画素を伸ばす）。移動は 出力の幅 / 測る幅 倍。
  - `measure_from` を書くと、その動画（同じコマ数）で測って `source` に掛ける。例えば、超解像の前の元の動画で測り、超解像した動画に掛ける（実制作と同じ使い方）。
  - 打ち消すと縁に絵の無い所ができる。コマごとに「元の絵が届いている内側の矩形」を記録し、最も狭いコマで幅か高さが 90% を切れば注意を出す（寄りで隠すか、`smooth_frames` を上げる）。
  - 人物が大きく動く素材を画面全体で測ると、人物の動きまで打ち消してしまう。動くものを `mask` で除くか、揺れ止めを使わない（使うかどうかは素材を見て決める）。
- **色のゲイン**（`color`）の手順:
  - 幅 480 に縮めた 1 コマ目と `reference` で、色ごとに 倍率·値 + 足し算 を最小二乗で求める。
  - 次の 2 つを満たすときだけ、全コマに掛ける（0..255 に切って切り捨てた表を引く）。使わなかったときも、求めた値と理由を記録する。
    - 合わせた後の平均の差が `min_improvement`（既定 0.5）より縮む。
    - 倍率がどれも `gain_range`（既定 0.85〜1.15）に入る。
- 順番は 揺れ止め → 色。書き出しは fx と同じ（libx264・BT.709 のタグ・`crf` 既定 12）で、コマ数・fps・大きさは `source` と同じ。音は書かない。
  読み方は dance と同じ読み手（タグが bt709 なら行列を指定して ffmpeg、タグが無ければ OpenCV）。
- **記録**（`clips_record.json`、`fx-clips-record/0.1`）には、クリップごとに次を残す。数は残すだけで、合否は出さない。揺れ止めの後の揺れの測り直しはしない。
  - 入力と出力の sha256。
  - 揺れ止め: 測った動きとならした動き（測る大きさの単位と度）、収束しなかったコマ、各コマの内側の矩形、最後のコマの動き（出力の画素）。
  - 色: 倍率と足し算、合わせる前と後の平均の差、使ったかと理由。
  - 注意（ECC が収束しなかったコマ、内側の矩形が 90% を切ること）。クリップごとに残すので、作り直さなかったクリップの注意も、
    記録の `warnings` と結果に作ったときのまま出る（`--only` で一部だけ作るときも、ほかのクリップの注意は記録に残る）。
- **作り直しと上書き**:
  - 同じ入力（計画の項目・読むファイルの sha256・fx の指紋・ライブラリ版）の出力が記録どおりに残っていれば、作り直さない。
  - 記録に無いか中身の違う既存の出力は上書きせずに止める（手で直したクリップを守るため。上書きするなら `--force`）。
  - 出力が入力（計画・`source`・`measure_from`・`mask`・`reference`）や記録と同じファイルになるときも、何も書く前に止める（`--force` でも）。
    書き出しの一時ファイル（`out` の `<名前>.part<拡張子>`。書き出しの間はこれに書き、書き終えると `out` へ移す）とログ（`clips.log`）も、
    入力やほかの出力と同じファイルなら止める（`source` が `V01.part.mp4` で `out` が `V01.mp4` だと、入力が消えるため）。
- **実制作との比較**: 2 つの台本の関数（揺れ止めの `gray_small`・`measure`・`params`・`smooth`・`mat`・`inner_rect`、色の `color_fit`）をそのまま抜き出して実行し、同じ入力で比べた。
  - 手元にある実際の動画 12 本（1280×720・24fps・121〜243 コマ）と元の絵で比べた。
    - 色: 倍率・足し算・平均の差・使うかが、12 本すべてで同じだった。
    - 揺れ止め: マスクなしと合成のマスクの 2 通りで、測った動き・ならした動き・行列・内側の矩形と、揺れ止めした全コマが、すべて同じだった。
  - 実制作の記録そのもの（揺れ止めの 8 本、色の 12 カット）は、元の動画（記録の sha256 の動画・超解像した版）が手元に無いので、再現していない。
  - 色の記録の値は超解像した版から求めたもので、手元の元の版から求めた値とは違う（例えば使うかどうか）。
  - 実制作の色の台本は、速さを変えるカットの前後のコマをオプティカルフローで補っていた。その尺合わせはここには入れていない。
    速さは fx-timeline の動画のショットで変える（前後のコマを混ぜる）。

## 実作品の素材での回し方

素材のある環境（Cowork や PC）で、**spec を素材の隣に置いて**実行する。素材・spec・出力は Git に入れない（このリポジトリは public）。

```sh
uv run mv fx stills  /path/to/shot/spec.json --times 0 5 9.5          # まず静止画で当たりを確認
uv run mv fx render  /path/to/shot/spec.json --start 0 --duration 10  # 4 版 + グリッド
uv run mv fx legacy  --renderer /path/to/renderer.py --config /path/to/config.json --start 0 --duration 10   # 現行版
```

出力先は既定で spec のあるディレクトリの `fx_runs/`。`fx legacy` も同じ `--out` を指定すると、現行版と fx の run が同じ場所に並ぶ。

## コマンド

| コマンド | 内容 |
|---|---|
| `mv fx demo DIR [--width 960 --height 540 --duration 10 --fps 24] [--look]` | 合成素材と spec.json を作る（`--look` で夜向けの look の例を足す） |
| `mv fx quick IMAGE OUT [--focus X,Y] [--focus-radius 0.075] [--path X0,Y0:X1,Y1] [--impact X,Y] [--impact-at S] [--zoom Z] [--size WxH] [--seconds 12] [--fps 24] [--preview] [--render] [--force] [--json]` | 一枚絵から spec（`camera.curve: smooth`）・timeline・hooks・plan.md を組み、`--preview` で半分の大きさのコマの一覧、`--render` で本番と確認（`check.jpg`・`check.json`: 寄りの最大・明滅・顔の切れ・元画像との差・止まったコマ）と検品の設定を書く。`--impact` が無ければ静かな型（閃光・輪・火花・揺れの代わりに寄りの点にやわらかい光）。寄りの点のまわり（顔ほど）が画面の端で切れたまま 0.4 秒より長く続く段は、形を変えて収めるか warnings と plan.md に書く。stdout は数行（`--json` で全部）、実行のたびに `log.md` へ記録を足す（実験的。[一枚の画像から動画](recipes/one-image.md)） |
| `mv fx render SPEC [--variants base,layers,light,both] [--start S] [--duration D] [--out DIR] [--scale 1.0] [--no-grid] [--force] [--no-look] [--no-overlays]` | 版ごとの MP4 と 2×2 グリッドを run として出す |
| `mv fx stills SPEC --times T… [--variants …] [--out DIR] [--scale 1.0] [--no-look] [--no-overlays] [--guides [grid,lights,masks]] [--grid-step S] [--reference VIDEO] [--reference-offset S] [--reference-label TEXT]` | 行=時刻・列=版の静止画シート `stills-<key8>.png`（圧縮なし）。目盛りと基準の列は[見比べの補助](#見比べの補助目盛り基準の列比較動画) |
| `mv fx guides IMAGE --out OUT.png\|.jpg [--crop X0 Y0 X1 Y1] [--units norm\|px] [--step S] [--width 1600] [--brief]` | 元画像に座標の目盛りを重ねる（光の位置・pivot の箱・regions の四隅を読む。`--brief` で stdout を 1 行） |
| `mv fx compare RUN_DIR --reference VIDEO [--reference-offset S] [--reference-label TEXT] [--out OUT.mp4]` | 成功した render の run の各版と基準の動画を 1 本に並べる（再描画しない） |
| `mv fx masks PLAN.json [--out DIR] [--force]` | 計画（fx-masks/0.1）からマスク・確認用の絵・記録を作る（[マスク作り](#マスク作りmv-fx-masks)） |
| `mv fx points PLAN.json [--out DIR]` | 計画（fx-points/0.1）から、同じ形の小物の位置を種の型紙の照合で拾い、位置の表・閲覧用の絵・型紙を書く（[繰り返し物の位置](#繰り返し物の位置mv-fx-points)） |
| `mv fx clips PLAN.json [--out DIR] [--only ID,…] [--force]` | 計画（fx-clips/0.1）から、生成した動画に揺れ止めと色のゲインを掛けて書き、記録を残す（[クリップの下ごしらえ](#クリップの下ごしらえmv-fx-clips)） |
| `mv fx legacy --renderer PATH --config CFG --duration D [--start S] [--python EXE] [--python-flags "…"] [--width W --height H --fps F] [--out DIR] [--timeout SEC] [--cwd DIR]` | 外部の実制作レンダラを呼んで run として記録する |
| `mv fx legacy --renderer PATH --config CFG --units frames --fps F --cuts N0 N1 … Nk [--jobs J] […]` | 区間 [N0, N1)・[N1, N2) … を同時に描き、1 つの run に `seg_<最初>_<終わり>.mp4` として並べる（[区間を並べて描く](#区間を並べて描く--cuts)） |
| `mv fx accept RUN_DIR --variant V --decision accepted\|rejected\|hold --by NAME [--note TEXT]` | 人間の判定を `acceptance.jsonl` に追記する（timeline の run は `--variant timeline`） |
| `mv fx timeline demo DIR [--width 320 --height 180 --duration 6 --fps 24]` | spec のショット 3 つ・動画のショット 1 つ（合成の動画をループ）と、black・xfade・flash でつなぐ timeline.json（fx-timeline/0.1）を作る（[timeline](#timeline複数のショットをつなぐfx-timeline02)） |
| `mv fx timeline plan TIMELINE` | ショット・つなぎ・秒・いちばん近い拍の表（描かない。fx extra なしで動く） |
| `mv fx timeline render TIMELINE [--start S] [--duration D] [--out DIR] [--scale 1.0] [--force] [--quiet] [--hooks PY]` | `timeline.mp4` と `timeline.json`（`mv gate check` 用）を run として出す。`--hooks` で作品ごとの演出（[hooks](#演出の-hooks火空と天気明かり)） |

stdout は短い JSON、進捗は stderr に 1 版 1 行、詳細は run の `render.log`。エラーは `Error: …`（原因と直し方）で終了コード 1。
`--scale` は出力寸法を偶数に丸めて縮尺する（下見用。key に入る）。`--start/--duration` はショットの長さに収まること。
hooks の部品には、下見と本番の大きさで見え方が変わるものがある（[hooks](#演出の-hooks火空と天気明かり) の「下見（`--scale`）と本番の大きさで見え方が変わる部品」）。

## 見比べの補助（目盛り・基準の列・比較動画）

どれも**見るための道具**で、合否も、絵の差の数（PSNR・SSIM など）も出さない。エンジンをまたいで画素を比べない決まりは、ここでも同じ。

**元画像の目盛り（`mv fx guides`）**

```sh
uv run mv fx guides base.png --out grid_full.png                              # 正規化座標（0..1）。0.05 ごと
uv run mv fx guides base.png --out grid_sword.png --crop 0.45 0.1 0.75 0.4    # 範囲を幅 1600 に拡大。範囲の幅で 0.02 / 0.01 ごと
uv run mv fx guides depth.png --out grid_depth.png --units px --step 100      # 画素の目盛り（深度は灰色で見せる）
```

- spec を書く前に、光の位置・`camera.pivot` の箱・`assets.depth.regions` の四隅を元画像から読むための絵。縦線と x の値が緑、横線と y の値が黄。
- `--crop` の範囲を幅 `--width`（既定 1600）に縮尺してから線と値を描く。`--units px` の範囲は、渡した画素をそのまま使う（小数は切り捨て。以前は幅・高さで割って掛け直していて、1920 幅の 123 が 122 になるなど、1 画素ずれることがあった。正規化座標の切り方は変わらない）。`--step` を省くと、正規化座標では範囲の幅で 0.05（半分より広い）・0.02・0.01（0.15 以下）、画素では 100。
- 正規化座標の目盛りは、実制作の格子の台本と同じ式で、同じ画像と範囲なら画素まで同じ絵になる（段階 1 の静止画で、全体・中くらい・狭い範囲の 3 通りを確かめた）。
- 16 bit の画像（深度）は 257 で割った灰色、float の画像は 0..1 を 255 倍した灰色で見せる。アルファは捨てる（cv2 で読むのと同じ）。
- `--out` の拡張子で形式が決まる: `.png`、または `.jpg`・`.jpeg`（品質 90。大きな絵を軽く渡すとき）。ほかの拡張子は止める。以前は `.jpg` を渡しても PNG の中身を書いていた（拡張子と中身の食い違い）。「画素まで同じ絵」は PNG のときの話で、JPEG は圧縮で画素が変わる。JPEG は合成素材で確かめた。

**静止画シートの目盛り（`mv fx stills --guides`）**
- 各版のマスに、元画像の正規化座標の格子を重ねる。cover の切り出しと、その時刻の camera（視差 1）で写すので、絵と一緒に動く。深度視差の変位は含めない。
- `lights` は spec の光の位置（十字）・影響半径（円）・id を桃色で、`masks` は各マスクの 0.5 の輪郭と id を水色で描く。`--guides` だけなら `grid,lights`。
- `--grid-step` で格子の間隔を決める（省けば、見えている幅から 0.05 / 0.02 / 0.01）。目盛りの有無と間隔は key に入るので、ファイル名が分かれる。

**静止画シートの基準の列（`mv fx stills --reference`）**
- 基準の動画（公開版の切り出しや `fx legacy` の `legacy.mp4`）の、時刻 `--reference-offset + t` に最も近いコマを、先頭の列に置く（`mv inspect`・`mv sheet` と同じ読み手。復号順のコマ番号）。読んだ fps（小数 2 桁）が spec の fps と同じとみなせれば、丸めていない spec の fps でコマを数える（24000/1001 の動画を 23.98 で数えると、300 秒で 1 コマずれるため）。違う fps なら、読んだ fps で数える。
  `--reference-offset` は「基準の動画の何秒目がショットの 0 秒か」。基準の列には目盛りを重ねない。
- 動画の外の時刻は止める。縦横比が出力と違えば、引き伸ばして並べ、warnings に残す。基準の動画の sha256・offset・ラベル・使ったコマ番号は key と結果の JSON に入る。
- ラベル（`--reference-label`）は ASCII だけにする（ラベルの字体に日本語が無いため）。

**比較動画（`mv fx compare`）**

```sh
uv run mv fx compare fx_runs/<run_id> --reference reference.mp4 --reference-label published
```

- 上の段に基準の動画と `both`（W/2×H/2）、下の段に `base`・`layers`・`light`（W/3×H/3）、最下段にコマ番号・ショットの時刻・基準の動画の時刻を置く。
  これは実制作の比較の台本と同じ並びで、段階 1 の run で作り直すと、5 つの枠がずれ 0 で重なった（下の段の y は、実制作の台本の 585 を ffmpeg が 4:2:0 の都合で置いた 584 と同じ偶数）。
- 描き直さない。run の版の MP4（manifest の sha256 と同じであること。違えば止める）を復号して並べる。描いていない版の枠は背景のまま。
- run の i コマ目の隣に、基準の動画のコマ `round((offset + 区間の開始 + i/fps)·fps)` を置く。コマを 1 対 1 に並べるので、基準の動画の fps は run と同じであること（ffmpeg の fps の表示は小数 2 桁なので、0.005 までの差だけを同じとみなす。24 と 23.976 のような違いは、並べるとだんだんずれるので止める）。同じとみなしたら、式の fps は丸めていない run の fps（読んだ値で数えると、offset が大きいほど最初のコマがずれる）。記録の `reference.fps` は読んだ値、`fps_used` は数えた値。区間の途中で基準の動画が終われば止める（途中までのファイルは残さない）。
- 音声は run の版の音声（spec の音声の区間）。書式は版の MP4 と同じ（BT.709）で、書いた後に technical_pass を通す。
- 出力の既定は `<run の親>/compare-<run_id>-<key8>.mp4`。隣に同じ名前の `.json`（`fx-compare/0.1`。run と各版の sha256、基準の動画の sha256・offset・最初のコマ、並び、技術検査）を書く。

## run と再現性

```
<out>/                          既定は <spec のディレクトリ>/fx_runs/
├── <UTC run_id>/               例: 20261024T120000Z-1a2b3c4d（末尾 8 桁は key の先頭）
│   ├── spec.json               spec の写し（素材パスは spec の元ディレクトリ基準。素材の記録は manifest の assets）
│   ├── manifest.json  render.log
│   ├── base.mp4  layers.mp4  light.mp4  both.mp4  grid.mp4
├── index.json                  key → run_id（成功した run だけ）
├── acceptance.jsonl            人間の判定（追記のみ）
└── stills-<key8>.png
```

**manifest**（`fx-run/0.1`）: spec の sha256（元ファイルと正規化形の両方）、全素材の sha256・寸法、engine（版 + **fx パッケージの全ファイル（.py と schema）の sha256 から作る指紋**）、
ライブラリ版（python・numpy・opencv・Pillow・ffmpeg）、seed、区間（start・duration・fps・frames）、出力寸法・scale、版ごとの
出力パス・frames・sha256・technical_pass・検査内容・有効な機能（look があれば `look` も）・`empty`、`look`（`applied` / `disabled` / `absent`）、`depth`（深度視差の記録 `pivot`・`pivot_from`・`motion`。深度が無ければ null）、`overlays`（`state`: `applied` / `disabled` / `absent` と、使うコマの sha256 の記録 `layers`）、warnings、status。

**status** は `running → succeeded | failed`。失敗（例外・技術検査不合格・Ctrl-C）しても過去の成功 run と `index.json` は変わらず、
失敗した run は原因つきで残る。プロセスが強制終了して `running` のまま残った run は、次に同じ出力先を使うときに `failed`（interrupted）へ直す。
同じ出力先を同時に使うことはできない（2 つ目は「already running」で止まる）。

**キャッシュ**: key = sha256(正規化 spec（look を含む。`--no-look` なら look を外したもの）+ 全素材の sha256 + engine 指紋 + 版の集合 + 区間 + 出力寸法・scale + グリッド有無 + ライブラリ版)。
`index.json` にあり、出力が揃って sha256 が manifest と一致し technical_pass の run があれば、再描画せず `reused: true` を返す。`--force` で作り直す（新しい run になり、index は新しい方を指す）。
**描画に影響する入力は必ず key に入れる**（古い絵を返さないため）。`x_` の鍵も key に入る（コメントだけの変更でも作り直しになる、安全側）。

**technical_pass** — ffmpeg だけで行う構造検査（ffprobe 不要）: 全復号でエラーが無い・寸法・fps・フレーム数（= `round(duration×fps)`）が一致・
色タグが `bt709 / tv / yuv420p`・音声ありなら尺が許容内（1 フレーム + AAC 1 パケット）。**絵の良し悪し・同期の精度・作品としての採用は判定しない。**
不合格の run は `failed` になり、index に入らない。

## legacy 接続

実制作レンダラ（例: 手元の `renderer.py CONFIG seg START END out.mp4` の形のスクリプト）を**リポジトリに入れずに**呼ぶ。
argv は `[python, renderer, config, "seg", start, end, out]`（`end = start + duration`、`out` は run 内の一時名）。

- **区間の単位**（`--units`）:
  - 既定の `seconds` は、秒で渡す。
  - `--units frames --fps N` は、フレーム番号の整数で渡す。`start = round(start秒×N)`、`end = start + round(duration×N)` で、
    `end` のフレームは含まない（`range(start, end)` を描く形）。
  - 実制作レンダラの多くはこちらの形で受け取る。`--fps` が無いと拒否する。
  - manifest の `interval` に `units` と、フレームのときは `frame_range` が残る。

- **インタープリタ**: `--python`（既定はこの Python）。フォルダを含む相対パスは、今いるフォルダから見て存在すれば絶対パスにする
  （子はレンダラの作業ディレクトリで起動するので、そのままだとそこからの相対で探されて見つからない）。venv の python のリンクはたどらない。
  `--python-flags="-I -X utf8"` で、インタープリタの引数をレンダラの前に置ける（argv は `[python, -I, -X, utf8, renderer, …]`。値が `-` で
  始まるので `=` で書く）。
- 記録: renderer と config の sha256、argv、終了コード、所要時間、作業ディレクトリ（既定はレンダラのあるディレクトリ。`--cwd` で変更）。
- ログ: 子の標準出力・標準エラーを描画中に逐次 `legacy.log` へ書く（子の Python は `PYTHONUNBUFFERED=1`）。
- 検査: フレーム数は `round(D×fps)` から**最大 2 少ないまで**許容（実務の `-shortest`）、多いのは不合格。寸法・fps は `--width/--height/--fps` を指定したときだけ照合
  （`--fps` 未指定なら出力の fps から期待枚数を数える。**出力の fps も読めず `--fps` も無く期待枚数が決まらないときは `technical_pass=false`**（理由を `checks.failures` と manifest の `error` に記録。黙って合格にしない）。
  **出力の fps が読めなくても `--fps` を指定すれば、fps の照合は省き（読めないので比べられない）、指定した fps で期待枚数だけを照合する**（省いたことは manifest の `warnings` に残る。読めた fps は従来どおり指定値と照合）。全復号でエラーが無いこと。音声は検査しない。
- `--timeout` 既定は `max(600, 120×duration)` 秒。超えたら子プロセスごと止めて `failed`。
- **キャッシュしない**: 設定が参照する素材などレンダラの隠れた入力を fx は知らないため、毎回実行する（`index.json` に入らない）。
- 失敗しても `legacy.mp4` は作らず、過去の run は変えない。run の版名は `legacy`（`fx accept --variant legacy` で判定できる）。

### 区間を並べて描く（`--cuts`）

長い区間を、区切りのフレーム番号で分けて同時に描く。実制作の区間の並列描画（区切りごとにレンダラを `seg 最初 終わり out.mp4` で同時に
起動し、`seg_<最初>_<終わり>.mp4` を並べる台本）と同じ呼び方で、描いた区間は `mv deliver join` でそのままつなげる。

```sh
uv run mv fx legacy --renderer /path/to/renderer.py --config /path/to/config.json --units frames --fps 30 \
    --cuts 3981 4106 4231 4356 4481 4606 4728 --python-flags="-I -X utf8" --out fx_runs      # 6 区間を同時に
uv run mv deliver join fx_runs/<run_id> --out song_master.mp4 --audio song.wav --audio-start 132.7 --fade-out 0.5
```

- 区間は `[N0, N1)`・`[N1, N2)` …（終わりのコマは含まない）。区切りは 0 以上の整数で、増えていく順。`--units frames` と `--fps` が要り、
  `--start`・`--duration` とは一緒に使わない。区間ごとの argv は `[python, *flags, renderer, config, "seg", 最初, 終わり, out]`。
- `--jobs`（既定は区間の数。CPU の数まで）の数だけ同時に動かし、終わった所から次の区間を始める。`--timeout` は区間ごと
  （既定 `max(600, 120×区間の秒)`）。
- **1 つの run にまとめる**: fx の run は描いている間 `--out` のロックを持つので、区間ごとに別の run は同じ `--out` で同時に開けない。
  run のフォルダに `seg_<最初>_<終わり>.mp4`（5 桁。最後のコマが 5 桁を超えれば全部その桁にそろえ、名前の順 = 時間の順を保つ）と、
  区間ごとのログ `seg_<最初>_<終わり>.log`（先頭に argv、続けて子の出力）を並べる。描いている間の出力は `partial_*.mp4`。
- 記録（`manifest.json`）: `legacy`（renderer と config の sha256・python・python_flags・cwd・jobs・終了コード・所要時間）、`interval`
  （`cuts`・`frame_range`・合計のコマ数）、`segments`（区間ごとの argv・終了コード・秒・コマ数・sha256・構造検査）。`variants` は空
  （判定はつないだ元データで行う）。キャッシュしない。
- **検査**: 区間のコマ数は `終わり − 最初` にぴったり（つないだときにすき間・重なりを作らないため。1 本のときの 2 コマの許容は無い）。
  寸法は `--width/--height` を渡したときだけ、fps は `--fps` と照合する。全復号でエラーが無いこと。
- **失敗したとき**: 1 区間でも終了コードが 0 でない・timeout・出力が無ければ、動いている区間を子プロセスごと止め、まだの区間は始めない
  （記録の `error` に「ほかの区間が失敗したため止めました／描いていません」）。構造検査に 1 区間でも落ちたら、どの区間も最終名にしない。
  どちらも途中の `partial_*.mp4` は消し、ログは残す。run は failed で、`mv deliver join` に渡しても区間が無いので止まる。

**実制作との比較**（縦の Shorts 2 本。どちらも 6 区間で、実制作の区切りと同じ）:
- 実制作の並列描画の台本を今の環境で動かした区間と、`mv fx legacy --cuts`（同じ Python・`-I -X utf8`）の区間は、6 区間ともバイト単位で同じだった。
- 実制作が描いた当時の区間とは、今の環境では違った（復号した絵で平均 1.5 の差）。レンダラの絵は opencv の版で変わり
  （当時 4.14.0.94、今 5.0.0.93）、ffmpeg は同じ実行ファイルだった（imageio-ffmpeg の 2 つの版が同じ ffmpeg 7.1 を持つ）。
  当時の版の opencv を入れた Python を `--python` に渡すと、`mv fx legacy --cuts` の区間は 2 本とも当時の区間とバイト単位で同じになり、
  その run のフォルダを `mv deliver join`（同じ音の切り出しとフェード）に渡した元データも、実制作の記録の sha256 と同じだった
  （63,332,051 バイトと 78,586,291 バイト）。同じバイト列を得るには、描いた時と同じライブラリの版で動かす。
- 時間は 1 本目の 6 区間で、実制作の台本が 1.5 分、`mv fx legacy --cuts` が 110 秒（区間ごとに全コマを復号して検査する分が加わる）。

## overlay（透過レイヤーの重ね合わせ・FX-LYRIC-1）

Remotion などで描いた**透過の連番（PNG。straight α）**やアルファつきの動画を、土台（1 枚の画像か動画）に重ねて、fx の共通の書き出し（BT.709・tv・yuv420p）で H.264 にする。歌詞テロップを fx の出力に合成する入口。

```sh
uv run mv overlay --base base.png --layer lyrics_png/ --audio song.wav --fps 30 --out runs/overlay
uv run mv overlay --base fx_runs/<run_id>/both.mp4 --layer lyrics_png/ --layer sparks.mov    # 複数は下から順に重ねる
```

- 重ね方は straight α を前提に、sRGB の 8 bit の値のまま `layer × α + under × (1 − α)`（線形化しない）。アルファ 0 の画素は色を持たない前提。
- コマ数・fps・寸法が合わないものはエラー（勝手に合わせない）。土台が画像なら `--fps` が要り、コマ数はレイヤーから決まる（決まらなければ `--frames`）。土台が動画なら fps とコマ数は動画から。
- run（既定 `<土台のフォルダ>/overlay_runs/<run_id>/`）に `overlay.mp4`・`manifest.json`・`render.log` を残し、`index.json` に key → run_id を登録する。key は土台・各レイヤーの使うコマ・音声の sha256 と設定から作り、同じ入力の成功 run は再利用する（`--force` で作り直す）。manifest の `overlay` の欄（土台・レイヤーごとの使うコマの sha256・音声・レイヤーごとの設定 `options`・書き出しの設定）は `fx_overlay.schema.json`（fx-overlay/0.2。`contracts/` の外）で検証してから書く。
- 書き出しの後に `probe.check_video`（technical_pass。寸法・fps・コマ数・色タグ・音声の尺）を通す。通らなければ run は failed。
- 書き出しは fx の render（cv2 を import する）なので fx extra が要る（仕上げと resize も cv2 を使う）。動画の土台・レイヤーはコマを復号順にそのまま読み（`-fps_mode passthrough`）、タグが bt709 なら行列を指定して読む（dance / inspection と同じ）。連番の並びは数字の大小（`frame2` < `frame10`）。アルファの無い連番・動画はエラー（連番は読む各コマで確かめる。アルファの無いコマは不透明になって土台を覆うため）。Remotion の実際の連番ではまだ通していない（JIZURA の連番では通した。下の「実作品の連番で通した記録」）。

**レイヤーごとの設定（`--layers`。fx-overlay-layers/0.1）** — `--layer` の代わりに、設定ファイル（`src/mv_pipeline/fx/fx_overlay_layers.schema.json`）で重ねる。

```json
{
  "schema_version": "fx-overlay-layers/0.1",
  "layers": [
    {"path": "lyrics_png", "first_frame": 3066, "missing": "transparent",
     "style": {"tint": [255, 250, 255], "shadow": {}, "glow": {"color": [150, 70, 230]}}},
    {"image": "title.png", "start_s": 2.5, "end_s": 11.5, "fade_in_s": 1.5, "fade_out_s": 1.5,
     "style": {"backdrop": {}, "glow": {"color": [235, 150, 60], "amount": 0.75, "sigma_px": 18}}}
  ]
}
```

```sh
uv run mv overlay --base fx_runs/<run_id>/both.mp4 --layers layers.json --audio song.wav
uv run mv overlay --base title_bg.png --fps 30 --frames 300 --layers cards.json      # 土台が画像で、コマ数を決めるレイヤーが無いとき
```

| 項目 | 既定 | 内容 |
|---|---|---|
| `path` / `image` | （どちらか） | 連番のフォルダかアルファつきの動画 / 1 枚の透過画像（`start_s`・`end_s` が要る） |
| `first_frame` | なし | 出力の 0 コマ目に当たる、連番のコマ番号（ファイル名の最後の数字）か動画のコマ番号。曲全体の番号で書いた連番から区間を取り出す。無ければ 0.1 と同じ並びの順で、コマ数が出力と同じであること |
| `missing` | error | `first_frame` のとき、無いコマを止めるか（`error`）、透明として飛ばすか（`transparent`）。飛ばした数は記録の `missing_frames` |
| `alpha` | straight | `premultiplied` は色にアルファが掛かったもの（読むときに straight に直す） |
| `resize` | false | 土台と大きさが違うときに縮尺する（縦横比は 1% 以内。縮めるなら INTER_AREA）。無ければ違いはエラー。連番は 1 枚目だけでなく、読む各コマの寸法を同じ規則で確かめる（途中のコマの寸法の違いを黙って縮尺しない） |
| `resize_space` | straight | `resize` で縮尺するときの補間。`straight` は色とアルファを別々に補間する（実制作の重ねと同じ。透明な所の色が黒だと、字の縁が暗くなる）。`premultiplied` は色にアルファを掛けてから補間して戻す（縁が暗くならない）。`alpha: premultiplied` のレイヤーは、どちらでもそのまま補間する |
| `opacity` | 1 | 不透明度 |
| `start_s` / `end_s` / `fade_in_s` / `fade_out_s` | — / — / 0 / 0 | 1 枚の画像を重ねる時刻 `[start_s, end_s)` と、出入りの秒（smoothstep）。出たままにするなら `fade_out_s` 0 |
| `style.tint` | なし | 本体の色 = tint × 輝度（白い単色の字に色をつける）。無ければレイヤーの色 |
| `style.shadow` | amount 0.45・sigma_px 4・gain 1.5 | ぼかしたアルファ × gain（0..1 に切る）× amount の分だけ下を暗くする |
| `style.glow` | color（必須）・amount 0.9・sigma_px 14 | color × ぼかしたアルファ × amount を足す |
| `style.backdrop` | amount 0.55・dilate_px 5・iterations 3・sigma_px 26・gain 1.6 | アルファを dilate_px の正方形で iterations 回太らせてぼかした後光の分だけ下を暗くする（明るい所でも字が立つ） |

- 仕上げは表示用の値（sRGB の 0..255）の float の上で、後光 → 影 → 光彩 → 本体（`下 × (1 − α) + 色 × α`）の順に掛け、どの項にも不透明度を掛ける。全部のレイヤーを重ねてから 1 回だけ四捨五入する。これは実制作の 2 つの重ねの式（歌詞の連番に掛けた式・最後のカードに掛けた式）と同じ式・同じ順で、既定値も実制作の値。書き写した式とは float32 の値まで同じ（試験で確認）。
- 1 枚の画像（`image`）のレイヤーは、描画の前に仕上げ（後光・影・光彩）と有効範囲（アルファ・仕上げのどれかが 0 でない最小の矩形）を 1 回だけ事前計算して使い回す（`layering.prepare_layer`・`apply_prepared`。spec の `overlays` も同じ）。有効範囲の外は触らず、有効範囲の中も float32 の掛け順まで同じ式で計算するため、出力は全面演算とビット単位で同じ（1920×1080・24fps・2,496 コマ・静止画 18 レイヤーの実測で、描画が 564.5 秒 → 115.0 秒になり、書き出した MP4 80,789,158 バイトの SHA-256 が一致した）。
- 長さ（`sigma_px`・`dilate_px`）は出力の短い辺を 1080 としたときの画素（1920x1080 でも 1080x1920 でもそのままの画素。縮めた下見では一緒に縮む）。
- 仕上げ・不透明度・`premultiplied`・1 枚の画像の無いレイヤーだけなら、0.1 と同じ式（レイヤーごとに 8 bit へ丸める）で、`--layer` と同じ絵になる。
- 段階 1 の 0.2 の描画に、見本の字の連番を公開版の歌詞と同じ仕上げで重ね、公開版と並べて見た（白に近い桃の本体・紫の光彩・影）。
- **実作品の連番で通した記録**（2026-11-21。今の main で重ね直した。制作のときの main より後の版）: 2026-11 に完成した MV の歌詞（JIZURA で書き出した、字の色を焼いた straight α の連番。
  曲全体のコマ番号の名前・`first_frame`・`missing: "transparent"`・仕上げ backdrop と shadow の既定値）と、終わりのカード（仕上げなしの連番）で確かめた。
  - 縦の Shorts の 1 本目（1080×1920・807 コマ）: 制作と同じ土台と連番（sha256 は run の記録と同じ）で `mv overlay --layers --crf 16` を通し、`overlay.mp4` が制作の出力とバイト単位で同じだった。
  - 本編（1920×1080・5,544 コマ）: 題字のカード（1 枚の画像。`start_s`/`end_s`・0.8 秒の出入り）と歌詞の連番（3,620 枚）の 2 層を、今の main で重ね直し、
    `overlay.mp4` が制作の出力とバイト単位で同じだった（制作は、1 枚の画像の層を事前計算する変更（#235）より前の版）。
  - 時刻（縦の 1 本目）: 出力の各コマに、連番のどのコマ番号が重なっているかを、前後 1 コマの連番を同じ重ね方（`layering.apply_layer`）で土台に重ねた画と比べて確かめた。
    連番のコマが前とも後とも違う 187 コマ（3 コマおき）のうち 186 コマで、同じ番号のコマを重ねた画が出力にいちばん近かった（2 番目に近い画との二乗誤差の比は中央値 1.6。
    残る 1 コマは、前のコマとの差が 0.03% の同点）。
  - 縁と色（縦の 1 本目）: 仕上げの無いカードだけを重ねた 130 コマで、期待値 `下 × (1 − α) + 色 × α` と出力の輝度の差を見た。縁（0.05 < α < 0.95）は平均 −0.42・絶対値の平均 1.30、
    内側（α ≥ 0.95）は −1.20・1.37、外側（α ≤ 0.05）は +0.16・1.24 で、どれも H.264 の符号化の差と同じ大きさだった（縁だけ暗い・明るいといったずれは無い）。
  - 歌詞の連番は JIZURA で書き出したもので、Remotion の実際の連番ではまだ通していない。

### spec の中で重ねる（`overlays`）

`mv overlay` は書き出した動画に後から重ねるが、fx-shot の `overlays` は**描画の中で**重ねる（FX-LYRIC-1）。書き出しが 1 回で済み（圧縮が 2 度掛からない）、look の後・最後の 8 bit への丸めの前に重ねるので、実制作の描画と同じ順になる。

```json
"overlays": [
  {"path": "lyrics_png", "first_frame": 3066, "missing": "transparent",
   "style": {"tint": [255, 250, 255], "shadow": {}, "glow": {"color": [150, 70, 230]}}},
  {"image": "title.png", "start_s": 2.5, "end_s": 4.0, "fade_in_s": 0.5, "fade_out_s": 0.5}
]
```

- 各要素は `--layers` の layer と同じ形（`fx_overlay_layers.schema.json` で検証する）。違いは、`path` が連番のフォルダだけ（動画は `mv overlay` で重ねる）なことと、時間が**ショット時刻**なこと。
- 連番のコマは、ショット時刻 t のいちばん近いコマ n = round(t·fps)（grain と同じ丸め）。`first_frame` が無ければ連番はショット全体のコマ数とちょうど同じ枚数で n 枚目、あれば番号 `first_frame + n` のファイル。`--start` で区間を切っても、同じ時刻は同じコマになる。
- 大きさは spec の `output` と同じであること（`resize: true` なら縦横比 1% 以内で縮尺）。`--scale` の下見では一緒に縮める。仕上げの長さ（`sigma_px` など）も、描画の短い辺に合わせて縮む。
- 連番は 1 枚目だけでなく、読む各コマで、アルファがあることと寸法（spec の `output` に対して）を確かめる（アルファの無いコマは不透明になって絵を覆うので止める）。
- **全 4 版に同じものを**重ねる（look と同じ）。版の `features` に `overlays` が載る。`--no-overlays` で外して描ける（key が分かれる。manifest の `overlays.state` は `disabled`）。
- 計算: look があれば、look の float（切り捨ての前、0..255 に切ったもの）に重ねてから切り捨てる。look が無ければ、`to_srgb8` の値に重ねて四捨五入する。これは、書き出した版に `mv overlay` で重ねるのと同じ値（圧縮の前のコマで、試験で確認）。
- **見えるものが無い時刻は、overlays の無い spec とバイト単位で同じ**（重ねの経路を通らない）。見える時刻でも、重ねの届かない画素は同じ値になる。
- run の key には、使うコマ（ショット全体）と画像の sha256 が入る。連番の 1 コマを描き直せば、作り直しになる。
- 段階 1 の 0.2 の spec に見本の字の連番を overlays として重ねた描画は、書き出した版に `mv overlay` で重ねたものと平均 1.3〜2.6/255 の差だった（向こうは圧縮が 2 度掛かる分）。

## timeline（複数のショットをつなぐ・fx-timeline/0.2）

いくつものショット（fx-shot の spec か、動画）を時刻順に並べ、カット・クロスフェード・黒から上げる・フラッシュ・焼け抜けでつないで 1 本にする。
設定は `fx-timeline/0.2`（`src/mv_pipeline/fx/fx_timeline.schema.json`。実験的で、`contracts/` の外）。

0.2 は 0.1 につなぎの焼け抜け（`burn`。[下の「焼け抜け」](#焼け抜けburnfx-timeline02)）を足した版。`"schema_version": "fx-timeline/0.1"` の timeline は 0.1 の schema
（`fx_timeline_0_1.schema.json`）で検証してそのまま読め、絵は 0.2 の実装でもバイト単位で同じ（デモの timeline の 6 秒 144 コマと 3 秒 72 コマを、変更の前後で比べて確認）。
0.1 の timeline に burn を書くと拒否する（`schema_version` を `fx-timeline/0.2` に書き換えれば、ほかの項目はそのまま読める）。
デモの timeline は 0.1 のまま書く（burn は入れていない）。

```sh
uv run mv fx timeline demo projects/fxtimeline                     # spec のショット 3 つと動画のショット 1 つ、black・xfade・flash でつなぐ timeline.json（頭の枠つき）
uv run mv fx timeline plan projects/fxtimeline/timeline.json       # ショット・つなぎ・秒・いちばん近い拍の表（描かない）
uv run mv fx timeline render projects/fxtimeline/timeline.json     # timeline.mp4 と timeline.json を run として出す
uv run mv fx timeline new shots/01/shot.json shots/02/shot.json --starts 0,3.2 --duration 6.4 --out timeline.json   # spec の並びと始まりの秒から書く（描かない）
```

`mv fx timeline new` は、ショットの spec（`mv fx quick` の shot.json など）を渡した順に、`--starts` の秒から次の始まりまで並べた timeline.json を書く（最後のショットは `--duration` まで）。
spec と音（`--audio`）のパスは timeline.json のフォルダからの相対にする（フォルダの外は止める）。大きさ・fps の既定は最初の spec の output、crf の既定は 18。
つなぎは、最初のショットが `--first`（cut か `black:秒`）、2 つ目からが `--transition`（cut・`xfade:秒`・`black:秒`）。
書く前に render と同じ読み方で確かめ、注意（ショットが spec の長さを超える・fps が違う）を出す。手で直した timeline は守る（違えば止まる。`--force`）。
cv2 は使わない。複数の静止画から歌詞付きの縦の短い動画を作る流れは [レシピ](recipes/stills-shorts.md)。

```json
{"schema_version": "fx-timeline/0.2", "output": {"width": 1080, "height": 1920, "fps": 30, "crf": 18}, "duration_s": 24.9,
 "beats": {"path": "beats.json"}, "audio": {"path": "song.wav", "offset_s": 132.7},
 "look": {"vignette": {}, "grain": {}}, "pulse": {"amount": 0.006, "sections": [[0.079, 22.148]]},
 "shots": [{"spec": "shots/a.json", "start": 0, "transition_in": {"type": "black", "duration_s": 0.5}},
           {"spec": "shots/b.json", "start": {"beat": 4}, "offset_s": 0.5, "transition_in": {"type": "xfade", "duration_s": 0.4}},
           {"spec": "shots/c.json", "start": 3.7, "snap": true, "transition_in": {"type": "flash", "strength": 0.6}},
           {"video": {"path": "clips/walk.mp4", "speed": 0.9, "offset_s": 0.5},
            "camera": {"keys": [{"t": 0, "zoom": 1.0, "center": [0.55, 0.5]}, {"t": 2.7, "zoom": 1.04, "ease": "in_out"}]}, "start": 6.4},
           {"video": {"path": "clips/fire.mp4", "speed": 0.8, "loop": {"frames": [6, 24], "mix": 0.5}}, "start": 9.1},
           {"spec": "shots/d.json", "start": 12.0, "transition_in": {"type": "burn", "duration_s": 0.5, "seed": 3, "edge": {}, "char": 0.6}}]}
```

- **ショット**は `start` の昇順に並べる。各ショットは、次のショットの `start` まで続く（最後のショットは `duration_s` まで）。最初のショットは 0 秒から始める。
  ショットは `spec`（fx-shot の spec）か `video`（動画）のどちらか一方を持つ。
- **spec のショット**の描き方:
  - spec の 1 コマを描く。版は `variant`（既定 both）で選ぶ。
  - 大きさは timeline の出力の大きさ。
  - 描く時刻はショットの中の時刻 `offset_s + (t − start)`。
  - spec の look と overlays は、ショットの中で掛かる。
  - spec の audio は使わない。音は timeline の `audio` を使い、`offset_s` は timeline の 0 秒に当てる音声の中の秒。
    spec の audio のファイルは無くても止まらず、key にも入らない。
- **動画のショット**の描き方:
  - 動画のコマを、fx の静止画と同じ道筋で描く。出力の縦横比で中央を切り出し（cover）、出力の大きさに縮め、線形にしてカメラを掛け、sRGB に戻す。
    同じコマが続く動画のショットは、そのコマを絵にした fx の静止画のショット（深度・layers・lights なし）とバイト単位で同じになる。
  - カメラは `camera.keys`（fx-shot の keys と同じ書き方で、`t`・`zoom`・`center`・`ease`）。時刻はショットの中の秒 `t − start`、`center` は動画の正規化座標。既定は寄りなし・中央。
    `frame`・`clamp`・`punch` も fx-shot と同じ（[カメラの視野と顔の枠](#カメラの視野と顔の枠fx-shot03)）。`frame: "source"` なら動画の全体が板になり、縦の出力で横の動画を左右に追える。
  - 顔の枠は動画のショットに `faces` で書く（fx-shot の `faces` と同じ形。座標は動画の正規化座標）。spec のショットは spec の `faces` を使い、timeline には書けない。
  - 動画のコマ位置は、実制作のレンダラと同じ式で決める。
    - 既定: 位置 = (`offset_s` + (t − start)·`speed`)·`fps`。`fps` は既定でファイルの fps で、書けば上書きできる（実制作の縦のレンダラは 16 に決めていた）。
    - `loop`: コマ `frames[0]`〜`frames[1]` を繰り返す。τ = (t − start) + `start_s`、p = (τ·fps·`speed`) mod (区間 − `crossfade_frames`) で、
      位置は `frames[0]` + p。p が `crossfade_frames`（既定 6）より小さい間は、区間の頭（重み p/crossfade_frames）と尻尾（残りの重み）を重ねる。
      `crossfade_frames` は区間の半分まで（それより長いと、重ねが終わる前に折り返して境目で絵が飛ぶ）。
      `mix` > 0 なら、時刻 τ·`mix_speed` + `mix_offset_s`（既定 0.77・0.41）のもう 1 本を重み `mix` で重ねる（同じ繰り返しを目立たなくする。既定 0。実制作は 0.5）。
      `loop` と `offset_s` は一緒に使えない（ループの中の位置は `loop.start_s`）。
  - 小数の位置は前後のコマを `cv2.addWeighted` で混ぜる。位置は 0〜コマ数 − 1.001 に止めるので、動画の終わりを越えると最後のコマのままになる。
    loop の重ねは float で足して切り捨てる。どれも実制作と同じ。
  - 読み方: タグが bt709 の動画は ffmpeg で行列を指定して読み、タグの無い動画は OpenCV で読む（dance と同じ読み手）。
    復号したコマは、動画のショットごとに 8 コマ（loop は区間 + 2 コマ）まで持つ。
  - 実制作の縦のレンダラの `breath`（ループの炎の明るさの揺れ）は演出なので、ここには無い。
- **時刻**は次のどれかで書ける。dance と同じ書き方で、拍は `beats` から引く。
  - 秒
  - `{"beat": n}`
  - `{"bar": n, "beat": m}`
  - `{"frame": n}`
- **snap**: `snap: true` で、start をいちばん近い拍に寄せる。
  - 0 秒以下は 0 秒にする。
  - 終わりの 0.01 秒以内は終わりにする。
  - 同じ距離なら前の拍を選ぶ。
- **つなぎ**（`transition_in`。既定は cut）は、表示の値（0..255 の float）の上で計算する。xfade・black・flash は実制作のレンダラと同じ式。

| type | 式 |
|---|---|
| `cut` | そのまま |
| `xfade` | `start` から `duration_s` の間、前のショットを描き続けて 前·(1 − a) + 今·a（a = smoothstep((t − start)/duration_s)） |
| `black` | `start` から `duration_s` の間、今·smoothstep((t − start)/duration_s) |
| `flash` | `start` から `window_s` の間、今 + (`color` − 今)·`strength`·exp(−(t − start)·`rate`)。既定は `strength` 0.75、`color` (235, 210, 255)、`window_s` 0.30 秒、`rate` 13 |
| `burn` | `start` から `duration_s` の間、前のショットを描き続けて、ノイズの形に焼け抜ける（0.2 で足した。式は[下の「焼け抜け」](#焼け抜けburnfx-timeline02)） |

- **look**: timeline の `look`（fx-shot と同じ書き方）は、つないだ後の全体に掛ける。
  - 時刻は timeline の t を使う。
  - 実制作と同じく、色調整・周辺減光・粒状感はつなぎの後に掛かる。そのため、黒から上げる頭のコマにも粒が乗る。
  - ショットの spec の look は、つなぐ前に掛かる。全体で揃えたい仕上げは timeline の look に置く。
  - 最後に 0..255 に切り、切り捨てる。
- **拍の脈**（`pulse`）: 拍ごとに、全部のショットの camera の zoom に (1 + `amount`·exp(−(t − 直前の拍)·`decay`)) を掛ける。
  実制作の 2 つのレンダラの `beat_pulse` と同じ式で、実制作は Shorts が 0.006、本編が 0.010（`decay` の既定 9 も同じ）。
  - `beats` が要る。直前の拍は t より前の最後の拍（t がちょうど拍なら 1 つ前の拍。実制作と同じ）。最初の拍より前は 0。
  - `sections`（[始め, 終わり) の並び。秒か拍の参照）の外は 0。無ければ全体に掛ける。
  - spec のショットにも動画のショットにも掛かる。顔の枠（`faces.json`）と hooks の `view` も、同じ脈で動く。
  - `punch` があれば、(1 + 脈)·押し込み を掛けてから 1 で止める（実制作の縦のレンダラと同じ順）。脈だけなら 1 で止めない（本編のレンダラと同じ）。
  - 層の視差の基準（最初のコマの状態）は脈を入れずに決める。そのため、脈が 0 の時刻の画は、pulse が無いときと同じになる。
  - `mv fx timeline plan` の表の頭に、脈の強さと区間を出す。
- **止まるもの**:
  - 最初のショットが 0 秒から始まらない。
  - 長さが 0 以下のショットがある。snap で同じ拍に寄った場合もこれに当たる。
  - 最初のショットに xfade か burn を付けた。
  - xfade・burn・black がショットより長い。
  - `fx-timeline/0.1` の timeline に burn を書いた。
  - beats が無いのに snap か pulse を使った。pulse の区間の始めが終わりより後。
  - ショットに `spec` と `video` の両方がある、またはどちらも無い。動画のショットに `offset_s`・`variant` を、spec のショットに `camera` を書いた。
  - 動画が見つからない。`loop` と `offset_s` を一緒に書いた。ループの区間が `crossfade_frames` より長くない、または `crossfade_frames` が区間の半分より長い。カメラのキーの `t` が昇順でない。
  - 描くとき: ループの終わりのコマが動画の最後のコマを越えている。
- **注意（warnings）として残るもの**:
  - spec の長さを超えて描く。カメラは終わりの値のままになる。次のショットが xfade か burn なら、その間も前のショットを描くので、その分も数える。
  - spec の fps が timeline の fps と違う。
  - snap で start が 0.25 秒より大きく動いた。
  - 動画のショットが動画の最後のコマを越えて描く（その秒から後は最後のコマのまま。次のショットの xfade・burn の間の分も数える）。動画の縦横比が出力と違い、cover で切った。カメラの視野が動画の外へ出る（これも次のショットの xfade・burn の間まで見る）。
- **run**は `<timeline のフォルダ>/fx_runs/<run_id>/` にできる。
  - 中身は `fx_timeline.json`（写し）・`timeline.mp4`・`timeline.json`・`manifest.json`・`render.log`。
  - 顔の枠を持つショットがあれば `faces.json` も書く。コマごとに、そのコマのショット（xfade・burn の間は入ってくるショット）の顔の枠をカメラで画面へ写したもの。
    形は `mv gate check` の `faces` と同じ `[{"start", "end", "box", "role", "estimated"}]`（box は画面の正規化座標）で、gate の設定の `faces` にそのまま渡せる。
    推定の枠（`estimated: true`）との重なりは、gate では不合格にせず要確認になる。
  - manifest の kind は timeline で、版は `timeline` の 1 つ。
  - key には次のものが入る。正規化した timeline、各ショットの spec と素材の sha256（overlays のコマも。spec の audio は入らない）か動画の sha256、timeline の音声、fx の指紋、区間、出力寸法と scale、ライブラリ版。
  - 同じ入力なら描き直さない（`--force` で描き直す）。ショットの spec や動画を 1 つ変えれば描き直しになる。
- **`timeline.json`** は `mv gate check` が読む形。dance-timeline/0.1 に `beats`・`seam_info`・`flash_info` を足したもので、字幕は無い。
  - `clips` の kind は、spec のショットが `fx-shot`、動画のショットが `video`。
  - 切れ目はショットの頭。kind はつなぎの種類。
  - フラッシュは flash のつなぎ。mode は `lerp_display`。
  - `beat_exempt` と `align`（beat / downbeat）はショットに書く。
  - gate の設定に `beats` が無ければ、timeline の拍で照合する。
- **字幕**は描かない。歌詞は書き出した `timeline.mp4` に `mv overlay` で重ねる（実制作と同じく、仕上げの後に字が来る）。
- 前処理したショットはメモリに 2 つまで持つ。順に描くので、古いものから捨てる。同じ spec のショットは前処理を共有する。

### 本編の timeline から縦の Shorts を作る

本編（横）の timeline の一部を、縦（1080×1920）の Shorts に作り直す手順。2026-11 に完成した MV から、この手順で縦の Shorts を 2 本作った（ユーザーが採用）。
能力カタログの `workflow.shorts_from_timeline` は、この手順を道具の順に並べたもの。

1. **区間**: 本編の時刻 T0 から L 秒。歌の行の切れ目（前の行の伸ばしが切れた後から、次の行の歌い出しの前まで）に合わせ、コマにそろえる（T0 = コマ番号 / fps）。
   長さは公開先の決まりに合わせる（その 2 本は 1 分以内）。
2. **timeline**: 本編の timeline を写し、`output` を縦にする。区間のショットだけ縦用の spec に差し替え、時刻（ショットの `start`・拍の脈の `sections`・hooks の中の時刻）は本編のままにする。
   区間の外のショットは残したままでよい（描くのは区間だけ）。
   - 区間の頭に決め絵を置くなら、その絵の縦用の spec を `start` が T0 のショットとして足す。
     区間の中のショットを抜けば、その前のショットがそのぶん延びる（その MV では、最後の絵を長く見せるために 2 ショットを抜いた）。
   - 縦用の spec は、元の spec を写して `camera` を `frame: "source"`・`clamp: true` にし、keys の `zoom`・`center` を縦の窓に合わせて書き直す
     （[カメラの視野と顔の枠](#カメラの視野と顔の枠fx-shot03)。`source` なら横の絵の左右を追える）。
   - `frame: "source"` は `layers`（planes・effects）・`lights` と一緒に使えない（止まる）。本編でそれを使ったショットは、縦では外すか、hooks で描く（その MV では塵の層を外した）。
   - `punch`（入りの押し込み）は zoom を 1 より小さくしない。keys の zoom が 1/(1 − amount) より小さいと、押し込みの頭が 1 で止まって浅くなる（zoom 1 なら押し込みは見えない）。
     押し込みを全部見せるなら、zoom を 1/(1 − amount) 以上にする。いちばん引いた画（zoom 1）から寄せるなら、ちょうど 1/(1 − amount)
     （その MV の頭の決め絵は amount 0.048・keys の zoom 1.05 で、zoom 1 から 0.4 秒で寄せた）。
3. **hooks**: 本編の hooks を写して使う。部品の位置は基準座標なので、縦の窓でもそのまま写る。hooks の `t` は timeline の時刻なので、時刻も本編のままでよい。
   - hooks がショットを spec のファイル名で見分けていると、縦用の spec の名前（例えば頭に `v_` を付けた名前）で外れ、その演出は止まらずに抜ける（その MV で踏んだ）。
     縦用の名前でも当たるようにして、要所のコマで演出が出ているかを見る。
   - 本編の確認版を `--scale` で決めたなら、[下見と本番の大きさで見え方が変わる部品](#演出の-hooks火空と天気明かり)の注意も同じ。
4. **描く**: `uv run mv fx timeline render TIMELINE --start T0 --duration L --hooks HOOKS.py`。`timeline.mp4` は T0 から始まる（`--start` は本編の秒）。
   - 要所のコマは `mv sheet timeline.mp4 --at …`（T0 からの秒）で並べて、顔・字の置き場・演出を見る。
   - 歌詞を重ねるなら、timeline の `output.crf` を低い値の中間（その MV は 10）にして、重ねで仕上げの crf（16）に 1 回だけ書く（強い圧縮を 2 回重ねないように）。
   - 縦の寄りでは、顔が窓の端に掛かりやすい。その MV では、ユーザーがスマホで 3 カットの顔の見切れを指摘し、カメラを動かして顔全体を入れた。
     spec の `faces` に顔の枠を書いて `mv gate faces TIMELINE --start T0 --duration L --out DIR` を通すと、描かずに全コマで、枠が画面から切れたコマを数える
     （[gate の「顔の見切れを数える」](gate.md#顔の見切れを数えるmv-gate-faces-と検査の-face_cut)。その MV の指摘前の版では、指摘された 3 カットだけが切れていた）。
5. **歌詞と終わりのカード**: 縦の配置で書き出した透過の連番を、曲全体のコマ番号の名前にして、`mv overlay --base timeline.mp4 --layers LAYERS.json` で重ねる（[overlay](#overlay透過レイヤーの重ね合わせfx-lyric-1)）。
   層の `first_frame` は区間の頭のコマ番号（T0 × fps）、字の無いコマは `missing: "transparent"`。本編の歌詞の時刻をそのまま使える。
   - 重ねた字と顔・手の重なりは、同じ layers.json と `mv gate faces` の `faces.json` を `mv gate check` の `overlay` に渡すと、全部のコマで数えられる
     （[gate の「重ねの字と顔」](gate.md#重ねの字と顔検査の-overlay)）。
   - 字と札は、縦画面の上・右・下の操作部品のおおよその範囲を避ける（dance の `ui_regions` の既定と同じ目安。上 0〜0.06、右 x 0.86〜・y 0.45〜0.88、下 0.80〜。画面の割合）。
     目安なので、スマホで確かめる。
   - 終わりのカード（本編への誘導）は、最後のカットの被写体に掛からない側に置く。本数がある Shorts で置き場をそろえるなら、全部の最後のカットで確かめる。
6. **音と書き出し**: `uv run mv deliver join overlay.mp4 --out master.mp4 --audio SONG.wav --audio-start T0`（[deliver](deliver.md)。頭 0.02 秒・終わり 0.25 秒のフェードが既定）。
   確認用は `mv deliver review-copy`、受け渡しの片は `mv deliver split`（受け渡しで MP4 の頭が書き換わるなら `--text-head`）。

**実作品で通した記録**（2026-11-21。今の main で描き直した。制作のときの main より後の版で、fx の指紋も違う）:
- 縦の 1 本目（807 コマ。1080×1920・24fps）: 縦の timeline（81 ショット）の区間に映る 15 ショット（静止画と 2 枚組、つなぎは cut・flash・xfade、hooks）を、
  制作と同じ入力で `mv fx timeline render` → `mv overlay --layers` → `mv deliver join` まで通した。`timeline.mp4`（crf 10）・`timeline.json`・注意の文、
  `overlay.mp4`、元データ（ユーザーが採用した版）が、どれも制作のものとバイト単位で同じだった。
- 本編（1920×1080・5,544 コマ・231.0 秒）: timeline（82 ショット＝静止画 57・2 枚組 12 組の 24・動画 1、つなぎは cut 77・black 1・xfade 3・flash 1、layers の effects（塵の粒）10 ショット・look・hooks）の全体を、
  制作と同じ入力で今の main の `mv fx timeline render` で描き直した。`timeline.mp4`（crf 10 の中間）・`timeline.json`・注意の文（81 件）が、制作の run とバイト単位で同じだった。
  続けて `mv overlay --layers`（題字のカードと歌詞の連番）と `mv deliver join` も通し、`overlay.mp4` と元データ（ユーザーが採用した版）も制作のものとバイト単位で同じだった。
- `mv fx timeline plan` の表は、縦の timeline（81 ショット）と本編の timeline（82 ショット）の両方で、描いた run の `timeline.json` のショットの区切り・つなぎと一致した。
- 制作の記録（照合の元）: 本編は、切り替わりのコマ（3 か所）が狙ったコマちょうどで、音は元の WAV と 7 か所の相互相関でずれ 0 サンプルだった。
  2 本の縦の Shorts（807 コマと 838 コマ）は、どの段も technical_pass で、ユーザーがスマホで見た指摘（顔の見切れ 3 カット）を直した版を採用した。
- 確かめていないこと: 動画のショット・拍の脈を含む縦の区間、burn・layers の planes・lights・深度・hooks の `particles.gather`、この手順を別の作品で通すこと。

### 焼け抜け（burn・fx-timeline/0.2）

前のショットがノイズの形に焼け抜けて今のショットが現れ、境目が光るつなぎ。火から次の場面へ移る所などに使う。
つなぎは 2 つのショットの画が要るので、hooks ではなく timeline のつなぎとして持つ。式は `src/mv_pipeline/fx/burn.py`（numpy だけ）。

```json
{"type": "burn", "duration_s": 0.5, "seed": 3, "scale": 0.08, "soft": 0.035,
 "edge": {"color": [255, 125, 35], "width": 0.05, "gain": 0.9}, "char": 0.6, "from": [0.5, 0.5], "bias": 0.0}
```

- **窓と色空間**は xfade と同じ。`start` から `duration_s` の間、前のショットを描き続け、表示の値（0..255 の float）の上で混ぜる。
  - 進みは p = (t − start)/`duration_s`。直線で 0 から 1 へ進む（xfade と違い、smoothstep は掛けない）。
  - `duration_s` だけが必須。ほかは既定値があり、`edge` と `char` は書いたときだけ効く（書かなければ、ただの焼け抜け）。
- **場** N（0..1）は、画面の正規化座標の上のなめらかなノイズ。
  - `seed`（既定 0）で模様が決まる。時刻では変わらない。
  - `scale`（既定 0.08。0.01〜4）は模様の大きさで、画面の幅に対する割合。粗いむらの升目 4 つ分に当たる（既定で、画面の幅に粗い升目が 50 個）。
  - 作り方: 格子の乱数を 3 次の補間（OpenCV の INTER_CUBIC と同じ核）でつないだむらを 2 つ足す。粗いむら（升目は画面の幅 × `scale`/4）を 0.7、
    升目がその 1/4 の細かいむらを 0.3。それを 0..1 に伸ばす。
  - 横も縦も画面の幅を物差しにするので、升目は正方形になる。画素の中心で読むので、解像度（`--scale`）を変えても同じ模様になる。
    0..1 に伸ばす最小と最大も、出力の解像度に依らない格子（粗い升目あたり 10 点。幅は 256〜1024 点に止める）で読む。そこからはみ出した山と谷は 0 と 1 で切る。
  - 細かいむらの升目（画面の幅 × `scale`/16）が 2 画素より小さくなる解像度では、細部が画素に負ける（既定の 0.08 なら幅 400 画素より下。粗いむらは同じ）。
- **しきい値**: thr = −R + p·(1 + 2·R)。R = `soft` + 縁の `width`（縁が無ければ `width` は 0 として数える）。
  - p = 0 で今のショットは 1 画素も出ず、p = 1 で前のショットは 1 画素も残らない。
  - 窓の頭のコマ（p = 0）は前のショット、窓が終わった最初のコマは今のショットと、バイト単位で同じ。
- **混ぜ方**: m = clamp((thr − N)/`soft`, 0, 1)、画 = 前·(1 − m) + 今·m。`soft`（既定 0.035）は境目のやわらかさ（場の値の幅）。
- **焦げ**（`char`。既定 0 = 無効）: 前線の少し先（まだ前のショットの側）の帯を暗くする。
  - 混ぜた画に (1 − `char`·c) を掛ける。c = clamp(1 − |N − thr − 0.353·R| / (0.471·R), 0, 1)。帯の中心でいちばん暗く（`char` の割合まで）、前後へ離れるほど元に戻る。
  - 既定の `soft` 0.035・`width` 0.05 では、前線の 0.03 先を中心に前後 0.04（R に比例して伸び縮みし、前線から R の内側に収まる）。
- **縁**（`edge`）: e = clamp(1 − |N − thr|/`width`, 0, 1) を、`color` × `gain` × e（255 で止める）でスクリーン合成する。焦げの後に重ねる。
  - `edge` を書けば、既定は `color` (255, 125, 35)・`width` 0.05・`gain` 0.9（`"edge": {}` で既定の縁。色は `fx.fire` の小さな炎の光と同じ橙）。
  - `edge` が無いか `gain` が 0 なら縁なし（どちらも同じ絵）。
- **広がり方**（`from`・`bias`）: `bias` > 0 なら、場を N·(1 − `bias`) + D·`bias` にする。
  - D は `from`（画面の正規化座標 [x, y]。既定は中央）からの距離で、いちばん遠い画面の隅で 1。`from` の近くから先に焼ける。
  - `bias` 0（既定）は純粋なノイズで、`from` は使わない。1 は `from` から丸く広がる。
  - `bias` が大きいほど場の値の幅が 0..1 より狭くなり、窓の頭と終わりで何も起きない時間が少し延びる。
- 前線から R より遠い画素は、前のショットか今のショットの値そのまま（縁と焦げは前線の近くだけ）。
- 時刻だけで決まり、状態を持たない。区間（`--start`）で描いても、全体を描いたときと同じコマになる。
- `timeline.json` の `seam_info` の kind は `burn`。拍との照合は xfade と同じく、焼け始めの `start` で行う。
- **確認の状況**: リポジトリの外の試作（1080p、0.5 秒）で同じ式を使った。この実装そのものは合成素材でだけ確かめた（実素材では未確認）。
  - 同じなのは、混ぜ方・縁の e・焦げの帯の式と、進みが直線であること（上の例の値では、しきい値をそろえれば同じ値になる。テストに式の写しがある）。
  - 違うのは次の 3 つ。しきい値の余白は R にそろえた（試作は thr = p·1.25 − 0.12）。縁の光はスクリーン合成にした（試作は発光のバッファに足してぼかす）。
    ノイズは、試作と同じ 2 つのむら（重み 0.7・0.3、升目は画面の幅の 1/48 と 1/192。`scale` 0.083 に当たる）を、解像度に依らない形に作り直した
    （乱数の並びが違うので、模様そのものは同じにならない）。

### 演出の hooks（火・空と天気・明かり）

作品ごとの演出（炎・火の粉・刃の火・灯・稲光・雨など）は、timeline のスキーマには入れず、Python の hooks で掛ける（dance の仕上げの hooks と同じ考え。
演出の値は作品ごとで、種類も多いため）。部品は公開の `mv_pipeline.fx.fire`・`sky`・`accent`・`particles`。
見本は `examples/fx/fire_hooks.py`（火）・`examples/fx/sky_hooks.py`（空と天気・明かり）・`examples/fx/particles_hooks.py`（粒）で、どれもデモの timeline 用。

```sh
uv run mv fx timeline render projects/fxtimeline/timeline.json --hooks examples/fx/fire_hooks.py
uv run mv fx timeline render projects/fxtimeline/timeline.json --hooks examples/fx/sky_hooks.py
uv run mv fx timeline render projects/fxtimeline/timeline.json --hooks examples/fx/particles_hooks.py
```

- hooks のファイルは `--hooks` で明示したときだけ実行する。関数はどれも任意で、渡した画を書き換えてよく、同じ形の画を返す。
  - `prepare(ctx)`: 描画の最初に 1 回。
  - `shot(img, t, view)`: ショットの画（つなぎの前）。`t` は timeline の時刻、`view` はそのショットのその時刻の見え方。
  - `final(img, t, ctx)`: つないだ後、timeline の look の前。`ctx.view_at(t)` はその時刻のショット（xfade の間は入ってくるショット）の `view`。
  - `img` は float32 (H, W, 3) の表示の値（0..255、ガンマ符号化。まだ切らない）。実制作の演出と同じく、色調整・周辺減光・粒状感（timeline の look）の前に掛かる。
  - 実制作の縦のレンダラの順は、ショットの演出 → つなぎ → 空の奥の色（`sky.grade`）→ 雨（`sky.rain`）→ 周辺減光・粒状感。
    ショットの演出は `shot` に、空の奥の色と雨は `final` に置くと、この順になる。
- `view`（`mv_pipeline.fx.view.View`。実制作の演出の部品の `Geo` に当たる）は、ショットの camera（層の視差 1。深度視差は入れない）で素材の座標を画面の画素へ写す。
  画素の中心が整数（cv2 の描画と同じ）。点と倍率は Python の float（実制作の `Geo` と同じ型）。
  - `view.point(u, v)`・`view.points(...)`: 元画像の正規化座標 → 画面の画素。`view.scale` は元画像の幅 1 が画面の何画素か。
    `view.px` は元画像の幅を 1920 とした 1 画素が画面の何画素か（決まった画素の既定値を持つ部品、例えば `embers` の `k` に渡す）。
  - `view.base(幅, 高さ)`: 基準座標（実制作の素材の座標系。例えば 1672×941 の画素）で書いた位置と長さを写す。`.pt(x, y)`・`.pts(...)`・`.k`（基準の 1 が画面の何画素か）は
    実制作の `Geo` と同じ使い方なので、実制作の演出の設定をそのまま写せる。部品の中の決まった長さ（ぼかしや余白の画素）も、この大きさの画素を前提にしている。
  - `view.blade(点列, w0, w1, base=None)`: 刃（根元 → 切っ先）を画面の `fire.Blade` にする。
    `base` があれば点・幅・炎の高さ `h` は基準座標の画素、無ければ点は正規化座標で、幅と `h` は元画像の幅の割合。
    刃の火の粉の速さと大きさは、基準座標の刃なら基準座標の画素（実制作と同じ）、正規化座標の刃なら元画像の幅を 1920 とした画素（`view.px`）で数える。
  - `view.warp(配列)`: 元画像の全体の大きさの配列（マスクなど）を画面へ写す。
  - `view.depth()`: spec の深度（`assets.depth`。fx の前処理の後で 1 = 手前）を同じ camera で画面へ写したもの。深度の無い spec と動画のショットは None。
  - `view.index`・`view.kind`（spec / video）・`view.name`・`view.t`（ショットの中の時刻）。
- 火の部品（`mv_pipeline.fx.fire`）。どれも画面の座標と表示の値の上で計算し、スクリーン合成で重ねる。時刻 t と引数だけで決まる（状態を持たない）。
  - `flame_field`（炎の出どころから立ち上がる炎の舌の場）・`add_fire`（炎の色と光で重ねる）
  - `candle`（小さな炎）・`embers`（火の粉。周期で生まれ直す）
  - `blade_fire`（刃に沿って燃える火。むら・熱・火の粉つき）・`blade_candle`（刃の上の小さな炎。強拍で揺れる `kick`）
    - `blade_fire` の燃える範囲 `cov` は、既定では刃の点の上で数える（実制作と同じ。区間の重みは両端の点の平均）。点が粗いと、
      範囲が点の間に落ちて燃えなかったり（点が 2 つの刃に `cov: [0.2, 0.8]`）、区間の全体が燃えたりする。
      `resample`（画面の画素。例えば 1）を書くと、刃をどの区間もその長さ以下に細かく分けてから数えるので、点の数によらず同じ範囲が燃える。
  - `params_at`（`keys` の時刻のキーで値を補間する。実制作の演出の設定と同じ書き方）、`screen`・`blur`・`tex`・`ramp_fire` などの小道具。
- 空と天気の部品（`mv_pipeline.fx.sky`）。位置と長さは基準座標で、`view.base(...)` で写す。
  - `lamps(f, geo, t, P)`: 灯（灯籠の火袋・窓・遠い点）。灯ごとに点く時刻 `on`（`ramp` 秒で上がり少し揺れて落ち着く）・消える時刻 `off`・揺らぎ `flick`。
    `kind` が `box`・`window` なら、範囲の中の明るい所（紙）ほど強く光り、暗い所（格子）は暗いまま。
    同じ形の灯がたくさん並ぶ絵では、位置の表を `mv fx points` で作れる（[繰り返し物の位置](#繰り返し物の位置mv-fx-points)）。
  - `lightning(f, geo, t, P, screen_depth)`: 稲光。`pulses` の明滅で空を明るくし（`sky`: `all`・`top`・`depth`。`depth` は `view.depth()` で奥だけ）、
    `p0` → `p1` に枝つきの稲妻の筋を描く。
  - `rain(f, t, P, sc)`: 画面全体の雨（3 層）。光のある所では雨粒が明るく見える。`sc`（既定は画の高さ / 1080）で長さと速さが変わる。
  - `grade(f, P, screen_depth)`: 暗い所・遠い所に薄い色（既定は紫）を足す。深度が無ければ画面の上から `top` の割合まで。
- 明かりと質感の部品（`mv_pipeline.fx.accent`。素材の局所照明の `lights` とは別で、描いた後の画に掛ける）。
  - `warm_light`（柔らかい暖色の光。`mode` は mul・tint・それ以外はスクリーン合成）・`streaks`（濡れた石に映る縦の光の筋）・`shadow`（足元から伸びる影）
  - `spread_light`（紙の内側に灯が広がる）・`flicker`（描かれた灯・炎の明るい暖色の所を少し揺らす）・`smoke`（立ち昇る煙）
  - `steel(f, blade, t, P)`（刃の中の粒と、刃に沿ってゆっくり動く反射。描いた刀を周りの絵の質感に寄せる）
  - `amt`・`len` は `[[t, 値], ...]` で書くと時刻で補間する。
- 粒の部品（`mv_pipeline.fx.particles`）。光の粒が集まって形（題字など）になる。火・空の部品と同じく、画面の座標と表示の値の上で計算し、スクリーン合成で重ねる。
  字や形そのものは描かない（書体の依存を持たない）。透過の題字カードなどのアルファ（2 次元の配列）から行き先の点を取り、そこへ粒を集める。
  - `targets(alpha, n, seed)`: アルファの不透明な所から n 個の点を取る。戻り値は float32 の (n, 2) で、その配列の画素座標（画素の中心が整数）。
    - アルファは 0..1 か 0..255 で、大きさは任意。最大値が 1 を超えていれば 0..255 として読む。`threshold`（既定 0.5。0..1 で書く）以上が不透明。
    - 面積に比例して取る。不透明な画素を seed で決まる順に並べて前から n 個を使い、n が画素の数より多ければ同じ順でもう一巡する。
      どの画素も同じ回数（差は 1 回まで）使うので、字の太い所にも細い所にも、面積のとおりに点が乗る。点は画素の中で少しずらす。
    - 同じ引数なら同じ点で、n を増やしても前の点は変わらない。不透明な画素が無ければ、エラーの文で止まる。
    - 画面と同じ大きさのカードなら、点をそのまま `gather` に渡せる。違う大きさなら (点 + 0.5) / [幅, 高さ] で正規化座標にして、画面の [幅, 高さ] を掛けて 0.5 を引く。
      絵に付けて動かすなら、`shot` の中で `view.points(正規化座標)` をそのまま渡す。
  - `gather(f, t, P, points, k)`: 時刻 t の粒を f に重ねて返す（f を書き換える。形と型は変わらない）。`points` は行き先（画面の画素）。`P` は辞書で、`t0`・`t1` だけが必須。
    - `t0`・`t1`: 集まり始めと集まり終わりの時刻。粒 i は d·`stagger`·(t1 − t0) だけ遅れて出て（d は粒ごとの 0..1 の乱数）、(1 − `stagger`)·(t1 − t0) で着く。
      t1 で全部の粒が行き先ちょうどに着く。進みは smoothstep（出だしと着く所でゆっくり）。`stagger`（既定 0.5。0〜0.95）が 0 なら全部が同時に動く。
    - `origin`: 出どころ。`"ring"`（既定）は画面の外周の輪で、画面に内接する楕円と四隅を通る楕円の間（四隅の近くの粒は初めから画面の中にいる）。
      `"below"` は画面の下の縁の外（幅いっぱい。深さは画面の高さの 1/4）。`[[x, y], …]` は画面の画素の点の集まりで、粒ごとにどれか 1 つから出る（灯の位置から題字へ、など）。
    - `swirl`（既定 0）: 渦の振れ幅。粒がまっすぐの道筋の周りを回る半径（粒ごとに 0.5〜1 倍。1 秒に 0.25〜0.75 回転で、どの粒も同じ向き）。着くと 0。
    - `lift`（既定 0）: 途中で弧を描く高さ。道筋の真ん中でこの高さだけ上がる。
    - `colors`: 粒ごとに割り当てる色の一覧。飛ぶ間に `settle`（着いたときの色）へ寄る。
    - `size`・`glow`: 芯と光彩の太さ（ガウスの σ。芯は 0.3 画素より細くならない。`glow` が 0 以下なら光彩なし）。
    - `gain`（既定 1）: 明るさ。0 以下なら f を変えない（ビット単位で同じ）。
    - `twinkle`（既定 0。0〜1）: またたき。粒ごとに 1 秒に 1〜3 回、明るさが 1 − `twinkle` まで落ちる。
    - `lead`（既定 0）: t0 の前に、粒が出どころで待つ秒。その間に 0 から直線で明るくなる。0 なら t0 まで何も描かない
      （画面の中の出どころの粒は t0 でいきなり現れる。`"ring"` の四隅の近くの粒も同じ。`lead` を書くと、先にゆっくり現れる）。
    - `after`: 着いた後の動き `{"rise": 画素/秒, "fade_s": 秒}`。t1 から、粒ごとに少しずつ遅れて（`fade_s` の半分までの間に）火の粉のように上へ流れ、`fade_s` 秒で直線に薄れて消える。
      昇る速さは粒ごとに `rise` の 0.5〜1.5 倍で、昇った高さの 0.2 倍まで横に揺れる。無ければ着いたまま光り続ける（消すなら `keys` で `gain` を下げる）。
    - `seed`（既定 0）。数の値は `keys`（名前 → `[[t, 値], …]`）で時刻ごとに補間できる（`fire.params_at` と同じ書き方）。
    - `k`（既定 1）: 長さ（`size`・`glow`・`swirl`・`lift`・`rise`）に掛ける倍率。位置（`points`・`origin` の点）には掛けない。
      長さは `fire.embers` と同じく幅 1920 の画面の画素で書き、`view.px`（`final` では画面の幅 / 1920）を渡す。`--scale` を変えても、粒の太さと動きが画面に対して同じ割合になる。
  - 描き方: 粒の光を 4 つの画素に分けて足し（画素の間の位置でもなめらかに動く）、`size` のガウスでぼかして芯にする。1 粒の山の高さがその粒の光になるようにそろえる。
    芯を 255 で止めて `glow` のガウスでぼかしたものを 0.5 倍して光彩にし、芯、光彩の順にスクリーン合成する。
    粒が重なる所は光が足し合わさって白に近づくので、形の見え方は粒の数と `gain` で決める（少なければ色のついた粒の集まり、多ければ白く光る面）。
  - 状態を持たない。粒 i の位置と光は (t, i, seed) と引数だけの式で、区間（`--start`）で描いても、全体を描いたときと同じコマになる。
    粒ごとの乱数は種類ごとに別の系列なので、点を後ろに足しても前の粒は変わらない。
  - `flight(t, P, points, (幅, 高さ), k)` は時刻 t の粒の位置と光だけを返し、`splat(f, 位置, 光, size, glow, gain)` は粒を f に重ねる（`gather` はこの 2 つをつないだもの）。
  - 既定値: 色と長さは、既にある部品の値にした。`colors` は (255, 200, 120)・(255, 236, 190)・(255, 125, 35)（`fire.embers` の火の粉・`sky.lamps` の灯の芯・`fire.candle` の炎の光）、
    `settle` は (255, 200, 120)。`size` 1.6・`glow` 3.0・`rise` 110・`fade_s` 1.0 は `fire.embers` の粒の半径・光彩のぼかし・昇る速さ・寿命（幅のあるものは中央）。
    `stagger` の 0.5、光彩の 0.5 倍、渦とまたたきの速さ、`below` の深さは、合成素材（輪と字の形のアルファ）を見て決めた**仮の値**。
  - hooks の例（透過の題字カードを読み、画面に固定して集める）。見本の `examples/fx/particles_hooks.py` は、カードの代わりに合成のアルファ（輪と横棒）を自分で作る。

    ```python
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from mv_pipeline.fx import particles

    CARD = np.asarray(Image.open(Path(__file__).with_name("title_card.png")).convert("RGBA"))[..., 3]     # カードのアルファ（画面と同じ縦横比）
    UV = (particles.targets(CARD, 3000, seed=1) + 0.5) / np.float32(CARD.shape[1::-1])                    # 行き先（正規化座標）
    GATHER = {"t0": 4.0, "t1": 6.0, "swirl": 150, "lift": 60, "twinkle": 0.4, "after": {"rise": 110, "fade_s": 1.5}}


    def final(img, t, ctx):
        width, height = ctx.size
        return particles.gather(img, t, GATHER, UV * np.float32([width, height]) - 0.5, k=width / 1920)
    ```

    - run のキャッシュ key に入るのは hooks のファイルの sha256 だけで、hooks が読むカードは入らない。カードを変えたら `--force` で描き直す。
    - 題字そのもの（カードの絵）は重ねない。粒が着いた後にカードを出すなら、別に重ねる（[overlay](#overlay透過レイヤーの重ね合わせfx-lyric-1) など）。
  - **実素材での確認状況**: リポジトリの外の試作（1080p、7500 粒、3.7 秒で集まる題字）で同じ考え方を使った。この実装そのものは合成素材だけ。
    - 同じなのは考え方（アルファの不透明な所から点を取る・粒ごとに遅れて着く・揺れと弧をつけて寄る・着いた後に上へ流れて薄れる）。
      式・乱数・描き方・既定値は作り直したので、試作と同じ絵にはならない。
- 山場の部品（`mv_pipeline.fx.impact`。2026-11-27 に足した。`mv fx quick` の hooks が使う）。火・空の部品と同じく画面の座標と表示の値の上で計算し、時刻 t と引数だけで決まり、窓の外では画を変えない。
  - `burst(f, t, t0, origin, k)`: t0 に origin（画面の画素）から一斉に飛び散る火花（重力で落ちる短い筋。`fire.embers` と違い生まれ直さない）。`n`・`speed`・`angle`・`gravity`・`life`・`seed`。
  - `ring(f, t, t0, center, k)`: 地面に沿って広がる横長の光の輪（`radius`・`flat`・`duration`）。
  - `flash(f, t, t0, strength)`: 画面全体の閃光。timeline の flash のつなぎと同じ式（色の既定だけ温かい白）で、ショットを切らずに掛けられる。山の所で画の濃淡が (1 − strength) 倍になるので、明るい絵では弱くする（`mv fx quick` は山場の画面の明るさから 0.65〜0.3）。
  - `shake(f, t, t0, amp)`: 減っていく画面の揺れ（画面の短い辺 × `amp`）。端が見えないように少し拡大して写し、**新しい画を返す**。絵に付けた火花ごと揺らすなら `final` で掛ける。
  - `glint(f, X, Y, t, t0, k)`: 点の閃き（細い横の光の筋と芯。目の光など）。既定の大きさは、素材の幅を 1920 とした画素で半径 150 ほどの顔の目に合う（顔を横切らない短い筋）。顔の大きさが違えば `k` を顔の半径 / 150 倍する。`fade(f, t, end, duration)`: 終わりの暗転。
  - 長さは幅 1920 の画素で書き、絵に付けるものは `k=view.px` を渡す（下見の `--scale` でも画面に対して同じ割合）。光を重ねる範囲は 4 画素の升目にそろえる（`particles` と同じ。動いても光彩が揺れない）。
  - 確かめたのは合成の画だけ（`tests/test_fx_impact.py`）。
- 静止画の固定の手直し（`mv_pipeline.fx.retouch.static_edit(画像, ops, base)`）は、描画の前に元画像に 1 回だけ掛ける。
  手直しした画像を別の名前で書き出し、spec の `assets.base` にする。
  - `erase`（区域の中の暖色の明るい所を周りの色で埋める）・`dim`（同じ所を暗くする）・`specks`（小さな暖色の点を消す）・`desat`（赤の彩度を落とす）。
  - 区域は基準座標の多角形で書き、画像の幅に合わせて広げる。
- 決定論: hooks は入力・t・定数だけの関数にする（ファイル書き込みとネットワークは禁止。乱数は seed から作る）。
  hooks ファイルの sha256 は run のキャッシュ key と manifest（`hooks`）に入る。hooks を変えれば描き直し、hooks の有無で key は分かれる。
- hooks で時刻とショットの区切りは変わらない（`timeline.json` と `faces.json` は hooks に関係しない）。
- **下見（`--scale`）と本番の大きさで見え方が変わる部品**: 部品の多くは長さを `geo.k`・`view.px` で画面に合わせるが、
  むらの模様や画素の下限が画面の画素で決まる部品は、同じ設定でも出力の大きさで見え方が変わる。
  確認版を `--scale 0.5` で描いて決めた演出を本番の大きさで描くときに効く。
  - 2026-11 に完成した MV（確認版 960×540、本番 1920×1080。hooks は同じ設定）では、`accent.smoke` の煙の濃さ（カットの全コマの合計）が、
    煙ごとに 0.2〜3.6 倍変わった。その本番では、描いた炎の揺らぎ（`accent.flicker` と同じむら）と小さな灯（`sky.lamps`。基準座標で半径 4〜10）も、
    下の方法で下見の大きさで計算した（この 2 つは、変える前と後を本番の画で比べていない）。
  - 合成の画で、同じ設定を 960×540 と 1920×1080 で描き、1920×1080 の画を 960×540 へ縮めて比べた（基準座標 1672×941 の絵を画面いっぱいに写す geo）:
    - `accent.smoke`: むらは `fire.tex` の 512 画素の模様を画面の画素で切り出すので、形が変わり（2 つの画の相関 0.56〜0.58）、
      濃さの合計が 1.2〜1.7 倍になった（3 つの時刻）。
    - `accent.flicker`: むらの粒（40×60 画素）が画面の画素で決まっているので、揺れの模様が別のものになった（相関 −0.08〜−0.07）。揺れの強さ（標準偏差）は同じ。
    - `sky.lamps`: 芯の半径を 1 画素より小さくしないので、下見で数画素の小さな灯は下見のほうが明るく大きく見える
      （半径 4 の灯で、本番を縮めた光の合計が下見の 0.80 倍。半径 8 と 20 は 1.00 倍で、相関も 1.00）。
    - ほかに、`fire.embers`（粒の大きさと光彩の下限が画素）、`sky.rain`（雨粒の並びと太さが画面の画素）、`fire.blade_fire`（むらと火の粉）、
      `accent.steel`（粒が 1.2 画素の模様）も変わった（下の表の「書かない」）。`accent.warm_light`・`streaks`・`shadow`・`spread_light`、
      `fire.candle`・`blade_candle`、`sky.lightning`、`box`・`window` の灯の紙は、相関 0.98 以上・量の比 0.98〜1.03 で、ほぼ変わらなかった。
  - 下見の見え方を本番で保つには、その部品だけ下見の大きさで計算して、本番の大きさへ拡大してから重ねる。上の MV の本番はこうして描いた。
    - 煙: 黒い画に白 1（`col` を `[1, 1, 1]`）で描くと値が濃さ × 0.55 になるので、それを拡大し、元の式（`f·(1 − A) + col·A`）で混ぜる。
    - 灯（`kind` が `dot` のもの）: 黒い画に描いた光を拡大して、スクリーン合成する（`box`・`window` は元の絵の明るさを掛けるので、この方法は使えない）。
    - 揺らぎ: むらだけを下見の大きさで引いて拡大し、揺れの式は本番の大きさの画に掛ける。
    - geo は、画面の画素の点を下見の画面へ写す（画素の中心が整数なので `(X + 0.5)·s − 0.5`、長さは `k·s`。s は下見の高さ / 本番の高さ）。
    - この手順は `tests/test_fx_preview_scale.py` に関数で書いた。煙と灯の関数は、その MV の本番の hooks の関数と
      同じ入力で画がバイト単位で同じだった（合成の画で 20 通り）。この方法で本番の大きさに描いて下見の大きさへ縮めると、煙・灯・揺らぎのむらとも、下見との相関は 0.99 を超える。
  - **基準の高さ `ref_h`**（2026-11-21 に足した選択肢）: 部品に `ref_h` を書くと、部品の中でこの方法を行う。画の高さが `ref_h` と違うときだけ、
    `ref_h` の高さで計算して画の大きさへ直してから重ねる。**書かなければ、今までと同じ式・同じ画**（実制作との照合はそのまま）。
    下見の高さ（`--scale 0.5` で決めたなら本番の高さの半分。1080 の本番なら 540）を書けば、下見ではそのまま、本番では下見の見え方になる。

    | 部品 | 書く所 | 基準の高さで計算するもの |
    |---|---|---|
    | `accent.smoke` | P の `ref_h` | 煙の濃さ（黒い画に白 1 で描いた値）。拡大して元の式で混ぜる（上の「煙」と同じ） |
    | `accent.flicker` | P の `ref_h` | むらと、`region` の範囲のぼかし。揺れの式は画の大きさの画に掛ける |
    | `sky.lamps` | P の `ref_h` | にじみ（芯と外）。黒い画に描いて拡大し、スクリーン合成する。`box`・`window` の紙の光り方は画の大きさのまま、先に全部の灯の分を描く |
    | `fire.embers` | 引数 `ref_h` | 火の粉の光。黒い画に描いて拡大し、スクリーン合成する |
    | `sky.rain` | P の `ref_h` | 画を基準の大きさへ縮めて雨を描き、足した分だけを拡大して足す |
    | `fire.blade_fire`・`accent.steel` | P の `ref_h` | 同じく、縮めた画に描いて足した分だけを拡大して足す（`fire.at_reference`。刃は `fire.scaled_blade` で写す） |

    ```python
    from mv_pipeline.fx import accent, sky

    REF_H = 540          # 確認版（--scale 0.5）の高さ
    SMOKE = {"src": [836, 700], "w": 120, "h": 420, "amt": 0.8, "ref_h": REF_H}
    LAMPS = {"lamps": [{"x": 600, "y": 400, "r": 4, "on": 1.0}], "ref_h": REF_H}


    def shot(img, t, view):
        geo = view.base(1672, 941)
        accent.smoke(img, geo, t, SMOKE)
        sky.lamps(img, geo, t, LAMPS)
        return img


    def final(img, t, ctx):
        return sky.rain(img, t, {"amt": 0.8, "ref_h": REF_H})
    ```

    - 長さを画の大きさから決めて渡す引数（geo・刃・`fire.embers` の `k`・`flicker` と `rain` の `sc`）は、部品が基準の高さへ同じ割合で直す
      （`sc` は `sc × ref_h / 画の高さ`。渡さなければ `ref_h / 1080`）。P に書いた数（`resample` など）は、そのまま基準の画で使う。
    - 画が基準の高さより低いとき（下見をさらに縮めたとき）は、基準の高さで描いて縮める。`ref_h` は 2 以上の数（そうでなければ止まる）。
    - `sky.lamps` は、書かないときは灯ごとに紙 → にじみの順に描くので、ある灯のにじみが別の灯の紙に重なる所だけ、書いたときと順が変わる。
    - 縮めた画に描いて差だけを戻す部品（雨・刃の火・鋼の質感）は、部品が足した分が基準の大きさの細かさになる（元の画の細部はそのまま残る）。
      鋼の粒は拡大でならされ、下見と比べた量が 0.94 倍になる（下の表）。
    - 確かめたこと（`tests/test_fx_preview_scale.py`。合成の画）: `ref_h` を画の高さと同じにすると、書かないときとバイト単位で同じ。
      煙と `dot` の灯は、上の手順の関数とバイト単位で同じ（その MV の本番の hooks の関数とも、合成の画の 20 通りでバイト単位で同じだった）。
      揺らぎは、むらを基準の高さで引いて拡大した式と同じ。本番の大きさ（1920×1080）に `ref_h` 540 で描いて 960×540 へ縮め、下見と比べた
      （部品が足した分。時刻 1.3 秒。「量の比」は差の絶対値の合計の比）:

      | 部品 | 書かない: 相関 | 書かない: 量の比 | `ref_h` 540: 相関 | `ref_h` 540: 量の比 |
      |---|---|---|---|---|
      | `accent.smoke` | 0.59 | 1.44 | 1.00 | 1.00 |
      | `accent.flicker`（範囲つき） | 0.72 | 0.58 | 1.00 | 1.00 |
      | `sky.lamps`（半径 4） | 0.99 | 0.79 | 1.00 | 1.00 |
      | `fire.embers` | 0.90 | 0.50 | 0.98 | 1.00 |
      | `sky.rain` | 0.03 | 1.71 | 1.00 | 1.00 |
      | `fire.blade_fire` | 0.56 | 0.96 | 1.00 | 1.00 |
      | `accent.steel` | −0.08 | 0.86 | 1.00 | 0.94 |

    - 実作品の timeline では、まだ `ref_h` を書いて通していない。
  - 粒（`particles.gather`。長さを `view.px` で渡す）と焼け抜け（[焼け抜け](#焼け抜けburnfx-timeline02)）は、それぞれの節のとおり、
    出力の大きさに依らない作り。下見と本番の大きさが違うときは、要所のコマを本番の大きさでも描き、
    下見と並べて見る（その MV では、本番を下見の大きさへ縮めて全コマの SSIM を測り、低いカットを並べて見た）。
- 実制作との比較: 部品は実制作の演出の部品と同じ式・同じ順・同じ型で書いてあり、写した関数と同じ入力で画がバイト単位で同じ（`tests/test_fx_fire.py`）。
  - さらに、実制作の演出の部品と縦のレンダラのカメラをそのまま抜き出して実行し、縦の Shorts の 1 本の実際の絵の上で、同じ画面の入力に掛けて比べた。
    火の粉のショット（84 コマ）と、刃のショットの刃の上の小さな炎（キーで消える）と落ちる火の粉（83 コマ）、同じショットの刃に沿った火（83 コマ。その Shorts では使っていない）が、
    すべてバイト単位で同じだった。
  - `view` の写し方は、実制作の `Geo` より x・y とも 0.5 画素だけ左上になる（画素の中心の決め方の違い。fx の絵の写し方とは合っている）。
  - 空と天気・明かりと質感の部品と静止画の手直しも、写した関数と同じ入力で画がバイト単位で同じ（`tests/test_fx_sky.py`）。
    実際の絵でも、実制作の部品と縦のレンダラのカメラ（拍の脈つき）をそのまま抜き出して比べた。
    縦の Shorts の 1 本の 9 ショットで、ショットの演出 → 空の奥の色（深度つき）→ 雨を掛けた 762 コマが、すべてバイト単位で同じだった。
    影絵は公開に無いので、両方とも実制作の関数を掛けた。
  - 静止画の手直しは、実制作の設定 3 つで同じだった。刀の絵の desat と、その Shorts の素材に無い erase・dim の設定を同じ基準座標の別の絵に掛けたもの。
  - 拍の脈: 公開の `pulse`（timeline の 0 秒を窓の頭にし、拍と区間をその分ずらす）の zoom は、実制作の `cam` と 762 コマで相対差 2.3e-10 以内だった（脈のあるコマ 662）。
- **実制作との比較**: つなぎの式・snap・ショットの区切り・各コマのショットは、実制作の式を写した関数と合成の配列で比べ、全コマでバイト単位で同じだった（`tests/test_fx_sequence.py`）。
  - さらに、実制作の 2 つのレンダラのファイルから snap・ショットの組み立て・`shot_index`・`render_frame` をそのまま抜き出して実行した。描画の部品はスタブに置き換え、合成の画で比べた。
  - 横の MV の 46 ショットの設定（cut 23・xfade 13・black 1・flash 9。拍は合成の 2 通り。設定の拍の記録が手元に無いため）では、次のとおりだった。ショットの区切りは一致し、5760 コマすべてでショットが同じ、つないだ画は比べた 5689 コマすべてで同じ。最後の 3 秒は実制作だけが暗転するので比べていない。
  - 縦の Shorts の 9 ショットの設定（cut だけ）でも、747 コマすべてでショットと画が同じだった。
  - 焼け抜け（burn）は、ここで比べた 2 つのレンダラには無い。元にしたリポジトリの外の試作との比べ方は[焼け抜け](#焼け抜けburnfx-timeline02)の節に書いた（式の写しは `tests/test_fx_burn.py`）。
    手元では、試作のノイズの場（1920x1080）と合成の画でも比べた。しきい値をそろえた 3 つの進みで、差は 0..255 の目盛りで最大 0.00003 だった（縁の光は同じスクリーン合成にそろえた）。
  - 区間の頭からの秒に直すときは、丸めた値で書く。例えば `round(t − 頭, 9)`、またはコマ番号 `{"frame": n}`。引き算のままだと、コマの時刻ちょうどに始まるショットが 1 コマずれる。
  - 動画のショットのコマ位置・前後のコマの混ぜ方・ループも、実制作のコード（横の MV の `render_shot`、縦の Shorts の `render_img`・`video_frame` と、ループの部品）をそのまま抜き出して実行して比べた。
    切り出しとカメラはスタブで素通しにし、動画から選んで混ぜたコマを比べた。
    - 横の MV の動画の 11 ショット（速さ・offset。動画の素材が手元に無いので合成のコマ）では、比べた 1335 コマすべてで同じだった。
    - 縦の Shorts の 1 本の 2 ショットも、合成のコマと実際の動画の両方で、すべてのコマが同じだった。2 ショットの内訳は、offset 0.5・速さ 0.9894 の 98 コマと、ループ [6, 24]・速さ 0.8・重ね 6・もう 1 本 0.5 の 118 コマ。
    - その実際の 2 本（1920×1080・16fps・81 コマ・タグなし）は、公開の読み手でも OpenCV と同じ値に読めた（差 0）。
    - 実制作の縦のレンダラの `vstart`（動画の時刻の頭を start と別にする）は使っていない。設定では start と同じだった。違うときは `offset_s` に (start − vstart)·speed を足す。

## accept

`acceptance.jsonl` の 1 行 = `{at(UTC), run_id, variant, decision, by, note, video_sha256, key}`。**追記のみ**で、既存の行も manifest も変えない。
判定は特定の出力ファイルへのもの（sha256 を記録し、出力が manifest と違えば拒否）。`accepted` は技術検査に通った版にだけ付けられる
（`rejected` / `hold` はいつでも付けられる）。`technical_pass` とは別物で、`accepted` は人間の判断。

## 出力の色

`libx264 -crf <crf> -preset medium`、`scale=out_color_matrix=bt709:out_range=tv,format=yuv420p`（`accurate_rnd+full_chroma_int`）、
タグは `bt709 / bt709 / bt709 / tv`。タグはフィルタの `setparams` と出力オプションの両方で付ける（ffmpeg 7.1 などフレームの色属性が
出力オプションより優先される版では、`-color_primaries` / `-color_trc` だけだと `bt709/unknown/unknown` になり technical_pass に落ちる。
Windows で PATH に ffmpeg が無いと使われる imageio-ffmpeg 同梱版がこれに当たる）。音声は AAC 192k・48kHz・ステレオ、頭 0.02 秒・終わり 0.25 秒のフェード、`offset_s + start` から区間の長さだけ切る。
フレーム数は `round(duration×fps)` ちょうど（`-shortest` は使わない）。グリッドは版の MP4 を同じ書式で復号して並べ直したもので、
タイルは W/2×H/2（版ごとに枠が固定: base=左上 / layers=右上 / light=左下 / both=右下）。
この書き出しの本体は cv2 を使わない共通の部品 `src/mv_pipeline/encode.py`（`write_video`・`ffmpeg_command`）で、fx・dance・overlay・
timeline・clips が同じものを使う（`fx/render.py` からも同じ名前で使える）。fx の指紋（`fx.fingerprint`）はこのファイルも含む。

## CI

`uv sync --locked --extra fx` の後、pytest と、合成素材（320x180・2 秒）の `fx demo → fx render → technical_pass` を回す。
これは構造検査であり、見た目や実素材での挙動の保証ではない。

## 実素材確認（2026-11-27）

- **`mv fx accept`**: 既存の実制作 fx run を複製し、`both`（`accepted`）と `light`（`hold`）を記録。`acceptance.jsonl` へ `both.mp4` の SHA-256 と一致するハッシュが追記されること、および `both.mp4` を 1 バイト改変した複製に対しては終了コード 1 で拒否されることを確認した。
- **`mv fx points`**: 実舞台描画フレーム（1080 × 1920）へ手指定の 3 種（上部の提灯中心）と `patch_px: 51`・`min_distance_px: 40`・`refine: 1` で 2 条件を実行し、`points_preview.jpg` を目視確認した。広い領域＋`threshold: 0.65` では背景の柱を含む 42 件を検出、右上領域＋`threshold: 0.85` では 7 件（実提灯 5 件すべてがスコア `0.9773〜0.9976`、背景格子への誤検出 2 件が `0.8511` / `0.8557`）となった。正規化相互相関は輝度不変のため暗い構造にも反応し得ること、および `points_preview.jpg` の目視確認と `threshold`（例: `0.90`）・`include`/`exclude` 調整が必須であることを実素材で確認した。
