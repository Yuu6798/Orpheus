# dance（ダンス合成）

成熟度は操作ごとに、実制作検証済みと実験的を分ける。[確認範囲と残条件](maturity.md) / `orpheus show ID` を参照。

緑背景の人物動画をステージの画像に合成し、カメラと歌詞を載せた動画を作る**下書きエンジン**。下書きは構造の決定（時刻・人物の配置とつながり・カメラ・歌詞・切れ目）と、検査できる記録（`timeline.json`）のこと。CLI と設定ファイルだけで動く。縦・横どちらの出力でも動く（UI 枠の既定は縦だけ）。

- 決定論: 同じ spec・素材・環境（ライブラリ版）なら同じフレーム。LLM もネットワークも使わない。
- **設定形式**: 設定スキーマ `dance-shot/0.3`（`dance-shot/0.2` と `0.1` も読める）は `contracts/` の外（`src/mv_pipeline/dance/`）にある。実制作の確認状況とは別に版を管理する。`contracts/` への昇格はユーザー承認が要る。
- **汎用の部品だけ**: 作品固有の値はコードに持たず、spec に書く。作品ごとの spec・素材・出力は Git に入れない。
- **採点しない**: `technical_pass` は構造検査、`accept` は人間の判定。絵の良し悪しや時刻の合否は `mv dance` では判定しない（書き出し前の機械的な検査は `mv gate check` で行う。run の `timeline.json` を読む。`docs/gate.md`）。
- `dance render` の初回の実素材確認は**生成 AI の縦の緑背景動画 1 本（歌詞なし）**。緑抜き・カメラ・hooks・`mv gate` を通し、`technical_pass` と音のずれ（+0.0 ms）を確かめた。絵はコマを抜き出して見た範囲で、通しの再生と試聴はしていない。字の見え方と、他の素材での挙動は未確認。後に追加した `passes`・`finish` 等の実素材照合は、各節に別に記録している。初回の確認範囲を dance 全体の現状として扱わない。

## 流れ

1. 下書き: `mv dance render`
2. 検査: `mv gate check`
3. 仕上げ: `--hooks finish.py` で同じ run 形式に描き直す。または外部レンダラが timeline を書く（下の「仕上げの受け渡し口」）。
4. 同じ検査をもう一度。仕上げても時刻と構造は変わらない。
5. 人が採用を決める: `mv dance accept`

## 準備

fx と同じく opencv が要る（`uv sync --locked --extra fx`）。Windows でスマート アプリ コントロールがオンの PC は `docs/dependencies.md` の 2026-10-30 節。

## 5 分で試す（合成素材）

```sh
uv run mv dance demo projects/dancedemo                                  # 素材と spec.json（540x960・6 秒・24fps）
uv run mv dance plan projects/dancedemo/spec.json                        # 解決した時刻の一覧
uv run mv dance stills projects/dancedemo/spec.json --times 1 3 5 --guides   # 静止画シート（--guides で UI 枠と見えている字の箱を重ねる）
uv run mv dance render projects/dancedemo/spec.json                      # dance.mp4 と timeline.json を run として出す
uv run mv dance accept projects/dancedemo/dance_runs/<run_id> --decision accepted --by NAME
```

デモは動く夜のステージ（2 秒ループの動画。`parallax` 0.7）に、緑背景の棒人間のクリップ 3 本と静止画 1 枚をつなぐ。クリップは縮尺・左右の位置・足元の高さが本ごとに違い、足元はゆっくり流れ、途中で 1 回跳ぶので、`fit` の効きを確かめられる。最後の静止画は blend 3 コマでつなぐ。音声は描画より短く、`fit: "pad"` と `end_s` で足す。カメラは小節頭のアクセントと揺れつきの打ち込みが 1 回。クリップは腕の振りの位相が違うので切れ目で姿勢が飛び、そこにフラッシュと、非対称の seams とブレ（回転は切れ目を越えて続く）が入る。

歌詞は back が 3 row の互い違いの縦積み（reveal word・enter・exit・glow）、band が語ごとの色と行の上書き、title が sung false の層。look は vignette と grain。

0.3 のデモ（既定）は、元のコマの丸めを `nearest` にし、clip_c の最後の半拍をその始まりの姿勢で止め（`retime`。始まりはコマ番号の参照）、clip_b にわざと入れた壊れたコマ 1 つ（胴の高さの紫の帯）を `replace_frames` で前後のコマに差し替え、clip_c の拍ごとに 1 コマのストロボ（`flashes` の `at` と `curve_frames`）を光らせる。差し替えるので出力に紫の帯は出ない（spec から `replace_frames` を消すと 1 コマだけ出る）。

`mv dance demo --schema 0.2` は 0.2 の spec（壊れたコマの無い素材）、`--schema 0.1` は 0.1 の spec と素材を作る（互換の確認用）。

## spec（dance-shot/0.3）

素材パスは **spec ファイルのあるディレクトリ基準の相対パス**（`io.safe_path` で逸脱を拒否）。検証は JSON Schema 2020-12（`src/mv_pipeline/dance/dance_shot.schema.json`）。未知の鍵は拒否し、`x_` で始まる鍵はどの階層でも許す（描画には使われないが、キャッシュ key には入る）。

```json
{
  "schema_version": "dance-shot/0.3",
  "seed": 0,
  "output": {"width": 1080, "height": 1920, "fps": 24, "crf": 18},
  "duration_s": 30.0,
  "beats": {"bpm": 120.0, "offset_s": 0.0, "beats_per_bar": 4, "count": 80},
  "audio": {"path": "audio.wav", "offset_s": 0.0, "fit": "pad", "end_s": 29.0, "fade_in_s": 0.02, "fade_out_s": 0.25},
  "stage": {"path": "stage.mp4", "source_start": 0.0, "loop": true, "parallax": 0.7},
  "performer": {
    "clips": [{"path": "a.mp4", "start": 0.0, "end": {"beat": 20}, "source_start": -0.07, "speed": 1.0},
              {"path": "b.mp4", "start": {"beat": 20}, "end": 20.0, "placement": {"offset": [0.01, 0.0], "scale": 1.1, "flip_x": true}},
              {"path": "end.png", "start": 20.0, "end": 30.0, "transition_in": {"type": "blend", "frames": 3}, "beat_exempt": true}],
    "key": {"color": [0, 255, 0], "tolerance": 0.22, "softness": 0.12, "spill": 1.0, "choke_px": 1, "feather_px": 1},
    "placement": {"anchor": [0.5, 0.92], "pivot": [0.5, 1.0], "height": 0.72, "flip_x": false},
    "fit": {"mode": "body", "body_height": 0.62, "x": "median", "ground": "lock", "ground_window_s": 0.7, "ground_smooth_s": 0.3}
  },
  "camera": {
    "keys": [{"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5], "rotate_deg": 0},
             {"t": 30.0, "zoom": 1.08, "center": [0.5, 0.55], "ease": "in_out"}],
    "accents": [{"at": {"grid": "downbeats", "from": {"beat": 8}, "to": 30.0, "except": [{"beat": 20}]}, "zoom": 1.018, "decay_s": 0.12},
                {"at": [{"beat": 4}], "zoom": 1.06, "decay_s": 0.12, "shake_px": 14, "shake_decay_s": 0.18}],
    "seams": [{"t": 10.0, "span_s": 0.4, "zoom": 1.25, "rotate_deg": 6},
              {"t": {"beat": 40}, "pre_s": 0.3, "post_s": 0.5, "zoom": 1.55, "rotate_deg": 6, "rotate_post_deg": 9, "pivot": [0.5, 0.5],
               "blur": {"samples": 8, "shutter_frames": 1.0, "peak_shutter_frames": 1.6}}],
    "cover_rotation": true
  },
  "flashes": [{"t": 10.0, "strength": 0.6, "decay_s": 0.2, "color": [255, 255, 255], "mode": "lerp_linear"}],
  "look": {"vignette": {"amount": 0.3}, "grain": {"sigma": 1.5}},
  "lyrics": {
    "fonts": {"display": {"path": "fonts/display.ttf"}, "text": {"path": "fonts/text.ttc", "index": 0}},
    "font": "text",
    "ui_regions": [{"name": "right", "box": [0.86, 0.45, 1.0, 0.88]}],
    "layers": {
      "back": {"font": "display", "box": [0.03, 0.2, 0.97, 0.62], "size_px": 380, "reveal": "word",
               "rows": {"align": "center", "gap_em": 0.04},
               "enter": {"scale_from": 1.3, "rise_px": 26, "dur_s": 0.14}, "exit": {"scale_to": 1.16, "dur_s": 0.3},
               "glow": {"color": [255, 150, 70], "radius_px": 22, "strength": 0.8}},
      "band": {"size_px": 118, "stroke_px": 8, "fade_in_s": 0.1},
      "title": {"z": "front", "font": "display", "box": [0.06, 0.08, 0.94, 0.2], "size_px": 132, "sung": false}
    },
    "lines": [
      {"layer": "back", "text": "ONE TWO THREE", "start": {"beat": 3, "offset_s": -0.04}, "end": {"beat": 7},
       "words": [{"text": "ONE", "t": {"beat": 3, "offset_s": -0.04}, "row": 0},
                 {"text": " TWO", "t": {"beat": 3.5, "offset_s": -0.04}, "row": 1},
                 {"text": " THREE", "t": {"beat": 4, "offset_s": -0.04}, "row": 2}]},
      {"layer": "band", "text": "うたのことば", "start": {"beat": 7, "offset_s": -0.1}, "end": {"beat": 10},
       "words": [{"text": "うた", "t": {"beat": 7, "offset_s": -0.1}, "color": [205, 160, 255]}, {"text": "のことば", "accent": false}]},
      {"layer": "band", "text": "こたえるこえ", "start": {"beat": 40, "offset_s": -0.1}, "end": {"beat": 44},
       "style": {"color": [255, 222, 170], "glow": {"color": [255, 150, 60], "radius_px": 14, "strength": 0.55}}},
      {"layer": "title", "text": "TITLE", "start": 28.0, "end": 30.0}
    ]
  }
}
```

- 必須は `schema_version`・`output.width/height`・`duration_s`・`stage`・`performer.clips`。他は任意。出力寸法は偶数。
- 座標はすべて**出力画面の正規化座標** 0..1。時間は秒で、**ショット時刻**（`--start` で区間を切って描いても同じ時刻は同じ絵）。色は sRGB 0〜255。
- `seed`（既定 0）: 乱数の種。
- `performer.clips`: start の昇順で、区間は重ねない。元動画のフレームは `(source_start + (t − start) × speed) × 元動画の fps` を `performer.frame_rounding` で丸めた番号（既定は切り捨て。下の「元のコマの対応」）。`source_start` は負でもよく、0 より前は先頭のフレームを保つ。動画の末尾を越えたら最後のフレームを保つ。人物のいない区間は warnings に残る。同じ `path` を何度使ってもよい。`path` に静止画（png/jpg/webp）を書くと 1 枚を保つ（`speed` は無視。アルファは見ないので、緑抜きの背景にしておく）。
- `placement`: 元動画の点 `pivot`（元動画の幅・高さに対する割合）を画面の点 `anchor` に合わせる。`height` は元動画の高さが画面の高さの何倍か（全身が映る動画なら、人物の身長の割合ではない）。`flip_x` は全体の左右反転（元動画の点 `pivot` は反転しても `anchor` に来る）。
- `clips[].placement`（`fit` の後に掛ける）: `offset`（[dx, dy]。出力の正規化座標）、`scale`（倍率。`anchor` のまわり）、`flip_x`（全体の `flip_x` と重ねると元に戻る）。
- `clips[].transition_in`: `{"type": "cut"}`（既定）か `{"type": "blend", "frames": 3}`。blend は clip の start から frames コマの間、前のクリップの再生を続け（素材の終わりを越えたら最後のフレームを保つ）、両方をそれぞれの配置で置いて、前乗算の色とアルファを smoothstep で重ねる。前のクリップと隙間なく接していること。
- `clips[].transition_in` の `{"type": "dissolve", "frames": 4}`（0.3）: 切れ目（start）を中心に、前後 frames/2 コマずつ線形に重ねる。新しい側の重みは窓の頭で 0 から始まり、`(t − (start − frames/2/fps)) / (frames/fps)` で増える（非公開の制作のディゾルブと同じ式）。前のクリップは start の後も続き、このクリップは start の前から始まる（start より前の元のコマは `source_start + (t − start)·speed`。0 より前は先頭のコマ）。重ね方は blend と同じで、前乗算の色とアルファを重ねる（フレーム全体を重ねるのと同じ値）。前のクリップと隙間なく接し、1 つのクリップに入る窓（頭の後半と次の前半）の和がクリップの長さ以下であること。頭が blend のクリップでは、blend の窓（start から frames コマ）と次の dissolve の前半の和も、クリップの長さ以下であること（重なると前のクリップが blend の途中で消えるので止める。次が dissolve でなければ blend の長さは 0.2 と同じく見ない）。timeline の `seam_info[].kind` は `dissolve`。
- `clips[].shift`（0.3）: 切れ目の前後で人物をずらす（つなぎで人物の位置や大きさをそろえる）。`[{"t": 10.05, "ease": 9.25, "offset": [-0.035, 0], "scale": 0}]`。`t` で全部効き、`ease` で 0 になる（smoothstep）。`ease` が `t` より前なら、`ease` から効き始めて `t` 以降は全部（出ていくクリップに使う）。後なら、`t` までは全部で `ease` までに消える（入ってくるクリップに使う）。`offset` は出力の正規化座標、`scale` は倍率の差（0.1 で 1.1 倍）で、足元の点（`performer.rows` の `cx_med` と足元の列）を中心に掛けるので足は床に残る（`scale` を使うと、hooks が無くても足元の列を作る。人物をどのコマにも測れない動画に `scale` を書くと、中心が無いので止める。`offset` だけなら描ける）。同じクリップの shift は足し合わせる。カメラの前に掛け、`performer_info` の `placement`・`body` と timeline の配置の列にも入る。式は非公開の制作のずらしと同じ（制作の値の `dx` は元動画の画素なので、`offset` は `dx / 元動画の幅`）。
  - 確かめ（2026-11-09）: 非公開の制作の 32 秒のずらし 3 つを `shift` に写すと、960 コマ × 5 クリップで、画面で動かす量が制作と 7e-15 画素以内（浮動小数の丸めだけ）で同じだった。ディゾルブは制作の 2 つの設定ではどの切れ目も使っていないので、同じ切れ目に窓の幅 4 コマと 6 コマを入れて比べ、960 コマすべてで（クリップ, 重み）が制作の式と同じだった。
- `clips[].beat_exempt`: この切れ目は意図して拍から外している（`mv gate check` が対象外として数える）。
- `clips[].align`: この切れ目を `mv gate check` が照合する相手。`"beat"`（既定。拍）か `"downbeat"`（小節頭）。timeline の `seam_info[].align` に写す。
- `stage`: 画像（png/jpg/webp）か動画。出力の縦横比に cover で中央に合わせる（余る側を切る。縮尺の計算は 1 回だけ）。動画は `source_start`（秒）から再生し、`loop`（既定 true）で折り返す。false なら最後のフレームを保つ。読み出しは人物と同じく前方向だけ。`parallax`（既定 1.0）はステージだけの視差（下の「カメラ」）。
- `lyrics.fonts` = `{"名前": {"path": …, "index": 0}}`。`lyrics.font` は既定の書体名。`fonts` が無ければ `font` はパスで、`font_index` とあわせて `fonts["default"]` になる（0.1 の書き方）。ASCII 以外の歌詞には書体が要る（フォントファイルを spec の隣に置く。素材と同じく sha256 が記録される）。無ければ Pillow の既定の欧文フォントを使う。

### 拍と時刻の参照

`beats` は次のどちらかで書く。どちらも正規化で `beats`・`downbeats` の配列になる。

- `{"path": "beats.json"}`: `beats`（または `beats_s`）と任意の `downbeats` の配列。gate・`mv analyze` と同じ形。素材として sha256 を manifest に残す。
- `{"bpm": 120, "offset_s": 0.0, "beats_per_bar": 4, "count": 512, "downbeat_phase": 0}`

時刻の欄（clips の start/end、`camera.keys` の t、seams・accents・flashes の t、歌詞の start/end と語の t）は、秒の数値か次の参照で書ける。読み込み時に秒へ解決するので、`spec.data` には秒だけが入る。`beats` が無いのに参照があればエラー。解決した結果は `mv dance plan` で見られる。

- `{"beat": 12.5}`: 拍の番号（0 始まり）。小数は前後の拍の間を線形補間し、格子の外は端の間隔で外挿する。
- `{"bar": 3, "beat": 1.5}`: 小節頭の番号 + 拍数。
- どちらも `"offset_s": -0.1` を足せる（字を歌の少し前に出す、など）。解決した時刻が負ならエラー。
- `{"frame": 302}`（0.3）: 出力のコマ番号。`302 / output.fps` 秒になる。カットの切れ目を出力のコマで決めるとき（`beats` は要らない）。

### 元のコマの対応（0.3）

どれも 0.2 の spec には無い欄で、既定値なら 0.2 と同じ絵になる。解決した値は `mv dance plan` の `retime`・`replace_frames` の表で見られる。

- `performer.frame_rounding`: 元のコマ番号の丸め。`floor`（既定。0.2 と同じ切り捨て）か `nearest`（いちばん近いコマ。半コマは切り上げ）。秒とコマを四捨五入で対応させて作った編集を再現するときは `nearest` にする。
- `clips[].retime`: `[{"from": 時刻, "to": 時刻, "source": [a, b], "unit": "frame"}]`。区間 [from, to) の間は、元のコマを a から b へ直線で進める（`a + (b − a)·(t − from)/(to − from)` を `frame_rounding` で丸める）。a と b が同じなら止まる。`unit` は source の単位で、`frame`（既定。元のコマ番号）か `s`（元の秒）。区間の外は既定の対応。同じ clip の区間は重ねない。clip の区間と交わらない区間は効かないので warnings に残る。静止画の clip には使えない。
- `performer.replace_frames`: `[{"path": "b.mp4", "frames": [a, b], "with": "nearest"}]`。動画 `path` の壊れたコマ [a, b)（半開区間。`mv inspect` の提案と同じ）を見せずに、`with` のコマを見せる。
  - `with`: `nearest`（既定。区間の前 a − 1 と後 b のうち近い方。同じ距離なら前）、`before`、`after`、コマ番号、`{"image": "fix.png"}`（そのコマの代わりの画像。動画と同じ寸法で、動画と同じく緑抜きの背景）。
  - `path` は `performer.clips` の動画であること。同じ動画の区間は重ねない。接する 2 つの区間（[5, 7) と [7, 9) など）は、前後のコマがもう一方の壊れたコマになるので止める（1 つの区間にまとめる）。0 コマ目からの区間に `before` は使えない。
  - 描画の前に、差し替えのある動画だけコマを数えて突き合わせる。最後のコマまで届く区間の `after`・`nearest`、動画に無いコマ番号、寸法の違う画像は止める。動画の外の区間は warnings に残る。
  - 差し替えのある動画では、末尾を越えた元のコマの番号を最後のコマに止めてから差し替えを引く。最後のコマまで届く区間（`before`・コマ番号・画像）は、clip が動画の末尾を越えて最後のコマを保つ間も効く（壊れた最後のコマを見せない）。差し替えの無い動画の番号は 0.2 と同じ。
  - 差し替えたコマは `fit` の解析で欠け（前後の値で埋める）として扱う（解析の結果に `skipped` が入り、キャッシュも分かれる）。置き場所は見せるコマの値を使う。
  - timeline の `frames` の `source_frame` は見せるコマの番号（画像で差し替えたコマは元の番号）。
  - 前後のコマを保つだけで、混ぜたり補間したりはしない。速い動きの途中のコマを差し替えると止まって見える（`mv inspect` はその場合 `interpolate` を提案する）。

非公開の制作の 32 秒（30fps・5 クリップ・カット 4 つ・差し替え 14 区間・付け替え 2 区間）の対応表をこの書き方の spec に写し、960 コマすべてで、制作のスクリプトと同じ（クリップ, 元のコマ）を返すことを確かめた（素材を読まない比較。2026-11-09）。丸めを既定の `floor` のままにすると 678 コマずれる。

### 人物の合わせ（performer.fit）

生成した人物動画は、本ごとに縮尺・左右の位置・足元の高さが違い、1 本の中でも足元が流れる。`fit` はそれを輪郭から合わせる。無ければ 0.1 と同じ動き。

- `mode`: `"frame"`（`placement.height` のまま）か `"body"`（`body_height` = 人物の体の高さ（アルファの高さの p90）が出力の高さに占める比。既定 0.62）。
- `x`: `"median"`（クリップごとに、アルファの中心 x の中央値を anchor x に合わせる）/ `"track"`（毎フレームの中心 x を `x_smooth_s`（既定 0.5 秒）でならして anchor x に合わせる）/ `"none"`（既定）。
- `ground`: `"lock"`（毎フレームの足元を求め、`ground_window_s`（既定 0.7 秒）の窓で接地している足の位置を取り、`ground_smooth_s`（既定 0.3 秒）でならして anchor y に固定する）/ `"median"`（クリップの足元の中央値を anchor y に合わせる）/ `"none"`（既定）。
- 足元は、アルファ 0.5 超の画素が 3 個以上ある最下行。接地の位置は窓の最大値（低い方の足）を取った後に同じ窓の最小値を取る（最大値だけだと、足元の流れより窓の半分だけ先走るため）。
- `analysis_scale`（既定 0.5）: 解析の解像度の比。
- `clips[].fit: false` で、そのクリップだけ外して `placement` のまま置く。
- 解析結果を `<out>/analysis/` に保存し、パスと SHA-256 を manifest に残す。ファイル名はクリップと設定の SHA-256 を `-` でつないだもの。Windows では長いパスを避けるため、その文字列の SHA-256 を使う。
- fit・rows ともに、クリップ・設定・解析結果の組を隣の `.check` と照合する。照合できないときは測り直す。古いキャッシュを使っていたプロジェクトは更新後、初回だけ解析をやり直す。過去の記録を確認するときは manifest のパスを参照する。

注意:

- しゃがみの多いクリップは p90 が小さく出て、大きく置かれる。`clips[].placement.scale` で直すか、`clips[].fit: false` で外す。
- ジャンプが `ground_window_s` より長いと、接地として扱われて跳んだ分が消える。
- 元の動画の端で頭や手足が切れている素材は、`fit` で縮めると切れ目が画面の中に出る。出力と同じ縦横比の素材なら、`fit` を使わず `placement` を `{"height": 1.0, "anchor": [0.5, 1.0], "pivot": [0.5, 1.0]}` にすると元の端と出力の端がそろい、切れ目が隠れる。カメラを回すときは寄って、端を画面の外に出す。
- この解析は人物を置くための**合成の入力**で、評価にも `technical_pass` にも使わない。

### 音声

- `fit`: `"strict"`（既定。足りなければ `technical_pass` で止まる）/ `"pad"`（足りない分を無音で足して、描画区間ちょうどにする）。
- `end_s`（ショット時刻）: 曲の終わり。ここで `fade_out_s` を終え、以降は無音にする。
- `fade_in_s`（既定 0.02）・`fade_out_s`（既定 0.25）。

## 描画モデル

重ね順は **ステージ → behind の字 → 人物 → フラッシュ → front の字 → look**。合成は線形光の float32 で行い、最後に 1 回だけ sRGB の uint8 へ戻す。

**look** — fx と同じスキーマ・同じ関数（`fx.look.prepare`・`fx.look.apply`）で、全部の層と hooks の `final` の後に掛ける（`docs/fx.md` の look）。無ければ従来の経路を通る。

**緑抜き** — 透明度は色差（BT.709 の Cb・Cr）の距離で決める（明るさを見ないので、背景の濃淡に強い）。距離が `tolerance` 以下は透明、`tolerance + softness` 以上は不透明で、間はなだらかに変わる。`spill` はキー色の成分が他の成分を超える分を削る割合（緑かぶりの除去。緑の衣装には 1 未満を使う）。`choke_px` で縁を内側へ削り、`feather_px` でぼかす（どちらも元動画の画素）。

**カメラ** — ステージと人物に掛かり、字には掛からない。`keys` は zoom・center・rotate_deg を補間する（曲線は到達側のキーの `ease`）。`center` の点が画面の中央に来る。ステージの外が見えるときは端の画素を引き伸ばす（zoom は 1 以上にする）。変換の順番は 基本（keys + accents + 揺れ）→ seams（pivot のまわり）。

- `accents`: 拍に合わせたアクセント。拍の前後で形が違う。`at` は時刻の配列か、grid の指定 `{"grid": "beats"|"downbeats", "from": …, "to": …, "every": 1, "except": [時刻…], "except_tolerance_s": 0.05}`。`zoom`・`attack_s`（既定 0）・`decay_s`（既定 0.12）。包絡は dt = t − アクセントの時刻 として、−attack ≤ dt < 0 で smoothstep の 0→1、0 ≤ dt < 5·decay で exp(−dt/decay)、それ以外は 0。zoom に 1 + (zoom_a − 1)·包絡 を掛ける。
- 揺れ（任意）: `shake_px`（幅 1080 換算）・`shake_decay_s`（既定は decay_s）・`shake_hz`（既定 [15.1, 12.7]）。exp(−dt/shake_decay)·(sin 2πf₁dt, cos 2πf₂dt) の平行移動で、画面座標でズームの後に掛ける。乱数は使わない。
- `seams`: 切れ目の時刻 `t` で最大になる動き（姿勢の飛びを隠す「回転しながら寄って引く」）。`span_s` だけなら前後対称で 0.1 と同じ式。
  - `pre_s`・`post_s`: 寄りは前を u³（u: 0→1）、後を (1 − v)^2.5（v: 0→1）で描く。拍の前から寄り始めないよう、前の寄りは切れ目の直前に集まる。
  - `rotate_deg`: 切れ目で到達する角度。`rotate_post_deg` を書くと、切れ目の後も同じ向きに回り続け、この角度で頂点になって、`post_s` の終わりで 0（傾き 0）に戻る。`rotate_deg` と同じ符号で、絶対値が `rotate_deg` 以上でなければエラー。切れ目の前後の 1 コマの回転の変化量がそろうように解く（切れ目で回転が止まらない）。これを頂点の角度より優先し、頂点が切れ目に近すぎて 1 コマ目で越えるときは頂点を上げ、`post_s` が短くて届かないときは頂点を下げて、warnings に残す。`post_s` は 3 コマ以上要る。
  - `pivot`: 寄りと回転の中心（出力の正規化座標、既定 [0.5, 0.5]）。
  - `blur`: `{"samples": 8, "shutter_frames": 1.0, "peak_shutter_frames": 1.6}`。seams の窓（前後 + 0.05 秒）の中だけで効き、カメラに乗る層ごとに、カメラの変換を samples 回ずらして平均する。シャッター幅 = (shutter + (peak − shutter)·exp(−|t − T|/0.04)) / fps。
- `cover_rotation`（0.2 の既定は true、0.1 は false）: 回転で画面の角に縁が出ないよう、zoom を cos|θ| + (長辺/短辺)·sin|θ| 以上にする（画面の中央のまわりの回転を前提にした式）。
- `curve: "smooth"`（0.3。既定は `ease`）: keys の `ease` を使わず、zoom・center・回転を速さが続く曲線でつなぐ（fx の `camera.curve` と同じ式。
  キーで止まらない）。合成素材だけで確認。
- `stage.parallax`: 式は fx の camera と同じ。zoom_p = z0·(zoom/z0)^p、center_p = c0 + (center − c0)·p、回転 × p（z0・c0 は最初のキー）。人物は p = 1。

**歌詞** — 字は既定で画面に固定で、カメラに乗らない（時刻によらず箱が 1 つに決まり、UI 枠を確かめやすい）。配置は行全体で 1 回だけ決め、時刻で動かさない。`enter`・`exit` の動きは配置の上に掛けるだけで、timeline の箱は動きの無い位置を指す。

- **層**: `lyrics.layers` = `{"名前": {…}}`。`back`（z: behind）と `band`（z: front）は既定値を持つ。他の層は `z` が必須で、`"behind"` は人物の後ろ、`"front"` はフラッシュの後に描く。残りの既定値は `band` と同じ。描く順は z ごとに書いた順（`back`・`band` を書かなければ先頭）。
- **字の大きさ**: `size_px`（幅 1080 の画面での値）から、箱に収まるまで 5% ずつ縮める。最小は幅 1080 で 8px（画面の幅に比例）で、それでも収まらない行は warnings に残し、`timeline.json` の `overflow` を true にする（`box_px` は画面内に切った値なので、欠けはこの印で分かる）。
- **層の設定**: `box`・`size_px`・`color`・`accent_color`・`opacity`・`stroke_px`・`stroke_color`・`fade_in_s`・`fade_out_s` に加えて:
  - `font`: 書体名。
  - `rows`: `{"align": "center"|"left"|"right"|"stagger", "gap_em": 0.05}`。stagger は row ごとに左・中央・右を繰り返す。
  - `reveal`: `"line"`（0.1 と同じ。行の start から全語が見え、語の t で色が変わる）/ `"word"`（語は t まで見えない）。
  - `enter`: `{"scale_from": 1.3, "rise_px": 26, "dur_s": 0.14}`。語の出現時刻から、語のインクの中心のまわりで動かす。
  - `exit`: `{"scale_to": 1.16, "dur_s": 0.30}`。行の end の前 dur_s の間で、行のインクの中心のまわりに広げる。書けば `fade_out_s` の代わりになる。
  - `glow`: `{"color": […], "radius_px": 16, "strength": 0.6}`。字の後ろに、ぼかした字を線形光で足す。
  - `follow_camera`（既定 false）: true ならカメラ（とブレ）に乗る。
  - `exclusive`（既定 true）: この層には同時に 1 行だけ。gate が重なりを検査する。
  - `sung`（既定 true）: false の層の行は、歌詞の時刻の照合から外す（題字・クレジット）。
- **行**: `style` で層の設定（上の全キー。`z` を除く）を行ごとに上書きできる。`sung` も行ごとに上書きできる。
- **語**: `t`・`accent` に加えて `color`（この語の強調の色。`accent_color` の代わりで、t から効く。t が無ければ最初から）と `row`（行番号。既定 0）。行の `text` は語の text をつないだものと一致させる。row の頭の空白は、配置のときに詰める。
- **rows の配置**: row ごとに 1 本の文字列として描く。全 row を同じ大きさにし、箱の幅と高さに収まる最大の大きさにする。語の境目は行全体を描いてから列で切る（字詰めを変えない）。
- **強調は色だけ**（大きさも位置も変えない）。`words` の `t` が来たら語が `accent_color` に変わる。`accent: false` なら強調しない。
- **色を流す**（`style.wipe: true`。層にも書ける）: 語の色を `t` から `words[].end` まで左から右へ流す。`end` が無い語は次の語の `t`、最後は行の `end` まで。省略時は従来どおり一度に変わる。
- **折り返し**（`style.wrap`: `phrase` / `char`）: `row` を書いていない行が箱の幅に収まらないとき、行頭・行末の禁則を守って段に分ける。`phrase` は文節の途中を避ける（Janome があれば品詞、無ければ字種の変わり目からの推定）。`row` と併用しない。段をまたぐ語の `t`・`end` は字数の比で分ける（推定）。
- **ルビ**（`words[].ruby`）: 語の上に本文の 0.4 倍で置く。色と出入りは語に合わせる。親文字だけに付けるには語を分ける。
- 右から左に書く文字・インド系文字・ZWJ の絵文字は、組版エンジンなしでは並びが崩れるので描く前に止める（Pillow に raqm があり、`words` を書いていない行だけ描ける）。
- `start` の最初のフレームから見え、`fade_in_s` / `fade_out_s` で出入りする（既定 0.04 / 0.08 秒）。reveal word では語の出現時刻から `fade_in_s` を数える。
- 縦画面の `ui_regions` の既定値は上・右・下の操作部品のおおよその範囲（目安）。字のインクが重なると warnings に残す（描画は止めない）。横画面の既定は空。

**フラッシュ** — `t` から `strength × exp(−経過/decay_s)` だけ効く（5·decay_s まで）。front の字はその上に載るので白飛びしない。

- `mode: "lerp_linear"`（既定。0.1 と同じ）: 線形光で色へ寄せる。
- `mode: "add_display"`: 表示用の値に strength·exp(−経過/decay)·color を足す（線形光のままではなく、sRGB に符号化した値に足す）。
- **同じ値でも `lerp_linear` は暗部で強く見える**（線形光の補間は暗部の持ち上がりが表示空間で足す方式の 2〜3 倍になる。計算値）。旧来の実制作レンダラと同じ見え方が欲しければ `add_display` を使う。
- `beat_exempt`: 意図して拍から外している（`mv gate check` が対象外として数える）。
- `align`: `mv gate check` が照合する相手。`"beat"`（既定。拍）か `"downbeat"`（小節頭）。timeline の `flash_info[].align` に写す。

0.3 で足した欄（どれも任意。書かなければ 0.2 と同じ絵）:

- `at`（`t` の代わり。どちらか 1 つ）: 同じフラッシュを何度も出す。時刻の配列か、accents と同じ拍の格子（`{"grid": "beats", "from": …, "to": …, "every": 1, "except": […]}`）。読み込み時に時刻ごとの 1 つに展開するので、timeline の `flashes`・`flash_info` と `mv gate check` には 1 回ずつ載る。同じ欄の重なりはコマごとに強い方だけを使い、別の欄は順に重ねる。時刻が 1 つもない `at` は warnings に残る。
- `snap`: 時刻とコマの合わせ方。
  - `none`（既定）: `t` 以降の最初のコマから光る。
  - `time`: `t` をいちばん近い出力のコマの時刻に寄せる（減衰もそこから数える。timeline の `t` も寄せた時刻）。拍の参照で書いた切れ目のフラッシュを、切れ目のコマに合わせるとき。
  - `peak`: いちばん近いコマに山を出す。`t` の半コマ前から山の値で光り、減衰は `t` から数える。
- `curve_frames`: コマごとの強さの表 `{"offset": -1, "levels": [0.3, 1, 0.6, 0.3, 0.1]}`。`t` にいちばん近いコマから `offset` コマ目に `levels[0]` を置き、`strength` を掛ける（`decay_s` は使わない。`snap` とは一緒に使えない）。1 コマだけのストロボは `{"levels": [1]}`。
- `mv dance plan` の flashes の表（0.3 の spec）は、欄の番号・形（`decay 0.08` か `コマ -1: 0.3 1 0.6 …`）・`snap` も出す。

非公開の制作の 2 つの設定（指数の減衰のフラッシュ 5 つ、コマごとの表のフラッシュ 5 つと 1 コマのストロボ 2 つ）を、この書き方の spec に写した。どちらも 960 コマすべてで、コマごとに足す表示用の色が、制作の台本の関数と float32 のビットまで同じだった（素材を読まない比較。2026-11-09）。
- 切れ目のフラッシュは `snap: time`、決めの姿勢と最後の打ちは `snap: peak` にした。`snap` を書かないと 39 コマ、`peak` だけ書かないと 2 コマずれる。
- 制作の稲妻の層（切れ目に重ねる絵）はステージの絵なので移していない。

## 仕上げの受け渡し口

下書きの質感はエージェントがここから足す。仕上げても時刻と構造は変わらないので、同じ `mv gate check` を通せる。

### 層の公開 API（`mv_pipeline/dance/api.py`。0.x の間は互換を保つ）

```python
from mv_pipeline.dance import api
ctx = api.prepare("spec.json", scale=1.0, hooks=None)   # Spec も可。rows=True で hooks なしでも足元と中心の列を作る
L = api.layers(ctx, t)              # FrameLayers（hooks を掛ける前の層）
img = api.compose(ctx, L, t)        # uint8 RGB。api.frame(ctx, t) と同じバイト列
rng = api.rng(ctx, "名前")           # spec の seed と名前から決まる乱数
api.close(ctx)
```

FrameLayers の中身はすべて float32・線形・出力の大きさで、色は前乗算。合成の順は stage → behind → performer → flashes → front → look → uint8。

| 欄 | 内容 |
|---|---|
| `stage` | カメラ・視差・ブレを掛けた後のステージ。書き換えない |
| `behind` / `front` | `[(層名, 色, アルファ)]`。その時刻に見えている層だけ。全画面の色とアルファは展開したときに作る |
| `performer` | `(色, アルファ)`。人物のいない時刻は None |
| `performer_info` | `clip`・`source_frame`・`placement`（元→画面、カメラの前の 2×3）・`camera`（2×3）・`blend`（重み）・`body`（足元と中心。下の「足元と中心の列」。列を作らないときは None） |
| `flashes` | `[(強さ, 色, mode)]`。色は `lerp_linear` なら線形、`add_display` なら表示用の値 0..1 |
| `camera` | `zoom`・`center`・`rotate`・`shake`・`seams`・`matrix` |
| `t`・`frame_index` | 時刻とコマ番号 |

### hooks

`mv dance render spec.json --hooks finish.py`（`stills` も可）。spec からは読み込まない。明示したときだけ Python を実行する。関数はどれも任意で、入力を書き換えず、新しい配列を返す。

信頼できるファイルだけを渡す。中身は隔離されず、コマンドを実行した利用者の権限でそのまま動く（ファイルの読み書きも通信も止められない。下の決定論の決まりは書き手が守るもので、検査はしない）。描き始める前に、実行するファイルの絶対パス・sha256・呼ぶ関数を stderr に出す（`--quiet` では出さない）。他人から届いた hooks は、先に中身を読む。

| 関数 | 掛かる位置 |
|---|---|
| `prepare(ctx)` | 描画の最初に 1 回（テクスチャの準備など） |
| `backdrop(img, t, ctx)`（0.3） | カメラの前のステージ（素材を出力の大きさに合わせた画）。返した画にカメラ・視差・ブレが掛かる。ステージのセットを描く口。`L.stage` にも入る |
| `stage(img, t, ctx, L)` | stage の後 |
| `behind(img, t, ctx, L)` | 後ろの字の後、人物の前（人物の後ろの光・影・反射など） |
| `performer(color, alpha, t, ctx, L) -> (color, alpha)` | 人物そのもの（輪郭の光・色合わせなど） |
| `front(img, t, ctx, L)` | 人物とフラッシュの後、前の字の前 |
| `final(img, t, ctx, L)` | 前の字の後、look の前 |

```python
# finish.py の例: 人物の後ろに足元の影を足す
import cv2
import numpy as np


def behind(img, t, ctx, L):
    if L.performer is None:
        return img
    shadow = cv2.GaussianBlur(L.performer[1], (0, 0), 24)
    return img * (1.0 - 0.5 * shadow[..., None])
```

- **決定論**: hooks は入力・t・定数だけの関数にする。ファイル書き込みとネットワークは禁止。乱数は `api.rng` から取る。
- hooks ファイルの sha256 を run のキャッシュ key と manifest（`hooks: {path, sha256}`）に入れる。hooks が別のファイルを読むときは、その内容はキャッシュ key に入らない。
- timeline は spec だけから作る。hooks では時刻と構造が変わらない。timeline に `finished: {hooks: {path, sha256}}` を残す。
- hooks で例外が出たら run を失敗にし、render.log にトレースバックを残す。
- 例外は特定のカメラ位置でしか起きないことがある（寄りで足元が画面の外に出て、配列が空になるなど）。本番の前に `--scale 0.25 --out <別の場所>` で全コマを流すと、途中で止まる描き直しを避けられる。

### 足元と中心の列（performer.rows。0.3）

hooks を使うとき（`api.prepare(..., rows=True)` でも）、fit の有無にかかわらず全クリップで人物の足元と中心の列を作り、`L.performer_info["body"]` に出力の画素で渡す（DANCE-HOOK-1）。足元の影・床の反射・後光などを、hooks がアルファから探さずに置ける。列を作らないときの絵と timeline は変わらない。

- 測り方: 元のコマを `analysis_scale`（既定 0.5）に縮め、アルファ 0.5 超の画素の「最下の画素の行」（`bottom`）と「x の中央値」（`cx`）を元動画の画素で取る。写っていないコマと `replace_frames` で差し替えるコマは前後の値で埋める。
- 足元の列 `ground`: 使う範囲（spec のどこかで出る元のコマの最小〜最大）の外は端の値で止め、前後 `hold_frames`（既定 10）コマの最大で接地している足の位置を取り、`box_frames`（既定 9。奇数）コマの平均でならす。跳んでいる間も床に残る。`cx_med` は使う範囲の写ったコマの `cx` の中央値（使う範囲に写ったコマが 1 つも無い、たとえば全部を `replace_frames` の画像で差し替えたときは、前後の値で埋めた `cx` の中央値。NaN を hooks に渡さない）。
- `body`:
  - `feet`: 足元の列と `cx_med` の点。
  - `bottom`: このコマの最下の行と `cx` の点。
  - `scale`: 元動画の 1 画素が出力の何画素か（配置の縮尺 × カメラの倍率）。
  - `source`: 元動画の画素での `frame`・`ground`・`bottom`・`cx`・`cx_med`。
  - 点の座標はカメラの後の出力の画素の番号（画素の中心が整数。`img[y, x]` で塗れる）で、人物の描き方と同じ対応にしてある（合成の人物で、描いたアルファとの差は横 0.5・縦 1.2 画素以内）。blend の窓では新しい側。
- `ctx.rows`: 動画のパスごとの列（`bottom`・`cx`・`ground` の配列、`cx_med`、`used`、キャッシュの `file`）。測った値は `<out>/analysis/<clip の sha256 の頭 16 桁>-rows-<設定の sha256 の頭 16 桁>.json` にキャッシュする（素材の中身・key・縮尺・差し替えの区間で決まる。名前は Windows のパスの長さの上限に掛かりにくいよう縮め、全桁は中に書いて読むときに照合する）。
- どのコマにも人物を測れない動画（全部を `replace_frames` で差し替えた・key が合わない）は列を作らない。その clip の `body` は None で、warnings に残す（列は hooks の手がかりなので、作れなくても描画は止めない）。
- 測るのに各動画を 1 回読むので、hooks を使う描画はその分遅くなる。

非公開の制作の `stats()`（各クリップの足元と中心）と比べた（2026-11-09）。
- 同じ測定を入れたときの式: 制作の読み手とキーで測った毎コマの値を公開版の式に入れると、制作の結果と同じになった（制作が 0.1 画素に丸めた分の差だけ）。合成の配列でも、テストで写した制作の式と同じ。
- 通しの差: ユーザーの緑背景の実素材（1080×1920、960 コマ）を公開版の読み手とキー（spec の既定）で測ると、足元の列の差は平均 3.4・最大 6.0 画素、`cx_med` は 2 画素だった。キー（制作のキーは小さな塊を消す）と、BT.709 の読み方の違いによる。

### 仕上げの部品（`mv_pipeline/dance/finish.py`）

hooks から使う仕上げの部品。どれも**表示の値**（sRGB に符号化した 0〜1 の float32）で計算する。非公開の制作のレンダラが表示の値で合成していた式を、同じ順で書いてある。hooks の画は線形なので、`finish.display` で表示の値にして掛け、`finish.linear` で戻す。人物（前乗算の線形の色）は `finish.straight` で表示の値の色にし、`finish.premultiplied` で戻す。表示の値への変換は [0, 1] で切るので、明るい所に光を足して 1 を超えた分は、その場で切れる（制作は後で切っていた）。

| 部品 | 掛ける所 | 内容 |
|---|---|---|
| `stage_bloom(img, threshold=0.45, ceiling=0.8, sigma=7, strength=0.6)` | `stage` | 1/4 に縮めてしきい値を引き、ぼかして足す（ステージだけのブルーム） |
| `halo(img, alpha, strength=0.42, gain=1.4, sigma=6)` | `behind` | 人物のまわりを暗くして浮かせる |
| `contact_shadow(img, alpha, floor_y, …)` | `behind` | 足元の楕円の影。足の位置は人物の高さの下 6% の帯で取る（腕で動かない。`feet_span`）。足が床から上がるほど薄い |
| `floor_reflection(img, fg, alpha, floor_y, height=300, start=0.22)` | `behind` | 床の上の人物を上下に返して、下へ薄くしながら重ねる |
| `afterimage_echo(img, trail_alphas, colors, strength=0.55, sigma=6.0, edge_only=True, …)` | `behind` | 直前フレーム群の人物アルファから輪郭残像（分身炎残像エコー）を色付きで人物の後ろへ加算合成する。`unit` で解像度スケーリング対応 |
| `sharpen(fg, sigma=1.4, amount=0.4)` | `performer` | アンシャープ |
| `rim_light(fg, alpha, rgb, strength, kernel=7, …)` | `performer` | シルエットの縁のすぐ内側に光を足す（上が強い）。`kernel=5, shape="rect", blur=0, gradient=None, clip=False` で細い縁の光。`band="blur"` は縁の帯を「アルファ − σ kernel でぼかしたアルファ」にする（要素別の描画の重ねの試作と同じ帯。既定の `erode` は削ったアルファとの差） |
| `light_tint(fg, shade, light, shadow, low, high)` | — | 人物を灯りの色で染める。陰影の要素（白い人物に光を当てた明るさ）を low〜high で 0〜1 に伸ばして smoothstep にし、陰の色から光の色（チャンネルごとの倍率）へ混ぜた倍率を掛ける |
| `face_shade(shade, head, amount)` | — | 顔の範囲だけ陰影をなだらかにする（目のくぼみなどの細かい陰影が輪に見えるのを消す）。顔の面積の平方根 × amount の σ でぼかし、顔の縁の内側だけで混ぜる |
| `blur(img, sigma)` | — | ガウスのぼかし（σ × unit が 0.2 以下ならそのまま）。要素別の描画の重ねで、部屋を区間ごとにぼかす |
| `tint(fg, gains)`・`over(fg, alpha, img)` | — | チャンネルの倍率、表示の値での重ね |
| `beat_pulse(beats, t, tau=0.12, downbeats=…, bar=1.0, beat=0.55, count=1, gain=None)` | どこでも | 直前の拍（count 個）の減衰の和。小節頭は bar。`gain(拍の時刻, t)` で区間ごとの強さや休みを決める。spec の `beats`（`ctx.spec.data["beats"]`）をそのまま渡せる |

- 長さ（画素）の既定は 1080×1920 の出力の値。`unit=ctx.size[0] / 1080` で大きさに合わせる。縮小の倍率は大きさに比例するので掛けない。
- 色（輪郭の光など）は作品ごとの値なので、既定値を持たない。
- 見本: `examples/dance/finish_hooks.py`（ステージのブルーム、人物の後ろの後光・接地の影・床の反射、人物のシャープと拍で強める輪郭の光）。床の線は `performer_info["body"]` の足元の点から取る。

非公開の制作と比べた（2026-11-09、合成の配列。素材は読まない）。
- 採用版の 32 秒（v2）のレンダラの人物の合成（後光 → 接地の影 → 床の反射 → 輪郭の光 → 細い縁の光と色の倍率 → 重ね）を、制作のクラスのまま呼んだ。同じ順に部品を並べた結果は、立ち・跳び・床の位置違いの 3 通りで、float32 の値まで同じだった。
- ステージのブルームとシャープも、制作の行と同じ値だった。
- 拍の脈は、v2 の直前の拍だけの脈（tau 0.12・0.25）と、前の版の直前 2 拍の和の両方を、32 秒の全コマ（963）で比べ、どれも同じ値だった。比べるときは、制作の区間（ドロップの前は弱く、休みの間は消す）を `gain` で書いた。

### 曲の出来事の時刻と強さの曲線（cues。0.3）

ステージのセット（作品ごとの絵）は hooks に書き、セットが合わせる曲の出来事の時刻と強さの曲線を、spec と `mv_pipeline/dance/cues.py` で共有する。

- spec の `cues`: `{"drop": {"beat": 32}, "break": 26.25, "hits": [{"beat": 40}, {"beat": 41}]}` のように、名前 → 時刻か時刻の並び（拍・小節・コマの参照も可）。読み込み時に秒の昇順の並びになり、`api.cues(ctx)`（= `ctx.spec.data["cues"]`）で読む。`mv dance plan` に表が出て、timeline にも `cues` として写す（cues があるときだけ）。
- `cues.envelope(keys, t)`: キー `[(時刻, 値[, つなぎ方]), …]` の t での値。キーの間は `linear`（既定）・`smooth`（smoothstep）・`step`（次のキーで跳ぶ）。同じ時刻のキーを並べると、そこで跳ぶ。最初のキーより前と最後のキーより後は、端の値。
- `cues.first(cues, name, default)`・`cues.between(t, start, end)`・`cues.smoothstep(u)`。cv2 を使わない。
- 見本: `examples/dance/backdrop_hooks.py`（`backdrop` でステージに光の帯を足し、cues の `seam` で暗くして `end_card` までに戻す）。0.3 のデモの spec に `drop`・`seam`・`end_card` の cues がある。
- 非公開の制作のステージの強さの曲線 3 つ（勢い・休みの明るさ・終わりの静まり）を `envelope` のキーで書き、32 秒の全コマ（993）で比べた。差は浮動小数の丸めだけだった（最大 1.3e-14。休みの頭の 0.06 秒の傾きを、時刻の差で割るため）。2026-11-09。

### 層の静止画

`mv dance stills spec.json --times … --layers` は、時刻ごとに 1 列で「完成・stage・人物のアルファ・後ろの字・前の字」を並べる。

### 外部レンダラの約束

`src/mv_pipeline/dance/dance_timeline.schema.json` が `timeline.json` の形（0.1 と 0.2）。独自のレンダラで仕上げる場合も、この形式で timeline を書けば `mv gate check` で検査できる。知らない欄は無視する。

## 要素別の描画を重ねる（`mv dance passes`）

model3d の `render.passes`（[model3d › 要素別に描く](model3d/passes.md#要素別に描く)）が描いた要素（部屋・人物・陰影・足もとの円・顔の範囲）を重ねて、1 本の動画にする。リポジトリ外の 2 作目の VRM のダンスで、2D の再現版の仕上げを重ねた台本の手順を、既存の部品を呼ぶ形に組み直した（model3d は mv_pipeline を import しないので、重ねる側は dance に置く）。

```sh
uv run mv dance passes spec.json            # dance.mp4 を run として出す（mv dance render と同じ形。mv dance accept もそのまま使える）
```

**spec**（`dance-passes/0.1`。`src/mv_pipeline/dance/dance_passes.schema.json`。未知の鍵は止め、`x_` は許す）:

```json
{
  "schema_version": "dance-passes/0.1",
  "passes": "passes.json",
  "output": {"crf": 18, "frames": false},
  "audio": {"path": "song.wav", "offset_s": 0.0},
  "room": {"blur": [{"until": 1.26, "sigma": 3.0}, {"sigma": 0.8}], "level": [[0.0, 1.0], [4.0, 1.2]]},
  "floor_shadow": {"strength": 0.45, "sigma": 26},
  "figure": {"light": [0.96, 0.775, 0.665], "shadow": [0.8, 0.58, 0.49], "shade_range": [0.42, 0.74], "face_smooth": 0.09},
  "rim": {"rgb": [255, 184, 115], "strength": 0.9, "kernel": 6, "blur": 0, "gradient": null, "clip": false, "band": "blur"},
  "bloom": {"threshold": 0.7, "ceiling": null, "sigma": 7, "strength": 0.75, "down": 4},
  "flash": {"keys": [[3.4, 0.0], [3.4, 0.14], [3.5, 0.0]], "color": [255, 230, 191]},
  "level": [[0.0, 0.2], [0.1, 0.8], [0.133, 1.0], [29.6, 1.0], [30.2, 0.0, "smooth"]],
  "look": {"vignette": {"amount": 0.1, "start": 0.0, "power": 2.0, "floor": 0.0}}
}
```

- `passes`: 要素の一覧（`model3d-passes/0.1`）。`char` は要る。どの要素のコマも一覧の大きさであること（違えばそのコマで止める）。どの要素も同じコマがそろい、T が 1 ずつ続くこと。描いていないコマ（`missing`）があれば止める。一覧の sha256 と今のファイルが違えば止める（描いた後に変わったコマ）。ファイルは一覧の `file` を読む。
- 時刻はコマ T の (T − 1) ÷ fps 秒（fps は一覧）。長さ（画素）は幅 1080 の画面での値で、コマの幅に合わせて掛ける。値は表示の値（sRGB に符号化した 0〜1）で計算する（`finish` の部品と同じ）。
- 時刻で変わる値は、数か時刻のキー（`[[時刻, 値], [時刻, 値, つなぎ方], …]`。`cues.envelope` と同じ。同じ時刻のキーを並べるとそこで跳ぶ）。
  - 灯りの色と強さも、場面ごとに変えられる: `figure.light`・`figure.shadow`・`rim.rgb` は [R, G, B] か色のキー（`[[時刻, [R, G, B]], …]`）、`rim.strength`・`bloom.threshold`・`bloom.strength` は数か時刻のキー（試作では、酒場から炎の世界へ移る間に、光と陰の色・縁の光・にじみを切り替わりの進みで混ぜ、光に灯りの明滅を掛けた）。
- 要素の一覧で描く時間の外（`outside`）のコマ: 部屋（`room`）が無いコマは黒（`world` があれば別の世界）、足もとの円（`disc`）・顔の範囲（`head`）・床で反転した人物（`rchar`）・床の光のたまり（`pool`）が無いコマは、その項を飛ばす。陰影（`shade`）は、`figure` を書くなら人物のどのコマにも要る（無ければ描く前に止める）。

**重ねる順**（リポジトリ外の試作の台本と同じ順）:

| 順 | すること | 部品 |
|---|---|---|
| 1 | 部屋（`room`。無ければ黒）を区間ごとの σ でぼかし（`room.blur`。数か `[{until, sigma}]`。最後の区間は until を省ける）、明るさ（`room.level`）を掛ける | `finish.blur`（新しく足した）、`cues.envelope` |
| 2 | 足もとの円（`disc`）をぼかして部屋を暗くする（`floor_shadow`。既定は試作の strength 0.45・sigma 26・gain 1・down 1。`null` で無し） | `finish.halo` |
| 2a | 部屋から別の世界へ切り替える（`world`。省くと無し。下の「別の世界への切り替え」） | `space.world`（新しく足した）・`fx.burn` |
| 2b | 床への映り込み（`reflection`。省くと無し。下の「床への映り込み」）を部屋に足す | `space.mirror`・`space.ripple`（新しく足した） |
| 2c | 遠い小さな絵（`sprites`。踊り手より遠いもの。下の「小さな絵」）を重ね、にじませる | `space.sprite_layers`・`space.over_glow`（新しく足した） |
| 2d | 奥の分身（`phantoms`。一覧の `near` が false のもの。下の「分身」）を部屋に足す | `space.phantom`（新しく足した） |
| 3 | 人物（`char` の色とアルファ）を灯りの色で染める（`figure`。省くと色の絵のまま。陰影の要素 `shade` が要る）。`face_smooth` が 0 より大きく顔の範囲 `head` があれば、先に顔の中の陰影をならす | `finish.face_shade`・`finish.light_tint`（新しく足した） |
| 3b | 人物に輪郭の光（`rim`。省くと無し） | `finish.rim_light` |
| 4 | 部屋に人物を重ねる | `finish.over` |
| 4b | 手前の分身（`near` が true のもの）を足す | `space.phantom` |
| 4c | 近い小さな絵を重ね、にじませる | `space.over_glow` |
| 4d | 効果（`effects`。省くと無し。下の「効果」）を光として足す | `space.effects`（新しく足した） |
| 4e | 手前の板（`cards`。省くと無し。下の「手前の板」） | `space.card`（新しく足した） |
| 4f | 柱が横切るつなぎ（`wipes`。省くと無し。下の「柱が横切るつなぎ」） | `space.pillar`・`space.wipe`（新しく足した） |
| 4g | 衝撃（`impact`。省くと無し。下の「衝撃」） | `space.impact`（新しく足した） |
| 5 | 明るい所のにじみ（`bloom`。省くと無し。省いた鍵は `stage_bloom` の既定） | `finish.stage_bloom` |
| 6 | 閃光（`flash`。強さのキーと色。色へのスクリーン合成） | `fx.fire.screen` |
| 7 | 明るさ（`level`。明け方・暗転） | `cues.envelope` |
| 8 | 周辺の減光・粒（`look`。fx の look と同じ設定と確かめ（grade のキーの並びなど）。uint8 へは切り捨て）。無ければ四捨五入で uint8 | `fx.look.finish` |

**床への映り込み**（`reflection`。リポジトリ外の 2 作目の VRM のダンスの演出版で、床に踊り手が映る場面と、炎の世界の水鏡を重ねた式を移した）:

- 要素は、model3d の `render.passes` の `mirror` で、カメラを床の面で反転して描いた `rchar`（[model3d › 要素別に描く](model3d/passes.md#要素別に描く)）。`reflection.char` には要素の一覧に `rchar` が要る（無ければ描く前に止める）。
- `char`: `rchar` の前乗算の色（色 × アルファ）を σ `blur`（既定 2.5）でぼかし、色の倍率 `tint`（既定 [1, 1, 1]）と強さ `strength`（既定 0.16）をこの順に掛ける。
- 映り込みは 0 から足し合わせた画で、部屋（ぼかし・明るさ・足もとの影の後）に**足す**（重ねるのではなく、光として）。
- `ripple`（水鏡）: 映り込みを行ごとに横へずらして読む（線形補間、端は端の画素）。ずれ = `px` × unit × `amount` × sin(y ÷ (`wave_px` × unit) + 効果の時刻 × `speed[0]`) + 0.5 × `px` × unit × `amount` × sin(y ÷ (`wave_px` × unit × 2.7) − 効果の時刻 × `speed[1]` + x × 0.004)。既定は試作の `px` 3・`wave_px` 15・`speed` [2.5, 1.7]・`amount` 1。`amount` が 0 のコマはずらさない。
- `strength`・`amount` は数か時刻のキー、`tint` は [R, G, B] か色のキー（`[[時刻, [R, G, B]], [時刻, [R, G, B], つなぎ方], …]`。数のキーと同じつなぎ方）。場面ごとに強さや色が変わるとき（試作では、酒場から炎の世界へ移る 0.7 秒で強さ 0.16 → 0.5、色は灯りの色）に使う。
- `sprites`（小さな絵の映り込み。`sprites` が要る）: 床で上下を返した位置に置いた小さな絵（下の「小さな絵」）を、ぼかさずに `strength`（既定 0.5）と `gain`（数か時刻のキー。既定 1）を掛けて足す。映り込みの足し合わせの順は、人物 → 効果 → 分身 → 小さな絵（試作と同じ）。
- `fx`（効果の映り込み。要素の一覧に `rfx` が要る）: `rfx`（床で反転したカメラで描いた効果）を σ `blur`（既定 3）でぼかし、`gain`（既定 0.35）と `strength`（数か時刻のキー。既定 1。試作は切り替わりの進みで 0.5 → 1）を掛けて足す。描く時間の外のコマは足さない。
- `phantoms`（分身の映り込み。`phantoms` が要る）: `rph<i>` の炎の色（下の「分身」と同じ）× アルファを σ `blur`（既定 3）でぼかし、分身の強さと `gain`（既定 0.45）を掛ける。
- **効果の時刻**（`clock`。spec の上の階。数の時刻のキー。省くとコマの時刻のまま）: 水鏡のうねりなど、効果が動く時計。時間停止で、人物とカメラとは別に、効果だけゆっくり進めるときに書く（試作は、最後の打音から効果の時刻を 0.06 倍の速さにした）。

**小さな絵**（`sprites`。リポジトリ外の 2 作目の VRM のダンスの演出版で、宙に浮く提灯の絵を 1 つずつ 3D の位置に置いた方法を移した）:

- 入力: `cameras`（spec の上の階。コマごとのカメラの控え `model3d-cameras/0.1`。`render.passes` か `plan.orbit` の出力。重ねるコマの T がどれもあること。`distance_m`（踊り手までの距離）が要る。画面の縦横比が要素と同じであること）、`sprites.items`（置く位置 `dance-sprites/0.1`。コマ T ごとに `[x, y, z, 高さ, 明るさ, 絵の番号]` の並び。m）、`sprites.images`（小さな絵。RGBA の PNG で、8 か 16 ビット。アルファは前乗算でない）。どれも spec のあるフォルダからの相対パス。
- 絵の番号は、絵の数で割った余りで使う。絵は前乗算にして、短い辺が 12 画素以下になるまで半分ずつ縮めたものも作り置く（小さく描くとき、倍率に近い大きさから縮める）。
- 置き方: 位置をカメラで写し（焦点距離と主点は控えの値を要素の大きさに合わせる）、絵の中心をその点に、上端を高さの半分だけ上の点に合わせる（絵の縦がその向きに立つ）。カメラから遠い順に置く。
  - 踊り手までの距離（控えの `distance_m`）より遠ければ「遠い」層、近ければ「近い」層に置く。奥行き `near_clip`（既定 0.3 m）以下と、画面の外 `margin`（既定 200 画素）より外と、上端（映り込みは下端）がカメラの後ろ（奥行き 0.05 m 以下）に回る絵は置かない。
  - 明るさ = 明るさ × clip(`fade[0]` − 奥行き ÷ `fade[1]`, `fade[2]`, `fade[3]`) × `gain`（既定 [1.25, 40, 0.45, 1.1]・1.05。遠いほど暗く）。
  - ぼかし σ = min(|奥行き − 踊り手までの距離| × `focus_blur`, `max_blur`) × unit + `room_blur` × 部屋のぼかし（`room.blur` のそのコマの σ）× unit（既定 0.10・5・0.15。ピントは踊り手）。
  - 床への映り込みは、床の面（`floor`。既定 0 m）で上下を返した位置に、ぼかしを `mirror_blur`（既定 2）画素足して、別の層に置く（`reflection.sprites` で足す）。絵の向きは `mirror_mode`: `rotate`（既定。試作と同じく 180° 回すので左右も入れ替わる）か `flip`（左右を保って上下だけ返す。床の映り込みとして正しい向き）。左右対称の絵ではどちらも同じ（Codex の指摘で `flip` を足した。既定は試作との照合を保つため `rotate`）。映り込みを重ねる順は `mirror_order`: `source`（既定。元の位置の奥行きの遠い順。試作と同じ）か `reflected`（映った奥行きの遠い順）。カメラが傾いて高さの違う絵の映り込みが重なると、`source` では遠い映り込みが近いものの上に来ることがある（Codex の指摘。試作の 870 コマでも 16 コマで順が効いたので、照合を保つため既定は `source`）。
  - 踊り手の遠さは `focus_metric`: `distance`（既定。控えの `distance_m`。試作と同じ直線の距離）か `depth`（控えの `dancer` のカメラから見た奥行き）。絵の奥行きはカメラから見た奥行きなので、踊り手が画面の端にいると `distance` では奥の絵が手前の層に入ることがある（Codex の指摘）。`depth` はピントのぼけも変えるので、試作との照合を保つため既定は `distance`。
- 重ね方: 層（前乗算）を over で重ね、σ `glow_blur`（既定 18）でぼかした色を `glow`（既定 0.45）倍足す。遠い層は人物の前（奥の分身の前）に、近い層は人物と手前の分身の後に。
- 縦長の画面では、横に並べるより奥へ並べると画面に入る（試作の知見）。光る絵は明るくしすぎると白く飛んで形が消えるので、色を控えめにしてにじみで光らせる。球の提灯より、絵の入った提灯を位置に置くほうが伝わった。

**分身**（`phantoms`。リポジトリ外の 2 作目の VRM のダンスの演出版で、炎の分身を光らせた式を移した）:

- 要素は、model3d の `render.passes` の `phantoms` で描いた `ph<i>`（白い人物にスタジオの光。透け）。描く時間の外のコマ（一覧の `outside`）では足さない。要素の一覧に `ph<i>` が 1 つも無ければ、描く前に止める。
- 白黒の陰影（色の平均）を炎の色にする: 暗い所 `dark`（既定 [0.75, 0.16, 0.03]）から明るい所 `hot`（既定 [1.0, 0.78, 0.36]）へ混ぜる（表示の値）。
- 中は透けて輪郭が光る: 濃さ = アルファ × (`fill`（既定 0.38）+ `edge`（既定 1.1）× 輪郭) × 強さ `strength`（既定 0.62。数か時刻のキー）。輪郭は (アルファ − σ `edge_blur`（既定 9）でぼかしたアルファ) × `edge_gain`（既定 2）を 0〜1 に切ったもの。
- 炎の色 × 濃さを足し、σ `glow`（既定 14）でぼかした光を `glow_gain`（既定 0.7）倍足す（光として。重ねるのではない）。
- 重ね順: 一覧の `near` が false（踊り手より遠い）の分身は、人物を重ねる前に部屋に足す（人物に隠れる）。true の分身は、人物を重ねた後に足す。どちらも番号の小さい順。

**別の世界への切り替え**（`world`。リポジトリ外の 2 作目の VRM のダンスの演出版で、酒場が踊り手のまわりから焼け落ちて炎の世界になる場面を、既存の焼け抜け `fx.burn` で組み直した）:

- `mix`（数か時刻のキー）: 0 以下は部屋のまま、1 以上は別の世界、その間は焼け抜け。部屋の無いコマ（一覧の `outside`）は、`mix` が 0 より大きければ別の世界、0 なら黒（試作と同じ。部屋を描かなくなった後のコマに使う）。
- 別の世界 = 空の色 `sky`（既定 [0.012, 0.009, 0.018]）+ 床の光のたまり（要素 `pool` の明るさ × `pool` の色。既定 [0.40, 0.15, 0.055]。`pool` の無いコマは 0）+ 人物のまわりのほのかな明るみ（人物のアルファを σ `halo.sigma`（既定 110）でぼかし、`halo.color`（既定 [0.10, 0.04, 0.015]）を掛ける）。値は表示の値。既定は試作の値。
- 焼け抜け: fx-timeline のつなぎの `burn` と同じ式・同じ欄と既定（`seed`・`scale`・`soft`・`char`・`bias`・`edge`。[fx › 焼け抜け](fx.md#焼け抜けburnfx-timeline02)）で、前の画を部屋、今の画を別の世界、進みを `mix` にする。焼け始める点 `from` は書かず、そのコマの人物のアルファの重心（人物が 50 画素ぶんより小さければ画面の中心）にする。`bias` を上げるほど、むらより踊り手からの距離で焼ける（踊り手のまわりから広がる）。
- 床の光のたまりの要素 `pool` は、要素の一覧の `pool`（RGB）。model3d の `render.passes` の `pool`（中心が明るく外へ暗くなる円盤を白黒で描いたもの）。

**効果**（`effects`。リポジトリ外の 2 作目の VRM のダンスの演出版で、3D の形として描いた炎の効果を光として足した式を移した）:

- 要素は、model3d の `render.passes` の `fx`（効果の形を、人物のメッシュと一緒に黒い人物で描いたもの。[model3d › 要素別に描く](model3d/passes.md#要素別に描く)）。要素の一覧に `fx` が要る（無ければ描く前に止める）。描く時間の外のコマ（`outside`）は足さない。
- 足し方: 要素を σ `blur`（既定 1）でぼかして `gain`（既定 0.9。数か時刻のキー）倍、さらにそれを σ `glow_blur`（既定 12）でぼかして `glow`（既定 0.32。数か時刻のキー）倍、足す（重ねるのではなく光として。既定は試作の値）。
- 近い小さな絵の後、衝撃の前に足す（効果も衝撃の筋になる）。人物の奥の効果は、描くときに人物の黒で隠れているので、人物の上に光が乗らない。

**手前の板**（`cards`。リポジトリ外の 2 作目の VRM のダンスの 2D の再現版で、2D の完成版と同じ位置に置いた客の頭の影と吊り提灯のぼけを、そのコマのカメラで写して重ねた方法を移した）:

- 入力: 板の絵（`image`。RGBA の PNG。8 か 16 ビット、アルファは前乗算でない）、コマごとのカメラ（spec の `cameras`。要る）。
- 置き方: `corners`（板の 4 隅。m。絵の左上・右上・右下・左下）か、`place`（基準のカメラから置く）。`place` は、`references`（spec の上の階。`plan.shots` の report。[model3d › 絵コンテのカメラを 3D に写す](model3d/camera.md#絵コンテのカメラを-3d-に写すplanshots)）の名前 `reference` のカメラから見て、画面の画素 `at` の向き・奥行き `depth`（m）の所に、幅 `width_px` 画素ぶんの板（絵の縦横比）を、絵の `anchor`（既定 [0.5, 0.5]）の所を `at` に合わせて置く。板の向きは基準のカメラの面にそろえ、世界に固定する（カメラが動くと、手前の物として動いて見える）。
- 写し方: 4 隅をそのコマのカメラで写し、前乗算の色と不透明度を射影で写して、σ = `blur` × そのコマの焦点距離 ÷ `focal_ref` × unit でぼかし（寄るほどぼける）、over で重ねる（色は `gain` 倍。数か時刻のキー）。板がカメラの後ろへ回る（奥行き 0.05 m 未満）か、画面から大きく外れるコマは重ねない。
- `wave`: 列ごとに上下へゆらす（shift = `amount` × sin(`speed` × (t − `start`) + 列 ÷ `wavelength`)。絵の画素。試作は客の頭の影を拍に合わせて上下させた）。`amount` は数か時刻のキー。
- `during`: 出す時間（コマの時刻。省くといつも）。つなぎの相手の画では、相手のショットの側の時刻で選ぶ（柱の後ろで、相手のショットの板が見える）。
- いちばん手前（効果の後）に重ねる。

**柱が横切るつなぎ**（`wipes`。同じ 2D の再現版で、手前を横切る柱の位置で 2 つのショットを入れ替えた方法を移した。`fx` のつなぎ（cut・xfade・black・flash・burn）に無い、3D で両方のショットを同じ時刻に描くつなぎ）:

- 入力: `passes`（相手の要素の一覧。`plan.shots` の `alt` のカメラで `render.passes` が描いたもの。つなぎの間のコマだけでよく、T はとびとびでよい）、`cameras`（相手のカメラの控え。手前の板か小さな絵があれば要る。省くと、つなぎの間に相手の画から消えるので止める）。相手の要素の一覧は、要素の一覧と同じ大きさと fps であること（同じ T を同じ時刻として重ねるので、違えば止める）、柱の絵（`pillar.image`。RGBA の PNG。上から使う）。
- `at` を中心に `seconds` 秒の間のコマで、相手の要素で相手の画も重ねる（手前の板まで。相手の画の板は相手のショットの側の時刻で選ぶ）。`at` より前は今の画が古い画、`at` から後は相手の画が古い画。
- 柱: 絵を幅 `width_px`（既定 760）× unit に縦横比のまま引き伸ばし、画面の高さ + `extra_px`（既定 40）× unit ぶん使う。σ `blur`（既定 5）でぼかして色を `gain`（既定 0.62）倍、画面を `seconds` 秒で横切る速さの `motion`（既定 0.5）コマぶんの動きぶれを横に付ける。`direction` −1 は右から左、+1 は左から右（絵を左右に返す）。進んだ割合 = `ease`（既定 0.15）× smoothstep(進み) + (1 − `ease`) × 進み。既定は試作の値。
- 入れ替え: 柱が通り過ぎた側を新しい画にする（境目は `edge_px`（既定 40）× unit でなだらか）。その上に柱を重ねる。手前の板の後、衝撃の前。

**衝撃**（`impact`。リポジトリ外の 2 作目の VRM のダンスの演出版で、点火・切り替わり・時間停止の直後の 8 コマに入れた、奥へ吸い込まれる筋を移した）:

- 画の中心のまわりに 1 + `zoom` × 強さ × k 倍（k = 1〜`steps`）に拡大した画（線形補間、端は鏡で折り返す）を、元の画と平均する（`steps` + 1 枚の平均）。既定は試作の `zoom` 0.05・`steps` 3。
- 強さ `amount`（数か時刻のキー）が 0.01 以下のコマは何もしない。試作は、強さ 0.3 以上の打点ごとに、打点の強さから 8 コマで 0 へ直線で下げた（キーなら `[[打点, 0], [打点, 強さ], [打点 + 8 コマ, 0]]`。同じ時刻のキーで跳ぶ。打点が重なると試作は大きい方を取る）。
- 小さな絵と手前の分身の後、にじみの前に掛ける（人物も筋になる）。

- 書き出しは `write_video`（BT.709）。`output.frames` なら、重ねたコマを run の `frames/f<T>.png` にも書く。音は `audio`（T = 1 が `offset_s` 秒。0 以上。一覧が T = 1 から始まらなければ、最初の T のぶん先から読む）。音が動画より短ければ、後ろを無音で足して動画の長さにそろえ、warnings に残す（読み始めより音が短ければ止める）。
- run は `mv dance render` と同じ形（`<out>/<run_id>/spec.json manifest.json render.log dance.mp4`、`index.json`、`acceptance.jsonl`）。キャッシュ key は正規化した spec・要素の一覧と音の sha256・エンジンの指紋・ライブラリの版。`technical_pass` も同じ構造検査。timeline.json は書かない（歌詞・切れ目の無い重ね合わせなので、`mv gate check` の字の検査は対象外）。

**確かめたこと**:
- CI では、区間とキーの値（同じ時刻のキーで跳ぶ閃光）、spec の確かめと既定、要素の一覧の確かめ（char の無い一覧・T のとび・描いた後に変わったコマ・描いていないコマを止める）、重ねる順（円の所だけ部屋が暗い・明るさ・スクリーン合成の閃光・区間のぼかし・縁の光）、`rim_light` の `band="blur"`（既定の帯は変わらない）、run の受け渡し（動画・コマ・再利用・`accept`）を、合成の小さな要素で確かめた。
- 2026-11-16 に、リポジトリ外の 2 作目の VRM のダンスの要素（2D の再現版の 906 コマ。部屋・人物・足もとの円）を入力にして、試作の重ね合わせの台本の写しと比べた（実測）。比べるために、どちらも人物の染め・手前の板・柱の切り替え・粒を切った（板と柱は演出の部品の単位で持ち帰る。粒は乱数の作りが違う）。spec には、試作の設定と台本の定数（ショットごとの部屋のぼかし、灯りの明滅、閃光、明け方と暗転、周辺の減光）を写した。
  - 906 コマで、差の平均は 0.65/255（符号つきの平均も −0.65。ほぼ全部が、試作の四捨五入と look の切り捨ての違い）、99% 点はどのコマも 6/255 以下、最大 14/255。
  - 輪郭の光を既定の帯（削ったアルファとの差）で重ねると、人物の輪郭の帯で差が平均 11/255 になった（帯の作りが違う）。`band="blur"` で試作の帯にそろえて、上の差になった。
  - にじみは、試作が明るさを引いてから縮めるのに対し、`stage_bloom` は縮めてから引く。周辺の減光は look で最後に掛ける（試作は閃光と暗転の前）。上の差は、これらを含めた大きさ。
  - 906 コマの重ねと書き出しは約 13 分（ほかの処理と並べて回した。`technical_pass` は通った）。
- 人物の染め（`figure`）も、同じ要素（陰影・顔の範囲も）と試作の設定（光の色・陰の色・陰影の範囲・顔の陰影のならし 0.09）で比べた。906 コマで差の平均は 0.59/255（符号つきも −0.59）、99% 点は 6/255 以下、最大 8/255（手前の板・柱・粒は切った）。約 15 分。
- 床への映り込み（`reflection`）: CI では、映り込みの足し方（ぼかしと倍率の順）と水鏡のずらし方が試作の式と float32 の値まで同じこと、色のキー、spec の確かめと既定、部屋にだけ足されること、`rchar` の無い一覧を止めることを、合成の小さな要素で確かめた。
  - 2026-11-17 に、リポジトリ外の 2 作目の VRM のダンスの演出版の要素（870 コマの `rchar`）を入力にして、試作の重ね合わせの台本の映り込みの式（人物の項と水鏡）の写しと比べた（実測）。spec には、試作の強さ（0.16 → 0.5）・色（灯りの色）・水鏡の強さ・効果の時刻を、コマごとのキーで写した。
    - 870 コマすべてで、映り込みの画が float32 の値まで同じ（水鏡でゆらした 254 コマを含む）。
- 小さな絵（`sprites`）: CI では、絵の読み方（8・16 ビット、前乗算、縮めた絵）、1 つの置き方（大きさと向き、小さすぎる絵は置かない）、3D の位置からの遠い・近い・映り込みの 3 枚（ピントのぼけ・遠さの暗さ・近すぎる絵）、奥の絵は人物に隠れ手前の絵は人物の上に重なること、カメラの控えと位置の確かめを、合成の小さな要素で確かめた。
  - 2026-11-17 に、リポジトリ外の 2 作目の VRM のダンスの演出版の提灯（2 つの場面のもの。試作の位置の計算の写しで 870 コマぶんの位置を書き、試作が緑の背景の絵から切り抜いた絵を 16 ビットの PNG に写した。どちらも非公開）と、試作のカメラの控えで、試作の重ね合わせの台本の提灯の置き方の写しと比べた（実測）。提灯のある 707 コマを含む 870 コマすべてで、遠い・近い・映り込みの 3 枚の差は最大 8.3e-6（255 段階で 0.002）。差は、絵を 16 ビットの PNG に写したときの丸め（最大 7.6e-6）だけ。
- 分身（`phantoms`）: CI では、炎の色の分身の足し方と分身の映り込みが試作の式と float32 の値まで同じこと、一覧の描く時間の外のコマと `near` の読み方と確かめ、奥の分身は人物に隠れ手前の分身は人物の上に光ること、描く時間の外のコマでは何も足さないこと、spec の既定と確かめを、合成の小さな要素で確かめた。
  - 2026-11-17 に、リポジトリ外の 2 作目の VRM のダンスの演出版の要素（分身 4 体と、その映り込み。218 コマ）と、試作の手前か奥かの控えを入力にして、試作の重ね合わせの台本の式の写し（分身の足し方と、映り込みの分身の項）と比べた（実測）。218 コマすべてで、奥の分身・手前の分身・分身の映り込みの画が float32 の値まで同じ。
- 別の世界への切り替え（`world`）・衝撃（`impact`）・灯りのキー: CI では、別の世界の背景と衝撃が試作の式と float32 の値まで同じこと、焼け抜けが `fx.burn` の式そのもので踊り手の近くから先に焼けること、部屋の無いコマ（切り替える前は黒）、描く時間の外のコマ（顔の範囲の無いコマ、陰影の無いコマを止める）、灯りの色と強さのキー、spec の確かめと既定を、合成の小さな要素で確かめた。
  - 2026-11-17 に、リポジトリ外の 2 作目の VRM のダンスの演出版の要素（870 コマの部屋・人物・足もとの円・床の光のたまり）と、試作の切り替えの進み（コマごとのキー）で、試作の重ね合わせの台本の式の写しと比べた（実測）。部屋の項（ぼかし・灯り・足もとの影）は両方に同じ値を渡し、切り替えの所だけを比べた。
    - 部屋のままの 616 コマと、別の世界の 233 コマ（どれも部屋を描かなくなった後のコマ）は、背景が float32 の値まで同じ。
    - 衝撃: 試作の強さ（強さ 0.3 以上の 3 つの打点から、8 コマで 0 へ）のある 24 コマすべてで、float32 の値まで同じ。
    - 灯りのキー: 光と陰の色（切り替わりの進みで混ぜ、光に灯りの明滅を掛けた値）をコマごとの色のキーにした人物の染めは、870 コマすべてで float32 の値まで同じ。縁の光は最大 1.2e-7（掛ける順の違いの丸め）。にじみのしきい値と強さのキーの値も 870 コマすべてで同じ（にじみの式の違いは上のとおり）。
    - 焼け抜けの 21 コマは、`fx.burn` の場（むら + 踊り手からの距離。`bias` 0.65・縁は既定）を使うので、試作の独自の場とは模様が違う（設計どおり）。切り替わった画素の割合は、試作が進み 0.72 で全部になるのに対し、`fx.burn` は 0.96 まで掛かる（同じ進みのキーなら焼け方がゆっくり。合わせるなら `mix` のキーで早める）。
- 効果（`effects`）と効果の映り込み（`reflection.fx`）: CI では、効果の足し方が試作の式と float32 の値まで同じこと、近い小さな絵の後に足し人物の所は変えないこと、描く時間の外のコマは足さないこと、映り込みは人物の次に足すこと、要素の無い一覧を止めること、spec の既定と確かめを、合成の小さな要素で確かめた。
  - 2026-11-17 に、リポジトリ外の 2 作目の VRM のダンスの演出版の要素（870 コマの `fx` と `rfx`）と、試作の映り込みの強さ（切り替わりの進みで 0.5 → 1）のコマごとのキーで、試作の重ね合わせの台本の式の写しと比べた（実測）。870 コマすべてで、効果を足した画と効果の映り込みの項が float32 の値まで同じ。
- 手前の板（`cards`）と柱が横切るつなぎ（`wipes`）: CI では、板の置き方と写し方・揺れ・柱の作り方と入れ替えが試作の式と同じ値になること、板はいちばん手前で出す時間の外には無いこと、つなぎの間だけ相手の画と入れ替わること、相手の要素の足りない一覧と重なったつなぎを止めること、spec の確かめを、合成の小さな要素で確かめた。
  - 2026-11-17 に、リポジトリ外の 2 作目の VRM のダンスの 2D の再現版の、制作のカメラの控え（906 コマとつなぎの相手の 18 コマ、板の基準のカメラ）と、試作が緑の背景の絵から切り抜いた板と柱の絵（16 ビットの PNG に写した。非公開）で、試作の重ね合わせの台本の板と柱の式の写しと比べた（実測）。板の組のショットの 361 コマ（板が画面に入る 189 コマ）で、板を重ねた画の差は最大 1.3e-6（絵を 16 ビットに写した丸めと、倍率を掛ける順の違い）。つなぎの 18 コマすべてで、柱の位置と入れ替えた画が float32 の値まで同じ。

## 完成コマに仕上げを掛ける（`mv dance finish`）

model3d が描き終えたコマ（`render.stage`・`render.title` などが書くコマの一覧。[model3d](model3d.md)）に、仕上げ（閃光・暗転・周辺の減光などの look）を掛けて、1 本の動画にする。3 作目の VRM のダンスの演出版で、描いたコマのフォルダに閃光・暗転・周辺の落ち込みを重ねた手順の「口」を、今ある仕上げの部品を呼ぶ形で足した（試作の仕上げの計算そのものは持ち帰っていない）。

```json
{
  "schema_version": "dance-finish/0.1",
  "frames": "frames.json",
  "lights": "lights.json",
  "look": {"vignette": {"amount": 0.33, "start": 0.5, "power": 2.0}},
  "audio": {"path": "song.wav", "offset_s": 0.0},
  "output": {"crf": 18, "frames": true}
}
```

- `frames`（必須）: 完成コマの一覧（model3d の `model3d-frames/0.1`）。T は抜けなく続き（`missing` が空）、ファイルは一覧の sha256 と同じこと（描いた後に変わったコマ・無いコマは止める）。
  - 透けた画素（アルファが最大より小さい）のあるコマは止める（仕上げは RGB の動画にするので、そのまま読むと透けた所が黙って不透明な色になる。`render.stage` の透けた背景など。先に土台へ重ねてから掛ける）。アルファがあっても全部不透明なら、アルファを除いて読む。
- `lights`: 光のトラック（`model3d-light-track/0.1`）。コマ T の `flash`（閃光の強さ。0 以上）・`flash_color`（閃光の色。0〜1 の 3 つの並び）・`fade`（暗転で掛ける割合。0 以上）を掛ける。描くどのコマにも値が要り、fps はコマの一覧と同じにする。省くと閃光も暗転も無し。
  - model3d の `plan.lights`（光の段取り表から、コマごとの光の値を作る工程。docs/model3d.md の「光の台本」）が書く。手で書くときは次の形（ほかの値と欄は読まない）:
    ```json
    {"schema_version": "model3d-light-track/0.1", "fps": 30,
     "frames": [{"T": 1, "values": {"flash": 0.0, "flash_color": [1.0, 1.0, 1.0], "fade": 1.0}},
                {"T": 2, "values": {"flash": 0.8, "flash_color": [1.0, 0.9, 0.8], "fade": 1.0}}]}
    ```
- `look`: fx と同じ look（周辺の減光・粒・色の調子。`docs/fx.md`）。
- `audio`・`output`: `mv dance passes` と同じ（T = 1 が音の `offset_s` 秒）。
- パスは spec のあるフォルダからの相対パス（外へは出られない）。コマの一覧の `directory` は、一覧に書いたまま。
- **1 コマの仕上げ**: `mv dance passes` の仕上げ（`passes_layers.finish_frame`）をそのまま呼ぶ。閃光は `fx.fire.screen`（`flash_color` × 255 × `flash` をスクリーンで足す）、暗転は `fade` の掛け算、そのあと look。表示の値（sRGB に符号化した 0〜1）で計算する。
- 書き出しは BT.709 の印つきの H.264 と AAC（`write_video`）と、技術検査。run の形と版の名前は `mv dance render` と同じ（`mv dance accept` が使える）。manifest の `finish` に、閃光と暗転のあるコマの数。同じ入力（spec・一覧・光のトラック・音の sha256、dance と fx の指紋）なら再利用する。

**確かめたこと**:
- CI では、光の値から仕上げの値への写し方、1 コマの仕上げ（`finish_frame` と同じ画になる・閃光で明るく・暗転で暗く・周辺の減光）、コマの一覧と光のトラックの確かめ（版・抜け・重なり・とび・無いファイル・変わったファイル・足りない値・fps の違い）、透けたコマを止めることと不透明なアルファの読み方、run の受け渡しと再利用、CLI を、合成の小さなコマで確かめた。
- 2026-11-18 に、3 作目の VRM のダンスの演出版の描いたコマ（909 コマ・1080×1920。リポジトリ外）に、`plan.lights` で作った光のトラック（試作の光の関数とビットまで同じ）で掛け、試作の仕上げたコマと比べた（実測）。技術検査は通り、909 コマを約 9 分で仕上げた。描いたコマはどれも RGB の 8 ビットで、透けの確かめで止まるコマは無く、読んだ値も確かめを足す前と同じだった。
  - 試作の閃光（明るさを掛けて上げ、少しだけ足す）・周辺の落ち込み（角で 0.28 落ちる smoothstep）・丸め（四捨五入）は持ち帰っていないので、差が出る（設計どおり）。周辺の減光は look の vignette で近い値（`amount` 0.331・`start` 0.495・`power` 2。角で同じ 0.72 倍）にした。
  - 閃光のあるコマ（強さ 0.003 より上の 189 コマ）: 差の平均 8.3/255（いちばん大きいコマで 43.1）、最大 178/255。スクリーンは明るい所を伸ばしにくく、暗い所を持ち上げるため、閃光の当たり方が違う。
  - 暗転のコマ（10 コマ）: 差の平均 1.1/255、最大 15/255。
  - どちらも無いコマ（710 コマ）: 差の平均 2.7/255（符号つき +2.5。周辺の減光の落ち方が試作より緩い）、最大 21/255。

## run

形式・ハードウェアの符号化・区間の並列（`--jobs`）・使い回し（`--reuse-shots`）と、look の LUT などの色の仕上げは、fx と共通の
[追加の選択](fx-options.md)。書かなければ従来と同じ。

```
<out>/                          既定は <spec のディレクトリ>/dance_runs/
├── <UTC run_id>/               spec.json manifest.json render.log dance.mp4 timeline.json
├── index.json                  key → run_id（成功した run だけ）
├── acceptance.jsonl            人間の判定（追記のみ）
└── stills-<key8>.png
```

run の形・manifest・キャッシュ・`technical_pass`・`accept` は fx と同じ（`docs/fx.md` の「run と再現性」）。キャッシュ key は正規化 spec・全素材の sha256（`beats` のファイルも含む）・エンジン指紋（dance と fx の全ファイル）・区間・出力寸法・ライブラリ版から作る。

**timeline.json**（`dance-timeline/0.2`。0.1 の spec からは `dance-timeline/0.1`）は、描いた区間（`interval`）、字の出入りと実際の箱（`box_px`・正規化した `box`）、clip の区間、切れ目（`seams`）、フラッシュの時刻、`ui_regions` の記録。描画の入力ではなく、`mv gate check` に渡すためのもの。0.2 は次を足す:

- `beats`: `{"beats": […], "downbeats": […]}`（spec にあれば）。
- `layers`: `[{name, z, exclusive, sung, follow_camera}]`。
- `lyrics[]`: `sung`・`reveal`・`exclusive`・`words`（`[{text, t, row, box}]`）。`fade_in_s`・`fade_out_s` は enter・exit を含めた出入りの長さ。
- `lyric_fade`: `"inside"`。行は `end` の直前まで見え、`fade_out_s` は `end` の前で終わる（`mv gate check` の字の重なりはこれを読んで `[start, end]` で数える。無い timeline は `after` = `[start, end + fade_out_s]`）。
- `clips[]`: `kind`（video/image）・`transition_in`・`beat_exempt`。
- `seam_info`: `[{t, from, to, kind: cut|blend|dissolve, beat_exempt, align}]`（from・to は clip の番号。align は次の clip の `align`）。
- `frames`: 描画区間の毎フレームの記録。`frames_fields` で列名を宣言した配列の配列。列は t・clip・source_frame・blend・zoom・cx・cy・rotate・shake_x・shake_y・blur で、fit を使うときは配置行列（元→画面、カメラの前の 2×3）p_a・p_b・p_tx・p_c・p_d・p_ty も。
- `analysis`: クリップごとの `{path, sha256, p90_height, median_cx, ground, file}`。
- `camera_seams`: seams の設定（pre_s・post_s・zoom・rotate・pivot・blur）。`accents`: 解決した時刻と設定。
- `flash_info`: `[{t, strength, decay_s, mode, beat_exempt, align}]`。
- `audio`: `{fit, end_s}`。
- `finished`: 仕上げの記録 `{hooks: {path, sha256}}` か null。

## コマンド

| コマンド | 内容 |
|---|---|
| `mv dance demo DIR [--width 540 --height 960 --duration 6 --fps 24] [--schema 0.3\|0.2\|0.1]` | 合成素材と spec.json を作る |
| `mv dance render SPEC [--start S] [--duration D] [--out DIR] [--scale 1.0] [--force] [--quiet] [--hooks FILE]` | dance.mp4 と timeline.json を run として出す。約 5% ごとに stderr へ進み具合（コマ数・経過時間・残りの見込み）を出す（`--quiet` で消す） |
| `mv dance plan SPEC` | 解決した時刻の一覧（clips・retime・replace_frames・つなぎ・accents・seams・フラッシュ・歌詞）を表で出す。判定はしない |
| `mv dance stills SPEC --times T… [--out DIR] [--scale 1.0] [--guides [all]] [--layers] [--hooks FILE]` | 指定時刻を 4 列に並べた静止画シート。`--guides` はその時刻に見えている行の箱（層名つき）と UI 枠、fit の地面の線、seams の pivot を重ねる。`--guides all` は全行の箱 |
| `mv dance passes SPEC [--out DIR] [--force] [--quiet]` | 要素別の描画（model3d の `render.passes`）を重ねて dance.mp4 を run として出す（上の「要素別の描画を重ねる」） |
| `mv dance finish SPEC [--out DIR] [--force] [--quiet]` | 描き終えたコマ（model3d のコマの一覧）に、光のトラックの閃光・暗転と look を掛けて dance.mp4 を run として出す（上の「完成コマに仕上げを掛ける」） |
| `mv dance accept RUN_DIR --decision accepted\|rejected\|hold --by NAME [--note TEXT]` | 人間の判定を追記する |

## 限界

- 緑抜きは 1 色のクロマキーだけ。髪の細い毛や半透明の布は `tolerance`・`softness` で調整する。縁の質は素材次第。アニメ調の生成動画 1 本では `tolerance` 0.22・`softness` 0.12・`spill` 1.0・`choke_px` 1.0・`feather_px` 1.0 で、抜き出したコマを見た範囲では使えた。実写は確かめていない。
- `mv dance render` には、人物の明るさや色をステージの光に合わせる処理は無い（人物が浮いて見えることがある）。3D の要素別の描画を重ねる `mv dance passes` には、陰影の要素で灯りの色に染める `figure` がある。
- 3D の要素別の描画を重ねる `mv dance passes` の 3D ならではの部品（映り込み・分身・小さな絵・別の世界への切り替え・衝撃・効果・手前の板・柱が横切るつなぎ）は、部品ごとに試作の式と比べた（上の「確かめたこと」）。[実曲の9秒版](production-checks.md#既存モデルから舞台映像まで)で全部品を重ね、`plan.shots` の `alt` から描いた19コマも使い、基本版と演出版を比較した。過去の試作との全編一致は未確認。`mv workflow check` の `dance-edit` は `dance-shot` 用で、`dance-passes` を受け付けない。焼け抜けの模様は `fx.burn` のもので試作と違う。小さな絵の映り込みの既定の向き（`rotate`）は、試作と同じく左右も入れ替わる（`flip` で左右を保つ）。
- 歌詞は、`wrap` を選ばなければ折り返さない（`row` で明示する）。横書きだけ。
- 動画の読み出しは前方向だけで、戻るときは先頭から数え直す。本番の描画は順に読むので速いが、`stills` で後ろの時刻から描くと遅い。
- 動画のフレームは OpenCV で復号するが、色の読み方は環境で違う。Windows の OpenCV 5.0.0 は色のタグを見ず、いつも BT.601 の行列で RGB に直す（合成の単色動画の実測で、BT.709 の緑 (30, 220, 60) が (44, 248, 64) になる）。Linux の CI の同じ版は (28, 218, 59) と正しく読んだ。どの環境でも同じ色で読めるよう、タグが `bt709` の動画は ffmpeg に行列を指定して読む（Windows の実測で誤差 1 以内。時間は OpenCV の 1.5 倍ほど）。タグが `smpte170m`・`bt470bg` の動画は OpenCV のままで正しい。タグが無い動画は行列を見分けられないので BT.601 として読み、`warnings` に残す。BT.709 で作ったタグなしの動画は色がずれるので、タグを付けてから渡す。色の範囲は `tv`・`pc` ともタグに従う。
- 生成動画は 24 コマの絵を 30fps に水増ししていることがある（5 コマに 1 コマが同じ絵）。`speed` を変えるときは先に重複を除く（ffmpeg の `decimate=cycle=5` など）。

## 実素材確認（2026-11-27）

- **`mv dance plan`・`mv dance stills`**: 歌詞・拍・実音源・緑背景の人物動画・実舞台画像を備えた実プロジェクト（32 秒・30 fps）へ実行。`dance plan` は解決済みのクリップ・拍・歌詞・つなぎ一覧（53 行）を出力し、`dance stills --times 1.5 5.0 16.5 --scale 0.5 --layers` は 3 時刻 × 4 列（合成・舞台・人物マスク・歌詞層）の静止画シートを生成し、クロマキー輪郭と文字配置を目視確認した。
- **`mv dance accept`**: 実ダンス描画 run（`dance.mp4`）へ `accepted` を記録し、`acceptance.jsonl` に出力 MP4 の正確な `video_sha256` が結び付くこと、および `dance.mp4` を 1 バイト改変した複製に対しては終了コード 1 で拒否されることを確認した。
- **`mv dance render`**: 実プロジェクト由来の 6 秒部分描画と、4 秒版の全尺・原寸描画を行い、`dance.mp4`・`timeline.json`・`manifest.json`・`technical_pass: true` を確認した。歌詞付きの通し再生・人の試聴確認が残るため、この時点では `mv dance render` を実験的とした。2026-12-22 に[別編集での全尺描画と試聴](production-checks.md#ダンス編集)を行い、この範囲を実制作検証済みに更新した。

## 動作と衣装とカメラの変更を統合する

`mv dance revisions` は、共通の元データと 2 つの変更を、撮影時刻と部位の組ごとに照合する。
合成素材で確認した実験機能。元ファイルには書き込まない。取り込んだ動作の物理的な妥当性や
絵の採否は判定しない。結果の `accepted` は常に false。終了後は改めて描画前検査を行う。

```sh
uv run --extra fx mv dance revisions edit.json merged
```

計画を置いたフォルダー内に、同じリグと同じ長さの入力を用意する。

```json
{
  "schema_version": "dance-revision-plan/0.1",
  "operation": "merge",
  "fps": [24, 1],
  "base": {"poses":"base/poses.npz","cloth":"base/cloth.npz","camera":"base/cameras.json"},
  "ours": {"poses":"steps/poses.npz","cloth":"steps/cloth.npz","camera":"steps/cameras.json"},
  "theirs": {"poses":"arms/poses.npz","cloth":"arms/cloth.npz","camera":"arms/cameras.json"},
  "parts": {"leg":{"bones":[0]}, "sleeve":{"bones":[1],"vertices":[7]}},
  "dependencies": [{"source":"leg","target":"sleeve","before":2,"after":1}]
}
```

- 各入力には、`poses`（変換行列）、`motion`（関節位置と回転）、`target`（関節位置と
  変換行列）のうち最大 1 つと、必要な `cloth`（疎な頂点変位）や `camera`
  （`model3d-cameras/0.1`）を渡す。前の出力を `"ours":"merged/revision.json"` としてもよい。
  そのときは記録と実ファイルの SHA-256 を照合し、元の変更者に対応する入力ハッシュを引き継ぐ。
  骨順、頂点番号、型、時刻、その他の固定配列が異なるときは統合できない。
- `parts` は重複のない部位。骨は 0 始まりの列番号または配列に入っている名前、
  頂点は `cloth.npz` の `ids` にある番号を使う。ひとつの部位に属する変換と変位は一緒に扱う。
  動作の支持・高さは同じ側の足、握りは同じ側の手に付ける。変換先の付随配列も関節名で対応する。
  余った列は `remaining`、カメラの 1 コマの全設定は `camera` にまとめる。
- `merge` では片側だけの変更、または両側で一致する変更を採用する。同じ時刻の同じ部位を
  両側が別の値に変えた場合は終了コード 1。競合した時刻と部位、3 つの照合値だけを含む
  検査記録とマニフェストを残す。混在した動作ファイルは出力しない。
- `cherry-pick` では計画に `"select":[{"first":2,"last":4,"parts":["sleeve"]}]` のように
  取り込む範囲を追加する。時刻は 1 始まり、両端を含む。選択外は `ours` を保つ。
- `rebase` では各入力に `engine_sha256`（実行系を特定する 64 桁の小文字の照合値）を指定する。
  旧版の基準 `base` と旧版での変更 `ours` の差を、新版で生成済みの基準 `theirs` に移す。
  同じ箇所が変わっていれば競合として止まる。旧版のキャッシュは使わない。
  新版のビルドと基準データの再生成は事前に行う。
- 成功時は、新しい入力一式と `manifest.json`、`revision.json` に元の版、出所、`changed`
  （値の変化）、`affected`（依存先を含む再確認範囲）を残す。後段の差分処理にはこの入力を
  渡し、再利用の可否は各段で改めてハッシュ照合する。

### ある時刻の変更元と参照範囲を調べる

```json
{
  "schema_version":"dance-revision-plan/0.1",
  "operation":"blame",
  "fps":[24,1],
  "revision":"merged/revision.json",
  "select":[{"first":3,"last":3,"parts":["sleeve"]}]
}
```

この計画を別の出力先で実行すると、`blame.json` に指定部位と上流部位の出所、各時刻の
SHA-256 が残る。参照範囲は計画に記載した `dependencies` から逆にたどる。上の例では袖の
時刻 3 が脚の時刻 1〜4 を参照する。単位はコマ。循環する指定は拒否する。依存を省略すると
直接の出所だけが分かる。宣言のない物理結合や、実際にどの変更が画質に寄与したかは推定しない。

[左前腕とカメラを変更した合成試験](evaluations.md#左前腕を-1-秒直しカメラの別の-10-コマを変更した場合) では、
統合後に検査をやり直し、全計算と差分計算の動画を比較した。
