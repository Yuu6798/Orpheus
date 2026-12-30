# Daedalus 1 ページ API・スキーマ完全早見表

**この 1 ページに `spec.json` の全許可キー・標準骨格ボーン一覧・全公開関数シグネチャ・座標規約・キャリブレーション指針を集約しています。** まずここを読んでから書き始めてください（細切れの `python -c` スキーマ調査は不要です）。

**頭を作るとき**: 設定画をレイヤー（前髪・髪の無い頭・横から見た髪・目の部品など）に分けた絵があれば、髪や顔を自分で組み始める前に、`daedalus head KIT/kit.json DIR` を回してください。描かれた線から束・顔・目・角・飾りを読んだ設計書ができ、そこから直せます（[手引き](daedalus-drawn.md)）。斜めの設定画があれば、`kit.json` の `turned` に足すと、頬の丸みもその絵に合わせます。設定画しか無いときは、`daedalus crops` が切り出しと依頼文を書きます。

---

## 1. 座標規約と `spec.json` 完全スキーマ

| 系統 | 3 軸の並び | 前後の符号 | 橋渡し |
|---|---|---|---|
| `Coords` / `Sections` / `Sculpt` / `spec.json` | `(across, forward, row)` | **前が正 (`+forward`)**・左が正・下が正 | `coords.to_xyz(x, fwd, row)` / `coords.from_xyz(xyz)` |
| `daedalus.craft.*` 全体 | `(across, back, row)` | **後ろが正 (`+back = -forward`)**・左が正・下が正 | `Frame(coords, scale=1/K, origin=..., at=...)` |
| 肌の前後 (`depth_fn`) | `depth(x, row) -> back` | `-K * face_sculpt.surface(x / K, row / K)` | `Eye`・`Envelope`・`Fringe` が共通で読む |

### `spec.json` の厳密な許可キー（検証エラー回避）
* **`materials.<name>`**:
  * **許可される `kind`**（4 種のみ）: `"painted"`（既定・トゥーン塗り）, `"skin"`, `"matcap"`（不透明 RGB 球面環境マップ）, `"over"`（前髪の上に透ける眉など）。**※ `blend` キーは存在しない**（透け・光沢を絵と重ねる場合は絵側へ焼き込むか独立 `kind: "matcap"` を使う）。
  * **許可される `group`**（4 種のみ）: `"face"`, `"hair"`, `"body"`, `"legs"`（※ `"eye"` や `"cloth"` は不可！目は `"face"`、服は `"body"`、靴下・靴は `"legs"` にする）。
  * **色ソース（排他・いずれか 1 つ）**: `{"picture": "ctx.picture名"}` または `{"color": "#rrggbb", "marks": [...]}` または `{"texture": "filesキー", "alpha_cutoff": 0.5}`。`picture` 指定時は `color`/`marks`/`texture`/`alpha_cutoff` を同時指定不可。
  * **その他材質キー**: `width_mm`（実寸 mm 輪郭線幅、既定 `1.5`）, `sink_mm`（輪郭線を面より何 mm 奥に置くか、`0..100`、既定 `0`。線が全体の外まわりにだけ残り、重なる束の間には出ない。ビューアーだけに効く）, `ink`（`"#rrggbb"`）, `unlit`（bool）, `shade`（`[r,g,b]` in `[0,1]`）, `band`（`[lo, hi]` 昇順）, `shadow_only`（bool）, `skin`（`{"depth":..,"red":..,"sheen":..,"edge":..}`）, `gloss`（`{"material": matcap の材質名, "how": "screen"|"multiply", "amount": 0..1}`。`look.finish` が要る。ビューアーだけに効く）。
* **`look`**（許可キー 9 種のみ）: `directions`（4 group の `[yaw, pitch]`）, `lights`（`{group: {angle_deg, resolution_m, filter_px, blockers}}`）, `outlines`（`{part_id: {width_mm, ink, sink_mm}}`）, `ink`, `face_blockers`（**`group=="hair"` の部品名のみ**）, `brow_alpha`, `brow_distance_m`, `turn_deg`, `finish`（`"full"` か `follow`・`soft_deg`・`samples`・`smooth`・`coarse_from`・`dusk` の一部。ビューアーだけに効く）。
* **`rig` と標準 52 ボーン名（`humanoid`）**:
  * 胴体 6 本: `Hips`, `Spine`, `Chest`, `UpperChest`, `Neck`, `Head`
  * 四肢各 8 本（`.L` / `.R`）: `Clavicle`, `UpperArm`, `Forearm`, `Hand`, `Thigh`, `Shin`, `Foot`, `Toe`
  * 指各 15 本（`.L` / `.R`）: `Thumb1..3`, `Index1..3`, `Middle1..3`, `Ring1..3`, `Little1..3`
  * 自動補助骨 16 本（`helpers: true` 既定）: `{Forearm|Shin}.{L|R}.{f25|f50|f75|twist}`。`"full"` は 78 本で、`{UpperArm|Thigh}.{L|R}.{f25|f50|f75|t0|t33|t67}`・`Forearm.{L|R}.{t33|t67|t100}`・`{Hand|Foot}.{L|R}.f50`・指の `.f50` が付く。`false` で無し
* **`pose` と `motion`**: `pose` は `"pose"`・`"step"`・`"tour"`（13 の姿勢を順に。`motion` があると、そちらが使われる）。`motion` は `{"file": 登録名, "fps": [n, d]}` か `{"fps": [n, d], "gait": ["stand", "start", "walk", "faster", "run", "slower", "stop"] の並び}`。並びの代わりに `{"order": [...], "travel": bool, "walk": {変える値}}` も書ける。
* **`motions`**: ビューアーだけに足す動き。`[{"label": ボタンの文字, "gait"・"file"・"pose" のどれか 1 つ, "fps": [n, d]}, …]`。書いた順にボタンが並ぶ（`fps` は `pose` とは書けない）。`motion` にも `label` を書ける。
  * `rig.bindings`（ワイルドカード可、例 `"horn.*": "Head"`）と `frame.part(..., shares=...)` は**同じ部品名で両方指定不可**（ワイルドカードに当たるだけなら `shares` を使う）。`rig.crown_row`（頭頂行）と `rig.joints`（`{"JointName": [across, forward, row]}` 全身シート画素）で関節位置を上書き可能。
  * **`Piece.line` / `Frame.part`**: `Piece(..., line=per_point_1d_or_scalar)` は頂点数 `len(piece.points)` と同長の 1D 配列またはスカラーを受け取り、`Frame.part` が自動で分割頂点へ転写する。
  * **`Cloth` の `paint(t)` に渡る `t`（`texels` 辞書）のキー**: `t["p"]` `(h,w,3)` craft 座標、`t["n"]` `(h,w,3)` 法線、`t["u"]`・`t["v"]` `(h,w)` 展開 UV `[0..1]`、`t["s"]` `(h,w)` 横方向実長。`cloth.form(t, dark)` や `cloth.lengths(t, middle)` にそのまま渡せる。
* **`recipe`**: `"build.py"` に `def assemble(ctx): ctx.picture("k", rgb); yield frame.part(piece, "id", "mat", shares=...)`。`ctx` の属性は `ctx.coords`, `ctx.skeleton`, `ctx.spec`, `ctx.design.file("key") -> Path`, `ctx.section("name")`, `ctx.picture("k", rgb)`。`ctx.picture` で渡した絵は必ず 1 つ以上の `materials` で参照すること。
* **CLI・落とし穴早見（`inspect` 調査不要）**:
  * CLI: `daedalus head kit.json design`（レイヤーに分けた絵から頭の設計書を書く）、`daedalus build spec.json out`（`model.glb`・`viewer.html`・`model.npz` と、`views` の名前の `out/front.png` などを一括出力）、`daedalus verify out --spec spec.json`。
  * `Frame(ctx.coords, scale=1.0/K)` の `.part(piece, id, mat, shares=None)` は `Piece` を直接変換。
  * **`forms.Sleeve(rows)`**: `slv(ang_deg, d, side=1)` の第 2 引数 `d` は**行番号ではなく実弧長 `[0..slv.length]`**！`ang = np.linspace(-180, 180, cols, endpoint=False)` を使い `Cloth.add(..., ring=True)`、右袖（`side=-1`）は列反転 `grid[:, ::-1]` で外向き法線＆シーム隙間ゼロにする。
  * **`Fringe.from_hair_mask` の `flank`/`frame`/`tress`**: `FrontLock` へ渡す `lift` は **`tresses.sunk(sp["lift"], 24.0, 10.0)`** で根元を頭頂ドーム内へ沈めると、こめかみ上部に根元コブが一切出ない。

```json
{
  "schema_version": "daedalus-spec/0.1",
  "coords": {"px_to_m": 0.002, "floor_row": 950},
  "sections": {"head_base": [[100, 42, 40, -38], [200, 34, 42, -32]]},
  "materials": {
    "face": {"picture": "face", "kind": "skin", "group": "face", "width_mm": 0.42, "ink": "#60241e", "skin": {"depth": 0.72, "red": 0.85, "sheen": 0.16, "edge": 0.60}},
    "brow": {"color": "#a49ea8", "kind": "over", "group": "face", "width_mm": 0.0},
    "hair": {"picture": "hair", "group": "hair", "width_mm": 0.36, "ink": "#766472", "shade": [0.87, 0.835, 0.86], "band": [0.28, 0.42], "shadow_only": true},
    "horn": {"picture": "horn", "group": "hair", "width_mm": 0.36, "ink": "#18141a", "unlit": true},
    "cloth": {"picture": "cloth", "group": "body", "width_mm": 0.65, "ink": "#221e28", "shade": [0.76, 0.73, 0.81], "band": [0.28, 0.40], "shadow_only": true},
    "boot": {"picture": "boot", "group": "legs", "width_mm": 0.45, "ink": "#0e0c12", "unlit": true}
  },
  "look": {
    "ink": "#2a202c",
    "directions": {"face": [-10, 22], "hair": [-18, 42], "body": [-16, 38], "legs": [-16, 38]},
    "lights": {"face": {"angle_deg": 6.5}, "hair": {"angle_deg": 1.8}, "body": {"angle_deg": 4.0}, "legs": {"angle_deg": 4.0}},
    "face_blockers": ["hair.front", "horn.L", "horn.R"],
    "brow_alpha": 0.46,
    "brow_distance_m": 0.078
  },
  "rig": {"crown_row": 80, "bindings": {"head": "Head", "hair.*": "Head", "horn.*": "Head"}},
  "views": {
    "front": {"size": [1024, 1024], "origin": [512, 30], "scale": 1.0},
    "portrait": {"size": [1024, 1024], "origin": [512, -120], "scale": 2.8}
  },
  "files": {"mask_front_hair": "inputs/layers/mask_front_hair.png"},
  "recipe": "build.py"
}
```

---

## 2. 一括計測・画像比較（`daedalus.craft.reading`）

```python
ortho_sections(front, left, back=None, *, rows=48, threshold=128, bg_tol=18.0, front_axis=None, left_axis=None)
# -> {"bounds": {top, bottom, height, front_axis, left_axis}, "sections": [[row,hw,front,back,cheek,cx],...]（tables.Sections へそのまま。前が正。cheek は輪郭からは分からないので front と同じ値で始まる）,
#     "craft_outline": [[row,hw,front_back,rear_back,2,2],...]（shell.Outline へそのまま。後ろが正。中心のずれの列は無い）, "back_half_widths": ...}
mask_contour(mask, *, max_points=96, threshold=128, bg_tol=18.0)
# -> {"bounds", "area", "centroid", "upper_edge", "lower_edge", "left_edge", "right_edge", "components": [{"bounds","area","centroid"},...]}
mask_spine(mask, *, samples=12, axis="auto", threshold=128, bg_tol=18.0) -> [[x, y, half_width], ...]
ortho_spine(front_mask, side_mask, front_axis, side_axis, *, samples=12, threshold=128) -> (spine_3d_base_to_tip, radii_rx_rback)
Drawing(view, axis, rows)                        # .read(pts) / .place(pts) / .camera(box, zoom, frame) / .off
silhouette_diff(truth, render, box=None, *, side="left", step=12, threshold=128) -> (report_dict, board_img)
```

---

## 3. 頭部・曲面ロフト・SDF（`daedalus.geometry.*` / `tables.Sections`）

```python
# Sections の列順: [row, half_width, forward_front, forward_back]（任意で5列目に頬の奥行き cheek、6列目に中心シフト cx。cx だけ要るときも cheek を書き、平らでなければ front と同じ値にする）
# Sculpt の bumps / ridges 辞書形式（python -c 調査不要）:
#   bumps  = [{"at": [across, row], "radii": [rx, ry], "offset_px": dz, "mirror": True}]
#   ridges = [{"profile": [[row, dz], ...], "width_px": w_or_table, "center_px": 0.0}]
Sculpt(base, *, power=2, mid_shift_px=0, mid_px=None, jaw=None, bumps=(), ridges=())
#   .surface(x, row) / .ring(row, angle) / .midline(row) / .oblique_extent(row, yaw_deg=45.0, *, side=1)
#   .solve_mid_px(rows, target_extent, yaw_deg=45.0, *, side=1, margin_px=0.45) -> [[row, mid_px], ...]
front_uv(part, coords, box, rear_uv=None)
loft(part_id, coords, table, *, rows=24, sides=32, thickness_px=0, caps=None, line=1.0,
     uv_layout="split", cosine_rows=False, focus_rows=None, focus_front_deg=None)
surface(part_id, points, *, wrap=True, thickness=0, caps=False, line=1.0, uv_layout="split", apex=None, flip=False)
surface_nets(part_id, field, bounds, step, *, line=1.0)
```

---

## 4. 髪（`craft.shell`・`tresses`・`locks`・`hairpaint`）

```python
Outline(rows)                                    # (row, hw, front_back, rear_back, front_pow, rear_pow)
Shell.from_outline(centre, outline, low=-70, reach=(20, 420))  # reach = 中心から面を探す距離（画素）。頭の半径が 420 を超える大きな絵では広げる
#   .around(deg, row) / .front(x, row) / .side(t, row, side) / .normal(p) / .snap(p) / .top(x, t)
Curtain(rows, power=0.88, wrap=60.0)             # (row, hw, front_back, rear_back); .point(deg, row)
# 重要: 頭より下へ垂れる長髪を Curtain で作るときは Lock(..., snap=0.0, normal=out) を必ず指定する!
Envelope(depth, box, within=None)
Fringe(shell, width_fn, rows_pair, *, face=None, ease=None, share=0.93, turn=2.6)  # 広めの外ハネウルフ髪は turn=0.65 を渡す
#   .edge(points, n, until=None) -> (edge_3d, own_share) | .toward(amount, gap=9.0)
#   .from_hair_mask(mask, to_craft, crown_xy, face_hw, *, eye_row, jaw_row, mid_locks=5, flank_layers=4, toward=0.68)
#     -> to_craft に None を渡すと（省略は不可）、マスクの顔開口部幅と中央前髪長から自動実寸キャリブレーション!
#        【非対称アーチ前髪＋斜めこめかみ前髪＋実測サイス外ハネ頬羽根(ウルフ)＋頬内巻きフック＋頬膨らみ無しの垂れ前髪束】を一括生成!
#     -> 分け目・こめかみ・外ハネの数と幅は、1 体の髪型の割合が式に入っている。違う髪型は、束の左右の縁を読んで .edge へ渡す
#     -> 返却 dict キー: name, tier("base"|"mid"|"accent"|"flank"|"frame"|"tress"), side(-1|0|1), left, right, lift, toward, lean, part, skin
#   .window_locks(window_xy, crown_xy, *, base_locks=5, mid_locks=5, accent_locks=3, overlap=0.32, toward=0.65)
#   .flank_wings(face_hw, ear_row, jaw_row, *, crown_row=None, layers=3, flare_px=None, side=None, toward=0.35, frame_cheek=True)
#   .solve_eye_clearance(locks_edges, eye_points, yaw_deg=42.0, *, min_gap_px=2.0, gap=9.0) -> {occluded, max_overlap_px, required_pull_back_px, recommended_toward}
#     -> 渡すのは前髪だけ。奥の目より外側の横髪も「重なり」に数える
crescent(left, right, start=0.80, power=1.3, lean=0.0) | parting(shell, start, goal, leave) | flow(*pieces, n=90)
sides(centre, width, normal) | strand(name, path, width, *, shell=None, normal=None) | cap(shell, crown_row, hairline_fn, inset=8.0)  # hairline_fn(角度の配列 0..180) -> 行の配列
FrontLock(name, left, right, depth_fn, *, free=None, face=None, paint=..., lift=0.0, **opts)
Lock(name, left, right, *, paint=None, lift=0.0, snap=1.0, normal=None, seed=0, **opts) | Shingle(name, left, right, *, tilt=0.0, **opts)
add_split_ends(lock, *, count=2, seed=None, width=None, spread=None, ink=0.72)  # 主束/外ハネ束へ選択的に繊細毛先を追加 -> [lock, *children]!
pile(locks, base, shell, gap=0.3, skip=60.0, soft=45.0)                         # 重なる束の干渉を自動解消
picture, groups = dress(settle(locks, shell), width=4096, fill=bg_rgb, lining=back_rgb, inner=("front", "back"), inside=(0.90, 0.87, 0.90), inset=0.0)
#   inset = 束の内側に使う絵から、両縁の何割を外すか。縁に線を描いた束は 0.3 前後にすると、内側に太い線が出ない
silky_pale(row_crown, row_eye, row_chin, *, role="bangs"|"side"|"back"|"inner") # 白銀髪の見本。帯の濃さと色は 1 体の絵から読んだ値。ほかの髪では、自分で読んだ値を Pale(band=…, line=…, …) に渡す
Dark(rows=((row, line, dark, mid, light), ...), sheen=(c1, c2, c3))
Pale(line=rgb, shade=rgb, grey=rgb, white=rgb, band=((row, share), ...), teeth=18.0)
# Pale 向け Lock **opts: folds, lines, hairs, gloss, fine, edge, rim, teeth, base, grade, under, dark, skin(先端肌透け0..1), part(分け目艶bool)
# 注意: silky_pale を使うときは lines/hairs/edge や line/shade/grey を薄く上書きしない（綿毛ノイズ・輪郭ぼけ防止）。
# silky_pale の色と段、paint_jewel_eye の既定の色は、それぞれ 1 枚の絵で合わせた値。別の髪や目では、設定画から読んだ色を渡す。
```

---

## 5. 目・顔・耳・服・マスク立体化・角・飾り・塗り・重み

```python
# eyes.py — 切り抜き層マスク（サイズ違い）には必ず fit_masks、同一キャンバス時のみ from_masks!
fit_masks(lash_mask, white_mask, iris_mask, sclera_rect, *, brow_mask=None, brow_gap_h=0.50, face_half_width=None, outer_wing_share=0.85, inner_side="left", preserve_aspect=True, samples=9)
#   戻り値: under, over, opening, shut, crease(二重線), lower_lash(下まつ毛), lower_hairs(下まつ毛細毛6本), spikes(内側上トゲ4本),
#          brow(低め整った眉中心線), brow_widths(眉の太さの配列。マスクの太さの 0.65 倍の全幅なので、ribbon へはそのまま、lids.brow・lids.carry へは半分にして渡す), core, iris_centre, iris_radii, visible_top, visible_bottom, eye_box, scale, metrics
from_masks(lash_mask, white_mask, iris_mask, to_table, *, face_half_width=None, samples=9)  # 3枚が完全同一サイズの時のみ
Eye(depth, side, *, under, over, opening=None, shut=None, scale=1.0)  # .lashes() / .lid(span, uv_at=...) / .plate(core) / .below(field)
paint_jewel_eye(eye, spec, *, stops=[(0.0, dark_rgb), ..., (1.0, light_rgb)], pupil=rgb, ring_color=rgb, glow_color=rgb, glint_color=rgb, density=10) -> rgb
paint_anime_face(field, *, blush=rgb, nose_row=r, mouth_row=r, mouth_hw=hw, eye_spec=spec, lip_color=rgb, nose_shadow=None, front_mask=mask) -> rgb
lash_tile(base=(17,8,10), inner=(124,26,24), outer=(92,12,16), gleam=(96,70,82), size=256) -> rgb
Iris(field, centre, radii)  # .rows() / .glow() / .halo() / .pupil() / .ring() / .rim() / .shade() / .light() / .put(density)
ribbon(depth, side, points, width, *, rise=0.45, base=0.12)

# forms.py
Rings(rows, warp=None, *, dip=1.6)  # rows=[(hw, front_back, rear_back, widest_back, front_pow, rear_pow, front_row, side_row, back_row)] | .grid(cols, rows_n, s0=0, s1=None)
seam(surface, pts) | strip(surface, inner, outer, lift, columns=260, rows=7, *, scallop=0.0, period=6.4, puff=0.5)
pleats(valleys, half=1.55) -> (ang, valley, pos, face_id)  # 例: valleys=np.linspace(-180,180,17)[:-1]; lift=pleat_lift(val, pos, t_v, deep=6.4, crown=1.5); grid=rings(ang[None], s[:,None], lift)
pleat_lift(valley, position, amount, deep=6.4, crown=1.5)
Sleeve(rows, tilt=(0, 0.62), slack=None)  # rows=[(out_x, out_row, in_x, in_row, mid_back, half_back)]; __call__(ang, d, side=1, lift=0) / .cuff(ang, k, length, side=1)
frill(edge_fn, k, w, hang, length, waves, *, deep=3.5, sideways=1.95, drop=3.0, rise=1.4)  # edge_fn(u_in_0_1) -> (x, back, row)
Under(points, view="front") | flank(grid) | ear(outline, hole, skin, box, *, side=1, turn=30.0)
Hand(wrist, axes, palm, fingers, thumb)          # surface_nets("hand", hand_field, bounds, step)
relief_patch(mask, box, surface_fn, *, thick=1.8, lift=0.6, bevel=0.35, step=2.0, view="front")

# relief.py — 測った点をちょうど通る、局所の起伏
Relief([(across, row), ...], move, size, *, hold=(), mirror=False)  # size = 数 1 つ | (横, 縦) | 点ごとの組。soft(across, row) -> 動く量

# fitting.py — 組み上がった面を測って、着ける物を合わせる。点は (横, 前後, 行)。向き 0 = 正面、90 = キャラの左
dense(points, faces, step=1.5) -> 面の上の点
Reach(点 | [点, ...], centre=(横, 前後), *, step=2.0, turn=2.0)      # reach(angle, row) = 軸からの遠さ | .at(angle, out, row) | .polar(p) | .covers(angle, row) | .above(p) | .outward(p)
Sight(点 | [点, ...], way, *, step=2.0)                             # way = (0, -1) 正面から / (1, 0) 左から。.above(p) = どれだけ手前か | .outward(p)
Band(reach, rows, *, gap=1.5, deep=0.0, smooth=4.0, step=2.0)      # rows = 正面から 1 周した行（90 以上）。.at(angle, drop=0, lift=0) | .angle(way) | .place(angle) | .length
clear(points, reach | sight, gap=1.5, soft=4.0, *, sections=False) -> points   # 埋もれた分だけ出し、深い順を残す。髪の束や重なる布に使う
stand_off(points, sight, gap=0.0, share=0.02, most=inf) -> 手前へ出す量   # 花や耳飾りなど、形を変えない物に使う。share = 隠れてよい割合。most より手前を通る物は数えない。見える側の点だけを渡す

# cloth.py
Cloth(width=4096, density=5.0, fill=rgb)         # .add(name, grid, paint_fn, *, ring=False, thick=1.0, rims=(), lining=False, keep=None) -> (pic, outside, inside) = .finish()
lengths(texels, middle=0.5) -> (s, d) | Folds(texels, density, wrap=False) | crumple(s, t, seed, amount=1.3, grain=5.0) -> (cs, cd)
florets(s, t, cell, radius, seed, petals=5, share=1.0) -> (best, rad, vein, z)
blooms(s, t, cell, radius, seed, petals=8, share=1.0, fat=1.0) -> (best, rad, rib, z)            # 着物の織り花柄に最適
lilies(s, t, cell, radius, seed, petals=9, share=1.0, slim=1.0, curl=0.5, bare=0.30) -> (leaf, thread, rad, z)  # 彼岸花・細い反り花弁＋雄しべ点!
lace_edge(colour, texels, width, inside, ground, line, edge, ring, hole, step=3.2) -> rgb
lace_web(s, t, cell, seed, *, bands=None, band_floor=(0.35, 0.55), core_radius=0.22, petals=6, web_width=0.9, dense=0.65) -> (core, web, both)

# trims.py — 装甲角は ortho_spine + plated_cone(drop=0.18, notch=0.16, cusp=0.14, rivets=6) + plate_tile（鋲は銀 matcap に分離!）
Trims()                                          # .tile(key, img) / .add(name, piece, tile=None) / .finish(width=2048) -> (pic, named)
plated_cone(spine, radii, plates, *, drop=0.14, lip=0.12, notch=0.0, cusp=0.0, lobes=4, tuck=0.72, taper_tip=True, rivets=0, rivet_radius=0.11, sides=28, rows=9) -> (plates_list, rivets_list)
plate_tile(base=(25,22,27), dark=(7,6,9), rim=(226,220,230), *, sheen=(130,122,134), groove=0.915, rim_at=0.974, shape=(240,512), seed=0) -> rgb
rimmed_petal_tile(length, width, outline, *, stops, inner_rim=(226,146,62), outer_rim=(255,246,226), rim_width=1.15, fold_color=(128,0,10), sheen_color=None, darken=1.0, size=512) -> rgb
tube(path, radius, sides=10, *, closed=False, normal=None, tip=0.0) | rope(閉じた path, radius, strand, period, *, strands=2) -> [Piece, ...]
turned(start, axis, profile, sides=20, *, wall=False) | ball(centre, frame, (r0, r1, r2)) | drum(centre, frame, (r0, r1, r2))  # frame は 3 本の向き、r0..r2 はその向きの半径
petal(length, width, outline, *, lean=0.0, ...) | place(piece, centre, azimuth, elevation, turn) | untangle([(centre, facing(azimuth, elevation), [petal, ...]), ...])  # 手前の花から並べる。花びらはその場で動き、答えは動いた量
tassel(top, down, front, length, narrow, wide, seed, *, strands=22, kinds=5) -> [(Piece, 糸の絵の番号), ...] | strand_tile(seed, stops, shade, line, edge) | cord_tile(length, radius, 4 色, line)

# pen.py, tint.py, weights.py, pieces.py
Field.over(box, density, bg_rgb) | Field.on(grid, cell, bg_rgb) | OnView(texels, view="front") | Pen(pic) | Stamp(draw_fn, box) | blend(a,b,k) | ramp(v,stops) | cover(edge, width=0.20)
matcap(stops, tilt=-0.25, spot=None, rim=None) | metal(dark, mid, light, hi) | leather(base, dark, hi, *, arc=(0.47,0.24,1.4), band_strength=0.72) | sheer(centre, edge, *, power=2.2, rim=0.92)
warmth(grid, normals, covers(locks), inside=mask, folds=0.08, ways=directions(n, axis, half_deg)) -> stain(rgb, spread(warm, rgb.shape[:2]), factor) | hollow(...) | deepen(...)
rig = weights.Rig.of(ctx.skeleton)               # weights.by_row({"Spine":(r_lo,r_hi),...}, rows) -> rig.shares(frame.metres(pts), vals)。m で渡すのは shares だけ。下の関数はシート画素
copy_facing(...) | sections(...) | rigid(...) | relax(...) | join(pieces) | volume(points, faces)
```

### ブロックと台帳（`ctx.block`・`daedalus look`）

```python
block = ctx.block(名前, make, *渡す物, **渡す物)     # make(ctx, ...) は組立コードの一番外側の関数。部品の list が返る。yield from block
ctx.give(名前=値) -> block["名前"]                  # ブロックの中から、ほかのブロックへ渡す
```

```sh
daedalus build SPEC DIR --ledger LEDGER             # 変わったブロックだけを作る。できるファイルは --ledger なしと同じ
daedalus look SPEC DIR [--ledger LEDGER] [--views front oblique] [--poses rest tour squat main:40 0:12] [--height 720]
# DIR/<姿勢>_<向き>.png, .parts.png（16 ビット。値 - 1 が look.json の parts の番号、0 は背景）, board.png, look.json
# look.json: parts, blocks, edges[{from, to, kind: build|shadow}], pictures[{file, map, pose, view, parts, spill?, gap?}], accepted: false
# spill・gap: {pixels, parts: [{part, pixels}, 多い順], places: [{pixels, box, middle, reach_px, parts}, 大きい順]}
```

`reading.misfits(設定画の RGBA, 画素ごとの部品の番号（無い所は -1）, 名前, box=None, *, threshold=128, most=12)` は、同じ `spill` と `gap` を返します。`silhouette_diff(..., parts=(番号, 名前))` でも付きます。

### 粗い殻（`craft.proxy`）

```python
shell, chains = proxy.hung(sway, name, grid, at, feel, columns, links, *, inner=4.0, outer=4.0, ring=True, top=0, body=None, gap=1.0, **more)   # more: Sway.chain の hang・avoid・follow・wall と、sheet の stretch・even
# top = 鎖が始まる行。その上の行は body（grid の全部の点の weights.Table。省くと骨 at）と一緒に動く。輪の殻は、鎖と鎖の間の布も inner の分だけ棒から離れる
shell = proxy.Proxy(grid, table, *, ring=False, inner=4.0, outer=4.0)       # 鎖を自分で決めたとき。table は grid の全部の点の weights.Table
shell.rough() -> (Piece, Table) | .at(v, u, h=0) -> 点 | .out(v, u) -> 外向き | .place(点) -> (v, u, h) | .shares(点, past=()) -> Table | .far(点, past=()) -> ((v, u), 殻の外へ出た画素)
# v = 行（上から 0）、u = 列（外から見て左から 0。小数でよい）、h = 外が正の画素。past = "top"・"bottom"・"left"・"right" のうち、越えてよい端
```

### 動き（`craft.sway`・`gait`・`posing`・`tries`・`viewing`）

動かさないなら、この欄は飛ばせます。順番は [作り方の文書](daedalus-craft.md#動かす)、粗の直し方は [見方の文書](daedalus-method.md#動かすとき)、動く例は `examples/move_build.py`。長さはシート画素、点は `(横, 後ろ, 行)`。

```python
# sway.py — 揺れ。鎖を全部宣言してから ctx.skeleton を読む
sway = ctx.sway(frame, limits=None, *, rate=120, rounds=3, settle=1.0, laps=1, wind=(横, 後ろ))   # 手足が布の中で速く動くなら rate=240。laps=2 で動きの頭と終わりがつながる。wind は毎秒のメートルで、motion.gait の風（速さの 0.35 倍）に足す
sway.bar(name, bone, a, b, radius, end=None, *, solid=None)      # 体の代わりの丸い棒。布の中の手足は、実物の 1.5 倍くらい。同じ名前を何本でも
chain = sway.chain(name, nodes, at, feel, *, follow=None, hang="Hips", gap=0.0, avoid=(棒の名前, ...), wall=None)   # 骨 name.00, name.01, ...
sway.sheet(chains, stretch=1.08, even=0.06, *, ring=False, holds=None, thick=0.0)   # 髪は 1.3, 0.1。輪の裾と袖は ring=True。中を通る手足は外へ出ない（holds=() で切る）。thick は体の側の布の厚み（画素）。鎖と鎖の間の布も、その分だけ棒から離れる
sway.hair_over_cloth(hair_chains, cloth_chains) | sway.face(name, sway.relief(points, across, rows, back=True), bands)   # 髪を布の外に、胴の面の外に
sway.face(name, Field(frame, solid, low, high, step=6.0), [(bone, None, None)])   # 頭のように、まわり全部が曲がった体。solid(点) < 0 が体の中、low・high は鎖が動く部屋の角 (横, 奥, 行)
Feel(stiff, hz, damping=0.45, carry=0.3, bend=None)               # stiff・hz は数か fade(根もと, 先, power)。bend は 1 節の折れの上限（度）
LONG_HAIR | FRONT_LOCK | SIDE_LOCK | FRINGE | SKIRT | SLEEVE | RIBBON | PENDANT | HAIRPIN     # 出発点
# weights.py — 鎖に重みを掛ける
weights.hang(weights.between(chains, side, ring=True), down, weights.Table.one(n, bone))      # side: 何本目と何本目の間、down: 何節目か（weights.rung(chain.rows, rows)）

# gait.py — 設計書の motion.gait が呼ぶ。直に使うとき
Gait(ctx.skeleton, mesh=None, fps=(60, 1), *, stand=0.5, size=None, walk={...}, run={...}, start={...}, stop={...}, faster={...}, slower={...}).play(order, travel=False)

# posing.py, tries.py — 姿勢。書かない所は立ち姿のまま
turns, shift = Poser(skeleton).turns({"arm": {"L": {"raised": 90, "ahead": 20, "elbow": 40}}, "leg": {"L": {"shift": (0, -0.2, 0.1)}}, "hips": (yaw, pitch, roll)})
```

```sh
# viewing — 組んだフォルダーを、ブラウザー無しで見る（先頭は python -m daedalus.craft.）
viewing TAKE OUT.png --views front oblique back --poses all            # "pose": "tour" で組んだとき
viewing TAKE OUT.png --views back --turn 40 --tilt 35 --paint parts    # 左へ 40 度、上から 35 度。parts は部品ごとの色、clay は形だけ
viewing TAKE --views oblique --at 212 148                              # その点に重なる部品を、手前から
viewing TAKE --jumps 12                                                # 1 コマだけ飛ぶ骨
```

### 表情（`craft.lids`・`mouth`・`gaze`・`moods`・`patch`・`stills`）

表情を付けないなら、この欄は飛ばせます。作る順番と、見えた物からの直し方は [作り方の文書](daedalus-craft.md#表情を付ける)、動く例は `examples/face_build.py`。線の点は `(顔の中心からの距離, 行)` で、目頭から目尻へ。口の線は `(横, 行)` で、右の口角から左の口角へ（`x` が小さい順）。

```python
# lids.py — 目と眉。lines = dict(under, over[, crease, lower, white, inner, outer, shut, width])。None は立ち姿
Eye.hollow(skin, *, deep=6.0, edge=0.5, soft=2.5)      # 目の穴が無い肌を、目の下だけ沈める。口を切る前に、両目とも
Lids(eye, *, crease=[(away, row), ...], lower=[(away, row), ...])
#   .closed(under=None, *, thin=0.6, spikes=1)         # まばたき / 閉じた笑い目の線。thin = 帯の厚さ（立ち姿の何割か）、spikes=0 で目尻の跳ねも消す
#   .pointed(under, over, tip, *, inner=..., clear=14.0, thin=0.5)   # 読んだ帯の両端をとがらせる -> dict(under, over)
#   .rims(lines, away, lower) -> (上の縁, 下の縁)        # Cast.lids へ渡す。lower は border(白目の点)[1]
#   .white(lines, points) -> points                    # 白目の板。points は立ち姿の Eye.plate の点
#   .lashes(lines) | .cover(lines, span=(a0, a1), uv_at=) | .pouch(lines, span=(a0, a1), uv_at=)            -> Piece
#   .crease(lines, pts, width) | .lower(lines, pts, width) | .spike(lines, pts, w, stiff=True) | .hair(lines, pts, w) -> Piece
#   pts は根元から 2 点以上、width は点ごとの太さ、w は根元の太さ（数 1 つ）。lines の width=dict(crease=, lower=, spikes=, hairs=) は太さの倍率で、0 なら隠れる
border(points, *, rings=13) -> (上の縁の表, 下の縁の表) | inner_edge(line, width, *, lap=0.5) -> [(away, 線の上の縁までの高さ), ...]
brow(depth, side, middle, half) -> Piece | brush(line, width) -> (middle, half) | carry([(away, row, 太さの半分), ...], line=None, *, wide=1.0) -> (middle, half)
Lines(...), Rim(...)                                   # 目に本当の穴がある三角形の網目の肌だけ。Lids の代わり

# mouth.py — lips = dict(upper[, lower, jaw, forward, ink, teeth, teeth_low, fang, fang_low, tongue, angular])。None は立ち姿
whole([(0, y), ..., (口角 x, y)]) -> 左右同じ線 | level(points, middle=0.0, tilt=0.0) -> 傾いた手本をまっすぐに
Mouth.on_grid(grid, Depth(depth, box), line, box, *, front, hinge=(back, row), chin=row, ramp=(d0, d1), deep=(b0, b1),
              laid="skin", firm=False, unfold=True, ink=dict(upper=(真ん中, 口角)))      # 目の穴が無い、規則正しいます目の肌
#   box = 張り直す範囲 (左, 上, 右, 下)。左右は口の高さで測り、いちばん広い口角の 10 画素ほど外。上下は口の線から 50〜60 画素
#   front = それより手前を顔とみなす奥行き / ramp = 顎が動き始める所と動ききる所（hinge から口への線より何画素下か） / deep = 同じく前後（首の側, 顔の側）
Mouth.on_mesh(points, triangles, depth, line, oval(half, up, down, row, count), **front 以外の同じ引数)     # 三角形の網目の肌
#   .open(piece) -> 切れ目を入れた Piece | .skin(lips) -> 肌の点 | .thin() -> 輪郭の線の太さ（Frame.part(line=) へ）
#   .parts(lips) -> {"bag", "teeth", "teeth_low", "tongue", "upper", "lower"} の Piece。形ごとに 1 回だけ呼ぶ
#   .turned(lips) -> 裏返った肌の広さ（平方画素）。2〜3 以下にする
interior(bag, teeth, tongue, crease, upper, lower, *, teeth_low=None) -> rgb   # 口の中と唇の線の絵。材質は unlit
#   bag, tongue, upper, lower = [(割合 0..1, 色), ...]。bag は唇から奥へ、tongue は上の縁から下へ、唇の線は真ん中から口角へ / crease = 舌の真ん中の線の色
#   teeth = (enamel(...), 両脇の影の色, 濃さ, 影が始まる所（真ん中から口角への割合）, 影が終わる高さの割合)
enamel(gum, body, near, edge) -> 歯の色の段            # 歯ぐきの側、歯、縁の近く、縁の線。平らな白い歯なら gum = body = near

# gaze.py — 瞳。白目の絵の縦は「上まぶたの縁からの距離」。影と光は絵に描かず、数で渡す
Tile.of(field) | Tile(picture, (left, top, right, bottom))
Gaze(box, white=Tile, iris=Tile, *, centre, radii, pupil=(away, row, rx, ry), shade=[((r, g, b), 量, 近, 遠)], ends=(a0, a1), lights=[(away, row, rx, ry)], mirrored=True)
#   mirrored=False なら、光は両目とも画面の同じ側
#   .picture(density, upper, lower) -> rgb             # 目の材質の絵（ctx.picture）。upper, lower = cast.rims["L"]["rest"]
#   白目の板の uv は eyes.on_box(points, faces, box)。目の材質は、目の板だけで使う

# moods.py — 表。形の名前は "eyeL.joy"・"browR.up"・"mouth.a" のように、channel.shape
moves(channel, shapes, make, standing=None) -> {"eyeL.joy": points, ...}        # Frame.part(..., moves=) へ
Mark.cut(name, part, picture, blank=(255, 255, 255), *, multiply=True, closed=False)  # 頬の赤みなど。絵は肌と同じ番地
Cast(gaze=None, plates=("eye.L", "eye.R"), shut=(), marks=(), pace=None)     # marks は 8 つまで。名前は別々にする
#   .lids(side, shapes, edges) | .speak(a="a", i="i", u="u", e="e", o="o") | ctx.expressions(cast)
#   .face(name, label, *, eyes="rest", brows="rest", mouth="rest", look=None, wet=0, marks=None, quick=False, over=None, over_eye=0, slow=1, vrm=None)
#     look = dict(iris=(左, 下, 鼻へ, 横倍, 縦倍), pupil=(横倍, 縦倍), lights=(外へ, 下へ, 横倍, 縦倍)) / vrm = happy|angry|sad|relaxed|surprised
Player(table).show(name, t) | .say(vowel, t) | .state(t, lid=0, gaze=(0, 0)) | posed(mesh, weights)
# python -m daedalus.craft.stills TAKE OUT.png [--view oblique] [--faces joy blink a] [--shares 0.2 0.5 1] [--box L T R B] [--zoom 3]

# patch.py — 肌の網目と絵の直し
Depth(surface, box, h=0.5, soft=0.0) | oval(half, up, down, row, count, power=2.3) | lift(picture, hole, margin=16, *, grow=3) -> (hole の所を消した絵, 範囲) | fill(picture, hole)
```

---

## 6. 1 体で使った仕上げの値（例。白い髪のキャラ）

この節の値・色・形は、白い髪の 1 体に合わせたものです。文中の「必ず」「禁止」「基本」も、その 1 体での話です。ほかのキャラには写さず、設定画から読んで決めます（[読み方](daedalus-craft.md#読み方)）。

* **極細輪郭線＆4 系統シャドウ（のっぺり・白飛び防止の最重要レバー）**: 輪郭線は太くせず、**顔 `0.42〜0.52 mm`（暖色 `#60241e`）＋ `skin: {depth:0.72, red:0.85, sheen:0.16, edge:0.60}`、髪 `0.34〜0.42 mm`（淡髪は `#766472` 等で毛束境界をくっきり分離）・`shadow_only: true`・`shade: [0.87, 0.835, 0.86]`、角 `0.36 mm`、服・靴 `0.42〜0.75 mm`** を基本にする。`look` に 4 系統の `directions`・`lights`（`face: angle_deg=6.5` で前髪の落ち影を顔へ落とす）・`face_blockers`・`brow_alpha=0.46` を必ず入れる。
* **目・眉・顔（宝石瞳・実測低眉・微細鼻口＋前髪落ち影）**: `eyes.fit_masks(lash, white, iris, sclera_rect, brow_mask=brow, face_half_width=hw, preserve_aspect=True)` を使うと、**実測どおりの低い整った眉（`spec["brow"]`, `spec["brow_widths"]`）**まで自動抽出される（手打ちの高すぎるアーチ眉は禁止）。`over`/`under`・`crease`・`lower_lash`・`lower_hairs`・`spikes`・`brow` を立体化し、**`eyes.paint_jewel_eye`**・**`eyes.lash_tile`**・**`eyes.paint_anime_face`**（微細鼻影・頬紅・M字口）＋**`tint.warmth`＋`tint.stain`** で仕上げる。`metrics` で `inner_over_face_hw ≈ 0.25〜0.32`・`eye_w_over_face_hw ≈ 0.50〜0.62`・`gap_to_eye_ratio ≈ 0.90〜1.25` を検証する。
* **髪（2D マスク自動実寸抽出＋サイス外ハネ頬羽根＋低ノイズ絹艶）**: レイヤーに分けた絵がそろっているなら、ここの作り方ではなく [`daedalus head`](daedalus-drawn.md) から始める。次の `from_hair_mask` が絵から読むのは**切り抜きの外形だけ**で、中の束はこの 1 体の髪型の式で埋めるため、描かれた束とは別の並びになる。前髪の切り抜き 1 枚しか無いときの代わりにする: **`Fringe(shell, width_fn, rows_pair, face=skin_env, turn=0.65)`** の上で **`Fringe.from_hair_mask(mask_front_hair, None, crown_xy, face_hw, eye_row=..., jaw_row=...)`**（`to_craft=None` 自動キャリブレーション！）。マスクの顔開口部幅と中央前髪長から実寸を自動整合し、**眉〜鼻根まで届く繊細な細身非対称前髪・斜めこめかみ前髪・後ろ髪の外へ鋭く跳ねるサイス外ハネウルフ頬羽根・頬膨らみ無しの垂れ前髪束**が一括生成される（`flank`/`frame`/`tress` は `lift=tresses.sunk(sp["lift"], 24.0, 10.0)` で根元を頭頂ドーム内へ滑らかに埋める）。淡色・白銀髪は **`hairpaint.silky_pale(row_crown, row_eye, row_chin, role=...)`** を**既定パレット・既定密度（`lines`/`hairs`/`edge` を薄く上書きしない！）**のまま使い、`locks.add_split_ends(lock, count=1)` を主束・外ハネ束へ選択適用する。頭頂 `hair.cap` も明るい地色（`#ebe4ea`）、斜め 45° の奥目開放は `Fringe.solve_eye_clearance`、裏面は `dress(..., lining=bright_rgb, inner=("front","back"), inside=(0.90,0.88,0.90))` で仕上げる。
* **装甲角・縁取り花飾り・プリーツスカート＆彼岸花刺繍（三面 IoU >= 0.90）**: 角は `reading.ortho_spine`＋`plated_cone(drop=0.18, lip=0.12, notch=0.16, cusp=0.14, lobes=4, rivets=6, rivet_radius=0.11)`＋`plate_tile` とし、**`rivets` は必ず金属 `silver`（`kind: "matcap"`）材質へ分離**。椿・蓮は **`trims.rimmed_petal_tile(...)`** で白金×金縁／銀縁を入れ、プリーツスカートは **`forms.pleats` + `forms.pleat_lift`** で鋭い立体ひだを作り、黒布上の彼岸花刺繍は **`cloth.lilies(...)`**（白銀 `(236, 232, 242)` 高コントラスト）で鮮鋭に描く。`portrait` カメラは頭頂角〜首元/鎖骨が画面に大きく収まる構図（顔・前髪・角・髪飾りが高画素で確認できる倍率）に設定し、正面腕 A ポーズ角（`front.png`）と後ろ髪 `Curtain` の `rear_back`（`left.png`）を実測、革靴は `pen.leather` 既定 `arc=(0.47, 0.24, 1.4)` を使う。
