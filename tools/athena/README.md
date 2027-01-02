# Athena

Orpheus とファイルで連携する、アクションの動作エンジン（試作版、PolyForm Strict License 1.0.0）。
疾走・着地・刀・槍・被弾を並べた譜面から、骨格と武器の全コマの動きを計算し、できた動きを測って検査します。
Python 3.13、uv 0.13.5 以上、NumPy、Pillow だけで動きます。乱数・通信・別プロセスは使いません。

作り始めるときは [Athena で戦う動きを作る](../../docs/athena.md) を、項目の範囲やファイルの中身を調べるときはこの頁を読んでください。

## 試す

このディレクトリから実行します。出力は新規か空のフォルダーに、Git で管理しない場所（ルートの `projects/` など）へ書きます。

```sh
uv sync --locked
uv run --no-sync athena demo ../../projects/athena-demo
uv run --no-sync athena build examples/duel.py ../../projects/duel
uv run --no-sync pytest -q
```

| コマンド | 処理 |
| --- | --- |
| `athena demo DIR` | 内蔵の 6 秒の譜面を計算する |
| `athena build SCORE DIR [--bind [ACTOR=]PATH …] [--fit-weapons]` | 譜面（`.py` は実行される。`.json` も可）を計算して検査する |
| `athena verify TAKE [--strict]` | ファイルを照合し、検査を測り直す。凍結先も渡せる |
| `athena replay TAKE DIR` | 出力に残った譜面と骨格からもう一度計算し、全ファイルをバイト単位で比べる |
| `athena freeze TAKE DIR` | 再計算が一致した出力を、実装と依存のロックごと保存する |
| `athena preview TAKE OUT [--frames N …] [--view V] [--size W H] [--sequence]` | 並べた絵を 1 枚、または全コマの連番を描く。`V` は `quarter`・`front`・`side`・`back`・`top` |

結果は標準出力に 1 行の JSON で出ます。終了コードは、合格が 0、不合格の検査があれば 1、計算できなければ 2（理由は標準エラー）です。
`ORPHEUS_AGENT=1` を付けると、ほかの道具と同じ封筒（`ok`・`command`・`result`・`error`）で返します。
`replay` と `freeze` は出力だけを受け取ります。元の譜面を渡す必要はありません。

## 譜面（`athena-spec/0.2`）

Python では `ActionScore`・`WeaponSpec` を使い、`build_score()` か `SCORE` で渡します。JSON にした形が `spec.frozen.json` です。
項目は過不足なく要り、範囲の外の値は理由を付けて断ります。時刻は秒（0～120）、長さはメートル、角度は度です。

`ActionScore(duration_s=6.0, fps=60, bpm=130.0, title="action")` は 120 秒・7,200 コマまで。`fps` は 24～240 の整数です。
`add_actor(name, bind_path=None, height_m=1.62, origin_xy=(0, 0), yaw_deg=0)` は 8 人まで。名前は英小文字で始まる英小文字・数字・`_`。`bind_path` は譜面のフォルダーから見たパスです。
`bpm` は記録するだけで、動きには使いません。

### 動作の項目

既定値のあるものは省けます。

| 動作 | 項目（範囲、既定値） |
| --- | --- |
| `burst_dash` | `start_s`、`distance_m`（0.1～30）、`duration_s`（0.12～5、0.44）、`direction_deg`（`yaw_deg` と同じ向き、省略時は正面）、`lean_max_deg`（0～75、62）、`anticipation_s`（沈む時間 0.06～1、0.14） |
| `slide_brake` | `start_s`、`skid_m`（0.05～5、0.55）、`duration_s`（0.1～2、0.22）、`turn_yaw_deg`（±120、-34） |
| `blink_step` | `start_s`、`offset_xy_m`、`travel_s`（0.03～1、0.08）、`coil_s`（沈む時間 0.03～1、0.09）、`yaw_delta_deg`（0） |
| `aerial_slam` | `window_s` は JSON では `start_s`・`impact_s`。`recover_end_s`（着地の 1.45 秒後）、`drop_height_m`（0.5～60、8.4）、`hang_ratio`（滞空の割合 0.1～0.9、0.65）、`accel_power`（1.5～8、3.8）、`landing`（`three_point_fist_R`・`crouch`）、`hitstop_frames`（0～15、3）、`compression_m`（沈み込み 0～0.3、0.17） |
| `iai_draw_slash` | `impact_s`、`weapon`、`windup_s`（0.2～3、0.34）、`cut_angle_deg`（-60～10、-24）、`arc_deg`（-150～0 から 0～150、`(-118, 74)`）、`two_handed`（0～1、1）、`hitstop_frames`（4）、`zanshin_s`（斬った姿勢で残る時間 0.1～10、0.45） |
| `slash` | `impact_s`、`weapon`、`windup_s`（0.15～3、0.26）、`cut_angle_deg`（±90、28）、`arc_deg`（±170、`(72, -76)`）、`two_handed`（1）、`step_m`（-1～1.5、0.28）、`hitstop_frames`（3）、`zanshin_s`（0.36） |
| `chiburi_noto` | `start_s`、`duration_s`（0.7～20、1.15）、`weapon` |
| `polearm_sweep` | `impact_s`、`duration_s`（0.3～5、0.52）、`spin_yaw_deg`（±1080、360）、`cut_tilt_deg`（±60、8）、`grip_mode`（`extended` は握りを詰めて遠くまで、`wide` は開いて短く）、`step_m`（-1～1.5、0.35）、`hitstop_frames`（3） |
| `vault_hover_dive` | `takeoff_s`（JSON では `start_s`）、`hover_start_s`、`dive_start_s`、`impact_s`、`recover_s`（0.95、JSON では時刻の `recover_end_s`）、`apex_offset_xyz_m`（頂点。跳ぶ前の立ち位置から）、`target_xy_m`（穂先が刺さる所）、`hover_mode`（`helicopter_spin`・`giant_javelin_aim`）、`construct_scale`（槍の大きさ 1～8、1）、`hitstop_frames`（4） |
| `throw_weapon_anchor` | `throw_s`、`land_s`、`recall_s`、`anchor_id`、`target_xyz_m`、`warp_to_weapon`（真） |
| `deploy_polygon_field` | `start_s`、`detonate_s`、`center_xy_m`、`radius_m`（0.3～20、2.15）、`vertices`（3～12、3）、`rotation_deg`（210） |

- `two_handed` は 0.5 から両手です。居合では、斬ったあと左手を添えられる所まで早く戻します。
- `polearm_sweep` の傾きは、穂先が体の後ろで地面に入らない角度までにし、縮めたときは `notes` に残します。
- 槍は長くしても（`construct_scale`）、降りるにつれて縮み、地面に届いた時には元の長さに戻ります。

### 二人の間の項目

| 呼び方 | 項目 |
| --- | --- |
| `add_causal_hit` | `attacker`、`victim`、`impact_s`、`mode`（`stagger_slide`・`electric_convulse`・`crater_knockdown`）、`push_m`（0～5、0.48）、`hitstop_frames`（4）、`direction_xy`（省略時は攻める側、囲みなら中心から離れる向き）、`cause`（`weapon`・`field`・`shock`） |
| `add_blade_clash` | `actor_a`、`actor_b`、`clash_s`、`clash_point_m`（高さは 0.2～3）、`hitstop_frames`（5）、`recoil_m`（離れる距離 0～3、0.24） |

倒れた人（`crater_knockdown`）は、そのあと何もできません。

### 武器

- `WeaponSpec.katana(name, length_m=0.885, sori_m=0.027, grip_span_m=0.175)`。長さは鍔から切先まで。反りは円弧で、鞘も同じ円弧です。`sori_m=0` で直刀になります。柄は 0.26 m で、両手の間を広げると延びます。
- `WeaponSpec.spear(name, forward_length_m=1.52, tail_length_m=0.48, grip_span_m=0.34, grip_span_range_m=(0.22, 0.46))`。長さは前の手から穂先まで。`grip_span_range_m` は薙ぎで握りを詰める・開く幅です。
- 刀は右手が前、槍は左手が前です。原点は刀では鍔、槍では前の手、+Z が先、-Y が刃です。

## 出力

| ファイル | 中身 |
| --- | --- |
| `spec.frozen.json` | 計算に使った譜面 |
| `actors/NAME/bind.json` | 骨格の静止姿勢と靴底（`athena-bind/0.2`） |
| `actors/NAME/motion.npz` | `names`（52 関節）、`parent`、`rest`、`tips`、`points [コマ, 関節, 3]`、`rotations [コマ, 関節, 3, 3]`、`fps`（整数 2 つの分数）、`support`（立っている足。右・左。0 は離れている）、`height`（足首の高さ） |
| `actors/NAME/target.npz` | `names`（Terpsichore・Daedalus の 42 関節）、`mat`（静止位置の点を今の位置へ移す行列）、`points` |
| `actors/NAME/poses.npz` | `matrices [コマ, 関節, 4, 4]` |
| `actors/NAME/motion.bvh`・`motion_in_place.bvh` | cm、Y が上、ZXY 順。後者は腰の水平移動なし |
| `actors/NAME/contacts.json` | 止めた足・拳・穂先と、そのコマ（`contacts`）、斬っている間（`cuts`）、瞬間移動（`warps`）、止まった所（`stops`） |
| `actors/NAME/props.npz` | `weapon_matrices`、`scabbard_matrices`（刀だけ）、`draw_fraction`、`holding`（右・左の手が握っているか）、`two_hand_weight`、`live_grip_span_m`、`attachment_state`（名前は `attachment_names`）、`construct_scale`、`capsules_m [コマ, 5, 7]`（始点・終点・半径）、`trail_ribbon [コマ, 2, 3]`（刃の軌跡の帯） |
| `action_cues.json` | [きっかけ](#きっかけの一覧)（`athena-cues/0.2`） |
| `report.json` | 検査の値と限度（`athena-report/0.2`） |
| `action_viewer.html`・`preview.png` | 確認用。1 ファイルで開け、外へは何も読みに行かない |
| `run.json` | 実装・環境・全ファイルのハッシュ（`athena-run/0.2`） |

`capsules_m` の 4 本目は切先の玉（半径 1.31 mm）です。1.5 mm 刻みの距離場に渡しても、尖った切先が見落とされません。

### きっかけの一覧

どれも `kind`・`actor`・`frame`・`time_s` を持ちます。同時に起こるものは別々の行になります。

| `kind` | いつ | 付く値 |
| --- | --- | --- |
| `dash_burst_kick` | 疾走の蹴り出し | `origin_m`・`direction`・`foot` |
| `slide_brake_spray` | 急停止で滑る間 | `origin_m`・`skid_m`・`end_frame` |
| `afterimage_window` | 瞬間移動の間 | `origin_m`・`target_m`・`end_frame`・`cloth_velocity_clamp`（布や髪を引きずらない合図） |
| `aerial_slam_impact` | 着地 | `origin_m`・`drop_height_m`・`speed_mps` |
| `sword_slash_apex` | 居合と斬りの当たり | `mode`・`cut_angle_deg`・`rising`・`to` |
| `blade_flick`・`blade_sheathed` | 血振り、納め終わり | なし |
| `blade_clash_sparks` | 刀どうしの当たり | `origin_m`・`peer` |
| `polearm_ring_sweep` | 薙ぎの当たり | `origin_m`・`radius_m`・`normal`・`spin_yaw_deg` |
| `meteor_spear_crater_impact` | 降下の突き立て | `origin_m`・`drop_height_m`・`construct_scale` |
| `weapon_anchor_pinned` | 投げた槍が立つ | `anchor_id`・`anchor_xyz_m` |
| `anchor_planted`・`tether_edge_connected` | 囲みの頂点、頂点を結ぶ線 | `anchor_xyz_m`、`edge`・`from_xyz_m`・`to_xyz_m` |
| `polygon_field_detonation` | 囲みの発動 | `center_xyz_m`・`radius_m`・`vertices_xyz_m` |
| `causal_hit_reaction` | 被弾 | `attacker`・`mode`・`cause`・`origin_m`・`direction` |

## 骨格

`--bind` は Daedalus の `skeleton.json`（と隣の `bind.npz` の靴底）、`bind.npz`、それらのあるフォルダーを読みます。立って正面が -Y、左手が +X であることが条件です。
胸の骨が 1 本の骨格や、指が 2 節の骨格では、足りない骨を静止姿勢から補います。つま先の曲がらない靴は、つま先の縁を軸に踵を上げます。
腕と脚は左右それぞれの長さで解き、歩幅と手の届く距離は短いほうで決めます。
静止姿勢で腰か背骨が省略時の体より肩の前に出ている骨格では、刀の柄をその分だけ前に構えます。長い柄の分と合わせて、身長 1.62 m の体で 10 cm までです。
省略時の体は身長 1.62 m で、`height_m` に比例して大きくなります。

## 検査の決まり

限度は `src/athena/gates.py` にあり、`report.json` の `limits` にも残ります。概要は [docs/athena.md](../../docs/athena.md#検査で分かること) にあります。

| 関節 | 範囲（度） | 測り方 |
| --- | --- | --- |
| `elbow`・`knee` | -5～156、-5～162 | まっすぐを 0 とした曲がり |
| `neck` | 0～56 | 胸から見た頭の回転の大きさ |
| `hip_twist` | -62～72 | 前と横に曲げたあとの、腿の軸まわりの回転 |
| `palm_up` | ±150 | 前腕の軸まわりの回転。肩で足す分を含む |
| `to_palm`・`to_thumb` | ±90、-60～50 | 手首の曲げと、親指側への傾き |

- `pass` が `null` のときは、測るものが無いか、コマが粗くて測れなかったことを表します。理由は `reason` にあります。`--strict` は後者を不合格にします。
- 斬りの数と止まるコマ数は譜面から数え直します。記録から漏れた斬りが、そのまま合格になることはありません。
- 刃筋は、刃の 74% の所がその前後 1 コマで動いた向きと比べます。毎秒 2 m より遅いコマは、斬っていないとみなします。
- 武器の当たりは、そのコマの武器と体の筒の隙間で判定します。当たった武器は、止まる間とその後 0.4 秒まで相手の体に入っていてもかまいません。

## 実装の流れ

1. `score.py` が譜面を確かめ、`direct.py` が動作を時刻の順に並べて、始まりと次の動作への渡し方を決めます。
2. `moves/` の各動作が、腰・胴・足・武器の通り道を `plan.py` の計画に書きます。武器の道を先に決め、手はそれに付けます。斬りは 1 つの平面の中だけを通します。
3. 手の位置や胴のひねりなど決まらない値は、`fit.py` が両腕の届き方・手首・体との隙間の負担が最小になるように探します（レーベンバーグ・マルカート法。始める場所も決まっているので、結果は毎回同じ）。
4. `solve.py` が全コマの骨格を解きます。腰は足が届く高さまで下げ、肘は動的計画法で滑らかな道を選びます。
5. `export.py` が書き出し、`gates.py` が書き出したファイルを読み直して測ります。

## 開発

```sh
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
uv run --no-sync python tests/interop.py --daedalus ../daedalus/.venv/bin/daedalus --terpsichore ../terpsichore/.venv/bin/terpsichore
python ../../.github/check-athena.py
```

テストは公開できる合成の体だけを使います。`tests/test_gates.py` は、合格した動きを 1 か所だけ壊し、その検査が気付くことを 1 つずつ確かめます。
`tests/interop.py` は、合成の人物の骨格で計算した動きを Daedalus に 3 通りのファイルで渡し、全関節が同じ場所に来ることと、Terpsichore が別の体格へ移せることを別プロセスで確かめます。
制作した譜面・動き・人物は Git に入れません。
