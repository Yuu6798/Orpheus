# Athena で戦う動きを作る

Athena（アテナ）は、疾走・着地・刀・槍・被弾の動きを計算だけで作る、独立した動作エンジンです。
「何秒に、誰が、何をするか」を譜面に書くと、骨格と武器の全コマの位置と向き、当たりや火花の時刻を書き出します。
動画、モーションデータ、画像生成、乱数は使いません。Python 3.13 の別環境で動きます。成熟度は**実験的**です。

| 作りたいもの | 使うもの |
| --- | --- |
| 決まった時刻に斬る・当たる・着地する動き | この頁の `athena build` |
| 曲の拍に合わせた踊り | [Terpsichore の譜面](terpsichore-dance.md) |
| 手元の動画にある動きの復元 | [Terpsichore の観測と復元](terpsichore.md#手元の動画から始める場合) |

描くのは確認用の人形だけです。人物の形と絵は [Daedalus](daedalus.md) や [Aether](aether.md) に[渡して](#他のエンジンに渡す)作ります。

## まず 6 秒を動かす

ソース一式のルートで実行します。素材も Blender も要りません。出力先は新規か空のフォルダーにします。

```sh
uv sync --locked --project tools/athena --python 3.13
uv run --no-sync --project tools/athena athena demo projects/athena-demo
```

踏み込み、急停止、居合、斬り、納刀の 6 秒です。計算は 2 コアの Linux で約 10 秒でした。

1. `projects/athena-demo/action_viewer.html` をブラウザーで開きます。ドラッグで回し、スペースで再生・停止、左右キーで 1 コマずつ送れます。ファイルは端末の中だけで動きます。
2. `report.json` に[検査](#検査で分かること)の値が残ります。コマンドは 1 行の JSON を出し、全部通れば終了コード 0、どれかが不合格なら 1、計算できなければ 2 です。
3. `preview.png` は見せ場を並べた 1 枚です。別のコマや向きは次のように描きます。`--sequence` を付けると、出力先のフォルダーに全コマの連番を書きます。

```sh
uv run --no-sync --project tools/athena athena preview projects/athena-demo projects/athena-side.png --frames 90 108 120 150 --view side
```

## 譜面を書く

Python のファイルに `build_score()` を書きます。例えば `projects/fight.py` です。

```python
from athena import ActionScore, WeaponSpec


def build_score():
    score = ActionScore(duration_s=4.5, fps=60, title="fight")
    hero = score.add_actor("hero", origin_xy=(0.0, 2.6))
    hero.add_weapon(WeaponSpec.katana("sword"))
    hero.burst_dash(start_s=0.3, distance_m=1.75, duration_s=0.4)
    hero.iai_draw_slash(impact_s=1.5, cut_angle_deg=-24.0)
    hero.chiburi_noto(start_s=2.6, duration_s=1.2)
    score.add_actor("rival", origin_xy=(0.0, -0.25), yaw_deg=180.0)
    score.add_causal_hit("hero", "rival", impact_s=1.5, mode="stagger_slide", push_m=0.5)
    return score
```

```sh
uv run --no-sync --project tools/athena athena build projects/fight.py projects/fight
```

譜面の `.py` は実行されます。信頼できるものだけを渡してください。出力に残る `spec.frozen.json` も、同じ意味の譜面として渡せます。
ほかの例は [`tools/athena/examples/`](../tools/athena/examples/) の 3 本（二人の剣戟、着地からの居合、槍の立ち回り）です。

### 動作の一覧

時刻はどれも秒です。`impact_s` を持つ動作は、その時刻のコマで当たる・着地するように、前の動きを逆算します。

| 動作 | 内容 | 主な引数 |
| --- | --- | --- |
| `burst_dash` | 後ろ足で蹴り、体を倒して走る | `distance_m`・`duration_s`・`direction_deg`（省略時は正面） |
| `slide_brake` | 直前の疾走の速さを受けて、両足で滑って止まる | `skid_m`・`turn_yaw_deg` |
| `blink_step` | 一瞬沈み、別の場所へ移る | `offset_xy_m`・`travel_s`・`yaw_delta_deg` |
| `aerial_slam` | 空中から加速しながら落ちて着地する | `window_s`（落ち始めと着地）・`drop_height_m`・`landing`（拳を突く `three_point_fist_R`、しゃがむ `crouch`） |
| `iai_draw_slash` | 鞘から抜きながら左の腰から右へ斬る。水平か斬り上げ | `impact_s`・`windup_s`・`cut_angle_deg`（-60～10） |
| `slash` | 抜いた刀で斬る | `impact_s`・`arc_deg`（始まりと終わり）・`cut_angle_deg`（-90～90）・`two_handed`・`step_m` |
| `chiburi_noto` | 血振りをして鞘に納める | `start_s`・`duration_s` |
| `polearm_sweep` | 槍で薙ぐ。270 度からは体ごと回る | `impact_s`・`spin_yaw_deg`・`cut_tilt_deg`・`grip_mode`・`step_m` |
| `vault_hover_dive` | 跳び上がり、空中で槍を回すか長くして狙い、穂先から落ちる | `takeoff_s`・`hover_start_s`・`dive_start_s`・`impact_s`・`target_xy_m`・`hover_mode`・`construct_scale` |
| `throw_weapon_anchor` | 槍を投げて地面に立て、`recall_s` にそこへ移って抜く（`warp_to_weapon=False` なら手元へ戻す） | `throw_s`・`land_s`・`recall_s`・`target_xyz_m` |
| `deploy_polygon_field` | 多角形の頂点に順に槍を突き立て、囲んだ所を発動させる | `start_s`・`detonate_s`・`center_xy_m`・`radius_m`・`vertices` |

二人の間で起こることは、譜面そのものに足します。

- `score.add_causal_hit(攻める側, 受ける側, impact_s=…)` は被弾です。`mode` は後ずさる `stagger_slide`、痙攣する `electric_convulse`、飛ばされて倒れる `crater_knockdown`。`cause` には、その時刻に届いているはずのもの（武器 `weapon`、発動した囲み `field`、着地や突き立ての衝撃 `shock`）を書きます。届いていなければ不合格になり、武器の場合は攻める側をどれだけ動かせばよいかを `move_attacker_by_m` に出します。
- `score.add_blade_clash(一人, もう一人, clash_s=…, clash_point_m=(x, y, z))` は鍔迫り合いです。二人の刀が同じコマに 1 点で触れ、押し合って離れます。
- `hitstop_frames` を付けた当たりでは、攻める側と受ける側が同じコマ数だけ止まります。止めた分は、譜面に書いた次の時刻までに少しだけ速く動いて取り戻すので、後の時刻はずれません。1 人が同じコマで何人かに当てたときは、全員がいちばん長い止めに揃います。
- 斬りは 0.3 秒ほどの間隔で続けられます。間が足りないと、前の斬りの振り抜きと次の振りかぶりを同じ割合で縮めます。

1 人が持つ武器は刀か槍のどちらか 1 本です。同じ人の動作は重ねられません。人数は 8 人、長さは 120 秒、コマ数は毎秒 24～240 までです。計算の時間は動作の数にほぼ比例し、1 人・126 動作の 120 秒が 2 コアの Linux で約 5 分でした。

### 向きと符号

- 長さはメートル、上が +Z です。`yaw_deg` は 0 で -Y、90 で +X を向きます。正面を向いた人の左手が +X です。
- `arc_deg` は正面を 0 とし、正が本人の右、負が左です。`(72, -76)` は右から左へ斬ります。
- `cut_angle_deg` は正で斬り下ろし、0 で水平、負で斬り上げです。90 は真っ向の斬り下ろしです。
- `spin_yaw_deg` は正で左回りです。

## 検査で分かること

どの値も、計算の途中ではなく、書き出したファイルの全コマから測り直します。`athena verify 出力` でいつでも測り直せます。

| 検査（`report.json`） | 見るもの | 限度 |
| --- | --- | --- |
| `bones` | 骨の長さと、位置と回転の食い違い | 0.01 mm |
| `pins` | 止まっているはずの足・拳・突き立てた穂先のずれ | 0.05 mm |
| `skating` | 接地の申告が無いのに、床に触れたまま動いた足。滑らせると申告した分は `declared_slides_mm` に合計する | 12 mm |
| `floor` | 体・靴底・武器が床の下に出ていないか（突き立てた穂先は除く） | 5 mm |
| `joints` | 肘・膝・首・股・手首の角度が、人の動く範囲にあるか | 角度ごと |
| `smooth` | 1 コマで骨が跳ねていないか | 毎秒 6,500 度 |
| `palms` | 握っているはずの手のひらと柄の距離 | 5 mm |
| `scabbard` | 抜き差しの間、刃が鞘の口と反りに沿っているか | 1 mm |
| `edge` | 斬っている間、刃が進む向きを向いているか（刃筋） | 3 度 |
| `clearance` | 自分の武器が胴と頭に入っていないか | 0 mm |
| `stops` | 当たりで全身が止まっているか | 0.000001 mm |
| `hits`・`clashes`・`strays` | 当たりと鍔迫り合いが届いているか。当たりの無い所で武器が相手の体に入っていないか | 武器 60 mm、衝撃 2 m、刃の重なり 6 mm |

- 瞬歩などの瞬間移動は `contacts.json` の `warps` に残り、その前後の 1 コマとともに測定から外します。
- 体の太さは、身長 1.62 m の細身の人を基にした筒で見積もった値です。衣装・髪・実際のモデルの面は見ません。
- 重さの釣り合いや床から受ける力は計算しません。角度の範囲も、人によって違う幅を 1 つの値で決めています。
- 全部通っても `accepted` は `false` のままです。動きの良し悪しは、ビューアーと描いた絵で人が決めます。

## キャラクターの骨格で計算する

Daedalus で作った人物の `take` フォルダー、または `rig probe` が書く `bind.npz` を渡します。手足の長さと靴の形に合わせて、姿勢を探し直します。

```sh
uv run --no-sync --project tools/athena athena build projects/fight.py projects/fight-hero --bind hero=projects/character/take --fit-weapons
```

- 演者の名前を省くと最初の演者に使います。二人とも替えるときは `--bind` を繰り返します。
- `--fit-weapons` は、武器の長さを腕の長さに合わせます。腕の短い人物に普通の長さの刀を持たせると、抜き切れなかったり、手首が無理な角度になったりします。
- 腕と武器が短くなると、当たりも届かなくなります。`report.json` の `hits` にある `move_attacker_by_m` の分だけ、攻める側の立つ位置か踏み込みを変えます。
- 左右の腕と脚は、それぞれの長さで解きます。歩幅と手の届く距離は、短いほうに合わせます。
- 立った姿勢で腹が肩より前に出ている人物では、刀の柄をその分だけ前へ離して構えます（[キャラクター 2 体での検査](evaluations.md#左右の脚と立ち方が違うキャラクターでの検査)）。
- 骨格は出力の `bind.json` に写るので、後の照合と再計算に元の人物は要りません。

## 他のエンジンに渡す

`actors/演者名/` に、同じ動きを用途別に書き出します。

| ファイル | 渡し先 |
| --- | --- |
| `target.npz` | Daedalus の設計書。`"files": {"action": "target.npz"}` と `"motion": {"file": "action", "fps": [60, 1]}` を書く |
| `motion.npz` | Daedalus（`motion` に `fps` は書かない）と、Terpsichore の `replay` ジョブの `inputs.actor` |
| `motion.bvh`・`motion_in_place.bvh` | Blender など。cm、Y が上、ZXY 順。後者は腰の水平移動を抜いたもの |
| `poses.npz` | 骨ごとの世界行列 |
| `props.npz` | 武器と鞘の世界行列、抜けた割合、どちらの手が握っているか、当たり判定の筒、刃の軌跡 |

Daedalus では、`--bind` で使ったのと同じ人物に付けます。別の体格に移すときは、Terpsichore で `"mode": "replay"` のジョブを作り、`inputs.bind` に移植先の `bind.npz` を渡します。足の位置は移植先の脚に合わせて直りますが、武器は付いてきません。

`action_cues.json` は、火花・土煙・残像・斬撃・囲みの発動などのきっかけを、コマと場所付きで並べたものです。一覧は [Athena の README](../tools/athena/README.md#きっかけの一覧) にあります。

**武器を描く入口は、どのエンジンにもまだありません。** `props.npz` の行列を使い、自分の工程で武器のメッシュを置く必要があります。

## 照合・再計算・凍結

```sh
uv run --no-sync --project tools/athena athena verify projects/fight --strict
uv run --no-sync --project tools/athena athena replay projects/fight projects/fight-again
uv run --no-sync --project tools/athena athena freeze projects/fight projects/fight-frozen
```

- `verify` は全ファイルのハッシュを照合し、検査を測り直して `report.json` と比べます。`--strict` では、短すぎて測れなかった斬りがあるときも不合格にします。
- `replay` は出力に残った譜面と骨格からもう一度計算し、全ファイルをバイト単位で比べます。元の譜面は要りません。
- `freeze` は、再計算が一致したときだけ、エンジンと依存のロックも一緒に保存します。
- 同じ機械・同じ版での一致を確かめるものです。CPU や OS が違うと、末尾の桁が変わることがあります。

## 計算できないとき

止まるときは、理由と直し方を 1 行で返します。よく出るのは次の 5 つです。

| 表示 | 直し方 |
| --- | --- |
| `would have to start at … Put it … s later` | 前の動作が終わっていない。示された秒だけ遅らせる |
| `needs a drawn sword`・`already drawn` | `slash` の前に `iai_draw_slash`、もう一度抜く前に `chiburi_noto` を置く |
| `the feet stand too far apart for these legs` | `step_m` を縮める。脚の短い人物では、同じ歩幅でも足りなくなる |
| `no way to fly to a target` | 槍は自分の長さより近くへは投げられない。的を離すか、示された秒に着地させる |
| `the stop of … frames … leaves only …` | 譜面に書いた次の時刻までに取り戻せない。止めるコマ数を減らすか、次を遅らせる |

計算できても `failed` に名前が出たら、`report.json` でその検査の `frame` を見て、ビューアーの同じコマを確かめます。
手が柄から離れるときは、溜め（`windup_s`・`duration_s`）を長くする、武器を短くする、角度を緩めるのが効きます。

- 腕に対して武器が長すぎると、刀（腕の 1.9 倍から）では急な斬り上げしか抜けず、槍（3.2 倍から）では地面から抜くときに肘が曲がりすぎたり、速い動きで手が柄からずれたりすることがあります。標準の長さの武器なら、刀は身長 1.5 m、槍は 1.54 m より小さい人が当てはまります。計算のときに `notes` で知らせるので、`--fit-weapons` を付けるか、武器を短くします。
- 0.6 秒未満で 2 回転する薙ぎでは、手が柄から数 mm 離れることがあります。

どれくらい通るかは、[でたらめに並べた譜面での測定](evaluations.md#アクションの譜面を無作為に並べたときの検査)に残しています。
