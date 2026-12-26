"""Blender の中で動かす: VRM のキャラの揺れもの（VRM 1.0 のばね。VRM Add-on の計算）を、動きに合わせて骨のキーに焼く。

    blender --background --factory-startup --python-expr <VRM Add-on を有効にする前置き> \
        --python vrm_bake_springs.py -- --blend dance.blend --out-blend out.blend --report report.json \
        [--overrides overrides.json] [--settle 2.0] [--rate 60] [--no-spring skirt] [--addon-module bl_ext.user_default.vrm] \
        [--cuts 120,240 [--cut-settle 2.0]] [--carry 300:308 [--carry-bone hips] [--carry-skip skirt_08]]

- VRM Add-on の揺れものの計算を 1/rate 秒（既定 1/60 秒）刻みで進め、コマごとに揺れものの骨の回転をキーとして打つ。
  最初のコマの姿勢で settle 秒ぶん進めて落ち着かせてから始める。刻みはシーンの fps（fps / fps_base）とコマの範囲から決める。
- --cuts に挙げたコマ（別々に骨へ載せた動きを組んだ踊りの、新しい本が始まるコマ。motion.join_clips の cuts）では、揺れものの状態を
  初期に戻し、そのコマの姿勢で --cut-settle 秒（既定は --settle と同じ）ぶん進めて落ち着かせ直してから、キーを打つ。
  切り替えのコマでは姿勢が飛ぶので、そのまま続けて計算すると、切り替えの直後に裾と髪が大きく跳ね上がる。刻みの数は、
  切り替えのコマから数え直す。
- --carry に挙げた区間（a:b。b を含む。カンマ区切りで何区間でも）のコマでは、計算を進める前に、揺れものの節が覚えている位置
  （VRM Add-on は、節ごとに animation_state の previous_world_translation と current_world_translation に世界の座標で持つ）を、
  --carry-bone（既定は VRM の人型の hips の骨）の前のコマからこのコマへの動きで写す。揺れものから見ると腰が止まっていたことになり、
  体が急に落ちる・上がる勢いが揺れものに伝わらない（脚の当たりや硬さはそのまま効く）。--carry-skip に挙げた文字を名前に含む揺れものは
  運ばない（勢いをそのまま伝える）。切り替えのコマでは運ばない（落ち着かせ直すので）。
- 動きの側に揺れものの骨のキーがあれば、先に消す（残すとコマを進めるたびに計算の結果が打ち消される）。
- アドオン自身のコマ送りの計算は、焼く間だけ止める（自分で刻みを進めるので、二重に進まないように）。
- --overrides の JSON で、揺れものの設定をこの .blend の中だけ上書きする（元の VRM は変えない）:
  - `{"<揺れものの名前に含まれる文字>": {"<関節の設定の名前>": 値, …}}`（例 `{"sleeve": {"stiffness": 0.2, "gravity_power": 0.9}}`）
  - `"_capsule_radius": {"<骨の名前に含まれる文字>": 半径}`（今あるカプセルの当たり判定の太さ）
  - `"_colliders": [{"bone", "offset", "tail", "radius", "groups"}]`（カプセルの当たり判定を足す。位置は骨から見た座標。`shape` を
    `"sphere"`・`"plane"` にすると球・平面、球とカプセルの `"inside": true` は中に閉じ込める。spring_overrides.py）
  - `"_release_walls": [{"springs", "group", "bones" か "frames", "on_deg", "off_deg", "radius_to", …}]`（姿勢に応じて、揺れものの
    「壁」の球を小さくする。下の「壁をゆるめる」）
  鍵が `_` で始まるものは、揺れものの名前としては読まない。
- 壁をゆるめる（_release_walls）: springs の文字を名前に含む揺れものが使う、名前に group を含む当たりの組の球（壁）を、姿勢に応じて
  小さくする。bones の骨（付け根から先の向き）が、reference の骨（既定は VRM の人型の hips）から見て、静止の姿勢の向きから何度離れたかを
  測り、全部が on_deg 以上になったら小さくし始め、どれかが off_deg 以下になったら戻し始める（間の角度では今の状態を続ける）。
  bones の代わりに frames [最初, 最後] と書くと、コマの区間で決める。小さくするのは ease_in_s 秒（既定 0.2）、戻すのは ease_out_s 秒
  （既定 0.3）かけて radius_to（m）まで（なだらかに）。guard_bone を書くと、小さくしている間だけ「見張りの当たり」を立てる: 同じ球を、
  静止の姿勢の位置のまま guard_bone に付けたもので、ふだんは半径 guard_radius_from（既定 0.01 m。効かない）、小さくしている間は
  元の半径 × guard_radius_scale（既定 1）。壁の代わりに、鎖が逆の側へ巻き込まれるのを止める。焼き終えたら、球は元の大きさに戻し、
  見張りの当たりは外して保存する（当たりの数は元のまま）。VRM の当たりの大きさは姿勢で変えられないので、この手当ては VRM に入らない。
- --no-spring に挙げた文字を名前に含む揺れものの骨は、動かさず初期の向きのままにする（布の計算など、別の方法で動かす部位）。

**検証**: Windows の Blender 5.2.4 と VRM Add-on 4.10.5 で、2 作目の VRM のダンスでリポジトリの外の台本と同じキーになることを
確かめた。切り替えのコマ（--cuts）・運ぶ区間（--carry）・壁をゆるめる（_release_walls）は、3 作目の VRM のダンスで、リポジトリの外の
台本と同じキーになることを確かめた（docs/model3d.md）。
CI には Blender が無い。
"""
import argparse
import importlib
import json
import math
import os
import sys
import time

import numpy as np

try:                                                    # 工程（Blender の外）からも、Blender の中（台本として）でも読めるように
    from . import resume_key, spring_overrides
    from .spring_overrides import RELEASE_DEFAULTS, RELEASE_KEYS, check_overrides, humanoid_bone  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import resume_key
    import spring_overrides
    from spring_overrides import RELEASE_DEFAULTS, RELEASE_KEYS, check_overrides, humanoid_bone  # noqa: F401

IDENTITY = (1.0, 0.0, 0.0, 0.0)


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="vrm_bake_springs.py")
    ap.add_argument("--blend", required=True, help="動きを付けた VRM のキャラの .blend")
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--overrides", default="", help="揺れものの設定の上書きの JSON")
    ap.add_argument("--settle", type=float, default=2.0, help="最初のコマで揺れものを落ち着かせる秒数")
    ap.add_argument("--rate", type=float, default=60.0, help="揺れものの計算を 1 秒に何回進めるか")
    ap.add_argument("--no-spring", default="", help="動かさない揺れもの（名前に含まれる文字。カンマ区切り）")
    ap.add_argument("--addon-module", default="bl_ext.user_default.vrm", help="VRM Add-on のモジュール名")
    ap.add_argument("--armature", default="", help="アーマチュアの名前（揺れもののあるものが 1 つだけなら省ける）")
    ap.add_argument("--cuts", default="", help="揺れものを落ち着かせ直す切り替えのコマ（Blender のコマ番号。カンマ区切り）")
    ap.add_argument("--cut-settle", type=float, default=None, help="切り替えのコマで落ち着かせる秒数（既定は --settle と同じ）")
    ap.add_argument("--joined-frames", default="", help="切り替えのコマを読んだ、組んだ動きのコマの範囲（a:b。シーンの範囲と同じかを確かめる）")
    ap.add_argument("--carry", default="", help="揺れものの節を --carry-bone の動きで運ぶ区間（a:b。b を含む。カンマ区切り）")
    ap.add_argument("--carry-bone", default="", help="運ぶ骨（既定は VRM の人型の hips の骨）")
    ap.add_argument("--state", default="", help="コマごとの揺れものの状態を残す .npz（途中のコマから計算し直すため）")
    ap.add_argument("--resume", default="", help="前の計算の --state の .npz。最初から落ち着かせず、この続きから計算する")
    ap.add_argument("--resume-from", type=int, default=None, help="--resume の、このコマの状態から先を計算し直す（既定は残した最後のコマ）")
    ap.add_argument("--carry-skip", default="", help="運ばない揺れもの（名前に含まれる文字。カンマ区切り）")
    return ap.parse_args(argv)


def carry_frames(text):
    """--carry の「300:308,410:412」を、運ぶコマ（両端を含む）の小さい順の並びにする。おかしければ ValueError。"""
    frames = set()
    for part in (part.strip() for part in text.split(",")):
        if not part:
            continue
        bounds = part.split(":")
        if len(bounds) != 2 or not all(bound.strip().lstrip("-").isdigit() for bound in bounds):
            raise ValueError(f"--carry は a:b（コマの番号。b を含む）のカンマ区切りにしてください: {text!r}")
        first, last = (int(bound) for bound in bounds)
        if first > last:
            raise ValueError(f"--carry の区間は a ≤ b にしてください: {part!r}")
        frames.update(range(first, last + 1))
    return sorted(frames)


def check_carry(frames, first, last):
    """運ぶコマが、シーンのコマの範囲の中にあるか。"""
    outside = [frame for frame in frames if not first <= frame <= last]
    if outside:
        raise ValueError(f"運ぶコマ {outside[:4]}{'…' if len(outside) > 4 else ''} が、シーンのコマの範囲（{first}〜{last}）の外にあります")
    return frames


def cut_list(text):
    """--cuts の「299,596」を、小さい順の整数の並びにする。整数でない・重なる値は ValueError。"""
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not all(value.lstrip("-").isdigit() for value in values):
        raise ValueError(f"--cuts はコマの番号（整数）のカンマ区切りにしてください: {text!r}")
    cuts = [int(value) for value in values]
    if len(set(cuts)) != len(cuts):
        raise ValueError(f"--cuts に同じコマが 2 回あります: {text!r}")
    return sorted(cuts)


def check_cuts(cuts, first, last, joined=""):
    """切り替えのコマが、最初のコマより後で最後のコマまでにあるか（最初のコマは、もともと落ち着かせてから始める）。
    joined（「a:b」）を渡すと、切り替えのコマを読んだ組んだ動きのコマの範囲が、シーンの範囲と同じかも確かめる（別の動きの報告を止める）。"""
    if joined:
        bounds = joined.split(":")
        if len(bounds) != 2 or not all(bound.strip().lstrip("-").isdigit() for bound in bounds):
            raise ValueError(f"--joined-frames は a:b にしてください: {joined!r}")
        if [int(bound) for bound in bounds] != [first, last]:
            raise ValueError(f"切り替えのコマを読んだ組んだ動きのコマの範囲（{joined.replace(':', '〜')}）が、シーンのコマの範囲（{first}〜{last}）と"
                             "違います（同じ動きを組んだときの report を渡してください）")
    outside = [cut for cut in cuts if not first < cut <= last]
    if outside:
        raise ValueError(f"切り替えのコマ {outside} が、最初のコマ（{first}）より後で最後のコマ（{last}）までの範囲にありません")
    return cuts


def release_switch(on, angle, on_deg, off_deg):
    """壁をゆるめるか: 角度が on_deg 以上ならゆるめる、off_deg 以下なら戻す、間なら今のまま（行ったり来たりしないように）。"""
    if angle >= on_deg:
        return True
    if angle <= off_deg:
        return False
    return on


def release_amount(amount, target, dt, ease_in, ease_out):
    """ゆるめ具合（0〜1）を target（1 か 0）へ dt 秒ぶん近づける（0 → 1 は ease_in 秒、1 → 0 は ease_out 秒で動き切る速さ）。
    dt が None なら一度に合わせる（落ち着かせ直すとき）。試作の台本と同じ式。"""
    if dt is None:
        return target
    ease = ease_in if target > amount else ease_out
    step = dt / max(ease, 1e-6)
    return amount + max(-step, min(step, target - amount))


def smoothstep(amount):
    """ゆるめ具合を、なだらかな割合にする（0 と 1 で傾きが 0）。"""
    return amount * amount * (3.0 - 2.0 * amount)


def released_spans(frames):
    """ゆるめていたコマの並びを、続いた区間 [最初, 最後] の並びにする。"""
    spans = []
    for frame in frames:
        if spans and frame - spans[-1][1] <= 1:
            spans[-1][1] = frame
        else:
            spans.append([frame, frame])
    return spans


def bone_span(data_path):
    """`pose.bones["名前"].…` の骨の名前（\\ の逃がしを戻したもの）と、名前の後ろの `]` の位置。骨の F カーブでなければ None。
    Blender は名前の中の `"` と `\\` を `\\"`・`\\\\` にして書く。vrm_apply_motion.py に同じ写しがある。"""
    prefix = 'pose.bones["'
    if not data_path.startswith(prefix):
        return None
    name, index = [], len(prefix)
    while index < len(data_path):
        char = data_path[index]
        if char == "\\" and index + 1 < len(data_path):
            name.append(data_path[index + 1])
            index += 2
        elif char == '"':
            return ("".join(name), index + 1) if data_path[index + 1:index + 2] == "]" else None
        else:
            name.append(char)
            index += 1
    return None


def use_scene_of(bpy, armature):
    """アーマチュアのあるシーンを今のシーンにして返す（作業用のシーンを開いたまま保存されたファイルがある。vrm_apply_motion.py に
    同じ写しがある）。裏の起動でも、読み込んだファイルの窓のシーンを替えれば bpy.context.scene が替わる（Blender 5.2.4 で確かめた）。"""
    scenes = [scene for scene in bpy.data.scenes if armature.name in scene.objects]
    if not scenes:
        raise SystemExit(f"アーマチュア {armature.name} の入ったシーンがありません")
    if bpy.context.scene not in scenes:
        window = bpy.context.window or next(iter(bpy.context.window_manager.windows), None)
        if window is None:
            raise SystemExit(f"アーマチュア {armature.name} のシーン {scenes[0].name} に切り替えられません（窓がありません）")
        window.scene = scenes[0]
    return bpy.context.scene


def keys_of(text):
    return [key.strip() for key in text.split(",") if key.strip()]


def target_steps(frame, first, fps, step):
    """コマ frame までに、最初のコマから計算を何回進めておくか（step 秒刻み）。

    24 fps と 1/60 秒では奇数コマでちょうど .5 になり、割り算の順で丸めの向きが変わる。2 作目の VRM のダンスで使った台本と同じ
    式（経過秒 ÷ step）にしてある。"""
    return int(round((frame - first) / fps / step))


def fcurve_bags(action):
    """層つきのアクションの F カーブの入れ物（channelbag）。古い形式（4.3 まで）のアクションはアクションそのもの。"""
    bags = [bag for layer in getattr(action, "layers", []) for strip in layer.strips for bag in getattr(strip, "channelbags", [])]
    if not bags and hasattr(action, "fcurves"):
        bags = [action]
    return bags


class SpringState:
    """コマごとの揺れものの状態（骨の回転・節が覚えている位置・壁のゆるみ）。npz に残し、途中のコマから計算し直せるようにする。
    conditions は揺れの設定、body は体の骨の名前。どちらも、続きから始めるときに同じかを確かめる（resume_key.py）。"""

    def __init__(self, bones, joints, releases, fps, rate, conditions=None, body=()):
        self.conditions, self.body, self.motion = conditions or {}, list(body), []
        self.key = {"bones": list(bones), "joints": list(joints), "releases": releases, "fps": float(fps), "rate": float(rate)}
        self.frames, self.steps, self.base, self.turns, self.places, self.known, self.loose = [], [], [], [], [], [], []

    def add(self, frame, steps, base, turns, places, known, loose, motion=()):
        self.motion.append(motion)
        self.frames.append(frame)
        self.steps.append(steps)
        self.base.append(base)
        self.turns.append(turns)
        self.places.append(places)
        self.known.append(known)
        self.loose.append(loose)

    def save(self, path):
        with open(path, "wb") as stream:
            np.savez_compressed(
                stream, key=json.dumps(self.key, ensure_ascii=False), frames=np.array(self.frames), steps=np.array(self.steps),
                base=np.array(self.base), turns=np.array(self.turns, float).reshape(len(self.frames), -1, 4),
                places=np.array(self.places, float).reshape(len(self.frames), -1, 2, 3),
                known=np.array(self.known, bool).reshape(len(self.frames), -1), loose=np.array(self.loose, float).reshape(len(self.frames), -1, 2),
                **resume_key.entries(self.conditions, self.body, self.motion))

    def load(self, path, first, begin=None, motion=None):
        """path の、最初のコマ first から begin（省くと残した最後のコマ）までを読み込む。揺れもの・刻み・揺れの設定・begin までの体の動き
        （motion(コマ数) で今の動きを読む）が違えば止める。"""
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["key"])) != self.key or int(data["frames"][0]) != first:
                raise ValueError("続きの状態（resume）の、揺れものの骨・壁の数・1 秒あたりのコマ・rate・最初のコマが今の設定と違います")
            last = int(data["frames"][-1])
            begin = last if begin is None else begin
            if not first <= begin <= last:
                raise ValueError(f"続きの状態（resume）にコマ {begin} がありません（{first}〜{last}）")
            count = begin - first + 1
            now = np.zeros((count, len(self.body), 4, 4)) if motion is None else np.asarray(motion(count))
            wrong = resume_key.differs(data, self.conditions, self.body, now, begin)
            if wrong:
                raise ValueError(f"続きの状態（resume）は使えません: {wrong}")
            self.motion = list(now)
            for name in ("frames", "steps", "base", "turns", "places", "known", "loose"):
                setattr(self, name, data[name][:count].tolist())
        return begin


def spring_armature(bpy, name=""):
    """今の .blend の、揺れもののあるアーマチュア（name で選ぶ。1 つに決まらなければ止める）。"""
    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE" and (not name or obj.name == name)
                 and len(obj.data.vrm_addon_extension.spring_bone1.springs)]
    if len(armatures) != 1:
        raise SystemExit(f"揺れもののあるアーマチュアが {len(armatures)} 個あります（--armature で選んでください）")
    return armatures[0]


def bake_conditions(armature, spring, overrides, a, cuts, carried):
    """続きから計算できるために同じでなければならない、揺れの設定。姿勢で変わる壁の大きさは、焼き始める前のもの。"""
    joints = [joint for item in spring.springs for joint in item.joints]
    limits = [[getattr(joint.vrmc_spring_bone_limit, name, None) for name in ("limit_type", "cone_angle", "hinge_angle", "spherical_pitch",
                                                                              "spherical_yaw")]
              for joint in joints if getattr(joint, "vrmc_spring_bone_limit", None) is not None]
    return {"springs": spring_overrides.snapshot(armature, spring), "centers": [item.center.bone_name for item in spring.springs],
            "limits": limits, "release_walls": overrides.get("_release_walls", []), "settle_s": a.settle,
            "cut_settle_s": a.settle if a.cut_settle is None else a.cut_settle, "no_spring": sorted(keys_of(a.no_spring)),
            "cuts": cuts, "carry": carried, "carry_bone": a.carry_bone, "carry_skip": sorted(keys_of(a.carry_skip))}


def body_matrices(armature, names):
    """体の骨の世界の行列（今のコマ）。"""
    return [[list(row) for row in armature.matrix_world @ armature.pose.bones[name].matrix] for name in names]


def _validate_and_open(bpy, a):
    if a.settle < 0 or a.rate <= 0:
        raise SystemExit(f"--settle は 0 以上、--rate は正の数にしてください: {a.settle}, {a.rate}")
    cut_settle = a.settle if a.cut_settle is None else a.cut_settle
    if cut_settle < 0:
        raise SystemExit(f"--cut-settle は 0 以上にしてください: {cut_settle}")
    try:
        cuts = cut_list(a.cuts)
        carried_frames = carry_frames(a.carry)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if (a.carry_bone or a.carry_skip) and not carried_frames:
        raise SystemExit("--carry-bone・--carry-skip は --carry（運ぶ区間）と一緒に使ってください")
    overrides = {}
    if a.overrides:
        with open(a.overrides, encoding="utf-8") as stream:
            try:
                overrides = check_overrides(json.load(stream))
            except ValueError as error:
                raise SystemExit(str(error)) from error
    try:
        handler = importlib.import_module(f"{a.addon_module}.editor.spring_bone1.handler")
    except ImportError as error:
        raise SystemExit(f"VRM Add-on の揺れものの計算を読めません（{a.addon_module}。アドオンを有効にして起動してください）: "
                         f"{error}") from error

    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    armature = spring_armature(bpy, a.armature)
    scene = use_scene_of(bpy, armature)
    try:
        check_cuts(cuts, scene.frame_start, scene.frame_end, a.joined_frames)
        check_carry(carried_frames, scene.frame_start, scene.frame_end)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    carry_bone = ""
    if carried_frames:
        carry_bone = a.carry_bone or humanoid_bone(armature, "hips")
        if not carry_bone:
            raise SystemExit("運ぶ骨が決まりません（VRM の人型の hips の割り当てがありません。--carry-bone で選んでください）")
        if carry_bone not in armature.pose.bones:
            raise SystemExit(f"運ぶ骨がありません: {carry_bone}")
    action = armature.animation_data.action if armature.animation_data else None
    if action is None:
        raise SystemExit(f"{armature.name} に動き（アクション）がありません")
    return cut_settle, cuts, carried_frames, overrides, handler, armature, scene, carry_bone, action, armature.data.vrm_addon_extension.spring_bone1


def _collect_joints_and_clean(bpy, armature, action, spring, handler, a):
    names = [item.vrm_name for item in spring.springs]
    joint_names, still_names = [], []
    skip_keys = keys_of(a.no_spring)
    for item in spring.springs:
        skipped = any(key in item.vrm_name for key in skip_keys)
        for joint in item.joints:
            name = joint.node.bone_name
            if name and name in armature.pose.bones and name not in joint_names:
                joint_names.append(name)
                if skipped:
                    still_names.append(name)
    unused = [key for key in skip_keys if not any(key in item.vrm_name for item in spring.springs)]
    if unused:
        raise SystemExit(f"--no-spring の {unused} を名前に含む揺れものがありません（あるもの: {names}）")
    joints = [armature.pose.bones[name] for name in joint_names]
    carry_skip = keys_of(a.carry_skip)
    unused = [key for key in carry_skip if not any(key in item.vrm_name for item in spring.springs)]
    if unused:
        raise SystemExit(f"--carry-skip の {unused} を名前に含む揺れものがありません（あるもの: {names}）")

    # 動きの側の揺れものの骨のキーを消す（残すと、コマを進めるたびに計算の結果が打ち消される）
    removed_curves = 0
    for bag in fcurve_bags(action):
        for curve in list(bag.fcurves):
            span = bone_span(curve.data_path)
            if span is not None and span[0] in joint_names:
                bag.fcurves.remove(curve)
                removed_curves += 1
    for bone in joints:
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = IDENTITY

    # アドオン自身のコマ送りの計算を止める（自分で刻みを進めるので、二重に進まないように）
    removed_handlers = []
    for handlers in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.depsgraph_update_pre):
        for function in list(handlers):
            if getattr(function, "__module__", "") == handler.__name__:
                handlers.remove(function)
                removed_handlers.append((handlers, function))
    return names, joint_names, still_names, joints, carry_skip, removed_curves, removed_handlers


def _restore_resume_state(bpy, scene, state, a, first, last, joints, still_names, releases, state_joints, body_motion, update_releases):
    try:
        begin = state.load(a.resume, first, a.resume_from, body_motion)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if begin > last:
        raise SystemExit(f"続きのコマ {begin} が、シーンの終わり {last} の後です")
    for frame, turns in zip(state.frames, state.turns, strict=True):       # 前のコマは、残した回転のままキーにする
        for bone, turn in zip(joints, turns, strict=True):
            bone.rotation_quaternion = turn
            if bone.name not in still_names:
                bone.keyframe_insert("rotation_quaternion", frame=frame)
    scene.frame_set(begin)
    for bone, turn in zip(joints, state.turns[-1], strict=True):
        bone.rotation_quaternion = turn
    for release, (on, amount) in zip(releases, state.loose[-1], strict=True):
        release["on"], release["amount"] = bool(on), amount
    if releases:
        update_releases(0.0, begin)
    for joint, (before, now), known in zip(state_joints, state.places[-1], state.known[-1], strict=True):
        joint.animation_state.initialized_as_tail = known
        joint.animation_state.previous_world_translation = before
        joint.animation_state.current_world_translation = now
    bpy.context.view_layer.update()
    return begin


def _cleanup_releases(bpy, armature, spring, releases, colliders_at_start, groups_at_start):
    release_report = []
    for release in releases:                              # 保存する .blend では、球を元の大きさに戻しておく
        for index, base in release["walls"]:
            spring.colliders[index].shape.sphere.radius = base
        release_report.append({"springs": release["spec"]["springs"], "walls": len(release["walls"]), "guards": len(release["guards"]),
                               "frames_released": len(release["frames"]), "spans": released_spans(release["frames"]),
                               "largest_amount": round(release["largest"], 3)})
    # 見張りの当たりは焼く間だけのもの。保存する前に外す（当たりの形と組の数を元に戻す）
    for release in releases:
        if not release["guard_group"]:
            continue
        group_index = next(index for index, group in enumerate(spring.collider_groups) if group.uuid == release["guard_group"])
        group_uuid = release["guard_group"]
        for spring_index, item in enumerate(spring.springs):
            for index in reversed(range(len(item.collider_groups))):
                if item.collider_groups[index].collider_group_uuid == group_uuid:
                    bpy.ops.vrm.remove_spring_bone1_spring_collider_group(armature_object_name=armature.name, spring_index=spring_index,
                                                                          collider_group_index=index)
        bpy.ops.vrm.remove_spring_bone1_collider_group(armature_object_name=armature.name, collider_group_index=group_index)
    for index in reversed(range(colliders_at_start, len(spring.colliders))):
        bpy.ops.vrm.remove_spring_bone1_collider(armature_object_name=armature.name, collider_index=index)
    if (len(spring.colliders), len(spring.collider_groups)) != (colliders_at_start, groups_at_start):
        raise SystemExit(f"見張りの当たりを外したあとの当たりの数が元と違います: 当たり {len(spring.colliders)}（元 {colliders_at_start}）・"
                         f"組 {len(spring.collider_groups)}（元 {groups_at_start}）")
    return release_report


def _bake_frames(bpy, scene, armature, spring, handler, a, first, last, fps, step, cuts, cut_settle,
                 carried_frames, carry_bone, carry_skip, joints, still_names, releases, update_releases, state, begin, remember, Vector):
    def settle_again(frame):
        """切り替えのコマで、揺れものを初期の向きと状態に戻し、そのコマの姿勢で落ち着かせ直す。"""
        scene.frame_set(frame)
        for bone in joints:                               # 前のコマまでに打ったキーの向きを捨てる
            bone.rotation_quaternion = IDENTITY
        bpy.context.view_layer.update()
        if releases:                                      # そのコマの姿勢で、壁の大きさを一度に合わせる
            update_releases(None, frame)
        bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
        for _ in range(int(round(cut_settle / step))):
            handler.update_pose_bone_rotations(bpy.context, step)

    carry_set, carried = set(carried_frames), []

    def carrier_matrix():
        return (armature.matrix_world @ armature.pose.bones[carry_bone].matrix).copy()

    def carry(move):
        for item in spring.springs:
            if any(key in item.vrm_name for key in carry_skip):
                continue
            for joint in item.joints:
                anim_state = joint.animation_state
                if anim_state.initialized_as_tail:
                    anim_state.previous_world_translation = list(move @ Vector(anim_state.previous_world_translation))
                    anim_state.current_world_translation = list(move @ Vector(anim_state.current_world_translation))

    carrier_before = carrier_matrix() if carry_set else None
    steps_done, base_frame, total_steps = (state.steps[-1], state.base[-1], 0) if begin is not None else (0, first, 0)
    for frame in range(first if begin is None else begin + 1, last + 1):
        if frame in cuts:                                 # 新しい本が始まるコマ: 落ち着かせ直し、刻みはここから数え直す
            settle_again(frame)
            steps_done, base_frame = 0, frame
            if carry_set:
                carrier_before = carrier_matrix()
        else:
            scene.frame_set(frame)
            if carry_set:                                 # 運ぶ区間: 運ぶ骨の前のコマからの動きで、節の位置を写してから進める
                carrier_now = carrier_matrix()
                if frame in carry_set:
                    carry(carrier_now @ carrier_before.inverted())
                    carried.append(frame)
                carrier_before = carrier_now
            goal = target_steps(frame, base_frame, fps, step)
            while steps_done < goal:
                if releases:                              # 刻みごとに、姿勢を見て壁の大きさを少しずつ動かす
                    update_releases(step, frame)
                handler.update_pose_bone_rotations(bpy.context, step)
                steps_done += 1
                total_steps += 1
        for bone in joints:
            if bone.name not in still_names:
                bone.keyframe_insert("rotation_quaternion", frame=frame)
        if a.state:
            remember(frame, steps_done, base_frame)
    return total_steps, carried


def main(argv=None):
    import bpy  # Blender の中でだけ使える
    from mathutils import Vector

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    cut_settle, cuts, carried_frames, overrides, handler, armature, scene, carry_bone, action, spring = _validate_and_open(bpy, a)

    # 揺れものの設定の上書き（この .blend の中だけ。元の VRM は変えない）
    overridden = spring_overrides.apply_overrides(bpy, armature, spring, overrides)
    colliders_at_start, groups_at_start = len(spring.colliders), len(spring.collider_groups)
    releases = spring_overrides.apply_releases(bpy, scene, armature, spring, overrides.get("_release_walls", []), overridden)

    def raised_angle(release):
        """見張る骨が、基準の骨から見て静止の姿勢の向きから何度離れているか。全部の骨のうちいちばん小さい角度（＝全部がそれ以上）。"""
        inverse = armature.pose.bones[release["reference"]].matrix.to_3x3().inverted()
        angles = []
        for name, rest_direction in release["watched"]:
            bone = armature.pose.bones[name]
            direction = (inverse @ (bone.tail - bone.head)).normalized()
            angles.append(math.degrees(math.acos(max(-1.0, min(1.0, direction.dot(rest_direction))))))
        return min(angles)

    def update_releases(dt, frame):
        """今の姿勢（かコマ）で壁をゆるめるかを決め、球の半径を少しずつ動かす。dt が None なら、その姿勢の値へ一度に合わせる。"""
        for release in releases:
            spec, settings = release["spec"], release["settings"]
            if "frames" in spec:                           # コマの区間で決める
                release["on"] = spec["frames"][0] <= frame <= spec["frames"][1]
            else:                                          # 姿勢で決める
                release["on"] = release_switch(release["on"], raised_angle(release), spec["on_deg"], spec["off_deg"])
            release["amount"] = release_amount(release["amount"], 1.0 if release["on"] else 0.0, dt, settings["ease_in_s"],
                                               settings["ease_out_s"])
            spring_overrides.set_release(spring, release, smoothstep(release["amount"]))
            if release["amount"] > 0.0 and (not release["frames"] or release["frames"][-1] != frame):
                release["frames"].append(frame)
            release["largest"] = max(release["largest"], release["amount"])

    names, joint_names, still_names, joints, carry_skip, removed_curves, removed_handlers = _collect_joints_and_clean(
        bpy, armature, action, spring, handler, a)

    first, last = scene.frame_start, scene.frame_end
    fps = scene.render.fps / scene.render.fps_base
    step = 1.0 / a.rate
    spring.enable_animation = True
    bpy.context.view_layer.objects.active = armature
    scene.frame_set(first)
    conditions = bake_conditions(armature, spring, overrides, a, cuts, carried_frames)
    if releases:                                          # 最初のコマの姿勢で、壁の大きさを一度に合わせる
        update_releases(None, first)
    bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
    state_joints = [joint for item in spring.springs for joint in item.joints]
    moving = set(joint_names) | {child.name for bone in joints for child in bone.children_recursive}
    body = [bone.name for bone in armature.pose.bones if bone.name not in moving] if a.state or a.resume else []
    state = SpringState(joint_names, [joint.node.bone_name for joint in state_joints], len(releases), fps, a.rate, conditions, body)

    def body_motion(count):
        """最初のコマから count コマの、体の骨の行列。"""
        rows = []
        for frame in range(first, first + count):
            scene.frame_set(frame)
            rows.append(body_matrices(armature, body))
        return rows

    def remember(frame, steps, base):
        states = [joint.animation_state for joint in state_joints]
        state.add(frame, steps, base, [list(bone.rotation_quaternion) for bone in joints],
                  [[list(s.previous_world_translation), list(s.current_world_translation)] for s in states],
                  [s.initialized_as_tail for s in states], [[float(r["on"]), r["amount"]] for r in releases], body_matrices(armature, body))

    begin = (_restore_resume_state(bpy, scene, state, a, first, last, joints, still_names, releases, state_joints, body_motion, update_releases)
             if a.resume else None)
    started = time.time()
    # 刻みの間は画面の更新をしない（アドオンがコマ送りのときに進めるのと同じ。メッシュの計算を避けて速くする）
    for _ in range(int(round(a.settle / step)) if begin is None else 0):
        handler.update_pose_bone_rotations(bpy.context, step)
    total_steps, carried = _bake_frames(
        bpy, scene, armature, spring, handler, a, first, last, fps, step, cuts, cut_settle,
        carried_frames, carry_bone, carry_skip, joints, still_names, releases, update_releases, state, begin, remember, Vector)
    if a.state:
        os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
        state.save(a.state)
    spring.enable_animation = False                       # 以後は焼いたキーで動く
    release_report = _cleanup_releases(bpy, armature, spring, releases, colliders_at_start, groups_at_start)
    for name in still_names:                              # 動かさない部位は、骨を初期の向きのままにする
        armature.pose.bones[name].rotation_quaternion = IDENTITY
    for handlers, function in removed_handlers:           # 止めていたアドオンの計算を元に戻す
        handlers.append(function)
    scene.frame_set(first)

    out = os.path.abspath(a.out_blend)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out, copy=True, compress=True)
    report = {"schema_version": "model3d-vrm-bake-springs/0.1", "blender": bpy.app.version_string, "armature": armature.name,
              "action": action.name, "frames": [first, last], "fps": fps, "rate": a.rate, "settle_s": a.settle,
              "springs": names, "joints": len(joints), "still_joints": len(still_names), "steps": total_steps,
              "removed_curves": removed_curves, "overridden": overridden, "cuts": cuts,
              "cut_settle_s": cut_settle if cuts else None,
              "carried_frames": [carried[0], carried[-1], len(carried)] if carried else [], "carry_bone": carry_bone or None,
              "carry_skip": carry_skip, "released_walls": release_report,
              **({"resumed_from": begin} if begin is not None else {}),
              "colliders": [colliders_at_start, len(spring.colliders)], "bake_seconds": round(time.time() - started, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"joints": len(joints), "steps": total_steps, "out_blend": out}))


if __name__ == "__main__":
    main()
