"""Blender の中で動かす: 整えた 70 点（motion.prepare_keypoints の points）を、Mixamo 式の骨を持つキャラへ移す。

    blender --background --factory-startup --python retarget.py -- --points points.npz --character rig.blend \
        --out-blend out.blend --pose pose.npz --report report.json [--pitch0 35] [--foot-yaw heel] [--resolve] [--smooth-arms]

骨の向きの決め方（リポジトリ外の 32 秒の試作で使った手順。骨の名前は --bone-prefix + Mixamo の名前）:
- 腰: 股関節の左右と、腰の中心 → 肩の中心の上向きで向きを決める。位置は、踊り手の脚の長さとキャラの脚の長さの比で縮めた腰の中心
- 背骨 3 本: 上向きに沿わせ、左右は腰と肩の左右を 2:1・1:2・0:1 で混ぜる
- 首と頭: 両耳と鼻から顔の上向きと左右を取る。頭の上下の基準角 pitch0（既定はクリップの中央値）を引く
- 腕: 上腕を肘へ、前腕を手首へ向ける。ひねりは、肘の曲がり具合で「前腕の向き」と「手の左右（人差し指→小指の付け根）」を混ぜる
- 指: 各指の 3 本の骨を、点の並び（付け根 → 第 2 → 第 1 → 先）に沿わせる
- 脚: キャラの太もも・脛の長さで、縮めた足首の位置へ IK で届かせる（膝の向きは点の膝）。接地のコマ（stance）は足を床に平らに置く
- 足の向き: toes は親指 → 小指の線、heel はかかと → つま先の向きで決める
接地の重み（stance）があれば、接地中の足首の高さの中央値をキャラの足首の高さに合わせて床を決める。
--resolve は、手・前腕が胴の面の内側に入ったコマで、肘を外へ振るか手首を外へ押して直す（BVH の光線で内外を見る）。
--smooth-arms は、直したコマの前後で、肩から見た肘と手首の通り道をならす（直しはコマごとに入るので腕が跳ねる）。
--skip-vertices の npz の真偽の配列は、すべて合わせて「胴の面として数えない頂点」にする（髪の前に手があるだけで内側と判定しない）。
頂点の数が合うメッシュにだけ当てる。

出力: --out-blend（骨に動きを打った .blend。シーンの model3d_points_frames に、各コマが points の何コマ目かを残す）、
--pose（コマごとの骨の行列。names・rest・tail・pose・world・frames の npz）、--report（JSON）。
**検証**: 本物の Blender 4.5.15 で、試作と同じ入力から同じ骨の行列になることを確かめた（docs/model3d.md）。CI には Blender が無い。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

try:   # パッケージとして読むとき（テスト）
    from . import rig_names
except ImportError:   # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rig_names

# 移し替えが要る骨と、あれば使う骨（Mixamo の名前。--bone-prefix を前に付ける）。どれも骨の役割（model3d/semantic.py の
# MIXAMO_ROLES）を持つ
REQUIRED_BONES = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg",
                  "LeftFoot", "RightArm", "RightForeArm", "RightHand", "RightUpLeg", "RightLeg", "RightFoot")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
OPTIONAL_BONES = tuple(f"{side}Hand{finger}{k}" for side in ("Left", "Right") for finger in FINGERS for k in (1, 2, 3)) + \
    ("LeftToeBase", "RightToeBase", "LeftToe_End", "RightToe_End")


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="retarget.py")
    ap.add_argument("--points", required=True, help="motion.prepare_keypoints の points（npz の points・stance）")
    ap.add_argument("--character", required=True, help="Mixamo 式の骨と重みの入った .blend")
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--pose", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--frames", default="", help="a:b[:step] か 0,5,9（既定は全部）")
    ap.add_argument("--bone-prefix", default="mixamorig:")
    rig_names.add_arguments(ap)
    ap.add_argument("--pitch0", type=float, default=None, help="頭の上下の基準角（度）。既定はクリップの中央値")
    ap.add_argument("--head-dpitch", default="", help="コマごとの頭の上下の追加（npz の dpitch_deg、度）")
    ap.add_argument("--foot-yaw", choices=("toes", "heel"), default="toes")
    ap.add_argument("--skip-vertices", default="", help="胴の面として数えない頂点の真偽の配列の npz")
    ap.add_argument("--resolve", action="store_true")
    ap.add_argument("--smooth-arms", action="store_true")
    ap.add_argument("--transport-forearm", action="store_true", help="肘の曲げと一緒に前腕のひねりの基準も回す")
    ap.add_argument("--check", action="store_true", help="コマごとの刺さり・頭と胸の角度・腕のひねりの跳びを報告に残す")
    ap.add_argument("--fps", type=int, default=30)
    return ap.parse_args(argv)


def skip_masks(named, sizes):
    """skip_vertices の npz の真偽の配列（鍵 → 配列）を、メッシュごとの「胴の面として数えない頂点」にする（メッシュの名前 → 配列）。

    鍵がメッシュの名前なら、そのメッシュだけに当てる（頂点の数が違えば ValueError）。vrm.motion_rig の skip はこの形。
    名前でない鍵の配列は、前と同じく、すべての OR を頂点の数が合うメッシュに当てる（名前で当てたメッシュは除く）。
    その配列どうしの長さが違えば ValueError。"""
    masks = {}
    for name, mask in named.items():
        if name in sizes:
            if len(mask) != sizes[name]:
                raise ValueError(f"skip_vertices の {name} は {len(mask)} 頂点ぶんですが、メッシュ {name} は {sizes[name]} 頂点です")
            masks[name] = mask
    rest = [mask for name, mask in named.items() if name not in sizes]
    if rest:
        if len({len(mask) for mask in rest}) != 1:
            raise ValueError("skip_vertices のメッシュの名前でない鍵の配列は、同じ長さにしてください（違うメッシュならメッシュの名前を鍵に）")
        combined = np.logical_or.reduce(rest)
        for name, size in sizes.items():
            if name not in masks and size == len(combined):
                masks[name] = combined
    return masks


def report_focal(data):
    """motion.prepare_keypoints は焦点距離の欠測を NaN にする。JSON では配列がないときと同じ null。"""
    if "focal" not in data:
        return None
    value = float(data["focal"])
    return None if math.isnan(value) else value


def frame_list(spec, total):
    if not spec:
        return list(range(total))
    if "," in spec:
        return [int(x) for x in spec.split(",")]
    parts = [int(x) for x in spec.split(":")]
    return list(range(parts[0], min(parts[1], total), parts[2] if len(parts) > 2 else 1))


PARTS_B = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftUpLeg", "RightUpLeg")
ARMS = {"Left": {"S": 5, "E": 7, "W": 62, "base": {"Thumb": 42, "Index": 46, "Middle": 50, "Ring": 54, "Pinky": 58}},
        "Right": {"S": 6, "E": 8, "W": 41, "base": {"Thumb": 21, "Index": 25, "Middle": 29, "Ring": 33, "Pinky": 37}}}
LEGS = {"Left": {"H": 9, "K": 11, "A": 13, "BT": 15, "ST": 16, "HL": 17},
        "Right": {"H": 10, "K": 12, "A": 14, "BT": 18, "ST": 19, "HL": 20}}
FLOOR_BONES = (("LeftToeBase", 0.010), ("RightToeBase", 0.010), ("LeftToe_End", 0.013), ("RightToe_End", 0.013),
               ("LeftFoot", 0.085), ("RightFoot", 0.085))   # 骨の高さから床までの目安（人の足）。無い骨は飛ばす
SIN25 = math.sin(math.radians(25))


def _seg_distance(p, s, e):
    s, e = np.array(s), np.array(e)
    ab = e - s
    u = np.clip(((p - s) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (s + u[:, None] * ab), axis=1)


def _blur_track(x):
    for _ in range(2):
        pad = np.r_[x[:2][::-1], x, x[-2:][::-1]]
        x = sum(w_ * pad[i_:i_ + len(x)] for i_, w_ in enumerate((1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16)))
    return x


def _pen_counts(pen):
    return {s_: {k_: int(sum(1 for d_, _ in pen[s_][k_] if d_ > 0.02)) for k_ in ("hand", "forearm")} for s_ in ("L", "R")}


class _Retargeter:
    """retarget.py の 1 回の実行状態（座標系・骨・刺さり検査・補正・書き出し）。"""

    def __init__(self, bpy, a, B, STANCE, Matrix, Quaternion, Vector, BVHTree):
        self.bpy, self.a, self.B, self.STANCE = bpy, a, B, STANCE
        self.Matrix, self.Quaternion, self.Vector, self.BVHTree = Matrix, Quaternion, Vector, BVHTree
        self.EX, self.EY, self.EZ = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        self.FWD = Vector((0, -1, 0))
        pitches = []
        for t in range(len(B)):
            fu, lat = self.head_up_raw(t)
            up = self.nz((self.V(t, 5) + self.V(t, 6)) / 2 - (self.V(t, 9) + self.V(t, 10)) / 2)
            pitches.append(self.signed_about(fu, up, lat))
        self.PITCH0 = float(np.median(pitches)) if a.pitch0 is None else float(a.pitch0)
        self.HDP = np.load(a.head_dpitch, allow_pickle=False)["dpitch_deg"] if a.head_dpitch else None

        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.character))
        self.arm, self.rig = rig_names.pick_armature(bpy.data.objects, a.armature), rig_names.bone_names(a)
        # キャラにもとからある動き（アクション・NLA）は外す。残すと、回転と腰の位置しか打ち直さないので、ほかの骨の位置などの
        # キーが新しい動きに混ざる。ドライバーはリグの仕組みなので残す
        self.cleared_animation = None
        if self.arm.animation_data is not None:
            ad = self.arm.animation_data
            self.cleared_animation = {"action": ad.action.name if ad.action else None, "nla_tracks": len(ad.nla_tracks)}
            ad.action = None
            for track in list(ad.nla_tracks):
                ad.nla_tracks.remove(track)
        self.meshes = rig_names.meshes_of(bpy.data.objects, self.arm, a.armature)
        self.pb = self.arm.pose.bones
        for b in self.pb:
            b.rotation_mode = "QUATERNION"
        self.AW = self.arm.matrix_world
        self.AWi = self.AW.inverted()
        self.AR = self.AW.to_3x3().normalized()
        self.ARi = self.AR.inverted()
        self.vl, self.sc = bpy.context.view_layer, bpy.context.scene
        missing = [self.N(n) for n in REQUIRED_BONES if self.N(n) not in self.pb]
        if missing:
            raise SystemExit(f"骨がありません（--bone-prefix を確かめてください）: {missing[:6]}")
        self.reset()
        self.vl.update()
        self.REST = {b.name: (self.AR @ b.matrix.to_3x3()).normalized() for b in self.pb}

        self.rest_hips = self.bw("Hips")
        char_torso = ((self.bw("LeftArm") + self.bw("RightArm")) / 2 - (self.bw("LeftUpLeg") + self.bw("RightUpLeg")) / 2).length
        src_torso = float(np.median(np.linalg.norm((B[:, 5] + B[:, 6]) / 2 - (B[:, 9] + B[:, 10]) / 2, axis=1)))
        self.S = char_torso / src_torso
        self.HM_REF = Vector(np.median((B[:, 9] + B[:, 10]) / 2, axis=0))
        # 脚はキャラの長さに合わせて足首の目標へ IK で届かせる（踊り手と脚の比が違うので、向きを写すだけだと足が浮いて滑る）
        self.THIGH = {s_: (self.bw(s_ + "Leg") - self.bw(s_ + "UpLeg")).length for s_ in ("Left", "Right")}
        self.SHIN = {s_: (self.bw(s_ + "Foot") - self.bw(s_ + "Leg")).length for s_ in ("Left", "Right")}
        src_leg = float(np.median(np.linalg.norm(B[:, 11] - B[:, 9], axis=1) + np.linalg.norm(B[:, 13] - B[:, 11], axis=1)))
        self.SL = (self.THIGH["Left"] + self.SHIN["Left"]) / src_leg
        char_ankle = float(self.bw("LeftFoot").z)        # 足首の床からの高さ
        # 接地中の足首の高さの差を引く（踊り手の靴のかかとなど）。stance があっても接地のコマが 1 つも無ければ、
        # 中央値が NaN になって全部の位置を壊すので、接地なしと同じく足の骨の高さで床を決める（下の dz）
        contact_z = (np.r_[B[STANCE[:, 0] > 0.5, 13, 2], B[STANCE[:, 1] > 0.5, 14, 2]] if STANCE is not None else np.zeros(0))
        self.HAS_CONTACT = len(contact_z) > 0
        self.ANKLE_Z0 = self.SL * float(np.median(contact_z)) - char_ankle if self.HAS_CONTACT else 0.0

        self.ORIGINAL_VIEW = {(ob.name, m.name): m.show_viewport for ob in self.meshes for m in ob.modifiers}
        self.KEEP_OFF = set()
        self.DOM, self.skipped, self.ARMV, self.SURF_FACES, self.REST_CO, self.YR = {}, {}, {}, {}, {}, {}

    def V(self, t, i):
        return self.Vector(self.B[t, i])

    def nz(self, v):
        return v.normalized() if v.length > 1e-9 else self.Vector((0, 0, 0))

    @staticmethod
    def perp(v, axis):
        ax = axis.normalized()
        return v - ax * v.dot(ax)

    def frame2(self, p, q):
        x = p.normalized()
        y = self.perp(q, x).normalized()
        z = x.cross(y)
        return self.Matrix((x, y, z)).transposed()

    def signed_about(self, v, ref, axis):
        ax = axis.normalized()
        v1, r1 = self.perp(v, ax).normalized(), self.perp(ref, ax).normalized()
        return math.degrees(math.atan2(ax.dot(r1.cross(v1)), r1.dot(v1)))

    def head_up_raw(self, t):
        em = (self.V(t, 3) + self.V(t, 4)) / 2
        lat = self.V(t, 3) - self.V(t, 4)
        fwd = self.V(t, 0) - em
        return self.nz(fwd.cross(lat)), lat

    def head_up(self, t):
        fu, lat = self.head_up_raw(t)
        return self.Quaternion(lat.normalized(), math.radians(-self.PITCH0)) @ fu, lat

    def N(self, n):
        return self.rig + n

    def reset(self):
        for b in self.pb:
            b.rotation_quaternion = self.Quaternion()
            b.location = self.Vector()

    def bw(self, n, end="head"):
        b = self.pb[self.N(n)]
        return self.AW @ (b.head if end == "head" else b.tail)

    def cur_rot(self, name):
        return (self.AR @ self.pb[self.N(name)].matrix.to_3x3()).normalized()

    def to_char(self, v):
        return self.Vector((self.rest_hips.x + self.SL * (v.x - self.HM_REF.x),
                            self.rest_hips.y + self.SL * (v.y - self.HM_REF.y),
                            self.SL * v.z - self.ANKLE_Z0))

    def restore_view(self, collision=True):
        for ob in self.meshes:
            for m in ob.modifiers:
                m.show_viewport = self.ORIGINAL_VIEW[(ob.name, m.name)] and not (collision and (ob.name, m.name) in self.KEEP_OFF)
        self.vl.update()

    def _evaluated_vertices(self, ob):
        ev = ob.evaluated_get(self.bpy.context.evaluated_depsgraph_get())
        count = len(ev.to_mesh().vertices)
        ev.to_mesh_clear()
        return count

    def _dom_groups(self, ob):
        names = {g.index: self.rig.mixamo(g.name) for g in ob.vertex_groups}
        out = []
        for v in ob.data.vertices:
            gs = [(g.weight, names[g.group]) for g in v.groups if g.weight > 0]
            out.append(max(gs)[1] if gs else "")
        return out

    def _hand_end(self, side):
        """手の先: 中指の 3 本目の骨の先。指の骨が無いリグでは手の骨の先"""
        return self.bw(side + "HandMiddle3", "tail") if self.N(side + "HandMiddle3") in self.pb else self.bw(side + "Hand", "tail")

    def _eval_co(self, ob):
        dg = self.bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.array([tuple(ob.matrix_world @ v.co) for v in me.vertices])
        ev.to_mesh_clear()
        return co

    def _bone_frame(self, n):
        return np.array(self.cur_rot(n)), np.array(self.bw(n))

    def setup_collision(self):
        if not (self.a.resolve or self.a.check):
            return
        for ob in self.meshes:
            if self._evaluated_vertices(ob) != len(ob.data.vertices):
                for m in ob.modifiers:
                    if m.type != "ARMATURE" and m.show_viewport:
                        m.show_viewport = False
                        self.KEEP_OFF.add((ob.name, m.name))
                self.vl.update()
                if self._evaluated_vertices(ob) != len(ob.data.vertices):
                    raise SystemExit(f"{ob.name}: 頂点の数が評価で変わるので、刺さりの計算ができません（resolve・check を外してください）")
        self.DOM = {ob.name: self._dom_groups(ob) for ob in self.meshes}
        if self.a.skip_vertices:
            with np.load(self.a.skip_vertices, allow_pickle=False) as data:
                named = {k: data[k].astype(bool) for k in data.files if data[k].dtype == bool}
            try:
                masks = skip_masks(named, {ob.name: len(self.DOM[ob.name]) for ob in self.meshes})
            except ValueError as error:
                raise SystemExit(str(error)) from error
            for name, skip in masks.items():
                self.DOM[name] = ["" if skip[i] else g for i, g in enumerate(self.DOM[name])]
                self.skipped[name] = int(skip.sum())
        for ob in self.meshes[:2]:
            lst = [(i, "L" if g.startswith("Left") else "R", "forearm" if "ForeArm" in g else "hand")
                   for i, g in enumerate(self.DOM[ob.name]) if ("ForeArm" in g or "Hand" in g)]
            self.ARMV[ob.name] = {"idx": np.array([x[0] for x in lst], dtype=int), "side": np.array([x[1] for x in lst]),
                                  "kind": np.array([x[2] for x in lst])}
        self.SURF_FACES = {ob.name: [list(p.vertices) for p in ob.data.polygons if all(self.DOM[ob.name][i] in PARTS_B for i in p.vertices)]
                           for ob in self.meshes}
        self.REST_CO = {ob.name: self._eval_co(ob) for ob in self.meshes}
        for ob in self.meshes[:2]:   # 袖の布は前腕の骨に付いていても腕ではないので、検査は腕そのものの頂点だけにする
            A_ = self.ARMV[ob.name]
            if not len(A_["idx"]):
                continue
            P_ = self.REST_CO[ob.name][A_["idx"]]
            keep_ = np.zeros(len(P_), bool)
            for s_, side in (("L", "Left"), ("R", "Right")):
                near_ = (_seg_distance(P_, self.bw(side + "ForeArm"), self.bw(side + "Hand")) < 0.06) | \
                        (_seg_distance(P_, self.bw(side + "Hand"), self._hand_end(side)) < 0.09)
                keep_ |= (A_["side"] == s_) & near_
            self.ARMV[ob.name] = {k_: v_[keep_] for k_, v_ in A_.items()}
        for n in PARTS_B:
            R, o = self._bone_frame(n)
            pts = [self.REST_CO[ob.name][[i for i, g in enumerate(self.DOM[ob.name]) if g == n]] for ob in self.meshes]
            pts = [p_ for p_ in pts if len(p_)]
            if not pts:
                continue
            P = (np.vstack(pts) - o) @ R
            self.YR[n] = (float(P[:, 1].min()), float(P[:, 1].max()))

    def pen_scan(self):
        """各側・各種類（hand/forearm）について、内側に入った頂点の (深さ, 外向き) の一覧"""
        cos = {ob.name: self._eval_co(ob) for ob in self.meshes}
        allco, polys = [], []
        for ob in self.meshes:
            off = len(allco)
            allco += [self.Vector(c) for c in cos[ob.name]]
            polys += [[i + off for i in f] for f in self.SURF_FACES[ob.name]]
        bvh = self.BVHTree.FromPolygons(allco, polys)
        frames = {n: self._bone_frame(n) for n in PARTS_B if n in self.YR}
        out = {"L": {"hand": [], "forearm": []}, "R": {"hand": [], "forearm": []}}
        for obn, A in self.ARMV.items():
            pts = cos[obn][A["idx"]]
            best_rad = np.full(len(pts), np.inf)
            axis_pt = np.zeros_like(pts)
            for n, (R, o) in frames.items():
                L = (pts - o) @ R
                rad = np.hypot(L[:, 0], L[:, 2])
                ok = (L[:, 1] >= self.YR[n][0]) & (L[:, 1] <= self.YR[n][1]) & (rad < 0.30) & (rad < best_rad)
                best_rad[ok] = rad[ok]
                axis_pt[ok] = o + (L[ok, 1:2] * R[:, 1][None, :])
            for j in np.where(np.isfinite(best_rad) & (best_rad > 1e-4))[0]:
                p_ = self.Vector(pts[j])
                d = self.nz(p_ - self.Vector(axis_pt[j]))
                hit = bvh.ray_cast(p_ + d * 1e-4, d, 0.30)
                if hit[0] is not None:
                    out[A["side"][j]][A["kind"][j]].append((hit[3], d))
        return out

    def set_rot(self, name, Rw, pos=None):
        b = self.pb[self.N(name)]
        cur = b.matrix.copy()
        tr = cur.translation if pos is None else self.AWi @ pos
        b.matrix = self.Matrix.Translation(tr) @ (self.ARi @ Rw).to_4x4()
        self.vl.update()

    def aim(self, name, d, pole=None, pole_rest=None):
        if d.length < 1e-9:
            return
        y = d.normalized()
        if pole is None or self.perp(pole, y).length < 1e-6:
            Rc = self.cur_rot(name)
            q = (Rc @ self.EY).rotation_difference(y)
            self.set_rot(name, q.to_matrix() @ Rc)
            return
        pl = self.REST[self.N(name)].transposed() @ pole_rest
        yl = self.EY
        zl = self.perp(pl, yl).normalized()
        xl = yl.cross(zl)
        L = self.Matrix((xl, yl, zl)).transposed()
        zt = self.perp(pole, y).normalized()
        xt = y.cross(zt)
        self.set_rot(name, self.Matrix((xt, y, zt)).transposed() @ L.transposed())

    def full(self, name, ta, tb, ra, rb, pos=None):
        self.set_rot(name, self.frame2(ta, tb) @ self.frame2(ra, rb).transposed() @ self.REST[self.N(name)], pos)

    @staticmethod
    def bendw(d1, d2):
        if d1.length < 1e-9 or d2.length < 1e-9:
            return 0.0
        return min(1.0, math.sin(d1.angle(d2)) / SIN25)

    def side_pole(self, name):
        return self.cur_rot(name) @ (self.REST[self.N(name)].transposed() @ self.FWD)

    def _pose_arms(self, t):
        for side, k in ARMS.items():
            sh, el, wr = self.V(t, k["S"]), self.V(t, k["E"]), self.V(t, k["W"])
            bs = k["base"]
            assert isinstance(bs, dict)
            idx3, mid3, pnk3 = self.V(t, bs["Index"] + 3), self.V(t, bs["Middle"] + 3), self.V(t, bs["Pinky"] + 3)
            dU, dF = el - sh, wr - el
            handlat = idx3 - pnk3
            w = self.bendw(dU, dF)
            self.aim(side + "Arm", dU, self.nz(self.nz(self.perp(dF, dU)) * w + self.nz(self.perp(handlat, dU)) * (1 - w)), self.FWD)
            Rf = self.cur_rot(side + "ForeArm")
            ref = Rf @ (self.REST[self.N(side + "ForeArm")].transposed() @ self.FWD)
            if self.a.transport_forearm and dF.length > 1e-9:
                # 肘が直角をまたぐと、元の基準を新しい前腕に垂直な面へ投影した成分がゼロを通って逆転し得る。
                # 親から受け継いだ骨の長手方向 (+Y) を目標へ向ける最短回転で、基準も運んでから投影する。
                ref = (Rf @ self.EY).rotation_difference(dF) @ ref
            pc = self.perp(ref, dF)
            ph = self.perp(handlat, dF)
            if pc.length < 1e-6:
                pf = ph
            elif ph.length < 1e-6:
                pf = pc
            else:
                pc, ph = pc.normalized(), ph.normalized()
                pf = pc + ph if pc.dot(ph) > -0.9 else pc
            self.aim(side + "ForeArm", dF, pf, self.FWD)
            self.aim(side + "Hand", mid3 - wr, handlat, self.FWD)
            for fn, b0 in bs.items():
                if self.N(side + "Hand" + fn + "1") not in self.pb:
                    continue
                tip, f1, f2, f3 = self.V(t, b0), self.V(t, b0 + 1), self.V(t, b0 + 2), self.V(t, b0 + 3)
                self.aim(side + "Hand" + fn + "1", f2 - f3)
                self.aim(side + "Hand" + fn + "2", f1 - f2)
                self.aim(side + "Hand" + fn + "3", tip - f1)

    def _pose_legs(self, t):
        for side, k in LEGS.items():
            hp_, kn, an = self.V(t, k["H"]), self.V(t, k["K"]), self.V(t, k["A"])
            bt, st, hl = self.V(t, k["BT"]), self.V(t, k["ST"]), self.V(t, k["HL"])
            ffwd = (bt + st) / 2 - hl
            H_ = self.bw(side + "UpLeg")
            A_ = self.to_char(an)
            l1, l2 = self.THIGH[side], self.SHIN[side]
            dv = A_ - H_
            L_ = min(max(dv.length, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
            dn = dv.normalized()
            pole = self.perp(kn - (hp_ + an) / 2, dn)
            pole = pole.normalized() if pole.length > 1e-4 else self.nz(self.perp(self.FWD, dn))
            x_ = (l1 * l1 - l2 * l2 + L_ * L_) / (2 * L_)
            h_ = math.sqrt(max(l1 * l1 - x_ * x_, 0.0))
            Kn_ = H_ + dn * x_ + pole * h_
            dT, dS = Kn_ - H_, H_ + dn * L_ - Kn_
            w = self.bendw(dT, dS)
            if self.STANCE is not None:                       # 接地中は足を床に平らに置く
                wf = float(self.STANCE[t, 0 if side == "Left" else 1])
                ffwd = self.Vector((ffwd.x, ffwd.y, ffwd.z * (1 - wf)))
                bt = self.Vector((bt.x, bt.y, bt.z * (1 - wf) + hl.z * wf))
                st = self.Vector((st.x, st.y, st.z * (1 - wf) + hl.z * wf))
            self.aim(side + "UpLeg", dT, self.nz(self.nz(self.perp(-dS, dT)) * w + self.nz(self.perp(ffwd, dT)) * (1 - w)), self.FWD)
            self.aim(side + "Leg", dS, self.perp(ffwd, dS), self.FWD)
            lat = (st - bt) if side == "Left" else (bt - st)    # 足の左右の軸（親指→小指。左足と右足で同じ向きになる）
            if self.a.foot_yaw == "heel":
                lat_h2 = self.EZ.cross(ffwd)                    # かかと→つま先と上向きから左右の軸（足は横に傾けない）
                if lat_h2.length > 1e-6:
                    lat = lat_h2
            self.full(side + "Foot", lat, ffwd, self.EX, self.FWD)

    def pose_frame(self, t):
        self.reset()
        self.vl.update()
        lh, rh, ls, rs = self.V(t, 9), self.V(t, 10), self.V(t, 5), self.V(t, 6)
        hm, sm = (lh + rh) / 2, (ls + rs) / 2
        up = self.nz(sm - hm)
        lat_h, lat_s = lh - rh, ls - rs
        self.full("Hips", lat_h, up, self.EX, self.EZ, pos=self.to_char(hm))
        self.aim("Spine", up, self.nz(lat_h * (2 / 3) + lat_s * (1 / 3)), self.EX)
        self.aim("Spine1", up, self.nz(lat_h * (1 / 3) + lat_s * (2 / 3)), self.EX)
        self.full("Spine2", lat_s, up, self.EX, self.EZ)
        hu, lat_e = self.head_up(t)
        self.aim("Neck", self.nz(up + hu), self.nz(self.nz(lat_s) + self.nz(lat_e)), self.EX)
        self.full("Head", lat_e, hu, self.EX, self.EZ)
        if self.HDP is not None:
            hb_ = self.pb[self.N("Head")]
            hb_.rotation_quaternion = hb_.rotation_quaternion @ self.Quaternion((1, 0, 0), math.radians(float(self.HDP[t])))
            self.vl.update()
        self._pose_arms(t)
        self._pose_legs(t)

    def apply_floor_shift(self, fr):
        if self.HAS_CONTACT:
            return 0.0                                    # 接地があるときは足首の高さで床に合わせ済み
        lows = []
        for k in range(1, len(fr) + 1):
            self.sc.frame_set(k)
            lows.append(min(self.bw(n).z - offset for n, offset in FLOOR_BONES if self.N(n) in self.pb))
        dz = -float(np.percentile(lows, 5))
        if dz:
            for k in range(1, len(fr) + 1):
                self.sc.frame_set(k)
                hp = self.pb[self.N("Hips")]
                m = hp.matrix.copy()
                m.translation = self.AWi @ ((self.AW @ m.translation) + self.Vector((0, 0, dz)))
                hp.matrix = m
                self.vl.update()
                hp.keyframe_insert("location", frame=k)
        return dz

    def _resolve_frame(self, k):
        log = []
        for s_, side in (("L", "Left"), ("R", "Right")):
            for it in range(8):
                self.sc.frame_set(k)
                self.vl.update()
                P = self.pen_scan()
                hin = [x for x in P[s_]["hand"] if x[0] > 0.02]
                fin = [x for x in P[s_]["forearm"] if x[0] > 0.02]
                if len(hin) < 20 and len(fin) < 10:
                    break
                Sh, E, W = self.bw(side + "Arm"), self.bw(side + "ForeArm"), self.bw(side + "Hand")
                la, lb = (E - Sh).length, (W - E).length
                Rh = self.cur_rot(side + "Hand")
                pa, pfo = self.side_pole(side + "Arm"), self.side_pole(side + "ForeArm")
                if len(fin) >= 10 and len(fin) * 4 >= len(hin):
                    # 前腕が内側：肩〜手首の軸のまわりに肘を外へ振る（手首の位置はそのまま）
                    d = self.nz(sum((x[1] * x[0] for x in fin), self.Vector()))
                    ax = self.nz(W - Sh)
                    c = Sh + ax * (E - Sh).dot(ax)
                    r = E - c
                    ang = math.radians(12) * (1 if ax.dot(r.cross(d)) > 0 else -1)
                    E2, W2, mode = c + self.Quaternion(ax, ang) @ r, W, "swing_elbow"
                else:
                    # 手が内側：手首を外へ押し出し、肩〜肘を解き直す（肘は今の曲げの向きを保つ）
                    d = self.nz(sum((x[1] * x[0] for x in hin), self.Vector()))
                    push = float(np.percentile([x[0] for x in hin], 75)) + 0.01
                    dv = W + d * push - Sh
                    L = min(max(dv.length, abs(la - lb) + 1e-4), la + lb - 1e-4)
                    dn = dv.normalized()
                    pole = self.perp(E - Sh, dn)
                    pole = pole.normalized() if pole.length > 1e-6 else self.nz(self.perp(self.FWD, dn))
                    x_ = (la * la - lb * lb + L * L) / (2 * L)
                    h = math.sqrt(max(la * la - x_ * x_, 0.0))
                    E2, W2, mode = Sh + dn * x_ + pole * h, Sh + dn * L, "push_wrist"
                self.aim(side + "Arm", E2 - Sh, pa, self.FWD)
                self.aim(side + "ForeArm", W2 - self.bw(side + "ForeArm"), pfo, self.FWD)
                self.set_rot(side + "Hand", Rh)
                for nm in (side + "Arm", side + "ForeArm", side + "Hand"):
                    self.pb[self.N(nm)].keyframe_insert("rotation_quaternion", frame=k)
                log.append({"side": s_, "it": it, "mode": mode, "hand_in": len(hin), "fore_in": len(fin)})
        return log

    def _smooth_arms(self, fr, rlog, info):
        # 補正はコマごとに別々に入るので腕が跳ねる。補正した区間の前後だけ、肩から見た肘と手首の通り道をならして解き直す
        n_ = len(fr)
        near = np.zeros(n_)
        for t_ in rlog:
            near[fr.index(t_)] = 1.0
        kern = np.array([1, 2, 3, 2, 1]) / 3.0
        # 中央の n_ 個を切り出す（5 コマ以上では mode="same" と同じ。それより短いと same は 5 個を返すので切る）
        wgt = np.clip(np.convolve(near, kern, mode="full")[2:2 + n_], 0, 1)
        for _s, side in (("L", "Left"), ("R", "Right")):
            Sp, Ep, Wp = [], [], []
            for k in range(1, n_ + 1):
                self.sc.frame_set(k)
                self.vl.update()
                Sp.append(list(self.bw(side + "Arm")))
                Ep.append(list(self.bw(side + "ForeArm")))
                Wp.append(list(self.bw(side + "Hand")))
            Sp, Ep, Wp = np.array(Sp), np.array(Ep), np.array(Wp)
            eN = (Ep - Sp) * (1 - wgt)[:, None] + _blur_track(Ep - Sp) * wgt[:, None]
            wN = (Wp - Sp) * (1 - wgt)[:, None] + _blur_track(Wp - Sp) * wgt[:, None]
            la = float(np.median(np.linalg.norm(Ep - Sp, axis=1)))
            lb = float(np.median(np.linalg.norm(Wp - Ep, axis=1)))
            for k in range(1, n_ + 1):
                if wgt[k - 1] < 0.01:
                    continue
                self.sc.frame_set(k)
                self.vl.update()
                Sh = self.bw(side + "Arm")
                E_t, W_t = Sh + self.Vector(eN[k - 1]), Sh + self.Vector(wN[k - 1])
                dv = W_t - Sh
                L = min(max(dv.length, abs(la - lb) + 1e-4), la + lb - 1e-4)
                dn = dv.normalized()
                pole = self.perp(E_t - Sh, dn)
                pole = pole.normalized() if pole.length > 1e-6 else self.nz(self.perp(self.FWD, dn))
                x_ = (la * la - lb * lb + L * L) / (2 * L)
                h = math.sqrt(max(la * la - x_ * x_, 0.0))
                E2, W2 = Sh + dn * x_ + pole * h, Sh + dn * L
                Rh = self.cur_rot(side + "Hand")
                pa, pfo = self.side_pole(side + "Arm"), self.side_pole(side + "ForeArm")
                self.aim(side + "Arm", E2 - Sh, pa, self.FWD)
                self.aim(side + "ForeArm", W2 - self.bw(side + "ForeArm"), pfo, self.FWD)
                self.set_rot(side + "Hand", Rh)
                for nm in (side + "Arm", side + "ForeArm", side + "Hand"):
                    self.pb[self.N(nm)].keyframe_insert("rotation_quaternion", frame=k)
        info["smoothed_arm_frames"] = int((wgt >= 0.01).sum())

    def run_resolve(self, fr, info):
        before, rlog = {}, {}
        for k, t in enumerate(fr, start=1):
            self.sc.frame_set(k)
            self.vl.update()
            before[t] = _pen_counts(self.pen_scan())
            if max(before[t]["L"]["hand"], before[t]["R"]["hand"]) >= 20 or max(before[t]["L"]["forearm"], before[t]["R"]["forearm"]) >= 10:
                rlog[t] = self._resolve_frame(k)
            if k % 40 == 0:
                print("resolve", k, "/", len(fr), flush=True)
        info["resolve"] = {"frames_fixed": len(rlog), "log": {str(t_): v for t_, v in rlog.items()}}
        info["before"] = {str(t_): v for t_, v in before.items()}
        if self.a.smooth_arms and rlog and len(fr) >= 2:
            self._smooth_arms(fr, rlog, info)

    def run_check(self, fr):
        prev, rows = None, []
        for k, t in enumerate(fr, start=1):
            self.sc.frame_set(k)
            self.vl.update()
            P = self.pen_scan()
            c_ = _pen_counts(P)
            dmax = {s_: max([x[0] for kk in ("hand", "forearm") for x in P[s_][kk]] + [0.0]) for s_ in ("L", "R")}
            ch, hd = self.cur_rot("Spine2") @ self.EY, self.cur_rot("Head") @ self.EY
            hu, _ = self.head_up(t)
            up = self.nz((self.V(t, 5) + self.V(t, 6)) / 2 - (self.V(t, 9) + self.V(t, 10)) / 2)
            cur = {s_: (self.cur_rot(sd + "Arm") @ self.EY, self.side_pole(sd + "Arm")) for s_, sd in (("L", "Left"), ("R", "Right"))}
            tj = {}
            for s_ in ("L", "R"):
                if prev is None:
                    tj[s_] = 0.0
                    continue
                d0, p0 = prev[s_]
                d1, p1 = cur[s_]
                p0r = d0.rotation_difference(d1) @ p0
                tj[s_] = abs(self.signed_about(p1, p0r, d1))
            prev = cur
            rows.append({"frame": t, "n2cm": c_, "depth_max_cm": {s_: round(v * 100, 1) for s_, v in dmax.items()},
                         "head_vs_chest": round(math.degrees(ch.angle(hd)), 1),
                         "src_head_vs_torso": round(math.degrees(up.angle(hu)), 1),
                         "twist_jump": {s_: round(v, 1) for s_, v in tj.items()}})
        summary = {"frames": len(rows),
                   "hand_in_ge20": {"L": sum(r["n2cm"]["L"]["hand"] >= 20 for r in rows),
                                    "R": sum(r["n2cm"]["R"]["hand"] >= 20 for r in rows)},
                   "forearm_in_ge10": {"L": sum(r["n2cm"]["L"]["forearm"] >= 10 for r in rows),
                                       "R": sum(r["n2cm"]["R"]["forearm"] >= 10 for r in rows)},
                   "head_vs_chest_max": max(r["head_vs_chest"] for r in rows),
                   "twist_jump_max": {"L": max(r["twist_jump"]["L"] for r in rows),
                                      "R": max(r["twist_jump"]["R"] for r in rows)},
                   "twist_jump_over45": [r["frame"] for r in rows if max(r["twist_jump"].values()) > 45]}
        return summary, rows

    def export_pose(self, fr):
        for o in self.meshes:                            # 骨の行列だけを読むので、変形は止める
            for m in o.modifiers:
                m.show_viewport = False
        names = [b.name for b in self.pb]
        rest = np.array([np.array(self.arm.data.bones[n].matrix_local) for n in names], np.float64)
        tail = np.array([np.array(self.arm.data.bones[n].tail_local) for n in names], np.float64)
        pose = np.zeros((len(fr), len(names), 4, 4), np.float64)
        for k in range(1, len(fr) + 1):
            self.sc.frame_set(k)
            self.vl.update()
            for j, b in enumerate(self.pb):
                pose[k - 1, j] = np.array(b.matrix)
        os.makedirs(os.path.dirname(os.path.abspath(self.a.pose)), exist_ok=True)
        with open(self.a.pose, "wb") as stream:
            np.savez(stream, names=np.array(names), rest=rest, tail=tail, pose=pose, world=np.array(self.arm.matrix_world),
                     frames=np.array(fr))
        self.restore_view(collision=False)               # 保存するキャラのモディファイアは元の表示に戻す
        self.bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(self.a.out_blend))
        return names


def main(argv=None):
    import bpy  # Blender の中でだけ使える
    from mathutils import Matrix, Quaternion, Vector
    from mathutils.bvhtree import BVHTree

    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    with np.load(a.points, allow_pickle=False) as data:
        B = data["points"].astype(float)
        STANCE = data["stance"].astype(float) if "stance" in data.files else None
        focal = report_focal(data)
    fr = frame_list(a.frames, len(B))

    rt = _Retargeter(bpy, a, B, STANCE, Matrix, Quaternion, Vector, BVHTree)
    rt.setup_collision()
    for o in rt.meshes:
        for m in o.modifiers:
            m.show_viewport = False
    rt.sc.render.fps = a.fps
    rt.sc.frame_start = 1
    rt.sc.frame_end = len(fr)
    rt.sc["model3d_points_frames"] = [int(t) for t in fr]   # 各コマが points の何コマ目か（後の工程が接地の印を合わせる）
    for k, t in enumerate(fr, start=1):
        rt.pose_frame(t)
        for b in rt.pb:
            b.keyframe_insert("rotation_quaternion", frame=k)
        rt.pb[rt.N("Hips")].keyframe_insert("location", frame=k)
    dz = rt.apply_floor_shift(fr)
    rt.restore_view(collision=True)                    # 刺さりの計算は、元のモディファイアで（頂点の数を変えるものは止めたまま）
    info = {"frames": len(fr), "first_frame": fr[0] if fr else None, "focal": focal, "pitch0_deg": rt.PITCH0, "scale": rt.S,
            "leg_scale": rt.SL, "floor_shift": dz, "floor_from": "stance" if rt.HAS_CONTACT else "foot_bones",
            "skipped_vertices": rt.skipped, "cleared_animation": rt.cleared_animation}
    if a.resolve:
        rt.run_resolve(fr, info)
    summary, rows = rt.run_check(fr) if a.check else (None, [])
    names = rt.export_pose(fr)
    report = {"schema_version": "model3d-retarget/0.1", "blender": bpy.app.version_string, "bone_prefix": a.bone_prefix,
              "foot_yaw": a.foot_yaw, "resolve": a.resolve, "smooth_arms": a.smooth_arms, "info": info,
              "check": {"summary": summary, "rows": rows} if a.check else None}
    if a.transport_forearm:
        report["transport_forearm"] = True
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
    print(json.dumps({"frames": len(fr), "bones": len(names), "out_blend": a.out_blend}))


if __name__ == "__main__":
    main()
