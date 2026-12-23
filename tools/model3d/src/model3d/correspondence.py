"""別の形・別の面の割り方のメッシュどうしの対応（CorrespondenceMap）と、それを使った値の移し替え。

役割（部品の組）と目印（同じ所を指す点の組）で相手を絞り、空間的に近いだけの対応は作らない。対応は「点の側（source）の頂点 → 面の側（target）の
三角形の上の位置」で持つ。値を受け取るメッシュを source にすると、どの頂点も値を 1 つ読める。逆向き（値を持つメッシュが source）では、値を
三角形の角へ配り、届かない頂点は決めずに残す。面が三角形でないメッシュの面の番号は、Mesh.triangles() で分けた三角形の番号（x_faces に残す）。
"""
import copy

import numpy as np

from . import checks, contracts
from .io import ToolError

SCHEMA = "model3d-correspondence/0.1"
ALIGN = ("none", "bounds", "similarity", "affine")
FEWEST = {"none": 0, "bounds": 0, "similarity": 3, "affine": 4}


def closest_on_triangles(p, a, b, c):
    """点 p と三角形 abc（どれも (K,3)）のいちばん近い点の重心座標 (K,3)。"""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp, cp = p - b, p - c
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    safe = np.where(np.abs(va + vb + vc) > 0, va + vb + vc, 1.0)
    v, w = vb / safe, vc / safe

    def ratio(x, y):
        return np.clip(x / np.where(np.abs(y) > 0, y, 1.0), 0, 1)
    cases = ((d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (d6 >= 0) & (d5 <= d6), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
             (vb <= 0) & (d2 >= 0) & (d6 <= 0), (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))
    zero, one, far = np.zeros_like(v), np.ones_like(v), ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    v = np.select(cases, (zero, one, zero, ratio(d1, d1 - d3), zero, 1 - far), v)
    w = np.select(cases, (zero, zero, one, zero, ratio(d2, d2 - d6), far), w)
    return np.stack([1 - v - w, v, w], 1)


def _blocks(points, size=128):
    """近い点どうしの番号の組（いちばん長い軸の真ん中で 2 つに分けていく）。"""
    stack, out = [np.arange(len(points))], []
    while stack:
        ids = stack.pop()
        if len(ids) <= size:
            out.append(ids)
            continue
        spread = points[ids]
        order = ids[np.argsort(spread[:, int(np.argmax(np.ptp(spread, axis=0)))], kind="stable")]
        stack += [order[:len(ids) // 2], order[len(ids) // 2:]]
    return out


def nearest_on_surface(points, corners, allowed=None, within=None):
    """点ごとの、いちばん近い三角形（corners は (T,3,3)）の番号・重心座標・距離。allowed(点の番号, 三角形の番号) は、使ってよい組の表。
    within（点ごとの距離）を渡すと、それより遠い面は見つけない。近い点の組ごとに、届く三角形だけを比べ、足りなければ範囲を広げる
    ので、答えは総当たりと同じ（同じ距離なら番号の小さい面）。無い点は番号 -1・距離 inf。"""
    index, where, distance = np.full(len(points), -1), np.zeros((len(points), 3)), np.full(len(points), np.inf)
    if not len(corners) or not len(points):
        return index, where, distance
    centre = corners.mean(1)
    reach = np.linalg.norm(corners - centre[:, None], axis=2).max(1)
    for ids in _blocks(points):
        middle = (points[ids].min(0) + points[ids].max(0)) / 2
        out = np.linalg.norm(points[ids] - middle, axis=1)
        far = np.linalg.norm(centre - middle, axis=1) - reach              # この組の真ん中から三角形までの、短くてもこれだけの距離
        everything = max(float(far.max()), 0.0)
        limit = np.full(len(ids), np.inf) if within is None else within[ids]
        radius = min(float(out.max() * 1.5 + np.maximum(far.min(), 0) + np.median(reach)), float((out + limit).max()))
        while len(ids):
            tris = np.flatnonzero(far <= radius)
            if len(tris):
                gap = np.linalg.norm(points[ids, None] - centre[tris][None], axis=2)
                usable = np.ones(gap.shape, bool) if allowed is None else allowed(ids, tris)
                gap = np.where(usable, gap, np.inf)
                bound = np.minimum(gap.min(1, keepdims=True), limit[:, None])
                row, tri = np.nonzero((gap - reach[tris] <= bound * (1 + 1e-12)) & np.isfinite(gap))
                if len(row):
                    p, abc = points[ids[row]], corners[tris[tri]]
                    weights = closest_on_triangles(p, abc[:, 0], abc[:, 1], abc[:, 2])
                    length = np.linalg.norm(p - np.einsum("ki,kij->kj", weights, abc), axis=1)
                    order = np.lexsort((tri, length, row))
                    first = order[np.r_[True, row[order][1:] != row[order][:-1]]]
                    first = first[length[first] <= limit[row[first]]]
                    index[ids[row[first]]], where[ids[row[first]]], distance[ids[row[first]]] = tris[tri[first]], weights[first], length[first]
            settled = (out + np.minimum(distance[ids], limit) <= radius) | (radius >= everything)
            ids, out, limit = ids[~settled], out[~settled], limit[~settled]
            radius = max(radius * 2, 1e-9)
    return index, where, distance


def fit(source, target, kind):
    """目印の組から、source を target へ重ねる変換 (3,4)。similarity は回転・一様な拡大・移動、affine は一次変換と移動。"""
    source, target = np.asarray(source, float), np.asarray(target, float)
    a, b = source.mean(0), target.mean(0)
    rank = np.linalg.matrix_rank(source - a, tol=1e-6 * max(float(np.abs(source - a).max()), 1e-12))
    if rank < (3 if kind == "affine" else 2):
        raise ToolError(f"{kind} の目印が{'同じ平面' if kind == 'affine' else '一直線'}に並んでいて、重ね方が決まりません")
    if kind == "affine":
        linear = np.linalg.lstsq(source - a, target - b, rcond=None)[0].T
        if np.linalg.det(linear) <= 0:
            raise ToolError("affine の目印から求めた変換が裏返しです（左右の目印の取り違えを確かめてください）")
    else:
        u, s, vt = np.linalg.svd((target - b).T @ (source - a))
        sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        linear = (s * np.diag(sign)).sum() / ((source - a) ** 2).sum() * (u @ sign @ vt)
    return np.c_[linear, b - linear @ a]


def _bounds(source, target):
    low, high, to_low, to_high = source.min(0), source.max(0), target.min(0), target.max(0)
    scale = np.where(high - low > 1e-12, (to_high - to_low) / np.where(high - low > 1e-12, high - low, 1), 1.0)
    return np.c_[np.diag(scale), to_low - scale * low]


def _normals(vertices, triangles):
    out = np.zeros_like(vertices)
    turn = np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]], vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    for k in range(3):
        np.add.at(out, triangles[:, k], turn)
    unit = turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-30)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30), unit


def _pieces(count, triangles):
    """頂点でつながった島の番号（三角形ごと）。"""
    root = np.arange(count)
    while True:
        low = np.minimum.reduce([root[triangles[:, k]] for k in range(3)])
        before = root.copy()
        for k in range(3):
            np.minimum.at(root, triangles[:, k], low)
        root = root[root]
        if np.array_equal(before, root):
            return root[triangles[:, 0]]


def _role_table(source, target, roles):
    if roles is None:
        shared = [name for name in source.parts if name in target.parts]
        if not shared:
            raise ToolError("同じ名前の parts がありません。roles で、組にする部品（か、全体どうしの 1 組と目印）を書いてください")
        roles = [{"name": name, "source": [name], "target": [name]} for name in shared]
    names = [role["name"] for role in roles]
    if len(set(names)) != len(names):
        raise ToolError(f"roles の name が重なっています: {names}")
    table = []
    for role in roles:
        rows = []
        for side, mesh in (("source", source), ("target", target)):
            wanted = role.get(side)
            missing = [name for name in wanted or [] if name not in mesh.parts]
            if missing:
                raise ToolError(f"役割 {role['name']} の {side} に無い部品です: {missing}（ある部品: {sorted(mesh.parts)}）")
            rows.append(None if wanted is None else sorted({face for name in wanted for face in mesh.parts[name]}))
        table.append((role["name"], *rows, role.get("align")))
    return table


def build(source, target, roles=None, landmarks=(), align="none", max_distance=None, max_normal_deg=90.0, source_id="source", target_id="target"):
    """source の頂点ごとに、同じ役割の target の面の上の位置を探す。戻り: CorrespondenceMap の表。"""
    if align not in ALIGN:
        raise ToolError(f"align は {', '.join(ALIGN)} から選んでください: {align!r}")
    checks.require_same_frame(source, target)
    if roles is not None and any(role.get("source") is None or role.get("target") is None for role in roles) and not landmarks:
        raise ToolError("部品を挙げない役割（全体どうし）には、目印（landmarks）が要ります（近いだけの対応は作らない）")
    s_tri, s_face = source.triangles()
    t_tri, t_face = target.triangles()
    s_normal, _ = _normals(source.vertices, s_tri)
    _, t_normal = _normals(target.vertices, t_tri)
    piece = _pieces(target.vertex_count, t_tri) if len(t_tri) else np.zeros(0, int)
    owner = np.full(source.vertex_count, -1)
    found = {key: np.zeros((source.vertex_count, *shape)) for key, shape in (("bary", (3,)), ("distance", ()), ("ambiguity", ()))}
    hit, alignments, empty, notes = np.full(source.vertex_count, -1), {}, {"source": [], "target": []}, []
    table = _role_table(source, target, roles)
    for number, (name, s_faces, t_faces, own) in enumerate(table):
        s_pick = np.ones(len(s_tri), bool) if s_faces is None else np.isin(s_face, s_faces)
        t_pick = np.flatnonzero(np.ones(len(t_tri), bool) if t_faces is None else np.isin(t_face, t_faces))
        points = np.unique(s_tri[s_pick])
        points = points[owner[points] < 0]                          # 2 つの役割の境目の頂点は、先に書いた役割のもの
        if not len(points) or not len(t_pick):
            empty["target" if len(points) else "source"].append(name)
            continue
        owner[points] = number
        pairs = [m for m in landmarks if m.get("role") in (None, name)]
        kind = own or align
        if len(pairs) < FEWEST[kind]:
            raise ToolError(f"役割 {name} の目印が {len(pairs)} 組です（{kind} には {FEWEST[kind]} 組以上）")
        if kind == "bounds":
            matrix = _bounds(source.vertices[points], target.vertices[np.unique(t_tri[t_pick])])
        elif kind == "none":
            matrix = np.eye(3, 4)
        else:
            matrix = fit([m["source"] for m in pairs], [m["target"] for m in pairs], kind)
        placed = source.vertices[points] @ matrix[:, :3].T + matrix[:, 3]
        facing = s_normal[points] @ np.linalg.inv(matrix[:, :3])       # 法線は逆行列の転置で写す
        facing /= np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-30)
        corners, normals, islands = target.vertices[t_tri[t_pick]], t_normal[t_pick], piece[t_pick]
        limit = np.cos(np.radians(max_normal_deg))

        def toward(ids, tris, facing=facing, normals=normals, limit=limit):
            return facing[ids] @ normals[tris].T >= limit - 1e-12
        index, where, distance = nearest_on_surface(placed, corners, None if max_normal_deg >= 180 else toward)
        good = index >= 0

        def elsewhere(ids, tris, index=index, normals=normals, islands=islands):      # 別の島か、反対を向いた面（裏地・反対の袖など）
            best = np.maximum(index[ids], 0)
            return (islands[best][:, None] != islands[tris][None]) | (normals[best] @ normals[tris].T < 0)
        _, _, second = nearest_on_surface(placed, corners, elsewhere, np.where(good, 10 * distance + 1e-12, 0.0))     # 10 倍より遠い面は、まぎらわしくない（0）
        ambiguity = np.where(np.isfinite(second), np.where(good, distance, 0.0) / np.maximum(second, 1e-12), 0.0)
        ambiguity = np.where(good, np.clip(np.where((second <= 1e-12) & (distance <= 1e-12), 1.0, ambiguity), 0, 1), 0.0)
        if max_distance is not None:
            good &= distance <= max_distance
        chosen = points[good]
        hit[chosen] = t_pick[index[good]]
        found["bary"][chosen], found["distance"][chosen], found["ambiguity"][chosen] = where[good], distance[good], ambiguity[good]
        errors = [float(np.linalg.norm(matrix[:, :3] @ np.asarray(m["source"], float) + matrix[:, 3] - m["target"])) for m in pairs]
        alignments[name] = {"kind": kind, "matrix": matrix.tolist(), "landmark_error_max": max(errors) if errors else None}
        if not good.all():
            notes.append(f"{name}: {int((~good).sum())} 頂点は、向きか距離の合う面が無い")
    matched = np.flatnonzero(hit >= 0)
    if not len(matched):
        raise ToolError("対応する頂点が 1 つもありません（役割・目印・max_distance・max_normal_deg を確かめてください）")
    names = [row[0] for row in table]
    data = {"schema_version": SCHEMA,
            "source": {"asset_id": source_id, "version": source.geometry_hash()[:12], "topology_sha256": source.topology_hash()},
            "target": {"asset_id": target_id, "version": target.geometry_hash()[:12], "topology_sha256": target.topology_hash()},
            "method": "nearest point on the target surface inside the same role, after per-role alignment",
            "points": [{"source_vertex": int(v), "target_face": int(hit[v]), "barycentric": found["bary"][v].tolist(),
                        "distance": float(found["distance"][v]), "ambiguity": float(found["ambiguity"][v]), "role": names[owner[v]]} for v in matched],
            "unmatched": {"source_roles": empty["target"], "target_roles": empty["source"]},
            "x_alignment": alignments, "x_faces": "triangles of Mesh.triangles()",
            "x_unmatched_vertices": sorted(set(np.unique(s_tri).tolist()) - set(matched.tolist())) if len(s_tri) else []}
    if notes:
        data["notes"] = "; ".join(notes)
    contracts.validate("correspondence", data)
    return data


def donor_is_target(mapping, donor, receiver, donor_side=None):
    """donor が対応の target の側か。面の割り方（ハッシュ）で決め、2 つが同じ割り方なら、対応を作ったときの形（version）で決める。"""
    if donor_side not in (None, "source", "target"):
        raise ToolError(f"donor_side は source か target にしてください: {donor_side!r}")
    ends = {side: mapping[side]["topology_sha256"] for side in ("source", "target")}
    hashes = donor.topology_hash(), receiver.topology_hash()
    fits = {"target": (ends["target"], ends["source"]) == hashes, "source": (ends["source"], ends["target"]) == hashes}
    if not any(fits.values()):
        raise ToolError("対応の表の 2 つのメッシュが、donor・receiver と違います（面の割り方が変わったら、対応を作り直してください）")
    if donor_side is not None:
        if not fits[donor_side]:
            raise ToolError(f"donor の面の割り方が、対応の {donor_side} の側と違います（donor_side を確かめてください）")
        return donor_side == "target"
    if all(fits.values()):
        given, taken = donor.geometry_hash()[:12], receiver.geometry_hash()[:12]
        source, target = mapping["source"]["version"], mapping["target"]["version"]
        as_target, as_source = given == target or taken == source, given == source or taken == target
        if as_target == as_source:
            raise ToolError("donor と receiver の面の割り方が同じで、どちらが対応の source かを形からも決められません"
                            "（donor_side に source か target を書いてください）")
        return as_target
    return fits["target"]


class Transfer:
    """対応の表で、donor の頂点ごとの値を receiver の頂点へ移す。rows は (受け取る頂点, 渡す頂点, 重み) の疎な表。"""

    def __init__(self, mapping, donor, receiver, max_ambiguity=1.0, donor_side=None):
        contracts.validate("correspondence", mapping)
        gather = donor_is_target(mapping, donor, receiver, donor_side)
        points = [p for p in mapping["points"] if p["ambiguity"] <= max_ambiguity]
        faced = donor if gather else receiver
        triangles = faced.triangles()[0]
        vertex, face = np.array([p["source_vertex"] for p in points], int), np.array([p["target_face"] for p in points], int)
        if len(points) and (face.max() >= len(triangles) or vertex.max() >= (receiver if gather else donor).vertex_count):
            raise ToolError("対応の表が、メッシュに無い頂点か面を指しています")
        weight = np.array([p["barycentric"] for p in points], float).reshape(-1, 3)
        corner = triangles[face].reshape(-1, 3)
        self.count = receiver.vertex_count
        self.direction = "gather" if gather else "scatter"
        self.to = np.repeat(vertex, 3) if gather else corner.ravel()
        self.origin = corner.ravel() if gather else np.repeat(vertex, 3)
        self.weight = np.clip(weight.ravel(), 0, None)
        self.role = np.repeat(np.array([p["role"] for p in points], object), 3)
        total = np.bincount(self.to, self.weight, minlength=self.count) if len(points) else np.zeros(self.count)
        self.total, self.known = np.where(total > 1e-12, total, 1.0), total > 1e-12

    def values(self, donor_values):
        """donor の頂点ごとの値 (N, K) → receiver の値 (M, K) と、値の届いた頂点か (M,)。"""
        donor_values = np.asarray(donor_values, float)
        out = np.zeros((self.count, donor_values.shape[1]))
        for k in range(donor_values.shape[1]):
            out[:, k] = np.bincount(self.to, self.weight * donor_values[self.origin, k], minlength=self.count)
        return out / self.total[:, None], self.known

    def turned(self, offsets, mapping):
        """donor の頂点のずれ (N,3) を、役割ごとの重ね方で receiver の向きと大きさに直して移す。"""
        out = np.zeros((self.count, 3))
        for role, row in mapping.get("x_alignment", {}).items():
            linear = np.asarray(row["matrix"], float)[:, :3]              # source → target
            linear = np.linalg.inv(linear) if self.direction == "gather" else linear
            use = self.role == role
            moved = np.asarray(offsets, float) @ linear.T
            for k in range(3):
                out[:, k] += np.bincount(self.to[use], self.weight[use] * moved[self.origin[use], k], minlength=self.count)
        return out / self.total[:, None], self.known


def transfer_weights(rig, transfer, donor, receiver, limit=4):
    """donor に結び付いたリグのウェイトを receiver へ。骨はそのまま。頂点ごとに重い limit 本を残し、合計 1 にする。"""
    contracts.validate("rig", rig)
    report = checks.structure(rig, mesh=donor)
    if not report["pass"]:
        raise ToolError("リグが donor のメッシュと整合しません: " + "; ".join(report["failures"]))
    names = list(rig["weights"]["groups"])
    table = np.zeros((donor.vertex_count, len(names)))
    for k, name in enumerate(names):
        for vertex, weight in rig["weights"]["groups"][name]:
            table[int(vertex), k] += weight
    moved, known = transfer.values(table)
    if len(names) > limit:
        order = np.argsort(-moved, axis=1, kind="stable")[:, limit:]
        np.put_along_axis(moved, order, 0, axis=1)
    total = moved.sum(1)
    known = known & (total > 1e-9)
    moved = np.where(known[:, None], moved / np.where(total > 1e-9, total, 1)[:, None], 0)
    out = copy.deepcopy(rig)
    out["weights"] = {**rig["weights"], "vertex_count": receiver.vertex_count, "topology_sha256": receiver.topology_hash(),
                      "groups": {name: [[int(v), float(moved[v, k])] for v in np.flatnonzero(moved[:, k] > 0)] for k, name in enumerate(names)}}
    contracts.validate("rig", out)
    return out, known


def transfer_shape(shape, transfer, mapping, donor, receiver):
    """donor と同じ面の割り方の、形を変えたメッシュ shape（表情・補正の形）の動きを receiver に移したメッシュ。届かない頂点は動かさない。"""
    if shape.topology_hash() != donor.topology_hash():
        raise ToolError("shape の頂点と面の並びが donor と違います")
    checks.require_same_frame(shape, donor)
    offsets, known = transfer.turned(shape.vertices - donor.vertices, mapping)
    out = receiver.copy()
    out.vertices = receiver.vertices + np.where(known[:, None], offsets, 0)
    out.validate()
    return out, known
