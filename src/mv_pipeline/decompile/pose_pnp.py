"""Perspective fit to sparse, reviewed landmarks. +Z up, -Y front, pixels from top left.

The core alone determines camera pose. Solve two-link directions at immutable lengths,
then eliminate the endpoint scale analytically from the projected-area residual.
"""

import math

import numpy as np

from ..validate import require

CORE = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")
SIDES = ("R", "L")
CHAINS = (("UpperArm", "Forearm", "Hand"), ("Thigh", "Shin", "Foot"))
PARTS = tuple(f"{name}.{side}" for side in SIDES for name in ("Hand", "Foot"))


def template(height_m):
    """Neutral proportions of a 346-unit humanoid. No character or image data."""
    xyz = {name: (0, 0, z) for name, z in zip(CORE, (161, 174, 214, 234, 247, 261), strict=True)}
    for side, sign in zip(SIDES, (-1, 1), strict=True):
        for name, x, y, z in (
            ("Clavicle", 10, 0, 236),
            ("UpperArm", 32, 0, 235),
            ("Forearm", 53, 0, 201),
            ("Hand", 71, -1, 167),
            ("Thigh", 17, 0, 165),
            ("Shin", 21, -3, 94),
            ("Foot", 23, 0, 23),
            ("Toe", 23, -21, 5),
        ):
            xyz[f"{name}.{side}"] = (x * sign, y, z)
    return {name: np.array(p) * (height_m / 346) for name, p in xyz.items()}


def scalar(value, low, high, what):
    require(
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.floating, np.integer))
        and low <= value <= high,
        f"{what} は {low}〜{high} の数にしてください",
    )
    return float(value)


def _least_squares(fun, init, low, high):
    try:
        from scipy.optimize import least_squares
    except ImportError:
        require(False, "--marks には SciPy が必要です。uv sync --locked --extra analysis --extra fx")
        raise
    return least_squares(fun, np.clip(init, low, high), bounds=(low, high), max_nfev=180)


def _basis(yaw, pitch, roll):
    s, t, r = np.sin([yaw, pitch, roll])
    c, u, q = np.cos([yaw, pitch, roll])
    forward = np.array([-s * u, c * u, -t])
    right = np.array([c, s, 0])
    up = np.cross(right, forward)
    return np.column_stack((q * right + r * up, q * up - r * right, -forward))


def project(points, camera):
    matrix = np.asarray(camera["matrix"])
    local = (np.asarray(points) - matrix[:3, 3]) @ matrix[:3, :3]
    z = -local[..., 2]
    pixels = local[..., :2] * [1, -1] * camera["focal_px"] / np.maximum(z[..., None], 0.01)
    return pixels + camera["principal_px"], z


def _obs(mark, rest, res):
    rows = mark.get("joints_px")
    require(isinstance(rows, dict) and rows.keys() <= rest.keys(), "joints_px に未知の関節があります")
    obs = {}
    for name, row in rows.items():
        require(isinstance(row, list) and len(row) in (2, 3), f"{name}: [x,y,信頼度] を指定してください")
        point = np.array([scalar(v, -10 * max(res), 10 * max(res), name) for v in row[:2]])
        w = scalar(row[2], 0, 1, name) if len(row) == 3 else 1.0
        if w:
            obs[name] = (point, math.sqrt(w))
    return obs


def _camera(core, obs, mark, res):
    names = [n for n in core if n in obs]
    require(len(names) >= 4, "カメラ推定には体幹・肩・股関節・頭の中から4点以上が必要です")
    xyz = np.array([core[n] for n in names])
    xy = np.array([obs[n][0] for n in names])
    weights = np.array([obs[n][1] for n in names])
    center, principal = xyz.mean(0), np.array(res) / 2
    require(
        np.linalg.matrix_rank(xyz - center) >= 2 and np.linalg.matrix_rank(xy - xy.mean(0)) >= 2,
        "一直線上の点だけではカメラを決定できません",
    )
    focal = scalar(mark.get("focal_px", res[0]), 0.1 * res[0], 20 * res[0], "focal_px")
    dist = focal * np.linalg.norm(xyz - center) / np.linalg.norm(xy - xy.mean(0))
    angles = np.radians([scalar(mark.get(k + "_deg", 0), -180, 180, k) for k in ("yaw", "pitch", "roll")])
    init = [*angles, dist, *((xy.mean(0) - principal) * dist / focal)]
    low, high = [-7, -1.56, -7, 0.05, -50, -50], [7, 1.56, 7, 200, 50, 50]
    if "focal_px" not in mark:
        init.append(focal)
        low.append(0.1 * res[0])
        high.append(20 * res[0])

    def camera(p):
        matrix = np.eye(4)
        matrix[:3, :3] = _basis(*p[:3])
        matrix[:3, 3] = center + matrix[:3, :3] @ [-p[4], p[5], p[3]]
        return {
            "matrix": matrix.tolist(),
            "focal_px": float(p[6] if len(p) == 7 else focal),
            "principal_px": principal.tolist(),
            "distance_m": float(p[3]),
        }

    def residual(p):
        cam = camera(p)
        pixels, z = project(xyz, cam)
        return np.r_[
            ((pixels - xy) * weights[:, None]).ravel(),
            np.minimum(z - 0.03, 0) * 1e4,
            0.04 * (p[:3] - angles),
            2 * math.log(cam["focal_px"] / focal),
        ]

    # Planar landmarks admit a reflected starting branch. Test both tilts in a fixed order.
    guesses = [init, [init[0] + 0.42, 0.36, *init[2:]], [init[0] - 0.42, -0.36, *init[2:]]]
    fit = min((_least_squares(residual, x, low, high) for x in guesses), key=lambda result: result.cost)
    cam = camera(fit.x)
    pixels, z = project(xyz, cam)
    require(np.all(z > 0.02), "推定したカメラの前に体幹が収まりません")
    cam["fov_deg"] = math.degrees(2 * math.atan(principal[0] / cam["focal_px"]))
    for label, angle in zip(("yaw_deg", "pitch_deg", "roll_deg"), np.degrees(fit.x[:3]), strict=True):
        cam[label] = float((angle + 180) % 360 - 180)
    return cam, float(np.sqrt(np.mean(np.sum((pixels - xy) ** 2, axis=1))))


def _limb(names, rest, obs, cam):
    a, b, c = names
    if b not in obs and c not in obs:
        return rest[b], rest[c]
    bones = np.diff([rest[n] for n in names], axis=0)
    lengths = np.linalg.norm(bones, axis=1)
    unit = bones / lengths[:, None]
    tilt = np.arccos(-unit[:, 2])
    angle = np.arctan2(unit[:, 1], unit[:, 0])
    original = np.r_[tilt, angle]
    maximum = math.radians(155 if a.startswith("UpperArm") else 145)

    def fk(p):
        s = np.sin(p[:2])
        directions = np.column_stack((s * np.cos(p[2:]), s * np.sin(p[2:]), -np.cos(p[:2])))
        return rest[a] + np.cumsum(directions * lengths[:, None], axis=0), directions

    def residual(p):
        posed, directions = fk(p)
        xy, z = project(posed, cam)
        delta = [(xy[i] - obs[n][0]) * obs[n][1] for i, n in enumerate((b, c)) if n in obs]
        rom = max(0.0, np.cos(maximum) - directions[0] @ directions[1])
        return np.r_[
            np.concatenate(delta), np.minimum(z - 0.03, 0) * 1e4, rom * 100, 0.35 * (directions - unit).ravel()
        ]

    guesses = [original, [0.7, 0.8, -1.57, -1.57], [0.5, 0.9, 1.57, -1.57], [1.0, 0.7, -1.57, 1.57]]
    fit = min(
        (_least_squares(residual, p, [0, 0, -7, -7], [math.pi, math.pi, 7, 7]) for p in guesses),
        key=lambda result: result.cost,
    )
    return fk(fit.x)[0]


def _areas(mark, xyz, camera, height):
    areas, units = mark.get("area_px2", {}), mark.get("reference_area_m2", {})
    require(all(isinstance(a, dict) and a.keys() <= set(PARTS) for a in (areas, units)), "部位面積の指定が不正です")
    ratios, scales = {}, {}
    for name in PARTS:
        if name not in areas:
            continue
        _, depth = project(xyz[name], camera)
        require(depth > 0.02, f"{name} がカメラ面を越えています")
        default = (0.018 if name.startswith("Foot") else 0.009) * (height / 1.65) ** 2
        area = scalar(units.get(name, default), 1e-6, 4, name)
        expected = area * (camera["focal_px"] / depth) ** 2
        ratio = float(scalar(areas[name], 0, 1e10, name) / expected)
        ratios[name] = ratio
        if ratio >= 1.5:
            scales[name] = scalar(math.sqrt(ratio), 1, 12, name)
    return ratios, scales


def solve_anchored_pose(mark, resolution, height_m=1.65):
    rest = template(height_m)
    # PnP must see the declared physical turn of the actor. Otherwise it assigns
    # that turn to the camera as well, and retargeting applies it a second time.
    yaw = math.radians(scalar(mark.get("body_yaw_deg", 0), -180, 180, "body_yaw_deg"))
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if yaw:
        rest = {name: turn @ xyz for name, xyz in rest.items()}
    obs = _obs(mark, rest, resolution)
    core = {n: p for n, p in rest.items() if n.split(".")[0] in (*CORE, "Clavicle", "UpperArm", "Thigh")}
    cam, rms = _camera(core, obs, mark, resolution)
    posed = rest.copy()
    for side in SIDES:
        for chain in CHAINS:
            a, b, c = (f"{part}.{side}" for part in chain)
            posed[b], posed[c] = _limb((a, b, c), rest, obs, cam)
        toe, foot = f"Toe.{side}", f"Foot.{side}"
        posed[toe] = rest[toe] + (posed[foot] - rest[foot])
    ratios, scales = _areas(mark, posed, cam, height_m)
    joints = np.array(list(posed.values()))
    pixels, z = project(joints, cam)
    errors = [np.linalg.norm(pixels[i] - obs[n][0]) for i, n in enumerate(posed) if n in obs]
    measurements = dict(
        camera=cam,
        core_rms_px=rms,
        max_mark_error_px=float(max(errors)),
        behind_camera=[n for n, d in zip(posed, z, strict=True) if d <= 0.02],
        area_ratio=ratios,
        foreshortening=scales,
    )
    # Measurements and cameras are in world space. The motion consumer rotates
    # local joint offsets into world space after adapting them to the next rig.
    local = joints @ turn if yaw else joints
    return measurements, local, np.asarray([obs[n][1] ** 2 if n in obs else 0.0 for n in posed])
