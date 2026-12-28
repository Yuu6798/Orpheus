"""Fifteen-segment inverse dynamics in SI units. Model estimates, never measurements."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import dot, norm, unit
from .motion import mv, number

G = 9.80665
# Segment start, endpoint, relative mass, centre fraction, radius (m).
TRUNK = (
    ("Hips", "Chest", 17.0, 0.43, 0.111),
    ("Chest", "Neck", 25.57, 0.45, 0.122),
    ("Head", None, 6.68, 0, 0.099),
)
SIDE = (
    ("UpperArm", "Forearm", 2.55, 0.575, 0.045),
    ("Forearm", "Hand", 1.38, 0.456, 0.035),
    ("Hand", "Middle2", 0.56, 0.55, 0.034),
    ("Thigh", "Shin", 14.78, 0.361, 0.066),
    ("Shin", "Foot", 4.81, 0.442, 0.049),
    ("Foot", None, 1.29, 0, 0.05),
)
SEGMENTS = TRUNK + tuple((a + s, b + s if b else None, w, t, r) for s in (".L", ".R") for a, b, w, t, r in SIDE)
# Modelled opposing muscle groups: moment arms, reference forces and reference angle.
ACTUATORS = {
    "hip": (0.055, 3700, 0.046, 2750, 30),
    "knee": (0.038, 3200, 0.043, 5350, 48),
    "ankle": (0.049, 3800, 0.034, 1150, 6),
    "abduction": (0.052, 3100, 0.045, 2500, 10),
    "elbow": (0.033, 1950, 0.025, 1700, 72),
}


@dataclass
class Balance:
    com: np.ndarray
    force: np.ndarray
    moment: np.ndarray
    segment_forces: np.ndarray
    segment_moments: np.ndarray
    omega: np.ndarray
    fps: float
    loop: bool


def neighbors(x, loop):
    nxt = np.roll(x, -1, axis=0)
    prev = np.roll(x, 1, axis=0)
    if not loop:
        nxt[-1] = x[-1]
        prev[0] = x[0]
    return nxt, prev


def derivative(x, fps, loop):
    nxt, prev = neighbors(x, loop)
    speed = (nxt - prev) * (fps / 2)
    if not loop:
        speed[[0, -1]] *= 2
    return speed


def segments(points, rotations, names):
    """Centre, orientation and inertia of every segment. No frame knows of another."""
    pos, orient, inertia = [], [], []
    for start, end, _, fraction, radius in SEGMENTS:
        i = names.index(start)
        p, q = points[:, i], rotations[:, i]
        if end:
            axis = points[:, names.index(end)] - p
            center = p + axis * fraction
        elif start == "Head":
            axis = mv(q, [0, 0, 0.225])
            center = p + mv(q, [0, -0.012, 0.078])
        else:
            axis = mv(q, [0, -0.21, 0])
            center = p + mv(q, [0, -0.039, -0.055])
        length = norm(axis)
        if np.min(length) < 1e-6:
            raise ValueError("zero-length segment: " + start)
        direction = axis / length[:, None]
        transverse = (length**2 / 12 + radius**2 / 4)[:, None, None]
        inertia.append(
            transverse * np.eye(3) + (0.5 * radius**2 - transverse) * direction[:, :, None] * direction[:, None, :]
        )
        pos.append(center)
        orient.append(q)
    return np.stack(pos, 1), np.stack(orient, 1), np.stack(inertia, 1)


def spins(nxt, prev, fps, loop=False):
    """How fast every segment turns, from its orientation a frame later and a frame earlier (``neighbors``)."""
    turned = Rotation.from_matrix((nxt @ prev.swapaxes(-1, -2)).reshape(-1, 3, 3))
    omega = turned.as_rotvec().reshape(nxt.shape[:-1]) * fps / 2
    if not loop:
        omega[[0, -1]] *= 2
    return omega


def masses(mass_kg):
    w = np.array([weight for _, _, weight, _, _ in SEGMENTS])
    return mass_kg * w / w.sum()


def balance(points, rotations, names, fps, mass_kg, *, loop=False):
    """Net external support required by the motion. Includes all contacts, not just feet."""
    number(mass_kg, "mass_kg", 1, 1000)
    number(fps, "fps", 1, 240)
    x, q, inertia = segments(points, rotations, names)
    w, omega = masses(mass_kg), spins(*neighbors(q, loop), fps, loop)
    force, moment = external(x, inertia, omega, w, fps, loop)
    return Balance(
        (x * w[None, :, None]).sum(1) / mass_kg, force.sum(1), moment.sum(1), force, moment, omega, fps, loop
    )


def external(x, inertia, omega, w, fps, loop=False):
    """Force on every segment, and moment about the origin of the room."""
    nxt, prev = neighbors(x, loop)
    accel = (nxt + prev - 2 * x) * fps**2
    if not loop:
        accel[0], accel[-1] = accel[1].copy(), accel[-2].copy()
    force = (accel + np.array([0.0, 0.0, G])) * w[None, :, None]
    spin = mv(inertia, omega)
    return force, np.cross(x, force) + derivative(spin, fps, loop) * w[None, :, None]


# Joints distal to each torque channel. A contact on one of these segments reaches the joint.
CARRIED = {
    "hip": ("Thigh", "Shin", "Foot"),
    "knee": ("Shin", "Foot"),
    "ankle": ("Foot",),
    "abduction": ("Thigh", "Shin", "Foot"),
    "elbow": ("Forearm", "Hand"),
}
EXTRA_CONTACTS = tuple(f"{part}.{side}" for part in ("Hand", "Forearm", "Shin", "Thigh") for side in "LR") + ("Hips",)


def contacts(d, patch, shares, friction=0.78):
    """Distribute the required wrench over *specified* support patches and report residuals.

    The first two patches are the left and right soles. Hands, knees or the seat may follow.
    """
    number(friction, "friction", 0.01, 5)
    n = len(d.force)
    if (
        patch.shape != (n, *patch.shape[1:2], 4, 3)
        or patch.shape[1] < 2
        or shares.shape != patch.shape[:2]
        or not np.isfinite(patch).all()
        or not np.isfinite(shares).all()
        or np.min(shares) < 0
        or not np.allclose(shares.sum(1), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("contact patches and nonnegative L/R shares summing to one required at each frame")
    center = (shares[:, :, None] * patch.mean(2)).sum(1)
    rel = patch - center[:, None, None, :]
    req = d.moment[:, 2] - np.cross(center, d.force)[:, 2]
    fraction = shares[:, :, None, None] / 4.0
    spin = np.cross([0.0, 0.0, 1.0], rel)
    denom = (fraction[..., 0] * dot(spin, spin)).sum((1, 2))
    if np.any(denom < 1.0e-10):
        raise ValueError("degenerate contact patch")
    commands = spin * (req / denom)[:, None, None, None] + d.force[:, None, None, :]
    vertical = d.force[:, 2].clip(0)
    commands[:, :, :, 2] = vertical[:, None, None]
    horizontal = norm(commands[:, :, :, :2])
    scale = friction * vertical[:, None, None]
    commands[:, :, :, :2] *= np.minimum(1.0, scale / np.maximum(horizontal, 1.0e-12))[:, :, :, None]
    loads = fraction * commands
    forces = loads.sum(2)
    moments = np.cross(patch, loads).sum(2)
    return {
        "loads": loads,
        "forces": forces,
        "moments": moments,
        "cop": center,
        "force_residual": d.force - forces.sum(1),
        "moment_residual": d.moment - moments.sum(1),
    }


def effort(d, contact, points, rotations, names, strength=1.0, extra=()):
    """Signed torque and dimensionless demand proxies. ``extra`` names the segment of each patch after the soles."""
    number(strength, "strength", 0.01, 10)
    results = {}
    demands = []
    for i, side in enumerate((".L", ".R")):
        a = 3 + 6 * i
        hip, knee, ankle, shoulder, elbow, hand = [
            points[:, names.index(b + side)] for b in ("Thigh", "Shin", "Foot", "UpperArm", "Forearm", "Hand")
        ]
        leg_axis = unit(np.cross(knee - hip, ankle - knee))
        leg_axis *= np.where(leg_axis[:, 0] < 0, -1.0, 1.0)[:, None]
        arm_axis = unit(np.cross(elbow - shoulder, hand - elbow))
        sign = 1 - 2 * i

        def channel(key, origin, axis, indices, angle, speed, ground=True, side=side, i=i):
            net = d.segment_moments[:, indices].sum(1) - np.cross(origin, d.segment_forces[:, indices].sum(1))
            if ground:
                net -= contact["moments"][:, i] - np.cross(origin, contact["forces"][:, i])
            for j, segment in enumerate(extra, 2):
                if segment in [part + side for part in CARRIED[key]]:
                    net -= contact["moments"][:, j] - np.cross(origin, contact["forces"][:, j])
            torque = dot(axis, net)
            rp, fp, rn, fn, optimum = ACTUATORS[key]
            offset = angle - np.deg2rad(optimum)
            lever = np.where(torque >= 0, rp, rn) * (0.92 + 0.08 * np.cos(offset))
            capacity = strength * np.where(torque >= 0, fp, fn) * np.exp(-0.15 * offset**2)
            capacity *= 1 - 0.22 * np.tanh(np.sign(torque) * speed / 4.0)
            demand = np.abs(torque / lever) / capacity
            results[side[-1] + "_" + key + "_Nm"] = torque
            demands.append(demand)

        def angle(u, v):
            return np.arccos(dot(unit(u), unit(v)).clip(-1, 1))

        k = angle(knee - hip, ankle - knee)
        el = angle(elbow - shoulder, hand - elbow)
        hp = angle(hip - points[:, names.index("Chest")], knee - hip)
        ank = angle(ankle - knee, mv(rotations[:, names.index("Foot" + side)], [0.0, 0.0, -1.0]))
        channel("knee", knee, leg_axis, [a + 4, a + 5], k, derivative(k, d.fps, d.loop))
        channel("hip", hip, leg_axis, [a + 3, a + 4, a + 5], hp, dot(leg_axis, d.omega[:, a + 3] - d.omega[:, 0]))
        y = mv(rotations[:, names.index("Hips")], [0.0, -sign, 0.0])
        channel(
            "abduction",
            hip,
            y,
            [a + 3, a + 4, a + 5],
            np.arcsin((unit(knee - hip)[:, 0] * sign).clip(-1, 1)),
            dot(y, d.omega[:, a + 3] - d.omega[:, 0]),
        )
        channel("ankle", ankle, leg_axis, [a + 5], ank, dot(leg_axis, d.omega[:, a + 5] - d.omega[:, a + 4]))
        channel("elbow", elbow, arm_axis, [a + 1, a + 2], el, derivative(el, d.fps, d.loop), False)
    return {**results, "demand": np.stack(demands, 1)}
