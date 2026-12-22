"""Fixed-length pelvis, spine, head and two legs fitted jointly over a shot."""

import numpy as np

from .hands import euler
from .kinematics import blur, dot, norm
from .motion import mv
from .priors import pair
from .temporal import columns, optimize

SIGN = np.array([-1.0, 1.0])


def softplus(x, scale):
    return np.logaddexp(0, x / scale) * scale


def image_error(camera, world, observed, sigma):
    """Pseudo-Huber residual to limit the influence of an occluded or mistracked marker."""
    x = (camera.project(world) - observed) / np.asarray(sigma)[..., None]
    return x * np.sqrt(2 / (1 + np.sqrt(1 + (x / 2.5) ** 2)))


def torso(x, body, p):
    root = x[:, :3]
    hip_yaw, hip_roll, yaw, lean, pitch, roll = x[:, 3:9].T
    hip = euler(hip_yaw, hip_roll, 0.07 + 0.22 * pitch)
    axis = np.stack([np.sin(lean) * np.cos(pitch), -np.sin(pitch), np.cos(lean) * np.cos(pitch)], axis=-1)
    top = root + body.trunk * axis
    neutral = euler(yaw, roll, 0)
    tilt = np.arctan2(dot(axis, -neutral[:, :, 1]), dot(axis, neutral[:, :, 2]))
    chest = euler(yaw, roll, tilt)
    shoulders = top[:, None] + SIGN[None, :, None] * p["shoulder_radius"] * chest[:, None, :, 0]
    shoulders += (
        p["shoulder_lift"][:, :, None] * chest[:, None, :, 2]
        - p["shoulder_forward"][:, :, None] * chest[:, None, :, 1]
    )
    hips = root[:, None] + SIGN[None, :, None] * body.hip_radius * hip[:, None, :, 0]
    head = euler(*x[:, 9:12].T)
    eyes = top + 0.058 * axis + mv(head, [0, -0.087, 0.098])
    return root, hip, hips, top, chest, shoulders, head, eyes


def legs(x, hips, body):
    yaw, abduction, flexion, bend = np.moveaxis(x[:, 12:].reshape(len(x), 2, 4), -1, 0)
    thigh = euler(yaw, abduction, -flexion)
    shin = euler(yaw, abduction, bend - flexion)
    knees = hips - body.thigh * thigh[..., 2]
    ankles = knees - body.shank * shin[..., 2]
    return knees, ankles, thigh, shin


def start(xy, body, camera, p):
    n = len(xy)
    root = camera.inverse(xy[:, 11:13].mean(1), p["root_depth"])
    root[:, 2] = np.clip(root[:, 2], 0.2, body.thigh + body.shank + body.ankle_height)
    x = columns(blur(root, 2), p["angles"], np.zeros((n, 8)))
    hips = torso(x, body, p)[2]
    ankles = camera.inverse(pair(xy, 15), p["foot_depth"])
    ankles[..., 2] = p["height"]
    pole = p["knee_yaw"]
    delta = mv(euler(pole, 0, 0).swapaxes(-1, -2), ankles - hips)
    u, v, w = np.moveaxis(delta, -1, 0)
    a, b = body.thigh, body.shank
    bend = np.arccos(np.clip((norm(delta) ** 2 - a * a - b * b) / (2 * a * b), -0.956, 0.984))
    flexion = np.arctan2(-v, np.hypot(u, w)) + np.arctan2(b * np.sin(bend), a + b * np.cos(bend))
    abduction = np.arctan2(-u, np.maximum(0.1, -w))
    x[:, 12:] = blur(np.stack([pole, abduction, flexion, bend], axis=-1).reshape(n, 8), 2.35)
    return x


def solve_body(xy, body, camera, p):
    n = len(xy)
    observations = [pair(xy, i) for i in (11, 5, 13, 15)]
    side = int(p["pivot_side"])
    foot = p["foot"]
    pitch = foot[:, :, 1]
    heel = (0.112 + body.rise) * np.cos(pitch) + np.maximum(0.068 * np.sin(pitch), -0.045 * np.sin(pitch))
    ball = 0.09 * np.sin(pitch) + 0.072 * np.cos(pitch) + (0.040 + body.rise)
    floor = np.maximum(heel, ball)
    yaw = foot[:, side, 0]
    pivot = euler(yaw, 0, pitch[:, side])
    plate = mv(pivot, [0, -0.09, -0.072]) + mv(euler(yaw, 0, 0), [0, -0.04, -0.04])
    angles_sigma = np.array([11.0, 7.0, 11.0, 11.0, 10.0, 10.0, 12.0, 4.0, 10.0]) * (np.pi / 180.0)
    speed = np.array(
        [0.012, 0.020, 0.012, 0.065, 0.042, 0.077, 0.043, 0.053, 0.055, 0.075, 0.06, 0.073]
        + [0.083, 0.062, 0.117, 0.143] * 2
    )
    acceleration = np.array(
        [0.00175, 0.0030, 0.00155, 0.009, 0.0075, 0.010, 0.0058, 0.008, 0.008, 0.010, 0.009, 0.010]
        + [0.013, 0.010, 0.023, 0.029] * 2
    )
    sigma = p["image_sigma"]
    toe = p["toe_weight"]

    def terms(x):
        root, hip, hips, top, chest, shoulders, head, eyes = torso(x, body, p)
        knees, ankles, thigh, shin = legs(x, hips, body)
        point = (ankles[:, side] + plate)[:, :2]
        dors = dot(shin[:, side, :, 2], -pivot[:, :, 1])
        yaw, abd, flex, bend = np.moveaxis(x[:, 12:].reshape(n, 2, 4), -1, 0)
        extra = []
        if "goals" in p:
            features = columns(root, top, x[:, 3:12], knees, ankles, point)
            extra.append((features[:, p["goal_indices"]] - p["goals"]) * p["goal_weight"] / p["goal_sigma"])
        prior = columns(
            (root[:, 1] - p["root_depth"]) / 0.097,
            (x[:, 3:12] - p["angles"]) / angles_sigma,
            (yaw - p["knee_yaw"]) / (0.31 + 0.13 * np.clip(bend, 0, 1)),
            abd / 0.6,
            softplus(0.064 - bend, 0.025) / 0.011,
            softplus(bend - 2.73, 0.06) / 0.048,
            softplus(-0.64 - flex, 0.05) / 0.065,
            softplus(flex - 2.27, 0.06) / 0.093,
            softplus(abs(abd) - 0.90, 0.04) / 0.10,
            (ankles[..., 2] - p["height"]) / p["height_sigma"],
            softplus(floor - ankles[..., 2], 0.00083) / 0.00065,
            (ankles[..., 1] - p["foot_depth"]) / (0.145 + 0.085 * np.clip(p["lift_cm"] * 0.1, 0, 1)),
            (ankles[..., :2] - p["anchors"][..., :2]) * p["contact"][..., None] / [0.021, 0.080],
            softplus(0.044 - knees[..., 2], 0.004) / 0.004,
            *extra,
            (ankles[:, side, 2] - floor[:, side]) * toe / 0.0007,
            softplus(dors - 0.50, 0.023) * toe / 0.032,
        )
        image = columns(
            *[
                image_error(camera, v, observations[i], sigma[:, 2 * i : 2 * i + 2])
                for i, v in enumerate((hips, shoulders, knees, ankles))
            ],
            image_error(camera, eyes, xy[:, 0], sigma[:, 8]),
            image_error(camera, root, xy[:, 11:13].mean(1), sigma[:, 9]),
            image_error(camera, shoulders.mean(1), xy[:, 5:7].mean(1), sigma[:, 10]),
        )
        return (
            columns(image, prior),
            columns(x / speed, ankles[..., :2], knees[:, side, :2], point),
            columns(
                x / acceleration,
                ankles / [0.0036, 0.0055, 0.0033],
                knees / [0.004, 0.006, 0.004],
                eyes / [0.003, 0.004, 0.003],
                ankles[:, side] / 0.00195,
            ),
        )

    seeds = p["initial_body"] if "initial_body" in p else start(xy, body, camera, p)
    stamps = p["stamps"]
    lock = np.minimum(p["contact"][:-1], p["contact"][1:])
    lock[(stamps[:-1] != stamps[1:]) | (stamps[:-1] == 0)] = 0
    velocity = columns(
        np.ones((n - 1, 20)),
        np.repeat((1 / 0.040 + lock * 1 / 0.00015), 2, axis=1),
        np.repeat(1 / 0.04 + p["knee_weight"][:-1, None] * 1 / 0.00024, 2, axis=1),
        np.repeat(p["pivot_weight"][:-1, None] / 0.000082, 2, axis=1),
    )
    curvature = np.ones((n - 2, terms(seeds)[2].shape[1]))
    curvature[:, -3:] = p["accel_weight"][1:-1, None]
    x, history = optimize(
        seeds, terms, 29, np.array([0.1, 0.22, 0.1] + [0.45] * 17), velocity=velocity, curvature=curvature
    )
    root, hip, hips, top, chest, shoulders, head, eyes = torso(x, body, p)
    knees, ankles, thigh, shin = legs(x, hips, body)
    return dict(
        x=x,
        P=root,
        hip=hip,
        H=hips,
        S=top,
        chest=chest,
        sh=shoulders,
        head=head,
        eyes=eyes,
        K=knees,
        A=ankles,
        Q=thigh,
        R=shin,
        stamps=stamps,
        foot=foot,
        contact=p["contact"],
    ), history
