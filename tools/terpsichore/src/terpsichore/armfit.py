"""Solve both arms together. Elbows, wrists, head and simplified body volumes constrain the fit."""

import numpy as np

from .bodyfit import SIGN, image_error, softplus
from .hands import euler, mix, orth
from .kinematics import X, Y, Z, blur, dot, norm, unit
from .motion import mv
from .priors import pair
from .temporal import columns, optimize


def segment_distance(point, start, end):
    delta = end - start
    t = np.clip(dot(point - start, delta) / np.maximum(1.0e-6, dot(delta, delta)), 0, 1)
    return norm(point - start - t[..., None] * delta)


def clearance(shoulders, elbows, wrists, face, hips, top, knee):
    # Sample segments as capsules. These are penalties on the virtual body, not mesh collision tests.
    samples = np.linspace(0.08, 1, 5)[None, None, :, None]
    lower = elbows[:, :, None] + (wrists - elbows)[:, :, None] * samples
    upper = elbows[:, :, None] + (shoulders - elbows)[:, :, None] * samples
    return columns(
        softplus(0.146 - norm(lower - face[:, None, None]), 0.008) / 0.010,
        softplus(0.143 - norm(upper - face[:, None, None]), 0.008) / 0.012,
        softplus(0.132 - segment_distance(lower, hips[:, None, None], top[:, None, None]), 0.009) / 0.014,
        softplus(0.147 - segment_distance(elbows, hips[:, None], top[:, None]), 0.008) / 0.015,
        softplus(0.082 - norm(lower[:, 0, :, None] - lower[:, 1, None, :]), 0.006) / 0.010,
        softplus(0.073 - norm(upper[:, :, None] - lower[:, ::-1, :, None]), 0.006) / 0.012,
        softplus(0.081 - norm(lower - knee[:, None, None]), 0.007) / 0.013,
    )


def solve_arms(xy, fit, body, camera, p):
    n = len(xy)
    chest = fit["chest"][:, None]
    axis = SIGN[None, :, None] * X
    side = mv(chest, axis)
    front = -fit["chest"][:, :, 1]
    top = fit["S"]
    base = top[:, None] + side * body.sternum
    face = fit["eyes"] + mv(fit["head"], [0, 0.086, 0.012])
    knee = fit["K"][:, 1 - int(p["pivot_side"])]
    touch = p["touch_weight"]
    wrist_depth = mix(top[:, 1:2] - p["wrist_forward"], knee[:, 1:2] + p["touch_depth"][0], touch)
    elbow_depth = mix(top[:, 1:2] - p["elbow_forward"], knee[:, 1:2] + p["touch_depth"][1], touch)
    wr, el, sh = pair(xy, 9), pair(xy, 7), pair(xy, 5)
    reach = blur(np.arcsin(np.clip(p["shoulder_forward"] / body.collar, 0, 1)), 2)
    lift = blur(np.arcsin(np.clip(p["shoulder_lift"] / body.collar, 0, 1)), 2)
    scale = camera.pixels[0] / 540
    speed = np.maximum(0.0, blur(norm(np.gradient(wr, axis=0)), 3.1))
    sigma = np.clip(speed / (22 * scale), 0, 1)
    dyn = np.tile([0.048, 0.048, 0.125, 0.125, 0.125, 0.152, 0.152, 0.152], 2)
    accel = np.array([0.013, 0.013, 0.018, 0.018, 0.018, 0.019, 0.019, 0.019])
    acc = (accel[None, None, :] * (0.79 + 0.89 * sigma)[:, :, None]).reshape(n, -1)
    elbow_acc = (0.0029 + 0.0037 * sigma)[:, :, None]
    wrist_acc = (0.0031 + 0.0054 * sigma)[:, :, None]

    def clavicle(a, b):
        return chest @ euler(-SIGN * a, -SIGN * b, 0)

    def joints(x):
        q = x.reshape(n, 2, 8)
        rotation = clavicle(q[..., 0], q[..., 1])
        shoulders = base + mv(rotation, axis) * body.collar
        upper, lower = unit(q[..., 2:5]), unit(q[..., 5:8])
        elbows = shoulders + upper * body.upper_arm
        wrists = elbows + lower * body.forearm
        return shoulders, elbows, wrists, upper, lower, rotation

    def seed():
        a, b = body.upper_arm, body.forearm
        shoulders = base + mv(clavicle(reach, lift), axis) * body.collar
        elbows = camera.inverse(el, elbow_depth)
        guess = camera.inverse(wr, wrist_depth) - shoulders
        length = np.minimum(a + b - 0.001, np.maximum(max(abs(a - b) + 0.001, 0.127), norm(guess)))
        along = (a**2 + length**2 - b**2) / (2 * length)
        ray = unit(guess)
        pole = orth(ray, elbows - shoulders + 0.054 * side - 0.048 * Z + 0.018 * Y)
        mid = shoulders + along[..., None] * ray + np.sqrt(np.maximum(0.00001, a**2 - along**2))[..., None] * pole
        u = unit(blur(mid - shoulders, 1.5))
        v = unit(blur(shoulders + length[..., None] * ray - mid, 1.5))
        return np.concatenate([reach[..., None], lift[..., None], u, v], axis=-1).reshape(n, -1)

    def terms(x):
        q = x.reshape(n, 2, 8)
        protraction, elevation = np.moveaxis(q[:, :, :2], -1, 0)
        shoulders, elbows, wrists, u, v, _ = joints(x)
        collision = clearance(shoulders, elbows, wrists, face, fit["P"], top, knee)
        cross = np.cross(side, u)
        turn = np.cross(cross, front[:, None])
        socket = front[:, None] + turn + np.cross(cross, turn) / np.maximum(0.10, 1 + dot(side, u))[..., None]
        hinge = softplus(-0.10 - dot(socket, v), 0.05) / 0.070
        unit_cost = columns((norm(q[:, :, 2:5]) - 1.0) / 0.045, (norm(q[:, :, 5:]) - 1.0) / 0.045)
        bounds = columns(
            (protraction - reach) / 0.191,
            (elevation - lift) / 0.144,
            softplus(abs(protraction - 0.12) - 0.5, 0.035) / 0.06,
            softplus(abs(elevation - 0.185) - 0.46, 0.036) / 0.06,
            softplus(-0.82 - dot(u, v), 0.022) / 0.025,
            softplus(-0.51 - dot(u, side), 0.03) / 0.093,
            softplus(-0.67 - dot(u, front[:, None]), 0.040) / 0.102,
        )
        image = columns(
            image_error(camera, shoulders, sh, p.get("arm_shoulder_sigma", 10.6 * scale)),
            image_error(camera, elbows, el, p["elbow_sigma"]),
            image_error(camera, wrists, wr, p["wrist_sigma"]),
        )
        points = np.concatenate([wrists, elbows], axis=1)
        prior = columns(
            (wrists[:, :, 1] - wrist_depth) / 0.095,
            (elbows[:, :, 1] - elbow_depth) / 0.084,
            (points - knee[:, None] - p["touch_offset"]) * touch[:, None, None] / p["touch_sigma"],
        )
        return columns(image, unit_cost, bounds, prior, collision, hinge), x / dyn, columns(x, elbows, wrists)

    weight = 1.0 / columns(
        0.5 * (acc[:-2] + acc[2:]),
        np.broadcast_to(elbow_acc[1:-1], (n - 2, 2, 3)),
        np.broadcast_to(wrist_acc[1:-1], (n - 2, 2, 3)),
    )
    initial = p["initial_arms"] if "initial_arms" in p else seed()
    x, history = optimize(
        initial, terms, 24, np.tile([0.3, 0.3, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45], 2), curvature=weight
    )
    shoulder, elbow, wrist, upper, lower, clav = joints(x)
    return dict(x=x, B=shoulder, E=elbow, W=wrist, u=upper, v=lower, clav=clav, C=base), history
