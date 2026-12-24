"""Hands and sleeves that stay out of the character: its clothes, its trunk, its head and what it wears on it.

Both parts only act where the character file describes something. The finished picture is checked separately:
these are guides for the choreography, not a collision test.
"""

import numpy as np

from ..kinematics import X, blur, mv, norm, swing, two_link, unit


def outside(clothes, name, point, radius):
    """How far (metres), and in which direction, a ball of ``radius`` has to move out to clear the clothes.

    ``name``: "top" (jacket, in the bind pose of the chest) or "low" (belt and skirt, of the pelvis).
    """
    g = clothes[name]
    table = g["r"]
    ox, oy = clothes["centre"]
    x, y = point[:, 0] - ox, point[:, 1] - oy
    r = np.hypot(x, y)
    row, col = (point[:, 2] - g["z0"]) / g["dz"] - 0.5, np.degrees(np.arctan2(y, x)) % 360 / g["da"] - 0.5
    i, k = np.floor(row).astype(int), np.floor(col).astype(int)
    fi, fk = row - i, col - k
    wall, sure = np.zeros(len(r)), np.zeros(len(r))
    for di, wi in ((0, 1 - fi), (1, fi)):
        for dk, wk in ((0, 1 - fk), (1, fk)):
            a, ok = np.clip(i + di, 0, len(table) - 1), (i + di >= 0) & (i + di < len(table))
            v = table[a, (k + dk) % table.shape[1]]
            ok &= np.isfinite(v)
            w = np.where(ok, wi * wk, 0)
            wall += w * np.where(ok, v, 0)
            sure += w
    wall = np.where(sure > 0.25, wall / np.maximum(sure, 1e-6), -1.0)
    need = np.maximum(0, wall + radius + clothes["air"][name] - r) * (wall > 0)
    return need[:, None] * np.column_stack([x, y, np.zeros_like(x)]) / np.maximum(r, 1e-6)[:, None]


def _held(most):
    """The largest move of the two neighbours on either side: evened out, it still clears the clothes."""
    near = most.copy()
    for d in (-2, -1, 1, 2):
        q = np.roll(most, d, axis=0)
        q[: max(d, 0)] = 0
        if d < 0:
            q[d:] = 0
        more = norm(q) > norm(near)
        near[more] = q[more]
    return near


def dressed(who, R, base, sign, arm, offset, past, fingers, free, rate, rounds=7):
    """A body that sways carries its clothes into hands that hang or cross close to it.

    Move the hand out just far enough, along a soft curve in time, and bend the arm to it. ``base``: the joint
    of the shoulder; ``arm``: directions of upper arm and forearm in the frame of the chest; ``offset`` and
    ``past``: how the hand sits on the forearm; ``fingers`` (0..1): whether they stick out; ``free``: 0 where a
    hand has its place on the body.
    """
    u, v = arm
    if not who.clothes:
        return u, v
    axis = sign * X
    joint, chest = who.ribs_on(R)
    arms, hips = R["UpperChest"], R["Hips"]
    away = np.zeros_like(u)
    start = base + mv(arms, who.upper * u + who.fore * v)
    parts = (("top", chest, joint, who.ribs), ("low", hips, 0.0, who.hips))
    un, vn = u, v
    for _ in range(rounds):
        wrist = start + away
        bent = mv(arms.swapaxes(1, 2), wrist - base)
        elbow, tip = two_link(np.zeros_like(wrist), bent, who.upper, who.fore, u)
        un, vn = unit(elbow), unit(tip - elbow)
        hand = arms @ swing(vn, past) @ swing(un, vn) @ swing(np.broadcast_to(axis, un.shape), un) @ offset
        fore = mv(arms, vn)
        most = np.zeros_like(u)
        for along, thumb, palm, thick, open_only in who.hand:
            at = wrist + (along * fore if along < 0 else mv(hand, np.array([sign * along, -thumb, -palm])))
            size = thick * (fingers if open_only else 1.0)
            for name, frame, zero, rest in parts:
                push = mv(frame, outside(who.clothes, name, rest + mv(frame.swapaxes(1, 2), at - zero), size))
                if open_only:
                    push = push * (fingers > 0.05)[:, None]
                more = norm(push) > norm(most)
                most[more] = push[more]
        most *= free[:, None]
        if norm(most).max() < 0.0008:
            break
        away += blur(_held(most), 0.030 * rate)
    if not np.any(away):
        return u, v
    return un, vn


def guard(keep_out, origin, elbow, wrist, fingers, sign, head, rate):
    """A turn of the whole arm about the shoulder that keeps it out of trunk, head, headgear and long hair.

    Everything in the frame of the dancer's upper chest. ``keep_out`` (metres): ``torso``, ``head`` and ``hair``
    are half widths, ``above`` is how high the headgear stands over the joint of the head, ``margin`` is added.
    """
    n = len(elbow)
    adjust = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    margin, hair = keep_out["margin"], keep_out["hair"]
    volumes = [
        (np.zeros_like(head), -0.32, 0.015, keep_out["torso"]),
        (head, 0.06, keep_out["above"], keep_out["head"]),
    ]
    samples = [(1 - u) * elbow + u * wrist for u in (0.12, 0.45, 0.72, 1)] + [fingers]
    for _ in range(4):
        delta = np.zeros_like(elbow)
        for sample in samples:
            point = origin + np.einsum("nij,nj->ni", adjust, sample - origin)
            push = np.zeros_like(elbow)
            for anchor, lo, hi, r in volumes:
                v = point - anchor
                v[:, 2] -= np.clip(v[:, 2], lo, hi)
                push += unit(v) * np.maximum(0, r + margin - norm(v))[:, None]
            near = (point[:, 1] > 0.055) & (point[:, 1] < 0.26) & (point[:, 2] < 0.24)
            push[:, 0] += sign * np.where(near, np.maximum(0, hair + margin - abs(point[:, 0])), 0.0)
            take = norm(push) > norm(delta)
            delta[take] = push[take]
        aim = np.einsum("nij,nj->ni", adjust, wrist - origin)
        correction = blur(delta, max(0.01, 0.025 * rate))
        adjust = swing(unit(aim), unit(aim + correction)) @ adjust
    return adjust
