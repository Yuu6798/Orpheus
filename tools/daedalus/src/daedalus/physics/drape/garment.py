"""Direct point/face contact inequalities on articulated, skinned cloth and hair.

The only state variables are the actual rigid Sway links. A triangle centroid
carries the union of its three vertices' 4-bone weights. Each normal impulse
has a Jacobian on all ancestor rotations plus an axial roll on the final
bone. Body transforms, skin weights, topology and collision radii stay fixed.
"""

from __future__ import annotations

import numpy as np

from ...rig import quaternion as Q
from .skin_contact import submesh


def angles(e, aim, d, roll, *, links=None):
    axis = e.d0 if links is None else e.d0[links]
    q = Q.multiply(Q.arc(Q.rotate(aim, axis), d), aim)
    spin = np.concatenate((axis * np.sin(roll[..., None] * 0.5), np.cos(roll[..., None] * 0.5)), axis=-1)
    return Q.matrix(Q.multiply(q, spin))


def place(p, d, t, m):
    e = p.e
    r = angles(e, p.aim[t], d, p.roll[t])
    j = len(m) - p.nlink
    m[j:, :3, :3] = r
    m[j:, :3, 3] = p.ops.forward(d, p.root[t], e.above) - np.einsum("nij,nj->ni", r, e.head0)


def update(p, d, t, m, garment, idx, obs, step):
    e = p.e
    sel = np.argsort(-obs[:, 6], kind="stable")
    sel = sel[obs[sel, 6] > 0.00015][:400]
    if not len(sel):
        return 0.0
    moved = p.ops.linear_contact(
        idx[sel], obs[sel], garment, m, d, p.roll[t], e.head0, e.first, e.long, len(m) - p.nlink, step, 3
    )
    residual = 0.0
    for k in np.unique(p.index[moved]):
        a, b = p.lim[k : k + 2]
        r, _ = p.ops.project_chain(d, p.root[t], e.long, a, b, t, p.field, 25, 0.0001)
        residual = max(r, residual)
    place(p, d, t, m)
    return residual


def evaluate(p, d, frame, garment, body, ids, N, ring):
    m = p.body[frame].copy()
    place(p, d, frame, m)
    table = p.ops.hash_triangles(p.ops.lbs(body, m), body[-1], 200.0)

    initial = d.copy()
    base = p.roll[frame].copy()
    best = initial.copy()
    spin = base.copy()
    err = 1.0e9
    backup = []
    bar = 0.0
    active_ids = ids
    for it in range(N + 1):
        q = p.ops.lbs(garment, m)
        hit, x = p.ops.witnesses(q, garment[-1], active_ids, table)
        worst = x[:, 6].max(initial=0.0) * 1.0e3
        area = (x[:, 6] > 0.0005).sum()
        violation = np.maximum(x[:, 6] * 1.0e3 - 0.50, 0.0)
        v = worst + np.linalg.norm(violation) * 0.025 + bar * 1.0e5
        backup.append([worst, int(area), bar * 1000])
        if v < err:
            err = v
            point = it
            best[:] = d
            spin[:] = p.roll[frame]
        if it == 0 and ring and worst > 3.0:
            from .sleeve import select_ring

            vtx = hit[x[:, 6] > 0.003]
            tri = vtx >= len(q)
            vtx[tri] = garment[-1][vtx[tri] - len(q), 0]
            for tag in ("B", "C"):
                if np.any(p.cells[tag][2][vtx] < 8):
                    select_ring(p, d, frame, m, tag, garment, table)
            place(p, d, frame, m)
            continue
        if worst <= 0.48 and bar <= 0.00025:
            break
        if it == N:
            break
        if it >= 4 and worst < 1.45:
            break
        if it >= point + 6:
            d[:] = best
            p.roll[frame] = spin
            place(p, d, frame, m)
            q = p.ops.lbs(garment, m)
            hit, x = p.ops.witnesses(q, garment[-1], active_ids, table)
        bar = update(p, d, frame, m, garment, hit, x, 0.85 if it < 8 else 0.58)
    p.roll[frame] = spin
    d[:] = best
    return dict(
        f0=frame,
        sweeps=it,
        best=point,
        raw_start_mm=backup[0][0],
        raw_end_mm=backup[point][0],
        n0=backup[0][1],
        n1=backup[point][1],
        max_rotation_deg=float(abs(spin - base).max() * 180 / np.pi),
        delta_link_mm=np.linalg.norm(best - initial, axis=1).max() * 1000,
    )


def solve_surface(p, d):
    from .sleeve import prepare, ring_cells

    prepare(p)

    p.roll = np.zeros(d.shape[:2])
    p.records["real_contact"] = {}
    z = p.model
    for i, (key, (a, b)) in enumerate(p.rig.pairs.items()):
        A = submesh(z, a)
        B = submesh(z, b)
        if i == 0:
            p.cells = {tag: ring_cells(A, len(p.names) - p.nlink + p.links[tag][0]) for tag in ("B", "C")}

        q = np.arange(len(A[0]) + (0 if i == 1 else len(A[3])), dtype=np.int32)
        frames = range(len(d))
        rows = []
        schedule, source = order_by_fold(p, d, frames, A, B, q) if i == 0 else (list(frames), {})
        for t in schedule:
            p.near = None
            if t in source:
                u = source[t]
                p.near = Q.rotate(p.aim[t], Q.rotate(Q.back(p.aim[u]), d[u]))
            r = evaluate(p, d[t], t, A, B, q, 18, i == 0)
            rows.append(r)
        rows.sort(key=lambda x: x["f0"])
        if i == 0:
            from .release import release

            release(p, d, A, B, q, rows)
        settle(p, d, A, B, q, rows)
        p.records["real_contact"][key] = dict(probe_count=len(q), surface_triangles=len(B[3]), rows=rows)
    p.records["rings"] = p.ring_choice
    return d


def order_by_fold(p, d, frames, A, B, q):
    """Advance from the tightest fold toward both sides of a predicted contact."""
    source = {}
    candidates = []
    schedule = []
    m = p.matrices(d)
    for t in frames:
        witness = p.ops.witnesses(
            p.ops.lbs(A, m[t]), A[-1], q, p.ops.hash_triangles(p.ops.lbs(B, m[t]), B[-1], 200.0)
        )[1]
        if witness[:, 6].max(initial=0.0) > 0.003:
            candidates.append(t)
    for span in np.split(candidates, np.where(np.diff(candidates) > 1)[0] + 1):
        if not len(span):
            continue
        arm = np.array([p.names.index(s.hand) for s in p.rig.sides])
        shoulder = np.array([p.names.index(s.shoulder) for s in p.rig.sides])

        def positions(idx, span=span):
            mat = m[span.astype(int)][:, idx]
            return np.einsum("tnij,nj->tni", mat[:, :, :3, :3], p.sk.rest[idx]) + mat[:, :, :3, 3]

        reach = np.linalg.norm(positions(arm) - positions(shoulder), axis=2).sum(1)
        mid = int(span[reach.argmin()])
        for t in sorted(span.astype(int), key=lambda x: (abs(x - mid), x)):
            schedule.append(t)
            if t != mid:
                source[t] = t + int(np.sign(mid - t))
    schedule += sorted(set(frames) - set(schedule))
    return schedule, source


def settle(p, d, A, B, q, rows):
    """Final low-amplitude correction. Re-evaluate only unresolved sample sets."""
    for row in rows:
        if row["raw_end_mm"] <= 0.36:
            continue
        t = row["f0"]
        m = p.body[t].copy()
        table = p.ops.hash_triangles(p.ops.lbs(B, m), B[-1], 200.0)
        orig = d[t].copy()
        place(p, d[t], t, m)
        cost = np.inf
        best_id = 0
        bar = 0.0
        for j in range(9):
            hit, wit = p.ops.witnesses(p.ops.lbs(A, m), A[-1], q, table)
            err = wit[:, 6] * 1000
            peak = err.max(initial=0.0)
            area = np.maximum(err - 0.36, 0.0)
            val = peak + 0.045 * np.linalg.norm(area) + bar * 1e6
            if val < cost and np.linalg.norm(d[t] - orig, axis=1).max() <= 0.009:
                best_id = j
                cost = val
                best = d[t].copy()
                spin = p.roll[t].copy()
                row["raw_end_mm"] = peak
                row["n1"] = int((err > 0.5).sum())
            if peak <= 0.34 or j == 8:
                break
            bar = update(p, d[t], t, m, A, hit, wit, 0.43)
        row["polish"] = best_id
        d[t] = best
        p.roll[t] = spin
