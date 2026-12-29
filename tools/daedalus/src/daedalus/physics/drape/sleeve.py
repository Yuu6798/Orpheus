"""Cyclic conditional search across adjacent sleeve columns.
Every nonrigid sleeve vertex in this rig is influenced by at most two neighbouring
chains. A column state is its four rotated links, projected off the body. Use
the skinned panel between *both* proposed states when selecting the ring.
"""

import numpy as np


def ring_cells(garment, offset):
    """Spread the broad-phase landmarks in bind-space, on both faces of the cloth."""
    v, j, w, f = garment
    chains = np.where((w > 0) & (j >= offset) & (j < offset + 32), (j - offset) // 4, -1)
    mn = np.min(np.where(chains < 0, 100, chains), axis=1)
    mx = chains.max(1)
    who = np.where((mn == 0) & (mx == 7), 7, mn)
    if not np.all((mx < 0) | (mn == mx) | ((mx - mn) == 1) | ((mn == 0) & (mx == 7))):
        raise ValueError("only adjacent sleeve columns may share a triangle")
    for block in (chains, chains[f].reshape(len(f), -1)):
        wrap = (block == 0).any(axis=1) & (block == 7).any(axis=1)
        if np.any(wrap & ((block > 0) & (block < 7)).any(axis=1)):
            raise ValueError("only adjacent sleeve columns may share a triangle")
    indices = []
    for e in range(8):
        eligible = np.flatnonzero(who == e)
        x = v[eligible]
        pick = eligible[np.unique(np.floor(x / 0.0085).astype(int), axis=0, return_index=True)[1]]
        indices.append(pick if len(pick) <= 112 else pick[np.linspace(0, len(pick) - 1, 112).round().astype(int)])
    a = mn[f].min(1)
    b = mx[f].max(1)
    if not np.all((b < 0) | (a == b) | ((b - a) == 1) | ((a == 0) & (b == 7))):
        raise ValueError("only adjacent sleeve columns may share a triangle")
    panels = np.where((a == 0) & (b == 7), 7, a)
    return (
        np.concatenate(indices).astype(np.int32),
        np.r_[0, np.cumsum([len(r) for r in indices])],
        np.r_[who, panels],
    )


def cycle(pairs):
    """Minimum additive cost over a closed eight-column loop. Stable tie breaking."""

    prev = pairs[0]
    route = []
    for e in range(1, 7):
        z = prev[:, :, None] + pairs[e][None, :, :]
        prev = z.min(1)
        route.append(z.argmin(1))
    totals = prev + pairs[7].T
    first, last = np.unravel_index(totals.argmin(), totals.shape)
    ids = [last]
    for p in reversed(route):
        ids.append(p[first, ids[-1]])
    return np.array([first] + ids[::-1]), float(totals[first, last])


def prepare(p):
    from .partition import unit

    tensor = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    stencil = unit(tensor[(tensor != 0).any(1)])
    p.stencil = np.concatenate((stencil * 0.42, stencil * 1.07))
    p.ring_choice = []


def select_ring(p, d, t, m, tag, garment, table, full=False):
    from .garment import angles
    from .partition import unit

    lo = p.links[tag][0]
    offset = len(m) - p.nlink + lo
    block = slice(lo, lo + 32)
    a = p.e
    R = p.body[t, p.names.index(p.rig.chest), :3, :3]
    ids, prefix, who = p.cells[tag]
    # Sample directional corrections in thorax coordinates. Modes with no
    # collision need no such bank. All projected alternatives preserve length.
    guide = p.rest[t, block]
    inc = p.stencil @ R.T
    lengths = a.long[block, None]
    bank0 = unit(guide[None] + lengths * inc[:, None, :]) * lengths
    bank1 = unit(d[block][None] + lengths * inc[26:, None, :] * 0.58) * lengths
    choices = np.concatenate((d[None, block], guide[None], bank0, bank1))
    if p.near is not None:
        adj = p.near[block]
        extra = unit(adj[None] + lengths * inc[:26, None, :] * 0.65) * lengths
        choices = np.concatenate((choices, adj[None], unit(0.5 * (adj + guide))[None] * lengths, extra))
    n = len(choices)
    bank = np.broadcast_to(d, (n, *d.shape)).copy()
    bank[:, block] = choices
    valid = p.ops.bank_project(bank, t, p.root[t], a.long, lo, p.field)
    # Retain a pre-screened set of distinct shapes for each column.
    P = bank[:, block].reshape(n, 8, 4, 3)
    lens = a.long[block].reshape(8, 4)
    dist = ((P - guide.reshape(8, 4, 3)) ** 2).sum((2, 3))
    dev = ((P - d[block].reshape(8, 4, 3)) ** 2).sum((2, 3))
    c = (P[:, :, 1:] * P[:, :, :-1]).sum(-1) / (lens[:, 1:] * lens[:, :-1])
    bend = np.minimum(0.0, c - 0.45) ** 2
    cost = dist * 340.0 + dev * 75.0 + bend.sum(2) * 3.0
    if p.near is not None:
        diff = P - adj.reshape(8, 4, 3)[None]
        temporal = (np.cumsum(diff, axis=2) ** 2).sum((2, 3))
        cost += temporal * 1280.0
    nsave = 30 if not full else n
    if not full:
        use = np.zeros((nsave, 8), np.int32)
        for j in range(8):
            opts = np.flatnonzero(valid[j])
            q = P[opts, j].reshape(len(opts), 12)
            dist2 = ((q[None] - q[:, None]) ** 2).sum(2)
            price = 1.0 + cost[opts, j] * 0.15
            current = cost[opts, j].argmin()
            use[1, j] = opts[current]
            score = np.minimum(dist2[0], dist2[current])
            for k in range(2, nsave):
                current = (score / price).argmax()
                use[k, j] = opts[current]
                score = np.minimum(score, dist2[current])
        bank = bank[:nsave].copy()
        jj = np.arange(8)[None, :]
        bank[:, block] = P[use, jj].reshape(nsave, 32, 3)
        P = bank[:, block].reshape(nsave, 8, 4, 3)
        cost = cost[use, jj]
        valid = np.ones((8, nsave), bool)
    mats = np.broadcast_to(m, (nsave, *m.shape)).copy()
    r = angles(a, p.aim[t], bank, np.broadcast_to(p.roll[t], bank.shape[:2]))
    end = p.root[t, lo : lo + 32 : 4][None, :, None] + np.cumsum(P, axis=2)
    head = end - P
    mats[:, offset : offset + 32, :3, :3] = r[:, block]
    mats[:, offset : offset + 32, :3, 3] = head.reshape(nsave, 32, 3) - np.einsum(
        "tnij,nj->tni", r[:, block], a.head0[block]
    )
    X, Y = p.ops.edges(ids, prefix, garment, offset, mats)
    damage = p.ops.risks(X, Y, prefix, table, valid)
    ref = a.tail0[block].reshape(8, 4, 3)
    rr = np.linalg.norm(ref - np.roll(ref, -1, axis=0), axis=-1)
    q = end.transpose(1, 0, 2, 3)
    width = np.linalg.norm(q[:, :, None] - np.roll(q, -1, axis=0)[:, None], axis=-1)
    strain = np.square((width - rr[:, None, None, :]) / 0.043).sum(-1)
    price = damage + cost.T[:, :, None] + strain * 1.55
    # Cutting planes: a sampled solution may still intersect on the lining
    # or between support points. Test every skinned vertex + every centroid
    # of this sleeve. Feed only missed witnesses back into the local cycle.
    all_probes = np.flatnonzero(who < 8).astype(np.int32)
    used = np.zeros(len(who), bool)
    used[ids] = True
    scores = []
    pose = m.copy()
    record = 1.0e12
    for _ in range(11):
        choice, energy = cycle(price)
        for col, i in enumerate(choice):
            sel = slice(offset + col * 4, offset + (col + 1) * 4)
            pose[sel] = mats[i, sel]
        hit, witness = p.ops.witnesses(p.ops.lbs(garment, pose), garment[-1], all_probes, table)
        depth = witness[:, 6] * 1.0e3
        top = depth.max(initial=0.0)
        scores.append(top)
        score = top * top + 0.04 * (depth**2).sum() + 0.004 * energy
        if score < record:
            record = score
            result = choice
            final = energy
        if top <= 1.35:
            break
        add = []
        for j in range(8):
            mask = (who[hit] == j) & (~used[hit]) & (depth > 0.75)
            keep = hit[mask][np.argsort(-depth[mask], kind="stable")[:14]]
            add.append(keep)
        extra = np.concatenate(add)
        if not len(extra):
            break
        used[extra] = True
        part = np.r_[0, np.cumsum([len(z) for z in add])]
        u, v = p.ops.edges(extra, part, garment, offset, mats)
        incr = p.ops.risks(u, v, part, table, valid)
        damage += 1.5 * incr
        price += 1.5 * incr
    d[block] = P[result, np.arange(8)].reshape(32, 3)
    p.ring_choice.append(
        dict(
            f0=t,
            group=tag,
            bank=n,
            retained=nsave,
            cost0=float(price[:, 0, 0].sum()),
            cost1=final,
            mesh0=float(damage[:, 0, 0].sum()),
            mesh1=float(damage[np.arange(8), result, np.roll(result, -1)].sum()),
            chosen=result,
            controls=used.sum(),
            rounds_mm=scores,
        )
    )
