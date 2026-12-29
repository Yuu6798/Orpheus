"""Bounded motion relay: one LBS evaluation, one independent solve per connected set of chains.

Links, sheets, chain parents and the hair/cloth constraint are kept together.
No correction or integration state is allowed to leak across a reset.
"""

from copy import copy
from dataclasses import replace
from functools import partial
from tempfile import TemporaryDirectory

import numpy as np

from .. import workers
from ..craft.sway import body_of
from ..recast.rig import restore, skeleton
from .ledger import fingerprint, identities
from .lookahead import REST, Correction, Rollout, choose
from .motion import read_npz


def _components(sway):
    """Compute a stable partition. Attaching to the same driver is read-only."""
    owner = list(range(len(sway.bones)))

    def find(a):
        while a != owner[a]:
            owner[a] = owner[owner[a]]
            a = owner[a]
        return a

    def join(a, b):
        if min(a, b) < 0 or max(a, b) >= len(owner):
            raise ValueError("invalid chain coupling")
        i, j = find(a), find(b)
        owner[max(i, j)] = min(i, j)

    sheets = {}
    for i, b in enumerate(sway.bones):
        for k in ("left", "right", "above"):
            if b[k] != -1:
                join(i, b[k])
        if b["sheet"] >= 0:
            join(i, sheets.setdefault(b["sheet"], i))
    for i, j, _ in sway.links:
        join(i, j)
    if sway.cloth and sway.hair:
        joint = sway.cloth[0]
        for i in [*sway.cloth, *sway.hair]:
            join(joint, i)
    parts = {}
    for i in range(len(owner)):
        parts.setdefault(find(i), []).append(i)
    return list(parts.values())


def _subset(original, ids, index):
    sway = copy(original)
    remap = {k: i for i, k in enumerate(ids)}
    remap[-1] = -1
    sway.bones = []
    drivers = set()
    active = set()
    for i in ids:
        b = original.bones[i].copy()
        for key in ("left", "right", "above"):
            b[key] = remap[b[key]]
        for key in ("at", "follow", "hang"):
            drivers.add(b[key])
        active.update(b["avoid"])
        active.update(b.get("holds") or [])
        sway.bones.append(b)
    sway.links = [(remap[a], remap[b], limit) for a, b, limit in original.links if a in remap]
    sway.bars = [bar for bar in original.bars if bar["name"] in active]
    drivers.update(bar["bone"] for bar in sway.bars)
    sway.hair = [remap[i] for i in original.hair if i in remap]
    sway.cloth = [remap[i] for i in original.cloth if i in remap]
    sway._at = {b["name"]: i for i, b in enumerate(sway.bones)}
    sway.chains = {name: c for name, c in original.chains.items() if c[0] in sway._at}
    return sway, np.array(sorted(index[n] for n in drivers), dtype=np.int64)


def _integrate(item, *, sk, fps, arrays, mapped):
    name, sway, missing = item
    inputs = workers.reopen(arrays) if mapped else arrays
    turn, place = inputs["turn"], inputs["place"]
    air = np.broadcast_to(np.asarray(sway.wind, dtype=float), (len(turn), 2))

    def rollout(hz):
        return Rollout(sway, sk, fps, turn, place, air, hz)

    fine = rollout(max(240, sway.rate))
    results = []
    for span, entry in missing:
        window = span.warm, span.first, span.end
        limit = sway.lookahead.limit_mm
        baseline = fine.trials(window, [])(REST)
        choice, trials, shortlist = REST, 1, []
        if baseline > limit:
            choice, trials, shortlist = choose(fine, lambda: rollout(120), window, [], limit)
        corrections = [] if choice == REST else [Correction(span.first, span.end, choice)]
        # Prepare from the same reset even on a cache miss next to a hit.
        poses, notes = {}, {}
        fine.chunk((span.warm, span.first, span.stop), corrections, poses, notes)
        block = np.stack([poses[i] for i in range(span.first, span.stop)])
        audit = dict(
            entry,
            before_mm=baseline,
            output_mm=max(float(row["inside_mm"]) for row in notes.values()),
            choice=choice,
            trials=trials,
            shortlist=shortlist,
        )
        results.append((audit, block))
    return name, results


def actor(track, inputs, motion, clock):
    # A rigid take omits sway entirely in the normal build format.
    sk = skeleton({"sway": {}, **track.skeleton})
    path = inputs.record("motion", motion)
    base, fps, source = read_npz(sk, path, clock)
    with np.load(path, allow_pickle=False) as z:
        matrices = z["mat" if source == "target" else "rotations"]
        identity = fingerprint(z["names"], list(fps), source)
        hashes = [fingerprint(identity, p, m) for p, m in zip(z["points"], matrices, strict=True)]
    return replace(track, matrices=base, fps=fps[0] / fps[1]), fps, hashes


def integrate(track, inputs, fps, ledger, jobs, folder):
    if not track.skeleton.get("sway"):
        return track, [], 1
    if not track.recast:
        raise ValueError("motion with secondary bones requires a numerical recast rig")
    # A rigid take omits sway entirely in the normal build format.
    sk = skeleton({"sway": {}, **track.skeleton})
    sway = restore(inputs.folder, track.skeleton, {}, None)
    matrices = track.matrices.copy()
    missing = []
    entries = []
    destinations = {}
    for ids in _components(sway):
        group, drivers = _subset(sway, ids, track.index)
        name = group.bones[0]["name"]
        bones = np.array([track.index[b["name"]] for b in group.bones])
        if np.any(drivers >= len(track.names) - len(sway.bones)):
            raise ValueError("a driver must belong to the body")
        destinations[name] = bones
        work = []
        for span, sha in identities(track.matrices, drivers, fps, ledger.common, True):
            record = span.record(name, sha)
            hit = ledger.lookup("motion", record)
            if hit is None:
                work.append((span, record))
                continue
            matrices[span.first : span.stop, bones] = ledger.dynamic[span.first : span.stop, bones]
            entries.append(hit)
        if work:
            missing.append((name, group, work))

    missing.sort(key=lambda m: (-len(m[1].bones) * len(m[2]), m[0]))
    count = workers.worker_count(jobs, len(missing), 256 * 1024**2 + matrices.nbytes)
    if missing:
        turn, place = body_of(sk, track.matrices)
        arrays = dict(turn=turn, place=place)
        if count == 1:
            results = [_integrate(item, sk=sk, fps=fps, arrays=arrays, mapped=False) for item in missing]
        else:
            with TemporaryDirectory() as tmp, workers.pool(count, None) as pool:
                task = partial(_integrate, sk=sk, fps=fps, arrays=workers.mapped(tmp, arrays), mapped=True)
                results = list(pool.map(task, missing))
        for group, blocks in results:
            for record, block in blocks:
                matrices[record["first"] : record["stop"], destinations[group]] = block
                entries.append(record)
    np.savez(folder / "integration.npz", matrices=matrices)
    return replace(track, matrices=matrices), sorted(entries, key=lambda r: (r["first"], r["group"])), count
