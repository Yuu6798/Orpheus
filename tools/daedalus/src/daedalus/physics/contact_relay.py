"""One motion dependency interval per rigid-carrier projection task."""

from dataclasses import replace

import numpy as np

from .ledger import fingerprint, identities


def prepare_jobs(groups, matrices, plan, ledger, clock):
    jobs = []
    cached = {}
    records = []
    for g in groups:
        geometry = plan["groups"][g.name]
        body_plan = [(n, plan["receivers"][n]) for n in g.receivers]
        params = {k: v for k, v in plan.items() if k not in ("groups", "receivers")}
        common = fingerprint(ledger.common, geometry, body_plan, params, g.name, g.ids, g.bones)
        remaining = []
        ids = None
        for span, key in identities(matrices, g.dependencies, clock, common, False):
            identity = span.record(g.name, key)
            records.append(identity)
            hit = ledger.lookup("contact", identity)
            if hit is None:
                remaining.extend(range(span.first, span.stop))
                continue
            if ids is None:
                order = np.argsort(ledger.ids)
                ids = order[np.searchsorted(ledger.ids[order], g.ids)]
                if not np.array_equal(ledger.ids[ids], g.ids):
                    raise ValueError("cached cloth vertex order mismatch")
            block = slice(span.first, span.stop)
            off = ledger.cloth[block][:, ids]
            trans = ledger.poses[block][:, g.bones][..., :3, 3]
            stats = ledger.groups[g.name]["samples"][block]
            cached.setdefault(g.name, []).append((block, off, trans, stats))
        if remaining:
            jobs.append(replace(g, frames=tuple(remaining)))
    return jobs, cached, sorted(records, key=lambda r: (r["first"], r["group"]))


def _install(offsets, poses, begin, end, g, stats, block, off, t, samples):
    offsets[block, begin:end] = off
    for k in range(len(g.bones)):
        poses[block, g.bones[k], :3, 3] = t[:, k]
    for row in samples:
        f = row["frame"]
        if stats[f] is not None:
            raise ValueError("overlapping contact frames")
        stats[f] = row


def assemble(groups, results, cached, matrices):
    """Recover original order. Every frame is assigned exactly once."""
    poses = matrices.copy()
    by_name = {name: (off, t, stats) for name, off, t, stats in results}
    offsets = np.empty((len(poses), sum(len(g.ids) for g in groups), 3), np.float32)
    begin = 0
    metrics = {}
    for g in groups:
        end = begin + len(g.ids)
        stats = [None] * len(poses)

        for hit in cached.get(g.name, []):
            _install(offsets, poses, begin, end, g, stats, *hit)
        if g.name in by_name:
            off, t, samples = by_name[g.name]
            _install(offsets, poses, begin, end, g, stats, [r["frame"] for r in samples], off, t, samples)
        if any(row is None for row in stats):
            raise ValueError("missing contact frames")
        metrics[g.name] = dict(vertices=len(g.ids), bones=len(g.bones), samples=stats)
        begin = end
    return poses, offsets, metrics
