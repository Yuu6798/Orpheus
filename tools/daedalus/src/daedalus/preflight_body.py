"""Measure finite contacts and support on the supplied motion. Never integrate or repair it."""

import numpy as np

from .preflight_data import number, row
from .recast.clearance import closest, dot, margin
from .rig.skeleton import BODY, LIMBS


def _segment_depth(head, tail, a, b, ra, rb):
    """Maximum penetration anywhere on a link, including between two clear endpoints.

    Minimize distance minus radius along the finite tapered bar. The closest point on
    the link is either an endpoint or the projection onto its supporting line.
    """
    line, q, d, growth = tail - head, head - a, b - a, rb - ra
    depth = np.maximum(margin(q, d, ra, growth), margin(tail - a, d, ra, growth))
    length2 = np.maximum(dot(line, line), 1e-30)
    start, delta = dot(q, line) / length2, dot(d, line) / length2
    offset = q - start[..., None] * line
    step = d - delta[..., None] * line
    t = closest(offset, step, growth)
    s = delta * t - start
    interior = ra + growth * t - np.linalg.norm(offset - t[..., None] * step, axis=-1)
    return np.maximum(depth, np.where((s >= 0) & (s <= 1), interior, -np.inf))


def _sections(triangles, groups):
    """Signed depth on finite Y sections. Skin and prepare each guide once per frame."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, w = b - a, c - a
    det = u[:, 0] * w[:, 2] - u[:, 2] * w[:, 0]
    valid = abs(det) > 1e-16
    low = np.minimum(np.minimum(a, b), c)
    high = np.maximum(np.maximum(a, b), c)
    for i, points in enumerate(groups):
        depth = 0.0
        for x, y, z in points:
            which = np.flatnonzero(
                valid & (low[:, 0] <= x) & (high[:, 0] >= x) & (low[:, 2] <= z) & (high[:, 2] >= z)
            )
            if len(which) < 2:
                continue
            dx, dz = x - a[which, 0], z - a[which, 2]
            s = (dx * w[which, 2] - dz * w[which, 0]) / det[which]
            r = (dz * u[which, 0] - dx * u[which, 2]) / det[which]
            inside = (s >= -1e-12) & (r >= -1e-12) & (s + r <= 1 + 1e-12)
            hits = (a[which, 1] + s * u[which, 1] + r * w[which, 1])[inside]
            # A shared edge is a single crossing. Pair crossings, not unrelated
            # front and back extrema across the empty space between folds.
            hits = np.unique(np.round(hits, 12))
            if hits.size and hits.size % 2 == 0:
                depth = max(depth, np.minimum(y - hits[::2], hits[1::2] - y).max())
        yield i, depth


def _guides(track, chains):
    """Supplementary closed mesh guides, without any lateral extrapolation."""
    mesh = track.mesh
    for guide in track.rig.get("preflight_guides", []):
        part = mesh["part_names"].tolist().index(guide["part"])
        faces = mesh["faces"][(mesh["part"][mesh["faces"]] == part).all(axis=1)]
        if not len(faces):
            raise ValueError("empty guide surface")
        ids, local = np.unique(faces.ravel(), return_inverse=True)
        names = guide["chains"]
        samples = []
        for name in names:
            h, t = chains[name]
            samples.append(np.concatenate([h, (h + t) * 0.5, t], axis=1))
        depths = np.zeros((len(names), track.frames))
        for frame in range(track.frames):
            v = track.vertices(frame, ids)[local].reshape(-1, 3, 3)
            for i, depth in _sections(v, (s[frame] for s in samples)):
                depths[i, frame] = depth
        yield from zip(names, depths, strict=True)


def _bars(track):
    """Basic chains join pivots. A frozen sway link also has a distinct endpoint."""
    chains = {}
    for name, bones in track.skeleton.get("chains", {}).items():
        pivots = track.points[:, [track.index[b] for b in bones]]
        if len(bones) >= 2:
            chains[name] = pivots[:, :-1], pivots[:, 1:]
    for name, bones in track.skeleton.get("sway", {}).items():
        if bones and all(b in track.links for b in bones):
            links = [track.links[b] for b in bones]
            chains[name] = tuple(
                np.stack([track.carried(link["name"], link[end]) for link in links], axis=1)
                for end in ("head", "tail")
            )
    for bar in track.rig.get("capsules", []):
        if track.coords is None:
            raise ValueError("capsules need take coordinates")
        a, b = (track.carried(bar["bone"], track.coords.points(bar[k]))[:, None] for k in ("a", "b"))
        radius = number(bar["radius"], "capsule radius", 1e-12) * track.coords.px_to_m
        for name in track.skeleton.get("chains", {}):
            if name in chains:
                yield name, _segment_depth(*chains[name], a, b, radius, radius).max(1), "capsule"
    for bar in track.recast.get("bars", []):
        a, b = (track.carried(bar["bone"], bar[k])[:, None] for k in ("a", "b"))
        ra, rb = (number(bar[k], "bar radius", 1e-12) for k in ("ra", "rb"))
        for name, bones in track.skeleton.get("sway", {}).items():
            active = []
            gaps = []
            for i, bone in enumerate(bones):
                link = track.links[bone]
                if bar["name"] in link["avoid"] or bar["name"] in (link.get("holds") or ()):
                    active.append(i)
                    gaps.append(float(link["gap"]))
            if active:
                h, t = chains[name]
                depth = _segment_depth(h[:, active], t[:, active], a, b, ra, rb)
                yield name, (depth + gaps).max(1), "capsule"
    for name, depths in _guides(track, chains):
        yield name, depths, "guide"


def collision_bars(track, limit, fail):
    groups = {}
    counts = {"capsule": 0, "guide": 0}
    for name, depth, kind in _bars(track):
        counts[kind] += 1
        group = groups.setdefault(name, np.zeros(track.frames))
        np.maximum(group, depth, out=group)
    if not groups:
        return row("collision_bars", "not_run", "no registered chain and finite body shape pair")

    def stats(depth):
        mm = np.round(depth * 1000, 9)
        maximum = float(mm.max())
        return dict(
            status="fail" if maximum > fail else ("warn" if maximum > limit else "pass"),
            max_mm=maximum,
            worst_frame=int(mm.argmax()),
            over_limit_frames=int((mm > limit).sum()),
            over_fail_frames=int((mm > fail).sum()),
        )

    all_depths = np.maximum.reduce(list(groups.values()))
    overall = stats(all_depths)
    metrics = dict(
        **overall,
        bar_limit_mm=limit,
        bar_fail_mm=fail,
        pairs=counts,
        groups={name: stats(depth) for name, depth in sorted(groups.items())},
    )
    problems = [
        dict(frame=int(i), mm=float(mm)) for i, mm in enumerate(np.round(all_depths * 1000, 9)) if mm > limit
    ]
    return row(
        "collision_bars", overall["status"], f"maximum intrusion {overall['max_mm']:.6g} mm", metrics, problems
    )


def _spans(mask, minimum):
    """Inclusive ranges. The last index of an interval span labels the last interval, not its end pose."""
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(i), int(j - 1)] for i, j in changes.reshape(-1, 2) if j - i >= minimum]


def _sole(track, side, limit):
    mesh = track.mesh
    feet = [track.index[b + "." + side] for b in ("Foot", "Toe", "Ankle") if b + "." + side in track.index]
    weights = np.where(np.isin(mesh["joints"], feet), mesh["weights"], 0).sum(1)
    ids = np.flatnonzero(weights > 0.5)
    if not len(ids):
        return None
    heights, scrub = [], 0.0
    previous = touching = None
    for i in range(track.frames):
        sole = track.vertices(i, ids) * 1000
        z = np.round(sole[:, 2], 9)
        heights.append(float(z.min()))
        contact = abs(z) <= limit
        if previous is not None:
            same = contact & touching
            if same.any():
                scrub += float(np.linalg.norm(sole[same, :2] - previous[same, :2], axis=1).mean())
        previous, touching = sole, contact
    return np.array(heights), scrub


def _motion(track):
    main = [i for i, name in enumerate(track.names) if name in BODY or name.rsplit(".", 1)[0] in LIMBS]
    if not main or "Hips" not in track.index or track.frames < 2:
        return None
    # Joint centroid is a disclosed kinematic proxy, not a mass-weighted anatomical model.
    center = track.points[:, main].mean(axis=1)
    speed = np.linalg.norm(np.diff(center, axis=0), axis=1) * track.fps * 1000
    world = track.matrices[..., :3, :3]
    local = world[:, main].copy()
    parents = track.parent[main]
    child = parents >= 0
    local[:, child] = world[:, parents[child]].swapaxes(-1, -2) @ local[:, child]
    trace = np.einsum("tnij,tnij->tn", local[:-1], local[1:])
    rotation = np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1))) * track.fps
    median, upper = np.percentile(rotation, [50, 90], axis=1)
    quiet = (np.round(speed, 7) < 30) & (np.round(median, 7) < 10) & (np.round(upper, 7) < 30)
    return dict(
        center="major_joint_centroid",
        joints=len(main),
        center_mm_s=np.round(speed, 6).tolist(),
        median_deg_s=np.round(median, 6).tolist(),
        p90_deg_s=np.round(upper, 6).tolist(),
        dead_intervals=_spans(quiet, 3),
    )


def grounding_and_motion(track, hits, limit, scrub_limit, *, continuous=False):
    key = "grounding_and_motion"
    if not hits:
        return row(key, "not_run", "no beat frames")
    soles = {s: _sole(track, s, limit) for s in ("L", "R")}
    if any(v is None for v in soles.values()):
        return row(key, "not_run", "need skinned vertices for both feet")
    heights = {s: v[0] for s, v in soles.items()}
    scrub = {s: round(v[1], 9) for s, v in soles.items()}
    free = np.minimum(abs(heights["L"]), abs(heights["R"])) > limit
    spans = _spans(free, 1 if continuous else 3)
    motion = _motion(track)
    rows, problems = [], []
    for i, requested in hits:
        side = requested or min(heights, key=lambda s, i=i: abs(heights[s][i]))
        clearance = float(heights[side][i])
        hit = dict(frame=i, foot=side, clearance_mm=clearance, supported=abs(clearance) <= limit)
        rows.append(hit)
        if not hit["supported"]:
            problems.append(dict(kind="missed_beat", **hit))
    problems.extend(dict(kind="unsupported", frames=span) for span in spans)
    failed = bool(problems)
    total = sum(scrub.values())
    if total > scrub_limit:
        problems.append(dict(kind="scrub", mm=total))
    if motion:
        problems.extend(dict(kind="dead_time", intervals=span) for span in motion["dead_intervals"])
    if continuous and motion and motion["dead_intervals"]:
        failed = True
    metrics = dict(
        ground_limit_mm=limit,
        hits=rows,
        unsupported_frames=int(free.sum()),
        unsupported_runs=spans,
        scrub_by_foot_mm=scrub,
        scrub_mm=total,
        scrub_limit_mm=scrub_limit,
        motion=motion if motion else {"status": "not_run"},
    )
    status = "fail" if failed else ("warn" if problems else "pass")
    if not failed and not motion:
        status = "partial"
    return row(
        key,
        status,
        f"{len(rows)} hits, {int(free.sum())} unsupported frames, {total:.6g} mm scrub",
        metrics,
        problems,
    )
