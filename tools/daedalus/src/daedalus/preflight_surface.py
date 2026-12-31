"""Verify the deformed skin independently of the constraint solver and its voxel cache."""

import numpy as np

from .physics import contact_tips
from .physics.contact import layout
from .preflight_data import number, row
from .recast.samples import inside_mm


def samples(vertices, faces, step_mm):
    yield vertices
    triangles = vertices[faces]
    yield triangles.mean(axis=1)
    if not step_mm:
        return
    length = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(1)
    divisions = np.ceil(length * 1000 / step_mm)
    if np.any(divisions > 512):
        raise ValueError("surface sampling is too dense for the longest edge")
    for count in np.unique(divisions[divisions >= 2]):
        n = int(count)
        i, j = np.triu_indices(n + 1)
        weights = np.stack((i, j - i, n - j), axis=1)
        weights = weights[weights.max(axis=1) < n] / n
        subset = triangles[divisions == count]
        batch = max(1, 131072 // len(weights))
        for start in range(0, len(subset), batch):
            yield np.einsum("ij,bjk->bik", weights, subset[start : start + batch]).reshape(-1, 3)


def _measure(track, group, targets, step_mm, sampler):
    local_faces = np.searchsorted(group.ids, group.faces)
    peaks = {name: np.zeros(track.frames) for name in targets}
    count = 0
    for f in range(track.frames):
        posed = {k: track.vertices(f, ids)[faces] for k, (ids, faces) in targets.items()}
        for points in sampler(track.vertices(f, group.ids), local_faces, step_mm):
            count += len(points)
            for name, body in posed.items():
                value = inside_mm(points, body)
                peaks[name][f] = max(peaks[name][f], value.max(initial=0))
    return peaks, count


def _tip_samples(track, group, target, receiver, depths):
    """Use the sphere to locate additional witnesses. Only the posed mesh decides depth."""
    bone, _, specs = receiver
    ids, faces = target
    local = np.searchsorted(group.ids, group.faces)
    count = 0
    overlap = 0.0
    for f in range(track.frames):
        vertices = track.vertices(f, group.ids)
        for sphere in contact_tips.placed(specs, track.rest[bone], track.matrices[f, bone]):
            for _, d, n in contact_tips.intersections(vertices, local, [sphere], 0.0):
                points = sphere.center + (d + sphere.radius)[:, None] * 0.001 * n
                actual = inside_mm(points, track.vertices(f, ids)[faces])
                depths[f] = max(depths[f], actual.max(initial=0))
                overlap = max(overlap, float(-d.min()))
                count += len(points)
    return count, overlap


def surface_contacts(track, plan, step_mm, backend="numpy"):
    if backend not in ("numpy", "numba"):
        raise ValueError("expected surface backend numpy or numba")
    measure = _measure
    if backend == "numba":
        try:
            from . import preflight_kernel
        except ImportError as exc:
            raise ValueError("surface backend numba requires the fast extra") from exc
        measure = preflight_kernel.measure
    step_mm = number(step_mm, "sample_mm")
    key = "surface_contacts"
    if not all(k in track.mesh for k in ("part", "part_names", "faces")):
        return row(key, "not_run", "need triangles and part labels")
    receivers, groups = layout(track, plan)
    pairs = []
    problems = []
    for group in groups:
        targets = {}
        for name in group.receivers:
            ids, inverse = np.unique(receivers[name].faces, return_inverse=True)
            targets[name] = ids, inverse.reshape(-1, 3)
        peaks, count = measure(track, group, targets, step_mm, samples)
        for name, depths in peaks.items():
            extra, overlap = 0, 0.0
            if receivers[name].tips:
                extra, overlap = _tip_samples(track, group, targets[name], receivers[name], depths)
            maximum = float(depths.max())
            failed = np.flatnonzero(depths > 5.0 + 1e-9).tolist()
            record = dict(
                group=group.name,
                receiver=name,
                samples=count + extra,
                max_mm=maximum,
                worst_frame=int(depths.argmax()),
                over_limit=failed,
            )
            if receivers[name].tips:
                record.update(tip_samples=extra, tip_overlap_mm=overlap)
            pairs.append(record)
            if failed:
                problems.append(record)
    worst = max(p["max_mm"] for p in pairs)
    return row(
        key,
        "fail" if problems else "pass",
        f"{len(pairs)} surface pairs, maximum {worst:.6g} mm",
        dict(
            pairs=pairs,
            max_mm=worst,
            limit_mm=5.0,
            sample_mm=step_mm,
            method="posed_triangle_samples",
            backend=backend,
        ),
        problems,
    )


def motion_limits(track, max_deg_s, max_energy):
    key = "motion_limits"
    angular = number(max_deg_s, "max_deg_s")
    energy = number(max_energy, "max_energy")
    if track.frames < 2:
        return row(key, "not_run", "need at least two poses")
    world = track.matrices[:, :, :3, :3]
    local = world.copy()
    children = track.parent >= 0
    local[:, children] = world[:, track.parent[children]].swapaxes(-2, -1) @ world[:, children]
    cosine = (np.einsum("tnij,tnij->tn", local[:-1], local[1:]) - 1) * 0.5
    speed = np.rad2deg(np.arccos(np.clip(cosine, -1, 1))) * track.fps
    velocity = np.diff(track.points, axis=0) * track.fps
    # Equal unit masses give a reproducible kinematic proxy, not anatomical mass estimates.
    specific = 0.5 * np.sum(velocity * velocity, axis=2).mean(1)
    peak = speed.max(1)
    problems = []
    for i in np.flatnonzero((specific > energy) | (peak > angular)):
        problems.append(
            dict(
                frame=int(i + 1),
                bone=track.names[speed[i].argmax()],
                peak_deg_s=float(peak[i]),
                mean_energy_j_kg=float(specific[i]),
            )
        )
    return row(
        key,
        "fail" if problems else "pass",
        f"{len(problems)} anomalous intervals",
        dict(
            peak_deg_s=float(peak.max()),
            limit_deg_s=angular,
            max_mean_energy_j_kg=float(specific.max()),
            limit_j_kg=energy,
            mass="equal_joint_weights",
        ),
        problems,
    )
