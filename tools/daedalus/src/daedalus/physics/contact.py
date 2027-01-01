"""Independent secondary-motion groups on a shared, read-only body track."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from scipy.spatial import KDTree

from .. import workers
from ..contract import destination, hashes, write
from ..preflight_data import Inputs, number, object_field
from ..rig.skinning import blend
from . import contact_tips
from .body_distance import (
    DEFAULT_GRID_MM,
    Grid,
    grid_identity,
    grid_pitch,
    normalize,
    receiver,
    reliable_clearance,
    smooth_min,
)
from .contact_relay import assemble, prepare_jobs
from .ledger import Ledger
from .motion_limits import joint_positions, motion_peaks, parse_motion_limits, project_motion_limits
from .motion_relay import actor, integrate


def _names(names, keys, field):
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(n, str) or n not in keys for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"expected distinct known names in {field}")
    return names


def _parts(track, names):
    mesh = track.mesh
    labels = mesh["part_names"].tolist()
    if len(labels) != len(set(labels)):
        raise ValueError("duplicate mesh part labels")
    labels = [labels.index(n) for n in _names(names, labels, "parts")]
    selected = np.isin(mesh["part"], labels)
    faces = mesh["faces"]
    faces = faces[selected[faces].all(1)]
    if not len(faces) or not np.isin(labels, mesh["part"][faces]).all():
        raise ValueError("no surface in selected parts")
    return np.flatnonzero(selected), faces


class Receiver(NamedTuple):
    bone: int
    faces: np.ndarray
    tips: list[tuple[np.ndarray, float]]


@dataclass(frozen=True)
class Group:
    name: str
    ids: np.ndarray
    faces: np.ndarray
    bones: np.ndarray
    receivers: list[str]
    dependencies: np.ndarray
    panel: bool
    panel_axis: np.ndarray | None = None
    frames: tuple[int, ...] = ()


def layout(track, plan):
    object_field(plan, "contact plan")
    if (
        plan.get("schema_version") != "daedalus-contact/0.1"
        or plan.get("accepted", False) is not False
        or set(plan)
        - {
            "schema_version",
            "accepted",
            "receivers",
            "groups",
            "grid_mm",
            "clearance_mm",
            "join_mm",
            "motion_limits",
        }
    ):
        raise ValueError("expected daedalus-contact/0.1")
    parse_motion_limits(plan.get("motion_limits"))
    grid_pitch(plan.get("grid_mm", DEFAULT_GRID_MM))
    mesh = track.mesh
    receivers, groups = {}, []
    fixed = np.zeros(len(mesh["vertices"]), bool)
    allowed = {"parts", "bone", "enclosure", "skin_step_mm", "tip_spheres"}
    for name, item in object_field(plan["receivers"], "receivers").items():
        if not name or not isinstance(item, dict) or set(item) - allowed:
            raise ValueError("each receiver needs parts and a bone")
        bone = track.index[item["bone"]]
        ids, faces = _parts(track, item["parts"])
        fixed[ids] = True
        if "skin_step_mm" in item:
            number(item["skin_step_mm"], "skin_step_mm", 1)
        receiver(mesh["vertices"][faces], item.get("enclosure", "closed"))
        receivers[name] = Receiver(bone, faces, contact_tips.parse(item.get("tip_spheres", [])))
    if not receivers:
        raise ValueError("no contact receivers")
    seen = set()
    moving = np.zeros_like(fixed)
    chains = {**track.skeleton.get("chains", {}), **track.skeleton.get("sway", {})}
    group_fields = {"parts", "receivers", "chains", "panel", "panel_axis"}
    for name, item in sorted(object_field(plan["groups"], "groups").items()):
        if not name or not isinstance(item, dict) or set(item) - group_fields:
            raise ValueError("invalid contact group")
        ids, faces = _parts(track, item["parts"])
        if (moving[ids] | fixed[ids]).any():
            raise ValueError("contact groups must be disjoint from each other and receivers")
        moving[ids] = True
        links = _names(item["chains"], chains, "chains") if "chains" in item else []
        bones = sorted({track.index[b] for chain in links for b in chains[chain]})
        if seen.intersection(bones):
            raise ValueError("a chain belongs to multiple contact groups")
        seen.update(bones)
        bodies = _names(item["receivers"], receivers, "receivers")
        used = mesh["joints"][ids][mesh["weights"][ids] > 0]
        deps = np.union1d(used, np.array([receivers[n].bone for n in bodies] + bones))
        for body in bodies:
            if "skin_step_mm" in plan["receivers"][body]:
                skin = np.unique(receivers[body].faces)
                deps = np.union1d(deps, mesh["joints"][skin][mesh["weights"][skin] > 0])
        panel = item.get("panel", False)
        if type(panel) is not bool:
            raise ValueError("panel must be a boolean")
        axis = None
        if "panel_axis" in item:
            raw = item["panel_axis"]
            if (
                not panel
                or not isinstance(raw, list)
                or len(raw) != 3
                or any(type(x) not in (int, float) for x in raw)
            ):
                raise ValueError("panel_axis requires panel and a numeric three-vector")
            direction = np.asarray(raw, float)
            scale = np.abs(direction).max()
            if not np.isfinite(scale) or scale == 0:
                raise ValueError("panel_axis must be finite and nonzero")
            direction /= scale
            axis = direction / np.linalg.norm(direction)
        groups.append(Group(name, ids, faces, np.asarray(bones, np.int64), bodies, deps, panel, axis))
    if not groups:
        raise ValueError("no moving groups")
    for group in groups:
        if seen.intersection(set(group.dependencies) - set(group.bones)):
            raise ValueError("coupled groups cannot be processed independently")
    if seen:
        attached = (np.isin(mesh["joints"], list(seen)) & (mesh["weights"] > 0)).any(1)
        if attached[~moving].any() or seen.intersection(r.bone for r in receivers.values()):
            raise ValueError("a moving chain drives another part or a receiver")
    return receivers, groups


def _bind(points, step):
    # One deterministic representative for each occupied rest cell. Only
    # transform selection uses this index; the distance remains a grid lookup.
    bins = np.floor(points * (1000.0 / step)).astype(np.int64)
    return np.unique(bins, axis=0, return_index=True)[1]


class _Field:
    def __init__(self, bone, center, grid, bind, pose):
        self.grid = grid
        self.tree = None
        if bind is None:
            self.rotation = pose[bone, :3, :3]
            self.pivot = self.rotation @ center + pose[bone, :3, 3]
            half = (np.asarray(grid.distance.shape) - 1) * grid.pitch / 2
            mid = self.pivot + self.rotation @ (grid.origin + half) * 0.001
            extent = abs(self.rotation) @ half * 0.001
            self.lo, self.hi = mid - extent, mid + extent
        else:
            vertices, joints, weights = bind
            affine = np.einsum("nk,nkij->nij", weights, pose[joints, :3, :4])
            self.rotation = affine[:, :, :3]
            self.pivot = np.einsum("nij,nj->ni", self.rotation, vertices) + affine[:, :, 3]
            self.local = (vertices - center) * 1000
            self.tree = KDTree(self.pivot, leafsize=16)
            self.lo, self.hi = self.tree.mins, self.tree.maxes

    def query(self, world, band):
        if self.tree is None:
            d, n = self.grid.query(((world - self.pivot) @ self.rotation) * 1000, band)
            return d, n @ self.rotation.T
        # Approximate the inverse skin locally, around the posed surface point.
        # Use one bounded support even when two limbs approach one another.
        d = np.full(len(world), np.inf)
        n = np.zeros_like(world, dtype=np.float64)
        pad = (band + 4 * self.grid.pitch) * 0.001
        use = np.flatnonzero(((world >= self.tree.mins - pad) & (world <= self.tree.maxes + pad)).all(1))
        if len(use):
            _, i = self.tree.query(world[use], workers=1)
            r = self.rotation[i]
            local = self.local[i] + np.einsum("ni,nij->nj", world[use] - self.pivot[i], r) * 1000
            d[use], grad = self.grid.query(local, band)
            n[use] = np.einsum("nij,nj->ni", r, grad)
            active = use[d[use] <= band]
            n[active] = normalize(n[active])
        return d, n


def _distances(world, carriers, clearance, join):
    result = None
    for field in carriers:
        current = field.query(world, clearance + join)
        if result is None:
            result = current
        elif np.isfinite(current[0]).any():
            result = smooth_min(result, current, join)
    if result is None:
        raise ValueError("missing receiver")
    return result


def _guide(world, carriers, clearance, join, axis, sample=_distances):
    """Keep opposite corners of a deeply embedded panel on the same side.

    March along a rest-space direction rotated by the first receiver. Only
    move vertices inside the finite contact band. The usual normal and
    barycentric passes still resolve any remaining intersections.
    """
    p = world.copy()
    ids = np.arange(len(p))
    pitch = carriers[0].grid.pitch
    before = 0.0
    for iteration in range(16):
        distance, normal = sample(p[ids], carriers, clearance, join)
        if iteration == 0:
            before = float(-distance.min(initial=0))
        active = distance < clearance - 1e-5
        if not active.any():
            break
        ids = ids[active]
        slope = normal[active] @ axis
        pressure = clearance - distance[active]
        # Near a tangency or on the far side of the medial axis, the
        # linearized distance is unreliable. Walk at least one cell.
        step = np.where(
            slope > 0.25,
            np.minimum(pressure / np.maximum(slope, 0.25), pressure + pitch),
            np.maximum(pitch, pressure),
        )
        p[ids] += axis * (step * 0.001)[:, None]
    return p, before


def _push(world, carriers, clearance, join, faces=None, sample=_distances):
    p = world.copy()
    ids = np.arange(len(p))
    before = after = 0.0
    for iteration in range(6):
        distance, normal = sample(p[ids], carriers, clearance, join)
        after = float(-distance.min(initial=0))
        if iteration == 0:
            before = after
            if faces is not None:
                # A face may intersect a thin object even when all corners
                # pass. Restrict extra taps to a one-edge distance band.
                lengths = np.linalg.norm(world[faces[:, 0]] - world[faces[:, 1]], axis=1)
                for a, b in ((1, 2), (2, 0)):
                    lengths = np.maximum(lengths, np.linalg.norm(world[faces[:, a]] - world[faces[:, b]], axis=1))
                nearest = distance[faces].min(axis=1)
                nearby = nearest <= clearance + lengths * 1000
                # A long face can span a whole volume while none of its
                # vertices is in the grid. Test those bounding boxes too.
                remote = np.flatnonzero(~np.isfinite(nearest))
                if len(remote):
                    tri = world[faces[remote]]
                    lo, hi = tri.min(1), tri.max(1)
                    for field in carriers:
                        nearby[remote] |= ((hi >= field.lo) & (lo <= field.hi)).all(1)
                faces = faces[nearby]
        active = distance < clearance - 1e-5
        if not active.any() or iteration == 5:
            break
        ids = ids[active]
        p[ids] += normal[active] * ((clearance - distance[active]) / 1000)[:, None]
    if faces is not None and len(faces):
        depths = np.zeros(len(p))
        depths[ids] = -distance
        p, after = _panels(p, faces, carriers, clearance, join, depths, sample)
    return p - world, before, after


def _panels(p, faces, carriers, clearance, join, depths, sample):
    # Fixed barycentric sites and a Jacobi reduction keep opposing panels
    # independent. Distribute the correction across the three corners.
    weights = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]])
    d = np.empty(0)
    moved = np.zeros(len(p), bool)
    for iteration in range(3):
        points = np.einsum("si,tij->tsj", weights, p[faces]).reshape(-1, 3)
        d, n = sample(points, carriers, clearance, join)
        ids = np.flatnonzero(d < 0)
        if iteration == 2 or not len(ids):
            break
        hot = faces[ids // len(weights)]
        w = weights[ids % len(weights)]
        pressure = n[ids] * ((clearance - d[ids]) * 0.001)[:, None]
        force = np.zeros((len(p), 3))
        np.add.at(force, hot, (w[:, :, None] * pressure[:, None, :]))
        counts = np.bincount(hot.ravel(), weights=w.ravel(), minlength=len(p))
        changed = np.flatnonzero(counts)
        moved[changed] = True
        p[changed] += force[changed] / counts[changed, None]
        mask = np.zeros(len(p), bool)
        mask[changed] = True
        faces = faces[mask[faces].any(axis=1)]
    if moved.any():
        depths[moved] = -sample(p[moved], carriers, clearance, join)[0]
    return p, float(max(-d.min(initial=0), depths.max(initial=0)))


def _surface_push(world, fields, clearance, join, triangles, panel, axis, spheres, sample):
    """Preserve the original depth when a guide or a tip moves a face first."""
    faces = triangles if panel else None
    if axis is None and not spheres:
        return _push(world, fields, clearance, join, faces, sample)

    def query(points):
        return sample(points, fields, clearance, join)

    start, before = world, 0.0
    if axis is not None:
        start, before = _guide(world, fields, clearance, join, axis, sample)
    if spheres:
        hits = list(contact_tips.intersections(start, triangles, spheres, clearance))
        start = contact_tips.prepare(start, hits, spheres, clearance, query)
    shift, initial, after = _push(start, fields, clearance, join, faces, sample)
    if axis is None:
        before = initial if start is world else float(-query(world)[0].min(initial=0))
    offset = shift if start is world else start - world + shift
    if spheres:
        original = hits if axis is None else contact_tips.intersections(world, triangles, spheres, 0.0)
        for _, d, _ in original:
            before = max(before, float(-d.min()))
        corrected = world + offset
        remaining = contact_tips.clear_panels(corrected, triangles, spheres, clearance)
        after = max(after, remaining, float(-query(corrected)[0].min(initial=0)))
        offset = corrected - world
    return offset, before, after


def solve_group(group, *, arrays, settings, maps, backend="numpy"):
    if backend == "numba":
        try:
            from ..preflight_kernel import skin
            from .contact_kernel import Field, distances, support
        except ImportError as exc:
            raise ValueError("contact backend numba requires the fast extra") from exc
    else:
        Field, distances, skin = _Field, _distances, blend
    data = workers.reopen(arrays) if maps else arrays
    bodies, clearance, join, pitch = settings
    carriers = []
    tips = []
    for name in group.receivers:
        bone, center, origin, key, specs = bodies[name]
        if specs:
            tips.append((specs, center, bone))
        ids = data.get("s:" + name)
        bind = None if ids is None else tuple(data[k][ids] for k in ("vertices", "joints", "weights"))
        if bind is not None and backend == "numba":
            bind = support(*bind)
        carriers.append((bone, center, Grid(origin, data["d:" + name], data["n:" + name], pitch, key), bind))
    vertices, joints, weights = (data[k][group.ids] for k in ("vertices", "joints", "weights"))
    matrices = data["matrices"]
    offsets = np.empty((len(group.frames), len(vertices), 3), np.float32)
    translations = np.zeros((len(group.frames), len(group.bones), 3))
    stats = []
    triangles = np.searchsorted(group.ids, group.faces) if group.panel or tips else None
    for slot, f in enumerate(group.frames):
        pose = matrices[f]
        fields = [Field(*c, pose) for c in carriers]
        spheres = [s for specs, rest, bone in tips for s in contact_tips.placed(specs, rest, pose[bone])]
        sample = contact_tips.guarded(distances, spheres) if spheres else distances
        if len(group.bones):
            pose = pose.copy()
            rest = data["rest"][group.bones]
            chain = pose[group.bones]
            world = np.einsum("nij,nj->ni", chain[:, :3, :3], rest) + chain[:, :3, 3]
            pose[group.bones, :3, 3] += _push(world, fields, clearance, join, sample=sample)[0]
            translations[slot] = pose[group.bones, :3, 3]
        world = skin(vertices, joints, weights, pose)
        axis = group.panel_axis
        if axis is not None:
            axis = pose[carriers[0][0], :3, :3] @ axis
        offset, before, after = _surface_push(
            world, fields, clearance, join, triangles, group.panel, axis, spheres, sample
        )
        offsets[slot] = offset
        stats.append(dict(frame=f, before_mm=before, after_mm=after))
    return group.name, offsets, translations, stats


@contextmanager
def _parallel_passes():
    """Keep the pool only for this contact run, never across takes.

    A second pass uses new poses and possibly more receivers. Body grids
    and the rest mesh are immutable. Their read-only mappings must outlive
    even a failing worker on Windows.
    """
    with ExitStack() as files, ExitStack() as running:
        executor, size = None, 0
        paths = {}

        def dispatch(count, queue, arrays, settings, backend):
            nonlocal executor, size
            if count != size:
                running.close()
                executor = running.enter_context(workers.pool(count, None)) if count > 1 else None
                size = count
            if executor is None:
                return [
                    solve_group(group, arrays=arrays, settings=settings, maps=False, backend=backend)
                    for group in queue
                ]
            fresh = {k: v for k, v in arrays.items() if k == "matrices" or k not in paths}
            paths.update(workers.mapped(files.enter_context(TemporaryDirectory()), fresh))
            task = partial(solve_group, arrays=paths, settings=settings, maps=True, backend=backend)
            return list(executor.map(task, queue))

        yield dispatch


def _work(jobs, groups, arrays, settings, backend, dispatch):
    # Queue the costliest groups first. Neither membership nor order within a group depends on jobs.
    if not groups:
        return [], workers.worker_count(jobs, 0, 1)
    queue = sorted(
        groups,
        key=lambda g: (-len(g.bones) * len(g.frames), -len(g.ids) * len(g.receivers) * len(g.frames), g.name),
    )
    largest = max(len(g.ids) for g in groups)
    # The compiler, its runtime and the refitted boxes are private to each worker.
    runtime_mb = 480 if backend == "numba" else 220
    budget = runtime_mb * 1024**2 + largest * (640 + len(arrays["matrices"]) * 24)
    if backend == "numba":
        budget += 256 * sum(len(array) for name, array in arrays.items() if name.startswith("s:"))
    count = workers.worker_count(jobs, len(groups), budget)
    results = dispatch(count, queue, arrays, settings, backend)
    return sorted(results, key=lambda r: r[0]), count


def _margin(config, pitch, clearance):
    """Check the grid margin only. This says nothing about solver convergence or face interiors."""
    needed = reliable_clearance(pitch)
    # A cut or a skinned carrier adds errors that the size of a cell does not bound.
    approximate = sorted(
        name
        for name, item in config["receivers"].items()
        if "skin_step_mm" in item or item.get("enclosure", "closed") != "closed"
    )
    return dict(
        clearance_mm=clearance,
        needed_mm=needed,
        approximate_receivers=approximate,
        covered=not approximate and clearance - 1e-5 >= needed,
    )


def contact(
    take,
    plan,
    target,
    *,
    poses=None,
    cache=None,
    jobs=1,
    motion=None,
    motion_fps=None,
    reuse=None,
    backend="numpy",
    max_deg_s=None,
    max_energy=None,
):
    if backend not in ("numpy", "numba"):
        raise ValueError("expected contact backend numpy or numba")
    runtime = None
    if backend == "numba":
        try:
            runtime = dict(numba=version("numba"), llvmlite=version("llvmlite"))
        except PackageNotFoundError as exc:
            raise ValueError("contact backend numba requires the fast extra") from exc
    inputs = Inputs(take)
    if motion is not None and poses is not None:
        raise ValueError("use either poses or motion")
    if motion is None and motion_fps is not None:
        raise ValueError("motion-fps requires motion")
    track = inputs.track(poses, None, use_default=motion is None)
    motion_hashes = []
    if motion is not None:
        track, clock, motion_hashes = actor(track, inputs, motion, motion_fps)
    else:
        rate = Fraction(track.fps).limit_denominator(1_000_000)
        clock = (rate.numerator, rate.denominator)
    config = inputs.optional("plan", plan)
    receivers, groups = layout(track, config)
    limits = parse_motion_limits(config.get("motion_limits"), max_deg_s=max_deg_s, max_energy=max_energy)
    effective_config = dict(config, motion_limits=limits) if limits is not None else config
    pitch = float(config.get("grid_mm", DEFAULT_GRID_MM))  # validated by layout, including full reuse
    # 7/8 is just above sqrt(3)/2. Explicit artistic choices remain in force.
    clearance = number(config.get("clearance_mm", max(1.5, 0.875 * pitch)), "clearance_mm")
    join = number(config.get("join_mm", 2), "join_mm")
    if clearance + join / 4 > 3 * pitch:
        raise ValueError("spacing or clearance outside the padded volume")
    margin = _margin(config, pitch, clearance)
    out = Path(target).resolve()
    if out.is_relative_to(inputs.folder) or out in inputs.paths:
        raise ValueError("output must be separate from inputs")
    if cache is not None and (
        Path(cache).resolve().is_relative_to(inputs.folder) or Path(cache).resolve().is_relative_to(out)
    ):
        raise ValueError("cache must be separate from take and output")
    arrays = {k: track.mesh[k] for k in ("vertices", "joints", "weights")}
    if reuse is not None and cache is not None and Path(cache).resolve().is_relative_to(Path(reuse).resolve()):
        raise ValueError("cache must be outside the previous run")
    ledger = Ledger(reuse, target, inputs, backend=runtime)
    dynamic, integrators = [], 1
    bodies = {}
    motion_summary = None
    with destination(target) as folder, _parallel_passes() as dispatch:
        if motion is not None:
            track, dynamic, integrators = integrate(track, inputs, clock, ledger, jobs, folder)
        if limits is not None:
            raw = track.matrices
            track.matrices, track.points, motion_summary = project_motion_limits(
                raw, track.rest, track.parent, clock, **limits
            )
        arrays.update(matrices=track.matrices, rest=track.rest)
        pending, cached, static = prepare_jobs(groups, track.matrices, effective_config, ledger, clock)

        def load_fields(tasks):
            needed = {n for g in tasks for n in g.receivers}
            for name, (bone, faces, specs) in sorted(receivers.items()):
                if name in bodies:
                    continue
                center = track.rest[bone]
                triangles = (arrays["vertices"][faces] - center) * 1000
                item = config["receivers"][name]
                enclosure = item.get("enclosure", "closed")
                keys[name] = grid_identity(triangles, pitch, enclosure)
                if name not in needed:
                    continue
                grid = Grid.build(triangles, pitch, cache, enclosure=enclosure)
                arrays["d:" + name], arrays["n:" + name] = grid.distance, grid.gradient
                if "skin_step_mm" in item:
                    used = np.unique(faces)
                    arrays["s:" + name] = used[_bind(arrays["vertices"][used], item["skin_step_mm"])]
                bodies[name] = (bone, center, grid.origin, grid.key, specs)

        keys = {}
        load_fields(pending)
        settings = bodies, clearance, join, pitch
        results, count = _work(jobs, pending, arrays, settings, backend, dispatch)
        ids = np.concatenate([g.ids for g in groups])
        matrices, offsets, metrics = assemble(groups, results, cached, track.matrices)
        if limits is not None:
            assert motion_summary is not None
            points = joint_positions(matrices, track.rest)
            peak, energy = motion_peaks(matrices, points, track.parent, clock)
            motion_summary.update(peak_deg_s=peak, max_mean_energy_j_kg=energy)
            if peak > limits["max_deg_s"] or energy > limits["max_energy"]:
                bounded, _, post = project_motion_limits(matrices, track.rest, track.parent, clock, **limits)
                changed = np.any(matrices != bounded, axis=(1, 2, 3)) | np.any(
                    raw != track.matrices, axis=(1, 2, 3)
                )
                motion_summary.update(
                    clamped_intervals=int(changed.sum()),
                    post_clamped_intervals=post["clamped_intervals"],
                    peak_deg_s=post["peak_deg_s"],
                    max_mean_energy_j_kg=post["max_mean_energy_j_kg"],
                )
                # Bone pushes changed the energy. Project once, then clear the final surfaces
                # with vertex offsets only. These results depend on earlier accepted poses,
                # so they cannot serve as independent, pre-projection ledger chunks.
                static = []
                fixed = [replace(g, bones=g.bones[:0], frames=tuple(range(track.frames))) for g in groups]
                load_fields(fixed)
                arrays["matrices"] = bounded
                results, workers_used = _work(jobs, fixed, arrays, settings, backend, dispatch)
                matrices, offsets, metrics = assemble(fixed, results, {}, bounded)
                for group in groups:
                    metrics[group.name]["bones"] = len(group.bones)
                count = max(count, workers_used)
        np.savez(folder / "poses.npz", matrices=matrices, names=track.names, fps=clock)
        np.savez(folder / "cloth.npz", ids=ids, offsets=offsets)
        write(
            folder / "contact.json",
            dict(
                schema_version="daedalus-contact-report/0.1",
                accepted=False,
                inputs=inputs.records,
                grid_mm=pitch,
                margin=margin,
                grids=keys,
                relay=ledger.report(dynamic, static, motion_hashes),
                groups=metrics,
                **({"motion_limits": motion_summary} if motion_summary is not None else {}),
                **({"backend": backend, "runtime": runtime} if runtime else {}),
            ),
        )
        write(folder / "manifest.json", dict(accepted=False, files=hashes(folder)))
    return dict(
        accepted=False,
        frames=track.frames,
        vertices=len(ids),
        groups=len(groups),
        workers=max(count, integrators),
        backend=backend,
        margin_covered=margin["covered"],
        reused_chunks=ledger.hits,
        computed_chunks=ledger.work,
        **({"motion_limits": motion_summary} if motion_summary is not None else {}),
    )
