"""Render a sealed set of original frames with optional part-separated RGBA and Z16."""

from copy import copy

import numpy as np

from .contract import digest, keys, projected_members, read, relative
from .raster import project, rasterize
from .stage import save_frame

NAMES = ("back", "body", "front")
SCHEMA = "aether-key-plan/0.1"


def check_plan(plan, size, fps):
    if (
        not isinstance(plan, dict)
        or plan.get("schema_version") != SCHEMA
        or plan.get("accepted") is not False
        or type(plan.get("images_opened")) is not int
        or plan.get("images_opened") != 0
        or plan.get("resolution") != list(size)
        or plan.get("fps") != fps
    ):
        raise ValueError("expected sealed key plan matching camera size and fps")
    times = plan["keys"]
    if (
        not isinstance(times, list)
        or len(times) < 2
        or any(type(t) is not int or t < 1 for t in times)
        or times != sorted(set(times))
    ):
        raise ValueError("key plan needs distinct increasing positive camera times")
    return times


def selection(design, shots):
    data = design.data
    if "key_plan" not in data:
        return None
    plan = read(design.files[data["key_plan"]])
    times = check_plan(plan, shots[0].size, shots[0].fps)
    if times[0] != shots[0].T or times[-1] != shots[-1].T or not set(times).issubset({c.T for c in shots}):
        raise ValueError("key plan must cover the first and last camera and only available times")
    anchor_name = (relative(data["key_plan"]).parent / relative(plan["anchors"])).as_posix()
    sources = {"camera": data["cameras"], "anchors": anchor_name}
    sources.update(projected_members(data, plan["sha256"]))
    if "closeup25d" not in data:
        sources["poses"] = data.get("poses", data["take"] + "/poses.npz")
    for key, name in sources.items():
        if plan["sha256"].get(key) != digest(design.files[name]):
            raise ValueError(f"stale key plan: {key}")
    return set(times)


def membership(config, static):
    keys(config, NAMES, "key_layers")
    labels = static["part_names"].tolist()
    if len(set(labels)) != len(labels):
        raise ValueError("ambiguous part names")
    used = set()
    assigned = np.ones(len(labels), np.int8)
    for i, name in enumerate(NAMES):
        if name == "body" and name not in config:
            continue
        names = config[name]
        if (
            not isinstance(names, list)
            or any(not isinstance(n, str) or n not in labels for n in names)
            or len(set(names)) != len(names)
            or used.intersection(names)
        ):
            raise ValueError("key_layers needs distinct known parts")
        for n in names:
            assigned[labels.index(n)] = i
        used.update(names)
    if "body" in config and len(used) != len(labels):
        raise ValueError("every part needs a layer")
    return assigned[static["part"]]


def groups(index, static):
    table = []
    for code, name in enumerate(NAMES):
        selected = index == code
        if "part_index" in static and "joints" not in static:
            # Registered close-ups move by part rather than by skinning joints.
            active = np.unique(static["part"][selected])
        else:
            joints = static["joints"][selected]
            weights = static["weights"][selected]
            active = np.unique(joints[weights > 0])
        table.append(dict(name=name, count=int(selected.sum()), bones=active.tolist()))
    return table


def draw_layers(folder, film, camera, backend, options, index):
    # Deformation, lighting, lens projection and sorting are shared. Keep
    # the original front-to-back pass for exact keys and the iris depth bound.
    view = project(film, camera, options.get("lens", {}), return_order=True)
    beauty = rasterize(film, camera, backend=backend, projection=view, **options)
    order = view[-1]
    # The back pass can carry scenery only when it has no moving parts.
    # Decide from the entire take, even if all back splats are off screen.
    separate = bool(np.any(index == 0))
    names = (*NAMES, "scene") if separate else NAMES
    ids = np.full(len(order), len(NAMES) if separate else 0, np.int8)
    actor = order < len(index)
    ids[actor] = index[order[actor]]
    result = []
    for code, name in enumerate(names):
        take = ids == code
        visible = tuple(v[take] for v in view)
        iris = copy(options.get("iris"))
        if iris is not None:
            # The original face can hide the iris even when it is in a different pass.
            iris.candidates = iris.candidates[take]
        # Record the first visible surface even at a soft alpha edge.
        rgba, z = rasterize(
            film,
            camera,
            backend=backend,
            projection=visible,
            transparent=True,
            depth_range_m=options.get("depth_range_m", (0.1, 100)),
            tau_occ=1 / 510,
            iris=iris,
            iris_ready=True,
        )
        color = save_frame(folder, f"keys_{name}", camera, rgba)
        depth = save_frame(folder, f"depth_{name}", camera, z)
        result.append(
            dict(
                name=name,
                file=color["file"],
                sha256=color["sha256"],
                depth=depth["file"],
                depth_sha256=depth["sha256"],
            )
        )
    plate = options.get("background_rgb", (0, 0, 0))
    info = dict(layers=result[: len(NAMES)], focal_px=camera.focal)
    if separate:
        info["scene"] = result[-1]
    if np.ndim(plate) == 3:
        info["plate"] = save_frame(folder, "keys_plate", camera, np.rint(np.asarray(plate) * 255).astype(np.uint8))
    return beauty, info


def saved_paths(row, t):
    layers = row.get("layers", [])
    if layers and [r["name"] for r in layers] != list(NAMES):
        raise ValueError("invalid previous key layers")
    if "scene" in row:
        if not layers or row["scene"]["name"] != "scene":
            raise ValueError("invalid previous scene pass")
        layers = [*layers, row["scene"]]
    for layer in layers:
        for field, prefix in (("file", "keys"), ("depth", "depth")):
            name = f"{prefix}_{layer['name']}/{t:04d}.png"
            if layer[field] != name:
                raise ValueError("invalid previous key layer path")
            yield name
    if "plate" in row:
        name = f"keys_plate/{t:04d}.png"
        if row["plate"]["file"] != name:
            raise ValueError("invalid previous plate path")
        yield name
