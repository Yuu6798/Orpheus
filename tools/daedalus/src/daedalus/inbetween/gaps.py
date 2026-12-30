"""Variable gaps: go on until a check fails, ask for a drawing there, and drop those that others replace."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..contract import destination, digest, hashes, validate_views, write
from ..coords import Coords
from ..look.paint import colour
from ..rig.skinning import LEVELS, blend
from .bridge import sealed
from .light import Light
from .surface import FAR, Camera, Line, compose, drawn, pose, redrawn, sight, visible

PLAN = "daedalus-inbetween/0.2"
LIMITS = {"unseen": 3.0, "stretched": 25.0, "face": 3.0}  # percent of the visible points
SAMPLE = 4000
OPTIONS = {"schema_version", "first", "last", "view", "size", "origin", "scale", "px_to_m", "floor_row"}


def request(plan, count):
    """The frames, the limits and the drawings that the author wants anyway."""
    if plan["schema_version"] != PLAN:
        raise ValueError("unsupported drawing plan")
    if set(plan) - OPTIONS - {"keys", "limits", "line", "light", "samples"}:
        raise ValueError("unknown drawing option")
    first, last, keys = plan["first"], plan["last"], plan.get("keys", [])
    if any(type(n) is not int for n in (first, last)) or not 0 <= first < last < count or last - first > 900:
        raise ValueError(f"expected first < last within 900 frames, below {count}")
    if (
        not isinstance(keys, list)
        or any(type(k) is not int or not first <= k <= last for k in keys)
        or keys != sorted(set(keys))
    ):
        raise ValueError("keys must be increasing frames between first and last")
    limits = plan.get("limits", {})
    if not isinstance(limits, dict) or set(limits) - set(LIMITS):
        raise ValueError(f"expected limits from {list(LIMITS)}")
    if any(type(n) not in (int, float) or not 0 < n <= 100 for n in limits.values()):
        raise ValueError("limits are percentages above 0")
    line = plan.get("line")
    if line is not None:
        if not isinstance(line, dict) or set(line) != {"width", "ink"} or type(line["width"]) not in (int, float):
            raise ValueError("line needs a width in pixels and an ink")
        if not 0 < line["width"] <= 32:
            raise ValueError("line width must be within 32 pixels")
        colour(line["ink"])
        line = Line(**line)
    validate_views({plan["view"]: plan})
    finish(plan)
    return range(first, last + 1), keys, LIMITS | limits, line


def finish(plan):
    """How the drawings are lit, and how many samples a pixel takes along each side where a contour runs through."""
    samples, light = plan.get("samples", 1), plan.get("light")
    if type(samples) is not int or samples not in (1, 2) or samples * max(plan["size"]) > 4096:
        raise ValueError("samples must be 1 or 2, for at most 4096 pixels along a side")
    if light is None:
        return samples, None
    light = {} if light == "find" else light
    if not isinstance(light, dict) or set(light) - {"turn_deg", "height_deg", "bone"}:
        raise ValueError('light is "find", or a turn_deg with a height_deg, or the bone that carries it')
    angles = [light[n] for n in ("turn_deg", "height_deg") if n in light]
    if angles and (len(angles) < 2 or any(type(a) not in (int, float) for a in angles)):
        raise ValueError("a given light needs both turn_deg and height_deg")
    if angles and not (abs(angles[0]) <= 180 and abs(angles[1]) <= 90):
        raise ValueError("turn_deg must be within 180 and height_deg within 90 degrees")
    if not isinstance(light.get("bone", ""), str):
        raise ValueError("light bone must be a name")
    return samples, light


def checks(best, face):
    """Percent that no drawing shows, percent enlarged too far, and percent of the face that none shows.

    A face is a few percent of the figure. Half of it may be missing before the first number moves.
    """
    lost = np.isinf(best)
    alone = 100 * lost[face].mean() if face.sum() >= len(face) / 200 and face.any() else 0.0
    return np.array([100 * lost.mean(), 100 * (~lost & (best > FAR)).mean(), alone])


def ask(mesh, paint, matrices, frames, camera, limits, keys=(), face=None, line=None):
    """The frames to draw. Only the take is read, never a finished film."""
    factor = max(1, min(camera.size) // 240)
    small = camera.smaller(factor)
    line = Line(line.width / factor, line.ink) if line else None
    limit = 0.9 * np.array([limits[n] for n in LIMITS])  # the small window misses thin parts
    face = np.zeros(len(mesh["vertices"]), bool) if face is None else face
    asked, rows = {}, []
    for frame in frames:
        now = drawn(mesh, pose(mesh, paint, matrices[frame], small), small.pixel, line)
        flat, points = visible(mesh, now, SAMPLE)
        points = points[now.cover.reshape(-1)[flat] > 0]
        looks = {k: sight(mesh, points, drawing, small.pixel) for k, drawing in asked.items()}
        on_face = face[mesh["faces"][points.faces, 0]]
        best = np.min([*looks.values(), np.full(len(on_face), np.inf)], axis=0)
        if frame in keys or (len(on_face) and np.any(checks(best, on_face) > limit)):
            asked[frame] = now
            looks[frame] = sight(mesh, points, now, small.pixel)
        rows.append((points, on_face, looks))
    if not asked:
        raise ValueError("the take is outside the window, or the line covers it")
    # From here on a later drawing may also serve the frames before it.
    tables = []
    for points, on_face, looks in rows:
        if len(on_face):
            looks |= {k: sight(mesh, points, asked[k], small.pixel) for k in asked if k not in looks}
            tables.append((np.stack([looks[k] for k in asked]), on_face))
    return choose(list(asked), tables, limit, keys)


def choose(asked, tables, limit, keys):
    """A small set that passes everywhere: add the drawing that mends the most points, then drop the spare ones."""
    chosen = [k in keys for k in asked]

    def failing(use):
        for table, on_face in tables:
            best = table[use].min(0, initial=np.inf)
            if np.any(checks(best, on_face) > limit):
                yield table, best

    while True:
        gain = np.zeros(len(asked))
        for table, best in failing(chosen):
            gain += ((np.isinf(best) & np.isfinite(table)) | ((best > FAR) & (table <= FAR))).sum(1)
        if not gain.any():
            break
        chosen[int(np.argmax(gain))] = True
    for i, k in enumerate(asked):
        spare = [c and j != i for j, c in enumerate(chosen)]
        if chosen[i] and k not in keys and any(spare) and next(failing(spare), None) is None:
            chosen = spare
    return [k for k, c in zip(asked, chosen, strict=True) if c]


def supplied(folder, frame, camera):
    """A picture for a requested frame, painted by hand or by another renderer."""
    path = Path(folder) / f"{frame:06}.png"
    with Image.open(path) as picture:
        if picture.size != tuple(camera.size):
            raise ValueError(f"{path.name} must be {camera.size[0]}x{camera.size[1]}")
        return np.asarray(picture.convert("RGBA"))


def adaptive(take, plan, target, drawings=None):
    take = Path(take)
    mesh, skeleton, paint = sealed(take)
    with np.load(take / "poses.npz", allow_pickle=False) as poses:
        matrices, fps = poses["matrices"], poses["fps"].tolist()
    frames, keys, limits, line = request(plan, len(matrices))
    samples, light = finish(plan)
    if light and "bone" in light and light["bone"] not in skeleton["names"]:
        raise ValueError("unknown light bone")
    if not np.isfinite(matrices[frames.start : frames.stop]).all():
        raise ValueError("expected finite transforms in every frame")
    coords = Coords(plan["px_to_m"], plan["floor_row"])
    camera = Camera(coords, plan["view"], tuple(plan["size"]), tuple(plan["origin"]), plan.get("scale", 1))
    group = [paint.materials[m].get("group") == "face" for m in mesh["materials"]]
    face = np.asarray(group, bool)[mesh["part"]]
    chosen = ask(mesh, paint, matrices, frames, camera, limits, keys, face, line)
    if drawings is not None:
        missing = [f"{k:06}.png" for k in chosen if not (Path(drawings) / f"{k:06}.png").is_file()]
        if missing:
            raise ValueError(f"missing drawings: {', '.join(missing)}")
    views = {}
    for k in chosen:
        picture = None if drawings is None else supplied(drawings, k, camera)
        views[k] = drawn(mesh, pose(mesh, paint, matrices[k], camera), camera.pixel, line, picture)
    # The paint of the take has no light on it, so all of this only concerns supplied pictures.
    lamp, colours = None, {}
    if drawings is not None:
        if light is not None:
            bone = skeleton["names"].index(light["bone"]) if "bone" in light else None
            given = (light["turn_deg"], light["height_deg"]) if "turn_deg" in light else None
            lamp = Light(mesh, paint, camera, views, matrices, given, bone)
            colours["light"] = lamp.found()
        if len(views) > 1:
            colours["redrawn"] = [round(n, 3) for n in redrawn(mesh, paint, matrices, views, camera, lamp)]
    rows = []
    with destination(target) as folder:
        for name in ("drawings", "frames"):
            (folder / name).mkdir()
        for k, view in views.items():
            Image.fromarray(view.pixels).save(folder / f"drawings/{k:06}.png")
        for frame in frames:
            posed = blend(mesh["vertices"], mesh["joints"], mesh["weights"] / LEVELS, matrices[frame])
            now = pose(mesh, paint, matrices[frame], camera, posed)
            fine = pose(mesh, paint, matrices[frame], camera.finer(), posed) if samples == 2 else None
            pixels, best, points = compose(mesh, now, views, frame, camera.pixel, line, fine, lamp, matrices[frame])
            Image.fromarray(pixels).save(folder / f"frames/{frame:06}.png")
            on_face = face[mesh["faces"][points.faces, 0]]
            rows.append(checks(best, on_face).round(3).tolist() if len(best) else [0.0, 0.0, 0.0])
        worst = dict(zip(LIMITS, np.max(rows, axis=0).tolist(), strict=True))
        if "redrawn" in colours:
            worst["redrawn"] = max(colours["redrawn"])
        over = [f for f, row in zip(frames, rows, strict=True) if any(np.array(row) > list(limits.values()))]
        summary = dict(
            frames=len(frames), drawings=len(chosen), asked=chosen, worst=worst, over=len(over), accepted=False
        )
        write(
            folder / "inbetween.json",
            dict(
                summary,
                schema_version="daedalus-inbetween-result/0.2",
                plan=plan,
                limits=limits,
                checks=rows,
                over=over,
                supplied=drawings is not None,
                **colours,
                fps=fps,
                source_sha256=digest(take / "manifest.json"),
                files=hashes(folder),
            ),
        )
    return summary
