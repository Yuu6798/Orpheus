"""Pictures to check a reading by: the drawing as a camera of the take sees it, and what was read laid over the layers.

Look at them before you build. A number that says how much was read does not say whether it was read right.
"""

import colorsys

import numpy as np
from PIL import Image, ImageDraw

from ..craft.reading import overlay
from . import maps
from .things import BOX
from .views import Front, Rear, Side

A = np.array
# Which layers make up a view, from the back to the front
ORDER = {
    "front": ("back", "head", "bangs", "solid", "charm"),
    "left": ("head", "hair", "solid", "charm"),
    "rear": ("hair",),
}
GREY = (150, 160, 170)
MISSED = (255, 0, 200)


def stack(kit, view, parts=None):
    """The layers of a view over each other, or None when there is none."""
    out = None
    for part in parts or ORDER[view]:
        picture = kit.layer(view, part)
        if picture is not None:
            out = picture if out is None else Image.alpha_composite(out, picture)
    return out


def placed(picture, view, camera):
    """The drawing as a camera of the take sees it (RGBA). view: where its pixels lie, see `views`."""
    (w, h), (x, y), k = camera["size"], camera["origin"], camera["scale"]
    step = 0.5 / k  # four samples for every pixel
    left, top = (0.25 - x) / k, (0.25 - y) / k
    rgb, a = maps.on_table(
        picture, view, (left, top, left + (2 * w - 0.5) * step, top + (2 * h - 0.5) * step), step
    )

    def mean(v):
        return v.reshape(h, 2, w, 2, -1).mean((1, 3))

    a4 = mean(a[..., None])
    c = mean(rgb * a[..., None]) / np.maximum(a4, 1e-3)
    return Image.fromarray(np.rint(np.dstack([np.clip(c, 0, 255), 255 * a4])).astype(np.uint8), "RGBA")


def sheet(kit, face, hair, name, camera):
    """The drawing for the view `name` of a take, or None when no layer shows that side."""
    side = {"front": "front", "portrait": "front", "left": "left", "back": "rear"}.get(name)
    if side not in kit.layers:
        return None
    if side == "rear":
        view = Rear(hair["rear_at"][:2], hair["rear_at"][2])
    else:
        view = Front(face) if side == "front" else Side(face)
    return placed(stack(kit, side), view, camera)


def on_grey(picture):
    flat = Image.new("RGBA", picture.size, (*GREY, 255))
    flat.alpha_composite(picture)
    return flat.convert("RGB")


def row(pictures, gap=8, most=(2000, 1500)):
    """Pictures beside each other, made smaller when they get too big."""
    out = Image.new("RGB", (sum(p.width + gap for p in pictures) - gap, max(p.height for p in pictures)), "white")
    x = 0
    for p in pictures:
        out.paste(p, (x, 0))
        x += p.width + gap
    k = min(1.0, most[0] / out.width, most[1] / out.height)
    return out.resize((round(out.width * k), round(out.height * k)), Image.Resampling.LANCZOS)


def locks(comb):
    """A layer of hair, and beside it every lock that was read in a colour of its own. Hair without a lock is pink."""
    rgb, hair, _, _ = comb.pictures
    drawing = np.rint(np.where(hair[..., None], rgb, 0.14) * 255).astype(np.uint8)
    out = Image.fromarray(drawing).convert("RGBA")
    free = Image.new("1", out.size, 1)
    for i in np.argsort([s.over for s in comb.strips], kind="stable"):
        s = comb.strips[i]
        colour = tuple(int(255 * v) for v in colorsys.hsv_to_rgb((i * 0.381966) % 1, 0.65, 1.0))
        dark = tuple(int(0.45 * v) for v in colour)
        ring = [tuple(v) for v in np.vstack([s.left, s.right[::-1]])]
        layer = Image.new("RGBA", out.size)
        pen = ImageDraw.Draw(layer)
        pen.polygon(ring, fill=(*colour, 225))
        pen.line([*ring, ring[0]], fill=(15, 15, 25, 255), width=2)
        for line in s.lines:
            at = line[:, 0] * (len(s.left) - 1)
            a, b = (
                np.column_stack([np.interp(at, np.arange(len(v)), v[:, k]) for k in (0, 1)])
                for v in (s.left, s.right)
            )
            pen.line([tuple(v) for v in a + (b - a) * line[:, 1:2]], fill=(*dark, 255), width=2)
        out.alpha_composite(layer)
        ImageDraw.Draw(free).polygon(ring, fill=0)
    made = np.array(out.convert("RGB"))
    made[np.asarray(free) & hair] = MISSED
    return row([Image.fromarray(drawing), Image.fromarray(made)])


def oval(centre, radii, n=48):
    t = np.linspace(0, 2 * np.pi, n)
    return A(centre) + np.column_stack([np.cos(t), np.sin(t)]) * radii


def front_lines(r):
    """What was read of the face, in the pixels of the layer."""
    view, off = Front(r), r["off"]
    at = A(r["skull"]["at"])
    rows = A(r["skull"]["rows"])
    out = {"outline": np.vstack([np.column_stack([s * at[::s, 0], rows[::s]]) for s in (1, -1)])}
    for eye in r["eyes"]:
        s = eye["side"]
        name = "L" if s > 0 else "R"
        shapes = {"eye": eye["opening"], "iris": oval(eye["iris"]["centre"], eye["iris"]["radii"])}
        shapes |= {f"lash{i}": q for i, q in enumerate(eye["lash"][:1])} | {"brow": (eye["brow"] or [[]])[0]}
        for key, q in shapes.items():
            if len(q):
                out[f"{key}.{name}"] = A(q)[:, :2] * [s, 1] + [off, 0]
    wide = r["lips"][0] if r["lips"] else 24.0
    out["mouth"] = A([[off + x, r["mouth"]] for x in (-wide, wide)])
    return {key: view.picture(q)[:: max(1, len(q) // 40)] for key, q in out.items()}


def side_lines(r):
    view = Side(r)
    rows, at = A(r["skull"]["rows"]), A(r["skull"]["at"])
    down = rows < r["nape"][1]  # below the nape the head closes inside the neck
    out = {"profile": np.column_stack([at[:, 1] + at[:, 5], rows]), "back": np.column_stack([at[:, 3], rows])[down]}
    if r["lips"]:
        front = np.interp(r["mouth"], rows, out["profile"][:, 0])
        out["mouth"] = A([[front, r["mouth"]], [front + r["lips"][1], r["mouth"]]])
    if r["ear"] is not None:
        out["ear"] = A(r["ear"])
    return {key: view.picture(q)[:: max(1, len(q) // 40)] for key, q in out.items()}


def faces(kit, r):
    """The bald head of both drawings with the read lines on it."""
    out = []
    for view, lines in (("front", front_lines(r)), ("left", side_lines(r))):
        picture = kit.need(view, "head")
        p = np.vstack(list(lines.values()))
        lo, hi = np.maximum(p.min(0) - 20, 0), np.minimum(p.max(0) + 20, picture.size)
        zoom = 1100 / (hi[1] - lo[1])
        out.append(overlay(picture, (*lo, *hi), lines, zoom=zoom))
    return row(out)


def turned(kit, r):
    """The drawings of the turned head with the line that was read, and the far edge of the head without and with it."""
    out = []
    for view, picture in kit.turned():
        q = r["turned"][view]
        lines = {"drawn": q["line"], "front and side": q["edges"][0], "now": q["edges"][1]}
        lines |= {name: [at] for name, at in q["found"].items()}
        p, room = np.vstack(list(lines.values())), 40 * q["scale"]
        lo, hi = np.maximum(p.min(0) - room, 0), np.minimum(p.max(0) + room, picture.size)
        out.append(overlay(picture, (*lo, *hi), lines, zoom=1000 / (hi[1] - lo[1]), rest=False))
    return row(out) if out else None


def worn(kit, r, o, scale=2):
    """The layers of horns and ornaments, and beside them the same painted anew from what was read."""
    out = []
    size = (int((BOX[2] - BOX[0]) * scale), int((BOX[3] - BOX[1]) * scale))
    camera = dict(size=size, origin=(-BOX[0] * scale, -BOX[1] * scale), scale=scale)
    readings = {"front": [q["front"] for q in o["horns"]], "left": []}
    if o["horns"]:
        readings["left"].append(o["horn_side"]["paint"])
    for q in o["charms"]:
        readings[q["view"]].append(q["paint"])
        readings["left"] += q.get("sides", [])
    for name, view in (("front", Front(r)), ("left", Side(r))):
        picture = stack(kit, name, ("solid", "charm"))
        if picture is None:
            continue
        made = Image.new("RGBA", size)
        for q in readings[name]:
            c, a = maps.painted(q, scale), maps.cover(q["edge"], q["box"], scale)
            tile = Image.fromarray(np.rint(np.dstack([c, 255 * a])).astype(np.uint8), "RGBA")
            made.alpha_composite(tile, tuple(max(0, round((q["box"][i] - BOX[i]) * scale)) for i in (0, 1)))
        out += [on_grey(placed(picture, view, camera)), on_grey(made)]
    return row(out) if out else None


def checks(kit, r, o, combs):
    """Yields (name, picture) for the folder `check` of a design."""
    yield "face", faces(kit, r)
    if (picture := turned(kit, r)) is not None:
        yield "turned", picture
    for key, comb in combs.items():
        yield f"locks_{key}", locks(comb)
    if (picture := worn(kit, r, o)) is not None:
        yield "worn", picture
