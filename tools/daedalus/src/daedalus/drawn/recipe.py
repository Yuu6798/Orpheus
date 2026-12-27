"""One recipe for every head: tables read from the layers go in, parts and pictures come out.

`head` reads a kit and writes a design folder. `assemble` is what its `build.py` runs. No number in here belongs to one
character: what differs between two heads stands in `read.json` (face), `hair.json` and `parts.json`.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np

from ..contract import SPEC, destination, read, write
from ..craft.fitting import Reach, Sight, dense
from ..craft.pieces import Frame, quads
from . import boards, bust, face, hairs, mane, things
from .chains import Ring, Strand, chain
from .crown import beneath
from .flow import Bald, Flow
from .kit import Kit
from .mantle import mantles, temple
from .solids import bring_out, gear, lay_on, placed

FILES = {"read": "read.json", "hair": "hair.json", "parts": "parts.json"}
UNIT = 0.55  # millimetres per unit of the table: a face of 400 units from crown to chin is 22 cm high
OUTSIDE = 0.75  # the share of a drawn outline that lies outside the painted shape
SCALE = 1.75  # pixels per unit in the pictures of a take
MARGIN = 14
BUILD = '''"""The head that `daedalus head` read from the layers.

To add something of your own, yield it after the parts of `head`: a `Piece` through `Frame(ctx.coords).part`. If it
swings, give it a chain, `ctx.chains.chain(...)`. Your own table of faces, `ctx.expressions(cast)`, goes before `head`.
"""

from daedalus.drawn.recipe import assemble as head


def assemble(ctx):
    yield from head(ctx)
'''


def assemble(ctx):
    """Yields the bald head, the hair, and what is worn. ctx: see `daedalus.build.Assembly`."""
    r, h, o = (read(ctx.design.file(key)) for key in FILES)
    sheet, skull = Frame(ctx.coords), bust.Head(r["skull"])
    lobes = []  # where the ears end
    for part in bust.assemble(ctx, r):
        if part.part_id.startswith("ear."):
            across, forward, row = ctx.coords.from_xyz(part.vertices)
            low = row > row.max() - 6
            lobes.append(np.array([across[low].mean(), -forward[low].mean(), row.max()]))
        yield part
    eye = r["eyes"][r["use"]]["iris"]["centre"][1]
    locks, (under, below), _ = mane.head_of_hair(h, skull, eye, density=2.4, worn=o["charms"])
    picture, groups = mane.finish(locks, [q[1:] for q in h["palette"]])
    ctx.picture("hair", picture)
    ctx.picture("under", below.astype(picture.dtype))
    skin = skull.grid()
    skin = dense(skin.reshape(-1, 3), quads(*skin.shape[:2], ring=True), 2.0)
    hair = [dense(p.points, p.faces, 2.0) for p in groups.values()]
    under = beneath(under, hair, skin)
    near, far, _ = mantles(h["body"], skull, eye, temple(h))
    ring, half, middle = bust.neck(r, skull)
    deep = 0.5 * np.ptp(ring[..., 1], axis=1)

    # Hair swings on through the end of the loop that a head without a motion plays
    loop = "motion" not in ctx.spec and ctx.spec.get("pose") != "tour"
    sway = ctx.sway(sheet, laps=2 if loop else 1) if ctx.chains is None else ctx.chains
    flow = Flow(sheet, sway, np.vstack(hair), Bald(skull, ring))
    for group, piece in groups.items():
        yield sheet.part(piece, group, "hair", shares=flow.shares(piece.points))
    yield sheet.part(under, "under", "under", shares=flow.shares(under.points))

    def before(across, row):
        """How far in front the hair lies."""
        return np.minimum(near.front(np.abs(across), row), far.front(np.abs(across), row)) - 7

    def beside(back, row):
        """How far out to the side the hair lies."""
        return np.maximum(near.side(back, row), far.side(back, row)) + 7

    def facing(p):
        """Which way the outermost hair faces at points p, in degrees: 0 to the front, 90 to the character's left."""
        a, b = near.normal(p), far.normal(p)
        over = ((near.snap(p) - far.snap(p)) * (a + b)).sum(-1, keepdims=True) > 0
        out = np.where(over, a, b)
        return np.degrees(np.arctan2(out[..., 0], -out[..., 1]))

    charms = [placed(q, before, beside, facing) for q in o["charms"]]

    @cache
    def below():
        """The skin and the hair as they were built, as points close to each other."""
        return [skin, dense(under.points, under.faces, 2.0), *hair]

    def looked(degrees, parts):
        """How near parts come to somebody who looks from there: 0 from the front, 90 from the left."""
        return Sight(parts, (np.sin(np.radians(degrees)), -np.cos(np.radians(degrees))))

    @cache
    def sight(degrees):
        return looked(degrees, below())

    def worn():
        """What is worn. It is fitted to the hair, which is thicker than the drawing can tell."""
        axis = 0.0, 0.5 * (min(near.F.min(), far.F.min()) + far.B.max())
        around = {f"{q['kind']}.{i}": q for i, q in enumerate(charms) if "sides" in q}
        lies_on = Reach(below(), axis) if around else None
        loops = {k: Ring(Strand(q["paint"]), [Strand(p) for p in q["sides"]], lies_on) for k, q in around.items()}
        over = []
        for name, piece, picture in gear(
            o | dict(charms=charms), before, beside, (half, middle, lambda row: np.interp(row, ring[:, 0, 2], deep))
        ):
            if name.startswith("cushion"):
                i = int(name.split(".")[1])
                q = charms[i]
                # Where the drawing leaves its place open it lies on the hair
                free = None in o["charms"][i]["at"]
                ways = [sight(q["turn"]), sight(0 if q["view"] == "front" else 90)]
                piece = bring_out(piece, ways, share=0.01 if free else None)
                for loop in loops.values():
                    left = loop.under(Reach([dense(piece.points, piece.faces, 2.0)], axis))
                    if left.shown.any():
                        piece = lay_on(piece, looked(q["turn"], [left.outside()]), ways[0], 3 * loop.thick)
                over.append(dense(piece.points, piece.faces, 2.0))
            yield name, piece, picture
        covers = Reach(over, axis) if over and loops else None
        for name, loop in loops.items():
            yield (name, *chain(loop if covers is None else loop.under(covers)))

    done = set()
    for name, piece, picture in worn():
        material = name if name.startswith("horn") else ".".join(name.split(".")[:2])
        if material not in done:
            ctx.picture(material, picture.astype(np.float32))
            done.add(material)
        follows = None  # the head
        if name.startswith("cushion"):
            follows = flow.worn(name, piece.points, lobes)
        elif name.startswith("chain"):
            follows = flow.shares(piece.points)
        yield sheet.part(piece, name, material, shares=follows)


def code(rgb):
    """A colour 0..255 as #rrggbb."""
    return "#" + "".join(f"{int(np.clip(round(v), 0, 255)):02x}" for v in rgb)


def cameras(r, h, o):
    """Views that hold everything that was read, down to where the neck ends, and one that is closer to the face.

    That one keeps the whole width: without background beside the hair nothing could be laid over the drawing.
    """
    body, low = h["body"], r["neck"][-1][0]
    top, wide = [body["top"]], [*body["half_all"], *body["back"], *(-v for v in body["front"])]
    for horn in o["horns"]:
        top.append(horn["table"][0][0])
        wide += [abs(v) for row in horn["table"] for v in row[1:]]
    for charm in o["charms"]:
        for paint in [charm["paint"], *charm.get("sides", [])]:
            left, high, right, _ = paint["box"]
            top.append(high)
            wide += [abs(left), abs(right)]
        size = [w for w in charm.get("wide", []) if w is not None]  # from the front, if that is known
        out = 0
        if "sides" in charm:  # pulled tight over every lock, and those come out further than they were drawn
            out = 24
        elif charm["kind"] == "cushion" and charm["view"] == "left" and (max(size) < 80 or len(size) < 2):
            out = min(size[0], 40)  # it lies on the hair, see `solids.bring_out`. That is where its far side is
        if out:
            _, high, _, bottom = charm["paint"]["box"]
            wide.append(np.interp(np.arange(high, bottom), body["rows"], body["half_all"]).max() + out)

    def frame(high, low, half, k):
        return dict(
            size=[round(2 * half * k), round((low - high) * k)],
            origin=[round(half * k, 2), round(-high * k, 2)],
            scale=round(k, 4),
        )

    whole = frame(min(top) - MARGIN, low, max(wide) + MARGIN, SCALE)
    half = max(body["half_all"]) + MARGIN
    near = frame(r["corner"][2] - 110, face.DOWN + 30, half, min(2 * SCALE, 1200 / half))
    return {view: dict(whole) for view in ("front", "left", "back", "oblique", "oblique_right")} | {
        "portrait": near
    }


def spec(r, h, o):
    """The design of a head for `daedalus build`, without the pictures of the drawing."""
    face_line = round(r["outline"]["width"] * UNIT * OUTSIDE, 3)
    hair_line = round(h["rim"]["width"] * UNIT * OUTSIDE, 3)
    ink = code([0.85 * v for v in r["outline"]["colour"]])
    flat = dict(group="face", unlit=True, width_mm=0)
    materials = {
        name: dict(kind="skin", group="face", picture=picture, width_mm=face_line, ink=ink)
        for name, picture in (("skin", "face"), ("neck", "neck"), ("ear", "ear"))
        if name != "ear" or r["ear"] is not None
    }
    materials |= {name: dict(flat, picture=name) for name in ("eye", "lash", "lower")}
    materials["brow"] = dict(kind="over", group="face", picture="brow", width_mm=0)
    # The outline of the hair lies deeper than the hair: it stays around the whole and leaves the locks to their paint
    materials["hair"] = dict(
        group="hair",
        picture="hair",
        unlit=True,
        width_mm=hair_line,
        ink=code([0.9 * v for v in h["ink"]]),
        sink_mm=6,
    )
    materials["under"] = dict(group="hair", picture="under", unlit=True, width_mm=0)
    names = ["horn." + ("L" if q["side"] > 0 else "R") for q in o["horns"]]
    for name in names + [f"{q['kind']}.{i}" for i, q in enumerate(o["charms"])]:
        line = min(face_line, hair_line)
        materials[name] = dict(group="body", picture=name, unlit=True, width_mm=line, ink="#1c1418")
    return dict(
        schema_version=SPEC,
        coords=dict(px_to_m=UNIT / 1000, floor_row=2950),
        recipe="build.py",
        files=dict(FILES),
        materials=materials,
        look={},
        rig=dict(crown_row=face.UP, bindings={"*": "Head"}),
        views=cameras(r, h, o),
    )


def fits(r):
    """How the drawings of the turned head were read. miss_mm: the far cheek beside the drawn one, before and after."""
    return {
        view: dict(
            degrees=round(q["turn"][0], 1),
            fits=round(q["score"], 3),
            miss_mm=[round(v * UNIT, 2) for v in q["miss"]],
        )
        for view, q in r["turned"].items()
    }


def gaps(table, path):
    """Where a table holds no number although one belongs there."""
    if isinstance(table, dict | list):
        for key, value in table.items() if isinstance(table, dict) else enumerate(table):
            yield from gaps(value, f"{path}.{key}")
    elif isinstance(table, float) and not np.isfinite(table):
        yield path


def head(kit, target):
    """Read the layers of a kit and write the design of the head: tables, spec, recipe, and pictures to check them by."""
    layers = Kit(kit).check()
    r = face.read(layers)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(things.read, layers, r)
        combs = hairs.combed(layers, r)
        h, o = hairs.read(layers, r, combs), job.result()
    for key, table in zip(FILES, (r, h, o), strict=True):
        if where := next(gaps(table, key), None):
            raise ValueError(f"nothing was found in the drawing for {where}")
    design = spec(r, h, o)
    with ThreadPoolExecutor(4) as pool:
        job = pool.submit(lambda: list(boards.checks(layers, r, o, combs)))
        views = design["views"]
        sheets = dict(zip(views, pool.map(lambda q: boards.sheet(layers, r, h, q, views[q]), views), strict=True))
        checks = job.result()
    with destination(target) as out:
        for key, table in zip(FILES, (r, h, o), strict=True):
            write(out / FILES[key], table)
        for view, picture in sheets.items():
            if picture is not None:
                name = f"sheet_{view}"
                picture.save(out / f"{name}.png")
                design["files"][name] = f"{name}.png"
                views[view]["sheet"] = name
        write(out / "spec.json", design)
        (out / "build.py").write_text(BUILD, encoding="utf-8", newline="\n")
        (out / "check").mkdir()
        for name, picture in checks:
            picture.save(out / "check" / f"{name}.png")
        report = dict(
            locks={
                key: dict(count=len(c.strips))
                | {k: round(getattr(c, k), 4) for k in ("covered", "spill", "filled")}
                for key, c in combs.items()
            },
            ears=r["ear"] is not None,
            horns=len(o["horns"]),
            charms=[q["kind"] for q in o["charms"]],
            accepted=False,
        )
        if "turned" in r:
            report["turned"] = fits(r)
        write(out / "report.json", report)
    return report
