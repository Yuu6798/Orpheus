"""One recipe for every head: tables read from the layers go in, parts and pictures come out.

`head` reads a kit and writes a design folder. `assemble` is what its `build.py` runs. No number in here belongs to one
character: what differs between two heads stands in `read.json` (face), `hair.json` and `parts.json`.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..contract import SPEC, destination, read, write
from ..craft.pieces import Frame
from . import boards, bust, face, hairs, mane, things
from .kit import Kit
from .mantle import mantles, temple
from .solids import gear

FILES = {"read": "read.json", "hair": "hair.json", "parts": "parts.json"}
UNIT = 0.55  # millimetres per unit of the table: a face of 400 units from crown to chin is 22 cm high
OUTSIDE = 0.75  # the share of a drawn outline that lies outside the painted shape
SCALE = 1.75  # pixels per unit in the pictures of a take
MARGIN = 14
BUILD = '''"""The head that `daedalus head` read from the layers.

To add something of your own, yield it after the parts of `head`: a `Piece` through `Frame(ctx.coords).part`.
"""

from daedalus.drawn.recipe import assemble as head


def assemble(ctx):
    yield from head(ctx)
'''


def assemble(ctx):
    """Yields the bald head, the hair, and what is worn. ctx: see `daedalus.build.Assembly`."""
    r, h, o = (read(ctx.design.file(key)) for key in FILES)
    yield from bust.assemble(ctx, r)
    sheet, skull = Frame(ctx.coords), bust.Head(r["skull"])
    eye = r["eyes"][r["use"]]["iris"]["centre"][1]
    locks, (under, below), _ = mane.head_of_hair(h, skull, eye, density=2.4)
    picture, groups = mane.finish(locks, [q[1:] for q in h["palette"]])
    ctx.picture("hair", picture)
    ctx.picture("under", below.astype(picture.dtype))
    for group, piece in groups.items():
        yield sheet.part(piece, group, "hair")
    yield sheet.part(under, "under", "under")

    near, far, _ = mantles(h["body"], skull, eye, temple(h))
    ring, half, middle = bust.neck(r, skull)
    deep = 0.5 * np.ptp(ring[..., 1], axis=1)

    def before(across, row):
        """How far in front the hair lies."""
        return np.minimum(near.front(np.abs(across), row), far.front(np.abs(across), row)) - 7

    def beside(back, row):
        """How far out to the side the hair lies."""
        return np.maximum(near.side(back, row), far.side(back, row)) + 7

    done = set()
    for name, piece, picture in gear(
        o, before, beside, (half, middle, lambda row: np.interp(row, ring[:, 0, 2], deep))
    ):
        material = name if name.startswith("horn") else ".".join(name.split(".")[:2])
        if material not in done:
            ctx.picture(material, picture.astype(np.float32))
            done.add(material)
        yield sheet.part(piece, name, material)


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
        left, high, right, _ = charm["paint"]["box"]
        top.append(high)
        wide += [abs(left), abs(right)]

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
            horns=len(o["horns"]),
            charms=[q["kind"] for q in o["charms"]],
            accepted=False,
        )
        write(out / "report.json", report)
    return report
