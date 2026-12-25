"""The finish of the viewer. Nothing here is on unless the spec asks for it with `"look": {"finish": "full"}`, or with an
object that holds some of the keys of FULL. A part that is left out stays as the plain viewer draws it.

follow       the lights go around with the camera, so that every side is lit as the front is
soft_deg     how wide the light looks. The edge of a shadow is thin near the thing that throws it and wide far from it
samples      a picture that stands still is drawn this often, each time moved by a part of a pixel, and averaged
smooth       painted pictures stay smooth when they are enlarged, and calm when they are small
coarse_from  models with more triangles than this throw shadows and outlines from a lighter mesh while they move
dusk         a button for a low sun from behind. True, or an object with some of the keys of DUSK

A material can also carry a gloss: `"gloss": {"material": "silk light", "how": "screen", "amount": 1}`. It names a
material of the kind matcap, which is laid over the paint by the way the surface faces: "screen" adds light, "multiply"
takes light away (the edge of thin cloth). Only the viewer draws the finish. Blender and the GLB do not.
"""

import math
from typing import Any

import numpy as np
from PIL import Image

from .paint import colour

FULL = dict(follow=True, soft_deg=19.0, samples=24, smooth=True, coarse_from=200000, dusk=True)
PLAIN = dict(follow=False, soft_deg=0.0, samples=1, smooth=False, coarse_from=None, dusk=False)
DUSK = dict(
    key="#dcb8bc",  # what the main light leaves of white
    shade="#9a87b0",  # white in the shade
    sun="#ff9a74",  # the low sun behind the body
    sky="#9a78ff",  # the sky on the other side
    sun_from=(-122, 32),  # degrees around from the camera to the right, and up
    sky_from=(118, 20),
)
GLOSS = 256  # pixels along one side of a gloss picture in the viewer


def linear(value):
    rgb = np.array(colour(value)) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _number(value, low, high, name, whole=False):
    kinds = int if whole else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value <= high:
        raise ValueError(
            f"look.finish.{name} must be {'a whole number' if whole else 'a number'} in [{low}, {high}]"
        )
    return value


def finish(given):
    """The settings for the viewer, or None for the plain one."""
    if given is None:
        return None
    if given == "full":
        given = FULL
    if not isinstance(given, dict) or set(given) - set(FULL):
        raise ValueError(f'look.finish is "full" or an object with some of {sorted(FULL)}')
    made: dict[str, Any] = PLAIN | given
    for key in ("follow", "smooth"):
        if not isinstance(made[key], bool):
            raise ValueError(f"look.finish.{key} must be true or false")
    _number(made["soft_deg"], 0, 60, "soft_deg")
    _number(made["samples"], 1, 128, "samples", whole=True)
    if made["coarse_from"] is not None:
        _number(made["coarse_from"], 0, 10**9, "coarse_from", whole=True)
    dusk = made.pop("dusk")
    if not isinstance(dusk, bool) and (not isinstance(dusk, dict) or set(dusk) - set(DUSK)):
        raise ValueError(f"look.finish.dusk is true, false or an object with some of {sorted(DUSK)}")
    if dusk is not False:
        table = DUSK | (dusk if isinstance(dusk, dict) else {})
        ways = {}
        for key in ("sun_from", "sky_from"):
            turn, up = table[key]
            ways[key] = [math.radians(_number(turn, -180, 180, key)), math.radians(_number(up, -89, 89, key))]
        made["dusk"] = {k: linear(table[k]).tolist() for k in ("key", "shade", "sun", "sky")} | ways
    return made


def glosses(names, materials, finished):
    """Which gloss lies over which part: (material of the gloss, how, amount) or None, in the order of names."""
    rows = []
    for name in names:
        given = materials[name].get("gloss")
        if given is None:
            rows.append(None)
            continue
        if finished is None:
            raise ValueError(f"material {name}: a gloss needs look.finish")
        if not isinstance(given, dict) or set(given) - {"material", "how", "amount"}:
            raise ValueError(f"material {name}: gloss accepts material, how and amount")
        other, how, amount = given.get("material"), given.get("how", "screen"), given.get("amount", 1)
        if materials.get(other, {}).get("kind") != "matcap":
            raise ValueError(f"material {name}: gloss.material must name a material of the kind matcap")
        if materials[name]["kind"] not in ("painted", "skin") or how not in ("screen", "multiply"):
            raise ValueError(f"material {name}: a gloss lies over paint or skin, as screen or multiply")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 <= amount <= 1:
            raise ValueError(f"material {name}: gloss.amount must be in [0, 1]")
        rows.append((other, how, float(amount)))
    return rows


def gloss_sheet(rows, folder, materials):
    """All gloss pictures side by side in one picture, and for each of them its place (left, top, wide, high), v up."""
    used = sorted({row[0] for row in rows if row})
    if not used:
        return None, {}
    pad = 4
    out = Image.new("RGB", (len(used) * (GLOSS + 2 * pad), GLOSS + 2 * pad))
    places = {}
    for i, name in enumerate(used):
        entry = materials[name]
        with Image.open(folder / entry.get("image", "paint.png")) as im:
            cell = im.convert("RGB").crop(entry["rect"]).resize((GLOSS, GLOSS), Image.Resampling.LANCZOS)
        cell = Image.fromarray(np.pad(np.asarray(cell), ((pad, pad), (pad, pad), (0, 0)), mode="edge"))
        out.paste(cell, (i * (GLOSS + 2 * pad), 0))
        left, wide = i * (GLOSS + 2 * pad) + pad + 0.5, GLOSS - 1
        places[name] = [left / out.width, (pad + 0.5) / out.height, wide / out.width, wide / out.height]
    return out, places
