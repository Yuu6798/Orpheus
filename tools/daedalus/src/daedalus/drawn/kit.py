"""The layers of one character. `kit.json` says where they lie, and what to ask an image model for when there are none.

    {"schema_version": "daedalus-kit/0.1",
     "sheet": "sheet.png",
     "crops": {"front": [439, 252, 404], "left": [2290, 712, 830], "eyes": [439, 246, 146]},
     "erase": [[1800, 690, 1918, 900]],
     "words": {"hair": "teal bob hair", "bangs": "the bangs and the long side locks before the ears", ...},
     "layers": {"front": {"back": "front/1.png", "head": "front/2.png", "bangs": "front/3.png"},
                "left": {"hair": "left/1.png", "head": "left/2.png"},
                "eyes": {"white": "eyes/1.png", "iris": "eyes/2.png", "lash": "eyes/3.png", "brow": "eyes/4.png"}},
     "turned": {"oblique": {"picture": "sheet.png", "box": [1210, 40, 1620, 500]}}}

A crop is the middle and the width of a part of the sheet, in its pixels. Every layer of one view has the size of the
whole crop and is transparent where it shows nothing. All paths are relative to the folder of `kit.json`.

`turned` can be left out. It names drawings of the same head turned half to the side, as they are, without layers:
`oblique` looks to the left of the picture, `oblique_right` to the right. The box (left, top, right, bottom) holds the
head and little else. They tell how round the cheek is between the front and the side.
"""

import functools
from pathlib import Path

import numpy as np
from PIL import Image

from ..contract import destination, read, relative, write

SCHEMA = "daedalus-kit/0.1"
# What a layer shows. Those of NEED cannot be left out
PARTS = {
    "front": ("back", "head", "bangs", "solid", "charm"),
    "left": ("hair", "head", "solid", "charm"),
    "rear": ("hair",),
    "eyes": ("white", "iris", "lash", "brow"),
}
NEED = [("front", "head"), ("front", "bangs"), ("left", "head"), ("left", "hair")] + [
    ("eyes", part) for part in PARTS["eyes"]
]

KEEP = (
    "Keep every layer exactly aligned to the original canvas; do not move, scale, restyle or recolor anything; "
    "omit any guide lines and labels. Layer 0: the plain white background only. "
)
FRONT = (
    "Decompose this anime character front head illustration into separate full-canvas registered PNG layers on "
    "transparent backgrounds. "
    + KEEP
    + "Layer 1: back hair - all {hair} that lies behind the head, ears, neck and "
    "shoulders. Layer 2: head base - the face, both ears, the neck and upper chest as bare skin with the complete "
    "eyes, eyebrows, nose, closed mouth and cheek blush; paint the forehead, eyebrows, upper eyelids and ears "
    "completely where hair covered them, and the bald crown of the head with a natural skull shape; no hair, {bare} "
    "in this layer. Layer 3: front hair - {bangs}, with clean pointed strand tips and transparent gaps between "
    "strands. {solid}{charm}"
)
LEFT = (
    "Decompose this side-view anime character head illustration into separate full-canvas registered PNG layers on "
    "transparent backgrounds. " + KEEP + "Layer 1: the {hair} only, as one complete layer with every ornament "
    "removed - paint the hair strands, shading and highlights completely where other things covered the hair, "
    "continuing the existing strand flow; leave the ear, face profile and neck transparent in this layer, keeping "
    "the opening around the ear exact. Layer 2: head base - the side-profile face, the ear, the neck and upper "
    "shoulder as bare skin with the eye, eyebrow, nose profile, lips and cheek blush, and the bald crown of the head "
    "with a natural skull shape; no hair, {bare} in this layer. {solid}{charm}"
)
EYES = (
    "This is a crop of an anime character's two {eyes} eyes, partly covered by {short} bangs. Redraw it sharp and "
    "clean at high resolution, keeping the exact positions, shapes, colors and drawing style, and decompose it into "
    "separate full-canvas registered PNG layers on transparent backgrounds, all exactly aligned to the original "
    "canvas. Layer 0: the face skin only, fully painted across the whole canvas (no eyes, no eyebrows, no lashes, no "
    "hair). Layer 1: the two eye whites (sclera) only, as complete shapes including the soft shadow under the upper "
    "lid. Layer 2: the two irises with pupils and highlights only, as complete round shapes even where the upper "
    "eyelid covers them. Layer 3: the upper lash lines with their outer corners, the lower lash lines and the upper "
    "eyelid crease lines only. Layer 4: the two eyebrows only, complete even where bangs overlap. Layer 5: the hair "
    "strands of the bangs only."
)
# prompt, shape of the canvas, number of the first layer after hair and head
REQUESTS = {"front": (FRONT, (4, 3), 4), "left": (LEFT, (1, 1), 3), "eyes": (EYES, (21, 9), 0)}
WORDS = ("hair", "short", "eyes", "bare", "bangs")
TURNED = ("oblique", "oblique_right")


class Kit:
    """The layers of `kit.json`: `layer` gives a picture or None, `need` a picture or an error that names it."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        if self.path.is_dir():
            raise ValueError(f"{path} is a folder: name the kit file in it, such as kit.json")
        self.data = read(self.path)
        if not isinstance(self.data, dict) or self.data.get("schema_version") != SCHEMA:
            raise ValueError(f"expected {SCHEMA}")
        self.layers = self.data.get("layers", {})
        if not isinstance(self.layers, dict):
            raise ValueError("layers needs the name of a picture for each part of each view")
        for view, parts in self.layers.items():
            if view not in PARTS or not isinstance(parts, dict) or set(parts) - set(PARTS[view]):
                raise ValueError(f"layers of {view!r}: the views and their parts are {PARTS}")
        self._turned = self.data.get("turned", {})
        if not isinstance(self._turned, dict) or not all(
            view in TURNED
            and isinstance(q, dict)
            and "picture" in q
            and not set(q) - {"picture", "box"}
            and numbers(q.get("box", [0, 0, 1, 1]), 4)
            for view, q in self._turned.items()
        ):
            raise ValueError(f"turned needs a picture, and a box of four numbers around the head, for {TURNED}")
        self._open = functools.lru_cache(None)(self._read)

    def _read(self, view, part):
        with Image.open(self.path.parent / relative(self.layers[view][part])) as image:
            return image.convert("RGBA")

    def layer(self, view, part):
        """The picture of a layer (RGBA), or None when the kit has none."""
        return self._open(view, part) if part in self.layers.get(view, {}) else None

    def need(self, view, part) -> Image.Image:
        picture = self.layer(view, part)
        if picture is None:
            raise ValueError(f"the kit has no layer {view}.{part}")
        return picture

    def turned(self):
        """The drawings of the turned head (RGB, on white), cut to their boxes: (view, picture)."""
        for view, q in self._turned.items():
            with Image.open(self.path.parent / relative(q["picture"])) as image:
                sheet = Image.new("RGB", image.size, "white")
                sheet.paste(image.convert("RGB"), mask=image.convert("RGBA").getchannel("A"))
            left, top, right, bottom = (round(v) for v in q.get("box", (0, 0, *sheet.size)))
            if not (0 <= left < right <= sheet.width and 0 <= top < bottom <= sheet.height):
                raise ValueError(f"the box of turned.{view} does not lie inside its picture of {sheet.size}")
            yield view, sheet.crop((left, top, right, bottom))

    def check(self):
        """Stop when a layer is missing, empty, opaque, or of another size than the others, or a drawing is not there."""
        missing = [f"{view}.{part}" for view, part in NEED if part not in self.layers.get(view, {})]
        if missing:
            raise ValueError("the kit lacks layers: " + ", ".join(missing))
        for view, parts in self.layers.items():
            sizes = {self.need(view, part).size for part in parts}
            if len(sizes) > 1:
                raise ValueError(f"the layers of {view!r} differ in size: {sorted(sizes)}")
            for part in parts:
                alpha = np.asarray(self.need(view, part).getchannel("A"))
                if alpha.max() < 128:
                    raise ValueError(f"layer {view}.{part} is empty")
                if alpha.min() > 127:
                    raise ValueError(f"layer {view}.{part} is opaque everywhere: it needs a transparent background")
        dict(self.turned())
        return self


def numbers(value, count):
    """Whether a value of the kit is a list of so many numbers."""
    return isinstance(value, list) and [type(v) in (int, float) for v in value] == [True] * count


def crops(kit, target):
    """Cut the parts of the sheet out and write the requests for their layers (`image-job/0.1` of Orpheus)."""
    kit = Kit(kit)
    data, folder = kit.data, kit.path.parent
    if "sheet" not in data:
        raise ValueError("sheet needs the name of the picture to cut from")
    boxes, erase, words = data.get("crops"), data.get("erase", []), data.get("words", {})
    if not isinstance(boxes, dict) or set(boxes) - set(REQUESTS) or not boxes:
        raise ValueError(f"crops needs the middle and the width of {sorted(REQUESTS)} on the sheet")
    if wrong := [view for view, box in boxes.items() if not numbers(box, 3)]:
        raise ValueError(f"crops of {wrong}: three numbers, the middle (across, down) and the width")
    if not isinstance(erase, list) or not all(numbers(box, 4) for box in erase):
        raise ValueError("erase needs boxes of four numbers: left, top, right, bottom")
    if missing := [w for w in WORDS if not isinstance(words, dict) or not words.get(w)]:
        raise ValueError(f"words lacks {missing}")
    with Image.open(folder / relative(data["sheet"])) as image:
        sheet = Image.new("RGB", image.size, "white")
        sheet.paste(image.convert("RGB"), mask=image.convert("RGBA").getchannel("A"))
    for box in erase:  # what belongs to the figure beside it
        sheet.paste((255, 255, 255), tuple(round(v) for v in box))
    made = {}
    with destination(target) as out:
        for view, (across, down, wide) in boxes.items():
            text, (a, b), number = REQUESTS[view]
            tall = wide * b / a
            box = [round(v) for v in (across - wide / 2, down - tall / 2, across + wide / 2, down + tall / 2)]
            cut = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
            inside = max(box[0], 0), max(box[1], 0), min(box[2], sheet.width), min(box[3], sheet.height)
            if inside[0] >= inside[2] or inside[1] >= inside[3]:
                raise ValueError(f"crop {view} lies outside the sheet")
            cut.paste(sheet.crop(inside), (inside[0] - box[0], inside[1] - box[1]))
            zoom = max(1.0, 1200 / cut.width)
            cut = cut.resize((round(cut.width * zoom), round(cut.height * zoom)), Image.Resampling.LANCZOS)
            cut.save(out / f"{view}.png")
            said = {key: words[key] for key in WORDS}
            for key in ("solid", "charm"):
                said[key] = f"Layer {number}: {words[key]} only. " if words.get(key) else ""
                number += bool(words.get(key))
            settings = dict(
                thinking_level="high", image_size=data.get("size", {}).get(view, "2K"), aspect_ratio=f"{a}:{b}"
            )
            job = dict(
                schema_version="image-job/0.1",
                kind="layers",
                inputs=[{"role": "base", "path": f"{view}.png"}],
                settings=settings,
                prompt=text.format(**said).strip(),
            )
            write(out / f"job_{view}.json", job)
            made[view] = dict(box=box, size=list(cut.size))
    return dict(crops=made, accepted=False)
