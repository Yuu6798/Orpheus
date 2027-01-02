"""One HTML file that plays a take: turn it with a finger or the mouse, step through frames, slow it down."""

import base64
import json
from pathlib import Path

import numpy as np

from .preview import SKINS, capsules

TEMPLATE = Path(__file__).with_name("viewer.html")
HIDDEN = -32768


def page(takes, spec, cues):
    """The capsules of every frame as 16-bit numbers inside the page. It loads nothing from anywhere."""
    actors, chunks, shown = [], [], []
    for take, colour in zip(takes.values(), SKINS, strict=False):
        rows = [capsules(take, k, colour) for k in range(take.count)]
        chunks.append(np.array([[[*a, *b] for a, b, *_ in row] for row in rows]))
        thick = np.array([[[ra, rb] for _, _, ra, rb, *_ in row] for row in rows])
        shown.append(thick[:, :, 0] > 0)
        actors.append(dict(
            name=take.name, radii=_usual(thick), colours=[list(map(int, row[4])) for row in rows[0]],
            parts=[row[5] and f"{take.name} {row[5]}" for row in rows[0]],
        ))  # fmt: skip
    data, shown = np.concatenate(chunks, axis=1), np.concatenate(shown, axis=1)
    step = max(float(np.abs(data).max()) / 32000, 1e-4)
    numbers = np.where(shown[:, :, None], np.round(data / step), HIDDEN).astype("<i2")
    info = dict(
        title=spec["title"], fps=spec["fps"], frames=len(numbers), width=int(numbers.shape[1] * 6), step=step,
        actors=actors, cues=[dict(frame=int(c["frame"]), actor=c["actor"], kind=c["kind"]) for c in cues],
    )  # fmt: skip
    safe = json.dumps(info, ensure_ascii=False, sort_keys=True).replace("<", "\\u003c")
    text = TEMPLATE.read_text("utf-8")
    return text.replace("/*INFO*/null", safe).replace(
        "/*DATA*/", base64.b64encode(numbers.tobytes()).decode("ascii")
    )


def _usual(thick):
    """The thickness of every piece when it is to be seen."""
    often = (thick > 0).sum(axis=0)
    return (thick.sum(axis=0) / np.maximum(often, 1)).round(5).tolist()
