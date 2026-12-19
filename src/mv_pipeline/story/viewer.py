"""Self-contained visual panel review, with explicit return of edit proposals."""

import base64
import io
import json
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps

from ..fx.draft_input import MOVES
from ..io import PipelineError
from .audit import FX
from .brief import lyrics_in
from .common import map_assets
from .world import blob_path


def _preview(ledger, item, large):
    try:
        path = blob_path(ledger.root, item)
        # WebP can allocate its pixel buffer on open. For PNG and JPEG we can
        # check the header first. Decode at most one oversized image at a time.
        webp = item["path"].lower().endswith(".webp")
        opening = large if webp else nullcontext()
        with opening, Image.open(path) as image:
            oversized = image.width * image.height > 4 * 1024**2
            with large if oversized and not webp else nullcontext():
                image.thumbnail((408, 250))
            buf = io.BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(buf, format="JPEG", quality=81)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except (PipelineError, OSError, Image.DecompressionBombError):
        return None


def render(ledger, board, report, out, *, thumbnails=None):
    world = ledger.snapshot(board["world"])
    # Include only the thumbnails of the candidates for this project.
    keys = {a for p in board["brief"]["panels"] for a in p.get("assets", [])}
    keys.update(x["asset"] for x in board["shots"])
    assets = [a for a in world["assets"] if a["kind"] == "image" and a["id"] in keys]

    large = Lock()

    def thumbnail(item):
        key = item["sha256"]
        if thumbnails is not None and key in thumbnails:
            # A cache hit must not hide disappearance or a change of the source bytes.
            try:
                blob_path(ledger.root, item)
            except (PipelineError, OSError):
                return None
            return thumbnails[key]
        return _preview(ledger, item, large)

    unique = {a["sha256"]: a for a in assets}
    previews = dict(zip(unique, map_assets(thumbnail, unique.values()), strict=True))
    if thumbnails is not None:
        thumbnails.update({key: value for key, value in previews.items() if value is not None})

    payload = {
        "brief": board["brief"],
        "pin": board["world"],
        "fps": board["music"]["fps"],
        "frames": board["music"]["frames"],
        "digest": board["digest"],
        "panels": board["panels"],
        "shots": board["shots"],
        "lines": {
            shot["id"]: [
                line["id"] for line in lyrics_in(board["brief"], shot["start"], shot["end"], board["music"]["fps"])
            ]
            for shot in board["shots"]
        },
        "deferred": board["change"].get("deferred", {}),
        "refinement": board["change"] if board["operation"] == "refine" else None,
        "report": report,
        "moves": MOVES,
        "effects": FX,
        "assets": [{"id": a["id"], "source": a["source"], "thumbnail": previews[a["sha256"]]} for a in assets],
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = Path(__file__).with_name("review.html").read_text("utf-8")
    (out / "index.html").write_text(page.replace("__STORY_DATA__", data), encoding="utf-8", newline="\n")
