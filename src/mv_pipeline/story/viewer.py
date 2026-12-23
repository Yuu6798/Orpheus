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
from . import clips
from .audit import FX
from .brief import lyrics_in
from .common import map_assets
from .world import blob_path


def with_tools(page):
    """Inline the shared script. The pages stay single files without a module loader."""
    script = Path(__file__).with_name("page.mjs").read_text("utf-8")
    return page.replace("/* PAGE_TOOLS */", script.replace("\nexport ", "\n"))


def _encode(image):
    buf = io.BytesIO()
    ImageOps.exif_transpose(image).convert("RGB").save(buf, format="JPEG", quality=81)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _preview(ledger, item, large, frame=0):
    try:
        path = blob_path(ledger.root, item)
        if item["kind"] == "clip":
            with large, Image.fromarray(clips.read_frame(path, item["media"], frame)) as image:
                image.thumbnail((408, 250))
                return _encode(image)
        # WebP can allocate its pixel buffer on open. For PNG and JPEG we can
        # check the header first. Decode at most one oversized image at a time.
        webp = item["path"].lower().endswith(".webp")
        opening = large if webp else nullcontext()
        with opening, Image.open(path) as image:
            oversized = image.width * image.height > 4 * 1024**2
            with large if oversized and not webp else nullcontext():
                image.thumbnail((408, 250))
            return _encode(image)
    except (PipelineError, OSError, Image.DecompressionBombError):
        return None


def render(ledger, board, report, out, *, thumbnails=None):
    world = ledger.snapshot(board["world"])
    # Include only the thumbnails of the candidates for this project.
    keys = {a for p in board["brief"]["panels"] for a in p.get("assets", [])}
    keys.update(x["asset"] for x in board["shots"])
    assets = [a for a in world["assets"] if clips.usable(a) and a["id"] in keys]
    ranges = clips.plan(board, {a["id"]: a for a in assets})
    # A clip is shown at the first frame its first shot uses.
    first = {}
    for row in ranges.values():
        first.setdefault(row["asset"], row["start"])

    def preview_key(item):
        if item["kind"] != "clip":
            return item["sha256"]
        start = first.get(item["id"], board["brief"].get("clips", {}).get(item["id"], {}).get("start", 0))
        return f"{item['sha256']}:{start}"

    large = Lock()

    def thumbnail(item):
        key = preview_key(item)
        if thumbnails is not None and key in thumbnails:
            # A cache hit must not hide disappearance or a change of the source bytes.
            try:
                blob_path(ledger.root, item)
            except (PipelineError, OSError):
                return None
            return thumbnails[key]
        return _preview(ledger, item, large, int(key.partition(":")[2] or 0))

    unique = {preview_key(a): a for a in assets}
    previews = dict(zip(unique, map_assets(thumbnail, unique.values()), strict=True))
    if thumbnails is not None:
        thumbnails.update({key: value for key, value in previews.items() if value is not None})

    payload = {
        "brief": board["brief"],
        "pin": board["world"],
        "fps": board["music"]["fps"],
        "frames": board["music"]["frames"],
        "digest": board["digest"],
        "audio_sha256": board["music"]["audio_sha256"],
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
        "effects": list(dict.fromkeys((*FX, *board["brief"].get("effects", {})))),
        "assets": [
            {
                "id": a["id"],
                "source": a["source"],
                "thumbnail": previews[preview_key(a)],
                **({"media": a["media"], "sha256": a["sha256"]} if a["kind"] == "clip" else {}),
            }
            for a in assets
        ],
        **({"clips": ranges} if ranges else {}),
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = with_tools(Path(__file__).with_name("review.html").read_text("utf-8"))
    (out / "index.html").write_text(page.replace("__STORY_DATA__", data), encoding="utf-8", newline="\n")
