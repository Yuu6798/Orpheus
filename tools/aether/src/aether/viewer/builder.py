"""Embed lossless frames in a self-contained player without retaining the entire movie in memory."""

from base64 import b64encode
from pathlib import Path

from ..contract import canonical


def build_viewer(folder, report):
    def embed(path):
        return "data:image/png;base64," + b64encode((folder / path).read_bytes()).decode("ascii")

    template = Path(__file__).with_name("splat.html").read_bytes()
    prefix, suffix = template.split(b"__AETHER_FRAMES__")
    # Only numeric metadata and locally encoded PNGs enter the script tag.
    meta = {key: report[key] for key in ("fps", "depth_range_m", "tau_occ", "accepted")}
    meta["size"] = report["resolution"]
    with (folder / "aether_viewer.html").open("wb") as out:
        out.write(prefix)
        out.write(b'{"frames":[')
        for i, row in enumerate(report["samples"]):
            if i:
                out.write(b",")
            entry = dict(T=row["T"], beauty=embed(row["file"]), depth=embed(row["depth"]), count=row["count"])
            out.write(canonical(entry).encode())
        out.write(b"],")
        out.write(canonical(meta).encode()[1:])
        out.write(suffix)
