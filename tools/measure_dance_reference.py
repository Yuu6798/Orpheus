"""Run only in the isolated archive of the pinned 0.1 renderer."""

import hashlib
import json
from pathlib import Path

import model3d

import mv_pipeline
from mv_pipeline.dance import compose, demo, spec
from mv_pipeline.fx import timeline
from mv_pipeline.io import sha256


def capture():
    root = Path.cwd()
    if not all(Path(pkg.__file__).resolve().is_relative_to(root) for pkg in (model3d, mv_pipeline)):
        raise RuntimeError("基準版のパッケージが使われていません")
    out = root.parent / "dance-demo"
    demo.create(out, schema="0.1")
    assets = {name: sha256(out / name) for name in ("stage.png", "clip_a.mp4", "clip_b.mp4")}
    ctx = compose.prepare(spec.load_spec(out / "spec.json"))
    try:
        frames = [
            hashlib.sha256(compose.frame(ctx, timeline.frame_time(i, ctx.fps)).tobytes()).hexdigest()
            for i in range(timeline.frame_count(ctx.duration, ctx.fps))
        ]
    finally:
        ctx.close()
    with (root.parent / "dance.json").open("x", encoding="utf-8") as record:
        json.dump({"ci-reference": {"assets": assets, "frames": frames}}, record)


if __name__ == "__main__":
    capture()
