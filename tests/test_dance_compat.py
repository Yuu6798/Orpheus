"""0.1 のデモ spec が、記録した全フレームとバイト単位で同じであること。

正解は全フレームの SHA-256（tests/data/dance_01_frames.json。素材は持たず、ハッシュだけ）。0.2 の実装の前に記録し、BT.709 の
動画の読み手を変えたときに取り直した（デモのクリップは bt709。Windows では、読み手だけ OpenCV に戻すと前の記録と全フレーム一致した）。
素材の mp4 の符号化と線形の浮動小数の演算は環境で変わるので、記録は環境ごとに持つ。素材のハッシュが記録と同じなら、全フレームが
同じでなければ失敗にする。素材のハッシュが違っても、全フレームが記録と同じなら通す（imageio-ffmpeg 0.8.1 の ffmpeg 9.0.2 では
素材の mp4 のバイト列が変わったが、Windows で全フレームが記録と同じだった）。素材もフレームも違うときは、どちらのせいか分からない
ので飛ばす。
意図して絵を変えたときは、失敗のログに出る 1 行で記録を取り直す。
"""
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import PIL
import pytest

cv2 = pytest.importorskip("cv2")

from mv_pipeline.dance import compose, demo  # noqa: E402
from mv_pipeline.dance import spec as dancespec  # noqa: E402
from mv_pipeline.fx import timeline  # noqa: E402
from mv_pipeline.io import sha256  # noqa: E402

RECORD = Path(os.environ.get("ORPHEUS_GOLDEN_DIR", Path(__file__).parent / "data")) / "dance_01_frames.json"


def environment():
    return f"{platform.system()}-{platform.machine()}-cv2{cv2.__version__}-np{np.__version__}-pil{PIL.__version__}"


def test_the_01_demo_keeps_every_frame_byte_for_byte(tmp_path):
    demo.create(tmp_path, schema="0.1")
    assets = {name: sha256(tmp_path / name) for name in ("stage.png", "clip_a.mp4", "clip_b.mp4")}
    ctx = compose.prepare(dancespec.load_spec(tmp_path / "spec.json"))
    try:
        frames = [hashlib.sha256(compose.frame(ctx, timeline.frame_time(i, ctx.fps)).tobytes()).hexdigest()
                  for i in range(timeline.frame_count(ctx.duration, ctx.fps))]
    finally:
        ctx.close()
    env = "ci-reference" if os.environ.get("ORPHEUS_GOLDEN_DIR") else environment()
    record = json.loads(RECORD.read_text(encoding="utf-8")).get(env)
    if record is None:
        pytest.skip(f"出力を未比較（{environment()}）。同じ PC での比較は uv run --no-sync python tools/check_golden.py")
    if env != "ci-reference" and record["assets"] != assets and frames != record["frames"]:
        pytest.skip(f"素材とコマが両方異なるため未比較（{environment()}）。uv run --no-sync python tools/check_golden.py")
    if frames != record["frames"]:
        print(json.dumps({environment(): {"assets": assets, "frames": frames}}))
    assert frames == record["frames"]
