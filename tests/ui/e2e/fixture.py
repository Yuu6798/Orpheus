"""画面の試験に使う小さな入力。合成の音と画像だけで作り、作った画面の場所を JSON で返す。"""

import math
import sys
import wave
from pathlib import Path

from mv_pipeline import cli
from mv_pipeline.io import atomic_json

REPO = Path(__file__).resolve().parents[3]


def tone(path, seconds=3, rate=8000):
    with wave.open(str(path), "wb") as clip:
        clip.setparams((1, 2, rate, 0, "NONE", ""))
        clip.writeframes(b"".join(int(9000 * math.sin(i * .3) * (.4 + .6 * math.sin(i / 1500) ** 2)).to_bytes(2, "little", signed=True)
                                  for i in range(seconds * rate)))


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    tone(root / "voice.wav")
    timing = REPO / "examples/lyric-motion/timing.json"
    code = cli.main(["cue-editor", str(timing), "--audio", str(root / "voice.wav"), "--out", str(root / "editor")])
    if "--face" in sys.argv:
        from PIL import Image
        Image.new("RGB", (192, 108), "#40556a").save(root / "face.png")
    if "--song" in sys.argv:
        code |= cli.main(["song", str(root / "song"), "--demo", "--size", "256x144", "--quiet"])
    atomic_json(root / "ready.json", {"editor": str(root / "editor/edit.html"), "review": str(root / "song/review.html")})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
