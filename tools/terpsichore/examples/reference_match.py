"""Create a small local match job from a synthetic projection. No inference models required."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from terpsichore.camera import Camera
from terpsichore.comparison import MATCH
from terpsichore.generation import generate
from terpsichore.jobs import new_output, write
from terpsichore.skeleton import Body


def example(folder):
    with new_output(folder) as work:
        _write_example(work)


def _write_example(folder):
    fps = Fraction(30000, 1001)
    motion = generate(Body(), fps, bpm=120, beats=4)
    camera = Camera(430, 0.85, 319.5, 179.5, 2.3, (360, 640))
    xy = camera.landmarks(motion)
    quality = np.ones(xy.shape[:2])
    # Exercise masking and inpainting. The original motion is not supplied to the solver.
    quality[18:21, 9] = 0
    xy[18:21, 9, 0] += 60
    np.savez_compressed(folder / "marks.npz", xy=xy, quality=quality, full=np.zeros((2, motion.count, 133, 4)))
    write(
        folder / "match.json",
        {
            "schema_version": MATCH,
            "source": {
                "fps": [fps.numerator, fps.denominator],
                "pixels": list(camera.pixels),
                "beats": {"first": 1, "start_s": 0, "count": 4, "bpm": 120},
            },
            "camera": camera.parameters.tolist(),
            "inputs": {"marks": "marks.npz"},
            "calibration": [0, 6],
            "sensitivity": {"jitter_px": 2, "trials": 128, "seed": 17},
            "events": [
                {"id": "lift", "signal": "ankle.L.y", "kind": "min", "window": [0, 29], "tolerance": 2},
                {"id": "swing", "signal": "wrist.L.x", "kind": "max", "window": [12, 26], "tolerance": 3},
                {"id": "bend", "signal": "knee.R", "kind": "min", "window": [31, 54], "tolerance": 3},
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    example(parser.parse_args().folder)
