"""End-to-end test with the other engines as separate processes. Synthetic figures only, no cross-package imports.

    python tests/interop.py --daedalus PATH/TO/daedalus --terpsichore PATH/TO/terpsichore

A take of Athena is calculated on the skeleton of a character of Daedalus. Daedalus then has to put every bone of that
character where Athena has put it, from each of the three files, and Terpsichore has to carry the motion over from the
neutral body.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from athena import ActionScore, WeaponSpec
from athena.api import build
from athena.contract import arrays, read, write
from athena.geometry import mv, norm

TERPSICHORE_JOB = "terpsichore-job/0.3"


def call(*argv, folder):
    done = subprocess.run(
        [str(a) for a in argv], cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=900
    )
    if done.returncode:
        raise RuntimeError(f"{argv[1]} failed: {(done.stdout + done.stderr)[-2000:]}")


def places(matrices, rest):
    """Where the joints are after each matrix has moved them from where they rest."""
    return mv(matrices[..., :3, :3], rest) + matrices[..., :3, 3]


def take_over(tool, character, source, motion, name):
    """Let Daedalus build the character again with this motion. Gives joint names, places at rest and matrices."""
    design = read(character / "spec.json")
    (character / name).write_bytes(source.read_bytes())
    design["files"]["action"], design["motion"] = name, motion
    write(character / f"{name}.json", design)
    out = character / f"with_{source.stem}_{source.suffix[1:]}"
    call(tool, "build", character / f"{name}.json", out, folder=character)
    skeleton = read(out / "skeleton.json")
    return skeleton["names"], np.array(skeleton["rest"]), arrays(out / "poses.npz")["matrices"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--daedalus", type=Path, required=True)
    cli.add_argument("--terpsichore", type=Path, required=True)
    tools = cli.parse_args()
    daedalus, terpsichore = (p.resolve(strict=True) for p in (tools.daedalus, tools.terpsichore))
    with tempfile.TemporaryDirectory() as scratch:
        home = Path(scratch).resolve()
        character = home / "character"
        call(daedalus, "demo", character, folder=home)
        score = ActionScore(duration_s=2.4, title="interop")
        hero = score.add_actor("hero")
        hero.add_weapon(WeaponSpec.katana("sword"))
        hero.burst_dash(start_s=0.2, distance_m=1.2, duration_s=0.36)
        hero.iai_draw_slash(impact_s=1.4)
        found = build(score, home / "act", [f"hero={character / 'take'}"], fit_weapons=True)
        assert found["failed"] == [], found
        mine = home / "act/actors/hero"
        target = arrays(mine / "target.npz")
        largest = {}
        for file, motion in (
            ("target.npz", dict(file="action", fps=[60, 1])),
            ("motion.npz", dict(file="action")),
            ("motion.bvh", dict(file="action")),
        ):
            names, rest, matrices = take_over(daedalus, character, mine / file, motion, file)
            assert len(matrices) == score.frames
            shared = [n for n in target["names"].tolist()[1:] if n in names]
            assert len(shared) >= 40
            there = places(matrices[:, [names.index(n) for n in shared]], rest[[names.index(n) for n in shared]])
            here = target["points"][:, [target["names"].tolist().index(n) for n in shared]]
            largest[file] = float(norm(there - here).max() * 1000)
        assert max(largest.values()) < 1e-3, largest  # millimetres
        # The neutral body acts, and Terpsichore fits the motion to the character.
        build(score, home / "neutral")
        job = dict(
            schema_version=TERPSICHORE_JOB, mode="replay", fps=[60, 1],
            inputs=dict(actor="neutral/actors/hero/motion.npz", bind="character/take/bind.npz"),
        )  # fmt: skip
        write(home / "job.json", job)
        call(terpsichore, "run", home / "job.json", home / "moved", folder=home)
        call(terpsichore, "verify", home / "moved", folder=home)
        moved = arrays(home / "moved/target.npz")
        assert len(moved["mat"]) == score.frames
        print(
            json.dumps(
                dict(ok=True, accepted=False, daedalus_largest_mm=largest, terpsichore_frames=len(moved["mat"]))
            )
        )


if __name__ == "__main__":
    main()
