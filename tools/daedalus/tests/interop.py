"""End-to-end synthetic process test. No cross-package imports and no network work."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from daedalus.build import build
from daedalus.contract import Design, digest, read, write
from daedalus.coords import Coords
from daedalus.demo import demo
from daedalus.exporters.blender import blender, posed_cameras
from daedalus.exporters.model3d import execute, recipe
from daedalus.measure import measure
from daedalus.physics.pose import playback
from daedalus.rig.skeleton import humanoid
from daedalus.rig.skinning import LEVELS, blend
from daedalus.verify import replay, verify


def choreography(folder, terpsichore):
    """Raw NPZ and BVH represent the same actor. Authoritative target motion comes from bind.npz."""
    demo(folder, detailed=True)
    dance = folder / "dance"
    exe = str(terpsichore.resolve(strict=True))
    execute([exe, "demo", str(dance), "--beats", "4", "--arrangement", "step_touch", "--fps", "60000/1001"], folder)
    design = read(folder / "spec.json")
    sk = humanoid(Coords(**design["coords"]), design["rig"])
    samples = []
    for extension in ("npz", "bvh"):
        spec = folder / f"{extension}.json"
        design["files"]["motion"] = f"dance/take/motion.{extension}"
        design["motion"] = dict(file="motion", fps=[60000, 1001])
        write(spec, design)
        matrices, clock, _ = playback(sk, Design.load(spec))
        assert clock == (60000, 1001)
        samples.append(matrices)
    error = float(np.max(abs(samples[0] - samples[1])))
    assert error < 1e-7
    job = read(dance / "job.json")
    job["inputs"] = dict(bind="../take/bind.npz")
    write(dance / "retarget.json", job)
    execute([exe, "run", str(dance / "retarget.json"), str(dance / "target")], folder)
    shutil.copyfile(dance / "target/target.npz", folder / "target.npz")
    design["files"]["motion"] = "target.npz"
    design["rig"]["surface_checks"] = [dict(mesh=["hand.L"], collider=["boot.R"], frames=[-1, 40])]
    source = folder / "animation.json"
    write(source, design)
    return source, error


def check_framing(take):
    spec = read(take / "source/spec.json")
    coords = Coords(**spec["coords"])
    sk = read(take / "skeleton.json")
    with np.load(take / "model.npz", allow_pickle=False) as data:
        p, joints, w = data["vertices"], data["joints"], data["weights"] / LEVELS
        head = data["part"] == data["part_names"].tolist().index("head")
    with np.load(take / "poses.npz", allow_pickle=False) as motion:
        for i, transform in enumerate(motion["matrices"]):
            vertices = blend(p, joints, w, transform)
            cameras = posed_cameras(coords, spec, sk, transform)
            for view in ("front", "back", "portrait", "face", "oblique", "oblique_right"):
                key = cameras[view]
                subject = vertices if view in ("front", "back") else vertices[head]
                points = coords.project(subject, view, key["origin"], key["scale"])
                assert points.min() > 4 and (key["size"] - points).min() > 4, f"clipped {view} frame {i}"


def exercise(folder, terpsichore, model3d, executable):
    spec, error = choreography(folder, terpsichore)
    report = dict(bvh_max_abs=error, accepted=False)
    if model3d:
        model3d = model3d.resolve(strict=True)
        recipe(spec, folder / "recipe.json")
        record = json.loads(execute([str(model3d), "run", str(folder / "recipe.json"), "--quiet"], folder))
        assert record["status"] == "succeeded"
        assets = record["steps"]["character"]["artifacts"]
        glb = Path(assets["glb"])
        take = glb.parent / "take"
        assert len([k for k in assets if k.startswith("texture_")]) == 4
        assert all(digest(Path(v)) == digest(take / Path(v).name) for v in assets.values())
        execute(
            [str(model3d), "handoff", str(take.parents[1]), "character/glb", str(folder / "handoff.json")], folder
        )
        assert read(folder / "handoff.json")["artifact"]["sha256"] == digest(glb)
        paper = measure(take, folder / "paper", model3d)
        assert paper["technical_pass"] and paper["summary"]["surfaces"]["samples"] == 2
        report["handoff"] = digest(glb)
    else:
        take = folder / "animated"
        build(spec, take)
    report["verification"] = verify(take, spec)
    check_framing(take)
    # A motion is for GLB playback. Neither animated channels nor orphan binary
    # data from that motion should change the standalone avatar.
    assert digest(take / "model.vrm") == digest(folder / "take/model.vrm")
    assert digest(take / "model.glb") != digest(folder / "take/model.glb")
    report["playback"] = read(take / "playback.json")
    assert report["playback"]["source"] == "target" and report["playback"]["frames"] == 120
    report["rebuild"] = replay(spec, take, folder / "replay", model3d)
    assert report["rebuild"]["technical_pass"]
    if executable:
        result = blender(
            take, folder / "roundtrip", executable, model3d=model3d, views="portrait,oblique", frame=40
        )
        assert result["pose"] == "playback" and result["frame"] == 40
        assert result["technical_pass"] and result["structure"]["sampled_frames"] == [0, 40, 60, 119]
        assert result["look"] == "model3d" and result["structure"]["cutout_parts"] == 1
        report["structure"] = result["structure"]
    write(folder / "interop.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--terpsichore", type=Path, required=True)
    cli.add_argument("--model3d", type=Path)
    cli.add_argument("--executable", type=Path)
    cli.add_argument("--output", type=Path)
    args = vars(cli.parse_args())
    target = args.pop("output")
    if target:
        exercise(target.absolute(), **args)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            exercise(Path(tmp) / "courier", **args)
