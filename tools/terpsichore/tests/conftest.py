"""Synthetic fixtures only. No production tracks, character assets or source movie."""

from fractions import Fraction

import numpy as np
import pytest

from terpsichore.camera import Camera
from terpsichore.generation import generate
from terpsichore.jobs import JOB, write
from terpsichore.kinematics import unit
from terpsichore.motion import SIDES
from terpsichore.skeleton import Body


@pytest.fixture
def dancer():
    return generate(Body(), Fraction(30), beats=8)


@pytest.fixture
def fitted(tmp_path, dancer):
    """Round-trip through the estimator boundary without invoking an ONNX model."""
    m = dancer
    n = m.count
    camera = Camera(390.0, 0.85, 319.0, 179.5, 2.0, (360, 640))
    xy = camera.landmarks(m)

    def pair(name, fn=m.point):
        return np.stack([fn(f"{name}.{s}") for s in SIDES], axis=1)

    np.savez(
        tmp_path / "fit.npz",
        P=m.point("Spine"),
        S=m.point("UpperChest"),
        H=pair("Thigh"),
        A=pair("Foot"),
        foot=np.zeros((n, 2, 2)),
        stamps=m.support,
        Q=pair("Thigh", m.rotation),
        R=pair("Shin", m.rotation),
        hip=m.rotation("Hips"),
        head=m.rotation("Head"),
        chest=m.rotation("UpperChest"),
    )
    np.savez(
        tmp_path / "arms.npz",
        clav=pair("Clavicle", m.rotation),
        u=unit(pair("Forearm") - pair("UpperArm")),
        v=unit(pair("Hand") - pair("Forearm")),
        W=pair("Hand"),
        E=pair("Forearm"),
    )
    np.savez(tmp_path / "marks.npz", xy=xy, full=np.zeros((2, n, 133, 4)), quality=np.ones((n, 17)))
    np.savez(tmp_path / "controls.npz", curl=m.data["fist"])
    marker = tmp_path / "sample.csv"
    marker.write_text(
        "frame,landmark,visual_x,visual_y\n"
        + "".join(f"{i + 1},wrist.L,{xy[i, 9, 0]},{xy[i, 9, 1]}\n" for i in (3, 11, 17)),
        encoding="utf8",
    )
    # Alternate proportions, an extra follower and four radial panels.
    smaller = generate(Body(forearm=0.185), Fraction(30))
    keep = [i for i, k in enumerate(smaller.names) if k != "UpperChest"]
    panels = [f"panel.{i}" for i in range(4)]
    names = ["Root", *(smaller.names[i] for i in keep), "Hair", *panels]
    rest = np.vstack([np.zeros(3), smaller.rest[keep], smaller.rest[5], np.tile(smaller.rest[0], (4, 1))])
    sole = np.array([[0.0, -0.112, 0.0], [-0.101, -0.112, 1.0]])
    np.savez(tmp_path / "bind.npz", names=names, rest=rest, L=sole, R=sole)
    write(
        tmp_path / "profile.json",
        {
            "followers": {"Hair": 2},
            "panels": panels,
            "arm_edits": [{"bone": "Forearm.R", "axis": "y", "frames": [1, 4, 6, 10], "angle": 5}],
        },
    )
    job = tmp_path / "take.json"
    write(
        job,
        {
            "schema_version": JOB,
            "mode": "capture",
            "fps": [30, 1],
            "camera": camera.parameters.tolist(),
            "pixels": list(camera.pixels),
            "mass_kg": 60,
            "inputs": {
                "fit": "fit.npz",
                "arms": "arms.npz",
                "controls": "controls.npz",
                "marks": "marks.npz",
                "audit": "sample.csv",
                "bind": "bind.npz",
                "profile": "profile.json",
            },
        },
    )
    return job
