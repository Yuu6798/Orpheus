from fractions import Fraction

import numpy as np
import pytest

from terpsichore.biomechanics import balance
from terpsichore.generation import generate
from terpsichore.jobs import JOB, PHRASE_JOB, Job, read, write
from terpsichore.kinematics import norm
from terpsichore.pipeline import run
from terpsichore.retarget import pelvis_correction, retarget
from terpsichore.skeleton import Body
from terpsichore.validation import anchors


def shorter_bind():
    template = generate(Body(thigh=0.37, shank=0.37), Fraction(30), beats=1)
    keep = [i for i, name in enumerate(template.names) if name != "UpperChest"]
    names = ["Root", *(template.names[i] for i in keep)]
    rest = np.vstack([np.zeros(3), template.rest[keep]])
    sole = np.array([[0.0, -0.112, 0.0], [-0.101, -0.112, 1.0]])
    return dict(names=np.array(names), rest=rest, L=sole, R=sole)


@pytest.mark.parametrize("fps", [Fraction(30), Fraction(60000, 1001), Fraction(60), Fraction(120), Fraction(240)])
def test_support_reaches_shorter_legs_without_knee_snap(fps):
    m = generate(Body(), fps, bpm=130, beats=16)
    bind = shorter_bind()
    peaks = []
    for anticipate in (False, True):
        out, report = retarget(m, bind, {}, anticipate=anticipate)
        assert report["max_ankle_goal_error_m"] < 1e-8
        names = out["names"].tolist()
        points = out["points"].astype(float)
        rotations = out["mat"][:, :, :3, :3].astype(float)
        assert max(a["max_ankle_drift_mm"] for a in anchors(m, points, names)) < 0.001
        knee = points[:, [names.index("Shin.R"), names.index("Shin.L")]]
        peaks.append(norm(np.diff(knee, n=2, axis=0)).max() * float(fps) ** 2)
        d = balance(points, rotations, names, float(fps), 60)
        assert (d.force[:, 2].min() > 0) == anticipate
    assert peaks[1] < peaks[0] * 0.6


@pytest.mark.parametrize("loop", [False, True])
def test_compact_envelope_stays_under_both_reach_limits(loop):
    for n in (3, 31, 400):
        gaps = np.random.default_rng(n).uniform(-0.10, 0.20, size=(2, n))
        for fps in (1, 30, 240):
            dz = pelvis_correction(gaps, fps, loop)
            assert np.all(dz <= 0)
            assert np.all(dz <= gaps - 0.009 + 1e-12)
    gaps = np.full((2, 60), 0.2)
    gaps[0, -1] = -0.1
    dz = pelvis_correction(gaps, 60, loop)
    assert (dz[0] < -0.01) == loop


def test_versioned_transfer_reports_actor_and_target_separately(tmp_path):
    np.savez(tmp_path / "bind.npz", **shorter_bind())
    hashes = []
    for schema in (PHRASE_JOB, JOB):
        path = tmp_path / (schema.split("/")[-1] + ".json")
        write(
            path,
            dict(
                schema_version=schema,
                mode="generate",
                fps=[60, 1],
                score=dict(bpm=130, beats=16),
                mass_kg=60,
                inputs=dict(bind="bind.npz"),
            ),
        )
        dest = tmp_path / path.stem
        hashes.append(run(Job(path), dest)["state_sha256"])
        report = read(dest / "report.json")
        assert report["dynamics"]["negative_vertical_frames"] == []
        target = report["dynamics"]["target"]
        assert target["support"] == "actor_intervals"
        assert len(target["negative_supported_frames"]) == (6 if schema == PHRASE_JOB else 0)
        assert report["retarget"]["pelvis"] == ("legacy" if schema == PHRASE_JOB else "anticipated")
    assert hashes[0]["actor"] == hashes[1]["actor"]
    assert hashes[0]["target"] != hashes[1]["target"]
