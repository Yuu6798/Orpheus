from fractions import Fraction

import numpy as np
import pytest

from terpsichore.capture import ANKLE_TOLERANCE, recover_reach
from terpsichore.jobs import JOB, Job, read, write
from terpsichore.kinematics import IK_MARGIN, norm
from terpsichore.motion import arrays
from terpsichore.pipeline import run
from terpsichore.priors import observations
from terpsichore.skeleton import Body


def test_recover_only_near_unreachable_anchors():
    body = Body()
    target = np.zeros((60, 2, 3))
    starts = target.copy()
    reach = body.thigh + body.shank - IK_MARGIN
    starts[..., 2] = reach - 0.02
    starts[2, 0, 2] = reach + 0.0001
    assert recover_reach(starts, target, body, 60, {}, {}) is None
    starts[24:30, 1, 2] = reach + 0.00055
    report = {}
    shift = recover_reach(starts, target, body, 60, {}, report)
    assert report["overextended_frames"] == list(range(25, 31))
    assert report["max_excess_mm"] == pytest.approx(0.55)
    assert report["max_additional_drop_mm"] == pytest.approx(0.55)
    assert np.all(shift[:, :2] == 0)
    assert np.all(shift[:18] == 0) and np.all(shift[36:] == 0)
    assert np.all(norm(starts + shift[:, None] - target) <= reach + ANKLE_TOLERANCE)


def test_anchored_capture_near_full_extension(fitted, tmp_path):
    job = Job(fitted)
    fit, arms = job.load("fit"), job.load("arms")
    # A fitted hip centre slightly too high after the sole is locked.
    extent = job.body.thigh + job.body.shank + 0.002
    xy = norm((fit["A"] - fit["H"])[..., :2])
    room = fit["A"][..., 2] + np.sqrt(extent**2 - xy**2) - fit["H"][..., 2]
    dz = np.zeros(len(xy))
    dz[10:16] = room[10:16].min(axis=1)
    for key in ("P", "S", "H"):
        fit[key][..., 2] += dz if fit[key].ndim == 2 else dz[:, None]
    for key in ("E", "W"):
        arms[key][..., 2] += dz[:, None]
    np.savez(tmp_path / "fit.npz", **fit)
    np.savez(tmp_path / "arms.npz", **arms)
    take = tmp_path / "take"
    run(Job(fitted), take)
    report = read(take / "report.json")
    assert report["reach_recovery"]["overextended_frames"] == list(range(11, 17))
    assert report["reach_recovery"]["max_additional_drop_mm"] < 1
    assert max(a["max_ankle_drift_mm"] for a in report["actor_anchors"]) < 0.001
    out = arrays(take / "motion.npz")
    assert np.array_equal(out["support"], fit["stamps"])


def test_explicit_unreachable_pelvis_edit_reports_the_frame(fitted, tmp_path):
    edit = np.zeros((120, 3))
    edit[11, 2] = 0.5
    np.savez(tmp_path / "controls.npz", pelvis=edit)
    with pytest.raises(ValueError, match=r"frame 12, side [RL] .*mm"):
        run(Job(fitted), tmp_path / "invalid")
    assert not (tmp_path / "invalid/run.json").exists()


@pytest.mark.parametrize("width", [360, 540, 1080])
def test_fast_continuous_arc_and_mistracked_wrist(width):
    scale = width / 540
    t = np.arange(41)
    xy = np.zeros((len(t), 17, 2))
    xy[:, 9] = scale * np.column_stack((270 + 130 * np.sin(t / 5), 300 + 130 * np.cos(t / 5)))
    q = np.ones(xy.shape[:2])
    q[13:24, 9:11] = 0
    xy[13:24, 10, 0] = 80 * scale
    naive, _ = observations(xy, q, 1, Fraction(60))
    guarded, precision = observations(xy, q, 1, Fraction(60), mode="discontinuity", image_width=width)
    assert norm(naive[:, 9] - xy[:, 9]).max() > 50 * scale
    np.testing.assert_array_equal(guarded[:, 9], xy[:, 9])
    np.testing.assert_array_equal(precision[:, 9], 1)
    np.testing.assert_allclose(guarded[:, 10], 0)
    assert np.all(precision[13:24, 10] < 1)


@pytest.mark.parametrize("mode", ["generate", "solve"])
def test_invalid_quality_mode(tmp_path, mode):
    path = tmp_path / "job.json"
    write(
        path,
        dict(
            schema_version=JOB,
            mode=mode,
            fps=[30, 1],
            quality_mode="discontinuity" if mode == "generate" else "unknown",
        ),
    )
    with pytest.raises(ValueError, match="quality_mode"):
        Job(path)
