"""Exercise portable camera tracks including pitch, timing, clipping and input safety."""

import numpy as np
import pytest

from aether import cli, contract
from aether.raster import cameras
from aether.shot import FRAMINGS


def _spec(folder, **overrides):
    spec = dict(
        schema_version="aether-shot/0.1",
        accepted=False,
        take="take",
        resolution=[120, 80],
        frames=2,
        keys=[
            dict(u=0, framing="bust", yaw_deg=-20, lens_mm=45),
            dict(u=1, framing="full", yaw_deg=20, lens_mm=30),
        ],
    )
    path = folder / "shot.json"
    contract.write(path, {**spec, **overrides})
    return str(path)


def test_compile_preserves_input_and_writes_a_portable_track(character, tmp_path):
    src = _spec(tmp_path)
    a, b = tmp_path / "one.json", tmp_path / "review/two.json"
    assert cli.main(["shot", src, str(a)]) == 0
    assert cli.main(["shot", src, str(b)]) == 0
    assert a.read_bytes() == b.read_bytes()
    doc = contract.read(a)
    assert doc["schema_version"] == "model3d-cameras/0.1"
    assert doc["x_aether"]["accepted"] is False
    start, end = cameras(a)
    assert [start.T, end.T] == [1, 2] and end.lens_mm == 30 and start.lens_mm == 45
    assert start.fps == 24 and start.size == (120, 80)
    assert start.position[0] < 0 < end.position[0]
    assert cli.main(["shot", src, str(a)]) == 2
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("identifier", [0, "entrance"])
def test_shot_id_is_portable_on_each_row(character, tmp_path, identifier):
    path = tmp_path / "portable.json"
    assert cli.main(["shot", _spec(tmp_path, shot_id=identifier), str(path)]) == 0
    rows = contract.read(path)["frames"]
    assert all(r["x_shot_id"] == identifier and "shot_id" not in r for r in rows)
    assert [c.shot_id for c in cameras(path)] == [identifier, identifier]


@pytest.mark.parametrize("framing", FRAMINGS)
@pytest.mark.parametrize("pitch", [-21, 0, 26])
def test_asymmetric_margins_match_world_vertical_axis(character, tmp_path, framing, pitch):
    p = tmp_path / "take/model.npz"
    model = contract.load_npz(p)
    model["vertices"][:, 2] = [-0.4, -0.4, 1.4, 1.4]
    np.savez(p, **model)
    row = dict(
        u=0.5,
        framing=framing,
        pitch_deg=pitch,
        yaw_deg=51,
        lens_mm=38,
        margin_top=0.05,
        margin_bottom=0.12,
        target_x_m=0.3,
        target_y_m=-0.7,
    )
    src = _spec(tmp_path, keys=[row])
    out = tmp_path / "track.json"
    assert cli.main(["shot", src, str(out)]) == 0
    lo, hi = FRAMINGS[framing]
    for cam in cameras(out):
        np.testing.assert_allclose(cam.basis.T @ cam.basis, np.eye(3), atol=1e-12)
        for z, y in ((lo, 0.88), (hi, 0.05)):
            pt = np.array([0.3, -0.7, -0.4 + 1.8 * z])
            local = (pt - cam.position) @ cam.basis
            assert local[2] > 0
            screen = local[:2] / local[2] * cam.focal + cam.principal
            np.testing.assert_allclose(screen / np.array(cam.size), [0.5, y], atol=1e-12)


@pytest.mark.parametrize("ease,alpha", [("linear", 0.25), ("smoothstep", 0.15625), ("smootherstep", 0.103515625)])
def test_time_curve_and_pose_limit(character, tmp_path, ease, alpha):
    np.savez(tmp_path / "take/poses.npz", matrices=np.tile(np.eye(4), (5, 3, 1, 1)), fps=[30000, 1001])
    src = _spec(tmp_path, ease=ease, keys=[dict(u=1, lens_mm=80), dict(u=0, lens_mm=20)])
    doc = contract.read(src)
    del doc["frames"]
    contract.write(src, {**doc, "duration_s": 5})
    out = tmp_path / "track.json"
    report = cli.dispatch("shot", spec=src, target=out)
    assert report["requested_frames"] == 150 and report["frames"] == 5 and report["accepted"] is False
    cams = cameras(out)
    assert cams[1].lens_mm == pytest.approx(20 + alpha * 60)
    assert cams[-1].fps == pytest.approx(30000 / 1001)


def test_the_camera_goes_along_with_a_bone(character, tmp_path):
    """The bone runs one metre to the side and jumps to and fro. The camera goes along with the run, not the jumps."""
    count = 49
    run = np.linspace(0, 1, count)
    poses = np.tile(np.eye(4), (count, 3, 1, 1))
    poses[:, 1, 0, 3] = run + 0.05 * (-1.0) ** np.arange(count)
    poses[:, 1, 1, 3] = 0.25
    np.savez(tmp_path / "take/poses.npz", matrices=poses, fps=[24, 1])
    skeleton = dict(names=["Hips", "Hand", "Foot"], rest=[[0, 0, 0], [0.5, -0.2, 1.0], [0, 0, 0]])
    contract.write(tmp_path / "take/skeleton.json", skeleton)
    row = dict(u=0, framing="full", target_x_m=0.1)
    rows = {}
    for smooth in (0, 0.25, None):
        extra = {} if smooth is None else dict(follow=dict(bone="Hand", smooth_s=smooth))
        source, out = _spec(tmp_path, frames=count, keys=[row], **extra), tmp_path / f"{smooth}.json"
        assert cli.main(["shot", source, str(out)]) == 0
        rows[smooth] = contract.read(out)["frames"]
    eye = {k: np.array([np.array(r["matrix"])[:3, 3] for r in v]) for k, v in rows.items()}
    still = eye[None][0]
    np.testing.assert_allclose(eye[None], np.tile(still, (count, 1)))
    np.testing.assert_allclose(eye[0] - still, np.column_stack([poses[:, 1, 0, 3] + 0.5, run * 0 + 0.05, run * 0]))
    middle = slice(18, 31)  # farther from the ends than the smoothing reaches
    np.testing.assert_allclose((eye[0.25] - still)[middle, 0], run[middle] + 0.5, atol=1e-3)
    np.testing.assert_allclose(rows[0.25][24]["dancer"][:2], (eye[0.25] - still)[24, :2])
    assert rows[None][24]["dancer"][:2] == [0, 0]
    for wrong in (dict(bone="Tail"), dict(bones="Hand"), dict(smooth_s=-1)):
        out = tmp_path / "wrong.json"
        assert cli.main(["shot", _spec(tmp_path, keys=[row], follow=wrong), str(out)]) == 2 and not out.exists()


@pytest.mark.parametrize(
    "override",
    [
        dict(accepted=True),
        dict(shot_id=False),
        dict(shot_id=None),
        dict(take="../take"),
        dict(unknown=1),
        dict(ease="typo"),
        dict(frames=True),
        dict(frames=0),
        dict(duration_s=0.5),
        dict(resolution=[0, 24]),
        dict(schema_version="aether-shot/1.0"),
        dict(keys=[]),
        dict(keys=[dict(u=0), dict(u=0)]),
        dict(keys=[dict(u=True)]),
        dict(keys=[dict(u=0.5, framing="other")]),
        dict(keys=[dict(u=1, lens_mm=0)]),
        dict(keys=[dict(u=1, pitch_deg=80, lens_mm=1)]),
        dict(keys=[dict(u=1, margin_top=0.5)]),
        dict(follow=dict(bone="Hips")),  # this figure has no skeleton.json
    ],
)
def test_invalid_shot_never_publishes(character, tmp_path, override):
    dest = tmp_path / "out.json"
    assert cli.main(["shot", _spec(tmp_path, **override), str(dest)]) == 2
    assert not dest.exists()


def test_non_affine_poses_and_invalid_fps(character, tmp_path):
    src = _spec(tmp_path)
    dest = tmp_path / "out.json"
    for matrices, fps in [(np.zeros((2, 3, 4, 4)), [24, 1]), (np.tile(np.eye(4), (2, 3, 1, 1)), [24, 0])]:
        np.savez(tmp_path / "take/poses.npz", matrices=matrices, fps=fps)
        assert cli.main(["shot", src, str(dest)]) == 2
        assert not dest.exists()
