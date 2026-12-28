import numpy as np
import pytest
from PIL import Image

from daedalus.contract import digest, hashes, read, write
from daedalus.coords import Coords
from daedalus.demo import demo
from daedalus.inbetween import inbetween, key_schedule
from daedalus.inbetween.bridge import drawing, project_pins, sealed, soft_offsets
from daedalus.inbetween.motion import follow_chain, follower, spline
from daedalus.inbetween.warp import Surface, blank, edge_guided_smooth, meshgrid, resolve
from daedalus.render import render
from daedalus.rig.jacobian import deform

PLAN = dict(
    schema_version="daedalus-inbetween/0.1",
    keys=[0, 4, 8],
    px_to_m=0.0045,
    floor_row=346,
    view="oblique",
    scale=0.5,
    size=[168, 190],
    origin=[84, 8],
)


def test_landings_and_turning_points():
    keys = [31, 41, 53, 68]
    head = np.array([[0, 0], [13, 0], [-4, 0], [0, 0]])
    curve = spline(keys, head)
    np.testing.assert_allclose(curve(keys[1:3], 1), 0, atol=1e-12)
    lag = follower(keys, head, 24)
    assert np.max(abs(lag)) > 0.1
    assert not lag[[0, 10, 22, 37]].any()
    assert not follower([4, 8, 13, 18], head, 24).any()
    np.testing.assert_array_equal(lag, follower(keys, head, 24))
    links = np.array([[3, 4], [2, 9], [4, 14]])
    curved = follow_chain(links, lag[7])
    assert not np.array_equal(links, curved)
    np.testing.assert_allclose(curved[0], links[0])
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(curved, axis=0), axis=1), np.linalg.norm(np.diff(links, axis=0), axis=1)
    )


def test_reject_large_turn_and_invalid_keys():
    for change in (
        dict(keys=[0]),
        dict(keys=[0, 4, 4]),
        dict(keys=[3, 1]),
        dict(turn_deg=-16),
        dict(keys=[0, True]),
    ):
        with pytest.raises(ValueError):
            key_schedule(dict(PLAN, **change))
    bones = {"names": ["Head", "Hips"], "rest": np.zeros((2, 3)), "parent": [1, -1]}
    pose = np.tile(np.eye(4), (2, 2, 1, 1))
    pose[1, 0, :2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    with pytest.raises(ValueError, match="3D"):
        project_pins(bones, pose, lambda p: p[..., :2])


def test_guard_edges_and_non_sway_vertices():
    guide = np.zeros((5, 10, 3), np.uint8)
    guide[:, 5:] = 255
    flow = np.zeros((5, 10, 2))
    flow[:, 1] = [3, 4]
    conf = np.zeros((5, 10))
    conf[:, 1] = conf[:, 7] = 1
    spread = edge_guided_smooth(guide, flow, conf)
    assert spread[2, 3, 0] > 2
    assert abs(spread[:, 5:]).max() < 1e-5
    mesh = dict(weights=np.full((2, 1), 65535), joints=np.array([[0], [1]]))
    assert not soft_offsets(mesh, np.array([[0, 0], [20, -23]]))[0].any()


def test_thin_ink_and_priority_on_fold():
    ink = np.zeros((9, 10, 4), np.uint8)
    ink[3, :, 0] = ink[3, :, 3] = 255
    xy, tri = meshgrid(ink[..., 3] > 0)
    canvas, depth = blank((10, 9))
    stroke = Surface(xy, tri, np.ones(len(xy)) * 0.25, ink, np.zeros(2))
    stroke.draw(xy, canvas, depth)
    assert np.array_equal(resolve(canvas), ink)
    lower = Surface(xy, tri, np.zeros(len(xy)), ink[..., [1, 0, 2, 3]], np.zeros(2))
    lower.draw(xy, canvas, depth)
    assert np.array_equal(resolve(canvas), ink)
    near = Surface(xy, tri, np.ones(len(xy)) * 0.4, lower.pixels, np.zeros(2))
    near.draw(xy * np.array([-1, 1]) + [10, 0], canvas, depth)
    assert np.array_equal(resolve(canvas), ink)
    near.draw(xy, canvas, depth)
    assert np.array_equal(resolve(canvas), lower.pixels)


def test_real_take_sparsity_layers_and_replay(tmp_path, monkeypatch):
    demo(tmp_path / "doll")
    take = tmp_path / "doll/take"
    plan = tmp_path / "plan.json"
    write(plan, PLAN)
    mesh, _, paint = sealed(take)
    with np.load(take / "poses.npz", allow_pickle=False) as poses:
        mats = poses["matrices"]
        fps = poses["fps"]
    # Controlled, exactly known key transforms. Non-keys are poisoned so even
    # accidentally reading the adjacent frame in a finite difference fails.
    mats[:] = np.eye(4)
    mats[4, :, 0, 3] = 0.09
    good = mats.copy()
    mats[[1, 2, 3, 5, 6, 7]] = np.nan
    np.savez(take / "poses.npz", matrices=mats, fps=fps)
    manifest = read(take / "manifest.json")
    manifest["files"]["poses.npz"] = digest(take / "poses.npz")
    write(take / "manifest.json", manifest)
    calls = []

    def spy(*args):
        calls.append(args[2][0, 0, 3])
        return drawing(*args)

    monkeypatch.setattr("daedalus.inbetween.drawing", spy)
    a, b = tmp_path / "a", tmp_path / "b"
    report = inbetween(take, plan, a)
    assert calls == [0, 0.09, 0] and report["generated"] == 6 and report["accepted"] is False
    inbetween(take, plan, b)
    assert hashes(a) == hashes(b)
    data = read(a / "inbetween.json")
    assert data["files"] == {k: v for k, v in hashes(a).items() if k != "inbetween.json"}
    for frame in (0, 4, 8):
        v, n = deform(mesh, good[frame])
        ref = render(
            dict(mesh, vertices=v, normals=n), paint, Coords(0.0045, 346), "oblique", [168, 190], [84, 8], 0.5
        )
        with Image.open(a / f"frames/{frame:06}.png") as rendered:
            assert rendered.tobytes() == ref.tobytes()
            parts = np.load(a / f"masks/{frame:06}.npy", allow_pickle=False)
            assert np.array_equal(parts >= 0, np.asarray(rendered)[..., 3] > 0)
    with Image.open(a / "frames/000002.png") as mid:
        assert mid.getbbox() and mid.tobytes() != ref.tobytes()
    with pytest.raises(ValueError, match="new or empty"):
        inbetween(take, plan, a)
    (take / "paint.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        inbetween(take, plan, tmp_path / "c")
    assert not (tmp_path / "c").exists()
