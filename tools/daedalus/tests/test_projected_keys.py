"""Seal pinhole camera keys from numeric arrays only."""

import numpy as np
import pytest
from PIL import Image

from daedalus import cli
from daedalus.contract import MANIFEST, digest, hashes, read, write
from daedalus.inbetween import inbetween
from daedalus.inbetween.projection import PLAN


def case(folder, n=17):
    take = folder / "take"
    take.mkdir()
    vertices = [[0, 0, 0], [0, 0.1, 0], [0.3, 0.1, 0]]
    write(
        take / "skeleton.json",
        dict(names=["Hips", "Head", "Hand.L"], parent=[-1, 0, 0], rest=vertices, sway=dict(chain=["Hand.L"])),
    )
    np.savez(take / "model.npz", vertices=vertices, joints=np.arange(3)[:, None], weights=np.ones((3, 1)))
    poses = np.tile(np.eye(4), (n, 3, 1, 1))
    np.savez(take / "poses.npz", matrices=poses, fps=[24, 1])
    (take / "art.png").write_bytes(b"not an image")
    write(take / "manifest.json", dict(schema_version=MANIFEST, accepted=False, files=hashes(take)))
    m = np.eye(4)
    m[2, 3] = 2
    camera = dict(matrix=m.tolist(), focal_px=200, principal_px=[100, 70], distance_m=2, dancer=[0, 0, 0])
    frames = [dict(camera, T=i + 1) for i in range(n)]
    write(
        folder / "cameras.json",
        dict(schema_version="model3d-cameras/0.1", fps=24, resolution=[200, 140], frames=frames),
    )
    plan = folder / "project.json"
    write(plan, dict(schema_version=PLAN, camera="cameras.json"))
    return take, plan, poses


def test_projected_plan_has_no_art_and_uses_all_pose_samples(tmp_path, monkeypatch):
    take, plan, poses = case(tmp_path)
    poses[:, 2, 0, 3] = [0, 0, 0, 0, 0, 0, 0, 0.1, 0.2, 0.1, 0, 0, 0, 0, 0, 0, 0]
    np.savez(tmp_path / "simulated.npz", matrices=poses, fps=[24, 1])
    write(plan, dict(read(plan), poses="simulated.npz", keys=[4]))
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("opened artwork"))
    one = tmp_path / "one"
    assert cli.main(["inbetween", str(take), str(plan), str(one)]) == 0
    second = tmp_path / "two"
    result = inbetween(take, plan, second)
    assert result["images_opened"] == result["generated"] == 0
    assert hashes(one) == hashes(second)
    record = read(one / "keys.json")
    assert record["schema_version"] == "aether-key-plan/0.1"
    assert "window" not in record["limits"]
    assert record["accepted"] is False and record["images_opened"] == 0
    assert {1, 4, 9, 17} <= set(record["keys"]) and len(record["keys"]) < 17
    assert record["sha256"]["poses"] == digest(tmp_path / "simulated.npz")
    assert record["sha256"]["anchors"] == digest(one / "anchors.npz")
    assert record["sha256"]["camera"] == digest(tmp_path / "cameras.json")
    assert {p.name for p in one.iterdir()} == {"keys.json", "anchors.npz", "manifest.json"}
    with np.load(one / "anchors.npz", allow_pickle=False) as z:
        assert z["bones"][:3].tolist() == [0, 1, 2]
        np.testing.assert_allclose(z["anchors"][6:11, 2, 0], [130, 140, 150, 140, 130])
        np.testing.assert_allclose(z["anchors"][0, :3, 1:], [[70, 2], [60, 2], [60, 2]])


def test_cover_prunes_stationary_frames_and_never_spans_a_cut(tmp_path):
    take, plan, _ = case(tmp_path, 25)
    path = tmp_path / "cameras.json"
    record = read(path)
    record["frames"] = list(reversed([dict(r, shot_id=int(r["T"] >= 11)) for r in record["frames"][4:22]]))
    write(path, record)
    inbetween(take, plan, tmp_path / "cut")
    assert read(tmp_path / "cut/keys.json")["keys"] == [5, 10, 11, 22]
    write(plan, dict(read(plan), max_gap=4))
    inbetween(take, plan, tmp_path / "limited")
    assert max(np.diff(read(tmp_path / "limited/keys.json")["keys"])) <= 4


@pytest.mark.parametrize("window", ["cover", "adjacent"])
def test_turn_axes_and_post_move_settling(tmp_path, window):
    take, plan, poses = case(tmp_path)
    poses[4:, 1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    poses[8:, 2, 0, 3] = 0.5
    np.savez(tmp_path / "move.npz", matrices=poses, fps=[24, 1])
    write(plan, dict(read(plan), poses="move.npz", window=window))
    inbetween(take, plan, tmp_path / "out")
    record = read(tmp_path / "out/keys.json")
    assert {4, 5, 8, 9, 10, 11} <= set(record["keys"])
    assert {8, 9, 10, 11} <= set(record["recommended_direct_frames"])
    with np.load(tmp_path / "out/anchors.npz") as z:
        axes = z["anchors"][:, z["bones"] == 1]
        assert axes.shape[1] > 1 and not np.array_equal(axes[3], axes[4])


def test_variable_gap_coverage_adds_keys_for_even_linear_motion(tmp_path):
    take, plan, poses = case(tmp_path)
    poses[:, :, 0, 3] = np.arange(len(poses))[:, None] * 0.05
    np.savez(tmp_path / "slide.npz", matrices=poses, fps=[24, 1])
    write(plan, dict(read(plan), poses="slide.npz", reach_px=12))
    inbetween(take, plan, tmp_path / "flow")
    times = read(tmp_path / "flow/keys.json")["keys"]
    assert 2 < len(times) < 17
    assert all(min(abs(t - k) for k in times) <= 2 for t in range(1, 18))


@pytest.mark.parametrize("change", ["fps", "behind", "duplicate", "missing", "art", "keys", "accepted", "path"])
def test_invalid_projection_fails_without_publishing(tmp_path, change):
    take, plan, _ = case(tmp_path)
    path = tmp_path / "cameras.json"
    record = read(path)
    args = {}
    if change == "fps":
        record["fps"] = 12
    elif change == "behind":
        record["frames"][0]["matrix"][2][3] = -1
    elif change == "duplicate":
        record["frames"][2]["T"] = 1
    elif change == "missing":
        del record["frames"][2]
    elif change == "art":
        args["drawings"] = tmp_path
    elif change == "keys":
        write(plan, dict(read(plan), keys=[0, 4]))
    elif change == "accepted":
        write(plan, dict(read(plan), accepted=True))
    elif change == "path":
        write(plan, dict(read(plan), camera="../cameras.json"))
    write(path, record)
    with pytest.raises(ValueError):
        inbetween(take, plan, tmp_path / "out", **args)
    assert not (tmp_path / "out").exists()


def test_camera_schedule_is_checked_at_the_preflight_boundary(tmp_path, monkeypatch):
    from daedalus.preflight import preflight

    take, plan, _ = case(tmp_path)
    path = tmp_path / "cameras.json"
    config = read(path)
    config["frames"][4]["principal_px"] = [180, 70]
    write(path, config)
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("opened artwork"))
    inbetween(take, plan, tmp_path / "scheduled")
    filename = tmp_path / "scheduled/keys.json"
    sealed = read(filename)
    report = preflight(take, tmp_path / "checked", camera=path, keys=filename, strict_keys=True)
    risk = next(r for r in report["checks"] if r["check"] == "interpolation_risk")
    assert risk["status"] == "pass"
    assert risk["metrics"]["planned_keys"] == [t - 1 for t in sealed["keys"]]
    assert {3, 4, 5}.issubset(report["key_plan"]["recommended_direct_frames"])
    assert report["inputs"]["keys"]["sha256"] == digest(filename)
    assert report["inputs"]["anchors"]["sha256"] == sealed["sha256"]["anchors"]
    assert not report["key_plan"]["unkeyed_risk_frames"]
    assert not report["images_opened"] and not report["accepted"]
    write(path, dict(config, frames=config["frames"][:-1]))
    with pytest.raises(ValueError, match="every pose"):
        preflight(take, tmp_path / "partial", camera=path, keys=filename)
    config["frames"][1]["focal_px"] = 155
    write(path, config)
    with pytest.raises(ValueError, match="stale key plan: camera"):
        preflight(take, tmp_path / "stale", camera=path, keys=filename)


@pytest.mark.parametrize("change", ["skeleton", "tail", "add", "remove"])
def test_rebuilt_take_must_match_the_landmarks_used_to_seal_the_plan(tmp_path, change):
    from daedalus.preflight import preflight

    take, plan, _ = case(tmp_path)
    camera = tmp_path / "cameras.json"
    tail = [0.3, 0.15, 0.0]
    rig = dict(
        schema_version="daedalus-recast-rig/0.1",
        accepted=False,
        bones=[dict(name="Hand.L", head=[0.3, 0.1, 0], tail=tail)],
    )
    landmark = take / "recast.json"
    manifest = take / "manifest.json"

    def reseal_take():
        files = hashes(take)
        files.pop("manifest.json")
        write(manifest, dict(schema_version=MANIFEST, accepted=False, files=files))

    if change in ("remove", "tail"):
        write(landmark, rig)
        reseal_take()
    inbetween(take, plan, tmp_path / "curve")
    keys = tmp_path / "curve/keys.json"
    preflight(take, tmp_path / "valid", camera=camera, keys=keys)
    if change == "skeleton":
        sk = read(take / "skeleton.json")
        sk["rest"][2][0] += 0.1
        write(take / "skeleton.json", sk)
    elif change == "remove":
        landmark.unlink()
    else:
        tail[0] += 0.1
        write(landmark, rig)
    reseal_take()
    key = "skeleton" if change == "skeleton" else "rig"
    with pytest.raises(ValueError, match=f"stale key plan: {key}"):
        preflight(take, tmp_path / "invalid", camera=camera, keys=keys)
    assert not (tmp_path / "invalid").exists()
    inbetween(take, plan, tmp_path / "new")
    preflight(take, tmp_path / "updated", camera=camera, keys=tmp_path / "new/keys.json")


def test_adjacent_protects_head_and_takes_the_named_curve_limits(tmp_path):
    take, plan, poses = case(tmp_path, n=7)
    poses[:, 2, 0, 3] = [0, 0.04, 0.12, 0.08, 0.12, 0.08, 0]
    config = dict(read(plan), poses="move.npz", window="adjacent")
    write(plan, config)
    np.savez(tmp_path / "move.npz", matrices=poses, fps=[24, 1])
    inbetween(take, plan, tmp_path / "hand")
    record = read(tmp_path / "hand/keys.json")
    assert record["keys"] == [1, 7]
    assert record["limits"]["window"] == "adjacent" and record["limits"]["bend_px"] == 16
    poses[3, 1, 0, 3] = 0.10
    np.savez(tmp_path / "move.npz", matrices=poses, fps=[24, 1])
    inbetween(take, plan, tmp_path / "face")
    assert 4 in read(tmp_path / "face/keys.json")["keys"]
    write(plan, dict(config, window="other"))
    with pytest.raises(ValueError, match="window"):
        inbetween(take, plan, tmp_path / "rejected")


def test_each_adjacent_interval_respects_bend_after_a_reach_split(tmp_path):
    from daedalus.preflight import preflight

    take, plan, poses = case(tmp_path)
    poses[:, 2, 0, 3] = np.arange(len(poses)) * 0.20
    poses[3, 2, 1, 3] = -0.08
    poses[4, 2, 1, 3] = 0.08
    np.savez(tmp_path / "move.npz", matrices=poses, fps=[24, 1])
    write(plan, dict(read(plan), window="adjacent", reach_px=600, bend_px=10, poses="move.npz"))
    result = tmp_path / "projected"
    inbetween(take, plan, result)
    record = read(result / "keys.json")
    assert record["recommended_direct_frames"]
    with np.load(result / "anchors.npz") as data:
        xy = data["anchors"][:, :, :2]
    for a, b in zip(record["keys"][:-1], record["keys"][1:], strict=True):
        line = np.linspace(xy[a - 1], xy[b - 1], b - a + 1)
        assert np.linalg.norm(xy[a - 1 : b] - line, axis=-1).max() <= 10 + 1e-8
    audit = preflight(
        take,
        tmp_path / "audit",
        poses=tmp_path / "move.npz",
        camera=tmp_path / "cameras.json",
        keys=result / "keys.json",
        strict_keys=True,
    )
    assert not audit["key_plan"]["unkeyed_risk_frames"]
    inbetween(take, plan, tmp_path / "rerun")
    assert hashes(result) == hashes(tmp_path / "rerun")


@pytest.mark.parametrize(("reach", "bend"), [(5, 2), (9, 4), (3, 10), (20, 1)])
def test_adjacent_minimum_matches_exhaustive_search_in_short_window(reach, bend):
    from itertools import combinations

    from daedalus.inbetween.adjacent import shortest
    from daedalus.inbetween.projection import Limits

    x = np.array([0, 4, 9, 10, 10, 6, 1, 0, -1], float)
    y = np.array([0, 0, 0, 1, 3, 6, 7, 11, 12], float)
    n = len(x)
    anchors = np.stack((x, y, np.ones(n)), axis=1)[:, None]
    view = np.broadcast_to(np.eye(3), (n, 1, 3, 3))
    limits = Limits(20, reach, 20, bend, 25, "adjacent")
    path = shortest(anchors, view, np.zeros(1, bool), np.array([0]), limits)

    def valid(interior):
        times = [0, *interior, n - 1]
        for a, b in zip(times[:-1], times[1:], strict=True):
            sample = anchors[a : b + 1, 0, :2]
            displacement = np.linalg.norm(sample[:, None] - sample[[0, -1]], axis=-1)
            if (displacement.min(1) > reach).any():
                return False
            line = np.linspace(sample[0], sample[-1], len(sample))
            if (np.linalg.norm(sample - line, axis=-1) > bend + 1e-10).any():
                return False
        return True

    assert valid(path)
    assert not any(valid(xs) for k in range(len(path)) for xs in combinations(range(1, n - 1), k))


def test_drawing_poses_in_a_supplied_seal_must_be_checked(tmp_path):
    from daedalus.preflight import preflight

    take, plan, _ = case(tmp_path)
    inbetween(take, plan, tmp_path / "scheduled")
    filename = tmp_path / "scheduled/keys.json"
    camera = tmp_path / "cameras.json"
    drawn = take / "poses.npz"
    sealed = read(filename)
    sealed["sha256"]["drawing_poses"] = digest(drawn)
    write(filename, sealed)
    opts = dict(camera=camera, keys=filename)
    with pytest.raises(ValueError, match="--drawing-poses"):
        preflight(take, tmp_path / "missing", **opts)
    with pytest.raises(ValueError, match="stale key plan: drawing_poses"):
        preflight(take, tmp_path / "changed", drawing_poses=camera, **opts)
    valid = preflight(take, tmp_path / "checked", drawing_poses=drawn, **opts)
    assert valid["inputs"]["drawing_poses"]["sha256"] == digest(drawn)
