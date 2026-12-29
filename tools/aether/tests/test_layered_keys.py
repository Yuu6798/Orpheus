"""Sparse passes, depth crossings and subpixel ink, entirely synthetic."""

import json
import os

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract, keypasses, workers


def _spec(character):
    root = character.parent
    cameras = contract.read(root / "cameras.json")
    cameras["frames"] = [dict(cameras["frames"][0], T=i) for i in range(1, 10)]
    contract.write(root / "cameras.json", cameras)
    poses = np.tile(np.eye(4), (9, 3, 1, 1))
    poses[:, 0, 1, 3] = np.arange(9) * 0.0003
    np.savez(root / "drive.npz", matrices=poses, fps=[24, 1])
    path = root / "curve"
    path.mkdir()
    points = np.tile([[6.0, 18.0, 0.1], [18.0, 6.0, 0.1]], (9, 1, 1))
    points[:, 0, 1] -= np.arange(9) * 0.18
    np.savez(path / "anchors.npz", anchors=points, bones=[0, 1])
    plan = dict(
        schema_version=keypasses.SCHEMA,
        images_opened=0,
        accepted=False,
        fps=24,
        resolution=[24, 24],
        keys=[1, 3, 6, 9],
        anchors="anchors.npz",
        sha256=dict(
            camera=contract.digest(root / "cameras.json"),
            poses=contract.digest(root / "drive.npz"),
            anchors=contract.digest(path / "anchors.npz"),
        ),
    )
    contract.write(path / "keys.json", plan)
    data = contract.read(character)
    data["poses"] = "drive.npz"
    data["key_layers"] = {"back": [], "front": ["strand"]}
    data["key_plan"] = "curve/keys.json"
    contract.write(character, data)
    return data


def _render(spec, target, *args):
    return cli.main(["render", str(spec), str(target), *args])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_share_projection_for_exact_keys_and_verified_passes(character, tmp_path, capsys, monkeypatch, backend):
    if backend == "numba":
        pytest.importorskip("numba")
    monkeypatch.setattr(workers, "available_memory", lambda: 5 * 1024**3)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    data = _spec(character)
    args = ["--backend", backend]
    key = tmp_path / "keys"
    assert _render(character, key, *args) == 0
    assert contract.verify(key, character)["technical_pass"]
    assert not (key / "finish.json").exists()
    assert contract.read(key / "frames.json")["missing"] == [2, 4, 5, 7, 8]
    report = contract.read(key / "render.json")
    assert [r["T"] for r in report["samples"]] == [1, 3, 6, 9]
    assert report["key_layers"][2]["count"] == report["character_splats"]
    assert report["key_layers"][2]["bones"] == [0, 1]
    capsys.readouterr()
    parallel = tmp_path / "parallel"
    assert _render(character, parallel, *args, "--jobs", "2") == 0
    assert json.loads(capsys.readouterr().out)["workers"] == 2
    assert contract.hashes(key) == contract.hashes(parallel)
    previous = tmp_path / "prior"
    assert _render(character, previous, *args, "--reuse", str(key)) == 0
    assert json.loads(capsys.readouterr().out)["reused"] == 4
    assert contract.hashes(key) == contract.hashes(previous)
    data.pop("key_layers")
    data.pop("key_plan")
    contract.write(character, data)
    full = tmp_path / "full"
    assert _render(character, full, *args) == 0
    for row in report["samples"]:
        for field in ("file", "depth"):
            assert contract.digest(key / row[field]) == contract.digest(full / row[field])
        for item in row["layers"]:
            with Image.open(key / item["file"]) as image, Image.open(key / item["depth"]) as depth:
                assert image.mode == "RGBA" and depth.mode == "I;16"
                if item["name"] == "body":
                    assert not np.asarray(image).any() and not np.asarray(depth).any()
                else:
                    assert np.asarray(image)[:, :, 3].any() and np.asarray(depth).any()


def test_key_plan_rejects_stale_poses_before_any_drawing(character, tmp_path, monkeypatch):
    _spec(character)
    path = tmp_path / "curve/keys.json"
    plan = contract.read(path)
    plan["sha256"]["poses"] = "0" * 64
    contract.write(path, plan)
    monkeypatch.setattr(keypasses, "draw_layers", lambda *args: pytest.fail("drew a frame"))
    assert _render(character, tmp_path / "stale") != 0
    assert not (tmp_path / "stale").exists()


@pytest.mark.parametrize("change", ["skeleton", "tail", "add", "remove"])
def test_render_checks_projected_landmarks_even_with_the_same_poses(character, tmp_path, change, monkeypatch):
    _spec(character)
    path = tmp_path / "curve/keys.json"
    plan = contract.read(path)
    skeleton = tmp_path / "take/skeleton.json"
    rig = tmp_path / "take/recast.json"
    contract.write(skeleton, dict(rest=[[0, 0, 0]]))
    plan["sha256"]["skeleton"] = contract.digest(skeleton)
    if change in ("tail", "remove"):
        contract.write(rig, dict(bones=[dict(tail=[0, 1, 0])]))
        plan["sha256"]["rig"] = contract.digest(rig)
    contract.write(path, plan)
    assert _render(character, tmp_path / "valid") == 0
    assert contract.verify(tmp_path / "valid", character)["technical_pass"]
    if change == "skeleton":
        contract.write(skeleton, dict(rest=[[0.1, 0, 0]]))
    elif change == "remove":
        rig.unlink()
    else:
        contract.write(rig, dict(bones=[dict(tail=[0.1, 1, 0])]))
    monkeypatch.setattr(keypasses, "draw_layers", lambda *args: pytest.fail("drew a stale frame"))
    assert _render(character, tmp_path / "stale") != 0
    assert not (tmp_path / "stale").exists()


@pytest.mark.parametrize("sharp", [False, True])
def test_back_motion_does_not_drag_stationary_scenery(character, tmp_path, sharp):
    pytest.importorskip("numba")
    from aether.keyframes import interpolate

    data = _spec(character)
    # Identical endpoints. Only the intermediate actor moves. The stage
    # sits behind it, so changing actor pass must not move a single pixel.
    folder = tmp_path / "curve"
    plan = contract.read(folder / "keys.json")
    points = np.tile([[6.0, 18.0, 0.1], [18.0, 6.0, 0.1]], (9, 1, 1))
    points[1, :, 0] -= 7.0
    np.savez(folder / "anchors.npz", anchors=points, bones=[0, 1])
    np.savez(tmp_path / "drive.npz", matrices=np.tile(np.eye(4), (9, 3, 1, 1)), fps=[24, 1])
    plan["sha256"].update(
        anchors=contract.digest(folder / "anchors.npz"), poses=contract.digest(tmp_path / "drive.npz")
    )
    contract.write(folder / "keys.json", plan)
    spec = tmp_path / "flow.json"
    for layer in ("front", "back"):
        data["key_layers"] = dict(back=[], front=[])
        data["key_layers"][layer].append("strand")
        contract.write(character, data)
        key = tmp_path / layer
        assert _render(character, key) == 0
        assert contract.verify(key, character)["technical_pass"]
        config = dict(
            schema_version="aether-keyflow/0.1",
            render=f"{layer}/render.json",
            key_plan="curve/keys.json",
            sharp=sharp,
        )
        contract.write(spec, config)
        movie = tmp_path / (layer + "-movie")
        assert interpolate(spec, movie)["frames"] == 9
        assert contract.digest(movie / "frames_beauty/0001.png") != contract.digest(
            movie / "frames_beauty/0002.png"
        )
    for stream in ("frames_beauty", "frames_depth"):
        with (
            Image.open(tmp_path / "front-movie" / stream / "0002.png") as control,
            Image.open(tmp_path / "back-movie" / stream / "0002.png") as actual,
        ):
            np.testing.assert_array_equal(actual, control)


def test_disjoint_partition():
    static = dict(part_names=np.array(["a", "b", "c"]), part=np.array([2, 1, 0, 2]))
    assert keypasses.membership(dict(back=["a"], front=["b"]), static).tolist() == [1, 2, 0, 1]
    for config in (dict(back=["a"], front=["a"]), dict(back=["x"], front=[]), dict(back=[], front=[], body=["c"])):
        with pytest.raises(ValueError):
            keypasses.membership(config, static)


@pytest.mark.parametrize("separate", [False, True])
def test_interval_warp_checks_plan_membership_and_pass_bytes(character, tmp_path, monkeypatch, separate):
    pytest.importorskip("numba")
    from aether.keyframes import interpolate

    monkeypatch.setattr(workers, "available_memory", lambda: 5 * 1024**3)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    data = _spec(character)
    if separate:
        data["key_layers"] = dict(back=["strand"], front=[])
        contract.write(character, data)
    key = tmp_path / "keys"
    assert _render(character, key) == 0
    if separate:
        prior = tmp_path / "replay"
        assert _render(character, prior, "--reuse", str(key)) == 0
        assert contract.hashes(prior) == contract.hashes(key)
    spec = tmp_path / "flow.json"
    config = dict(
        schema_version="aether-keyflow/0.1", render="keys/render.json", key_plan="curve/keys.json", sharp=True
    )
    contract.write(spec, config)
    solo = tmp_path / "solo"
    assert interpolate(spec, solo)["frames"] == 9
    report = contract.read(key / "render.json")
    for row in report["samples"]:
        for field in ("file", "depth"):
            assert contract.digest(key / row[field]) == contract.digest(solo / row[field])
    assert interpolate(spec, tmp_path / "dual", jobs=2)["workers"] == 2
    assert contract.hashes(solo) == contract.hashes(tmp_path / "dual")
    assert interpolate(spec, tmp_path / "hit", reuse=solo)["reused_intervals"] == 3
    assert contract.hashes(solo) == contract.hashes(tmp_path / "hit")
    contract.write(spec, dict(config, sharp=False))
    assert interpolate(spec, tmp_path / "plain", reuse=solo)["reused_intervals"] == 0
    row = report["samples"][1]
    if separate:
        item = row.pop("scene")
        contract.write(key / "render.json", report)
        with pytest.raises(ValueError, match="mixed scenery"):
            interpolate(spec, tmp_path / "legacy")
        row["scene"] = item
        contract.write(key / "render.json", report)
        wrong = dict(row, scene=dict(item, file="keys_body/0003.png"))
        with pytest.raises(ValueError, match="layer path"):
            list(keypasses.saved_paths(wrong, 3))
    else:
        item = row["layers"][2]
    path = key / item["file"]
    with Image.open(path) as im:
        pixels = np.array(im)
    pixels[12, 12, :3] = [120, 20, 130]
    Image.fromarray(pixels).save(path)
    with pytest.raises(ValueError, match="key hash mismatch"):
        interpolate(spec, tmp_path / "corrupt", reuse=solo)
    item["sha256"] = contract.digest(path)
    contract.write(key / "render.json", report)
    contract.write(spec, config)
    result = interpolate(spec, tmp_path / "changed", reuse=solo)
    assert result["reused_intervals"] == 1
    assert result["computed_intervals"] == 2
    np.savez(tmp_path / "curve/anchors.npz", anchors=np.ones((9, 2, 3)))
    with pytest.raises(ValueError, match="stale key plan"):
        interpolate(spec, tmp_path / "wrong")


def test_visible_surface_is_selected_per_pixel_and_alpha_blended():
    pytest.importorskip("numba")
    from aether.laplace.outlines import composite

    def surface(color, depths):
        return iter([(np.tile(np.array(color, np.uint8), (1, 4, 1)), np.array([depths], np.uint16))])

    streams = [
        surface([0, 0, 255, 255], [20, 20, 0, 0]),
        surface([255, 0, 0, 255], [10, 30, 0, 0]),
        surface([0, 255, 0, 128], [12, 30, 20, 0]),
    ]
    rgb, z = next(composite(streams, [50, 50, 50], (1, 4)))
    assert z.tolist() == [[20, 30, 20, 0]]
    assert rgb.tolist() == [[[0, 0, 255], [127, 128, 0], [25, 153, 25], [50, 50, 50]]]


def test_empty_pass_ignores_explicit_motion_labels():
    pytest.importorskip("numba")
    from aether.keyframes import _indices

    groups = [dict(name=n, count=int(n == "body"), bones=[]) for n in keypasses.NAMES]
    assert _indices({"key_layers": groups}, {"layers": np.arange(3)}, 3) == ((), (1,), ())


def test_scene_depth_and_transparency_without_skeleton_motion():
    pytest.importorskip("numba")
    from aether.laplace.outlines import composite, scenery

    def strip(color, depths):
        return np.tile(np.array(color, np.uint8), (1, 4, 1)), np.array([depths], np.uint16)

    a = strip([255, 0, 0, 255], [30, 0, 0, 10])
    b = strip([0, 0, 255, 255], [50, 20, 0, 10])
    color, depth = next(scenery(a, b, 2))
    assert depth.tolist() == [[40, 20, 0, 10]]
    assert color.tolist() == [[[128, 0, 128, 255], [0, 0, 255, 128], [0, 0, 0, 0], [128, 0, 128, 255]]]
    actor = strip([0, 255, 0, 255], [30, 0, 10, 10])
    empty = strip([0, 0, 0, 0], [0] * 4)
    rgb, z = next(composite([[(color, depth)], [actor], [empty], [empty]], [0, 0, 0], (1, 4)))
    assert z.tolist() == [[40, 20, 10, 10]]
    assert rgb.tolist() == [[[128, 0, 128], [0, 0, 128], [0, 255, 0], [0, 255, 0]]]


def test_curved_line_retains_width_in_empty_space():
    pytest.importorskip("numba")
    from aether.laplace.outlines import sharpened

    rgb = np.full((16, 32, 3), 230, np.uint8)
    rgb[3:13, 9] = 10
    z = np.zeros((16, 32), np.uint16)
    z[2:14, 4:15] = 32000
    points = np.array([[[9.0, 8.0, 1.0]], [[13.0, 8.0, 1.0]], [[9.0, 8.0, 1.0]]])
    frame, depth = next(sharpened((rgb, z), (rgb, z), points, (0.0, 2.0), [230] * 3, 64))
    assert np.flatnonzero(frame[8, :, 0] < 64).tolist() == [13]
    assert np.flatnonzero(depth[8]).tolist() == list(range(8, 19))


def test_all_three_groups_in_one_scene(character, tmp_path):
    pytest.importorskip("numba")
    from aether.keyframes import interpolate

    data = _spec(character)
    path = tmp_path / "take/model.npz"
    mesh = contract.load_npz(path)
    for k in (
        "vertices",
        "normals",
        "tangent",
        "uv",
        "line_width",
        "joints",
        "weights",
        "aU",
        "aV",
        "gradient_extra",
        "gradient_range",
    ):
        mesh[k] = np.concatenate([mesh[k]] * 3)
    mesh["faces"] = np.concatenate([mesh["faces"] + 4 * i for i in range(3)])
    mesh["gradient_range"][:, 0] = np.arange(12)
    mesh["vertices"][:, 2] = np.repeat([-0.012, 0, 0.012], 4)
    mesh["part"] = np.repeat(np.arange(3, dtype=np.int32), 4)
    mesh["part_names"] = np.array(["cloth", "core", "strand"])
    mesh["materials"] = np.repeat(["paint"], 3)
    mesh["joints"][:, 0] = mesh["part"]
    mesh["weights"][:] = [4095, 0, 0, 0]
    np.savez(path, **mesh)
    data["key_layers"] = dict(back=["cloth"], front=["strand"])
    data["bake"]["density_per_cm2"] = {k: 1 for k in mesh["part_names"].tolist()}
    contract.write(character, data)
    folder = tmp_path / "curve"
    plan = contract.read(folder / "keys.json")
    anchors = np.tile([[12.0, 12.0, 0.112], [12.0, 12.0, 0.10], [12.0, 12.0, 0.088]], (9, 1, 1))
    np.savez(folder / "anchors.npz", anchors=anchors)
    plan["sha256"].update(model=contract.digest(path), anchors=contract.digest(folder / "anchors.npz"))
    contract.write(folder / "keys.json", plan)
    root = tmp_path / "keys"
    assert _render(character, root) == 0
    report = contract.read(root / "render.json")
    assert [g["bones"] for g in report["key_layers"]] == [[0], [1], [2]]
    assert sum(g["count"] for g in report["key_layers"]) == report["character_splats"]
    assert all(g["count"] > 0 for g in report["key_layers"])
    layers = report["samples"][0]["layers"]
    depths = []
    for row in layers:
        with Image.open(root / row["depth"]) as im:
            depths.append(int(np.asarray(im).max()))
    assert 0 < depths[0] < depths[1] < depths[2]
    spec = tmp_path / "flow.json"
    contract.write(
        spec, dict(schema_version="aether-keyflow/0.1", render="keys/render.json", key_plan="curve/keys.json")
    )
    assert interpolate(spec, tmp_path / "movie")["frames"] == 9
    with Image.open(tmp_path / "movie/frames_depth/0002.png") as im:
        assert np.asarray(im).max() == depths[2]
    plan["sha256"]["model"] = "e" * 64
    contract.write(folder / "keys.json", plan)
    assert _render(character, tmp_path / "stale") != 0


def test_one_surface_uses_camera_scale_but_never_blends_across_passes():
    pytest.importorskip("numba")
    from aether.laplace.outlines import _metric

    anchors = np.tile([0.0, 0.0, 2.0], (3, 2, 1))
    assert _metric(anchors, (200.0, 200.0)) == (100.0, 0.02)
    assert _metric(anchors, (1000.0, 1000.0)) == (500.0, 0.005)
    assert _metric(anchors, (40.0, 40.0)) == (20.0, 0.025)
    assert _metric(anchors, (None, None)) == (300.0, 0.005)
