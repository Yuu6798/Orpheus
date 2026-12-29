"""Small, synthetic key pairs exercise the actual CLI, PNG codec and spawned workers."""

import json
import os

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract, workers

numba = pytest.importorskip("numba")


def example(folder):
    times = [3, 5, 7, 8]
    samples = []
    points = []
    for f in range(3, 9):
        x = 43 + 7 * (f - 3)
        y = 41 if f % 2 == 0 else 60
        points.append([[x + dx, y + dy, 2.0] for dx in (-5, 5) for dy in (-5, 5)])
        if f not in times:
            continue
        rgb = np.zeros((79, 101, 3), np.uint8)
        z = np.zeros(rgb.shape[:2], np.uint16)
        rgb[y - 8 : y + 8, x - 8 : x + 8] = [100, 120, 240]
        z[y - 8 : y + 8, x - 8 : x + 8] = 32768
        row = dict(T=f, file=f"{f}.png", depth=f"{f}z.png")
        for name, pixels in ((row["file"], rgb), (row["depth"], z)):
            Image.fromarray(pixels).save(folder / name)
        samples.append(row)
    np.savez(folder / "points.npz", anchors=points)
    contract.write(
        folder / "keys.json",
        dict(
            schema_version="aether-render/0.1",
            resolution=[101, 79],
            fps=24,
            depth_range_m=[1, 3],
            accepted=False,
            samples=samples,
        ),
    )
    spec = folder / "flow.json"
    contract.write(
        spec, dict(schema_version="aether-keyflow/0.1", render="keys.json", keys=times, anchors="points.npz")
    )
    return spec


def run(spec, target, jobs):
    return cli.main(["keyflow", str(spec), str(target), "--jobs", str(jobs)])


def test_all_files_match_across_workers(tmp_path, monkeypatch, capsys):
    spec = example(tmp_path)
    serial, spawned = tmp_path / "s", tmp_path / "p"
    monkeypatch.setattr(workers, "available_memory", lambda: 4 * 1024**3)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "9")
    original_threads = numba.get_num_threads()
    assert run(spec, serial, 1) == 0
    assert run(spec, spawned, 2) == 0
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["workers"] for r in results] == [1, 2]
    assert os.environ["OPENBLAS_NUM_THREADS"] == "9"
    assert numba.get_num_threads() == original_threads
    assert contract.hashes(serial) == contract.hashes(spawned)
    manifest = contract.read(serial / "manifest.json")
    assert manifest["accepted"] is False
    assert manifest["files"] == {k: v for k, v in contract.hashes(serial).items() if k != "manifest.json"}
    frames = contract.read(serial / "frames.json")
    assert [r["T"] for r in frames["frames"]] == list(range(3, 9))
    for f in (3, 5, 7, 8):
        assert (serial / f"frames_beauty/{f:04}.png").read_bytes() == (tmp_path / f"{f}.png").read_bytes()
        assert (serial / f"frames_depth/{f:04}.png").read_bytes() == (tmp_path / f"{f}z.png").read_bytes()
    with Image.open(serial / "frames_beauty/0006.png") as image:
        rgb = np.array(image)
    with Image.open(serial / "frames_depth/0006.png") as image:
        z = np.array(image)
    assert np.all(rgb[33:49, 56:72] == [100, 120, 240])
    assert np.count_nonzero(z) == np.count_nonzero(rgb[:, :, 2]) == 16 * 16
    assert np.all(z[33:49, 56:72] == 32768)


def test_nearer_endpoint_wins_and_cracks_use_a_snapshot():
    from aether.laplace.keyflow import between

    rgb = np.zeros((9, 9, 3), np.uint8)
    depth = np.full((9, 9), 30000, np.uint16)
    depth[4, 4] = 0
    rgb[:] = [245, 32, 16]
    points = np.broadcast_to(np.array([4, 4, 1.0]), (3, 1, 3))
    image, z = next(between((rgb, depth), (255 - rgb, depth // 2), points, (0.1, 2.1), np.zeros(3)))
    assert np.all(image == rgb)
    assert np.all(z == 30000)


@pytest.mark.parametrize("fault", ["bad depth", "key order", "missing key", "nonfinite", "escape", "bad hash"])
def test_invalid_input_never_publishes(tmp_path, fault):
    spec = example(tmp_path)
    data = contract.read(spec)
    if fault == "bad depth":
        Image.new("L", (101, 79)).save(tmp_path / "7z.png")
    elif fault == "key order":
        data["keys"] = [5, 3]
    elif fault == "missing key":
        data["keys"] = [3, 4, 8]
    elif fault == "escape":
        data["anchors"] = "../points.npz"
    elif fault == "bad hash":
        record = contract.read(tmp_path / "keys.json")
        record["samples"][0]["sha256"] = "0" * 64
        contract.write(tmp_path / "keys.json", record)
    else:
        np.savez(tmp_path / "points.npz", anchors=np.full((6, 1, 3), np.nan))
    contract.write(spec, data)
    assert run(spec, tmp_path / "out", 1) == 2
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob("*.aether-tmp"))


def _environment(_):
    return [os.getenv(k) for k in workers.VARIABLES]


def test_worker_budget_thread_limits_and_readonly_mapping(tmp_path, monkeypatch):
    monkeypatch.setattr(workers, "available_memory", lambda: 5000)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8)
    assert workers.worker_count(8, 7, 1000) == 3
    assert workers.worker_count(4, 2, 1000) == 2
    with pytest.raises(ValueError, match="jobs"):
        workers.worker_count(0, 7, 100)
    mapped = workers.reopen(workers.mapped(tmp_path, {"a": np.arange(4)}))
    assert not mapped["a"].flags.writeable
    monkeypatch.setenv("MKL_NUM_THREADS", "8")
    with workers.pool(2, None) as pool:
        assert list(pool.map(_environment, (1, 2))) == [["1"] * 6] * 2
    assert os.environ["MKL_NUM_THREADS"] == "8"


def test_interval_relay_matches_clean_after_local_edits(tmp_path, monkeypatch, capsys):
    from aether import keyframes

    spec = example(tmp_path)
    first = tmp_path / "first"
    assert run(spec, first, 1) == 0
    capsys.readouterr()
    computed = []
    original = keyframes.between

    def count(*args, **kwargs):
        computed.append(len(args[2]))
        yield from original(*args, **kwargs)

    monkeypatch.setattr(keyframes, "between", count)

    def replay(name, previous, hits):
        computed.clear()
        output = tmp_path / name
        assert cli.main(["keyflow", str(spec), str(output), "--reuse", str(previous), "--jobs", "1"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["reused_intervals"] == hits
        assert result["computed_intervals"] == 3 - hits
        assert len(computed) == 3 - hits
        clean = tmp_path / (name + "-clean")
        assert run(spec, clean, 1) == 0
        capsys.readouterr()
        assert contract.hashes(output) == contract.hashes(clean)
        return output

    same = replay("same", first, 3)
    with np.load(tmp_path / "points.npz") as a:
        points = a["anchors"]
    points[1, 0, 0] += 3
    np.savez(tmp_path / "points.npz", anchors=points)
    moved = replay("curved", same, 2)
    points[2, 0, 1] += 1
    np.savez(tmp_path / "points.npz", anchors=points)
    moved = replay("endpoint", moved, 1)
    for source in ("5z.png", "5.png"):
        with Image.open(tmp_path / source) as image:
            pixels = np.array(image)
        pixels[60, 57] += 1
        Image.fromarray(pixels).save(tmp_path / source)
        moved = replay("edit-" + source[:-4], moved, 1)


@pytest.mark.parametrize("name", ["keyflow.json", "frames_depth/0004.png", "frames_beauty/0006.png"])
def test_reuse_checks_both_passes_and_never_publishes_a_partial_cut(tmp_path, capsys, name):
    spec = example(tmp_path)
    previous = tmp_path / "first"
    assert run(spec, previous, 1) == 0
    capsys.readouterr()
    file = previous / name
    file.write_bytes(file.read_bytes() + b"x")
    target = tmp_path / "retry"
    assert cli.main(["keyflow", str(spec), str(target), "--reuse", str(previous)]) != 0
    assert not target.exists()


def test_interval_hash_covers_background_and_engine(tmp_path, monkeypatch):
    from aether.keyframes import interpolate

    spec = example(tmp_path)
    ref = tmp_path / "ref"
    interpolate(spec, ref)
    settings = contract.read(spec)
    contract.write(spec, dict(settings, background_rgb=[127, 1, 2]))
    assert interpolate(spec, tmp_path / "plate", reuse=ref)["reused_intervals"] == 0
    contract.write(spec, settings)
    monkeypatch.setattr(contract, "engine", lambda: {"new": "code"})
    assert interpolate(spec, tmp_path / "engine", reuse=ref)["reused_intervals"] == 0
    with pytest.raises(ValueError, match="outside reference"):
        interpolate(spec, ref / "nested", reuse=ref)


def test_pruned_search_matches_exhaustive_neighbours():
    from aether.laplace.keyflow import bind

    # A dense cluster, empty bins, ties and anchors outside both boundaries.
    i = np.arange(87)
    points = np.column_stack((37 + i % 8, 28 + i // 8, 1.75 + (i % 5) / 20))
    outside = [[-8, 16, 2], [122, 8, 2], [30, -3, 2], [50, 94, 2]] * 2
    points = np.vstack((points, outside))
    z = np.full((82, 106), 32768, np.uint16)
    ids, weights = bind(z, points, 3.0, 2 / 65535, 300.0)
    for y in range(0, len(z), 3):
        for x in range(0, z.shape[1], 5):
            dx, dy, dz = (points - [x + 0.5, y + 0.5, 3 - 65536 / 65535]).T
            squared = dx**2 + dy**2 + (dz * 300) ** 2
            nearest = np.sort(squared)[:4]
            assert len(set(ids[y, x])) == 4
            np.testing.assert_array_equal(squared[ids[y, x]], nearest)
            expected = 1 / (nearest + 1)
            np.testing.assert_allclose(weights[y, x], expected / expected.sum(), atol=0, rtol=1e-14)


@pytest.mark.parametrize("x,y", [(0, 0), (9, 7), (30, 27), (50, 50)])
def test_cropped_level_sets_retain_the_full_depth_band(x, y):
    from aether.laplace.outlines import _pack, _region

    rgba = np.zeros((35, 40, 4), np.uint8)
    rgba[y : y + 8, x : x + 10] = [230, 120, 40, 255]
    rgba[y : y + 8, x : x + 10 : 3, :3] = 10
    z = rgba[:, :, 3].astype(np.uint16) * 201
    before, depth = rgba.copy(), z.copy()
    full, target = _region(rgba, z, 64)
    crop, actual = _pack((rgba, z), 64)
    assert np.array_equal(target, actual)
    assert np.array_equal(crop[target > 0], full[target > 0])
    assert np.array_equal(rgba, before) and np.array_equal(z, depth)


def test_shared_key_rebinds_when_camera_scale_changes():
    from aether.laplace.keyflow import Endpoint, bind

    z = np.full((3, 5), 32768, np.uint16)
    points = np.array([[2, 2, 1.99], [0, 0, 2.0], [1, 1, 2.1], [3, 1, 2.5], [1, 3, 2.001]])
    key = Endpoint()
    field = key.field(z, points, 3, 2 / 65535, 20.0)
    assert key.field(z, points, 3, 2 / 65535, 20.0) is field
    changed = key.field(z, points, 3, 2 / 65535, 250.0)
    assert not np.array_equal(changed[1], field[1])
    expected = bind(z, points, 3, 2 / 65535, 250.0)
    for a, b in zip(changed, expected, strict=True):
        assert np.array_equal(a, b)


def test_shared_keys_never_bridge_a_cache_hit(tmp_path, monkeypatch):
    from aether.keyframes import interpolate
    from aether.laplace import keyflow, outlines

    times = list(range(1, 66, 2))
    samples = []
    for i in times:
        rgb = np.zeros((19, 23, 3), np.uint8)
        z = np.zeros((19, 23), np.uint16)
        x = i % 13
        z[3:10, x : x + 8] = 30000 + i
        rgb[z > 0] = (30 + i, i, 184)
        row = dict(T=i, file=f"c{i}.png", depth=f"d{i}.png")
        for k, array in (("file", rgb), ("depth", z)):
            Image.fromarray(array).save(tmp_path / row[k])
        samples.append(row)
    contract.write(
        tmp_path / "images.json",
        dict(
            schema_version="aether-render/0.1",
            resolution=[23, 19],
            fps=24,
            depth_range_m=[1, 3],
            accepted=False,
            samples=samples,
        ),
    )
    spec = tmp_path / "flow.json"
    contract.write(
        spec,
        dict(schema_version="aether-keyflow/0.1", render="images.json", keys=times, anchors="path.npz", sharp=True),
    )
    anchors = np.array([[[i % 13, 5, 2.1]] for i in range(1, 66)])
    np.savez(tmp_path / "path.npz", anchors=anchors)
    calls = []
    packs = []
    original, pack = keyflow.bind, outlines._pack

    def counting(*args):
        calls.append(args[0].max())
        return original(*args)

    def packing(*args):
        packs.append(args[0][1].max())
        return pack(*args)

    monkeypatch.setattr(keyflow, "bind", counting)
    monkeypatch.setattr(outlines, "_pack", packing)
    monkeypatch.setattr(workers, "available_memory", lambda: 4 * 1024**3)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    fresh = tmp_path / "fresh"
    assert interpolate(spec, fresh)["computed_intervals"] == 32
    # Eight batches with five keys each, instead of two visits per interval.
    assert calls == packs and len(calls) == 40
    calls.clear()
    packs.clear()
    anchors[[1, 5], :, 0] += 2
    np.savez(tmp_path / "path.npz", anchors=anchors)
    revised = tmp_path / "revised"
    assert interpolate(spec, revised, reuse=fresh)["reused_intervals"] == 30
    assert calls == packs == [30001, 30003, 30005, 30007]
    assert interpolate(spec, tmp_path / "full", jobs=2)["workers"] == 2
    assert contract.hashes(revised) == contract.hashes(tmp_path / "full")
