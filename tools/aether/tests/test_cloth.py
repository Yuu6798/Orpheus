"""Post-skin cloth is an explicit, indexed input to positions, blur and reuse."""

from dataclasses import replace

import numpy as np
import pytest

from aether import cli, contract, render
from aether.cloth import Cloth, MeshOffsets, samples
from aether.deform import deform
from aether.shutter import CharacterShutter


def case(path, *, baked=False, blur=None):
    base = path.parent
    data = contract.read(path)
    data["bake"]["feather_steps"] = 0
    n = 5
    np.savez(base / "take/poses.npz", matrices=np.tile(np.eye(4), (n, 3, 1, 1)), fps=[24, 1])
    rows = contract.read(base / "cameras.json")
    rows["frames"] = [dict(rows["frames"][0], T=k + 1, shot_id="all") for k in range(n)]
    contract.write(base / "cameras.json", rows)
    offsets = np.zeros((n, 1, 3))
    file = base / "take/fabric.npz"
    np.savez(file, ids=[0], offsets=offsets)
    if blur:
        data[blur] = dict(shutter_angle_deg=180)
    contract.write(path, data)
    design = contract.Design.load(path, "render")
    assert file not in design.files.values()
    static, track, _ = render.inputs(design)
    assert track.cloth is None
    if baked:
        data.pop("bake")
        np.savez(base / "samples.npz", **static)
        data["splats_static"] = "samples.npz"
    contract.write(path, dict(data, cloth="take/fabric.npz"))
    return file, offsets


@pytest.mark.parametrize(
    "baked,blur,redrawn", [(True, None, [3]), (False, "lens", [2, 3, 4]), (True, "motion_blur", [2, 3, 4])]
)
def test_only_exposed_frames_are_invalidated(character, tmp_path, baked, blur, redrawn, monkeypatch):
    file, offsets = case(character, baked=baked, blur=blur)
    initial = tmp_path / "initial"
    repeat = tmp_path / "repeat"
    whole = tmp_path / "whole"

    def build(path, old=None):
        return cli.dispatch("render", spec=character, target=path, reuse=old)

    assert not build(initial)["accepted"]
    offsets[2, 0] = (-0.01, 0.002, 0.012)
    np.savez(file, ids=[0], offsets=offsets)
    build(whole)
    assert contract.verify(whole, character)["technical_pass"]
    calls = []
    scene = render._scene

    def count(data, static, motion, camera, *args, **kwargs):
        calls.append(camera.T)
        return scene(data, static, motion, camera, *args, **kwargs)

    monkeypatch.setattr(render, "_scene", count)
    assert build(repeat, initial)["reused"] == 5 - len(redrawn)
    assert calls == redrawn
    assert contract.hashes(repeat) == contract.hashes(whole)
    for layer in ("frames_beauty", "frames_depth"):
        assert (initial / layer / "0003.png").read_bytes() != (repeat / layer / "0003.png").read_bytes()
    snapshot = tmp_path / "inputs"
    snapshot.mkdir()
    design = contract.Design.load(character, "render")
    fresh = design.copy(snapshot, "render")
    assert fresh.inputs() == design.inputs()
    assert {"take/model.npz", "take/fabric.npz"} <= fresh.files.keys()


def test_surface_derivatives_and_both_shutter_samples(character):
    file, offsets = case(character)
    offsets[1, 0, 2] = 0.01
    offsets[3, 0, 2] = -0.014
    np.savez(file, ids=[0], offsets=offsets)
    static, track, shots = render.inputs(contract.Design.load(character, "render"))
    curves = CharacterShutter(dict(motion_blur=dict(shutter_angle_deg=90)), static, track, shots)
    pair = curves.at(3)
    for f, position in ((1, pair.previous), (3, pair.following)):
        surface = deform(static, *track.at(f + 1))
        plain = surface.cov.copy()
        surface = deform(static, *track.at(f + 1), cloth=(track.cloth, f + 1))
        assert surface.collapsed == 0
        wanted = static["mu"] + static["barycentric"][:, 0, None] * offsets[f]
        np.testing.assert_allclose(position, wanted, atol=1e-14)
        np.testing.assert_array_equal(position, surface.mu)
        # Moving vertex 0 changes the x slope on the lower triangle,
        # the y slope on the upper triangle. Both share the diagonal.
        for face, du, dv in ((0, 1, 0), (1, 0, 1)):
            seen = static["face"] == face
            assert np.any(seen)
            slope = -offsets[f, 0, 2] / 0.02
            np.testing.assert_allclose(surface.d_u[seen, 2], du * slope, atol=1e-14)
            np.testing.assert_allclose(surface.d_v[seen, 2], dv * slope, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(surface.cov) > 0)
        assert not np.array_equal(plain, surface.cov)
    cut = shots[:3] + [replace(c, shot_id="next") for c in shots[3:]]
    assert CharacterShutter(dict(motion_blur=dict(shutter_angle_deg=180)), static, track, cut).at(3) is None


def test_mesh_normals_include_shared_neighbours_and_stop_at_cut():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    offsets = np.array([[[0.0, 0.0, z]] for z in [0.0, 1.0, 10.0]])
    cloth = MeshOffsets(dict(ids=np.array([0]), offsets=offsets), 4, faces, 3)
    cloth.place(points, 1.0, (0, 1), normals)
    wanted = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(normals, wanted / np.linalg.norm(wanted, axis=1, keepdims=True))
    assert points[0, 2] == 1
    assert samples(offsets, 1.25, (0, 1))[0, 2] == 1.25
    assert samples(offsets, 1.25, (1, 1))[0, 2] == 1
    assert samples(offsets, 0.75, (1, 2))[0, 2] == -1.25
    subset = np.zeros((2, 3))
    cloth.move(subset, np.array([1, 0]), 0.25)
    np.testing.assert_array_equal(subset, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.25]])


def test_wrong_binding_paths_and_offsets_fail_closed(character):
    file, offsets = case(character)
    design = contract.Design.load(character, "render")
    static, track, _ = render.inputs(design)
    model = contract.load_npz(design.files["take/model.npz"])
    for name in ("take/poses.npz", "../pose.npz", "take/model.npz", None):
        contract.write(character, dict(design.data, cloth=name))
        with pytest.raises(ValueError):
            contract.Design.load(character, "render")
    for ids, values in (
        ([0.0, 1.0], offsets),
        ([0, 0], np.tile(offsets, (1, 2, 1))),
        ([-1], offsets),
        ([4], offsets),
        ([0], offsets[:-1]),
        ([0], offsets + np.nan),
    ):
        np.savez(file, ids=ids, offsets=values)
        with pytest.raises(ValueError):
            render.inputs(design)
    table = dict(ids=[0], offsets=offsets)
    broken = dict(model, vertices=model["vertices"] + 0.001)
    with pytest.raises(ValueError, match="same mesh"):
        Cloth.from_arrays(broken, static, table, frames=len(track.poses))
    with pytest.raises(ValueError, match="feather"):
        Cloth.from_arrays(model, dict(static, feather=np.ones(len(static["mu"]))), table, frames=len(track.poses))
