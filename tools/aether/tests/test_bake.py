import numpy as np
import pytest
from PIL import Image

from aether import cli, contract
from aether.bake import _samples, bilinear, grid, sample
from aether.deform import deform, illuminate, motion
from aether.raster import cameras


def test_grid_and_uv():
    face, bary = grid(np.array([1, 2, 3, 4]))
    assert np.bincount(face).tolist() == [1, 3, 6, 10]
    assert (bary > 0).all()
    np.testing.assert_allclose(bary.sum(1), 1)
    for i in range(4):
        np.testing.assert_allclose(bary[face == i].mean(0), 1 / 3)
    pixels = np.array([[[1, 2, 3, 4], [5, 6, 7, 8]], [[9, 10, 11, 12], [13, 14, 15, 16]]], np.uint8)
    rgba = bilinear(pixels, np.array([[0.25, 0.25], [1, 1], [0.5, 0.5]]))
    np.testing.assert_allclose(rgba * 255, [[9, 10, 11, 12], [5, 6, 7, 8], [7, 8, 9, 10]])


def test_bake_feather_and_morph(character, tmp_path):
    ref = tmp_path / "baked"
    assert cli.main(["bake", str(character), str(ref)]) == 0
    assert cli.main(["replay", str(character), str(ref), str(tmp_path / "again")]) == 0
    data = contract.load_npz(ref / "splats_static.npz")
    assert data["schema_version"].item() == "aether-static/0.1"
    # Two faces of 2 cm² each use m=2. Only four boundary edges receive two points per step.
    assert np.bincount(data["feather"]).tolist() == [6, 8, 8]
    np.testing.assert_allclose(data["opacity"], (1 - data["feather"] / 3) ** 2)
    np.testing.assert_allclose(data["rgb"] * 255, np.tile([240, 160, 80], (22, 1)))
    outside = np.maximum(-data["mu"][:, :2], data["mu"][:, :2] - 0.02).max(1)
    np.testing.assert_allclose(outside[6:], data["feather"][6:] * 0.001)
    assert data["weights"].dtype == np.uint16 and (data["weights"].sum(1) == 4095).all()
    assert data["gradient_extra"].shape[0] >= len(outside)
    np.testing.assert_allclose(data["mu"][:6, :2], data["uv"][:6] * 0.02)
    np.testing.assert_allclose(data["move_offset"][:22], np.tile([0, 0, 0.01], (22, 1)))
    assert data["move_index"].tolist()[:2] == [0, 22]
    assert data["move_offset"][22, 0] == pytest.approx(data["barycentric"][0, 0] * 0.03)


@pytest.mark.parametrize("steps", [0, 2])
def test_preview_sparsifies_only_the_selected_interior(steps):
    # Each patch consists of a central triangle surrounded by three open edges' triangles.
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, -2, 0], [2, 2, 0], [-2, 0, 0]]) / 100
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4], [0, 2, 5]])
    mesh = dict(
        vertices=np.vstack([points, points + [0.1, 0, 0]]),
        faces=np.vstack([faces, faces + 6]),
        part_names=np.array(["back.1", "bangs"]),
        part=np.repeat([0, 1], 6),
        materials=["paint", "paint"],
    )
    table = {"paint": {"group": "hair"}}
    config = dict(density_per_cm2=4, feather_steps=steps)
    full = _samples(mesh, table, config)
    draft = _samples(mesh, table, dict(config, preview=dict(part_prefixes=["back."], density_scale=0.25)))
    assert (full[0] == 0).sum() == 10 and (draft[0] == 0).sum() == 3
    assert draft[4][0] > full[4][0]  # larger footprints cover the same triangle
    for a, b in zip(full[:-1], draft[:-1], strict=True):
        np.testing.assert_array_equal(a[full[0] != 0], b[draft[0] != 0])


def test_preview_marker_survives_prebaked_handoff_and_replay(character, tmp_path):
    spec = contract.read(character)
    spec["bake"]["preview"] = dict(part_prefixes=["strand"], density_scale=0.2)
    contract.write(character, spec)
    assert cli.main(["bake", str(character), str(tmp_path / "draft")]) == 0
    del spec["bake"]
    contract.write(character, dict(spec, splats_static="draft/splats_static.npz"))
    ref = tmp_path / "render"
    assert cli.main(["render", str(character), str(ref)]) == 0
    record = contract.read(ref / "render.json")
    assert record["preview"] is True and record["accepted"] is False
    assert cli.main(["replay", str(character), str(ref), str(tmp_path / "again")]) == 0


@pytest.mark.parametrize(
    "prefixes,scale",
    [([], 0.5), ("s", 0.5), ([""], 0.5), (["s", "unknown"], 0.5), ([0], 0.5), (["s"], 0), (["s"], 1.1)],
)
def test_preview_rejects_an_ambiguous_or_ineffective_selector(character, prefixes, scale):
    design = contract.Design.load(character, "bake")
    design.data["bake"]["preview"] = dict(part_prefixes=prefixes, density_scale=scale)
    with pytest.raises(ValueError, match="preview"):
        sample(design)


def test_degenerate_faces_do_not_hide_feathers_or_renumber_the_source(character, tmp_path):
    path = tmp_path / "take/model.npz"
    model = contract.load_npz(path)
    model["vertices"][3] = [0.01, 5e-11, 0]
    model["faces"] = np.array([[0, 1, 2]])
    np.savez(path, **model)
    design = contract.Design.load(character, "bake")
    expected = sample(design)
    model["faces"] = np.array([[0, 1, 0], [0, 1, 3], [0, 1, 2]])
    np.savez(path, **model)
    with np.errstate(divide="raise", invalid="raise"):
        data = sample(design)
    assert np.bincount(data["feather"]).tolist() == [3, 6, 6]
    assert np.all(data["face"] == 2)
    for key in sorted(expected.keys() - {"face"}):
        np.testing.assert_array_equal(data[key], expected[key])
    model["faces"] = model["faces"][:2]
    np.savez(path, **model)
    with pytest.raises(ValueError, match="no non-degenerate triangles"):
        sample(design)
    model["vertices"][3, 1] = 1e-10  # Exactly 10^-12 m² still contributes.
    np.savez(path, **model)
    assert np.all(sample(design)["face"] == 1)


def test_cutoff_and_per_part_density(character, tmp_path):
    file = tmp_path / "take/strand.png"
    alpha = np.array([[0, 255], [0, 255]], np.uint8)
    Image.fromarray(np.dstack([np.full((2, 2, 3), 230, np.uint8), alpha])).save(file)
    spec = contract.read(character)
    spec["bake"].update(feather_steps=0, alpha_cutoff=0.6, density_per_cm2={"default": 0.1, "hair": 4})
    contract.write(character, spec)
    data = sample(contract.Design.load(character, "bake"))
    assert 0 < len(data["mu"]) < 20 and not data["feather"].any()
    assert (data["opacity"] >= 0.6).all()
    assert (data["uv"][:, 0] > 0.5).all()
    Image.new("RGBA", (2, 2), (1, 2, 3, 0)).save(file)
    with pytest.raises(ValueError, match="cutoff"):
        sample(contract.Design.load(character, "bake"))


def test_analytic_jacobian_includes_neighbour_only_influences(character):
    design = contract.Design.load(character, "render")
    static = sample(design)
    track = motion(design, static)
    assert track.source == "zero"
    start = deform(static, *track.at(1))
    np.testing.assert_allclose(start.mu, static["mu"], atol=1e-14)
    moved = deform(static, *track.at(2))
    # Joint 1 raises z by 1 cm over 2 cm of x. Joint 2 acts only via the y derivative.
    n = len(moved.mu)
    np.testing.assert_allclose(moved.d_u, np.tile([1, 0, 0.5], (n, 1)), atol=1e-12)
    np.testing.assert_allclose(moved.d_v, np.tile([0, 1, 0.5], (n, 1)), atol=1e-12)
    expected = np.array([-0.5, -0.5, 1]) / np.sqrt(1.5)
    np.testing.assert_allclose(moved.normal, np.tile(expected, (n, 1)), atol=1e-12)
    np.testing.assert_allclose(moved.mu[:6, 2], static["uv"][:6, 0] * 0.01, atol=0.01 / 4095)
    u, v = np.array([1, 0, 0.5]), np.array([0, 1, 0.5])
    want = (
        static["du"][0] ** 2 * np.outer(u, u)
        + static["dv"][0] ** 2 * np.outer(v, v)
        + static["eps_n"] ** 2 * np.outer(expected, expected)
    )
    np.testing.assert_allclose(moved.cov[0], want)
    with pytest.raises(ValueError, match="T=3"):
        track.at(3)


@pytest.mark.parametrize("name,axis", [("aU", "d_u"), ("aV", "d_v")])
def test_zero_weight_in_last_lane_can_still_contribute_to_jacobian(character, name, axis):
    design = contract.Design.load(character, "render")
    data = sample(design)
    poses, weights = motion(design, data).at(2)
    expected = deform(data, poses, weights)
    for key in ("weights", "joints", "aU", "aV"):
        data[key] = np.pad(data[key], ((0, 0), (0, 2)))
    data["joints"][:, -1] = 2
    data[name][:, -1] = 10
    data["joints"][:, -2] = 0
    data[name][:, -2] = -10
    changed = deform(data, poses, weights)
    np.testing.assert_array_equal(expected.mu, changed.mu)
    np.testing.assert_allclose(getattr(changed, axis)[:, 2], getattr(expected, axis)[:, 2] + 0.2)


def test_json_fallback_and_acting_precedence(character, tmp_path):
    spec = contract.read(character)
    contract.write(character, dict(spec, morph_weights="weights.json"))
    contract.write(
        tmp_path / "weights.json",
        dict(schema_version="aether-morph-weights/0.1", frames=[dict(T=2, weights={"lift": 0.5})]),
    )
    design = contract.Design.load(character, "render")
    static = sample(design)
    track = motion(design, static)
    assert track.source == "morph_weights" and track.weights.tolist() == [[0, 0], [0.5, 0]]
    (tmp_path / "weights.json").unlink()
    acting = tmp_path / "take/acting.npz"
    np.savez(acting, move_names=["corner", "lift"], morph_track=[[0, 1], [0, 0]], fps=[24, 1])
    active = contract.Design.load(character, "render")
    assert "take/acting.npz" in active.files and "weights.json" not in active.files
    track = motion(active, static)
    assert track.source == "acting.npz"
    surface = deform(static, *track.at(1))
    np.testing.assert_allclose(surface.mu[:, 2], 0.01)
    np.savez(acting, morph_track=[[0, 1]], fps=[24, 1])
    with pytest.raises(ValueError, match="morph_track"):
        motion(active, static)


@pytest.mark.parametrize("shift", [1.0, np.nextafter(1.0, 0.0)])
def test_collapsed_sample_uses_rotated_normal_and_isotropic_thickness(character, shift):
    data = sample(contract.Design.load(character, "bake"))
    data["aU"][:] = 0
    data["aV"][:] = 0
    data["gradient_extra"][:, 1:] = 0
    transforms = np.tile(np.eye(4), (3, 1, 1))
    transforms[:, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    transforms[1, 2, 3] = shift
    healthy = deform(data, transforms)
    # Only the first splat has an opposing weight derivative cancelling the tilted U tangent.
    data["aU"][0, :2] = [-1, 1]
    result = deform(data, transforms)
    assert result.collapsed == 1
    np.testing.assert_allclose(result.normal[0], [1, 0, 0])
    np.testing.assert_array_equal(result.cov[0], data["eps_n"] ** 2 * np.eye(3))
    np.testing.assert_array_equal(result.mu, healthy.mu)
    np.testing.assert_array_equal(result.cov[1:], healthy.cov[1:])
    np.testing.assert_array_equal(result.normal[1:], healthy.normal[1:])


def test_singular_pose_keeps_unit_normals_and_reports_only_affected_frames(character, tmp_path):
    design = contract.Design.load(character, "render")
    data = sample(design)
    matrices = motion(design, data).poses
    matrices[1, :, :3] = 0
    result = deform(data, matrices[1])
    np.testing.assert_allclose(result.normal, data["normals"])
    assert np.all(np.linalg.eigvalsh(result.cov) > 0)
    np.savez(tmp_path / "take/poses.npz", matrices=matrices, fps=[24, 1])
    ref = tmp_path / "render"
    assert cli.main(["render", str(character), str(ref)]) == 0
    a, b = contract.read(ref / "render.json")["samples"]
    assert "collapsed_tangents" not in a
    assert b["collapsed_tangents"] == len(data["mu"])
    assert cli.main(["replay", str(character), str(ref), str(tmp_path / "again")]) == 0


def test_scattering_only_adds_forward_light_on_feathers(character):
    design = contract.Design.load(character, "render")
    data = sample(design)
    surface = deform(data, *motion(design, data).at(1))
    camera = cameras(design.files["cameras.json"])[0]
    light = dict(
        light_tint=dict(light=[1, 1, 1], shadow=[1, 1, 1]), backlight_direction=[0, 0, -1], backlight_rgb=[0, 0, 1]
    )
    cloud = illuminate(data, surface, camera, light)
    delta = cloud.rgb - data["rgb"]
    assert (delta[data["feather"] > 0, 2] > 0.3).all()
    assert (delta[data["feather"] == 0, 2] < 0.001).all()
    assert not delta[:, :2].any()


@pytest.mark.parametrize("key", ["weights", "gradient_range", "move_index", "faces", "joints", "tangent"])
def test_invalid_model_rejected(character, tmp_path, key):
    p = tmp_path / "take/model.npz"
    model = contract.load_npz(p)
    model[key].flat[0] = 1000 if key != "joints" else 99
    np.savez(p, **model)
    design = contract.Design.load(character, "render")
    with pytest.raises(ValueError):
        motion(design, sample(design))


def test_uv_duplicates_do_not_grow_a_feather_down_the_shared_diagonal(character):
    path = character.parent / "take/model.npz"
    mesh = contract.load_npz(path)
    # Split the diagonal into independent UV copies on the second face.
    for key in ("vertices", "normals", "tangent", "uv", "line_width", "part", "joints", "weights", "aU", "aV"):
        mesh[key] = mesh[key][[0, 1, 2, 3, 0, 2]]
    mesh["faces"][1] = [4, 5, 3]
    mesh["seam"] = np.array([0, 1, 2, 3, 0, 2])
    mesh["gradient_range"] = np.column_stack([np.arange(6), np.ones(6, dtype=int)])
    mesh["gradient_extra"] = np.tile([2.0, 0, 25.0], (6, 1))
    np.savez(path, **mesh)
    static = sample(contract.Design.load(character, "bake"))
    assert np.bincount(static["feather"]).tolist() == [6, 8, 8]


def test_rotated_vertex_axes_preserve_world_space_gradients(character):
    path = character.parent / "take/model.npz"
    mesh = contract.load_npz(path)
    for i in (0, 3):
        mesh["tangent"][i] = [0, 1, 0]
        mesh["aU"][i], mesh["aV"][i] = mesh["aV"][i].copy(), -mesh["aU"][i]
        mesh["gradient_extra"][i] = [2.0, 25.0, 0.0]
    np.savez(path, **mesh)
    design = contract.Design.load(character, "render")
    static = sample(design)
    moved = deform(static, *motion(design, static).at(2))
    # In world space both partial derivatives of z remain +0.5, despite varying local bases.
    np.testing.assert_allclose(
        moved.normal, np.tile([-0.5, -0.5, 1], (len(moved.mu), 1)) / np.sqrt(1.5), atol=1e-12
    )


def test_all_twelve_joint_contributions_survive_baking(character):
    path = character.parent / "take/model.npz"
    mesh = contract.load_npz(path)
    mesh["joints"] = np.arange(16).reshape(4, 4)
    mesh["weights"] = np.tile([1024, 1024, 1024, 1023], (4, 1))
    mesh["aU"][:] = mesh["aV"][:] = 0
    mesh["gradient_extra"] = np.empty((0, 3))
    mesh["gradient_range"][:] = 0
    np.savez(path, **mesh)
    static = sample(contract.Design.load(character, "bake"))
    np.testing.assert_array_equal(static["joints"][0], np.arange(12))
    assert (static["weights"][:6] > 0).all() and (static["weights"].sum(1) == 4095).all()
    poses = np.tile(np.eye(4), (16, 1, 1))
    poses[11, 0, 3] = 0.05
    moved = deform(static, poses)
    assert moved.mu[0, 0] - static["mu"][0, 0] == pytest.approx(0.05 * static["weights"][0, 11] / 4095)
