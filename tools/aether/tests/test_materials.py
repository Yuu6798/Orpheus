"""Painted colours, ambient occlusion, and portable, camera-dependent MatCap lookups."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract
from aether.bake import sample
from aether.deform import deform, illuminate, motion, validate_static
from aether.materials import base_rgb
from aether.raster import cameras

# Green increases upwards, red increases to the right. The blue channel stays constant.
CAP = np.array([[[0, 255, 63], [255, 255, 63]], [[0, 0, 63], [255, 0, 63]]], np.uint8)
LIGHT = dict(light_tint=dict(light=[1] * 3, shadow=[1] * 3), backlight_direction=[0] * 3, backlight_rgb=[0] * 3)


def model(character, **edits):
    path = character.parent / "take/model.npz"
    data = contract.load_npz(path)
    np.savez(path, **(data | edits))
    return data


def cap(character):
    folder = character.parent / "take"
    contract.write(folder / "materials.json", {"paint": dict(kind="matcap", image="strand.png", group="hair")})
    Image.fromarray(CAP).save(folder / "strand.png")
    return contract.Design.load(character, "render")


def test_ao_is_interpolated_for_regular_and_feather_samples_without_affecting_coverage(character):
    design = contract.Design.load(character, "bake")
    plain = sample(design)
    ao = np.array([0, 0.4, 0.6, 1])
    mesh = model(character, ao=ao)
    shaded = sample(design)
    corners = mesh["faces"][plain["face"]]
    weight = (ao[corners] * plain["barycentric"]).sum(axis=1)
    assert (weight < 1).any() and (shaded["feather"] > 0).any()
    np.testing.assert_allclose(shaded["rgb"], plain["rgb"] * weight[:, None])
    np.testing.assert_array_equal(shaded["opacity"], plain["opacity"])
    assert not any(key.startswith("matcap_") for key in shaded)


@pytest.mark.parametrize("values", [[-0.1, 0, 1, 1], [0, 1, 1.1, 0], [1, np.nan, 1, 1], [1, 1], [[1]] * 4])
def test_invalid_vertex_ao(character, values):
    model(character, ao=values)
    with pytest.raises(ValueError, match="ao"):
        sample(contract.Design.load(character, "bake"))


def test_matcap_follows_deformed_normals_and_camera_with_ao(character):
    design = cap(character)
    model(character, uv=np.zeros((4, 2)), ao=np.full(4, 0.5))
    data = sample(design)
    stored = data["rgb"].copy()
    np.testing.assert_allclose(stored, 0.5)
    cam = cameras(design.files["cameras.json"])[0]
    track = motion(design, data)
    rest = deform(data, *track.at(1))
    paint = illuminate(data, rest, cam, LIGHT)
    # All mesh UVs select the lower left. Front-facing normals must instead sample the centre.
    expected = np.tile([0.25, 0.25, 0.5 * 63 / 255], (len(rest.mu), 1))
    np.testing.assert_allclose(paint.rgb, expected)
    np.testing.assert_array_equal(paint.opacity, data["opacity"])
    tilt = deform(data, *track.at(2))
    after = illuminate(data, tilt, cam, LIGHT)
    np.testing.assert_allclose(after.rgb[:, :2], 0.5 * (0.5 - 0.5 / np.sqrt(1.5)))
    # Rotate the pose by -90 degrees about X, then roll the camera by 90 degrees.
    transforms = track.poses[0].copy()
    transforms[:, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    up = deform(data, transforms)
    np.testing.assert_allclose(illuminate(data, up, cam, LIGHT).rgb[:, 1], 0.5)
    rolled = replace(cam, basis=np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]))
    np.testing.assert_allclose(illuminate(data, up, rolled, LIGHT).rgb[:, 0], 0.5)
    np.testing.assert_allclose(illuminate(data, rest, cam, LIGHT).rgb, expected)
    np.testing.assert_array_equal(data["rgb"], stored)


def test_atlas_maps_the_boundaries_to_texel_centres_and_never_reads_neighbours(character, tmp_path):
    table = {"paint": dict(kind="matcap", rect=[2, 1, 4, 3])}
    contract.write(tmp_path / "take/materials.json", table)
    pixels = np.full((5, 7, 3), 173, np.uint8)
    pixels[1:3, 2:4] = CAP
    Image.fromarray(pixels).save(tmp_path / "take/paint.png")
    design = contract.Design.load(character, "render")
    data = sample(design)
    np.testing.assert_array_equal(data["matcap_0"], CAP)
    cam = cameras(design.files["cameras.json"])[0]
    normal = data["normals"].copy()
    normal[:4] = [[1, 0, 0], [0, -1, 0], [0.5, 0.5, np.sqrt(0.5)], [-1, 0, 0]]
    rgb = base_rgb(data, normal, cam)
    np.testing.assert_allclose(rgb[:4, :2], [[1, 0.5], [0.5, 0], [0.75, 0.75], [0, 0.5]])
    np.testing.assert_allclose(rgb[:, 2], 63 / 255)


def test_mixed_paint_and_matcap_remain_aligned_after_alpha_cutoff(character, tmp_path):
    path = tmp_path / "take/model.npz"
    mesh = contract.load_npz(path)
    for key in ("vertices", "normals", "tangent", "uv", "line_width", "joints", "weights", "aU", "aV"):
        mesh[key] = mesh[key][[0, 1, 2, 0, 2, 3]]
    mesh.update(
        faces=np.arange(6).reshape(2, 3),
        part=np.repeat([0, 1], 3),
        part_names=["strand", "clip"],
        materials=["fabric", "metal"],
        gradient_range=np.zeros((6, 2), int),
        gradient_extra=np.empty((0, 3)),
    )
    np.savez(path, **mesh)
    table = dict(
        fabric=dict(image="strand.png", alpha_cutoff=0.7, group="hair"),
        metal=dict(image="gold.png", kind="matcap"),
    )
    contract.write(tmp_path / "take/materials.json", table)
    Image.fromarray(CAP).save(tmp_path / "take/gold.png")
    cloth = np.zeros((2, 2, 4), np.uint8)
    cloth[..., 0] = 255
    cloth[:, 1, 3] = 255
    Image.fromarray(cloth).save(tmp_path / "take/strand.png")
    design = contract.Design.load(character, "render")
    data = sample(design)
    assert set(data["part"]) == {0, 1}
    assert 0 < np.sum(data["part"] == 0) < 15
    np.testing.assert_array_equal(data["matcap_index"] == 0, data["part"] == 1)
    validate_static(data, 3)
    rgb = base_rgb(data, data["normals"], cameras(design.files["cameras.json"])[0])
    np.testing.assert_allclose(rgb[data["part"] == 0, 0], 1)
    np.testing.assert_allclose(rgb[data["part"] == 1, 0], 0.5)


def test_prebaked_matcap_needs_no_model_or_original_png(character, tmp_path):
    cap(character)
    direct, baked, ref = (tmp_path / name for name in ("direct", "baked", "rendered"))
    assert cli.main(["render", str(character), str(direct)]) == 0
    assert cli.main(["bake", str(character), str(baked)]) == 0
    contract.write(character, dict(contract.read(character), splats_static="baked/splats_static.npz"))
    for name in ("model.npz", "materials.json", "strand.png"):
        (tmp_path / "take" / name).unlink()
    assert cli.main(["render", str(character), str(ref)]) == 0
    assert (direct / "aether_viewer.html").read_bytes() == (ref / "aether_viewer.html").read_bytes()
    assert cli.main(["replay", str(ref / "source/spec.json"), str(ref), str(tmp_path / "again")]) == 0


def test_matcap_rejects_transparent_pixels_and_invalid_regions(character, tmp_path):
    design = cap(character)
    Image.new("RGBA", (2, 2), (1, 2, 3, 0)).save(tmp_path / "take/strand.png")
    with pytest.raises(ValueError, match="opaque"):
        sample(design)
    Image.fromarray(CAP).save(tmp_path / "take/paint.png")
    for rect in ([0, -1, 2, 2], [0, 0, 1, 5], [1, 0, 1, 2], [True, 1, 2, 2], [0, 1]):
        contract.write(tmp_path / "take/materials.json", {"paint": dict(kind="matcap", rect=rect)})
        with pytest.raises(ValueError, match="MatCap rect"):
            sample(contract.Design.load(character, "bake"))


def test_malformed_matcap_npz_is_rejected_before_rendering(character):
    data = sample(cap(character))
    for changes in (
        dict(matcap_index=np.zeros(3, int)),
        dict(matcap_index=np.full(len(data["mu"]), 2)),
        dict(matcap_atlas=np.array([2])),
        dict(matcap_0=np.empty((0, 2, 3), np.uint8)),
        dict(matcap_0=CAP.astype(float)),
        dict(matcap_0=np.zeros((2, 2, 4), np.uint8)),
    ):
        with pytest.raises(ValueError, match="MatCap|matcap"):
            validate_static(data | changes, 3)
    del data["matcap_0"]
    with pytest.raises(ValueError, match="MatCap"):
        validate_static(data, 3)
