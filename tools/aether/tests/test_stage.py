import struct
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract
from aether.lighting import C0, probe, radiance
from aether.raster import cameras
from aether.stage_io import StageSource


def record(times=(1,)):
    return dict(
        schema_version="model3d-cameras/0.1",
        unit="m",
        resolution=[17, 13],
        fps=24,
        frames=[
            dict(
                T=t,
                matrix=np.eye(4).tolist(),
                distance_m=2,
                dancer=[0, 0, -2],
                focal_px=40,
                principal_px=[8.5, 6.5],
            )
            for t in times
        ],
    )


def source(path, **transform):
    return StageSource(SimpleNamespace(data=dict(stage=path.name, transform=transform), files={path.name: path}))


def make_ply(path, fmt):
    names = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        *[f"f_dc_{i}" for i in range(3)],
        *[f"f_rest_{i}" for i in range(9)],
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    values = [1, 0, -3, 0, 0, 0, 0.1, 0, 0, 0, 0.2, 0, 0, 0, 0, 0.1, 0, 0, 0, *np.log([1, 2, 3]), 1, 0, 0, 0]
    header = [
        "ply",
        f"format {fmt} 1.0",
        "comment example",
        "element vertex 1",
        *[f"property float {name}" for name in names],
        "end_header",
    ]
    if fmt == "ascii":
        payload = (" ".join(map(str, values)) + "\n").encode()
    else:
        payload = struct.pack(("<" if fmt == "binary_little_endian" else ">") + "f" * len(values), *values)
    path.write_bytes(("\n".join(header) + "\n").encode() + payload)


@pytest.mark.parametrize("fmt", ["ascii", "binary_little_endian", "binary_big_endian"])
def test_ply_transform_channels(tmp_path, fmt):
    path = tmp_path / "room.ply"
    make_ply(path, fmt)
    stage = source(path, translate_m=[1, 0, 0], rotate_deg=[0, 0, 90], scale=2).at(1)
    np.testing.assert_allclose(stage.mu, [[1, 2, -6]])
    np.testing.assert_allclose(stage.cov[0], np.diag([16, 4, 36]), atol=1e-6)
    assert stage.opacity[0] == 0.5
    assert stage.sh.shape == (1, 4, 3)
    assert stage.sh[0, 2, 0] == pytest.approx(0.2)
    assert stage.sh[0, 1, 2] == pytest.approx(0.1)
    rgb = radiance(stage.sh, np.array([[0, 0, 1.0]]))
    assert rgb[0, 0] == pytest.approx(0.5 + C0 * 0.1 + 0.4886025119029199 * 0.2)


def test_packed_and_frame_list(tmp_path):
    row = struct.pack("<6f8B", 0, 0, -3, 1, 2, 3, 255, 0, 64, 128, 255, 128, 128, 128)
    p, s = tmp_path / "one.splat", tmp_path / "two.splat4d"
    p.write_bytes(row)
    s.write_bytes(b"SPLAT4D1" + struct.pack("<I", 2) + row)
    data = dict(stage=dict(frames=[dict(T=1, file=p.name), dict(T=2, file=s.name)]))
    stage = StageSource(SimpleNamespace(data=data, files={p.name: p, s.name: s}))
    a, b = stage.at(1), stage.at(2)
    np.testing.assert_array_equal(a.mu, b.mu)
    np.testing.assert_allclose(a.cov[0], np.diag([1, 4, 9]))
    assert a.opacity[0] == pytest.approx(128 / 255)
    assert b.sh[0, 0, 0] == pytest.approx(0.5 / C0)
    with pytest.raises(ValueError, match="lacks frame"):
        stage.at(3)
    p.write_bytes(row[:-1])
    with pytest.raises(ValueError, match="truncated"):
        source(p).at(1)


def test_sh_probe_radius_rotation_and_fallback(tmp_path):
    sh = np.zeros((2, 16, 3))
    sh[0, 3, 0] = 0.4
    sh[1, 0] = [10, 10, 10]
    path = tmp_path / "stage.npz"
    np.savez(path, positions=[[1, 0, 0], [5, 0, 0]], opacity=[1, 1], scales=np.ones((2, 3)), sh=sh)
    stage = source(path, rotate_deg=[0, 90, 0], translate_m=[0, 0, -2]).at(1)
    contract.write(tmp_path / "cam", record())
    c = cameras(tmp_path / "cam")[0]
    result = probe(stage, c, 1.1)
    assert result["samples"] == 1
    np.testing.assert_allclose(result["backlight_direction"], [0, 0, -1], atol=1e-12)
    assert result["ambient_rgb"][0] == pytest.approx(0.5 - 0.4886025119029199 * 0.4)
    assert result["rim_light"]["strength"] > 0
    assert result["light_tint"]["shadow"][0] < 1
    assert probe(stage, c, 0.5)["light_tint"]["light"] == [1, 1, 1]


def test_stage_cli_depth_light_snapshot_and_replay(tmp_path):
    p = tmp_path / "stage.splat4d"
    with p.open("wb") as stream:
        np.savez(
            stream,
            schema_version="aether-stage/0.1",
            positions=[[0, 0, -3]],
            opacity=[0.99],
            scales=[[0.16, 0.1, 0.1]],
            colors=[[1, 0.5, 0]],
            offsets=[[[0, 0, 0]], [[0, 0, -1]]],
            T=[1, 2],
        )
    shots = record([2, 1])
    shots["frames"][0]["f"] = 18.25
    contract.write(tmp_path / "cameras.json", shots)
    spec = tmp_path / "spec.json"
    contract.write(
        spec,
        dict(
            schema_version=contract.SPEC,
            stage=p.name,
            cameras="cameras.json",
            depth_range_m=[1, 6],
            lens={"aperture_f": 2.8},
            light_probe_radius_m=3,
        ),
    )
    ref, again = tmp_path / "部屋", tmp_path / "再生"
    assert cli.main(["stage", str(spec), str(ref)]) == 0
    assert cli.main(["verify", str(ref), "--spec", str(spec)]) == 0
    assert cli.main(["replay", str(spec), str(ref), str(again)]) == 0
    assert contract.hashes(ref) == contract.hashes(again)
    for t, z in [(1, 3), (2, 4)]:
        with Image.open(ref / f"room_depth/{t:04d}.png") as image:
            assert image.mode == "I;16" and image.size == (17, 13)
            assert np.asarray(image)[6, 8] == round((6 - z) * 65535 / 5)
            assert np.asarray(image)[0, 0] == 0
        with Image.open(ref / f"room/{t:04d}.png") as image:
            assert image.mode == "RGB" and np.asarray(image)[6, 8, 0] > 100
    lights = contract.read(ref / "stage_light.json")
    assert lights["accepted"] is False
    assert [row["T"] for row in lights["frames"]] == [1, 2]
    assert lights["rim_light"]["strength"][1][0] == pytest.approx(1 / 24)
    passes = contract.read(ref / "stage_passes.json")
    assert passes["accepted"] is False and passes["depth_range_m"] == [1, 6]
    for layer in passes["passes"].values():
        assert layer["format"] == "png" and layer["alpha"] is False and not layer["missing"]
        assert [r["f"] for r in layer["frames"]] == [1, 18.25]
        for row in layer["frames"]:
            assert contract.digest(ref / row["file"]) == row["sha256"]
            assert (ref / row["file"]).stat().st_size == row["bytes"]


@pytest.mark.parametrize("times", [[], [1, 1], [0], [True], [1.2]])
def test_invalid_cameras(tmp_path, times):
    contract.write(tmp_path / "cam", record(times))
    with pytest.raises(ValueError):
        cameras(tmp_path / "cam")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"depth_range_m": [3, 2]},
        {"depth_range_m": [0, 0]},
        {"tau_occ": 0},
        {"tau_occ": 1.1},
        {"lens": {"aperture_f": 0}},
        {"lens": {"near_clip_m": -0.1}},
        {"lens": {"near_clip_m": True}},
        {"lens": {"near_clip_m": float("inf")}},
        {"lens": {"near_fade_m": 0.2}},
        {"lens": {"near_clip_m": 0.2, "near_fade_m": 0}},
        {"light_probe_radius_m": -1},
        {"accepted": True},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        contract.validate(dict(schema_version=contract.SPEC, **kwargs))


def test_stage_near_plane_with_a_fixed_cloud_and_a_moving_camera(tmp_path):
    np.savez(
        tmp_path / "room.npz",
        positions=[[0, 0, -0.01], [0, 0, -3]],
        opacity=[1.0, 1.0],
        scales=[[0.1, 0.1, 0.1], [0.4, 0.4, 0.1]],
        colors=[[0, 0, 0], [1, 1, 1]],
    )
    shots = record((1, 2, 3))
    for row, dz in zip(shots["frames"], (0.0, 0.34, 0.5), strict=True):
        row["matrix"][2][3] = dz
    contract.write(tmp_path / "cameras.json", shots)
    spec = tmp_path / "spec.json"
    contract.write(
        spec,
        dict(
            schema_version=contract.SPEC,
            stage="room.npz",
            cameras="cameras.json",
            depth_range_m=[0.3, 5],
            lens={"near_clip_m": 0.3, "near_fade_m": 0.1},
        ),
    )
    ref = tmp_path / "stage"
    assert cli.main(["stage", str(spec), str(ref)]) == 0
    assert cli.main(["replay", str(spec), str(ref), str(tmp_path / "again")]) == 0
    for t, expected in enumerate((255, 128, 0), 1):
        with Image.open(ref / f"room/{t:04d}.png") as image:
            assert abs(int(np.asarray(image)[6, 8, 0]) - expected) <= 1
    with Image.open(ref / "room_depth/0001.png") as image:
        assert image.getpixel((8, 6)) == round(65535 * 2 / 4.7)


def test_single_point_dynamic_opacity_and_frame_mapping(tmp_path):
    path = tmp_path / "moving.npz"
    np.savez(
        path,
        positions=[[0, 0, -1]],
        scales=[[1, 1, 1]],
        opacity=[[0.3], [0.8]],
        T=[8, 2],
        colors=[[[0, 1, 0]], [[1, 0, 0]]],
    )
    stage = source(path)
    assert stage.at(2).opacity.tolist() == [0.8]
    assert stage.at(8).opacity.tolist() == [0.3]
    with pytest.raises(ValueError, match="lacks frame"):
        stage.at(1)


@pytest.mark.parametrize(
    "bad",
    [
        dict(rotations=[[0, 0, 0, 0]]),
        dict(opacity=[1.01]),
        dict(colors=[[0, -0.1, 0]]),
        dict(colors=[[0, np.inf, 0]]),
        dict(colors=[[0, 0, np.nan]]),
        dict(positions=[[0, float("nan"), 0]]),
        dict(scales=[[0, 0, 0]]),
        dict(T=[1, 1]),
        dict(offsets=[[[0, 0]]]),
        dict(colors=np.array([{}], dtype=object)),
    ],
)
def test_invalid_npz(tmp_path, bad):
    path = tmp_path / "bad.npz"
    np.savez(path, **(dict(positions=[[0, 0, -1]], scales=[[1, 1, 1]], opacity=[0.8], colors=[[0, 1, 0]]) | bad))
    with pytest.raises(ValueError):
        source(path).at(1)


def test_dynamic_hdr_stage_keeps_radiance_and_bounds_the_dance_rim_keys(tmp_path):
    path = tmp_path / "lamp.npz"
    colors = np.array([[[6.0, 2, 0.5]], [[2, 0.5, 0.25]]])
    np.savez(path, positions=[[0, 0, -3]], scales=[[0.2] * 3], opacity=[0.25], colors=colors)
    contract.write(tmp_path / "cameras.json", record((1, 2)))
    spec = tmp_path / "spec.json"
    contract.write(spec, dict(schema_version=contract.SPEC, cameras="cameras.json", stage=path.name))
    target = tmp_path / "stage"
    assert cli.main(["stage", str(spec), str(target)]) == 0
    lights = contract.read(target / "stage_light.json")
    for t, row in enumerate(lights["frames"], 1):
        expected = colors[t - 1, 0]
        np.testing.assert_allclose(row["ambient_rgb"], expected)
        np.testing.assert_allclose(row["backlight_rgb"], expected)
        np.testing.assert_allclose(row["rim_light"]["rgb"], 255 * np.minimum(expected, 1))
        assert row["rim_light"]["strength"] == 1
        with Image.open(target / f"room/{t:04d}.png") as im:
            np.testing.assert_array_equal(im.getpixel((8, 6)), np.rint(np.minimum(0.25 * expected, 1) * 255))
        with Image.open(target / f"room_depth/{t:04d}.png") as z:
            assert z.getpixel((8, 6)) == 0  # An emitter cannot occlude just because it is bright.
    assert cli.main(["replay", str(spec), str(target), str(tmp_path / "again")]) == 0


def test_static_npz_cache_and_separate_file_sequence(tmp_path):
    def packed(name, z):
        path = tmp_path / name
        np.savez(path, positions=[[0, 0, z]], scales=[[1, 1, 1]], opacity=[0.8], colors=[[0.2, 0.3, 0.4]])
        return path

    a = packed("a.npz", -1)
    b = packed("b.npz", -3)
    rows = [dict(T=t, file=file.name) for t, file in enumerate((a, a, b), 1)]
    stage = StageSource(SimpleNamespace(data=dict(stage=dict(frames=rows)), files={a.name: a, b.name: b}))
    assert stage.at(1) is stage.at(2)
    assert stage.at(3).mu[0, 2] == -3
    assert stage.at(1).mu[0, 2] == -1


def test_model3d_sensor_height_and_focal_length_priority(tmp_path):
    from aether.raster import coc

    shots = record([1, 2])
    shots["sensor_height_mm"] = 13
    shots["frames"][0]["f"] = 0
    shots["frames"][1]["lens_mm"] = 20
    contract.write(tmp_path / "cam", shots)
    a, b = cameras(tmp_path / "cam")
    assert a.source_frame == 0 and b.source_frame == 2
    z = np.array([1.0])
    # f=40 px, a 13 mm sensor height for 13 rows, D=20 mm, focus at 2 m.
    assert coc(a, z, dict(aperture_f=2))[0] == pytest.approx(0.2)
    assert coc(a, z, dict(aperture_f=2, sensor_width_mm=34))[0] == pytest.approx(0.4)
    assert coc(b, z, dict(aperture_f=2, sensor_width_mm=34))[0] == pytest.approx(0.1)
