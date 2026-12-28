"""All artwork, z relief and motion in this test are generated locally."""

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract
from aether.closeup25d import eye_guards
from aether.deform import deform, positions_only
from aether.raster import Gaussians, project, rasterize
from aether.render import inputs


@pytest.fixture
def panels(tmp_path):
    y, x = np.mgrid[:32, :32]
    face = (x - 15.5) ** 2 + (y - 15.5) ** 2 < 190
    for part, color, mask in (
        ("face", [182, 106, 75], face),
        ("iris", [23, 198, 206], (x - 13) ** 2 + (y - 13) ** 2 < 19),
        ("strand", [253, 198, 56], (x == 22) & (y < 21)),
    ):
        rgba = np.zeros((32, 32, 4), np.uint8)
        rgba[:, :, :3] = [255, 0, 255]  # hidden paint must not leak into the silhouette
        rgba[mask] = [*color, 255]
        Image.fromarray(rgba).save(tmp_path / (part + ".png"))
    np.savez(tmp_path / "z.npz", z_relief_m=(0.003 - y * 0.00004), part_id=face.astype(int))
    np.savez(
        tmp_path / "acting.npz", fps=[24, 1], move_names=["blink", "smile"], morph_track=[[0, 0], [1, 1], [0, 0]]
    )
    np.savez(
        tmp_path / "stage.npz",
        positions=[[0, 0.1, 0]],
        scales=[[0.1, 0.1, 0.1]],
        colors=[[0.12, 0.16, 0.19]],
        opacity=[1.0],
    )
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    m[:3, 3] = [0, -0.12, 0]
    camera = dict(
        matrix=m.tolist(), focal_px=90, principal_px=[22, 22], distance_m=0.116, dancer=[0, 0, 0], lens_mm=20
    )
    contract.write(
        tmp_path / "cam.json",
        dict(
            schema_version="model3d-cameras/0.1",
            unit="m",
            fps=24,
            resolution=[44, 44],
            frames=[dict(camera, T=i, x_shot_id=1) for i in range(1, 4)],
        ),
    )
    spec = tmp_path / "spec.json"
    line = dict(move="smile", a=[8, 22], b=[18, 23], delta_px=[0, 2], sigma_px=4)
    layers = [
        dict(part="skin", kind="face", rgba="face.png", part_id=1, lines=[line]),
        dict(part="eye", kind="iris", rgba="iris.png", offset_m=0.001),
        dict(part="fine", kind="strand", rgba="strand.png", offset_m=0.003, sway_px=1),
    ]
    close = dict(
        relief="z.npz",
        acting="acting.npz",
        width_m=0.04,
        center_m=[0, 0, 0],
        layers=layers,
        yaw_deg=[-15, 0, 15],
        breath_px=0.2,
    )
    fields = [
        dict(
            kind="bokeh_motes",
            count=2,
            radius_m=0.02,
            height_m=0.1,
            sigma_m=0.003,
            face_guard=dict(part="skin", radius_m=0.01),
        ),
        dict(kind="falling_petals", count=1, targets=[dict(T=3, position_m=[0.018, 0, 0])], sigma_m=0.001),
    ]
    contract.write(
        spec,
        dict(
            schema_version=contract.SPEC,
            accepted=False,
            closeup25d=close,
            cameras="cam.json",
            stage="stage.npz",
            lens=dict(aperture_f=4),
            motion_blur=dict(shutter_angle_deg=90),
            fields=fields,
            depth_range_m=[0.05, 0.4],
        ),
    )
    return spec


def test_relief_preserves_paint_acting_and_feathers(panels):
    static, track, _ = inputs(contract.Design.load(panels, "render"))
    assert static["density_cm2"] == 128
    assert np.isfinite(static["relief_axes"]).all()
    face, iris, hair = [static["part"] == i for i in range(3)]
    assert static["feather"][hair].all() and hair.sum() >= 21
    assert np.allclose(static["rgb"][face], [182 / 255, 106 / 255, 75 / 255])
    assert np.allclose(static["rgb"][iris], [23 / 255, 198 / 255, 206 / 255])
    orig, blink, end = [deform(static, *track.at(t)) for t in (1, 2, 3)]
    assert np.ptp(blink.mu[iris, 2]) < 0.04 * np.ptp(orig.mu[iris, 2])
    assert not np.allclose(orig.mu, end.mu)
    assert np.array_equal(blink.mu, positions_only(static, *track.at(2)))
    assert np.linalg.eigvalsh(blink.cov).min() > 0
    assert np.max(np.abs(blink.mu[face, 2] - orig.mu[face, 2])) > 0.001


def test_motion_lens_fields_single_pass_reuse_and_replay(panels, tmp_path):
    out = tmp_path / "out"
    stat = cli.dispatch("render", spec=panels, target=out)
    assert stat["closeup25d"]["feather_splats"] > 0 and not stat["accepted"]
    assert stat["morph_source"] == "acting.npz" and stat["frames"] == 3
    assert (out / "splats_closeup_25d.npz").is_file()
    report = contract.read(out / "render.json")
    assert report["petal_targets"] and report["samples"][0]["count"] > stat["character_splats"]
    assert cli.dispatch("verify", spec=panels, ref=out)["technical_pass"]
    assert cli.dispatch("replay", spec=panels, ref=out, target=tmp_path / "again")["identical"]
    used = cli.dispatch("render", spec=panels, target=tmp_path / "reuse", reuse=out)
    assert used["reused"] == 3
    row = report["samples"][1]
    with Image.open(out / row["depth"]) as im:
        z = np.array(im)
        assert z.max() > 255 and np.ptp(z) > 0
    cli.dispatch("preview", spec=panels, target=tmp_path / "preview", select_t=[1, 3], layers=["materials", "film"])
    data = contract.read(panels)
    data["closeup25d"]["yaw_deg"][1] = 16
    contract.write(panels, data)
    with pytest.raises(ValueError, match="15"):
        cli.dispatch("render", spec=panels, target=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    ("position", "breath"),
    [
        ([0.04, -0.12, 0], 0),  # lateral translation, no pan
        ([0, -0.12, 0.04], 0),
        ([0, -0.12, -0.025], 128),  # the center rises out of range at T=2
        ([0, 0, 0], 0),
        ([0, 0.12, 0], 0),
    ],
)
def test_artwork_view_rejects_off_axis_or_invalid_rays(panels, position, breath):
    data = contract.read(panels)
    data["closeup25d"].update(yaw_deg=0, breath_px=breath)
    contract.write(panels, data)
    path = panels.parent / "cam.json"
    cameras = contract.read(path)
    for row, value in zip(cameras["frames"][1]["matrix"][:3], position, strict=True):
        row[3] = value
    contract.write(path, cameras)
    with pytest.raises(ValueError, match="15"):
        inputs(contract.Design.load(panels, "render"))


def test_reframing_and_turning_the_artwork_use_its_local_view(panels):
    data = contract.read(panels)
    data["closeup25d"].update(yaw_deg=[0, 10, -10], breath_px=0)
    contract.write(panels, data)
    path = panels.parent / "cam.json"
    cameras = contract.read(path)
    m = np.array(cameras["frames"][0]["matrix"])
    # A 20 degree pan reframes a subject still seen from straight ahead.
    c, s = np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20))
    m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ m[:3, :3]
    cameras["frames"][0]["matrix"] = m.tolist()
    # Offsets of ±22.62 degrees are inside the limit after the artwork turns.
    cameras["frames"][1]["matrix"][0][3] = 0.05
    cameras["frames"][2]["matrix"][0][3] = -0.05
    contract.write(path, cameras)
    inputs(contract.Design.load(panels, "render"))


def test_eye_guard_includes_outside_defocus_and_preserves_depth(panels):
    design = contract.Design.load(panels, "render")
    static, track, shots = inputs(design)
    cam = shots[0]
    surf = deform(static, *track.at(1))
    actor = Gaussians(surf.mu, surf.cov, static["rgb"], static["opacity"])
    lens = {"aperture_f": 0.7}
    guards = eye_guards(design.data["closeup25d"], static, actor, cam, lens, 1)
    (guard,) = guards
    assert guard.radius_px > 0
    ir = static["part"] == 1
    cloud = Gaussians(surf.mu[ir], surf.cov[ir], static["rgb"][ir], static["opacity"][ir])
    uv, z, sigma, _, _ = project(cloud, cam, lens)
    assert (np.linalg.norm(uv - guard.center, axis=1) < guard.radius_px).all()
    point = cam.position + 0.045 * cam.basis[:, 2] + 0.006 * cam.basis[:, 0]
    fg = Gaussians(point[None], np.eye(3)[None] * 0.004**2, np.array([[3.0, 1.0, 0.0]]), np.ones(1))
    blocked = Gaussians(fg.mu, fg.cov, fg.rgb, fg.opacity, guards)

    def draw(group):
        return rasterize(group, cam, lens=lens, depth_range_m=[0.01, 0.4])

    reference, ref_z = draw(actor)
    y, x = np.mgrid[:44, :44] + 0.5
    mask = (x - guard.center[0]) ** 2 + (y - guard.center[1]) ** 2 < guard.radius_px**2
    raw, raw_z = draw(Gaussians.join(actor, fg))
    assert (raw[mask] != reference[mask]).any() and (raw_z[mask] != ref_z[mask]).any()
    rgb, actual_z = draw(Gaussians.join(actor, blocked))
    assert np.array_equal(rgb[mask], reference[mask]) and np.array_equal(actual_z[mask], ref_z[mask])


def test_reject_ambiguous_sources_and_bad_actors(panels):
    doc = contract.read(panels)
    with pytest.raises(ValueError, match="replaces"):
        contract.validate(dict(doc, take="take"))
    close = doc["closeup25d"]
    close["layers"][0]["rgba"] = "../unsealed.png"
    with pytest.raises(ValueError, match="relative"):
        contract.validate(doc)
    close["layers"][0]["rgba"] = "face.png"
    close["layers"][0]["lines"][0]["move"] = "other"
    contract.write(panels, doc)
    with pytest.raises(ValueError, match="acting"):
        inputs(contract.Design.load(panels, "render"))
